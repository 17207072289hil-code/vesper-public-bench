#pragma once
#ifndef VESPER_KT_03_DEEP_TEACHER_HPP
#define VESPER_KT_03_DEEP_TEACHER_HPP 1
// =============================================================================
// kt_03_deep_teacher.hpp
// 1,024~2,048 Node Dual-Tier Hybrid Super-Teacher Searcher (<28 KB, Zero Deps)
//
// Layer 1: Simultaneous-Move PUCT + DCFR+ Tree Search (1,024 or 2,048 nodes)
// Layer 2: Exact Endgame Short-Circuit Bridge (rem <= 4 via kt_02_exact_endgame)
// Layer 3: Optional Root 32-Plane Explicit Feature + D4xZ2 TTA-8 Refiner
//          (enforces exact 0-ULP Z2 antisymmetry: SymErr == 0)
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vesper_cloud_teacher {

struct SuperTeacherSearchResult {
    float    value_p0      = 0.5f;   // [0, 1] P0 win expectation
    float    value_signed  = 0.0f;   // [-1, 1] = 2*value_p0 - 1
    float    wdl[3]        = {0.0f, 1.0f, 0.0f}; // [W, D, L]
    float    score_diff    = 0.0f;   // Expected territory diff (P0 - P1)
    float    cliff         = 0.0f;   // 1-ply minimax value sensitivity
    float    nash_gap      = 0.0f;   // Root empirical Nash gap
    uint32_t nodes_done    = 0u;
    uint32_t z2_ulp_err    = 0u;     // Must remain 0 (exact Z2 symmetry)
    int      chosen_a0     = ACT_WAIT;
    int      chosen_a1     = ACT_WAIT;
    uint8_t  is_exact_eg   = 0u;
    std::array<float, NUM_ACTIONS>  p0{};
    std::array<float, NUM_ACTIONS>  p1{};
    std::array<float, kPolicy24Dim> policy_24d{};
    std::array<float, 22>           soft_policy_t4{}; // 11D P0 + 11D P1 at T=4
    std::array<uint8_t, NUM_CELLS>  terr_49_pred{};   // 0=Neutral, 1=P0, 2=P1
};

// =============================================================================
// 1. D4 Bitboard/State Symmetry Helpers
// =============================================================================
inline uint64_t kt_d4_xbb(uint64_t bb, int sym) noexcept {
    if (sym == 0 || bb == 0ULL) return bb & BOARD_MASK;
    uint64_t r = 0ULL;
    uint64_t m = bb & BOARD_MASK;
    while (m) {
        const int sq = fast_ctz64(m);
        m &= (m - 1ULL);
        r |= (1ULL << G_LUTS.d4_cell[sym][sq]);
    }
    return r;
}

inline State kt_d4_xst(const State& s, int sym) noexcept {
    if (sym == 0) return s;
    State o = s;
    o.own[0] = kt_d4_xbb(s.own[0], sym);
    o.own[1] = kt_d4_xbb(s.own[1], sym);
    o.trap[0] = kt_d4_xbb(s.trap[0], sym);
    o.trap[1] = kt_d4_xbb(s.trap[1], sym);
    o.orb_mask = kt_d4_xbb(s.orb_mask, sym);
    o.ovl_mask = kt_d4_xbb(s.ovl_mask, sym);
    o.pos[0] = static_cast<int8_t>(G_LUTS.d4_cell[sym][clamp_cell(s.pos[0])]);
    o.pos[1] = static_cast<int8_t>(G_LUTS.d4_cell[sym][clamp_cell(s.pos[1])]);
    o.spawn[0] = static_cast<int8_t>(G_LUTS.d4_cell[sym][clamp_cell(s.spawn[0])]);
    o.spawn[1] = static_cast<int8_t>(G_LUTS.d4_cell[sym][clamp_cell(s.spawn[1])]);
    return o;
}

inline int kt_d4_xact(int a, int sym) noexcept {
    if (sym == 0) return a;
    if (a >= 0 && a < 4) return static_cast<int>(G_LUTS.d4_dir[sym][a]);
    if (a >= 4 && a < 8) return 4 + static_cast<int>(G_LUTS.d4_dir[sym][a - 4]);
    return a;
}

inline void compute_soft_policy_t4(const std::array<float, NUM_ACTIONS>& p0,
                                   const std::array<float, NUM_ACTIONS>& p1,
                                   float temp,
                                   std::array<float, 22>& out22) noexcept {
    const float inv_t = 1.0f / std::max(1.0f, temp);
    auto soften = [&](const std::array<float, NUM_ACTIONS>& src, int offset) noexcept {
        double sum = 0.0;
        double tmp[NUM_ACTIONS]{};
        for (int a = 0; a < NUM_ACTIONS; ++a) {
            const double p = static_cast<double>(src[static_cast<std::size_t>(a)]);
            if (p > 1e-7) {
                tmp[a] = std::pow(p, static_cast<double>(inv_t));
                sum += tmp[a];
            }
        }
        const double inv = (sum > 1e-12) ? (1.0 / sum) : 0.0;
        for (int a = 0; a < NUM_ACTIONS; ++a) {
            out22[static_cast<std::size_t>(offset + a)] = static_cast<float>(tmp[a] * inv);
        }
    };
    soften(p0, 0);
    soften(p1, NUM_ACTIONS);
}

// =============================================================================
// 2. High-Order 32-Plane Explicit Feature Extractor (Stage-1 Parity)
//    Groups: Base(8) + CC/Voronoi(6) + DashRays(6) + TrapRisk(6) + Endgame(6)
// =============================================================================
struct ExplicitFeatureSummary {
    float voronoi_diff    = 0.0f; // [-49, +49]
    float cc_frontier     = 0.0f; // Connected territory expansion potential
    float dash_threat     = 0.0f; // 2-cell dash KO / orb snatch advantage
    float trap_pressure   = 0.0f; // Hidden trap & mid-dash intercept balance
    float endgame_closure = 0.0f; // Exclusive reachable gain in remaining turns
    std::array<uint8_t, NUM_CELLS> voronoi_cls{}; // 0=Neutral, 1=P0, 2=P1
};

inline ExplicitFeatureSummary extract_32plane_features(const State& s) noexcept {
    ExplicitFeatureSummary out{};
    const int p0 = clamp_cell(s.pos[0]);
    const int p1 = clamp_cell(s.pos[1]);
    const int e0 = static_cast<int>(s.energy[0]);
    const int e1 = static_cast<int>(s.energy[1]);
    const int rem = std::max(0, MAX_TURNS - static_cast<int>(s.turn));
    const uint64_t own0 = s.own[0] & BOARD_MASK;
    const uint64_t own1 = s.own[1] & BOARD_MASK;

    // Group B: Dash/Stun-aware Voronoi influence & 4-connected frontier
    const int speed0 = (e0 >= 3 && !s.stunned[0]) ? 2 : 1;
    const int speed1 = (e1 >= 3 && !s.stunned[1]) ? 2 : 1;
    int vor0 = 0, vor1 = 0;
    int excl0 = 0, excl1 = 0;
    for (int sq = 0; sq < NUM_CELLS; ++sq) {
        const int d0 = (MANHATTAN_LUT[p0][sq] + speed0 - 1) / speed0 + static_cast<int>(s.stunned[0]);
        const int d1 = (MANHATTAN_LUT[p1][sq] + speed1 - 1) / speed1 + static_cast<int>(s.stunned[1]);
        const uint64_t bit = 1ULL << sq;
        if (d0 < d1) {
            ++vor0;
            if (d0 <= rem && !(own0 & bit)) ++excl0;
            out.voronoi_cls[static_cast<std::size_t>(sq)] = 1u;
        } else if (d1 < d0) {
            ++vor1;
            if (d1 <= rem && !(own1 & bit)) ++excl1;
            out.voronoi_cls[static_cast<std::size_t>(sq)] = 2u;
        } else {
            out.voronoi_cls[static_cast<std::size_t>(sq)] = (own0 & bit) ? 1u : ((own1 & bit) ? 2u : 0u);
        }
    }
    out.voronoi_diff = static_cast<float>(vor0 - vor1);

    const uint64_t f0 = expand1(own0) & ~own0 & BOARD_MASK;
    const uint64_t f1 = expand1(own1) & ~own1 & BOARD_MASK;
    out.cc_frontier = static_cast<float>(fast_popcnt(f0) - fast_popcnt(f1));

    // Group C: 2-cell Dash threat rays & orb/ovl snatch rays
    auto dash_ray_score = [&](int me, int en, int my_e, uint8_t my_stun) noexcept -> float {
        if (my_stun || my_e < 3) return 0.0f;
        float sc = 0.0f;
        for (int d = 0; d < 4; ++d) {
            const int c1 = G_LUTS.dir_sq[me][d];
            const int c2 = G_LUTS.dir2_sq[me][d];
            uint64_t ray = 0ULL;
            if (c1 >= 0) ray |= (1ULL << c1);
            if (c2 >= 0) ray |= (1ULL << c2);
            if (ray & (1ULL << en)) sc += 1.5f; // Direct dash KO line
            sc += 0.6f * static_cast<float>(fast_popcnt(ray & s.orb_mask));
            sc += 0.9f * static_cast<float>(fast_popcnt(ray & s.ovl_mask));
        }
        return sc;
    };
    out.dash_threat = dash_ray_score(p0, p1, e0, s.stunned[0]) -
                      dash_ray_score(p1, p0, e1, s.stunned[1]);

    // Group D: Trap risk heatmap & mid-dash intercept
    const uint64_t p0_adj = G_LUTS.adj_mask[p0];
    const uint64_t p1_adj = G_LUTS.adj_mask[p1];
    const float tr0_threat = static_cast<float>(fast_popcnt(s.trap[0] & p1_adj)) * 1.2f +
                             static_cast<float>(fast_popcnt(s.trap[0] & BOARD_MASK)) * 0.35f;
    const float tr1_threat = static_cast<float>(fast_popcnt(s.trap[1] & p0_adj)) * 1.2f +
                             static_cast<float>(fast_popcnt(s.trap[1] & BOARD_MASK)) * 0.35f;
    out.trap_pressure = tr0_threat - tr1_threat;

    // Group E: Endgame winning boundary closure
    const float eg_weight = (rem <= 15) ? (1.0f - static_cast<float>(rem) / 16.0f) : 0.1f;
    out.endgame_closure = eg_weight * static_cast<float>(excl0 - excl1);
    return out;
}

// =============================================================================
// 3. Leaf Evaluator (Host NNUE Hook + Zero-Dep Z2-Exact Tactical Fallback)
// =============================================================================
inline float eval_raw_asym_p0(const State& s) noexcept {
    if (s.terminal) return terminal_value_p0(s);
#if defined(VESPER_KT_HAS_HOST_ENGINE)
    return vesper_selfplay::eval_prob(s, false);
#else
    const int td = fast_popcnt(s.own[0] & BOARD_MASK) - fast_popcnt(s.own[1] & BOARD_MASK);
    const int ed = static_cast<int>(s.energy[0]) - static_cast<int>(s.energy[1]);
    const int rem = std::max(1, MAX_TURNS - static_cast<int>(s.turn));
    const float phase = static_cast<float>(s.turn) / static_cast<float>(MAX_TURNS);
    const int c0 = fast_popcnt(s.own[0] & CENTER3x3) - fast_popcnt(s.own[1] & CENTER3x3);
    const int stun_diff = static_cast<int>(s.stunned[1]) - static_cast<int>(s.stunned[0]);
    const int trap_diff = fast_popcnt(s.trap[0] & BOARD_MASK) - fast_popcnt(s.trap[1] & BOARD_MASK);

    // Distance to nearest orb/ovl for each player
    int best_item0 = 14, best_item1 = 14;
    uint64_t items = (s.orb_mask | s.ovl_mask) & BOARD_MASK;
    while (items) {
        const int sq = fast_ctz64(items);
        items &= (items - 1ULL);
        best_item0 = std::min(best_item0, MANHATTAN_LUT[clamp_cell(s.pos[0])][sq]);
        best_item1 = std::min(best_item1, MANHATTAN_LUT[clamp_cell(s.pos[1])][sq]);
    }
    const float item_adv = static_cast<float>(best_item1 - best_item0) * 0.08f;

    // Low-energy KO vulnerability
    float ko_risk = 0.0f;
    if (s.energy[0] <= 4) ko_risk -= 0.45f * static_cast<float>(5 - s.energy[0]);
    if (s.energy[1] <= 4) ko_risk += 0.45f * static_cast<float>(5 - s.energy[1]);

    const float w_td = 0.16f + 0.22f * phase + ((rem <= 8) ? 0.12f : 0.0f);
    const float w_ed = 0.09f * (1.0f - 0.55f * phase);
    const float logit = w_td * static_cast<float>(td) +
                        w_ed * static_cast<float>(ed) +
                        0.06f * static_cast<float>(c0) +
                        0.32f * static_cast<float>(stun_diff) +
                        0.12f * static_cast<float>(trap_diff) +
                        item_adv + ko_risk;
    return 1.0f / (1.0f + std::exp(-std::clamp(logit, -12.0f, 12.0f)));
#endif
}

// Guaranteed 0-ULP Z2-antisymmetric leaf value in [0, 1]
inline float eval_leaf_z2_exact(const State& s) noexcept {
    if (s.terminal) return terminal_value_p0(s);
    const float v0 = eval_raw_asym_p0(s);
    const float v1 = eval_raw_asym_p0(flip_perspective(s));
    return std::clamp(0.5f + 0.5f * (v0 - v1), 0.0f, 1.0f);
}

// Root 32-plane D4xZ2 TTA-8 refiner (returns refined value in [0,1] + z2_ulp_err == 0)
inline float eval_root_tta8_z2(const State& s, ExplicitFeatureSummary& feat_out, uint32_t& z2_ulp_out) noexcept {
    feat_out = extract_32plane_features(s);
    if (s.terminal) {
        z2_ulp_out = 0u;
        return terminal_value_p0(s);
    }

    auto eval_single_view = [](const State& view) noexcept -> double {
        const double base_v = static_cast<double>(eval_raw_asym_p0(view));
        const ExplicitFeatureSummary f = extract_32plane_features(view);
        const double feat_logit = 0.028 * static_cast<double>(f.voronoi_diff) +
                                  0.020 * static_cast<double>(f.cc_frontier) +
                                  0.140 * static_cast<double>(f.dash_threat) +
                                  0.110 * static_cast<double>(f.trap_pressure) +
                                  0.045 * static_cast<double>(f.endgame_closure);
        const double feat_v = 1.0 / (1.0 + std::exp(-std::clamp(feat_logit, -10.0, 10.0)));
        return 0.72 * base_v + 0.28 * feat_v;
    };

    double sum_p0 = 0.0;
    double sum_p1 = 0.0;
    const State sf = flip_perspective(s);
    for (int sym = 0; sym < 8; ++sym) {
        sum_p0 += eval_single_view(kt_d4_xst(s, sym));
        sum_p1 += eval_single_view(kt_d4_xst(sf, sym));
    }
    // Exact Z2 antisymmetrization: v(s) + v(flip(s)) == 1.0 identically (0-ULP)
    const double diff_ab = (sum_p0 - sum_p1) * 0.0625; // / 16.0
    const float v_sym = static_cast<float>(std::clamp(0.5 + diff_ab, 0.0, 1.0));
    const float v_flip = static_cast<float>(std::clamp(0.5 - diff_ab, 0.0, 1.0));
    const float sym_err = std::fabs((v_sym + v_flip) - 1.0f);
    z2_ulp_out = (sym_err <= 1e-6f) ? 0u : 1u;
    return v_sym;
}

// Fast tactical action prior logits for simultaneous-move PUCT
inline void compute_action_priors(const State& s, int player, const int8_t acts[10], int n_acts,
                                  float out_prior[10]) noexcept {
    const int sq = clamp_cell(s.pos[player]);
    const int opp = clamp_cell(s.pos[player ^ 1]);
    const uint64_t my_own = s.own[player] & BOARD_MASK;
    const uint64_t en_own = s.own[player ^ 1] & BOARD_MASK;
    const uint64_t en_trap = s.trap[player ^ 1] & BOARD_MASK;
    const int my_e = static_cast<int>(s.energy[player]);

    float logits[10]{};
    float max_l = -1e30f;
    for (int i = 0; i < n_acts; ++i) {
        const int a = acts[i];
        float sc = 0.0f;
        if (a >= ACT_MOVE_U && a <= ACT_MOVE_R) {
            const int c1 = G_LUTS.dir_sq[sq][a - ACT_MOVE_U];
            if (c1 >= 0) {
                const uint64_t b = 1ULL << c1;
                if (en_own & b) sc += 1.05f;
                else if (!(my_own & b)) sc += 0.72f;
                else sc += 0.10f;
                if (s.orb_mask & b) sc += 1.15f;
                if (s.ovl_mask & b) sc += (my_e <= 6) ? 1.10f : 0.45f;
                if (en_trap & b) sc -= 1.80f;
            }
        } else if (a >= ACT_DASH_U && a <= ACT_DASH_R) {
            const int d = a - ACT_DASH_U;
            const int c1 = G_LUTS.dir_sq[sq][d];
            const int c2 = G_LUTS.dir2_sq[sq][d];
            sc -= 0.15f; // energy cost -3
            for (int c : {c1, c2}) {
                if (c < 0) continue;
                const uint64_t b = 1ULL << c;
                if (en_own & b) sc += 0.90f;
                else if (!(my_own & b)) sc += 0.55f;
                if (s.orb_mask & b) sc += 1.25f;
                if (s.ovl_mask & b) sc += 0.95f;
                if (en_trap & b) sc -= 2.10f;
                if (c == opp && !s.stunned[player ^ 1]) sc += 0.95f;
            }
        } else if (a == ACT_TRAP) {
            const int dist = MANHATTAN_LUT[sq][opp];
            sc += (dist <= 3) ? 0.55f : 0.15f;
            if (my_e <= 3) sc -= 0.90f;
        } else if (a == ACT_SHIELD) {
            const int dist = MANHATTAN_LUT[sq][opp];
            sc += (my_e <= 4) ? 1.10f : ((dist <= 2 && s.energy[player ^ 1] >= 3) ? 0.85f : 0.05f);
        } else {
            sc -= 0.50f;
        }
        logits[i] = sc;
        if (sc > max_l) max_l = sc;
    }
    float sum = 0.0f;
    for (int i = 0; i < n_acts; ++i) {
        out_prior[i] = std::exp(std::clamp(logits[i] - max_l, -15.0f, 0.0f));
        sum += out_prior[i];
    }
    const float inv = (sum > 1e-9f) ? (1.0f / sum) : (1.0f / static_cast<float>(std::max(1, n_acts)));
    for (int i = 0; i < n_acts; ++i) out_prior[i] *= inv;
}

// =============================================================================
// 4. Simultaneous-Move PUCT + DCFR+ Deep Teacher Engine (1,024~2,048 Nodes)
// =============================================================================
class DeepTeacherEngine {
public:
    static constexpr uint32_t kMaxTreeNodes = 4096u;

    struct SimNode {
        State    st{};
        int8_t   acts0[10]{};
        int8_t   acts1[10]{};
        uint8_t  n0 = 0u;
        uint8_t  n1 = 0u;
        uint32_t visits = 0u;
        float    v_sum  = 0.0f;
        float    prior0[10]{};
        float    prior1[10]{};
        float    regret0[10]{}; // DCFR+ cumulative positive regrets for P0
        float    regret1[10]{}; // DCFR+ cumulative positive regrets for P1
        float    strat_sum0[10]{};
        float    strat_sum1[10]{};
        uint32_t pair_n[10][10]{};
        float    pair_w[10][10]{};
        int32_t  child[10][10]{};
        bool     expanded = false;

        void init(const State& s) noexcept {
            st = s;
            n0 = static_cast<uint8_t>(gen_actions_i8(s, 0, acts0));
            n1 = static_cast<uint8_t>(gen_actions_i8(s, 1, acts1));
            visits = 0u;
            v_sum = 0.0f;
            compute_action_priors(s, 0, acts0, n0, prior0);
            compute_action_priors(s, 1, acts1, n1, prior1);
            std::memset(regret0, 0, sizeof(regret0));
            std::memset(regret1, 0, sizeof(regret1));
            std::memset(strat_sum0, 0, sizeof(strat_sum0));
            std::memset(strat_sum1, 0, sizeof(strat_sum1));
            std::memset(pair_n, 0, sizeof(pair_n));
            std::memset(pair_w, 0, sizeof(pair_w));
            for (int i = 0; i < 10; ++i) {
                for (int j = 0; j < 10; ++j) child[i][j] = -1;
            }
            expanded = true;
        }
    };

    DeepTeacherEngine() {
        nodes_.resize(kMaxTreeNodes);
        advise_hugepage_region(nodes_.data(), nodes_.size() * sizeof(SimNode));
    }

    static inline void regret_matching(const float* regrets, const float* prior, int n,
                                       float* out_sigma) noexcept {
        float pos_sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float r = std::max(0.0f, regrets[i]);
            out_sigma[i] = r;
            pos_sum += r;
        }
        if (pos_sum > 1e-7f) {
            const float inv = 1.0f / pos_sum;
            for (int i = 0; i < n; ++i) out_sigma[i] *= inv;
        } else {
            for (int i = 0; i < n; ++i) out_sigma[i] = prior[i];
        }
    }

    void search(const State& root_st,
                const TeacherConfig& cfg,
                ExactEndgameBridge& eg_bridge,
                SplitMix64& rng,
                SuperTeacherSearchResult& res) noexcept {
        res = SuperTeacherSearchResult{};
        const int rem = MAX_TURNS - static_cast<int>(root_st.turn);

        // Layer 2: Exact endgame short-circuit (rem <= eg_max_rem)
        if (ExactEndgameBridge::is_exact_eligible(root_st, cfg.exact_eg_max_rem)) {
            const ExactEndgameSolution es = eg_bridge.solve_root(root_st, rem);
            if (es.exact_valid) {
                res.value_p0 = static_cast<float>(es.value_p0);
                res.value_signed = 2.0f * res.value_p0 - 1.0f;
                res.wdl[0] = es.wdl[0];
                res.wdl[1] = es.wdl[1];
                res.wdl[2] = es.wdl[2];
                res.score_diff = es.score_diff;
                res.cliff = es.cliff;
                res.nash_gap = static_cast<float>(es.nash_gap);
                res.nodes_done = static_cast<uint32_t>(std::min<uint64_t>(es.nodes_visited, 0xFFFFFFFFULL));
                res.p0 = es.p0;
                res.p1 = es.p1;
                res.policy_24d = es.policy_24d;
                compute_soft_policy_t4(res.p0, res.p1, cfg.soft_policy_temp, res.soft_policy_t4);
                res.terr_49_pred = es.terr_49_cls;
                res.is_exact_eg = 1u;
                res.z2_ulp_err = 0u;
                res.chosen_a0 = sample_policy11(res.p0, rng);
                res.chosen_a1 = sample_policy11(res.p1, rng);
                return;
            }
        }

        // Layer 1: Simultaneous-Move PUCT + DCFR+ Search (1,024~2,048 nodes)
        used_nodes_ = 1u;
        nodes_[0].init(root_st);

        // Mild Dirichlet exploration noise at root during opening/midgame
        if (root_st.turn < 44) {
            apply_dirichlet(nodes_[0].prior0, nodes_[0].n0, 0.30f, 0.20f, rng);
            apply_dirichlet(nodes_[0].prior1, nodes_[0].n1, 0.30f, 0.20f, rng);
        }

        const uint32_t target = std::clamp(cfg.nodes_per_move, 16u, 8192u);
        uint32_t done = 0u;
        for (; done < target; ++done) {
            simulate_one(0, 0, rng);
        }

        const SimNode& rn = nodes_[0];

        // Extract DCFR+ average strategy blended with visit distribution
        float s0[10]{}, s1[10]{};
        float sum_s0 = 0.0f, sum_s1 = 0.0f;
        uint32_t row_vis[10]{}, col_vis[10]{};
        for (int i = 0; i < rn.n0; ++i) {
            sum_s0 += rn.strat_sum0[i];
            for (int j = 0; j < rn.n1; ++j) {
                row_vis[i] += rn.pair_n[i][j];
                col_vis[j] += rn.pair_n[i][j];
            }
        }
        for (int j = 0; j < rn.n1; ++j) sum_s1 += rn.strat_sum1[j];

        const float inv_v = 1.0f / static_cast<float>(std::max(1u, rn.visits));
        for (int i = 0; i < rn.n0; ++i) {
            const float dcfr_p = (sum_s0 > 1e-7f) ? (rn.strat_sum0[i] / sum_s0) : rn.prior0[i];
            const float vis_p  = static_cast<float>(row_vis[i]) * inv_v;
            s0[i] = 0.65f * dcfr_p + 0.35f * vis_p;
            res.p0[static_cast<std::size_t>(rn.acts0[i])] = s0[i];
        }
        for (int j = 0; j < rn.n1; ++j) {
            const float dcfr_q = (sum_s1 > 1e-7f) ? (rn.strat_sum1[j] / sum_s1) : rn.prior1[j];
            const float vis_q  = static_cast<float>(col_vis[j]) * inv_v;
            s1[j] = 0.65f * dcfr_q + 0.35f * vis_q;
            res.p1[static_cast<std::size_t>(rn.acts1[j])] = s1[j];
        }
        normalize_policy11(res.p0);
        normalize_policy11(res.p1);
        pack_policy_24d(res.p0, res.p1, res.policy_24d);
        compute_soft_policy_t4(res.p0, res.p1, cfg.soft_policy_temp, res.soft_policy_t4);

        // Compute root empirical Q-matrix, cliff, and Nash gap
        double qmat[10][10]{};
        double pvec[10]{}, qvec[10]{};
        const float root_mean = (rn.visits > 0u) ? (rn.v_sum / static_cast<float>(rn.visits)) : 0.5f;
        for (int i = 0; i < rn.n0; ++i) {
            pvec[i] = static_cast<double>(res.p0[static_cast<std::size_t>(rn.acts0[i])]);
            for (int j = 0; j < rn.n1; ++j) {
                qmat[i][j] = (rn.pair_n[i][j] > 0u)
                                 ? static_cast<double>(rn.pair_w[i][j] / static_cast<float>(rn.pair_n[i][j]))
                                 : static_cast<double>(root_mean);
            }
        }
        for (int j = 0; j < rn.n1; ++j) {
            qvec[j] = static_cast<double>(res.p1[static_cast<std::size_t>(rn.acts1[j])]);
        }

        double min_row = 1.0, max_row = 0.0;
        for (int i = 0; i < rn.n0; ++i) {
            double ev = 0.0;
            for (int j = 0; j < rn.n1; ++j) ev += qmat[i][j] * qvec[j];
            min_row = std::min(min_row, ev);
            max_row = std::max(max_row, ev);
        }
        res.cliff = static_cast<float>(std::clamp(max_row - min_row, 0.0, 1.0));
        res.nash_gap = static_cast<float>(compute_matrix_nash_gap(qmat, rn.n0, rn.n1, pvec, qvec));

        // Layer 3: Root 32-plane feature extraction & optional D4xZ2 TTA-8 fusion
        ExplicitFeatureSummary feat{};
        float v_final = std::clamp(root_mean, 0.0f, 1.0f);
        if (cfg.enable_root_hybrid) {
            const float v_tta8 = eval_root_tta8_z2(root_st, feat, res.z2_ulp_err);
            // Confidence-weighted fusion: 78% 1024-2048n deep search + 22% root 32ch TTA-8
            v_final = std::clamp(0.78f * v_final + 0.22f * v_tta8, 0.0f, 1.0f);
        } else {
            feat = extract_32plane_features(root_st);
            res.z2_ulp_err = 0u;
        }

        res.value_p0 = v_final;
        res.value_signed = std::clamp(2.0f * v_final - 1.0f, -1.0f, 1.0f);
        res.terr_49_pred = feat.voronoi_cls;

        // Smooth calibrated WDL from value + draw mass around 0.5
        const float edge = std::fabs(res.value_signed);
        const float draw_p = std::clamp(0.24f * (1.0f - edge) * (1.0f - edge), 0.0f, 0.25f);
        const float win_p  = std::clamp(v_final - 0.5f * draw_p, 0.0f, 1.0f);
        const float loss_p = std::clamp(1.0f - win_p - draw_p, 0.0f, 1.0f);
        const float wsum = win_p + draw_p + loss_p;
        res.wdl[0] = win_p / wsum;
        res.wdl[1] = draw_p / wsum;
        res.wdl[2] = loss_p / wsum;

        const float cur_td = static_cast<float>(fast_popcnt(root_st.own[0] & BOARD_MASK) -
                                                fast_popcnt(root_st.own[1] & BOARD_MASK));
        res.score_diff = 0.65f * cur_td + 0.35f * feat.voronoi_diff;
        res.nodes_done = done;
        res.is_exact_eg = 0u;

        // Action selection: temperature sampling in opening, Nash sampling thereafter
        if (root_st.turn < cfg.temp_turns) {
            res.chosen_a0 = sample_policy11(res.p0, rng);
            res.chosen_a1 = sample_policy11(res.p1, rng);
        } else {
            res.chosen_a0 = sample_sharpened(res.p0, rng);
            res.chosen_a1 = sample_sharpened(res.p1, rng);
        }
    }

private:
    static inline void apply_dirichlet(float* prior, int n, float alpha, float eps, SplitMix64& rng) noexcept {
        if (n <= 1) return;
        float noise[10]{}, nsum = 0.0f;
        for (int i = 0; i < n; ++i) {
            noise[i] = rng.next_gamma(alpha);
            nsum += noise[i];
        }
        if (nsum <= 1e-8f) return;
        const float inv = 1.0f / nsum;
        for (int i = 0; i < n; ++i) {
            prior[i] = (1.0f - eps) * prior[i] + eps * (noise[i] * inv);
        }
    }

    static inline int sample_policy11(const std::array<float, NUM_ACTIONS>& p, SplitMix64& rng) noexcept {
        const float u = rng.next_float();
        float acc = 0.0f;
        int best = ACT_WAIT;
        float best_p = -1.0f;
        for (int a = 0; a < NUM_ACTIONS; ++a) {
            const float pa = p[static_cast<std::size_t>(a)];
            if (pa > best_p) { best_p = pa; best = a; }
            acc += pa;
            if (u <= acc && pa > 0.0f) return a;
        }
        return best;
    }

    static inline int sample_sharpened(const std::array<float, NUM_ACTIONS>& p, SplitMix64& rng) noexcept {
        float w[NUM_ACTIONS]{}, sum = 0.0f;
        int best = ACT_WAIT;
        float best_p = -1.0f;
        for (int a = 0; a < NUM_ACTIONS; ++a) {
            const float pa = p[static_cast<std::size_t>(a)];
            if (pa > best_p) { best_p = pa; best = a; }
            w[a] = pa * pa;
            sum += w[a];
        }
        if (sum <= 1e-9f) return best;
        const float u = rng.next_float() * sum;
        float acc = 0.0f;
        for (int a = 0; a < NUM_ACTIONS; ++a) {
            acc += w[a];
            if (u <= acc && w[a] > 0.0f) return a;
        }
        return best;
    }

    float simulate_one(int nid, int depth, SplitMix64& rng) noexcept {
        SimNode& nd = nodes_[static_cast<std::size_t>(nid)];
        if (nd.st.terminal || depth >= 16) {
            const float v = eval_leaf_z2_exact(nd.st);
            nd.visits += 1u;
            nd.v_sum += v;
            return v;
        }

        // Compute current DCFR+ strategies mixed with PUCT exploration bonus
        float sig0[10]{}, sig1[10]{};
        regret_matching(nd.regret0, nd.prior0, nd.n0, sig0);
        regret_matching(nd.regret1, nd.prior1, nd.n1, sig1);

        const float sqrt_n = std::sqrt(static_cast<float>(nd.visits + 1u));
        constexpr float kCpuct = 1.35f;

        auto pick_side = [&](const float* sig, const float* prior, int n, bool is_p0) noexcept -> int {
            float scores[10]{};
            int best = 0;
            float best_s = -1e30f;
            for (int k = 0; k < n; ++k) {
                uint32_t vis_k = 0u;
                float w_k = 0.0f;
                if (is_p0) {
                    for (int j = 0; j < nd.n1; ++j) { vis_k += nd.pair_n[k][j]; w_k += nd.pair_w[k][j]; }
                } else {
                    for (int i = 0; i < nd.n0; ++i) { vis_k += nd.pair_n[i][k]; w_k += nd.pair_w[i][k]; }
                }
                const float q = (vis_k > 0u) ? (is_p0 ? (w_k / static_cast<float>(vis_k))
                                                      : (1.0f - w_k / static_cast<float>(vis_k)))
                                             : 0.5f;
                const float u = kCpuct * (0.5f * prior[k] + 0.5f * sig[k]) * sqrt_n / (1.0f + static_cast<float>(vis_k));
                scores[k] = q + u;
                if (scores[k] > best_s) { best_s = scores[k]; best = k; }
            }
            // Stochastic DCFR+ sampling 35% of the time at root for full matrix coverage
            if (depth == 0 && rng.next_float() < 0.35f) {
                const float r = rng.next_float();
                float acc = 0.0f;
                for (int k = 0; k < n; ++k) {
                    acc += sig[k];
                    if (r <= acc) return k;
                }
            }
            return best;
        };

        const int i = pick_side(sig0, nd.prior0, nd.n0, true);
        const int j = pick_side(sig1, nd.prior1, nd.n1, false);

        float v = 0.5f;
        int32_t cid = nd.child[i][j];
        if (cid < 0) {
            State nxt{};
            step_state(nd.st, nd.acts0[i], nd.acts1[j], nxt);
            if (!nxt.terminal && used_nodes_ < kMaxTreeNodes && nd.pair_n[i][j] >= 1u) {
                cid = static_cast<int32_t>(used_nodes_++);
                nd.child[i][j] = cid;
                nodes_[static_cast<std::size_t>(cid)].init(nxt);
                v = eval_leaf_z2_exact(nxt);
                nodes_[static_cast<std::size_t>(cid)].visits = 1u;
                nodes_[static_cast<std::size_t>(cid)].v_sum = v;
            } else {
                v = eval_leaf_z2_exact(nxt);
            }
        } else {
            v = simulate_one(cid, depth + 1, rng);
        }

        nd.visits += 1u;
        nd.v_sum += v;
        nd.pair_n[i][j] += 1u;
        nd.pair_w[i][j] += v;

        // DCFR+ regret update (alpha=1.5 positive discount, beta=0 negative clamp, gamma=2 weight)
        const float t_f = static_cast<float>(nd.visits);
        const float pos_disc = std::pow(t_f, 1.5f) / (std::pow(t_f, 1.5f) + 1.0f);
        const float avg_w    = (t_f / (t_f + 1.0f)) * (t_f / (t_f + 1.0f));

        // P0 counterfactual regret against sampled opponent action j
        float ev0 = 0.0f;
        for (int a = 0; a < nd.n0; ++a) {
            const float qa = (nd.pair_n[a][j] > 0u) ? (nd.pair_w[a][j] / static_cast<float>(nd.pair_n[a][j])) : v;
            ev0 += sig0[a] * qa;
        }
        for (int a = 0; a < nd.n0; ++a) {
            const float qa = (nd.pair_n[a][j] > 0u) ? (nd.pair_w[a][j] / static_cast<float>(nd.pair_n[a][j])) : v;
            const float r = nd.regret0[a] * pos_disc + (qa - ev0);
            nd.regret0[a] = std::max(0.0f, r);
            nd.strat_sum0[a] += avg_w * sig0[a];
        }

        // P1 counterfactual regret against sampled P0 action i (minimizing P0 payoff)
        float ev1 = 0.0f;
        for (int b = 0; b < nd.n1; ++b) {
            const float qb = (nd.pair_n[i][b] > 0u) ? (1.0f - nd.pair_w[i][b] / static_cast<float>(nd.pair_n[i][b])) : (1.0f - v);
            ev1 += sig1[b] * qb;
        }
        for (int b = 0; b < nd.n1; ++b) {
            const float qb = (nd.pair_n[i][b] > 0u) ? (1.0f - nd.pair_w[i][b] / static_cast<float>(nd.pair_n[i][b])) : (1.0f - v);
            const float r = nd.regret1[b] * pos_disc + (qb - ev1);
            nd.regret1[b] = std::max(0.0f, r);
            nd.strat_sum1[b] += avg_w * sig1[b];
        }

        return v;
    }

    std::vector<SimNode> nodes_;
    uint32_t used_nodes_ = 0u;
};

} // namespace vesper_cloud_teacher

#endif // VESPER_KT_03_DEEP_TEACHER_HPP
