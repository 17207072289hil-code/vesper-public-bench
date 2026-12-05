#pragma once
namespace vesper_selfplay {
inline bool states_equal_exact(const State& a, const State& b) noexcept {
    return a.own[0] == b.own[0] && a.own[1] == b.own[1] &&
           a.trap[0] == b.trap[0] && a.trap[1] == b.trap[1] &&
           a.orb_mask == b.orb_mask && a.ovl_mask == b.ovl_mask &&
           a.energy[0] == b.energy[0] && a.energy[1] == b.energy[1] &&
           a.pos[0] == b.pos[0] && a.pos[1] == b.pos[1] &&
           a.spawn[0] == b.spawn[0] && a.spawn[1] == b.spawn[1] &&
           a.stunned[0] == b.stunned[0] && a.stunned[1] == b.stunned[1] &&
           a.turn == b.turn && a.terminal == b.terminal;
}

struct ExactMatrixSol {
    double value = 0.5; // P0 perspective in [0, 1]
    std::array<float, NUM_ACTIONS> p0{};
    std::array<float, NUM_ACTIONS> p1{};
};

inline void solve_simplex_exact_01(const double sub[10][10], int r, int c,
                                   double& out_val, double out_p[10], double out_q[10]) noexcept {
    constexpr double kEps = 1e-12;
    const double shift = 2.0; // sub entries are in [0, 1], so shifted >= 2.0
    const int nvars = c + r;
    const int rhs = nvars;
    double tab[11][21]{};
    int basis[10]{};
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < c; ++j) tab[i][j] = sub[i][j] + shift;
        tab[i][c + i] = 1.0;
        tab[i][rhs] = 1.0;
        basis[i] = c + i;
    }
    for (int j = 0; j < c; ++j) tab[r][j] = -1.0;

    for (int iter = 0; iter < 1500; ++iter) {
        int enter = -1;
        for (int j = 0; j < nvars; ++j) {
            if (tab[r][j] < -kEps) { enter = j; break; }
        }
        if (enter < 0) break;
        int leave = -1;
        double best_ratio = std::numeric_limits<double>::infinity();
        for (int i = 0; i < r; ++i) {
            const double a = tab[i][enter];
            if (a > kEps) {
                const double ratio = tab[i][rhs] / a;
                if (ratio < best_ratio - kEps ||
                    (std::abs(ratio - best_ratio) <= kEps && (leave < 0 || basis[i] < basis[leave]))) {
                    best_ratio = ratio;
                    leave = i;
                }
            }
        }
        if (leave < 0) break;
        const double inv_piv = 1.0 / tab[leave][enter];
        for (int j = 0; j <= rhs; ++j) tab[leave][j] *= inv_piv;
        for (int i = 0; i <= r; ++i) {
            if (i == leave) continue;
            const double f = tab[i][enter];
            if (std::abs(f) > 0.0) {
                for (int j = 0; j <= rhs; ++j) tab[i][j] -= f * tab[leave][j];
                tab[i][enter] = 0.0;
            }
        }
        basis[leave] = enter;
    }

    double y[10]{}, x[10]{};
    double sum_y = 0.0, sum_x = 0.0;
    for (int i = 0; i < r; ++i) {
        if (basis[i] < c) y[basis[i]] = std::max(0.0, tab[i][rhs]);
        x[i] = std::max(0.0, tab[r][c + i]);
        sum_x += x[i];
    }
    for (int j = 0; j < c; ++j) sum_y += y[j];
    const double z_opt = (sum_y > kEps) ? sum_y : 1.0;
    out_val = std::clamp((1.0 / z_opt) - shift, 0.0, 1.0);
    for (int i = 0; i < r; ++i) out_p[i] = (sum_x > kEps) ? (x[i] / sum_x) : (1.0 / r);
    for (int j = 0; j < c; ++j) out_q[j] = (sum_y > kEps) ? (y[j] / sum_y) : (1.0 / c);
}

inline void solve_matrix_exact_01(const double mat[10][10], int R, int C,
                                  const int8_t row_acts[10], const int8_t col_acts[10],
                                  bool need_policy, ExactMatrixSol& sol) noexcept {
    constexpr double kTol = 1e-11;
    sol.p0.fill(0.0f);
    sol.p1.fill(0.0f);

    double maximin = -1e9;
    int best_r = 0;
    for (int i = 0; i < R; ++i) {
        double rmin = mat[i][0];
        for (int j = 1; j < C; ++j) if (mat[i][j] < rmin) rmin = mat[i][j];
        if (rmin > maximin) { maximin = rmin; best_r = i; }
    }
    double minimax = 1e9;
    int best_c = 0;
    for (int j = 0; j < C; ++j) {
        double cmax = mat[0][j];
        for (int i = 1; i < R; ++i) if (mat[i][j] > cmax) cmax = mat[i][j];
        if (cmax < minimax) { minimax = cmax; best_c = j; }
    }
    if (minimax - maximin <= kTol) {
        sol.value = 0.5 * (maximin + minimax);
        if (need_policy) {
            sol.p0[row_acts[best_r]] = 1.0f;
            sol.p1[col_acts[best_c]] = 1.0f;
        }
        return;
    }

    int act_r[10], act_c[10];
    int nr = R, nc = C;
    for (int i = 0; i < R; ++i) act_r[i] = i;
    for (int j = 0; j < C; ++j) act_c[j] = j;

    bool changed = true;
    while (changed && nr > 1 && nc > 1) {
        changed = false;
        for (int a = 0; a < nr && nr > 1; ++a) {
            const int ri = act_r[a];
            bool dom = false;
            for (int b = 0; b < nr; ++b) {
                if (a == b) continue;
                const int rk = act_r[b];
                bool ge_all = true;
                for (int c_idx = 0; c_idx < nc; ++c_idx) {
                    if (mat[rk][act_c[c_idx]] + kTol < mat[ri][act_c[c_idx]]) { ge_all = false; break; }
                }
                if (ge_all) { dom = true; break; }
            }
            if (dom) { act_r[a] = act_r[--nr]; --a; changed = true; }
        }
        for (int a = 0; a < nc && nc > 1; ++a) {
            const int cj = act_c[a];
            bool dom = false;
            for (int b = 0; b < nc; ++b) {
                if (a == b) continue;
                const int cl = act_c[b];
                bool le_all = true;
                for (int r_idx = 0; r_idx < nr; ++r_idx) {
                    if (mat[act_r[r_idx]][cl] - kTol > mat[act_r[r_idx]][cj]) { le_all = false; break; }
                }
                if (le_all) { dom = true; break; }
            }
            if (dom) { act_c[a] = act_c[--nc]; --a; changed = true; }
        }
    }

    if (nr == 1 || nc == 1) {
        int pr = act_r[0], pc = act_c[0];
        if (nr == 1) {
            double best = mat[pr][act_c[0]];
            for (int j = 1; j < nc; ++j) if (mat[pr][act_c[j]] < best) { best = mat[pr][act_c[j]]; pc = act_c[j]; }
        } else {
            double best = mat[act_r[0]][pc];
            for (int i = 1; i < nr; ++i) if (mat[act_r[i]][pc] > best) { best = mat[act_r[i]][pc]; pr = act_r[i]; }
        }
        sol.value = mat[pr][pc];
        if (need_policy) {
            sol.p0[row_acts[pr]] = 1.0f;
            sol.p1[col_acts[pc]] = 1.0f;
        }
        return;
    }

    double sub[10][10]{};
    for (int i = 0; i < nr; ++i)
        for (int j = 0; j < nc; ++j)
            sub[i][j] = mat[act_r[i]][act_c[j]];

    double sub_p[10]{}, sub_q[10]{};
    if (nr == 2 && nc == 2) {
        const double a = sub[0][0], b = sub[0][1], c = sub[1][0], d = sub[1][1];
        const double denom = a - b - c + d;
        if (std::abs(denom) > kTol) {
            const double p0 = (d - c) / denom;
            const double q0 = (d - b) / denom;
            if (p0 >= -kTol && p0 <= 1.0 + kTol && q0 >= -kTol && q0 <= 1.0 + kTol) {
                sub_p[0] = std::clamp(p0, 0.0, 1.0);
                sub_p[1] = 1.0 - sub_p[0];
                sub_q[0] = std::clamp(q0, 0.0, 1.0);
                sub_q[1] = 1.0 - sub_q[0];
                sol.value = std::clamp((a * d - b * c) / denom, 0.0, 1.0);
                if (need_policy) {
                    for (int i = 0; i < nr; ++i) sol.p0[row_acts[act_r[i]]] = static_cast<float>(sub_p[i]);
                    for (int j = 0; j < nc; ++j) sol.p1[col_acts[act_c[j]]] = static_cast<float>(sub_q[j]);
                }
                return;
            }
        }
    }

    solve_simplex_exact_01(sub, nr, nc, sol.value, sub_p, sub_q);
    if (need_policy) {
        for (int i = 0; i < nr; ++i) sol.p0[row_acts[act_r[i]]] = static_cast<float>(sub_p[i]);
        for (int j = 0; j < nc; ++j) sol.p1[col_acts[act_c[j]]] = static_cast<float>(sub_q[j]);
    }
}

// Per-thread collision-free Exact Rem1-Rem3 solver
class ExactEndgameSolver {
public:
    struct TTEntry {
        uint32_t epoch = 0u;
        State key{};
        double val = 0.5;
    };

    explicit ExactEndgameSolver(std::size_t tt_pow2 = (1u << 16))
        : table_(tt_pow2), mask_(static_cast<uint32_t>(tt_pow2 - 1u)), epoch_(1u) {}

    uint64_t nodes_visited = 0ULL;

    void clear_fast() noexcept {
        ++epoch_;
        if (epoch_ == 0u) {
            for (auto& e : table_) e.epoch = 0u;
            epoch_ = 1u;
        }
    }

    static inline bool exact_locked_outcome(const State& s, int rem, double& out_v) noexcept {
        if (s.terminal) { out_v = static_cast<double>(terminal_value_p0(s)); return true; }
        // Max energy drain per turn <= 14; max territory diff swing <= 5 per turn
        if (s.energy[0] > 15 * rem && s.energy[1] > 15 * rem) {
            const int diff = fast_popcnt(s.own[0] & BOARD_MASK) - fast_popcnt(s.own[1] & BOARD_MASK);
            if (diff > 5 * rem) { out_v = 1.0; return true; }
            if (diff < -5 * rem) { out_v = 0.0; return true; }
        }
        return false;
    }

    double solve_value(const State& s, int rem) noexcept {
        if (s.terminal || rem <= 0) return static_cast<double>(terminal_value_p0(s));
        double locked = 0.5;
        if (exact_locked_outcome(s, rem, locked)) return locked;

        const uint64_t h = vesper5::zobrist::hash_state(s);
        const uint32_t idx = static_cast<uint32_t>(h) & mask_;
        for (uint32_t p = 0u; p < 8u; ++p) {
            const TTEntry& e = table_[(idx + p) & mask_];
            if (e.epoch != epoch_) break;
            if (states_equal_exact(e.key, s)) return e.val;
        }
        ++nodes_visited;

        int8_t a0[10], a1[10];
        const int n0 = gen_actions_i8(s, 0, a0);
        const int n1 = gen_actions_i8(s, 1, a1);
        double mat[10][10]{};
        State nxt{};
        for (int i = 0; i < n0; ++i) {
            double row_min = 1.0;
            for (int j = 0; j < n1; ++j) {
                step_state(s, a0[i], a1[j], nxt);
                mat[i][j] = (rem == 1 || nxt.terminal)
                    ? static_cast<double>(terminal_value_p0(nxt))
                    : solve_value(nxt, rem - 1);
                if (mat[i][j] < row_min) row_min = mat[i][j];
            }
            if (row_min >= 1.0 - 1e-11) {
                store_tt(s, idx, 1.0);
                return 1.0;
            }
        }
        ExactMatrixSol sol{};
        solve_matrix_exact_01(mat, n0, n1, a0, a1, false, sol);
        store_tt(s, idx, sol.value);
        return sol.value;
    }

    ExactMatrixSol solve_root(const State& root, int rem) noexcept {
        clear_fast();
        nodes_visited = 1ULL;
        ExactMatrixSol sol{};
        if (root.terminal || rem <= 0) {
            sol.value = static_cast<double>(terminal_value_p0(root));
            sol.p0[ACT_WAIT] = 1.0f;
            sol.p1[ACT_WAIT] = 1.0f;
            return sol;
        }
        int8_t a0[10], a1[10];
        const int n0 = gen_actions_i8(root, 0, a0);
        const int n1 = gen_actions_i8(root, 1, a1);
        double mat[10][10]{};
        State nxt{};
        for (int i = 0; i < n0; ++i) {
            for (int j = 0; j < n1; ++j) {
                step_state(root, a0[i], a1[j], nxt);
                mat[i][j] = (rem == 1 || nxt.terminal)
                    ? static_cast<double>(terminal_value_p0(nxt))
                    : solve_value(nxt, rem - 1);
            }
        }
        solve_matrix_exact_01(mat, n0, n1, a0, a1, true, sol);
        return sol;
    }

private:
    inline void store_tt(const State& s, uint32_t idx, double val) noexcept {
        for (uint32_t p = 0u; p < 8u; ++p) {
            TTEntry& e = table_[(idx + p) & mask_];
            if (e.epoch != epoch_ || states_equal_exact(e.key, s)) {
                e.epoch = epoch_;
                e.key = s;
                e.val = val;
                return;
            }
        }
        TTEntry& e = table_[idx];
        e.epoch = epoch_;
        e.key = s;
        e.val = val;
    }

    std::vector<TTEntry> table_;
    uint32_t mask_ = 0u;
    uint32_t epoch_ = 1u;
};

// =============================================================================
// M7: Thread-Private Fixed-Node MCTS Engine (Zero Wall-Clock Dependency)
// =============================================================================
struct FixedNodeSearchResult {
    int chosen_action = ACT_WAIT;
    float root_q = 0.5f;
    float root_nn = 0.5f;
    uint32_t nodes_done = 0u;
    std::array<float, NUM_ACTIONS> policy{};
};

class FixedNodeMctsEngine {
public:
    static constexpr std::size_t kPriorTTSize = 1u << 14; // 16384 per thread
    static constexpr std::size_t kPriorTTMask = kPriorTTSize - 1u;

    FixedNodeMctsEngine() : prior_tt_(kPriorTTSize) {
        std::memset(prior_tt_.data(), 0, prior_tt_.size() * sizeof(PriorTTEntry));
        dag_.init_private(4096u, 16384u, 8192u);
    }

    void reset_game() noexcept {
        bias_table_.reset_game();
        last_decayed_turn_ = -1;
    }

    static V5_ALWAYS_INLINE uint64_t d4_xbb(uint64_t bb, int sym) noexcept {
        uint64_t r = 0ULL;
        while (bb) {
            const int sq = fast_ctz64(bb);
            bb &= bb - 1ULL;
            r |= (1ULL << G_LUTS.d4_cell[sym][sq]);
        }
        return r;
    }

    static V5_ALWAYS_INLINE State d4_xst(const State& s, int sym) noexcept {
        if (!sym) return s;
        State o = s;
        o.own[0] = d4_xbb(s.own[0], sym);
        o.own[1] = d4_xbb(s.own[1], sym);
        o.trap[0] = d4_xbb(s.trap[0], sym);
        o.trap[1] = d4_xbb(s.trap[1], sym);
        o.orb_mask = d4_xbb(s.orb_mask, sym);
        o.ovl_mask = d4_xbb(s.ovl_mask, sym);
        o.pos[0] = static_cast<int8_t>(G_LUTS.d4_cell[sym][clamp_cell(s.pos[0])]);
        o.pos[1] = static_cast<int8_t>(G_LUTS.d4_cell[sym][clamp_cell(s.pos[1])]);
        o.spawn[0] = static_cast<int8_t>(G_LUTS.d4_cell[sym][clamp_cell(s.spawn[0])]);
        o.spawn[1] = static_cast<int8_t>(G_LUTS.d4_cell[sym][clamp_cell(s.spawn[1])]);
        return o;
    }

    static V5_ALWAYS_INLINE int d4_xform_act(int a, int sym) noexcept {
        return (a < 4) ? static_cast<int>(G_LUTS.d4_dir[sym][a])
                       : ((a < 8) ? (4 + static_cast<int>(G_LUTS.d4_dir[sym][a - 4])) : a);
    }

    static V5_ALWAYS_INLINE int canon_d4(const State& s, State& out) noexcept {
        int bs = 0;
        out = s;
        for (int g = 1; g < 8; ++g) {
            const State c = d4_xst(s, g);
            if (std::tie(c.pos[0], c.pos[1], c.spawn[0], c.spawn[1], c.own[0], c.own[1], c.trap[0], c.trap[1], c.orb_mask, c.ovl_mask) <
                std::tie(out.pos[0], out.pos[1], out.spawn[0], out.spawn[1], out.own[0], out.own[1], out.trap[0], out.trap[1], out.orb_mask, out.ovl_mask)) {
                out = c;
                bs = g;
            }
        }
        return bs;
    }

    V5_NOINLINE void search_fixed_nodes(const State& root_raw, uint32_t target_nodes,
                                        bool add_dirichlet, int temp_turns,
                                        SplitMix64& rng, FixedNodeSearchResult& res) noexcept {
        res = FixedNodeSearchResult{};
        if (root_raw.stunned[0]) {
            res.chosen_action = ACT_WAIT;
            res.root_nn = eval_prob(root_raw, false);
            res.root_q = res.root_nn;
            res.nodes_done = 1u;
            res.policy[ACT_WAIT] = 1.0f;
            return;
        }

        State root{};
        const int canon_sym = canon_d4(root_raw, root);
        const int inv_sym = static_cast<int>(G_LUTS.d4_inv[canon_sym]);

        if (root.turn == 0 || root.turn < last_decayed_turn_) {
            bias_table_.reset_game();
            last_decayed_turn_ = root.turn;
        } else if (root.turn > last_decayed_turn_) {
            bias_table_.apply_move_decay();
            last_decayed_turn_ = root.turn;
        }

        if (!init_root_graph(root)) {
            int8_t a0[10];
            gen_actions_i8(root_raw, 0, a0);
            res.chosen_action = a0[0];
            res.root_q = 0.5f;
            res.root_nn = 0.5f;
            res.policy[a0[0]] = 1.0f;
            return;
        }

        // KataGo-style root Dirichlet noise (deep searches only)
        if (add_dirichlet && root.turn < 48) {
            auto& rn = dag_.node(root_nid_);
            if (rn.n0 > 1u) {
                float noise[10]{}, nsum = 0.0f;
                for (int i = 0; i < rn.n0; ++i) {
                    noise[i] = rng.next_gamma(0.30f);
                    nsum += noise[i];
                }
                if (nsum > 1e-8f) {
                    for (int i = 0; i < rn.n0; ++i) {
                        rn.prior0[i] = 0.75f * rn.prior0[i] + 0.25f * (noise[i] / nsum);
                    }
                }
            }
        }

        uint32_t done = 0u;
        for (; done < target_nodes; ++done) {
            if (!mcts_simulate_one(root)) break;
        }

        refresh_d1_subgame(root);
        const auto& rn = dag_.node(root_nid_);
        uint32_t tot = 0u;
        for (int i = 0; i < rn.n0; ++i) tot += rn.v0[i];
        const float inv_tot = (tot > 0u) ? (1.0f / static_cast<float>(tot)) : (1.0f / static_cast<float>(std::max<uint8_t>(1u, rn.n0)));

        float mix[10]{};
        float msum = 0.0f;
        int bi = 0;
        float bs = -1e30f;
        for (int i = 0; i < rn.n0; ++i) {
            const float vp = (tot > 0u) ? (static_cast<float>(rn.v0[i]) * inv_tot) : rn.prior0[i];
            mix[i] = 0.70f * root_sprm_[i] + 0.30f * vp;
            msum += mix[i];
            if (mix[i] > bs) { bs = mix[i]; bi = i; }
        }
        if (msum > 1e-8f) {
            const float inv_m = 1.0f / msum;
            for (int i = 0; i < rn.n0; ++i) mix[i] *= inv_m;
        } else {
            for (int i = 0; i < rn.n0; ++i) mix[i] = 1.0f / static_cast<float>(std::max<uint8_t>(1u, rn.n0));
        }

        for (int i = 0; i < rn.n0; ++i) {
            const int raw_a = d4_xform_act(static_cast<int>(rn.acts0[i]), inv_sym);
            if (raw_a >= 0 && raw_a < NUM_ACTIONS) res.policy[raw_a] = mix[i];
        }

        res.root_q = static_cast<float>(std::clamp(rn.q_value(), 0.0, 1.0));
        res.root_nn = static_cast<float>(std::clamp(rn.nn_value, 0.0, 1.0));
        res.nodes_done = done;

        // Action sampling: exploration temperature in opening, saddle-gated Nash thereafter
        int pick_idx = bi;
        if (root.turn < temp_turns && rn.n0 > 1u) {
            const float u = rng.next_float();
            float acc = 0.0f;
            for (int i = 0; i < rn.n0; ++i) {
                acc += mix[i];
                if (u <= acc) { pick_idx = i; break; }
            }
        } else if (root_sprm_[bi] < 0.62f && rn.n0 > 1u) {
            const float thresh = std::max(0.10f, 0.35f * mix[bi]);
            float wt[10]{}, wsum = 0.0f;
            for (int i = 0; i < rn.n0; ++i) {
                if (mix[i] >= thresh) { wt[i] = mix[i]; wsum += mix[i]; }
            }
            if (wsum > 1e-6f) {
                const float u = rng.next_float() * wsum;
                float acc = 0.0f;
                for (int i = 0; i < rn.n0; ++i) {
                    if (wt[i] <= 0.0f) continue;
                    acc += wt[i];
                    if (u <= acc) { pick_idx = i; break; }
                }
            }
        }
        res.chosen_action = d4_xform_act(static_cast<int>(rn.acts0[pick_idx]), inv_sym);
    }

private:
    static V5_ALWAYS_INLINE int select_puct_regret(int n, const float* pr, const float* reg, const float* w_sum,
                                                   const uint32_t* vis, uint32_t tot, float sc, float parent_q, float fpu_red) noexcept {
        if (n <= 1) return 0;
        const float sc_sq = sc * fast_sqrt_int(static_cast<int>(tot) + 1);
        const float fpu = (parent_q > fpu_red) ? (parent_q - fpu_red) : 0.0f;
        float rsum = 0.0f;
        for (int i = 0; i < n; ++i) rsum += reg[i];
        const float inv_r = (rsum > 1e-6f) ? (1.0f / rsum) : 0.0f;
        int bi = 0;
        float bs = -1e30f;
        for (int i = 0; i < n; ++i) {
            const float q = (vis[i] > 0u) ? (w_sum[i] / static_cast<float>(vis[i])) : fpu;
            const float pmix = (inv_r > 0.0f) ? (0.75f * pr[i] + 0.25f * (reg[i] * inv_r)) : pr[i];
            const float score = q + sc_sq * pmix * fast_inv_vis(vis[i]);
            if (score > bs) { bs = score; bi = i; }
        }
        return bi;
    }

    static V5_ALWAYS_INLINE uint16_t pack_act_mask(const int8_t* a, int na) noexcept {
        uint16_t m = 0u;
        for (int i = 0; i < na; ++i) m |= static_cast<uint16_t>(1u << a[i]);
        return m;
    }

    V5_NOINLINE void expand_with_trunk(uint32_t nid, const State& s, const vesper5::nnue::TrunkOutput& tr, bool exact_key = true) noexcept {
        auto& node = dag_.node(nid);
        if (node.expanded) return;
        node.n0 = static_cast<uint8_t>(gen_actions_i8(s, 0, node.acts0));
        node.n1 = static_cast<uint8_t>(gen_actions_i8(s, 1, node.acts1));
        std::memset(node.regret0, 0, static_cast<std::size_t>(node.n0) * sizeof(float));
        std::memset(node.regret1, 0, static_cast<std::size_t>(node.n1) * sizeof(float));
        std::memset(node.v0, 0, static_cast<std::size_t>(node.n0) * sizeof(uint32_t));
        std::memset(node.v1, 0, static_cast<std::size_t>(node.n1) * sizeof(uint32_t));
        std::memset(node.w0, 0, static_cast<std::size_t>(node.n0) * sizeof(float));
        std::memset(node.w1, 0, static_cast<std::size_t>(node.n1) * sizeof(float));
        const uint16_t m0 = pack_act_mask(node.acts0, node.n0);
        const uint16_t m1 = pack_act_mask(node.acts1, node.n1);
        const uint64_t pkey = exact_key ? node.tt_key : vesper5::zobrist::make_prior_sig(s);
        PriorTTEntry& ptt = prior_tt_[pkey & kPriorTTMask];
        if (ptt.key == pkey && ptt.n0 == node.n0 && ptt.n1 == node.n1 && ptt.mask0 == m0 && ptt.mask1 == m1) {
            std::memcpy(node.prior0, ptt.p0, static_cast<std::size_t>(node.n0) * sizeof(float));
            std::memcpy(node.prior1, ptt.p1, static_cast<std::size_t>(node.n1) * sizeof(float));
            node.expanded = 1u;
            return;
        }
        auto fill = [&](int p, const int8_t* a, int na, uint16_t mask, float* out) {
            alignas(64) uint8_t ft[NUM_ACTIONS][vesper5::nnue::ACT_FEAT_DIM];
            vesper5::nnue::extract_action_features_24(s, p, a, na, ft);
            float fp[NUM_ACTIONS] = {};
            vesper5::nnue::eval_policy_head_from_trunk(p == 0 ? tr.u0 : tr.u1, ft, mask, G_V5_WEIGHTS, fp, &s, p);
            for (int i = 0; i < na; ++i) out[i] = fp[a[i]];
        };
        fill(0, node.acts0, node.n0, m0, node.prior0);
        fill(1, node.acts1, node.n1, m1, node.prior1);
        ptt.key = pkey; ptt.mask0 = m0; ptt.mask1 = m1; ptt.n0 = node.n0; ptt.n1 = node.n1;
        std::memcpy(ptt.p0, node.prior0, static_cast<std::size_t>(node.n0) * sizeof(float));
        std::memcpy(ptt.p1, node.prior1, static_cast<std::size_t>(node.n1) * sizeof(float));
        node.expanded = 1u;
    }

    V5_NOINLINE void expand_lazy_node(uint32_t nid, const State& s, int depth, const vesper5::nnue::AccSlot* lanc) noexcept {
        auto& node = dag_.node(nid);
        if (node.expanded) return;
        node.n0 = static_cast<uint8_t>(gen_actions_i8(s, 0, node.acts0));
        node.n1 = static_cast<uint8_t>(gen_actions_i8(s, 1, node.acts1));
        std::memset(node.regret0, 0, static_cast<std::size_t>(node.n0) * sizeof(float));
        std::memset(node.regret1, 0, static_cast<std::size_t>(node.n1) * sizeof(float));
        std::memset(node.v0, 0, static_cast<std::size_t>(node.n0) * sizeof(uint32_t));
        std::memset(node.v1, 0, static_cast<std::size_t>(node.n1) * sizeof(uint32_t));
        std::memset(node.w0, 0, static_cast<std::size_t>(node.n0) * sizeof(float));
        std::memset(node.w1, 0, static_cast<std::size_t>(node.n1) * sizeof(float));
        const uint16_t m0 = pack_act_mask(node.acts0, node.n0);
        const uint16_t m1 = pack_act_mask(node.acts1, node.n1);
        const bool exact_key = (depth <= 1);
        const uint64_t pkey = exact_key ? node.tt_key : vesper5::zobrist::make_prior_sig(s);
        PriorTTEntry& ptt = prior_tt_[pkey & kPriorTTMask];
        if (ptt.key == pkey && ptt.n0 == node.n0 && ptt.n1 == node.n1 && ptt.mask0 == m0 && ptt.mask1 == m1) {
            std::memcpy(node.prior0, ptt.p0, static_cast<std::size_t>(node.n0) * sizeof(float));
            std::memcpy(node.prior1, ptt.p1, static_cast<std::size_t>(node.n1) * sizeof(float));
            node.expanded = 1u;
            return;
        }
        vesper5::nnue::TrunkOutput tr;
        nnue_ctx_.eval_leaf(s, depth, static_cast<int32_t>(nid), lanc, G_V5_WEIGHTS, tr, true);
        auto fill = [&](int p, const int8_t* a, int na, uint16_t mask, float* out) {
            alignas(64) uint8_t ft[NUM_ACTIONS][vesper5::nnue::ACT_FEAT_DIM];
            vesper5::nnue::extract_action_features_24(s, p, a, na, ft);
            float fp[NUM_ACTIONS] = {};
            vesper5::nnue::eval_policy_head_from_trunk(p == 0 ? tr.u0 : tr.u1, ft, mask, G_V5_WEIGHTS, fp, &s, p);
            for (int i = 0; i < na; ++i) out[i] = fp[a[i]];
        };
        fill(0, node.acts0, node.n0, m0, node.prior0);
        fill(1, node.acts1, node.n1, m1, node.prior1);
        ptt.key = pkey; ptt.mask0 = m0; ptt.mask1 = m1; ptt.n0 = node.n0; ptt.n1 = node.n1;
        std::memcpy(ptt.p0, node.prior0, static_cast<std::size_t>(node.n0) * sizeof(float));
        std::memcpy(ptt.p1, node.prior1, static_cast<std::size_t>(node.n1) * sizeof(float));
        node.expanded = 1u;
    }

    V5_NOINLINE bool init_root_graph(const State& root) noexcept {
        if (!dag_.init_private(4096u, 16384u, 8192u)) return false;
        nnue_ctx_.reset_turn();
        for (int i = 0; i < 10; ++i)
            for (int j = 0; j < 10; ++j)
                root_edge_lut_[i][j] = vesper5::mcgs::kInvalidIndex;
        const uint64_t rh = vesper5::zobrist::hash_state(root);
        const auto res = dag_.get_or_create_node(rh, static_cast<uint32_t>(root.turn));
        if (res.status != vesper5::mcgs::DagStatus::kOk) return false;
        root_nid_ = res.node_idx;
        nnue_ctx_.set_root(root, static_cast<int32_t>(root_nid_), G_V5_WEIGHTS);
        if (dag_.try_claim_nn_eval(root_nid_)) {
            vesper5::nnue::TrunkOutput tr;
            vesper5::nnue::eval_shared_trunk(root, nnue_ctx_.d1_pool.root_slot(), G_V5_WEIGHTS, tr);
            dag_.commit_nn_eval(root_nid_, tr.value, 1.0);
            expand_with_trunk(root_nid_, root, tr);
        }
        std::memset(root_sprm_, 0, sizeof(root_sprm_));
        const auto& rn = dag_.node(root_nid_);
        for (int i = 0; i < rn.n0; ++i) root_sprm_[i] = rn.prior0[i];
        return true;
    }

    V5_NOINLINE V5_HOT bool mcts_simulate_one(const State& root) noexcept {
        vesper5::mcgs::SearchPathStep path[MAX_SEARCH_DEPTH];
        int plen = 0, depth = 0, d1_idx = -1;
        State cur = root;
        uint32_t cnid = root_nid_;
        const vesper5::nnue::AccSlot* lanc = &nnue_ctx_.d1_pool.root_slot();

        while (depth < MAX_SEARCH_DEPTH) {
            auto& nd = dag_.node(cnid);
            if (!nd.expanded) expand_lazy_node(cnid, cur, depth, lanc);
            if (nd.n0 == 0u || nd.n1 == 0u) break;
            if (const auto* pr = nnue_ctx_.prefix_stack.probe(depth, static_cast<int32_t>(cnid))) lanc = pr;
            const uint32_t tv = static_cast<uint32_t>(nd.total_weight);
            const float pq_node = static_cast<float>(nd.q_value());
            const float fpu_r = (depth == 0) ? 0.0666f : 0.1089f;
            const int i0 = select_puct_regret(nd.n0, nd.prior0, nd.regret0, nd.w0, nd.v0, tv, PUCT_SCALE, pq_node, fpu_r);
            const int i1 = select_puct_regret(nd.n1, nd.prior1, nd.regret1, nd.w1, nd.v1, tv, PUCT_SCALE, 1.0f - pq_node, fpu_r);
            if (depth == 0) {
                d1_idx = i0 * 10 + i1;
                if (const auto* ds = nnue_ctx_.d1_pool.d1_slot(d1_idx); ds && ds->nid >= 0) lanc = ds;
            }
            const int a0 = nd.acts0[i0], a1 = nd.acts1[i1];
            State nxt{};
            step_state(cur, a0, a1, nxt);
            uint32_t edge_idx = vesper5::mcgs::kInvalidIndex;
            uint32_t child_idx = vesper5::mcgs::kInvalidIndex;
            if (depth == 0 && root_edge_lut_[i0][i1] != vesper5::mcgs::kInvalidIndex) {
                edge_idx = root_edge_lut_[i0][i1];
                child_idx = dag_.edge(edge_idx).child_idx;
            } else {
                const auto nr = dag_.get_or_create_node(vesper5::zobrist::hash_state(nxt), static_cast<uint32_t>(nxt.turn));
                if (nr.status != vesper5::mcgs::DagStatus::kOk) return false;
                child_idx = nr.node_idx;
                const auto er = dag_.get_or_create_edge(cnid, static_cast<uint16_t>(a0), static_cast<uint16_t>(a1), child_idx, nd.prior0[i0], nd.prior1[i1]);
                if (er.status != vesper5::mcgs::DagStatus::kOk) return false;
                edge_idx = er.edge_idx;
                if (depth == 0) root_edge_lut_[i0][i1] = edge_idx;
            }
            path[plen++] = vesper5::mcgs::SearchPathStep{cnid, edge_idx, child_idx, 1u, static_cast<uint8_t>(i0), static_cast<uint8_t>(i1), 0u};
            ++depth;
            if (nxt.terminal) {
                if (dag_.try_claim_nn_eval(child_idx)) dag_.commit_nn_eval(child_idx, terminal_value_p0(nxt), 1.0);
                break;
            }
            if (dag_.try_claim_nn_eval(child_idx)) {
                vesper5::nnue::TrunkOutput tr;
                nnue_ctx_.eval_leaf(nxt, depth, static_cast<int32_t>(child_idx), lanc, G_V5_WEIGHTS, tr, true);
                if (depth == 1 && d1_idx >= 0 && d1_idx < 100) {
                    if (const auto* cm = nnue_ctx_.prefix_stack.probe(1, static_cast<int32_t>(child_idx))) {
                        *nnue_ctx_.d1_pool.d1_slot(d1_idx) = *cm;
                    }
                }
                const uint64_t fk = vesper5::make_pattern_key(static_cast<uint32_t>(a0), static_cast<uint32_t>(a1), static_cast<uint32_t>(nxt.turn / 10), 0u);
                const uint64_t ck = vesper5::make_coarse_pattern_key(static_cast<uint32_t>(a0), 0u);
                dag_.commit_nn_eval(child_idx, bias_table_.debias_value_hierarchical(fk, ck, tr.value, 0u), 1.0);
                if (depth == 1) expand_with_trunk(child_idx, nxt, tr, true);
                break;
            }
            if (depth >= 2 && !dag_.node(child_idx).expanded && dag_.edge(edge_idx).visits < 2u) {
                break;
            }
            cur = nxt;
            cnid = child_idx;
        }
        if (plen == 0 || dag_.backup_path(path, plen) != vesper5::mcgs::DagStatus::kOk) return false;
        for (int i = plen - 1; i >= 0; --i) {
            const auto& st = path[i];
            auto& pn = dag_.node(st.parent_idx);
            auto& cn = dag_.node(st.child_idx);
            const float cq = static_cast<float>(cn.q_value());
            const float pq = static_cast<float>(pn.q_value());
            pn.v0[st.i0] += st.delta_visits;
            pn.v1[st.i1] += st.delta_visits;
            pn.w0[st.i0] += cq * static_cast<float>(st.delta_visits);
            pn.w1[st.i1] += (1.0f - cq) * static_cast<float>(st.delta_visits);
            for (int k = 0; k < pn.n0; ++k) pn.regret0[k] *= REG_DECAY;
            for (int k = 0; k < pn.n1; ++k) pn.regret1[k] *= REG_DECAY;
            pn.regret0[st.i0] = std::max(0.0f, pn.regret0[st.i0] + (cq - pq));
            pn.regret1[st.i1] = std::max(0.0f, pn.regret1[st.i1] + (pq - cq));
            if (i <= 2) {
                const uint32_t cv = (cn.total_weight > 1.0) ? static_cast<uint32_t>(cn.total_weight - 1.0) : 0u;
                if (cv >= 2u && ((cv & 3u) == 2u)) {
                    const uint64_t fk = vesper5::make_pattern_key(static_cast<uint32_t>(pn.acts0[st.i0]), static_cast<uint32_t>(pn.acts1[st.i1]), cn.turn / 10u, 0u);
                    const uint64_t ck = vesper5::make_coarse_pattern_key(static_cast<uint32_t>(pn.acts0[st.i0]), 0u);
                    bias_table_.update_node(fk, static_cast<float>(cn.nn_value), cq, cv, cn.bias_tracker);
                    bias_table_.update_node(ck, static_cast<float>(cn.nn_value), cq, cv, cn.coarse_bias_tracker);
                }
            }
        }
        return true;
    }

    V5_NOINLINE void refresh_d1_subgame(const State& root) noexcept {
        const auto& rn = dag_.node(root_nid_);
        if (rn.n0 == 0u || rn.n1 == 0u) return;
        float raw[10][10]{};
        uint32_t vis[10][10]{};
        const float rq = static_cast<float>(rn.q_value());
        for (int i = 0; i < rn.n0; ++i) {
            for (int j = 0; j < rn.n1; ++j) {
                const uint32_t ei = root_edge_lut_[i][j];
                if (ei != vesper5::mcgs::kInvalidIndex) {
                    raw[i][j] = dag_.edge(ei).cached_q;
                    vis[i][j] = dag_.edge(ei).visits;
                } else {
                    State nxt1{};
                    step_state(root, rn.acts0[i], rn.acts1[j], nxt1);
                    raw[i][j] = nxt1.terminal ? terminal_value_p0(nxt1) : rq;
                    vis[i][j] = nxt1.terminal ? 16u : 0u;
                }
            }
        }
        vesper5::RestartedSprmConfig cfg{};
        cfg.max_iters = 96;
        cfg.duality_gap_tol = 2e-4f;
        const auto sol = vesper5::solve_debiased_root_matrix_10x10(
            raw, vis, rn.n0, rn.n1, rn.acts0, rn.acts1, static_cast<uint32_t>(root.turn / 10), 0u, bias_table_, cfg);
        for (int i = 0; i < rn.n0; ++i) root_sprm_[i] = sol.row_strategy[i];
    }

    vesper5::mcgs::DagMcgsGraph          dag_{};
    vesper5::nnue::DeltaNNUEContext      nnue_ctx_{};
    vesper5::SubtreeValueBiasTable<4096> bias_table_{};
    std::vector<PriorTTEntry>            prior_tt_;
    uint32_t root_edge_lut_[10][10]{};
    float    root_sprm_[10]{};
    uint32_t root_nid_ = vesper5::mcgs::kInvalidIndex;
    int      last_decayed_turn_ = -1;
};


} // namespace vesper_selfplay
