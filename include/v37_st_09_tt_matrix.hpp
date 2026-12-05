#pragma once
// V3.7 Super-Teacher Core — Part 09: Thread-Safe Zobrist TT Caches & Matrix Nash Solvers
namespace v37_st {
struct FusionStats {
    uint64_t eval_tt_probes = 0;
    uint64_t eval_tt_hits = 0;
    uint64_t prior_tt_probes = 0;
    uint64_t prior_tt_hits = 0;
    uint64_t total_mcts_iters = 0;
    uint64_t total_mcts_us = 0;
    uint64_t d1_nash_solves = 0;
    uint64_t ply2_triggers = 0;
    uint64_t ply2_us = 0;
    uint64_t ply2_forced_wins = 0;
    uint64_t ply2_forced_losses = 0;
    uint64_t ply2_mcts_hits = 0;
    uint64_t ply2_soft_ko_guards = 0;
    uint64_t ply2_soft_ko_wins = 0;
    uint64_t eg_triggers = 0;
    uint64_t eg_solved = 0;
    uint64_t eg_saddles = 0;
    uint64_t eg_aborted = 0;
    uint64_t eg_nodes = 0;
    uint64_t eg_cutoffs = 0;
    uint64_t root_mixed_execs = 0;
    uint64_t tree_reuse_hits = 0;
    uint64_t tree_reuse_misses = 0;
    uint64_t tree_reuse_nodes = 0;
    uint64_t turns = 0;
};

constexpr int EVAL_TT_SIZE = 262144;
constexpr uint32_t EVAL_TT_MASK = EVAL_TT_SIZE - 1;
constexpr uint64_t EVAL_SIG_MASK = ~((1ULL << 20) - 1ULL);
constexpr float EVAL_Q_SCALE = 1048575.0f;
constexpr float EVAL_Q_INV   = 1.0f / 1048575.0f;

constexpr int PRIOR_TT_SIZE = 32768;
constexpr uint32_t PRIOR_TT_MASK = PRIOR_TT_SIZE - 1;
struct PriorTTEntry {
    uint64_t key;
    uint8_t  p0[10];
    uint8_t  p1[10];
    uint8_t  n0;
    uint8_t  n1;
    uint8_t  pad[2];
};
static_assert(sizeof(PriorTTEntry) == 32, "PriorTTEntry must be 32 bytes");

constexpr int FAST_TT_SIZE = 262144;
constexpr uint32_t FAST_TT_MASK = FAST_TT_SIZE - 1;
struct FastTTEntry {
    uint64_t key;
    float    lb;
    float    ub;
    uint16_t gen;
    uint8_t  best_a;
    uint8_t  best_b;
    uint8_t  rem;
    uint8_t  pad[3];
};
static_assert(sizeof(FastTTEntry) == 24, "FastTTEntry must be 24 bytes");

struct alignas(64) WorkerCaches {
    alignas(64) uint64_t eval_tt[EVAL_TT_SIZE]{};
    alignas(64) PriorTTEntry prior_tt[PRIOR_TT_SIZE]{};
    alignas(64) FastTTEntry fast_tt[FAST_TT_SIZE]{};
    FusionStats stats{};
};

inline WorkerCaches& tls_caches() {
    thread_local std::unique_ptr<WorkerCaches> ptr;
    if (__builtin_expect(!ptr, 0)) {
        ptr = std::make_unique<WorkerCaches>();
    }
    return *ptr;
}

inline void init_zobrist() {}
__attribute__((always_inline)) inline uint64_t hash_state(const State& st) {
    const uint64_t h0 = (st.own[0] ^ 0x243f6a8885a308d3ULL) * 0x9e3779b97f4a7c15ULL;
    const uint64_t h1 = (st.own[1] ^ 0x13198a2e03707344ULL) * 0xbf58476d1ce4e5b9ULL;
    const uint64_t h2 = (st.trap[0] * 0x94d049bb133111ebULL)
                      ^ (st.trap[1] * 0xa0761d6478bd642fULL)
                      ^ (st.orb_mask * 0xe7037ed1a0b428dbULL)
                      ^ (st.ovl_mask * 0x8ebc6af09c88c6e3ULL);
    const uint64_t meta = static_cast<uint64_t>(static_cast<uint8_t>(st.pos[0]))
                        | (static_cast<uint64_t>(static_cast<uint8_t>(st.pos[1])) << 8)
                        | (static_cast<uint64_t>(static_cast<uint16_t>(st.energy[0])) << 16)
                        | (static_cast<uint64_t>(static_cast<uint16_t>(st.energy[1])) << 32)
                        | (static_cast<uint64_t>(static_cast<uint8_t>(st.turn)) << 48)
                        | (static_cast<uint64_t>((st.stunned[0] & 1U) | ((st.stunned[1] & 1U) << 1)) << 56);
    uint64_t h = (h0 ^ (h0 >> 32)) ^ (h1 ^ (h1 >> 31)) ^ (h2 ^ (h2 >> 29)) ^ (meta * 0xd6e8feb86659fd93ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return (h == 0) ? 1ULL : h;
}


inline float solve_rem1_leaf(const State& st);

__attribute__((always_inline)) inline float eval_prob_cached(const State& st, bool smooth_endgame) {
    if (__builtin_expect(st.terminal != 0, 0)) return eval_prob(st, smooth_endgame);
    const uint64_t h = hash_state(st);
    const uint64_t sig = h & EVAL_SIG_MASK;
    uint64_t& slot = tls_caches().eval_tt[h & EVAL_TT_MASK];
    const uint64_t packed = slot;
    if ((packed & EVAL_SIG_MASK) == sig && packed != 0) {
        return static_cast<float>(packed & 0xFFFFFULL) * EVAL_Q_INV;
    }
    float v = (__builtin_expect(MAX_TURNS - st.turn == 1, 0))
            ? solve_rem1_leaf(st)
            : eval_prob(st, smooth_endgame);
    if (__builtin_expect(!std::isfinite(v), 0)) v = 0.5f;
    else if (v < 0.0f) v = 0.0f;
    else if (v > 1.0f) v = 1.0f;
    const uint64_t qv = static_cast<uint64_t>(v * EVAL_Q_SCALE + 0.5f) & 0xFFFFFULL;
    slot = sig | qv;
    return v;
}

__attribute__((always_inline)) inline bool states_exact_equal(const State& a, const State& b) {
    return a.own[0] == b.own[0] && a.own[1] == b.own[1]
        && a.trap[0] == b.trap[0] && a.trap[1] == b.trap[1]
        && a.orb_mask == b.orb_mask && a.ovl_mask == b.ovl_mask
        && a.energy[0] == b.energy[0] && a.energy[1] == b.energy[1]
        && a.pos[0] == b.pos[0] && a.pos[1] == b.pos[1]
        && a.spawn[0] == b.spawn[0] && a.spawn[1] == b.spawn[1]
        && a.stunned[0] == b.stunned[0] && a.stunned[1] == b.stunned[1]
        && a.turn == b.turn;
}

__attribute__((always_inline)) inline void compute_both_priors_u8_cached(
    const State& st,
    const int8_t* a0, int n0, uint8_t* p0_u8,
    const int8_t* a1, int n1, uint8_t* p1_u8
) {
    const uint64_t h = hash_state(st);
    PriorTTEntry& entry = tls_caches().prior_tt[h & PRIOR_TT_MASK];
    if (entry.key == h && entry.n0 == static_cast<uint8_t>(n0) && entry.n1 == static_cast<uint8_t>(n1)) {
        std::memcpy(p0_u8, entry.p0, static_cast<size_t>(n0));
        std::memcpy(p1_u8, entry.p1, static_cast<size_t>(n1));
        return;
    }
    float fp0[10], fp1[10];
    compute_priors(st, 0, a0, n0, fp0);
    compute_priors(st, 1, a1, n1, fp1);
    entry.key = h;
    entry.n0 = static_cast<uint8_t>(n0);
    entry.n1 = static_cast<uint8_t>(n1);
    for (int i = 0; i < n0; ++i) {
        float x = std::isfinite(fp0[i]) ? std::clamp(fp0[i], 0.0f, 1.0f) : (1.0f / static_cast<float>(std::max(1, n0)));
        uint8_t q = static_cast<uint8_t>(x * 255.0f + 0.5f);
        entry.p0[i] = q;
        p0_u8[i] = q;
    }
    for (int j = 0; j < n1; ++j) {
        float x = std::isfinite(fp1[j]) ? std::clamp(fp1[j], 0.0f, 1.0f) : (1.0f / static_cast<float>(std::max(1, n1)));
        uint8_t q = static_cast<uint8_t>(x * 255.0f + 0.5f);
        entry.p1[j] = q;
        p1_u8[j] = q;
    }
}

// 2. Fast PDCFR+ with Exact Pure-Saddle Fast-Path & Tail Noise Pruning
inline float solve_matrix_pdcfr_plus(
    int m, int n,
    const float Q[10][10],
    const float* prior0,
    const float* prior1,
    float pi0_out[10],
    float pi1_out[10],
    int iters = 24,
    bool prune_tail = false
) {
    if (m <= 0 || n <= 0) return 0.5f;
    if (iters < 1) iters = 1;
    if (m == 1 && n == 1) {
        pi0_out[0] = 1.0f;
        pi1_out[0] = 1.0f;
        return Q[0][0];
    }
    if (m == 1) {
        pi0_out[0] = 1.0f;
        int best_j = 0;
        for (int j = 1; j < n; ++j) if (Q[0][j] < Q[0][best_j]) best_j = j;
        for (int j = 0; j < n; ++j) pi1_out[j] = (j == best_j) ? 1.0f : 0.0f;
        return Q[0][best_j];
    }
    if (n == 1) {
        pi1_out[0] = 1.0f;
        int best_i = 0;
        for (int i = 1; i < m; ++i) if (Q[i][0] > Q[best_i][0]) best_i = i;
        for (int i = 0; i < m; ++i) pi0_out[i] = (i == best_i) ? 1.0f : 0.0f;
        return Q[best_i][0];
    }

    // O(mn) Pure-Strategy Saddle-Point Exact Fast-Path
    float maxmin = -1e9f;
    int best_r = 0;
    for (int i = 0; i < m; ++i) {
        float rmin = Q[i][0];
        for (int j = 1; j < n; ++j) if (Q[i][j] < rmin) rmin = Q[i][j];
        if (rmin > maxmin) { maxmin = rmin; best_r = i; }
    }
    float minmax = 1e9f;
    int best_c = 0;
    for (int j = 0; j < n; ++j) {
        float cmax = Q[0][j];
        for (int i = 1; i < m; ++i) if (Q[i][j] > cmax) cmax = Q[i][j];
        if (cmax < minmax) { minmax = cmax; best_c = j; }
    }
    if (maxmin >= minmax - 1e-6f) {
        for (int i = 0; i < m; ++i) pi0_out[i] = (i == best_r) ? 1.0f : 0.0f;
        for (int j = 0; j < n; ++j) pi1_out[j] = (j == best_c) ? 1.0f : 0.0f;
        return maxmin;
    }

    float R0[10] = {0}, R1[10] = {0};
    float last_r0[10] = {0}, last_r1[10] = {0};
    float s0[10], s1[10];
    float sum_s0[10] = {0}, sum_s1[10] = {0};
    float sum_w = 0.0f;

    float def0[10], def1[10];
    if (prior0) {
        float ps = 0.0f;
        for (int i = 0; i < m; ++i) ps += prior0[i];
        float inv = (ps > 1e-9f) ? (1.0f / ps) : (1.0f / static_cast<float>(m));
        for (int i = 0; i < m; ++i) def0[i] = (ps > 1e-9f) ? (prior0[i] * inv) : inv;
    } else {
        float inv = 1.0f / static_cast<float>(m);
        for (int i = 0; i < m; ++i) def0[i] = inv;
    }
    if (prior1) {
        float ps = 0.0f;
        for (int j = 0; j < n; ++j) ps += prior1[j];
        float inv = (ps > 1e-9f) ? (1.0f / ps) : (1.0f / static_cast<float>(n));
        for (int j = 0; j < n; ++j) def1[j] = (ps > 1e-9f) ? (prior1[j] * inv) : inv;
    } else {
        float inv = 1.0f / static_cast<float>(n);
        for (int j = 0; j < n; ++j) def1[j] = inv;
    }

    const int burn_in = iters / 3;
    for (int t = 1; t <= iters; ++t) {
        float z0 = 0.0f;
        for (int i = 0; i < m; ++i) {
            float v = R0[i] + last_r0[i];
            s0[i] = (v > 0.0f) ? v : 0.0f;
            z0 += s0[i];
        }
        if (z0 > 1e-9f) {
            float inv = 1.0f / z0;
            for (int i = 0; i < m; ++i) s0[i] *= inv;
        } else {
            for (int i = 0; i < m; ++i) s0[i] = def0[i];
        }

        float z1 = 0.0f;
        for (int j = 0; j < n; ++j) {
            float v = R1[j] + last_r1[j];
            s1[j] = (v > 0.0f) ? v : 0.0f;
            z1 += s1[j];
        }
        if (z1 > 1e-9f) {
            float inv = 1.0f / z1;
            for (int j = 0; j < n; ++j) s1[j] *= inv;
        } else {
            for (int j = 0; j < n; ++j) s1[j] = def1[j];
        }

        float ev0[10] = {0};
        float ev1[10] = {0};
        float cur_val = 0.0f;
        for (int i = 0; i < m; ++i) {
            float row_ev = 0.0f;
            const float* Qi = Q[i];
            for (int j = 0; j < n; ++j) row_ev += Qi[j] * s1[j];
            ev0[i] = row_ev;
            if (s0[i] > 0.0f) {
                const float si = s0[i];
                cur_val += si * row_ev;
                for (int j = 0; j < n; ++j) ev1[j] -= Qi[j] * si;
            }
        }
        const float cur_val1 = -cur_val;

        const float tf = static_cast<float>(t);
        const float t2 = tf * tf;
        const float d_pos = t2 / (t2 + 1.0f);

        for (int i = 0; i < m; ++i) {
            last_r0[i] = ev0[i] - cur_val;
            float nxt = R0[i] * d_pos + last_r0[i];
            R0[i] = (nxt > 0.0f) ? nxt : 0.0f;
        }
        for (int j = 0; j < n; ++j) {
            last_r1[j] = ev1[j] - cur_val1;
            float nxt = R1[j] * d_pos + last_r1[j];
            R1[j] = (nxt > 0.0f) ? nxt : 0.0f;
        }
        if (t > burn_in) {
            const float w = static_cast<float>(t - burn_in);
            for (int i = 0; i < m; ++i) sum_s0[i] += w * s0[i];
            for (int j = 0; j < n; ++j) sum_s1[j] += w * s1[j];
            sum_w += w;
        }
    }

    const float inv_w = (sum_w > 1e-9f) ? (1.0f / sum_w) : 1.0f;
    for (int i = 0; i < m; ++i) pi0_out[i] = sum_s0[i] * inv_w;
    for (int j = 0; j < n; ++j) pi1_out[j] = sum_s1[j] * inv_w;

    if (prune_tail) {
        float s0_keep = 0.0f, s1_keep = 0.0f;
        for (int i = 0; i < m; ++i) { if (pi0_out[i] < 0.015f) pi0_out[i] = 0.0f; else s0_keep += pi0_out[i]; }
        for (int j = 0; j < n; ++j) { if (pi1_out[j] < 0.015f) pi1_out[j] = 0.0f; else s1_keep += pi1_out[j]; }
        if (s0_keep > 1e-6f) { float inv = 1.0f / s0_keep; for (int i = 0; i < m; ++i) pi0_out[i] *= inv; }
        else { float u = 1.0f / static_cast<float>(m); for (int i = 0; i < m; ++i) pi0_out[i] = u; }
        if (s1_keep > 1e-6f) { float inv = 1.0f / s1_keep; for (int j = 0; j < n; ++j) pi1_out[j] *= inv; }
        else { float u = 1.0f / static_cast<float>(n); for (int j = 0; j < n; ++j) pi1_out[j] = u; }
    }

    float v_nash = 0.0f;
    for (int i = 0; i < m; ++i) {
        if (pi0_out[i] <= 0.0f) continue;
        float row_ev = 0.0f;
        for (int j = 0; j < n; ++j) row_ev += Q[i][j] * pi1_out[j];
        v_nash += pi0_out[i] * row_ev;
    }
    return v_nash;
}

// Fast Alternating Predictive RM+ (48 iters, linear averaging) with O(mn) Saddle-Point & 2x2 Analytical Fast-Path
inline float solve_matrix_alt_prm_plus(
    int m, int n,
    const float M[10][10],
    float pi0_out[10],
    float pi1_out[10],
    int iters = 48
) {
    if (m <= 0 || n <= 0) return 0.5f;
    if (iters < 1) iters = 1;
    float maxmin = -1e9f;
    int best_r = 0;
    for (int i = 0; i < m; ++i) {
        float rmin = M[i][0];
        for (int j = 1; j < n; ++j) if (M[i][j] < rmin) rmin = M[i][j];
        if (rmin > maxmin) { maxmin = rmin; best_r = i; }
    }
    float minmax = 1e9f;
    int best_c = 0;
    for (int j = 0; j < n; ++j) {
        float cmax = M[0][j];
        for (int i = 1; i < m; ++i) if (M[i][j] > cmax) cmax = M[i][j];
        if (cmax < minmax) { minmax = cmax; best_c = j; }
    }
    if (maxmin >= minmax - 1e-6f) {
        for (int i = 0; i < m; ++i) pi0_out[i] = (i == best_r) ? 1.0f : 0.0f;
        for (int j = 0; j < n; ++j) pi1_out[j] = (j == best_c) ? 1.0f : 0.0f;
        return maxmin;
    }

    if (m == 2 && n == 2) {
        float denom = M[0][0] - M[0][1] - M[1][0] + M[1][1];
        if (std::fabs(denom) > 1e-7f) {
            float p0 = (M[1][1] - M[1][0]) / denom;
            float q0 = (M[1][1] - M[0][1]) / denom;
            if (p0 > 0.0f && p0 < 1.0f && q0 > 0.0f && q0 < 1.0f) {
                pi0_out[0] = p0; pi0_out[1] = 1.0f - p0;
                pi1_out[0] = q0; pi1_out[1] = 1.0f - q0;
                return p0 * (M[0][0] * q0 + M[0][1] * (1.0f - q0))
                     + (1.0f - p0) * (M[1][0] * q0 + M[1][1] * (1.0f - q0));
            }
        }
    }

    float R0[10] = {0}, R1[10] = {0};
    float last_r0[10] = {0}, last_r1[10] = {0};
    float s0[10], s1[10];
    float sum_s0[10] = {0}, sum_s1[10] = {0};
    const float inv_m = 1.0f / static_cast<float>(m);
    const float inv_n = 1.0f / static_cast<float>(n);
    for (int i = 0; i < m; ++i) s0[i] = inv_m;
    for (int j = 0; j < n; ++j) s1[j] = inv_n;

    float sum_w = 0.0f;
    for (int t = 1; t <= iters; ++t) {
        float z0 = 0.0f;
        for (int i = 0; i < m; ++i) {
            float v = R0[i] + last_r0[i];
            s0[i] = (v > 0.0f) ? v : 0.0f;
            z0 += s0[i];
        }
        if (z0 > 1e-9f) { float inv = 1.0f / z0; for (int i = 0; i < m; ++i) s0[i] *= inv; }
        else            { for (int i = 0; i < m; ++i) s0[i] = inv_m; }

        float ev1[10];
        float v1 = 0.0f;
        for (int j = 0; j < n; ++j) {
            float col_ev = 0.0f;
            for (int i = 0; i < m; ++i) col_ev += s0[i] * (1.0f - M[i][j]);
            ev1[j] = col_ev;
            v1 += s1[j] * col_ev;
        }
        for (int j = 0; j < n; ++j) {
            last_r1[j] = ev1[j] - v1;
            float nxt = R1[j] + last_r1[j];
            R1[j] = (nxt > 0.0f) ? nxt : 0.0f;
        }

        float z1 = 0.0f;
        for (int j = 0; j < n; ++j) {
            float v = R1[j] + last_r1[j];
            s1[j] = (v > 0.0f) ? v : 0.0f;
            z1 += s1[j];
        }
        if (z1 > 1e-9f) { float inv = 1.0f / z1; for (int j = 0; j < n; ++j) s1[j] *= inv; }
        else            { for (int j = 0; j < n; ++j) s1[j] = inv_n; }

        float ev0[10];
        float v0 = 0.0f;
        for (int i = 0; i < m; ++i) {
            float row_ev = 0.0f;
            for (int j = 0; j < n; ++j) row_ev += s1[j] * M[i][j];
            ev0[i] = row_ev;
            v0 += s0[i] * row_ev;
        }
        for (int i = 0; i < m; ++i) {
            last_r0[i] = ev0[i] - v0;
            float nxt = R0[i] + last_r0[i];
            R0[i] = (nxt > 0.0f) ? nxt : 0.0f;
        }

        const float wt = static_cast<float>(t);
        sum_w += wt;
        for (int i = 0; i < m; ++i) sum_s0[i] += wt * s0[i];
        for (int j = 0; j < n; ++j) sum_s1[j] += wt * s1[j];
    }

    const float inv_w = 1.0f / sum_w;
    for (int i = 0; i < m; ++i) pi0_out[i] = sum_s0[i] * inv_w;
    for (int j = 0; j < n; ++j) pi1_out[j] = sum_s1[j] * inv_w;

    float v_nash = 0.0f;
    for (int i = 0; i < m; ++i) {
        float row_ev = 0.0f;
        for (int j = 0; j < n; ++j) row_ev += M[i][j] * pi1_out[j];
        v_nash += pi0_out[i] * row_ev;
    }
    return v_nash;
}

// 3. Self-Developed FastRem3-V2 Exact Full-Action Simultaneous Endgame Solver (rem <= 3)
//    - rem==1: zero-overhead early row-win + O(mn) saddle fast-path + IESDS + 2x2 closed-form + PRM+
//    - rem==2: local cell-reuse alpha-beta + 262K gen-stamped TT
//    - rem==3: root dual-bound saddle fast-path (instant win / forced-loss swindle fallback / draw saddle)
//              + exact full-action mixed Nash sampling + dual node/wall circuit breaker (<= 8ms / 6000 nodes)

__attribute__((always_inline)) inline void order_eg_actions(
    const State& st, int p, int8_t acts[10], int n, int tt_best_act
) {
    if (n <= 1) return;
    int score[10];
    const int pos = st.pos[p];
    const uint64_t my_own = st.own[p];
    const uint64_t en_own = st.own[1 - p];
    const int en_pos = st.pos[1 - p];
    for (int k = 0; k < n; ++k) {
        const int a = acts[k];
        if (a == tt_best_act) { score[k] = 10000; continue; }
        int sc = 0;
        if (a <= ACT_DASH_R) {
            uint64_t pm = ACT_PM_MASK[pos][a];
            sc += fast_popcnt(pm & en_own) * 40 + fast_popcnt(pm & ~(my_own | en_own)) * 20;
            if (a >= ACT_DASH_U) {
                sc += 15;
                if (pm & (1ULL << en_pos)) sc += 80;
            }
        } else if (a == ACT_SHIELD) {
            sc = (MANHATTAN_LUT[pos][en_pos] <= 2) ? 25 : -10;
        } else {
            sc = 5;
        }
        score[k] = sc;
    }
    for (int i = 1; i < n; ++i) {
        int8_t ak = acts[i];
        int sk = score[i];
        int j = i - 1;
        while (j >= 0 && score[j] < sk) {
            acts[j + 1] = acts[j];
            score[j + 1] = score[j];
            --j;
        }
        acts[j + 1] = ak;
        score[j + 1] = sk;
    }
}

inline float fast_solve_matrix(
    int m, int n, const float M[10][10],
    float pi0_out[10], float pi1_out[10], bool need_policy
) {
    if (m <= 0 || n <= 0) return 0.5f;
    if (need_policy) {
        for (int i = 0; i < m; ++i) pi0_out[i] = 0.0f;
        for (int j = 0; j < n; ++j) pi1_out[j] = 0.0f;
    }
    if (m == 1) {
        int bj = 0; float mn = M[0][0];
        for (int j = 1; j < n; ++j) if (M[0][j] < mn) { mn = M[0][j]; bj = j; }
        if (need_policy) { pi0_out[0] = 1.0f; pi1_out[bj] = 1.0f; }
        return mn;
    }
    if (n == 1) {
        int bi = 0; float mx = M[0][0];
        for (int i = 1; i < m; ++i) if (M[i][0] > mx) { mx = M[i][0]; bi = i; }
        if (need_policy) { pi0_out[bi] = 1.0f; pi1_out[0] = 1.0f; }
        return mx;
    }

    float maxmin = -1e9f; int bi = 0;
    for (int i = 0; i < m; ++i) {
        float rmin = M[i][0];
        for (int j = 1; j < n; ++j) if (M[i][j] < rmin) rmin = M[i][j];
        if (rmin > maxmin) { maxmin = rmin; bi = i; }
    }
    float minmax = 1e9f; int bj = 0;
    for (int j = 0; j < n; ++j) {
        float cmax = M[0][j];
        for (int i = 1; i < m; ++i) if (M[i][j] > cmax) cmax = M[i][j];
        if (cmax < minmax) { minmax = cmax; bj = j; }
    }
    if (maxmin >= minmax - 1e-6f) {
        if (need_policy) { pi0_out[bi] = 1.0f; pi1_out[bj] = 1.0f; }
        return maxmin;
    }

    int r_idx[10] = {0}, c_idx[10] = {0};
    int rm = m, cn = n;
    for (int i = 0; i < m; ++i) r_idx[i] = i;
    for (int j = 0; j < n; ++j) c_idx[j] = j;

    bool changed = true;
    while (changed && rm > 1 && cn > 1) {
        changed = false;
        for (int a = 0; a < rm; ++a) {
            int ra = r_idx[a];
            bool dom = false;
            for (int b = 0; b < rm; ++b) {
                if (a == b) continue;
                int rb = r_idx[b];
                bool ge_all = true, gt_any = false;
                for (int c = 0; c < cn; ++c) {
                    int cc = c_idx[c];
                    float va = M[ra][cc], vb = M[rb][cc];
                    if (vb < va - 1e-6f) { ge_all = false; break; }
                    if (vb > va + 1e-6f) gt_any = true;
                }
                if (ge_all && (gt_any || rb < ra)) { dom = true; break; }
            }
            if (dom) { r_idx[a] = r_idx[--rm]; --a; changed = true; if (rm == 1) break; }
        }
        if (rm == 1) break;
        for (int a = 0; a < cn; ++a) {
            int ca = c_idx[a];
            bool dom = false;
            for (int b = 0; b < cn; ++b) {
                if (a == b) continue;
                int cb = c_idx[b];
                bool le_all = true, lt_any = false;
                for (int r = 0; r < rm; ++r) {
                    int rr = r_idx[r];
                    float va = M[rr][ca], vb = M[rr][cb];
                    if (vb > va + 1e-6f) { le_all = false; break; }
                    if (vb < va - 1e-6f) lt_any = true;
                }
                if (le_all && (lt_any || cb < ca)) { dom = true; break; }
            }
            if (dom) { c_idx[a] = c_idx[--cn]; --a; changed = true; if (cn == 1) break; }
        }
    }

    if (rm == 1) {
        int r0 = r_idx[0], best_c = c_idx[0]; float mn = M[r0][best_c];
        for (int c = 1; c < cn; ++c) if (M[r0][c_idx[c]] < mn) { mn = M[r0][c_idx[c]]; best_c = c_idx[c]; }
        if (need_policy) { pi0_out[r0] = 1.0f; pi1_out[best_c] = 1.0f; }
        return mn;
    }
    if (cn == 1) {
        int c0 = c_idx[0], best_r = r_idx[0]; float mx = M[best_r][c0];
        for (int r = 1; r < rm; ++r) if (M[r_idx[r]][c0] > mx) { mx = M[r_idx[r]][c0]; best_r = r_idx[r]; }
        if (need_policy) { pi0_out[best_r] = 1.0f; pi1_out[c0] = 1.0f; }
        return mx;
    }

    if (rm == 2 && cn == 2) {
        const float a = M[r_idx[0]][c_idx[0]], b = M[r_idx[0]][c_idx[1]];
        const float c = M[r_idx[1]][c_idx[0]], d = M[r_idx[1]][c_idx[1]];
        const float D = (a + d) - (b + c);
        if (std::fabs(D) > 1e-6f) {
            const float p = (d - c) / D, q = (d - b) / D;
            if (p >= -1e-5f && p <= 1.0f + 1e-5f && q >= -1e-5f && q <= 1.0f + 1e-5f) {
                float pc = std::clamp(p, 0.0f, 1.0f), qc = std::clamp(q, 0.0f, 1.0f);
                if (need_policy) {
                    pi0_out[r_idx[0]] = pc; pi0_out[r_idx[1]] = 1.0f - pc;
                    pi1_out[c_idx[0]] = qc; pi1_out[c_idx[1]] = 1.0f - qc;
                }
                return (a * d - b * c) / D;
            }
        }
    }

    float subM[10][10] = {{0}};
    for (int r = 0; r < rm; ++r)
        for (int c = 0; c < cn; ++c)
            subM[r][c] = M[r_idx[r]][c_idx[c]];
    float sub_p0[10] = {0}, sub_p1[10] = {0};
    float v = solve_matrix_alt_prm_plus(rm, cn, subM, sub_p0, sub_p1, need_policy ? 80 : 48);
    if (need_policy) {
        for (int r = 0; r < rm; ++r) pi0_out[r_idx[r]] = sub_p0[r];
        for (int c = 0; c < cn; ++c) pi1_out[c_idx[c]] = sub_p1[c];
    }
    return v;
}


} // namespace v37_st
