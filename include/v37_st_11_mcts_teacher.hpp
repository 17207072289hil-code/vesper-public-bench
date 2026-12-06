#pragma once
// V3.7 Super-Teacher Core — Part 11: Fixed-Node (512/1024) MCTS + PCFR+ + D1-Nash Engine

namespace v37_st {

struct CompactLeaf {
    int32_t  visits;
    int32_t  exp_idx;
    float    w_sum;
    uint32_t pad;
};
static_assert(sizeof(CompactLeaf) == 16, "CompactLeaf must be 16 bytes");

struct SparseEdge {
    uint8_t pair_key;
    uint8_t pad[3];
    int32_t child_id;
};
static_assert(sizeof(SparseEdge) == 8, "SparseEdge must be 8 bytes");

constexpr float INV_65535 = 1.0f / 65535.0f;
constexpr float INV_255   = 1.0f / 255.0f;

struct alignas(64) ExpandedStats {
    int32_t  edge_head;
    uint8_t  edge_cnt;
    uint8_t  edge_cap;
    int8_t   n0;
    int8_t   n1;
    uint16_t v0[10];
    uint16_t q0[10];
    uint16_t v1[10];
    uint16_t q1[10];
    uint8_t  p0[10];
    uint8_t  p1[10];
    uint8_t  a_pack[10];
    uint8_t  q_sub[10];

    __attribute__((always_inline)) inline int8_t get_a0(int i) const noexcept {
        return static_cast<int8_t>(a_pack[i] & 0x0Fu);
    }
    __attribute__((always_inline)) inline int8_t get_a1(int j) const noexcept {
        return static_cast<int8_t>(a_pack[j] >> 4);
    }
    __attribute__((always_inline)) inline void set_actions(
        const int8_t* a0_in, int cnt0, const int8_t* a1_in, int cnt1) noexcept {
        std::memset(a_pack, 0, sizeof(a_pack));
        const int m0 = (cnt0 > 10) ? 10 : cnt0;
        const int m1 = (cnt1 > 10) ? 10 : cnt1;
        for (int i = 0; i < m0; ++i) a_pack[i] |= static_cast<uint8_t>(a0_in[i] & 0x0F);
        for (int j = 0; j < m1; ++j) a_pack[j] |= static_cast<uint8_t>((a1_in[j] & 0x0F) << 4);
    }
    __attribute__((always_inline)) inline float get_q0_fast(int i) const noexcept {
        return static_cast<float>(q0[i]) * INV_65535;
    }
    __attribute__((always_inline)) inline float get_q1_fast(int j) const noexcept {
        return static_cast<float>(q1[j]) * INV_65535;
    }
    __attribute__((always_inline)) inline void update_q0(int i, float val) noexcept {
        uint32_t v = v0[i];
        if (__builtin_expect(v < 65535u, 1)) {
            ++v;
            v0[i] = static_cast<uint16_t>(v);
            const float inv_v = __builtin_expect(v < 4096u, 1) ? INV_LUT[v] : (1.0f / static_cast<float>(v));
            const float target = std::clamp(val, 0.0f, 1.0f) * EVAL_Q_SCALE;
            const uint32_t cur = (static_cast<uint32_t>(q0[i]) << 4) | (q_sub[i] & 0x0Fu);
            const float next_f = static_cast<float>(cur) + (target - static_cast<float>(cur)) * inv_v;
            const uint32_t nxt = static_cast<uint32_t>(std::clamp(next_f + 0.5f, 0.0f, EVAL_Q_SCALE));
            q0[i] = static_cast<uint16_t>(nxt >> 4);
            q_sub[i] = static_cast<uint8_t>((q_sub[i] & 0xF0u) | (nxt & 0x0Fu));
        }
    }
    __attribute__((always_inline)) inline void update_q1(int j, float val1) noexcept {
        uint32_t v = v1[j];
        if (__builtin_expect(v < 65535u, 1)) {
            ++v;
            v1[j] = static_cast<uint16_t>(v);
            const float inv_v = __builtin_expect(v < 4096u, 1) ? INV_LUT[v] : (1.0f / static_cast<float>(v));
            const float target = std::clamp(val1, 0.0f, 1.0f) * EVAL_Q_SCALE;
            const uint32_t cur = (static_cast<uint32_t>(q1[j]) << 4) | (q_sub[j] >> 4);
            const float next_f = static_cast<float>(cur) + (target - static_cast<float>(cur)) * inv_v;
            const uint32_t nxt = static_cast<uint32_t>(std::clamp(next_f + 0.5f, 0.0f, EVAL_Q_SCALE));
            q1[j] = static_cast<uint16_t>(nxt >> 4);
            q_sub[j] = static_cast<uint8_t>((q_sub[j] & 0x0Fu) | ((nxt & 0x0Fu) << 4));
        }
    }
};
static_assert(sizeof(ExpandedStats) == 128, "ExpandedStats must be 128 bytes");

struct D1Subgame {
    int32_t pair_cnt[10][10];
    float   pair_sum[10][10];
    float   pi0[10];
    float   pi1[10];
    float   v_nash;
    int32_t last_solve_visits;
    bool    has_nash;
};

struct FixedNodeSearchResult {
    int chosen_action = ACT_SHIELD;
    float root_q = 0.5f;
    float root_nn = 0.5f;
    uint32_t nodes_done = 0u;
    std::array<float, NUM_ACTIONS> policy{};
    std::array<float, NUM_ACTIONS> opp_policy{};
};

inline int sample_from_policy(const std::array<float, NUM_ACTIONS>& pol, SplitMix64& rng) noexcept {
    float sum = 0.0f;
    int best = ACT_SHIELD;
    float best_p = -1.0f;
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        if (pol[a] > best_p) { best_p = pol[a]; best = a; }
        if (pol[a] > 0.0f) sum += pol[a];
    }
    if (sum <= 1e-8f) return best;
    const float u = rng.next_float() * sum;
    float acc = 0.0f;
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        if (pol[a] <= 0.0f) continue;
        acc += pol[a];
        if (u <= acc) return a;
    }
    return best;
}

class V37SuperTeacherEngine {
public:
    static constexpr int MAX_LEAVES_POOL = 8192;
    static constexpr int MAX_EXP_POOL    = 4096;
    static constexpr int MAX_EDGES_POOL  = 32768;

    std::vector<CompactLeaf>   leaves;
    std::vector<ExpandedStats> exps;
    std::vector<SparseEdge>    edges;
    int leaves_cap = MAX_LEAVES_POOL;
    int exps_cap   = MAX_EXP_POOL;
    int edges_cap  = MAX_EDGES_POOL;
    int leaf_cnt = 0;
    int exp_cnt  = 0;
    int edge_cnt = 0;

    void ensure_capacity(uint32_t node_budget) {
        const int req_leaves = std::max(MAX_LEAVES_POOL, static_cast<int>(node_budget) * 2 + 512);
        const int req_exps   = std::max(MAX_EXP_POOL,    static_cast<int>(node_budget) + 512);
        const int req_edges  = std::max(MAX_EDGES_POOL,  static_cast<int>(node_budget) * 8 + 2048);
        if (req_leaves > leaves_cap) { leaves.resize(static_cast<std::size_t>(req_leaves)); leaves_cap = req_leaves; }
        if (req_exps   > exps_cap)   { exps.resize(static_cast<std::size_t>(req_exps));     exps_cap   = req_exps; }
        if (req_edges  > edges_cap)  { edges.resize(static_cast<std::size_t>(req_edges));   edges_cap  = req_edges; }
    }

    int32_t root_v0[10]{};
    float   root_w0[10]{};
    int32_t root_v1[10]{};
    float   root_w1[10]{};
    int32_t root_pair_cnt[10][10]{};
    float   root_pair_sum[10][10]{};
    int32_t root_children[100]{};
    D1Subgame d1_pool[100]{};
    bool d1_inited[100]{};

    V37SuperTeacherEngine() {
        leaves.resize(MAX_LEAVES_POOL);
        exps.resize(MAX_EXP_POOL);
        edges.resize(MAX_EDGES_POOL);
    }

    void reset_game() noexcept {
        leaf_cnt = 0;
        exp_cnt  = 0;
        edge_cnt = 0;
    }

    void reset_tree() noexcept {
        leaf_cnt = 1;
        exp_cnt  = 0;
        edge_cnt = 0;
        leaves[0] = {0, -1, 0.0f, 0u};
        std::memset(root_v0, 0, sizeof(root_v0));
        std::memset(root_w0, 0, sizeof(root_w0));
        std::memset(root_v1, 0, sizeof(root_v1));
        std::memset(root_w1, 0, sizeof(root_w1));
        std::memset(root_pair_cnt, 0, sizeof(root_pair_cnt));
        std::memset(root_pair_sum, 0, sizeof(root_pair_sum));
        std::memset(root_children, -1, sizeof(root_children));
        std::memset(d1_inited, 0, sizeof(d1_inited));
    }

    inline int alloc_leaf() noexcept {
        const int id = leaf_cnt++;
        leaves[id] = {0, -1, 0.0f, 0u};
        return id;
    }

    inline int expand_node(int nid, const State& st, bool is_root) noexcept {
        const int eid = exp_cnt++;
        ExpandedStats& es = exps[eid];
        std::memset(&es, 0, sizeof(ExpandedStats));
        int8_t a0[10], a1[10];
        const int n0 = gen_actions_i8(st, 0, a0);
        const int n1 = gen_actions_i8(st, 1, a1);
        es.n0 = static_cast<int8_t>(n0);
        es.n1 = static_cast<int8_t>(n1);
        es.set_actions(a0, n0, a1, n1);
        compute_both_priors_u8_cached(st, a0, n0, es.p0, a1, n1, es.p1);
        if (is_root) {
            es.edge_head = -1;
            es.edge_cnt  = 0;
            es.edge_cap  = 0;
        } else {
            const uint8_t init_cap = 8;
            es.edge_head = edge_cnt;
            es.edge_cnt  = 0;
            es.edge_cap  = init_cap;
            edge_cnt += init_cap;
        }
        leaves[nid].exp_idx = eid;
        return eid;
    }

    inline int get_or_create_child(int nid, int eid, int i0, int i1) noexcept {
        const uint8_t pk = static_cast<uint8_t>(i0 * 10 + i1);
        if (nid == 0) {
            int cid = root_children[pk];
            if (cid < 0) {
                cid = alloc_leaf();
                root_children[pk] = cid;
            }
            return cid;
        }
        ExpandedStats& es = exps[eid];
        const int head = es.edge_head;
        const int cnt  = static_cast<int>(es.edge_cnt);
        for (int k = 0; k < cnt; ++k) {
            if (edges[head + k].pair_key == pk) return edges[head + k].child_id;
        }
        if (cnt == static_cast<int>(es.edge_cap)) {
            const int new_cap = std::min(128, static_cast<int>(es.edge_cap) * 2);
            const int new_head = edge_cnt;
            edge_cnt += new_cap;
            std::memcpy(&edges[new_head], &edges[head], static_cast<std::size_t>(cnt) * sizeof(SparseEdge));
            es.edge_head = new_head;
            es.edge_cap  = static_cast<uint8_t>(new_cap);
        }
        const int cid = alloc_leaf();
        edges[es.edge_head + es.edge_cnt] = {pk, {0, 0, 0}, cid};
        ++es.edge_cnt;
        return cid;
    }

    inline int sample_pcfr_plus(const float* reg, const float* lastr, const uint8_t* prior,
                                int n, float eps, SplitMix64& rng) noexcept {
        float w[10];
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float r = std::max(0.0f, reg[i] + lastr[i]);
            w[i] = r;
            sum += r;
        }
        float psum = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float pr = std::max(1e-4f, static_cast<float>(prior[i]) * INV_255);
            const float rq = (sum > 1e-7f) ? (w[i] / sum) : (1.0f / static_cast<float>(n));
            w[i] = (1.0f - eps) * rq + eps * pr;
            psum += w[i];
        }
        const float u = rng.next_float() * psum;
        float acc = 0.0f;
        for (int i = 0; i < n; ++i) {
            acc += w[i];
            if (u <= acc) return i;
        }
        return n - 1;
    }

    inline int sample_dist(const float* pi, const uint8_t* prior, int n, float eps, SplitMix64& rng) noexcept {
        float w[10];
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            w[i] = (1.0f - eps) * std::max(0.0f, pi[i]) + eps * (static_cast<float>(prior[i]) * INV_255);
            sum += w[i];
        }
        if (sum <= 1e-8f) return rng.next_int(n);
        const float u = rng.next_float() * sum;
        float acc = 0.0f;
        for (int i = 0; i < n; ++i) {
            acc += w[i];
            if (u <= acc) return i;
        }
        return n - 1;
    }

    void search_fixed_nodes(const State& root, uint32_t node_budget, bool is_deep,
                            int temp_turns, SplitMix64& srng, FixedNodeSearchResult& out) {
        out = FixedNodeSearchResult{};
        out.policy.fill(0.0f);
        out.opp_policy.fill(0.0f);

        out.root_nn = eval_prob_cached(root, false);
        if (root.terminal != 0) {
            out.root_q = terminal_value_p0(root);
            out.chosen_action = ACT_SHIELD;
            out.policy[ACT_SHIELD] = 1.0f;
            out.opp_policy[ACT_SHIELD] = 1.0f;
            out.nodes_done = 0u;
            return;
        }

        ensure_capacity(node_budget);
        reset_tree();
        const int root_eid = expand_node(0, root, true);
        const int n0 = static_cast<int>(exps[root_eid].n0);
        const int n1 = static_cast<int>(exps[root_eid].n1);
        if (n0 <= 1) {
            const int act = static_cast<int>(exps[root_eid].get_a0(0));
            out.chosen_action = act;
            out.root_q = out.root_nn;
            out.policy[act] = 1.0f;
            float p1_sum = 0.0f;
            for (int j = 0; j < n1; ++j) p1_sum += static_cast<float>(exps[root_eid].p1[j]);
            for (int j = 0; j < n1; ++j) {
                const int a1 = static_cast<int>(exps[root_eid].get_a1(j));
                if (a1 >= 0 && a1 < NUM_ACTIONS) {
                    out.opp_policy[a1] += (p1_sum > 0.0f)
                        ? (static_cast<float>(exps[root_eid].p1[j]) / p1_sum)
                        : (1.0f / static_cast<float>(std::max(1, n1)));
                }
            }
            out.nodes_done = 1u;
            return;
        }

        // Mild Dirichlet noise on deep root priors for diverse self-play exploration
        if (is_deep && root.turn < temp_turns) {
            float noisy[10];
            float nsum = 0.0f;
            for (int i = 0; i < n0; ++i) {
                const float g = -std::log(std::max(1e-6f, srng.next_float()));
                noisy[i] = 0.80f * (static_cast<float>(exps[root_eid].p0[i]) * INV_255) + 0.20f * g;
                nsum += noisy[i];
            }
            if (nsum > 1e-8f) {
                for (int i = 0; i < n0; ++i) {
                    const float q = std::clamp(noisy[i] / nsum * 255.0f, 1.0f, 255.0f);
                    exps[root_eid].p0[i] = static_cast<uint8_t>(q + 0.5f);
                }
            }
        }

        const float phase_t = std::clamp(static_cast<float>(root.turn) / static_cast<float>(MAX_TURNS), 0.0f, 1.0f);
        const float C_ROOT_SCALED = (1.10f - 0.18f * phase_t) * VESPER4_PUCT_SCALE * INV_255;
        const float C_INT_SCALED  = (0.90f - 0.16f * phase_t) * VESPER4_PUCT_SCALE * INV_255;
        constexpr float FPU_RED_ROOT = 0.14f;
        constexpr float FPU_RED_INT  = 0.16f;
        const int root_dist = static_cast<int>(MANHATTAN_LUT[clamp_cell(root.pos[0])][clamp_cell(root.pos[1])]);
        const int max_depth = std::min(16, std::max(1, MAX_TURNS - static_cast<int>(root.turn)));

        float root_reg0[10]{}, root_lastr0[10]{};
        float root_reg1[10]{}, root_lastr1[10]{};

        struct StepRec { int nid; int eid; int i0; int i1; };
        StepRec path[18];

        uint32_t iters = 0u;
        const uint32_t target = std::max<uint32_t>(1u, node_budget);
        while (iters < target) {
            if (__builtin_expect(leaf_cnt >= leaves_cap - 24 ||
                                 exp_cnt >= exps_cap - 24 ||
                                 edge_cnt >= edges_cap - 256, 0)) {
                break;
            }
            ++iters;

            State st = root;
            int nid = 0;
            int plen = 0;
            bool exact_hit = false;
            float exact_hit_val = 0.5f;

            while (plen < max_depth && st.terminal == 0) {
                CompactLeaf& lf = leaves[nid];
                int eid = lf.exp_idx;
                if (__builtin_expect(eid == -1, 0)) {
                    if (plen >= 2) {
                        const int req_k = (plen >= 3) ? VESPER4_LAZY_EXP_K_DEEP : VESPER4_LAZY_EXP_K;
                        if (lf.visits < req_k) break;
                    }
                    eid = expand_node(nid, st, false);
                }
                ExpandedStats& es = exps[eid];

                int bi0 = 0, bi1 = 0;
                bool chosen = false;

                if (nid == 0 && static_cast<int>(iters) >= n0 * 2) {
                    const bool do_pcfr = (root_dist <= 3) ? ((iters & 1u) == 0u)
                                       : ((root_dist == 4) ? ((iters & 3u) == 0u) : ((iters & 7u) == 0u));
                    if (do_pcfr) {
                        const float eps = std::max(0.08f, 0.25f / (1.0f + static_cast<float>(iters) * 0.0025f));
                        bi0 = sample_pcfr_plus(root_reg0, root_lastr0, es.p0, es.n0, eps, srng);
                        bi1 = sample_pcfr_plus(root_reg1, root_lastr1, es.p1, es.n1, eps, srng);
                        chosen = true;
                    }
                } else if (plen == 1 && lf.visits >= 64) {
                    const int d1_slot = path[0].i0 * 10 + path[0].i1;
                    if (d1_inited[d1_slot] && d1_pool[d1_slot].has_nash) {
                        const D1Subgame& d1 = d1_pool[d1_slot];
                        if ((lf.visits & 1) == 0) {
                            bi0 = sample_dist(d1.pi0, es.p0, es.n0, 0.15f, srng);
                            bi1 = sample_dist(d1.pi1, es.p1, es.n1, 0.15f, srng);
                            chosen = true;
                        }
                    }
                }

                if (!chosen) {
                    const int vis = lf.visits;
                    const float sqN = (vis < 65536) ? SQRT_LUT[vis] : std::sqrt(static_cast<float>(vis) + 1.0f);
                    const float c_sqN = ((nid == 0) ? C_ROOT_SCALED : C_INT_SCALED) * sqN;
                    float fpu0 = 0.5f, fpu1 = 0.5f;
                    if (vis > 0) {
                        const float inv_vis = (vis < 4096) ? INV_LUT[vis] : (1.0f / static_cast<float>(vis));
                        const float pq0 = lf.w_sum * inv_vis;
                        const float base_red = (nid == 0) ? FPU_RED_ROOT : FPU_RED_INT;
                        const float red = (vis < 8) ? (base_red * (0.5f + 0.0625f * static_cast<float>(vis))) : base_red;
                        fpu0 = std::clamp(pq0 - red, 0.02f, 0.98f);
                        fpu1 = std::clamp((1.0f - pq0) - red, 0.02f, 0.98f);
                    }
                    const int ln0 = es.n0;
                    const int ln1 = es.n1;
                    if (nid == 0) {
                        float best0 = -1e18f;
                        for (int i = 0; i < ln0; ++i) {
                            const int vi = root_v0[i];
                            const float inv_v  = (vi < 4096) ? INV_LUT[vi]     : (1.0f / static_cast<float>(vi));
                            const float inv_v1 = (vi < 4095) ? INV_LUT[vi + 1] : (1.0f / static_cast<float>(vi + 1));
                            const float q = (vi > 0) ? (root_w0[i] * inv_v) : fpu0;
                            const float u = q + c_sqN * static_cast<float>(es.p0[i]) * inv_v1;
                            if (u > best0) { best0 = u; bi0 = i; }
                        }
                        float best1 = -1e18f;
                        for (int j = 0; j < ln1; ++j) {
                            const int vj = root_v1[j];
                            const float inv_v  = (vj < 4096) ? INV_LUT[vj]     : (1.0f / static_cast<float>(vj));
                            const float inv_v1 = (vj < 4095) ? INV_LUT[vj + 1] : (1.0f / static_cast<float>(vj + 1));
                            const float q = (vj > 0) ? (root_w1[j] * inv_v) : fpu1;
                            const float u = q + c_sqN * static_cast<float>(es.p1[j]) * inv_v1;
                            if (u > best1) { best1 = u; bi1 = j; }
                        }
                    } else {
                        float best0 = -1e18f;
                        for (int i = 0; i < ln0; ++i) {
                            const int vi = static_cast<int>(es.v0[i]);
                            const float inv_v1 = (vi < 4095) ? INV_LUT[vi + 1] : (1.0f / static_cast<float>(vi + 1));
                            const float q = (vi > 0) ? es.get_q0_fast(i) : fpu0;
                            const float u = q + c_sqN * static_cast<float>(es.p0[i]) * inv_v1;
                            if (u > best0) { best0 = u; bi0 = i; }
                        }
                        float best1 = -1e18f;
                        for (int j = 0; j < ln1; ++j) {
                            const int vj = static_cast<int>(es.v1[j]);
                            const float inv_v1 = (vj < 4095) ? INV_LUT[vj + 1] : (1.0f / static_cast<float>(vj + 1));
                            const float q = (vj > 0) ? es.get_q1_fast(j) : fpu1;
                            const float u = q + c_sqN * static_cast<float>(es.p1[j]) * inv_v1;
                            if (u > best1) { best1 = u; bi1 = j; }
                        }
                    }
                }

                path[plen++] = {nid, eid, bi0, bi1};
                step_state(st, es.get_a0(bi0), es.get_a1(bi1));
                if (__builtin_expect(st.terminal != 0, 0)) break;

                const int leaf_rem = MAX_TURNS - static_cast<int>(st.turn);
                if (__builtin_expect(leaf_rem <= 6, 0)) {
                    const int cut = admissible_cutoff(st, leaf_rem);
                    if (cut != 0) {
                        exact_hit = true;
                        exact_hit_val = (cut > 0) ? 1.0f : 0.0f;
                        break;
                    }
                }

                const int cid = get_or_create_child(nid, eid, bi0, bi1);
                nid = cid;
                if (leaves[nid].visits == 0) break;
            }

            float v = 0.5f;
            if (exact_hit) {
                v = exact_hit_val;
            } else if (st.terminal != 0) {
                v = eval_terminal(st, true);
            } else {
                v = eval_prob_cached(st, true);
            }

            leaves[nid].visits += 1;
            leaves[nid].w_sum  += v;

            const float v1 = 1.0f - v;
            for (int k = plen - 1; k >= 0; --k) {
                const StepRec& sr = path[k];
                leaves[sr.nid].visits += 1;
                leaves[sr.nid].w_sum  += v;
                if (sr.nid == 0) {
                    root_v0[sr.i0] += 1;
                    root_w0[sr.i0] += v;
                    root_v1[sr.i1] += 1;
                    root_w1[sr.i1] += v1;
                    root_pair_cnt[sr.i0][sr.i1] += 1;
                    root_pair_sum[sr.i0][sr.i1] += v;

                    const float mean0 = leaves[0].w_sum / static_cast<float>(leaves[0].visits);
                    const float d0 = v - mean0;
                    const float d1 = v1 - (1.0f - mean0);
                    root_lastr0[sr.i0] = d0;
                    root_reg0[sr.i0] = std::max(0.0f, root_reg0[sr.i0] + d0);
                    root_lastr1[sr.i1] = d1;
                    root_reg1[sr.i1] = std::max(0.0f, root_reg1[sr.i1] + d1);
                } else {
                    ExpandedStats& es = exps[sr.eid];
                    es.update_q0(sr.i0, v);
                    es.update_q1(sr.i1, v1);
                    if (k == 1 && is_deep) {
                        const int d1_slot = path[0].i0 * 10 + path[0].i1;
                        if (!d1_inited[d1_slot]) {
                            std::memset(&d1_pool[d1_slot], 0, sizeof(D1Subgame));
                            d1_inited[d1_slot] = true;
                        }
                        D1Subgame& d1 = d1_pool[d1_slot];
                        d1.pair_cnt[sr.i0][sr.i1] += 1;
                        d1.pair_sum[sr.i0][sr.i1] += v;
                        const int lvis = leaves[sr.nid].visits;
                        if (lvis >= 64 && lvis - d1.last_solve_visits >= 32) {
                            d1.last_solve_visits = lvis;
                            const float fallback_v = leaves[sr.nid].w_sum / static_cast<float>(lvis);
                            float mat[10][10];
                            for (int r = 0; r < es.n0; ++r) {
                                for (int c = 0; c < es.n1; ++c) {
                                    const int pc = d1.pair_cnt[r][c];
                                    mat[r][c] = (pc > 0) ? (d1.pair_sum[r][c] / static_cast<float>(pc)) : fallback_v;
                                }
                            }
                            d1.v_nash = solve_matrix_alt_prm_plus(es.n0, es.n1, mat, d1.pi0, d1.pi1, 24);
                            d1.has_nash = true;
                        }
                    }
                }
            }
        }

        // Extract super-teacher post-search winrate soft label & root policy distribution
        const float root_mean = (leaves[0].visits > 0)
            ? std::clamp(leaves[0].w_sum / static_cast<float>(leaves[0].visits), 0.0f, 1.0f)
            : out.root_nn;

        float visit_pi[10]{};
        float visit_pi1[10]{};
        int total_v0 = 0;
        int total_v1 = 0;
        for (int i = 0; i < n0; ++i) total_v0 += root_v0[i];
        for (int j = 0; j < n1; ++j) total_v1 += root_v1[j];
        if (total_v0 > 0) {
            const float inv_tv = 1.0f / static_cast<float>(total_v0);
            for (int i = 0; i < n0; ++i) visit_pi[i] = static_cast<float>(root_v0[i]) * inv_tv;
        } else {
            const float inv_n0 = 1.0f / static_cast<float>(n0);
            for (int i = 0; i < n0; ++i) visit_pi[i] = inv_n0;
        }
        if (total_v1 > 0) {
            const float inv_tv1 = 1.0f / static_cast<float>(total_v1);
            for (int j = 0; j < n1; ++j) visit_pi1[j] = static_cast<float>(root_v1[j]) * inv_tv1;
        } else if (n1 > 0) {
            const float inv_n1 = 1.0f / static_cast<float>(n1);
            for (int j = 0; j < n1; ++j) visit_pi1[j] = inv_n1;
        }

        float final_pi[10]{};
        float final_pi1[10]{};
        float final_q = root_mean;

        if (is_deep && n0 > 1 && n1 > 1 && total_v0 >= 32) {
            float mat[10][10];
            for (int i = 0; i < n0; ++i) {
                const float qi = (root_v0[i] > 0) ? (root_w0[i] / static_cast<float>(root_v0[i])) : root_mean;
                for (int j = 0; j < n1; ++j) {
                    const int pc = root_pair_cnt[i][j];
                    if (pc > 0) {
                        mat[i][j] = root_pair_sum[i][j] / static_cast<float>(pc);
                    } else {
                        const float qj = (root_v1[j] > 0) ? (1.0f - root_w1[j] / static_cast<float>(root_v1[j])) : root_mean;
                        mat[i][j] = 0.5f * (qi + qj);
                    }
                }
            }
            float nash_p0[10]{}, nash_p1[10]{};
            const float v_nash = solve_matrix_alt_prm_plus(n0, n1, mat, nash_p0, nash_p1, 48);
            final_q = std::clamp(0.50f * v_nash + 0.50f * root_mean, 0.0f, 1.0f);
            float psum = 0.0f;
            for (int i = 0; i < n0; ++i) {
                final_pi[i] = 0.65f * visit_pi[i] + 0.35f * std::max(0.0f, nash_p0[i]);
                psum += final_pi[i];
            }
            if (psum > 1e-8f) {
                for (int i = 0; i < n0; ++i) final_pi[i] /= psum;
            }
            float psum1 = 0.0f;
            for (int j = 0; j < n1; ++j) {
                final_pi1[j] = 0.65f * visit_pi1[j] + 0.35f * std::max(0.0f, nash_p1[j]);
                psum1 += final_pi1[j];
            }
            if (psum1 > 1e-8f) {
                for (int j = 0; j < n1; ++j) final_pi1[j] /= psum1;
            }
        } else {
            for (int i = 0; i < n0; ++i) final_pi[i] = visit_pi[i];
            for (int j = 0; j < n1; ++j) final_pi1[j] = visit_pi1[j];
        }

        for (int i = 0; i < n0; ++i) {
            const int act = static_cast<int>(exps[root_eid].get_a0(i));
            if (act >= 0 && act < NUM_ACTIONS) out.policy[act] += final_pi[i];
        }
        for (int j = 0; j < n1; ++j) {
            const int act1 = static_cast<int>(exps[root_eid].get_a1(j));
            if (act1 >= 0 && act1 < NUM_ACTIONS) out.opp_policy[act1] += final_pi1[j];
        }

        // Action selection: temperature sampling in opening, sharpened play afterward
        if (root.turn < temp_turns) {
            out.chosen_action = sample_from_policy(out.policy, srng);
        } else {
            std::array<float, NUM_ACTIONS> sharp{};
            sharp.fill(0.0f);
            float ssum = 0.0f;
            for (int a = 0; a < NUM_ACTIONS; ++a) {
                if (out.policy[a] > 0.0f) {
                    const float p2 = out.policy[a] * out.policy[a];
                    sharp[a] = p2 * p2; // T = 0.25
                    ssum += sharp[a];
                }
            }
            if (ssum > 1e-12f) {
                for (int a = 0; a < NUM_ACTIONS; ++a) sharp[a] /= ssum;
                out.chosen_action = sample_from_policy(sharp, srng);
            } else {
                out.chosen_action = sample_from_policy(out.policy, srng);
            }
        }

        out.root_q = final_q;
        out.nodes_done = iters;
    }
};

} // namespace v37_st
