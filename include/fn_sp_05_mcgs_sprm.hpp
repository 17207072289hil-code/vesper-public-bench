#pragma once
// === BEGIN VESPER_V5_EMBEDDED_WEIGHTS ===
// v=v5gen5 src=v5_gen5_r2_unified_71296.bin v5b9=68712B crc=0x395CFCB8
namespace vesper5::embedded_weights {
inline constexpr std::size_t kRawV5B9Bytes=68712u,kNumChunks=21u;
inline constexpr uint32_t kV5B9Crc=0x395CFCB8u;
inline bool g_embedded_weights_loaded=false;
inline constexpr const char* const kChunks[21]={
 kChunk00,kChunk01,kChunk02,kChunk03,kChunk04,kChunk05,kChunk06,
 kChunk07,kChunk08,kChunk09,kChunk10,kChunk11,kChunk12,kChunk13,
 kChunk14,kChunk15,kChunk16,kChunk17,kChunk18,kChunk19,kChunk20
};
V5_NOINLINE V5_COLD inline bool load_embedded_v5_weights(vesper5::nnue::UnifiedWeights& dst) noexcept {
 static_assert(sizeof(vesper5::nnue::UnifiedWeights)==71296u,"ABI");
 g_embedded_weights_loaded=false;
 std::memset(&dst,0,sizeof(dst));
 alignas(64) uint8_t sc[kRawV5B9Bytes];
 const std::size_t rl=vesper5::codec::decode_safe91_chunks(kChunks,kNumChunks,sc,sizeof(sc));
 if(rl!=kRawV5B9Bytes)return false;
 using ET=vesper5::codec::ElemType;
 const vesper5::codec::TensorBinding tb[25]={
 {0x3F7D02D5u,ET::I16,dst.hot.dense.b_sp,128u},
 {0x62AE9260u,ET::I8,&dst.hot.dense.w_sc1[0][0][0],1024u},
 {0xE59C47E7u,ET::I32,dst.hot.dense.b_sc1,32u},
 {0xFB209702u,ET::I8,&dst.hot.dense.w_v1[0][0][0],6144u},
 {0x026FD6DBu,ET::I32,dst.hot.dense.b_v1,64u},
 {0x9BDAAC64u,ET::I8,&dst.hot.dense.w_vh1[0][0][0],2048u},
 {0xAC702DE3u,ET::I32,&dst.hot.dense.b_vh1[0][0],256u},
 {0x9EDAB11Du,ET::I8,&dst.hot.dense.w_vh2[0][0],256u},
 {0xF21B60C7u,ET::I8,&dst.hot.dense.w_v2_skip[0][0],512u},
 {0x9EDA4057u,ET::I8,dst.hot.dense.w_cliff,64u},
 {0x0A1A0B74u,ET::I32,&dst.hot.dense.b_cliff,1u},
 {0x2B046CCBu,ET::I8,&dst.hot.dense.w_p_ctx_inv[0][0][0],512u},
 {0x0DE17937u,ET::I8,&dst.hot.dense.w_p_ctx_dir[0][0][0],512u},
 {0xB02F1356u,ET::I8,&dst.hot.dense.w_p_act[0][0][0],1536u},
 {0x53FDEC5Du,ET::I32,dst.hot.dense.b_p_act,64u},
 {0xC6157277u,ET::I8,&dst.hot.dense.w_p_mean[0][0][0],1024u},
 {0x03F0E32Cu,ET::I8,&dst.hot.dense.w_p_max[0][0][0],1024u},
 {0x9120A6E2u,ET::I8,&dst.hot.dense.w_p_film_g[0][0][0],1024u},
 {0x32E0712Eu,ET::I8,dst.hot.dense.w_p_out,64u},
 {0x9B0C8A42u,ET::I32,dst.hot.dense.b_p_mean,16u},
 {0x3093E5B7u,ET::I32,dst.hot.dense.b_p_max,16u},
 {0x0AF0A491u,ET::F32Raw,&dst.hot.dense.pol_logit_scale,1u},
 {0x63460942u,ET::I8,&dst.hot.sp_hot.w[0][0][0],25088u},
 {0x76CDE751u,ET::I16,&dst.hot.psqt.w[0][0],1568u},
 {0x5394662Du,ET::I8,&dst.sp_cold.w[0][0][0],25088u}
 };
 const auto st=vesper5::codec::unpack_v5b9_buffer(sc,rl,tb,25u);
 g_embedded_weights_loaded=(st.ok&&(st.crc_act==kV5B9Crc));
 return g_embedded_weights_loaded;
}
} // namespace vesper5::embedded_weights
// === END VESPER_V5_EMBEDDED_WEIGHTS ===

alignas(64) inline vesper5::nnue::UnifiedWeights G_V5_WEIGHTS{};
inline bool G_TABLES_READY = false;

V5_NOINLINE V5_COLD inline void init_tables() noexcept {
    if (G_TABLES_READY) return;
    vesper5::boot::ensure_prewarmed();
    init_board_luts();
#if VESPER_V5_USE_DET_TEST_WEIGHTS
    vesper5::nnue::init_deterministic_test_weights(G_V5_WEIGHTS);
#else
    if (!vesper5::embedded_weights::load_embedded_v5_weights(G_V5_WEIGHTS) ||
        !vesper5::embedded_weights::g_embedded_weights_loaded) {
        std::fprintf(stderr, "[FATAL] Vesper V5 embedded weights unpack failed (CRC/V5B9 mismatch)\n");
        std::abort();
    }
#endif
    G_TABLES_READY = true;
}

inline float eval_prob(const State& s, bool smooth_endgame = false) noexcept {
    if (s.terminal) return terminal_value_p0(s);
    if (!G_TABLES_READY) init_tables();
    alignas(64) vesper5::nnue::AccSlot slot; vesper5::nnue::TrunkOutput out;
    vesper5::nnue::refresh_full_slot(s, G_V5_WEIGHTS, slot);
    vesper5::nnue::eval_shared_trunk(s, slot, G_V5_WEIGHTS, out);
    if (smooth_endgame && s.turn >= 54) {
        const int32_t el = (fast_popcnt(s.own[0] & BOARD_MASK) - fast_popcnt(s.own[1] & BOARD_MASK)) * 1024 +
                           (static_cast<int32_t>(s.energy[0]) - static_cast<int32_t>(s.energy[1])) * 128;
        return 0.75f * out.value + 0.25f * vesper5::nnue::odd_fast_sigmoid(el);
    }
    return out.value;
}

inline void compute_priors(const State& s, int player, const int8_t* acts, int n_acts, float* out_probs) noexcept {
    if (n_acts <= 0) return;
    if (!G_TABLES_READY) init_tables();
    alignas(64) vesper5::nnue::AccSlot slot; vesper5::nnue::TrunkOutput trunk;
    vesper5::nnue::refresh_full_slot(s, G_V5_WEIGHTS, slot);
    vesper5::nnue::eval_shared_trunk(s, slot, G_V5_WEIGHTS, trunk);
    alignas(64) uint8_t feats[NUM_ACTIONS][vesper5::nnue::ACT_FEAT_DIM];
    vesper5::nnue::extract_action_features_24(s, player, acts, n_acts, feats);
    uint16_t mask = 0u;
    for (int i = 0; i < n_acts; ++i) if (acts[i] >= 0 && acts[i] < NUM_ACTIONS) mask |= static_cast<uint16_t>(1u << acts[i]);
    float fp[NUM_ACTIONS] = {};
    vesper5::nnue::eval_policy_head_from_trunk(player == 0 ? trunk.u0 : trunk.u1, feats, mask, G_V5_WEIGHTS, fp, &s, player);
    for (int i = 0; i < n_acts; ++i) out_probs[i] = (acts[i] >= 0 && acts[i] < NUM_ACTIONS) ? fp[acts[i]] : 0.0f;
}



// =============================================================================
// M5: Thread-Safe Zobrist, Per-Thread PriorTT & Heap-Backed DAG-MCGS Graph
// =============================================================================
namespace vesper5::zobrist {

struct ZobristTables {
    uint64_t own[2][NUM_CELLS], trap[2][NUM_CELLS], orb[NUM_CELLS], ovl[NUM_CELLS];
    uint64_t pos[2][NUM_CELLS], spawn[2][NUM_CELLS], energy[2][128], stunned[2][2], turn[64], smooth_bit;
    bool initialized;
};
inline ZobristTables G_ZOB{};

inline uint64_t sm64_next(uint64_t& x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

V5_ALWAYS_INLINE uint64_t hash_state(const State& s) noexcept {
    uint64_t h = G_ZOB.turn[static_cast<unsigned>(s.turn) & 63u] ^
                 G_ZOB.pos[0][clamp_cell(s.pos[0])] ^ G_ZOB.pos[1][clamp_cell(s.pos[1])] ^
                 G_ZOB.spawn[0][clamp_cell(s.spawn[0])] ^ G_ZOB.spawn[1][clamp_cell(s.spawn[1])] ^
                 G_ZOB.stunned[0][s.stunned[0] ? 1 : 0] ^ G_ZOB.stunned[1][s.stunned[1] ? 1 : 0] ^
                 G_ZOB.energy[0][std::clamp(static_cast<int>(s.energy[0]) + 16, 0, 127)] ^
                 G_ZOB.energy[1][std::clamp(static_cast<int>(s.energy[1]) + 16, 0, 127)];
    for (uint64_t b = s.own[0] & BOARD_MASK; b; b &= b - 1ULL) h ^= G_ZOB.own[0][fast_ctz64(b)];
    for (uint64_t b = s.own[1] & BOARD_MASK; b; b &= b - 1ULL) h ^= G_ZOB.own[1][fast_ctz64(b)];
    for (uint64_t b = s.trap[0] & BOARD_MASK; b; b &= b - 1ULL) h ^= G_ZOB.trap[0][fast_ctz64(b)];
    for (uint64_t b = s.trap[1] & BOARD_MASK; b; b &= b - 1ULL) h ^= G_ZOB.trap[1][fast_ctz64(b)];
    for (uint64_t b = s.orb_mask & BOARD_MASK; b; b &= b - 1ULL) h ^= G_ZOB.orb[fast_ctz64(b)];
    for (uint64_t b = s.ovl_mask & BOARD_MASK; b; b &= b - 1ULL) h ^= G_ZOB.ovl[fast_ctz64(b)];
    return (h == 0ULL) ? 1ULL : h;
}

V5_ALWAYS_INLINE uint64_t make_prior_sig(const State& s) noexcept {
    const int p0 = clamp_cell(s.pos[0]), p1 = clamp_cell(s.pos[1]);
    const uint64_t a0 = G_LUTS.adj_mask[p0] | (1ULL << p0);
    const uint64_t a1 = G_LUTS.adj_mask[p1] | (1ULL << p1);
    const uint64_t a01 = a0 | a1;
    uint64_t h = (static_cast<uint64_t>(static_cast<unsigned>(s.turn) >> 3) << 56) ^
                 (static_cast<uint64_t>(p0) << 48) ^ (static_cast<uint64_t>(p1) << 40) ^
                 (static_cast<uint64_t>(std::clamp(static_cast<int>(s.energy[0]) >> 1, 0, 31)) << 32) ^
                 (static_cast<uint64_t>(std::clamp(static_cast<int>(s.energy[1]) >> 1, 0, 31)) << 24) ^
                 (static_cast<uint64_t>(s.stunned[0] ? 1u : 0u) << 16) ^
                 (static_cast<uint64_t>(s.stunned[1] ? 1u : 0u) << 17);
    h ^= ((s.own[0] & a01) * 0x9E3779B97F4A7C15ULL) ^ ((s.own[1] & a01) * 0xBF58476D1CE4E5B9ULL);
    h ^= (((s.orb_mask | s.ovl_mask) & a01) * 0x94D049BB133111EBULL) ^
         (((s.trap[0] | s.trap[1]) & a01) * 0xD1B54A32D192ED03ULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return (h == 0ULL) ? 1ULL : h;
}

} // namespace vesper5::zobrist

V5_NOINLINE V5_COLD inline void init_zobrist() noexcept {
    if (vesper5::zobrist::G_ZOB.initialized) return;
    uint64_t seed = 0x5645535045525A35ULL;
    auto& z = vesper5::zobrist::G_ZOB;
    for (int p = 0; p < 2; ++p) {
        for (int sq = 0; sq < NUM_CELLS; ++sq) {
            z.own[p][sq] = vesper5::zobrist::sm64_next(seed);
            z.trap[p][sq] = vesper5::zobrist::sm64_next(seed);
            z.pos[p][sq] = vesper5::zobrist::sm64_next(seed);
            z.spawn[p][sq] = vesper5::zobrist::sm64_next(seed);
        }
        for (int e = 0; e < 128; ++e) z.energy[p][e] = vesper5::zobrist::sm64_next(seed);
        z.stunned[p][0] = vesper5::zobrist::sm64_next(seed);
        z.stunned[p][1] = vesper5::zobrist::sm64_next(seed);
    }
    for (int sq = 0; sq < NUM_CELLS; ++sq) {
        z.orb[sq] = vesper5::zobrist::sm64_next(seed);
        z.ovl[sq] = vesper5::zobrist::sm64_next(seed);
    }
    for (int t = 0; t < 64; ++t) z.turn[t] = vesper5::zobrist::sm64_next(seed);
    z.smooth_bit = vesper5::zobrist::sm64_next(seed);
    z.initialized = true;
}

struct PriorTTEntry {
    uint64_t key;
    float p0[10], p1[10];
    uint16_t mask0, mask1;
    uint8_t n0, n1;
};

namespace vesper5 {
struct NodeBiasTracker {
    uint64_t bucket_key = 0ULL;
    uint32_t table_generation = 0u, last_decay_epoch = 0u;
    float    last_weight = 0.0f, last_weighted_error = 0.0f;
};
} // namespace vesper5

namespace vesper5::mcgs {

inline constexpr uint32_t kInvalidIndex = 0xFFFFFFFFu;
inline constexpr uint64_t kEmptyKey = 0ULL;
enum class EvalState : uint8_t { kUnevaluated = 0, kEvaluating = 1, kEvaluated = 2 };
enum class DagStatus : uint8_t { kOk = 0, kCycleTurnViolation = 1, kInvalidNodeIndex = 2, kInvalidEdgeIndex = 3, kTableFull = 4, kEdgePoolFull = 5 };

V5_ALWAYS_INLINE uint64_t make_tt_key(uint64_t h, uint32_t turn) noexcept {
    uint64_t k = h ^ (static_cast<uint64_t>(turn) * 0x9E3779B97F4A7C15ULL);
    k ^= k >> 30; k *= 0xBF58476D1CE4E5B9ULL; k ^= k >> 27; k *= 0x94D049BB133111EBULL; k ^= k >> 31;
    return (k == kEmptyKey) ? 0xD1B54A32D192ED03ULL : k;
}
V5_ALWAYS_INLINE uint32_t pack_joint_action(uint16_t a0, uint16_t a1) noexcept {
    return (static_cast<uint32_t>(a0) << 16) | static_cast<uint32_t>(a1);
}

struct GraphEdge {
    uint32_t parent_idx, child_idx, joint_action, next_edge_idx, visits;
    float    cached_q, prior_p0, prior_p1;
};
static_assert(sizeof(GraphEdge) == 32, "GraphEdge == 32 B");

struct GraphNode {
    uint64_t state_hash, tt_key;
    double   total_weight, total_utility, nn_value;
    uint32_t turn, head_edge_idx;
    uint8_t  eval_state, n0, n1, expanded;
    int8_t   acts0[10], acts1[10];
    float    prior0[10], prior1[10], regret0[10], regret1[10];
    uint32_t v0[10], v1[10];
    float    w0[10], w1[10];
    vesper5::NodeBiasTracker bias_tracker;
    vesper5::NodeBiasTracker coarse_bias_tracker;
    V5_ALWAYS_INLINE double q_value() const noexcept { return (total_weight > 0.0) ? (total_utility / total_weight) : 0.5; }
};

struct SearchPathStep { uint32_t parent_idx, edge_idx, child_idx, delta_visits; uint8_t i0, i1; uint16_t pad; };
struct NodeLookupResult { uint32_t node_idx; bool is_new; DagStatus status; };
struct EdgeLookupResult { uint32_t edge_idx; bool is_new; DagStatus status; };
struct TableSlot { uint64_t key; uint32_t node_idx; uint16_t gen, pad; };
static_assert(sizeof(TableSlot) == 16, "TableSlot == 16 B");

// Thread-private heap-allocated DAG-MCGS (zero shared global arena, safe for N threads)
class DagMcgsGraph {
public:
    DagMcgsGraph() noexcept = default;
    DagMcgsGraph(const DagMcgsGraph&) = delete;
    DagMcgsGraph& operator=(const DagMcgsGraph&) = delete;
    ~DagMcgsGraph() noexcept {
        if (heap_block_) { std::free(heap_block_); heap_block_ = nullptr; }
    }

    bool init_private(std::size_t max_nodes = 4096u, std::size_t max_edges = 16384u, std::size_t tt_cap = 8192u) noexcept {
        if (!heap_block_) {
            max_nodes_ = max_nodes;
            max_edges_ = max_edges;
            tt_capacity_ = tt_cap;
            const std::size_t nb = vesper5::boot::align_up(max_nodes_ * sizeof(GraphNode), 64u);
            const std::size_t eb = vesper5::boot::align_up(max_edges_ * sizeof(GraphEdge), 64u);
            const std::size_t tb = vesper5::boot::align_up(tt_capacity_ * sizeof(TableSlot), 64u);
            const std::size_t tot = nb + eb + tb + 64u;
            heap_block_ = std::malloc(tot);
            if (!heap_block_) return false;
            const auto base_u = vesper5::boot::align_up(reinterpret_cast<std::uintptr_t>(heap_block_), 64u);
            nodes_    = reinterpret_cast<GraphNode*>(base_u);
            edges_    = reinterpret_cast<GraphEdge*>(base_u + nb);
            tt_slots_ = reinterpret_cast<TableSlot*>(base_u + nb + eb);
            tt_mask_ = tt_capacity_ - 1u;
            std::memset(tt_slots_, 0, tt_capacity_ * sizeof(TableSlot));
            tt_gen_ = 0u;
        }
        ++tt_gen_;
        if (tt_gen_ == 0u) {
            std::memset(tt_slots_, 0, tt_capacity_ * sizeof(TableSlot));
            tt_gen_ = 1u;
        }
        next_node_idx_ = 0u;
        next_edge_idx_ = 0u;
        return true;
    }

    V5_ALWAYS_INLINE NodeLookupResult get_or_create_node(uint64_t sh, uint32_t turn) noexcept {
        const uint64_t key = make_tt_key(sh, turn);
        const std::size_t st = static_cast<std::size_t>(key) & tt_mask_;
        for (std::size_t step = 0; step < 64u; ++step) {
            TableSlot& sl = tt_slots_[(st + step) & tt_mask_];
            if (sl.gen == tt_gen_) {
                if (sl.key == key && sl.node_idx < next_node_idx_ &&
                    nodes_[sl.node_idx].state_hash == sh && nodes_[sl.node_idx].turn == turn) {
                    return {sl.node_idx, false, DagStatus::kOk};
                }
                continue;
            }
            if (next_node_idx_ >= max_nodes_) return {kInvalidIndex, false, DagStatus::kTableFull};
            const uint32_t idx = next_node_idx_++;
            GraphNode& n = nodes_[idx];
            n.state_hash = sh; n.tt_key = key;
            n.total_weight = 0.0; n.total_utility = 0.0; n.nn_value = 0.0;
            n.turn = turn; n.head_edge_idx = kInvalidIndex;
            n.eval_state = 0u; n.n0 = 0u; n.n1 = 0u; n.expanded = 0u;
            n.bias_tracker = vesper5::NodeBiasTracker{};
            n.coarse_bias_tracker = vesper5::NodeBiasTracker{};
            sl.key = key; sl.node_idx = idx; sl.gen = tt_gen_;
            return {idx, true, DagStatus::kOk};
        }
        return {kInvalidIndex, false, DagStatus::kTableFull};
    }

    V5_ALWAYS_INLINE bool verify_dag_edge(uint32_t p, uint32_t c) const noexcept {
        return (p < next_node_idx_ && c < next_node_idx_ && nodes_[c].turn > nodes_[p].turn);
    }

    V5_ALWAYS_INLINE EdgeLookupResult get_or_create_edge(uint32_t p, uint16_t a0, uint16_t a1, uint32_t c, float p0 = 0.0f, float p1 = 0.0f) noexcept {
        if (!verify_dag_edge(p, c)) return {kInvalidIndex, false, DagStatus::kCycleTurnViolation};
        const uint32_t ja = pack_joint_action(a0, a1);
        GraphNode& pn = nodes_[p];
        for (uint32_t cur = pn.head_edge_idx; cur != kInvalidIndex; cur = edges_[cur].next_edge_idx)
            if (edges_[cur].joint_action == ja) return {cur, false, DagStatus::kOk};
        if (next_edge_idx_ >= max_edges_) return {kInvalidIndex, false, DagStatus::kEdgePoolFull};
        const uint32_t ei = next_edge_idx_++;
        edges_[ei] = GraphEdge{p, c, ja, pn.head_edge_idx, 0u, 0.5f, p0, p1};
        pn.head_edge_idx = ei;
        return {ei, true, DagStatus::kOk};
    }

    V5_ALWAYS_INLINE bool try_claim_nn_eval(uint32_t ni) noexcept {
        if (nodes_[ni].eval_state == static_cast<uint8_t>(EvalState::kUnevaluated)) {
            nodes_[ni].eval_state = static_cast<uint8_t>(EvalState::kEvaluating);
            return true;
        }
        return false;
    }

    V5_ALWAYS_INLINE void commit_nn_eval(uint32_t ni, double val, double w = 1.0) noexcept {
        GraphNode& n = nodes_[ni];
        n.nn_value = val;
        n.total_weight += w;
        n.total_utility += w * val;
        n.eval_state = static_cast<uint8_t>(EvalState::kEvaluated);
    }

    V5_ALWAYS_INLINE DagStatus backup_single_edge_delta(uint32_t ei, uint32_t dv = 1u) noexcept {
        if (ei >= next_edge_idx_) return DagStatus::kInvalidEdgeIndex;
        GraphEdge& e = edges_[ei];
        if (!verify_dag_edge(e.parent_idx, e.child_idx)) return DagStatus::kCycleTurnViolation;
        GraphNode& pn = nodes_[e.parent_idx];
        const float cq = static_cast<float>(nodes_[e.child_idx].q_value());
        const uint32_t old_n = e.visits, new_n = old_n + dv;
        const float old_q = e.cached_q;
        e.visits = new_n;
        e.cached_q = cq;
        pn.total_weight += static_cast<double>(dv);
        pn.total_utility += static_cast<double>(new_n) * static_cast<double>(cq) -
                            static_cast<double>(old_n) * static_cast<double>(old_q);
        return DagStatus::kOk;
    }

    V5_ALWAYS_INLINE DagStatus backup_path(const SearchPathStep* path, int len) noexcept {
        for (int i = 0; i < len; ++i) {
            if (!verify_dag_edge(path[i].parent_idx, path[i].child_idx)) return DagStatus::kCycleTurnViolation;
            if (i > 0 && path[i - 1].child_idx != path[i].parent_idx) return DagStatus::kInvalidNodeIndex;
        }
        for (int i = len - 1; i >= 0; --i) {
            const DagStatus st = backup_single_edge_delta(path[i].edge_idx, path[i].delta_visits);
            if (st != DagStatus::kOk) return st;
        }
        return DagStatus::kOk;
    }

    GraphNode& node(uint32_t i) noexcept { return nodes_[i]; }
    const GraphNode& node(uint32_t i) const noexcept { return nodes_[i]; }
    GraphEdge& edge(uint32_t i) noexcept { return edges_[i]; }
    const GraphEdge& edge(uint32_t i) const noexcept { return edges_[i]; }

private:
    std::size_t max_nodes_ = 0u, max_edges_ = 0u, tt_capacity_ = 0u, tt_mask_ = 0u;
    GraphNode* nodes_ = nullptr;
    GraphEdge* edges_ = nullptr;
    TableSlot* tt_slots_ = nullptr;
    void* heap_block_ = nullptr;
    uint32_t next_node_idx_ = 0u, next_edge_idx_ = 0u;
    uint16_t tt_gen_ = 0u;
};

} // namespace vesper5::mcgs

// =============================================================================
// M6: RS-SPRM+ 10x10 Nash Solver, Subtree Bias & Exact Rem1-Rem3 Simplex Solver
// =============================================================================
namespace vesper5 {

struct RestartedSprmConfig {
    int   max_iters = 96;
    float duality_gap_tol = 2e-4f;
};

struct alignas(64) SprmSolution10 {
    alignas(64) float row_strategy[16]{}, col_strategy[16]{};
    float game_value = 0.0f, duality_gap = 0.0f;
    int   num_rows = 10, num_cols = 10, iterations = 0;
    bool  converged = false;
};

namespace sprm_detail {

inline void norm_simplex_16(const float* r, float* x, int dim) noexcept {
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i) sum += r[i];
    if (sum > 1e-24f) {
        const float inv = 1.0f / sum;
        for (int i = 0; i < dim; ++i) x[i] = r[i] * inv;
    } else {
        const float u = 1.0f / static_cast<float>(dim);
        for (int i = 0; i < dim; ++i) x[i] = u;
    }
    for (int i = dim; i < 16; ++i) x[i] = 0.0f;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
inline void matvec_16(const float (&mat)[16][16], const float* v, float* out, int rows, int cols) noexcept {
#if defined(V5_NNUE_ISA_AVX512)
    const __m512 vv = _mm512_maskz_load_ps(static_cast<__mmask16>((1u << cols) - 1u), v);
    for (int i = 0; i < rows; ++i) out[i] = _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(mat[i]), vv));
#else
    for (int i = 0; i < rows; ++i) {
        float a = 0.0f;
        for (int j = 0; j < cols; ++j) a += mat[i][j] * v[j];
        out[i] = a;
    }
#endif
    for (int i = rows; i < 16; ++i) out[i] = 0.0f;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

inline float dot_16(const float* a, const float* b, int dim) noexcept {
    float s = 0.0f;
    for (int i = 0; i < dim; ++i) s += a[i] * b[i];
    return s;
}

} // namespace sprm_detail

class RestartedSprmPlus10x10 {
public:
    V5_NOINLINE static SprmSolution10 solve(const float* payoff, int rows = 10, int cols = 10,
                                            int stride = 10, const RestartedSprmConfig& cfg = {}) noexcept {
        SprmSolution10 sol{};
        rows = std::clamp(rows, 1, 16);
        cols = std::clamp(cols, 1, 16);
        sol.num_rows = rows;
        sol.num_cols = cols;
        alignas(64) float A[16][16]{}, AT[16][16]{};
        float mabs = 0.0f;
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                const float val = payoff[i * stride + j];
                A[i][j] = val;
                AT[j][i] = val;
                mabs = std::max(mabs, std::fabs(val));
            }
        }
        if (mabs <= 1e-12f) {
            for (int i = 0; i < rows; ++i) sol.row_strategy[i] = 1.0f / static_cast<float>(rows);
            for (int j = 0; j < cols; ++j) sol.col_strategy[j] = 1.0f / static_cast<float>(cols);
            sol.converged = true;
            return sol;
        }
        float max_min = -FLT_MAX, min_max = FLT_MAX;
        int best_r = 0, best_c = 0;
        for (int i = 0; i < rows; ++i) {
            float rm = FLT_MAX;
            for (int j = 0; j < cols; ++j) if (A[i][j] < rm) rm = A[i][j];
            if (rm > max_min) { max_min = rm; best_r = i; }
        }
        for (int j = 0; j < cols; ++j) {
            float cm = -FLT_MAX;
            for (int i = 0; i < rows; ++i) if (A[i][j] > cm) cm = A[i][j];
            if (cm < min_max) { min_max = cm; best_c = j; }
        }
        if (min_max - max_min <= cfg.duality_gap_tol) {
            sol.row_strategy[best_r] = 1.0f;
            sol.col_strategy[best_c] = 1.0f;
            sol.game_value = 0.5f * (max_min + min_max);
            sol.duality_gap = std::max(0.0f, min_max - max_min);
            sol.converged = true;
            return sol;
        }

        alignas(64) float R1[16]{}, R2[16]{}, g1p[16]{}, g2p[16]{}, tmp1[16]{}, tmp2[16]{};
        alignas(64) float x[16]{}, y[16]{}, Ay[16]{}, ATx[16]{};
        alignas(64) float xbar[16]{}, ybar[16]{}, Aybar[16]{}, ATxbar[16]{};
        alignas(64) float best_x[16]{}, best_y[16]{};
        float best_gap = FLT_MAX, best_v = 0.0f, W = 0.0f;
        int it = 0;
        bool conv = false;

        for (it = 1; it <= cfg.max_iters; ++it) {
            for (int i = 0; i < rows; ++i) tmp1[i] = std::max(0.0f, R1[i] + g1p[i]);
            for (int j = 0; j < cols; ++j) tmp2[j] = std::max(0.0f, R2[j] + g2p[j]);
            sprm_detail::norm_simplex_16(tmp1, x, rows);
            sprm_detail::norm_simplex_16(tmp2, y, cols);

            sprm_detail::matvec_16(A, y, Ay, rows, cols);
            sprm_detail::matvec_16(AT, x, ATx, cols, rows);
            const float v = sprm_detail::dot_16(x, Ay, rows);

            float mr = -FLT_MAX, mc = FLT_MAX;
            for (int i = 0; i < rows; ++i) {
                const float g = Ay[i] - v;
                g1p[i] = g;
                R1[i] = std::max(0.0f, R1[i] + g);
                if (Ay[i] > mr) mr = Ay[i];
            }
            for (int j = 0; j < cols; ++j) {
                const float g = v - ATx[j];
                g2p[j] = g;
                R2[j] = std::max(0.0f, R2[j] + g);
                if (ATx[j] < mc) mc = ATx[j];
            }
            const float gap_cur = std::max(0.0f, mr - mc);
            if (gap_cur < best_gap) {
                best_gap = gap_cur;
                best_v = v;
                std::memcpy(best_x, x, sizeof(x));
                std::memcpy(best_y, y, sizeof(y));
            }

            const float wt = static_cast<float>(it) * static_cast<float>(it);
            W += wt;
            const float invW = 1.0f / W;
            float mrb = -FLT_MAX, mcb = FLT_MAX;
            for (int i = 0; i < rows; ++i) {
                xbar[i] += wt * x[i];
                Aybar[i] += wt * Ay[i];
                const float ayb = Aybar[i] * invW;
                if (ayb > mrb) mrb = ayb;
            }
            for (int j = 0; j < cols; ++j) {
                ybar[j] += wt * y[j];
                ATxbar[j] += wt * ATx[j];
                const float atxb = ATxbar[j] * invW;
                if (atxb < mcb) mcb = atxb;
            }
            const float gap_avg = std::max(0.0f, mrb - mcb);
            if (gap_avg < best_gap) {
                best_gap = gap_avg;
                best_v = 0.5f * (mrb + mcb);
                for (int i = 0; i < rows; ++i) best_x[i] = xbar[i] * invW;
                for (int j = 0; j < cols; ++j) best_y[j] = ybar[j] * invW;
            }
            if (best_gap <= cfg.duality_gap_tol) { conv = true; break; }
        }
        std::memcpy(sol.row_strategy, best_x, sizeof(best_x));
        std::memcpy(sol.col_strategy, best_y, sizeof(best_y));
        sol.game_value = best_v;
        sol.duality_gap = best_gap;
        sol.iterations = std::min(it, cfg.max_iters);
        sol.converged = conv;
        return sol;
    }
};

struct SubtreeBiasConfig {
    float weight_exponent = 0.55f, prior_weight = 32.0f, bias_scale = 0.45f, max_abs_bias = 0.25f;
    float fade_visits = 64.0f, move_decay_gamma = 0.75f, coarse_blend_weight = 0.35f, value_min = 0.0f, value_max = 1.0f;
    uint32_t min_child_visits = 2u;
};

inline uint64_t bias_sm64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
inline uint64_t make_pattern_key(uint32_t a, uint32_t pa, uint32_t ctx, uint32_t side) noexcept {
    uint64_t h = bias_sm64((static_cast<uint64_t>(a) << 32) | pa) ^ bias_sm64((static_cast<uint64_t>(ctx) << 8) | (side & 0xFFu));
    return (h == 0ULL) ? 1ULL : h;
}
inline uint64_t make_coarse_pattern_key(uint32_t a, uint32_t side) noexcept {
    uint64_t h = bias_sm64((static_cast<uint64_t>(a) << 8) | (side & 0xFFu) | 0xA500000000000000ULL);
    return (h == 0ULL) ? 1ULL : h;
}

template <std::size_t NumBuckets = 4096>
class SubtreeValueBiasTable {
    static constexpr std::size_t kMask = NumBuckets - 1u, kMaxProbe = 8u;
public:
    explicit SubtreeValueBiasTable(const SubtreeBiasConfig& cfg = {}) noexcept : cfg_(cfg), last_gamma_(cfg.move_decay_gamma) {
        for (int i = 0; i < 256; ++i) pow_lut_[i] = std::pow(static_cast<float>(i), cfg_.weight_exponent);
    }
    void reset_game() noexcept {
        decay_epoch_ = 0u;
        if (++generation_ == 0u) { for (auto& e : table_) e = Entry{}; generation_ = 1u; }
    }
    V5_NOINLINE void apply_move_decay(float gamma_ov = -1.0f) noexcept {
        const double g = (gamma_ov > 0.0f) ? static_cast<double>(gamma_ov) : static_cast<double>(cfg_.move_decay_gamma);
        if (g <= 0.0 || ++decay_epoch_ == 0u) { reset_game(); return; }
        last_gamma_ = g;
        for (auto& e : table_) {
            if (e.gen == generation_) {
                e.w_err *= g; e.w_sum *= g;
                if (e.w_sum < 1e-6) e = Entry{};
            }
        }
    }
    void update_node(uint64_t key, float sv, float dv, uint32_t cv, NodeBiasTracker& tr) noexcept {
        if (key == 0ULL || cv < cfg_.min_child_visits) return;
        bool is_new = (tr.table_generation != generation_) || (tr.bucket_key != key);
        if (is_new) { tr = NodeBiasTracker{key, generation_, decay_epoch_, 0.0f, 0.0f}; }
        else if (tr.last_decay_epoch != decay_epoch_) {
            if (tr.last_decay_epoch < decay_epoch_) {
                const double sc = std::pow(last_gamma_, static_cast<double>(decay_epoch_ - tr.last_decay_epoch));
                tr.last_weight = static_cast<float>(tr.last_weight * sc);
                tr.last_weighted_error = static_cast<float>(tr.last_weighted_error * sc);
            } else { tr.last_weight = 0.0f; tr.last_weighted_error = 0.0f; }
            tr.last_decay_epoch = decay_epoch_;
        }
        bool newly = false;
        Entry& sl = find_or_alloc(key, &newly);
        if (newly && !is_new) { tr.last_weight = 0.0f; tr.last_weighted_error = 0.0f; is_new = true; }
        const float nw = (cv < 256u) ? pow_lut_[cv] : std::pow(static_cast<float>(cv), cfg_.weight_exponent);
        const float nwe = nw * (dv - sv);
        sl.w_sum = std::max(0.0, sl.w_sum + static_cast<double>(nw) - static_cast<double>(tr.last_weight));
        sl.w_err += static_cast<double>(nwe) - static_cast<double>(tr.last_weighted_error);
        if (is_new) ++sl.samples;
        tr.last_weight = nw; tr.last_weighted_error = nwe; tr.last_decay_epoch = decay_epoch_;
    }
    float debias_value_hierarchical(uint64_t fk, uint64_t ck, float sv, uint32_t cv = 0u) const noexcept {
        const Entry* f = find_const(fk);
        const Entry* c = find_const(ck);
        const double cw = cfg_.coarse_blend_weight;
        const double tw = (f ? f->w_sum : 0.0) + cw * (c ? c->w_sum : 0.0);
        if (tw <= 0.0) return std::clamp(sv, cfg_.value_min, cfg_.value_max);
        const double te = (f ? f->w_err : 0.0) + cw * (c ? c->w_err : 0.0);
        const float delta = std::clamp(static_cast<float>(te / (cfg_.prior_weight + tw)) * cfg_.bias_scale, -cfg_.max_abs_bias, cfg_.max_abs_bias);
        const float att = (cfg_.fade_visits > 0.0f && cv > 0u) ? (1.0f / (1.0f + static_cast<float>(cv) / cfg_.fade_visits)) : 1.0f;
        return std::clamp(sv + delta * att, cfg_.value_min, cfg_.value_max);
    }
private:
    struct alignas(32) Entry { uint64_t key = 0ULL; double w_err = 0.0, w_sum = 0.0; uint32_t gen = 0u, samples = 0u; };
    const Entry* find_const(uint64_t k) const noexcept {
        if (!k) return nullptr;
        const std::size_t base = static_cast<std::size_t>(k) & kMask;
        for (std::size_t p = 0; p < kMaxProbe; ++p) {
            const Entry& e = table_[(base + p) & kMask];
            if (e.gen == generation_ && e.key == k) return &e;
        }
        return nullptr;
    }
    Entry& find_or_alloc(uint64_t k, bool* out_new) noexcept {
        const std::size_t base = static_cast<std::size_t>(k) & kMask;
        bool has_emp = false;
        std::size_t emp = base, ev = base;
        double mw = std::numeric_limits<double>::infinity();
        for (std::size_t p = 0; p < kMaxProbe; ++p) {
            const std::size_t idx = (base + p) & kMask;
            Entry& e = table_[idx];
            if (e.gen == generation_ && e.key == k) { if (out_new) *out_new = false; return e; }
            if (e.gen != generation_) { if (!has_emp) { has_emp = true; emp = idx; } }
            else if (e.w_sum < mw) { mw = e.w_sum; ev = idx; }
        }
        Entry& sl = table_[has_emp ? emp : ev];
        sl = Entry{k, 0.0, 0.0, generation_, 0u};
        if (out_new) *out_new = true;
        return sl;
    }
    SubtreeBiasConfig cfg_{};
    uint32_t generation_ = 1u, decay_epoch_ = 0u;
    double last_gamma_ = 0.75;
    float pow_lut_[256]{};
    std::array<Entry, NumBuckets> table_{};
};

template <std::size_t NumBuckets = 4096>
V5_NOINLINE inline SprmSolution10 solve_debiased_root_matrix_10x10(
    const float raw[10][10], const uint32_t visits[10][10], int rows, int cols,
    const int8_t racts[10], const int8_t cacts[10], uint32_t ctx, uint32_t side,
    const SubtreeValueBiasTable<NumBuckets>& bt, const RestartedSprmConfig& cfg = {}) noexcept {
    float deb[10][10]{};
    for (int i = 0; i < rows; ++i) {
        const uint64_t ck = make_coarse_pattern_key(static_cast<uint32_t>(racts[i]), side);
        for (int j = 0; j < cols; ++j) {
            deb[i][j] = bt.debias_value_hierarchical(
                make_pattern_key(static_cast<uint32_t>(racts[i]), static_cast<uint32_t>(cacts[j]), ctx, side),
                ck, raw[i][j], visits[i][j]);
        }
    }
    return RestartedSprmPlus10x10::solve(&deb[0][0], rows, cols, 10, cfg);
}

} // namespace vesper5

// =============================================================================
// M6B: Thread-Private Exact Rem1-Rem3 Endgame Solver (Saddle + IESDS + Simplex)
// =============================================================================
namespace vesper_selfplay {

struct SplitMix64 {
    uint64_t state = 0ULL;
    explicit SplitMix64(uint64_t seed = 0ULL) noexcept : state(seed ^ 0x9E3779B97F4A7C15ULL) {}
    inline uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline int next_int(int bound) noexcept {
        return (bound <= 1) ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
    inline double next_unit() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline float next_float() noexcept {
        return static_cast<float>(next_unit());
    }
    // Marsaglia-Tsang Gamma(alpha, 1) for alpha > 0 (supports alpha < 1 via boost)
    inline float next_gamma(float alpha) noexcept {
        if (alpha < 1.0f) {
            const float u = std::max(1e-7f, next_float());
            return next_gamma(alpha + 1.0f) * std::pow(u, 1.0f / alpha);
        }
        const float d = alpha - 1.0f / 3.0f;
        const float c = 1.0f / std::sqrt(9.0f * d);
        for (int iter = 0; iter < 64; ++iter) {
            // Box-Muller normal
            const float u1 = std::max(1e-7f, next_float());
            const float u2 = next_float();
            const float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
            const float v = 1.0f + c * z;
            if (v <= 0.0f) continue;
            const float v3 = v * v * v;
            const float u = std::max(1e-7f, next_float());
            if (u < 1.0f - 0.0331f * (z * z) * (z * z)) return d * v3;
            if (std::log(u) < 0.5f * z * z + d * (1.0f - v3 + std::log(v3))) return d * v3;
        }
        return d;
    }
};


} // namespace vesper_selfplay
