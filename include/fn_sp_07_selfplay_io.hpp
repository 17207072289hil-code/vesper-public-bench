#pragma once
namespace vesper_selfplay {
// =============================================================================
// M8: Official Rules Item Spawner, Paired-Swap Self-Play, SHA-256 & JSONL I/O
// =============================================================================
inline State make_initial_state() noexcept {
    State s{};
    s.own[0] = 1ULL << 0;
    s.own[1] = 1ULL << (NUM_CELLS - 1);
    s.trap[0] = 0ULL;
    s.trap[1] = 0ULL;
    s.orb_mask = 0ULL;
    s.ovl_mask = 0ULL;
    s.energy[0] = 10; // Official official v6 rules INIT_ENERGY = 10
    s.energy[1] = 10;
    s.pos[0] = 0;
    s.pos[1] = static_cast<int8_t>(NUM_CELLS - 1);
    s.spawn[0] = 0;
    s.spawn[1] = static_cast<int8_t>(NUM_CELLS - 1);
    s.stunned[0] = 0u;
    s.stunned[1] = 0u;
    s.turn = 0;
    s.terminal = 0;
    return s;
}

// 100% aligned with official v6 rules GameState::spawn_items()
inline void spawn_items_official(State& s, SplitMix64& rng) noexcept {
    const uint64_t occ = (s.orb_mask | s.ovl_mask | (1ULL << clamp_cell(s.pos[0])) | (1ULL << clamp_cell(s.pos[1]))) & BOARD_MASK;
    int cand[25];
    int nc = 0;
    for (int id1 = 0; id1 <= 24; ++id1) {
        const int id2 = (NUM_CELLS - 1) - id1;
        if (!(occ & (1ULL << id1)) && !(occ & (1ULL << id2))) {
            cand[nc++] = id1;
        }
    }
    if (nc == 0) return;
    const int id1 = cand[rng.next_int(nc)];
    const int id2 = (NUM_CELLS - 1) - id1;
    if (rng.next_unit() < 0.2) {
        s.ovl_mask |= (1ULL << id1);
        if (id2 != id1) s.ovl_mask |= (1ULL << id2);
    } else {
        s.orb_mask |= (1ULL << id1);
        if (id2 != id1) s.orb_mask |= (1ULL << id2);
    }
}

inline State flip_perspective(const State& s) noexcept {
    State f = s;
    f.own[0] = s.own[1]; f.own[1] = s.own[0];
    f.trap[0] = s.trap[1]; f.trap[1] = s.trap[0];
    f.energy[0] = s.energy[1]; f.energy[1] = s.energy[0];
    f.pos[0] = s.pos[1]; f.pos[1] = s.pos[0];
    f.spawn[0] = s.spawn[1]; f.spawn[1] = s.spawn[0];
    f.stunned[0] = s.stunned[1]; f.stunned[1] = s.stunned[0];
    return f;
}

inline int sample_from_policy(const std::array<float, NUM_ACTIONS>& pol, SplitMix64& rng) noexcept {
    float sum = 0.0f;
    int best = ACT_WAIT;
    float best_p = -1.0f;
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        if (pol[a] > best_p) { best_p = pol[a]; best = a; }
        sum += std::max(0.0f, pol[a]);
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

class Sha256 {
public:
    Sha256() noexcept { reset(); }
    void reset() noexcept {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_bits_ = 0ULL;
        buf_len_ = 0u;
    }
    void update(const uint8_t* data, std::size_t len) noexcept {
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        std::size_t i = 0u;
        if (buf_len_ > 0u) {
            while (i < len && buf_len_ < 64u) buf_[buf_len_++] = data[i++];
            if (buf_len_ == 64u) { compress(buf_); buf_len_ = 0u; }
        }
        while (i + 64u <= len) { compress(data + i); i += 64u; }
        while (i < len) buf_[buf_len_++] = data[i++];
    }
    void update(const std::string& s) noexcept {
        update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }
    std::string final_hex() noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            while (buf_len_ < 64u) buf_[buf_len_++] = 0x00u;
            compress(buf_);
            buf_len_ = 0u;
        }
        while (buf_len_ < 56u) buf_[buf_len_++] = 0x00u;
        for (int i = 7; i >= 0; --i) buf_[buf_len_++] = static_cast<uint8_t>((total_bits_ >> (i * 8)) & 0xFFu);
        compress(buf_);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '0');
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j)
                out[static_cast<std::size_t>(i * 8 + j)] = kHex[(h_[i] >> (28 - 4 * j)) & 0xFu];
        return out;
    }
private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }
    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
    uint32_t h_[8]{};
    uint64_t total_bits_ = 0ULL;
    uint8_t buf_[64]{};
    std::size_t buf_len_ = 0u;
};

struct PendingSample {
    State st{};
    uint8_t perspective = 0u;
    uint8_t is_full = 0u;
    uint8_t is_exact = 0u;
    uint8_t chosen_act = ACT_WAIT;
    uint32_t nodes = 0u;
    float v_mcts = 0.5f;
    float v_nn = 0.5f;
    int16_t cur_td = 0;
    int16_t cur_ed = 0;
    std::array<float, NUM_ACTIONS> pol{};
};

struct SelfplayConfig {
    uint64_t games = 2000ULL;      // Calibrated: 2000 games/shard (1000 pairs) ~= 8-10 min on 4 vCPU
    uint64_t seed = 20261205ULL;
    std::string out_path = "fixed_node_selfplay.jsonl";
    int threads = 0;
    uint32_t deep_nodes = 512u;    // KataGo PCR deep search budget (25%)
    uint32_t fast_nodes = 96u;     // KataGo PCR fast search budget (75%)
    double pcr_prob = 0.25;
    int temp_turns = 10;
    bool emit_fast = false;
    bool self_test = false;
};

struct GameStats {
    uint64_t positions = 0ULL;
    uint64_t deep_positions = 0ULL;
    uint64_t exact_positions = 0ULL;
    uint64_t total_mcts_nodes = 0ULL;
    uint64_t total_exact_nodes = 0ULL;
    int outcome_p0 = 0; // +1 P0 win, -1 P1 win, 0 draw
};

inline void append_sample_jsonl(std::string& out, uint64_t gid, uint64_t pair_id, int swap_flag,
                                const PendingSample& ps, float z_final, int final_td, int final_ed) {
    char buf[768];
    const int n = std::snprintf(
        buf, sizeof(buf),
        "{\"g\":%llu,\"pair\":%llu,\"sw\":%d,\"t\":%d,\"p\":%u,\"full\":%u,\"ex\":%u,\"nd\":%u,"
        "\"own\":[%llu,%llu],\"tr\":[%llu,%llu],\"ob\":%llu,\"ov\":%llu,"
        "\"pos\":[%d,%d],\"sp\":[%d,%d],\"e\":[%d,%d],\"st\":[%u,%u],"
        "\"v\":%.5f,\"v_nn\":%.5f,\"z\":%.1f,\"td\":%d,\"ed\":%d,\"ctd\":%d,\"ced\":%d,\"a\":%u,"
        "\"pol\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f]}\n",
        static_cast<unsigned long long>(gid),
        static_cast<unsigned long long>(pair_id),
        swap_flag,
        static_cast<int>(ps.st.turn),
        static_cast<unsigned>(ps.perspective),
        static_cast<unsigned>(ps.is_full),
        static_cast<unsigned>(ps.is_exact),
        static_cast<unsigned>(ps.nodes),
        static_cast<unsigned long long>(ps.st.own[0] & BOARD_MASK),
        static_cast<unsigned long long>(ps.st.own[1] & BOARD_MASK),
        static_cast<unsigned long long>(ps.st.trap[0] & BOARD_MASK),
        static_cast<unsigned long long>(ps.st.trap[1] & BOARD_MASK),
        static_cast<unsigned long long>(ps.st.orb_mask & BOARD_MASK),
        static_cast<unsigned long long>(ps.st.ovl_mask & BOARD_MASK),
        static_cast<int>(ps.st.pos[0]),
        static_cast<int>(ps.st.pos[1]),
        static_cast<int>(ps.st.spawn[0]),
        static_cast<int>(ps.st.spawn[1]),
        static_cast<int>(ps.st.energy[0]),
        static_cast<int>(ps.st.energy[1]),
        static_cast<unsigned>(ps.st.stunned[0]),
        static_cast<unsigned>(ps.st.stunned[1]),
        ps.v_mcts,
        ps.v_nn,
        z_final,
        final_td,
        final_ed,
        static_cast<int>(ps.cur_td),
        static_cast<int>(ps.cur_ed),
        static_cast<unsigned>(ps.chosen_act),
        ps.pol[0], ps.pol[1], ps.pol[2], ps.pol[3], ps.pol[4], ps.pol[5],
        ps.pol[6], ps.pol[7], ps.pol[8], ps.pol[9], ps.pol[10]);
    if (n > 0 && n < static_cast<int>(sizeof(buf))) {
        out.append(buf, static_cast<std::size_t>(n));
    }
}

inline GameStats play_single_game(uint64_t gid, uint64_t pair_id, int swap_flag,
                                  uint64_t item_seed, uint64_t search_seed,
                                  const SelfplayConfig& cfg,
                                  FixedNodeMctsEngine& eng0, FixedNodeMctsEngine& eng1,
                                  ExactEndgameSolver& eg_solver,
                                  std::string& out_jsonl) {
    eng0.reset_game();
    eng1.reset_game();
    SplitMix64 item_rng(item_seed);
    SplitMix64 srng(search_seed);
    State s = make_initial_state();

    std::vector<PendingSample> traj;
    traj.reserve(128u);
    GameStats gs{};

    while (!s.terminal && s.turn < MAX_TURNS) {
        if (s.turn % 3 == 0) {
            spawn_items_official(s, item_rng);
        }

        const int rem = MAX_TURNS - static_cast<int>(s.turn);
        int a0 = ACT_WAIT, a1 = ACT_WAIT;

        if (s.turn >= 57 && rem >= 1 && rem <= 3 && vesper5::rules::spawns_remaining_after_turn(s.turn) == 0) {
            // Exact Rem1-Rem3 backward-induction Nash ground truth
            const ExactMatrixSol sol = eg_solver.solve_root(s, rem);
            gs.total_exact_nodes += eg_solver.nodes_visited;
            a0 = sample_from_policy(sol.p0, srng);
            a1 = sample_from_policy(sol.p1, srng);

            const float nn0 = eval_prob(s, false);
            const State sf = flip_perspective(s);
            const int td0 = fast_popcnt(s.own[0] & BOARD_MASK) - fast_popcnt(s.own[1] & BOARD_MASK);
            const int ed0 = static_cast<int>(s.energy[0]) - static_cast<int>(s.energy[1]);

            PendingSample ps0{};
            ps0.st = s;
            ps0.perspective = 0u;
            ps0.is_full = 1u;
            ps0.is_exact = 1u;
            ps0.chosen_act = static_cast<uint8_t>(a0);
            ps0.nodes = static_cast<uint32_t>(std::min<uint64_t>(eg_solver.nodes_visited, 0xFFFFFFFFULL));
            ps0.v_mcts = static_cast<float>(sol.value);
            ps0.v_nn = nn0;
            ps0.cur_td = static_cast<int16_t>(td0);
            ps0.cur_ed = static_cast<int16_t>(ed0);
            ps0.pol = sol.p0;
            traj.push_back(ps0);

            PendingSample ps1{};
            ps1.st = sf;
            ps1.perspective = 1u;
            ps1.is_full = 1u;
            ps1.is_exact = 1u;
            ps1.chosen_act = static_cast<uint8_t>(a1);
            ps1.nodes = ps0.nodes;
            ps1.v_mcts = static_cast<float>(1.0 - sol.value);
            ps1.v_nn = 1.0f - nn0;
            ps1.cur_td = static_cast<int16_t>(-td0);
            ps1.cur_ed = static_cast<int16_t>(-ed0);
            ps1.pol = sol.p1;
            traj.push_back(ps1);
        } else {
            // KataGo Playout Cap Randomization (PCR)
            const bool is_deep = (srng.next_unit() < cfg.pcr_prob);
            const uint32_t budget = is_deep ? cfg.deep_nodes : cfg.fast_nodes;
            const State sf = flip_perspective(s);

            FixedNodeSearchResult r0{}, r1{};
            if (swap_flag == 0) {
                eng0.search_fixed_nodes(s, budget, is_deep, cfg.temp_turns, srng, r0);
                eng1.search_fixed_nodes(sf, budget, is_deep, cfg.temp_turns, srng, r1);
            } else {
                eng1.search_fixed_nodes(s, budget, is_deep, cfg.temp_turns, srng, r0);
                eng0.search_fixed_nodes(sf, budget, is_deep, cfg.temp_turns, srng, r1);
            }

            a0 = r0.chosen_action;
            a1 = r1.chosen_action;
            gs.total_mcts_nodes += static_cast<uint64_t>(r0.nodes_done) + static_cast<uint64_t>(r1.nodes_done);

            if (is_deep || cfg.emit_fast) {
                const int td0 = fast_popcnt(s.own[0] & BOARD_MASK) - fast_popcnt(s.own[1] & BOARD_MASK);
                const int ed0 = static_cast<int>(s.energy[0]) - static_cast<int>(s.energy[1]);

                PendingSample ps0{};
                ps0.st = s;
                ps0.perspective = 0u;
                ps0.is_full = is_deep ? 1u : 0u;
                ps0.is_exact = 0u;
                ps0.chosen_act = static_cast<uint8_t>(a0);
                ps0.nodes = r0.nodes_done;
                ps0.v_mcts = r0.root_q;
                ps0.v_nn = r0.root_nn;
                ps0.cur_td = static_cast<int16_t>(td0);
                ps0.cur_ed = static_cast<int16_t>(ed0);
                ps0.pol = r0.policy;
                traj.push_back(ps0);

                PendingSample ps1{};
                ps1.st = sf;
                ps1.perspective = 1u;
                ps1.is_full = is_deep ? 1u : 0u;
                ps1.is_exact = 0u;
                ps1.chosen_act = static_cast<uint8_t>(a1);
                ps1.nodes = r1.nodes_done;
                ps1.v_mcts = r1.root_q;
                ps1.v_nn = r1.root_nn;
                ps1.cur_td = static_cast<int16_t>(-td0);
                ps1.cur_ed = static_cast<int16_t>(-ed0);
                ps1.pol = r1.policy;
                traj.push_back(ps1);
            }
        }

        State nxt{};
        step_state(s, a0, a1, nxt);
        s = nxt;
    }

    const float z0 = terminal_value_p0(s);
    const int final_td0 = fast_popcnt(s.own[0] & BOARD_MASK) - fast_popcnt(s.own[1] & BOARD_MASK);
    const int final_ed0 = static_cast<int>(s.energy[0]) - static_cast<int>(s.energy[1]);
    gs.outcome_p0 = (z0 > 0.75f) ? 1 : ((z0 < 0.25f) ? -1 : 0);

    out_jsonl.clear();
    out_jsonl.reserve(traj.size() * 320u);
    for (const auto& ps : traj) {
        const float z_p = (ps.perspective == 0u) ? z0 : (1.0f - z0);
        const int td_p = (ps.perspective == 0u) ? final_td0 : -final_td0;
        const int ed_p = (ps.perspective == 0u) ? final_ed0 : -final_ed0;
        append_sample_jsonl(out_jsonl, gid, pair_id, swap_flag, ps, z_p, td_p, ed_p);
        ++gs.positions;
        if (ps.is_exact) ++gs.exact_positions;
        else if (ps.is_full) ++gs.deep_positions;
    }
    return gs;
}

inline int run_self_test() {
    init_tables();
    init_zobrist();
    FixedNodeMctsEngine eng0, eng1;
    ExactEndgameSolver eg(1u << 14);
    SelfplayConfig sc{};
    sc.games = 2;
    sc.deep_nodes = 32u;
    sc.fast_nodes = 16u;
    sc.pcr_prob = 0.50;
    sc.temp_turns = 6;
    std::string buf0, buf1;
    const GameStats g0 = play_single_game(0ULL, 0ULL, 0, 12345ULL, 67890ULL, sc, eng0, eng1, eg, buf0);
    const GameStats g1 = play_single_game(1ULL, 0ULL, 1, 12345ULL, 98765ULL, sc, eng0, eng1, eg, buf1);
    if (g0.positions == 0ULL || g1.positions == 0ULL) {
        std::fprintf(stderr, "[SELF-TEST FAIL] Zero positions generated\n");
        return 1;
    }
    std::printf("{\"self_test\":\"PASS\",\"games\":2,\"positions\":%llu,\"mcts_nodes\":%llu,\"exact_nodes\":%llu}\n",
                static_cast<unsigned long long>(g0.positions + g1.positions),
                static_cast<unsigned long long>(g0.total_mcts_nodes + g1.total_mcts_nodes),
                static_cast<unsigned long long>(g0.total_exact_nodes + g1.total_exact_nodes));
    return 0;
}

inline void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s [--games N] [--seed S] [--out file.jsonl] [--threads T]\n"
                 "          [--deep-nodes 512] [--fast-nodes 96] [--pcr-prob 0.25]\n"
                 "          [--temp-turns 10] [--emit-fast 0|1] [--self-test]\n",
                 prog);
}

inline bool parse_cli(int argc, char** argv, SelfplayConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--games" || arg == "--samples") {
            const char* v = need("--games");
            if (!v) return false;
            cfg.games = std::strtoull(v, nullptr, 10);
        } else if (arg == "--seed") {
            const char* v = need("--seed");
            if (!v) return false;
            cfg.seed = std::strtoull(v, nullptr, 10);
        } else if (arg == "--out") {
            const char* v = need("--out");
            if (!v) return false;
            cfg.out_path = v;
        } else if (arg == "--threads") {
            const char* v = need("--threads");
            if (!v) return false;
            cfg.threads = std::atoi(v);
        } else if (arg == "--deep-nodes" || arg == "--visits") {
            const char* v = need("--deep-nodes");
            if (!v) return false;
            cfg.deep_nodes = static_cast<uint32_t>(std::max(16, std::atoi(v)));
        } else if (arg == "--fast-nodes") {
            const char* v = need("--fast-nodes");
            if (!v) return false;
            cfg.fast_nodes = static_cast<uint32_t>(std::max(8, std::atoi(v)));
        } else if (arg == "--pcr-prob") {
            const char* v = need("--pcr-prob");
            if (!v) return false;
            cfg.pcr_prob = std::clamp(std::atof(v), 0.01, 1.0);
        } else if (arg == "--temp-turns") {
            const char* v = need("--temp-turns");
            if (!v) return false;
            cfg.temp_turns = std::clamp(std::atoi(v), 0, MAX_TURNS);
        } else if (arg == "--emit-fast") {
            const char* v = need("--emit-fast");
            if (!v) return false;
            cfg.emit_fast = (std::atoi(v) != 0);
        } else if (arg == "--self-test") {
            cfg.self_test = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return false;
        }
    }
    if (!cfg.self_test && cfg.games == 0ULL) {
        std::fprintf(stderr, "Error: --games must be > 0\n");
        return false;
    }
    if (cfg.threads <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        cfg.threads = (hc > 0u) ? static_cast<int>(hc) : 1;
    }
    return true;
}

} // namespace vesper_selfplay


namespace vesper_selfplay {
inline int run_public_fixed_node_main(int argc, char** argv) {
    vesper_selfplay::SelfplayConfig cfg{};
    if (!vesper_selfplay::parse_cli(argc, argv, cfg)) {
        vesper_selfplay::print_usage(argv[0]);
        return 2;
    }
    if (cfg.self_test) {
        return vesper_selfplay::run_self_test();
    }

    init_tables();
    init_zobrist();

    const auto t_start = std::chrono::steady_clock::now();
    const uint64_t total_pairs = (cfg.games + 1ULL) / 2ULL;
    const int n_threads = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(cfg.threads), total_pairs));

    std::vector<std::string> game_chunks(cfg.games);
    std::atomic<uint64_t> next_pair{0ULL};
    std::atomic<uint64_t> total_positions{0ULL};
    std::atomic<uint64_t> total_deep_pos{0ULL};
    std::atomic<uint64_t> total_exact_pos{0ULL};
    std::atomic<uint64_t> total_mcts_nodes{0ULL};
    std::atomic<uint64_t> total_exact_nodes{0ULL};
    std::atomic<uint64_t> p0_wins{0ULL};
    std::atomic<uint64_t> p1_wins{0ULL};
    std::atomic<uint64_t> draws{0ULL};

    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(n_threads));

    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&]() {
            auto eng0 = std::make_unique<vesper_selfplay::FixedNodeMctsEngine>();
            auto eng1 = std::make_unique<vesper_selfplay::FixedNodeMctsEngine>();
            auto eg_solver = std::make_unique<vesper_selfplay::ExactEndgameSolver>(1u << 16);

            uint64_t l_pos = 0ULL, l_deep = 0ULL, l_exact = 0ULL;
            uint64_t l_mnodes = 0ULL, l_enodes = 0ULL;
            uint64_t l_p0 = 0ULL, l_p1 = 0ULL, l_dr = 0ULL;

            while (true) {
                const uint64_t pid = next_pair.fetch_add(1ULL, std::memory_order_relaxed);
                if (pid >= total_pairs) break;

                const uint64_t gid0 = pid * 2ULL;
                const uint64_t gid1 = gid0 + 1ULL;
                const uint64_t item_seed = cfg.seed ^ (pid * 0x9E3779B97F4A7C15ULL) ^ 0x517CC1B727220A95ULL;
                const uint64_t s_seed0 = cfg.seed ^ (gid0 * 0xBF58476D1CE4E5B9ULL) ^ 0x94D049BB133111EBULL;
                const uint64_t s_seed1 = cfg.seed ^ (gid1 * 0xBF58476D1CE4E5B9ULL) ^ 0xD1B54A32D192ED03ULL;

                const auto gs0 = vesper_selfplay::play_single_game(
                    gid0, pid, 0, item_seed, s_seed0, cfg, *eng0, *eng1, *eg_solver, game_chunks[gid0]);
                l_pos += gs0.positions; l_deep += gs0.deep_positions; l_exact += gs0.exact_positions;
                l_mnodes += gs0.total_mcts_nodes; l_enodes += gs0.total_exact_nodes;
                if (gs0.outcome_p0 > 0) ++l_p0; else if (gs0.outcome_p0 < 0) ++l_p1; else ++l_dr;

                if (gid1 < cfg.games) {
                    const auto gs1 = vesper_selfplay::play_single_game(
                        gid1, pid, 1, item_seed, s_seed1, cfg, *eng0, *eng1, *eg_solver, game_chunks[gid1]);
                    l_pos += gs1.positions; l_deep += gs1.deep_positions; l_exact += gs1.exact_positions;
                    l_mnodes += gs1.total_mcts_nodes; l_enodes += gs1.total_exact_nodes;
                    if (gs1.outcome_p0 > 0) ++l_p0; else if (gs1.outcome_p0 < 0) ++l_p1; else ++l_dr;
                }
            }

            total_positions.fetch_add(l_pos, std::memory_order_relaxed);
            total_deep_pos.fetch_add(l_deep, std::memory_order_relaxed);
            total_exact_pos.fetch_add(l_exact, std::memory_order_relaxed);
            total_mcts_nodes.fetch_add(l_mnodes, std::memory_order_relaxed);
            total_exact_nodes.fetch_add(l_enodes, std::memory_order_relaxed);
            p0_wins.fetch_add(l_p0, std::memory_order_relaxed);
            p1_wins.fetch_add(l_p1, std::memory_order_relaxed);
            draws.fetch_add(l_dr, std::memory_order_relaxed);
        });
    }

    for (auto& th : workers) th.join();

    const std::filesystem::path out_p(cfg.out_path);
    if (out_p.has_parent_path()) {
        std::filesystem::create_directories(out_p.parent_path());
    }

    std::ofstream ofs(cfg.out_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        std::fprintf(stderr, "Error: cannot open output file: %s\n", cfg.out_path.c_str());
        return 1;
    }

    vesper_selfplay::Sha256 sha;
    for (uint64_t i = 0ULL; i < cfg.games; ++i) {
        if (!game_chunks[i].empty()) {
            ofs.write(game_chunks[i].data(), static_cast<std::streamsize>(game_chunks[i].size()));
            sha.update(game_chunks[i]);
        }
    }
    ofs.close();

    const std::string digest = sha.final_hex();
    const std::string sha_path = cfg.out_path + ".sha256";
    {
        std::ofstream sfs(sha_path, std::ios::out | std::ios::trunc);
        if (sfs.is_open()) {
            sfs << digest << "  " << out_p.filename().string() << "\n";
        }
    }

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    const double gps = (elapsed > 0.0) ? (static_cast<double>(cfg.games) / elapsed) : 0.0;
    const double pps = (elapsed > 0.0) ? (static_cast<double>(total_positions.load()) / elapsed) : 0.0;
    const double nps = (elapsed > 0.0) ? (static_cast<double>(total_mcts_nodes.load()) / elapsed) : 0.0;

    std::printf(
        "{\"games\":%llu,\"pairs\":%llu,\"seed\":%llu,\"threads\":%d,"
        "\"deep_nodes\":%u,\"fast_nodes\":%u,\"pcr_prob\":%.3f,"
        "\"positions\":%llu,\"deep_positions\":%llu,\"exact_positions\":%llu,"
        "\"mcts_nodes\":%llu,\"exact_nodes\":%llu,"
        "\"p0_wins\":%llu,\"p1_wins\":%llu,\"draws\":%llu,"
        "\"elapsed_sec\":%.3f,\"games_per_sec\":%.2f,\"positions_per_sec\":%.1f,\"nodes_per_sec\":%.1f,"
        "\"out\":\"%s\",\"sha256\":\"%s\"}\n",
        static_cast<unsigned long long>(cfg.games),
        static_cast<unsigned long long>(total_pairs),
        static_cast<unsigned long long>(cfg.seed),
        n_threads,
        static_cast<unsigned>(cfg.deep_nodes),
        static_cast<unsigned>(cfg.fast_nodes),
        cfg.pcr_prob,
        static_cast<unsigned long long>(total_positions.load()),
        static_cast<unsigned long long>(total_deep_pos.load()),
        static_cast<unsigned long long>(total_exact_pos.load()),
        static_cast<unsigned long long>(total_mcts_nodes.load()),
        static_cast<unsigned long long>(total_exact_nodes.load()),
        static_cast<unsigned long long>(p0_wins.load()),
        static_cast<unsigned long long>(p1_wins.load()),
        static_cast<unsigned long long>(draws.load()),
        elapsed, gps, pps, nps,
        cfg.out_path.c_str(),
        digest.c_str());
    return 0;
}

} // namespace vesper_selfplay
