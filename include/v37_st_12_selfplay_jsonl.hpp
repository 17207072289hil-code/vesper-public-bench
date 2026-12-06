#pragma once
// V3.7 Super-Teacher Core — Part 12: Multi-Threaded KataGo PCR Self-Play, JSONL Writer & CLI

namespace v37_st {

class Sha256 {
public:
    Sha256() noexcept { reset(); }
    void reset() noexcept {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        len_ = 0u;
        total_bits_ = 0ULL;
    }
    void update(const void* data, std::size_t n) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits_ += static_cast<uint64_t>(n) * 8ULL;
        while (n > 0u) {
            const std::size_t take = std::min<std::size_t>(64u - len_, n);
            std::memcpy(buf_ + len_, p, take);
            len_ += take;
            p += take;
            n -= take;
            if (len_ == 64u) {
                compress(buf_);
                len_ = 0u;
            }
        }
    }
    void update(const std::string& s) noexcept { update(s.data(), s.size()); }
    std::string hex_digest() noexcept {
        uint8_t pad[128]{};
        pad[0] = 0x80u;
        const std::size_t pad_len = (len_ < 56u) ? (56u - len_) : (120u - len_);
        const uint64_t saved_bits = total_bits_;
        update(pad, pad_len);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((saved_bits >> (56 - 8 * i)) & 0xFFu);
        update(len_be, 8u);
        char out[65];
        static constexpr char HEX[] = "0123456789abcdef";
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[i * 8 + j] = HEX[(h_[i] >> (28 - 4 * j)) & 0xFu];
            }
        }
        out[64] = '\0';
        return std::string(out, 64u);
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }
    void compress(const uint8_t blk[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffaU,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[4 * i]) << 24)
                 | (static_cast<uint32_t>(blk[4 * i + 1]) << 16)
                 | (static_cast<uint32_t>(blk[4 * i + 2]) << 8)
                 | (static_cast<uint32_t>(blk[4 * i + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
    uint32_t h_[8]{};
    uint8_t  buf_[64]{};
    std::size_t len_ = 0u;
    uint64_t total_bits_ = 0ULL;
};

struct alignas(64) AlignedAtomicCounter {
    std::atomic<uint64_t> val{0ULL};
    uint8_t pad[56]{};
};

struct alignas(64) WorkerTotals {
    uint64_t positions = 0ULL;
    uint64_t deep_positions = 0ULL;
    uint64_t exact_positions = 0ULL;
    uint64_t mcts_nodes = 0ULL;
    uint64_t exact_nodes = 0ULL;
    uint64_t p0_wins = 0ULL;
    uint64_t p1_wins = 0ULL;
    uint64_t draws = 0ULL;

    void merge(const WorkerTotals& o) noexcept {
        positions += o.positions;
        deep_positions += o.deep_positions;
        exact_positions += o.exact_positions;
        mcts_nodes += o.mcts_nodes;
        exact_nodes += o.exact_nodes;
        p0_wins += o.p0_wins;
        p1_wins += o.p1_wins;
        draws += o.draws;
    }
};

struct PendingSample {
    State st{};
    uint8_t perspective = 0u;
    uint8_t is_full = 0u;
    uint8_t is_exact = 0u;
    uint8_t chosen_act = 0u;
    uint32_t nodes = 0u;
    float v_mcts = 0.5f;
    float v_nn = 0.5f;
    int16_t cur_td = 0;
    int16_t cur_ed = 0;
    std::array<float, NUM_ACTIONS> pol{};
};

struct SelfplayConfig {
    uint64_t games = 2000ULL;
    uint64_t seed = 20261205ULL;
    std::string out_path = "v37_super_teacher.jsonl";
    int threads = 0;
    uint32_t deep_nodes = 1024u;
    uint32_t fast_nodes = 96u;
    double pcr_prob = 0.25;
    int temp_turns = 10;
    int exact_rem = 3;
    bool emit_fast = false;
    bool self_test = false;
};

struct GameStats {
    uint64_t positions = 0ULL;
    uint64_t deep_positions = 0ULL;
    uint64_t exact_positions = 0ULL;
    uint64_t total_mcts_nodes = 0ULL;
    uint64_t total_exact_nodes = 0ULL;
    int outcome_p0 = 0;
};

inline const char* active_simd_tier() noexcept {
#if defined(TB_USE_AVX512_VNNI)
    return "AVX512_VNNI";
#elif defined(TB_USE_AVX2)
    return "AVX2_FMA";
#elif defined(TB_USE_SSE2)
    return "SSE2";
#elif defined(TB_USE_NEON)
    return "NEON";
#else
    return "SCALAR";
#endif
}

inline void append_sample_jsonl(std::string& out, uint64_t gid, uint64_t pair_id, int swap_flag,
                                const PendingSample& ps, float z_final, int final_td, int final_ed) {
    char buf[832];
    const int n = std::snprintf(
        buf, sizeof(buf),
        "{\"g\":%llu,\"pair\":%llu,\"sw\":%d,\"t\":%d,\"p\":%u,\"full\":%u,\"ex\":%u,\"nd\":%u,"
        "\"own\":[%llu,%llu],\"tr\":[%llu,%llu],\"ob\":%llu,\"ov\":%llu,"
        "\"pos\":[%d,%d],\"sp\":[%d,%d],\"e\":[%d,%d],\"st\":[%u,%u],"
        "\"v\":%.5f,\"v_nn\":%.5f,\"z\":%.1f,\"td\":%d,\"ed\":%d,\"ctd\":%d,\"ced\":%d,\"a\":%u,"
        "\"pol\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f],\"teacher\":\"v5_gen7_st\"}\n",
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
                                  V37SuperTeacherEngine& eng0, V37SuperTeacherEngine& eng1,
                                  FastRem4Solver& eg_solver,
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
        if (s.turn % 3 == 0) spawn_items_official(s, item_rng);

        const int rem = MAX_TURNS - static_cast<int>(s.turn);
        int a0 = ACT_SHIELD, a1 = ACT_SHIELD;

        if (cfg.exact_rem > 0 && rem >= 1 && rem <= cfg.exact_rem &&
            spawns_remaining_after_turn(static_cast<int>(s.turn)) == 0) {
            const ExactAnchorSol sol = solve_exact_rem3_anchor(eg_solver, s, rem);
            gs.total_exact_nodes += sol.nodes_visited;
            a0 = sample_from_policy(sol.p0, srng);
            a1 = sample_from_policy(sol.p1, srng);

            const float nn0 = eval_prob_cached(s, false);
            const State sf = flip_perspective(s);
            const int td0 = fast_popcnt(s.own[0] & BOARD_MASK) - fast_popcnt(s.own[1] & BOARD_MASK);
            const int ed0 = static_cast<int>(s.energy[0]) - static_cast<int>(s.energy[1]);

            PendingSample ps0{};
            ps0.st = s; ps0.perspective = 0u; ps0.is_full = 1u; ps0.is_exact = 1u;
            ps0.chosen_act = static_cast<uint8_t>(a0);
            ps0.nodes = static_cast<uint32_t>(std::min<uint64_t>(sol.nodes_visited, 0xFFFFFFFFULL));
            ps0.v_mcts = sol.value; ps0.v_nn = nn0;
            ps0.cur_td = static_cast<int16_t>(td0); ps0.cur_ed = static_cast<int16_t>(ed0);
            ps0.pol = sol.p0;
            traj.push_back(ps0);

            PendingSample ps1{};
            ps1.st = sf; ps1.perspective = 1u; ps1.is_full = 1u; ps1.is_exact = 1u;
            ps1.chosen_act = static_cast<uint8_t>(a1); ps1.nodes = ps0.nodes;
            ps1.v_mcts = 1.0f - sol.value; ps1.v_nn = 1.0f - nn0;
            ps1.cur_td = static_cast<int16_t>(-td0); ps1.cur_ed = static_cast<int16_t>(-ed0);
            ps1.pol = sol.p1;
            traj.push_back(ps1);
        } else {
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
                ps0.st = s; ps0.perspective = 0u; ps0.is_full = is_deep ? 1u : 0u; ps0.is_exact = 0u;
                ps0.chosen_act = static_cast<uint8_t>(a0); ps0.nodes = r0.nodes_done;
                ps0.v_mcts = r0.root_q; ps0.v_nn = r0.root_nn;
                ps0.cur_td = static_cast<int16_t>(td0); ps0.cur_ed = static_cast<int16_t>(ed0);
                ps0.pol = r0.policy;
                traj.push_back(ps0);

                PendingSample ps1{};
                ps1.st = sf; ps1.perspective = 1u; ps1.is_full = is_deep ? 1u : 0u; ps1.is_exact = 0u;
                ps1.chosen_act = static_cast<uint8_t>(a1); ps1.nodes = r1.nodes_done;
                ps1.v_mcts = r1.root_q; ps1.v_nn = r1.root_nn;
                ps1.cur_td = static_cast<int16_t>(-td0); ps1.cur_ed = static_cast<int16_t>(-ed0);
                ps1.pol = r1.policy;
                traj.push_back(ps1);
            }
        }

        step_state(s, a0, a1);
    }

    const float z0 = terminal_value_p0(s);
    const int final_td0 = fast_popcnt(s.own[0] & BOARD_MASK) - fast_popcnt(s.own[1] & BOARD_MASK);
    const int final_ed0 = static_cast<int>(s.energy[0]) - static_cast<int>(s.energy[1]);
    gs.outcome_p0 = (z0 > 0.75f) ? 1 : ((z0 < 0.25f) ? -1 : 0);

    out_jsonl.clear();
    out_jsonl.reserve(traj.size() * 340u);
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
    init_v37_all();
    init_zobrist();

    V37SuperTeacherEngine eng0, eng1;
    FastRem4Solver eg{};
    SelfplayConfig sc{};
    sc.games = 2ULL; sc.deep_nodes = 64u; sc.fast_nodes = 16u;
    sc.pcr_prob = 0.50; sc.temp_turns = 6; sc.exact_rem = 3;

    std::string b0, b1;
    const GameStats g0 = play_single_game(0ULL, 0ULL, 0, 12345ULL, 67890ULL, sc, eng0, eng1, eg, b0);
    const GameStats g1 = play_single_game(1ULL, 0ULL, 1, 12345ULL, 98765ULL, sc, eng0, eng1, eg, b1);
    if (g0.positions == 0ULL || g1.positions == 0ULL || (g0.exact_positions + g1.exact_positions) == 0ULL) {
        std::fprintf(stderr, "[SELF-TEST FAIL] Zero positions or zero exact Rem3 anchors\n");
        return 1;
    }
    std::printf(
        "{\"self_test\":\"PASS\",\"teacher\":\"v5_gen7_st\",\"simd\":\"%s\",\"games\":2,"
        "\"positions\":%llu,\"exact_positions\":%llu,\"mcts_nodes\":%llu,\"exact_nodes\":%llu}\n",
        active_simd_tier(),
        static_cast<unsigned long long>(g0.positions + g1.positions),
        static_cast<unsigned long long>(g0.exact_positions + g1.exact_positions),
        static_cast<unsigned long long>(g0.total_mcts_nodes + g1.total_mcts_nodes),
        static_cast<unsigned long long>(g0.total_exact_nodes + g1.total_exact_nodes));
    return 0;
}

inline void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s [--games N] [--seed S] [--out file.jsonl] [--threads T]\n"
                 "          [--deep-nodes 1024] [--fast-nodes 96] [--pcr-prob 0.25]\n"
                 "          [--temp-turns 10] [--exact-rem 3] [--emit-fast 0|1] [--self-test]\n",
                 prog);
}

inline bool parse_cli(int argc, char** argv, SelfplayConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--games") {
            const char* v = need("--games"); if (!v) return false;
            cfg.games = static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
        } else if (a == "--seed") {
            const char* v = need("--seed"); if (!v) return false;
            cfg.seed = static_cast<uint64_t>(std::strtoull(v, nullptr, 10));
        } else if (a == "--out") {
            const char* v = need("--out"); if (!v) return false;
            cfg.out_path = v;
        } else if (a == "--threads") {
            const char* v = need("--threads"); if (!v) return false;
            cfg.threads = std::atoi(v);
        } else if (a == "--deep-nodes" || a == "--nodes") {
            const char* v = need(a.c_str()); if (!v) return false;
            cfg.deep_nodes = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (a == "--fast-nodes") {
            const char* v = need("--fast-nodes"); if (!v) return false;
            cfg.fast_nodes = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (a == "--pcr-prob") {
            const char* v = need("--pcr-prob"); if (!v) return false;
            cfg.pcr_prob = std::atof(v);
        } else if (a == "--temp-turns") {
            const char* v = need("--temp-turns"); if (!v) return false;
            cfg.temp_turns = std::atoi(v);
        } else if (a == "--exact-rem") {
            const char* v = need("--exact-rem"); if (!v) return false;
            cfg.exact_rem = std::clamp(std::atoi(v), 0, 3);
        } else if (a == "--emit-fast") {
            const char* v = need("--emit-fast"); if (!v) return false;
            cfg.emit_fast = (std::atoi(v) != 0);
        } else if (a == "--self-test") {
            cfg.self_test = true;
        } else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

inline int run_v37_super_teacher_main(int argc, char** argv) {
    SelfplayConfig cfg{};
    if (!parse_cli(argc, argv, cfg)) {
        print_usage(argv[0]);
        return 2;
    }
    if (cfg.self_test) return run_self_test();
    if (cfg.games == 0ULL) {
        std::fprintf(stderr, "Error: --games must be > 0\n");
        return 2;
    }

    init_v37_all();
    init_zobrist();

    int n_threads = cfg.threads;
    if (n_threads <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        n_threads = (hc > 0u) ? static_cast<int>(hc) : 4;
    }
    n_threads = std::clamp(n_threads, 1, 64);

    const uint64_t n_pairs = (cfg.games + 1ULL) / 2ULL;
    std::vector<std::string> game_chunks(static_cast<std::size_t>(cfg.games));
    AlignedAtomicCounter next_pair{};
    std::vector<WorkerTotals> tstats(static_cast<std::size_t>(n_threads));

    std::fprintf(stderr,
                 "[V37-SUPER-TEACHER] simd=%s threads=%d games=%llu deep=%u fast=%u pcr=%.3f exact_rem=%d\n",
                 active_simd_tier(), n_threads,
                 static_cast<unsigned long long>(cfg.games),
                 static_cast<unsigned>(cfg.deep_nodes),
                 static_cast<unsigned>(cfg.fast_nodes),
                 cfg.pcr_prob, cfg.exact_rem);

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(n_threads));

    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            WorkerTotals& wt = tstats[static_cast<std::size_t>(tid)];
            V37SuperTeacherEngine eng0, eng1;
            FastRem4Solver eg{};
            for (;;) {
                const uint64_t pid = next_pair.val.fetch_add(1ULL, std::memory_order_relaxed);
                if (pid >= n_pairs) break;
                const uint64_t item_seed = cfg.seed ^ (pid * 0x9e3779b97f4a7c15ULL + 0x243f6a8885a308d3ULL);
                for (int sw = 0; sw < 2; ++sw) {
                    const uint64_t gid = pid * 2ULL + static_cast<uint64_t>(sw);
                    if (gid >= cfg.games) break;
                    const uint64_t search_seed = item_seed ^ (static_cast<uint64_t>(sw + 1) * 0xbf58476d1ce4e5b9ULL);
                    const GameStats gs = play_single_game(
                        gid, pid, sw, item_seed, search_seed, cfg, eng0, eng1, eg,
                        game_chunks[static_cast<std::size_t>(gid)]);
                    wt.positions += gs.positions;
                    wt.deep_positions += gs.deep_positions;
                    wt.exact_positions += gs.exact_positions;
                    wt.mcts_nodes += gs.total_mcts_nodes;
                    wt.exact_nodes += gs.total_exact_nodes;
                    if (gs.outcome_p0 > 0) ++wt.p0_wins;
                    else if (gs.outcome_p0 < 0) ++wt.p1_wins;
                    else ++wt.draws;
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    WorkerTotals total{};
    for (const auto& wt : tstats) total.merge(wt);

    std::FILE* fp = std::fopen(cfg.out_path.c_str(), "wb");
    if (!fp) {
        std::fprintf(stderr, "Error: cannot open output file: %s\n", cfg.out_path.c_str());
        return 1;
    }
    static constexpr std::size_t IO_BUF_SZ = 65536u;
    std::vector<char> io_buf(IO_BUF_SZ);
    std::setvbuf(fp, io_buf.data(), _IOFBF, IO_BUF_SZ);

    Sha256 sha;
    for (uint64_t i = 0ULL; i < cfg.games; ++i) {
        const std::string& chunk = game_chunks[static_cast<std::size_t>(i)];
        if (!chunk.empty()) {
            std::fwrite(chunk.data(), 1u, chunk.size(), fp);
            sha.update(chunk);
        }
    }
    std::fflush(fp);
    std::fclose(fp);

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
    const std::string digest = sha.hex_digest();

    std::printf(
        "{\"games\":%llu,\"pairs\":%llu,\"seed\":%llu,\"threads\":%d,\"teacher\":\"v5_gen7_st\","
        "\"simd\":\"%s\",\"deep_nodes\":%u,\"fast_nodes\":%u,\"pcr_prob\":%.3f,\"exact_rem\":%d,"
        "\"positions\":%llu,\"deep_positions\":%llu,\"exact_positions\":%llu,"
        "\"mcts_nodes\":%llu,\"exact_nodes\":%llu,\"p0_wins\":%llu,\"p1_wins\":%llu,\"draws\":%llu,"
        "\"elapsed_sec\":%.3f,\"games_per_sec\":%.2f,\"positions_per_sec\":%.1f,\"nodes_per_sec\":%.1f,"
        "\"out\":\"%s\",\"sha256\":\"%s\"}\n",
        static_cast<unsigned long long>(cfg.games),
        static_cast<unsigned long long>(n_pairs),
        static_cast<unsigned long long>(cfg.seed),
        n_threads,
        active_simd_tier(),
        static_cast<unsigned>(cfg.deep_nodes),
        static_cast<unsigned>(cfg.fast_nodes),
        cfg.pcr_prob,
        cfg.exact_rem,
        static_cast<unsigned long long>(total.positions),
        static_cast<unsigned long long>(total.deep_positions),
        static_cast<unsigned long long>(total.exact_positions),
        static_cast<unsigned long long>(total.mcts_nodes),
        static_cast<unsigned long long>(total.exact_nodes),
        static_cast<unsigned long long>(total.p0_wins),
        static_cast<unsigned long long>(total.p1_wins),
        static_cast<unsigned long long>(total.draws),
        elapsed,
        static_cast<double>(cfg.games) / elapsed,
        static_cast<double>(total.positions) / elapsed,
        static_cast<double>(total.mcts_nodes) / elapsed,
        cfg.out_path.c_str(),
        digest.c_str());
    return 0;
}

} // namespace v37_st
