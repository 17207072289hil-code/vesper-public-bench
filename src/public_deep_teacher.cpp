// Public Deep Super-Teacher Dual-Label Engine — V5.0-Gen7 Core (1024..16384+ Nodes)
// Emits Value (root_q, z) + Full 11-Dim Dual Root Policy (pi0, pi1) + Exact Rem3 Anchors
// Zero external dependencies; strict GCC 13 -Wall -Wextra -Werror clean.
#include "../include/v37_st_00_all.hpp"

namespace v5_deep {

using namespace v37_st;

struct DeepSample {
    State st{};
    uint8_t perspective = 0u;
    uint8_t is_full = 0u;
    uint8_t is_exact = 0u;
    uint8_t chosen_act = 0u;
    uint32_t nodes = 0u;
    float root_q = 0.5f;
    float v_nn = 0.5f;
    int16_t cur_td = 0;
    int16_t cur_ed = 0;
    std::array<float, NUM_ACTIONS> pi0{};
    std::array<float, NUM_ACTIONS> pi1{};
};

struct DeepConfig {
    uint64_t games = 200ULL;
    uint64_t seed = 20261206ULL;
    std::string out_path = "deep_teacher.jsonl";
    int threads = 0;
    uint32_t deep_nodes = 8192u;
    uint32_t fast_nodes = 128u;
    double pcr_prob = 0.40;
    double mid_boost = 0.65;
    int mid_turn_lo = 4;
    int mid_turn_hi = 24;
    int temp_turns = 12;
    int exact_rem = 3;
    bool emit_fast = false;
    bool self_test = false;
};

inline void append_deep_jsonl(std::string& out, uint64_t gid, uint64_t pair_id, int swap_flag,
                              const DeepSample& ds, float z_final, int final_td, int final_ed,
                              const char* teacher_tag) {
    char buf[1536];
    const int n = std::snprintf(
        buf, sizeof(buf),
        "{\"g\":%llu,\"pair\":%llu,\"sw\":%d,\"t\":%d,\"p\":%u,\"full\":%u,\"ex\":%u,\"nd\":%u,"
        "\"own\":[%llu,%llu],\"tr\":[%llu,%llu],\"ob\":%llu,\"ov\":%llu,"
        "\"pos\":[%d,%d],\"sp\":[%d,%d],\"e\":[%d,%d],\"st\":[%u,%u],"
        "\"v\":%.5f,\"root_q\":%.5f,\"v_nn\":%.5f,\"z\":%.1f,\"td\":%d,\"ed\":%d,\"ctd\":%d,\"ced\":%d,\"a\":%u,"
        "\"pol\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f],"
        "\"pi0\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f],"
        "\"pi1\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f],"
        "\"teacher\":\"%s\"}\n",
        static_cast<unsigned long long>(gid),
        static_cast<unsigned long long>(pair_id),
        swap_flag,
        static_cast<int>(ds.st.turn),
        static_cast<unsigned>(ds.perspective),
        static_cast<unsigned>(ds.is_full),
        static_cast<unsigned>(ds.is_exact),
        static_cast<unsigned>(ds.nodes),
        static_cast<unsigned long long>(ds.st.own[0] & BOARD_MASK),
        static_cast<unsigned long long>(ds.st.own[1] & BOARD_MASK),
        static_cast<unsigned long long>(ds.st.trap[0] & BOARD_MASK),
        static_cast<unsigned long long>(ds.st.trap[1] & BOARD_MASK),
        static_cast<unsigned long long>(ds.st.orb_mask & BOARD_MASK),
        static_cast<unsigned long long>(ds.st.ovl_mask & BOARD_MASK),
        static_cast<int>(ds.st.pos[0]),
        static_cast<int>(ds.st.pos[1]),
        static_cast<int>(ds.st.spawn[0]),
        static_cast<int>(ds.st.spawn[1]),
        static_cast<int>(ds.st.energy[0]),
        static_cast<int>(ds.st.energy[1]),
        static_cast<unsigned>(ds.st.stunned[0]),
        static_cast<unsigned>(ds.st.stunned[1]),
        ds.root_q,
        ds.root_q,
        ds.v_nn,
        z_final,
        final_td,
        final_ed,
        static_cast<int>(ds.cur_td),
        static_cast<int>(ds.cur_ed),
        static_cast<unsigned>(ds.chosen_act),
        ds.pi0[0], ds.pi0[1], ds.pi0[2], ds.pi0[3], ds.pi0[4], ds.pi0[5],
        ds.pi0[6], ds.pi0[7], ds.pi0[8], ds.pi0[9], ds.pi0[10],
        ds.pi0[0], ds.pi0[1], ds.pi0[2], ds.pi0[3], ds.pi0[4], ds.pi0[5],
        ds.pi0[6], ds.pi0[7], ds.pi0[8], ds.pi0[9], ds.pi0[10],
        ds.pi1[0], ds.pi1[1], ds.pi1[2], ds.pi1[3], ds.pi1[4], ds.pi1[5],
        ds.pi1[6], ds.pi1[7], ds.pi1[8], ds.pi1[9], ds.pi1[10],
        teacher_tag);
    if (n > 0 && n < static_cast<int>(sizeof(buf))) {
        out.append(buf, static_cast<std::size_t>(n));
    }
}

inline GameStats play_deep_game(uint64_t gid, uint64_t pair_id, int swap_flag,
                                uint64_t item_seed, uint64_t search_seed,
                                const DeepConfig& cfg, const char* teacher_tag,
                                V37SuperTeacherEngine& eng0, V37SuperTeacherEngine& eng1,
                                FastRem4Solver& eg_solver, std::string& out_jsonl) {
    eng0.reset_game();
    eng1.reset_game();
    SplitMix64 item_rng(item_seed);
    SplitMix64 srng(search_seed);
    State s = make_initial_state();

    std::vector<DeepSample> traj;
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

            DeepSample ds0{};
            ds0.st = s; ds0.perspective = 0u; ds0.is_full = 1u; ds0.is_exact = 1u;
            ds0.chosen_act = static_cast<uint8_t>(a0);
            ds0.nodes = static_cast<uint32_t>(std::min<uint64_t>(sol.nodes_visited, 0xFFFFFFFFULL));
            ds0.root_q = sol.value; ds0.v_nn = nn0;
            ds0.cur_td = static_cast<int16_t>(td0); ds0.cur_ed = static_cast<int16_t>(ed0);
            ds0.pi0 = sol.p0; ds0.pi1 = sol.p1;
            traj.push_back(ds0);

            DeepSample ds1{};
            ds1.st = sf; ds1.perspective = 1u; ds1.is_full = 1u; ds1.is_exact = 1u;
            ds1.chosen_act = static_cast<uint8_t>(a1); ds1.nodes = ds0.nodes;
            ds1.root_q = 1.0f - sol.value; ds1.v_nn = 1.0f - nn0;
            ds1.cur_td = static_cast<int16_t>(-td0); ds1.cur_ed = static_cast<int16_t>(-ed0);
            ds1.pi0 = sol.p1; ds1.pi1 = sol.p0;
            traj.push_back(ds1);
        } else {
            const int turn_i = static_cast<int>(s.turn);
            const bool in_mid = (turn_i >= cfg.mid_turn_lo && turn_i <= cfg.mid_turn_hi);
            const double p_deep = in_mid ? std::max(cfg.pcr_prob, cfg.mid_boost) : cfg.pcr_prob;
            const bool is_deep = (srng.next_unit() < p_deep);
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

                DeepSample ds0{};
                ds0.st = s; ds0.perspective = 0u; ds0.is_full = is_deep ? 1u : 0u; ds0.is_exact = 0u;
                ds0.chosen_act = static_cast<uint8_t>(a0); ds0.nodes = r0.nodes_done;
                ds0.root_q = r0.root_q; ds0.v_nn = r0.root_nn;
                ds0.cur_td = static_cast<int16_t>(td0); ds0.cur_ed = static_cast<int16_t>(ed0);
                ds0.pi0 = r0.policy; ds0.pi1 = r0.opp_policy;
                traj.push_back(ds0);

                DeepSample ds1{};
                ds1.st = sf; ds1.perspective = 1u; ds1.is_full = is_deep ? 1u : 0u; ds1.is_exact = 0u;
                ds1.chosen_act = static_cast<uint8_t>(a1); ds1.nodes = r1.nodes_done;
                ds1.root_q = r1.root_q; ds1.v_nn = r1.root_nn;
                ds1.cur_td = static_cast<int16_t>(-td0); ds1.cur_ed = static_cast<int16_t>(-ed0);
                ds1.pi0 = r1.policy; ds1.pi1 = r1.opp_policy;
                traj.push_back(ds1);
            }
        }

        step_state(s, a0, a1);
    }

    const float z0 = terminal_value_p0(s);
    const int final_td0 = fast_popcnt(s.own[0] & BOARD_MASK) - fast_popcnt(s.own[1] & BOARD_MASK);
    const int final_ed0 = static_cast<int>(s.energy[0]) - static_cast<int>(s.energy[1]);
    gs.outcome_p0 = (z0 > 0.75f) ? 1 : ((z0 < 0.25f) ? -1 : 0);

    out_jsonl.clear();
    out_jsonl.reserve(traj.size() * 640u);
    for (const auto& ds : traj) {
        const float z_p = (ds.perspective == 0u) ? z0 : (1.0f - z0);
        const int td_p = (ds.perspective == 0u) ? final_td0 : -final_td0;
        const int ed_p = (ds.perspective == 0u) ? final_ed0 : -final_ed0;
        append_deep_jsonl(out_jsonl, gid, pair_id, swap_flag, ds, z_p, td_p, ed_p, teacher_tag);
        ++gs.positions;
        if (ds.is_exact) ++gs.exact_positions;
        else if (ds.is_full) ++gs.deep_positions;
    }
    return gs;
}

inline void print_deep_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s [--nodes 8192] [--fast-nodes 128] [--games 200] [--seed S]\n"
                 "          [--out file.jsonl] [--threads T] [--pcr-prob 0.40] [--mid-boost 0.65]\n"
                 "          [--temp-turns 12] [--exact-rem 3] [--emit-fast 0|1] [--self-test]\n",
                 prog);
}

inline bool parse_deep_cli(int argc, char** argv, DeepConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--nodes" || a == "--deep-nodes") {
            const char* v = need(a.c_str()); if (!v) return false;
            cfg.deep_nodes = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (a == "--fast-nodes") {
            const char* v = need("--fast-nodes"); if (!v) return false;
            cfg.fast_nodes = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (a == "--games") {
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
        } else if (a == "--pcr-prob") {
            const char* v = need("--pcr-prob"); if (!v) return false;
            cfg.pcr_prob = std::clamp(std::atof(v), 0.0, 1.0);
        } else if (a == "--mid-boost") {
            const char* v = need("--mid-boost"); if (!v) return false;
            cfg.mid_boost = std::clamp(std::atof(v), 0.0, 1.0);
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
            print_deep_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

inline int run_deep_self_test() {
    init_v37_all();
    init_zobrist();
    V37SuperTeacherEngine eng0, eng1;
    FastRem4Solver eg{};
    DeepConfig sc{};
    sc.games = 2ULL; sc.deep_nodes = 128u; sc.fast_nodes = 32u;
    sc.pcr_prob = 0.50; sc.mid_boost = 0.75; sc.temp_turns = 8; sc.exact_rem = 3;

    std::string b0, b1;
    const GameStats g0 = play_deep_game(0ULL, 0ULL, 0, 12345ULL, 67890ULL, sc, "v5_gen7_deep_128n", eng0, eng1, eg, b0);
    const GameStats g1 = play_deep_game(1ULL, 0ULL, 1, 12345ULL, 98765ULL, sc, "v5_gen7_deep_128n", eng0, eng1, eg, b1);
    if (g0.positions == 0ULL || g1.positions == 0ULL || b0.find("\"pi1\":[") == std::string::npos) {
        std::fprintf(stderr, "[DEEP-SELF-TEST FAIL] Missing positions or dual-policy fields\n");
        return 1;
    }
    std::printf(
        "{\"self_test\":\"PASS\",\"teacher\":\"v5_gen7_deep_128n\",\"simd\":\"%s\",\"games\":2,"
        "\"positions\":%llu,\"deep_positions\":%llu,\"exact_positions\":%llu}\n",
        active_simd_tier(),
        static_cast<unsigned long long>(g0.positions + g1.positions),
        static_cast<unsigned long long>(g0.deep_positions + g1.deep_positions),
        static_cast<unsigned long long>(g0.exact_positions + g1.exact_positions));
    return 0;
}

inline int run_deep_teacher_main(int argc, char** argv) {
    DeepConfig cfg{};
    if (!parse_deep_cli(argc, argv, cfg)) {
        print_deep_usage(argv[0]);
        return 2;
    }
    if (cfg.self_test) return run_deep_self_test();
    if (cfg.games == 0ULL || cfg.deep_nodes == 0u) {
        std::fprintf(stderr, "Error: --games and --nodes must be > 0\n");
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

    char teacher_tag[64];
    std::snprintf(teacher_tag, sizeof(teacher_tag), "v5_gen7_deep_%un", static_cast<unsigned>(cfg.deep_nodes));

    const uint64_t n_pairs = (cfg.games + 1ULL) / 2ULL;
    std::vector<std::string> game_chunks(static_cast<std::size_t>(cfg.games));
    AlignedAtomicCounter next_pair{};
    std::vector<WorkerTotals> tstats(static_cast<std::size_t>(n_threads));

    std::fprintf(stderr,
                 "[V5-DEEP-TEACHER] tag=%s simd=%s threads=%d games=%llu nodes=%u fast=%u pcr=%.2f mid=%.2f exact_rem=%d\n",
                 teacher_tag, active_simd_tier(), n_threads,
                 static_cast<unsigned long long>(cfg.games),
                 static_cast<unsigned>(cfg.deep_nodes),
                 static_cast<unsigned>(cfg.fast_nodes),
                 cfg.pcr_prob, cfg.mid_boost, cfg.exact_rem);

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
                    const GameStats gs = play_deep_game(
                        gid, pid, sw, item_seed, search_seed, cfg, teacher_tag, eng0, eng1, eg,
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
        "{\"games\":%llu,\"pairs\":%llu,\"seed\":%llu,\"threads\":%d,\"teacher\":\"%s\","
        "\"simd\":\"%s\",\"deep_nodes\":%u,\"fast_nodes\":%u,\"pcr_prob\":%.3f,\"mid_boost\":%.3f,"
        "\"exact_rem\":%d,\"positions\":%llu,\"deep_positions\":%llu,\"exact_positions\":%llu,"
        "\"mcts_nodes\":%llu,\"exact_nodes\":%llu,\"p0_wins\":%llu,\"p1_wins\":%llu,\"draws\":%llu,"
        "\"elapsed_sec\":%.3f,\"games_per_sec\":%.2f,\"positions_per_sec\":%.1f,\"nodes_per_sec\":%.1f,"
        "\"out\":\"%s\",\"sha256\":\"%s\"}\n",
        static_cast<unsigned long long>(cfg.games),
        static_cast<unsigned long long>(n_pairs),
        static_cast<unsigned long long>(cfg.seed),
        n_threads,
        teacher_tag,
        active_simd_tier(),
        static_cast<unsigned>(cfg.deep_nodes),
        static_cast<unsigned>(cfg.fast_nodes),
        cfg.pcr_prob,
        cfg.mid_boost,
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

} // namespace v5_deep

int main(int argc, char** argv) {
    return v5_deep::run_deep_teacher_main(argc, argv);
}
