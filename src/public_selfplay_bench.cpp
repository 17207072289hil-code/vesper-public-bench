#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include "github_runner_zen_turbo.hpp"

namespace {

constexpr int GRID_N = 7;
constexpr int CELLS = 49;
constexpr int MAX_TURNS = 60;
constexpr int NUM_ACTS = 10; // WAIT, M_U/D/L/R, D_U/D/L/R, SHIELD

constexpr int DX[4] = {0, 0, -1, 1};
constexpr int DY[4] = {-1, 1, 0, 0};

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    int range(int n) noexcept { return static_cast<int>(next() % static_cast<uint64_t>(n)); }
};

inline int step_cell(int sq, int dir) noexcept {
    int x = sq % GRID_N + DX[dir];
    int y = sq / GRID_N + DY[dir];
    if (x < 0 || x >= GRID_N || y < 0 || y >= GRID_N) return -1;
    return y * GRID_N + x;
}

struct State {
    uint64_t own[2] = {1ULL << 0, 1ULL << 48};
    uint64_t orbs = 0;
    int pos[2] = {0, 48};
    int energy[2] = {20, 20};
    int stunned[2] = {0, 0};
    int turn = 0;
};

inline int popcnt64(uint64_t x) noexcept { return __builtin_popcountll(x); }

void init_state(State& st, SplitMix64& rng) noexcept {
    st = State{};
    st.orbs = (1ULL << 24);
    for (int k = 0; k < 2; ++k) {
        int c = rng.range(CELLS);
        int sym = (CELLS - 1) - c;
        if (c != 0 && c != 48 && sym != 0 && sym != 48) {
            st.orbs |= (1ULL << c) | (1ULL << sym);
        }
    }
}

int gen_legal(const State& st, int p, int out[NUM_ACTS]) noexcept {
    if (st.stunned[p] > 0) {
        out[0] = 0;
        return 1;
    }
    int n = 0;
    out[n++] = 0; // WAIT
    for (int d = 0; d < 4; ++d) {
        if (step_cell(st.pos[p], d) >= 0) out[n++] = 1 + d;
    }
    if (st.energy[p] >= 3) {
        for (int d = 0; d < 4; ++d) {
            // Allow 1-cell edge dash as well as 2-cell dash
            if (step_cell(st.pos[p], d) >= 0) out[n++] = 5 + d;
        }
    }
    if (st.energy[p] >= 2) out[n++] = 9; // SHIELD
    return n;
}

int score_action(const State& st, int p, int a, SplitMix64& rng) noexcept {
    int opp = 1 - p;
    int cur = st.pos[p];
    int dst = cur;
    int sc = rng.range(7);
    if (a >= 1 && a <= 4) {
        dst = step_cell(cur, a - 1);
        if (dst < 0) return -1000;
    } else if (a >= 5 && a <= 8) {
        int mid = step_cell(cur, a - 5);
        if (mid < 0) return -1000;
        int d2 = step_cell(mid, a - 5);
        dst = (d2 >= 0) ? d2 : mid;
        sc -= 3;
        if (st.orbs & (1ULL << mid)) sc += 18;
    } else if (a == 9) {
        int dist = std::abs((cur % 7) - (st.pos[opp] % 7)) + std::abs((cur / 7) - (st.pos[opp] / 7));
        sc += (dist <= 2) ? 14 : -8;
    } else {
        sc -= 4;
    }
    uint64_t bit = 1ULL << dst;
    if (st.orbs & bit) sc += 22;
    if (!(st.own[p] & bit)) sc += (st.own[opp] & bit) ? 16 : 11;
    int d_center = std::abs((dst % 7) - 3) + std::abs((dst / 7) - 3);
    sc += (6 - d_center);
    return sc;
}

int choose_move(const State& st, int p, SplitMix64& rng) noexcept {
    int acts[NUM_ACTS];
    int n = gen_legal(st, p, acts);
    int best_a = acts[0];
    int best_s = -100000;
    for (int i = 0; i < n; ++i) {
        int s = score_action(st, p, acts[i], rng);
        if (s > best_s) {
            best_s = s;
            best_a = acts[i];
        }
    }
    return best_a;
}

void step_state(State& st, int a0, int a1) noexcept {
    int acts[2] = {a0, a1};
    int nxt[2] = {st.pos[0], st.pos[1]};
    bool shield[2] = {false, false};
    bool dash[2] = {false, false};

    for (int p = 0; p < 2; ++p) {
        if (st.stunned[p] > 0) {
            st.stunned[p]--;
            continue;
        }
        int a = acts[p];
        if (a >= 1 && a <= 4) {
            int d1 = step_cell(st.pos[p], a - 1);
            if (d1 >= 0) nxt[p] = d1;
        } else if (a >= 5 && a <= 8 && st.energy[p] >= 3) {
            int d1 = step_cell(st.pos[p], a - 5);
            if (d1 >= 0) {
                int d2 = step_cell(d1, a - 5);
                nxt[p] = (d2 >= 0) ? d2 : d1;
                dash[p] = true;
                st.energy[p] -= 3;
                if (st.orbs & (1ULL << d1)) {
                    st.orbs &= ~(1ULL << d1);
                    st.energy[p] = std::min(30, st.energy[p] + 4);
                }
            }
        } else if (a == 9 && st.energy[p] >= 2) {
            shield[p] = true;
            st.energy[p] -= 2;
        }
    }

    if (nxt[0] == nxt[1]) {
        if (dash[0] && shield[1]) {
            st.energy[0] -= 8;
            st.stunned[0] = 1;
        } else if (dash[1] && shield[0]) {
            st.energy[1] -= 8;
            st.stunned[1] = 1;
        } else {
            st.energy[0] -= 2;
            st.energy[1] -= 2;
        }
    } else {
        for (int p = 0; p < 2; ++p) {
            st.pos[p] = nxt[p];
            uint64_t b = 1ULL << st.pos[p];
            st.own[p] |= b;
            st.own[1 - p] &= ~b;
            if (st.orbs & b) {
                st.orbs &= ~b;
                st.energy[p] = std::min(30, st.energy[p] + 4);
            }
        }
    }
    st.turn++;
}

int judge_result(const State& st) noexcept {
    bool ko0 = (st.energy[0] <= 0);
    bool ko1 = (st.energy[1] <= 0);
    if (ko0 && ko1) return 0; // DOUBLE_KO draw
    if (ko0) return -1;
    if (ko1) return 1;
    int s0 = popcnt64(st.own[0]) * 10 + st.energy[0];
    int s1 = popcnt64(st.own[1]) * 10 + st.energy[1];
    if (s0 > s1) return 1;
    if (s0 < s1) return -1;
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    int total_games = 2000;
    uint64_t seed = 20261205ULL;
    std::string out_path = "shard_out.jsonl";

    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--games") == 0) total_games = std::max(10, std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--seed") == 0) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--out") == 0) out_path = argv[++i];
    }

    const auto hw = vesper::gh_runner::detect_host_hw();
    const auto cfg = vesper::gh_runner::CloudBatchConfig::for_host(hw);
    std::puts(vesper::gh_runner::format_runner_banner(hw, cfg).c_str());

    const int n_threads = static_cast<int>(cfg.worker_threads);
    std::atomic<int> p0_wins{0}, p1_wins{0}, draws{0};
    std::atomic<uint64_t> total_turns{0};
    std::vector<std::vector<std::string>> thread_lines(static_cast<std::size_t>(n_threads));

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(n_threads));

    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            int start = (total_games * tid) / n_threads;
            int end = (total_games * (tid + 1)) / n_threads;
            auto& lines = thread_lines[static_cast<std::size_t>(tid)];
            lines.reserve(static_cast<std::size_t>(end - start));

            for (int g = start; g < end; ++g) {
                SplitMix64 rng(seed ^ (static_cast<uint64_t>(g) * 0x9e3779b97f4a7c15ULL));
                State st;
                init_state(st, rng);
                while (st.turn < MAX_TURNS && st.energy[0] > 0 && st.energy[1] > 0) {
                    int a0 = choose_move(st, 0, rng);
                    int a1 = choose_move(st, 1, rng);
                    step_state(st, a0, a1);
                }
                int res = judge_result(st);
                if (res > 0) p0_wins.fetch_add(1, std::memory_order_relaxed);
                else if (res < 0) p1_wins.fetch_add(1, std::memory_order_relaxed);
                else draws.fetch_add(1, std::memory_order_relaxed);
                total_turns.fetch_add(static_cast<uint64_t>(st.turn), std::memory_order_relaxed);

                char buf[192];
                std::snprintf(buf, sizeof(buf),
                    "{\"g\":%d,\"t\":%d,\"res\":%d,\"t0\":%d,\"t1\":%d,\"e0\":%d,\"e1\":%d}",
                    g, st.turn, res, popcnt64(st.own[0]), popcnt64(st.own[1]), st.energy[0], st.energy[1]);
                lines.emplace_back(buf);
            }
        });
    }
    for (auto& w : workers) w.join();

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    std::ofstream ofs(out_path);
    for (const auto& vec : thread_lines) {
        for (const auto& ln : vec) ofs << ln << '\n';
    }
    ofs.close();

    std::printf("[SELFPLAY-SUMMARY] games=%d threads=%d turns=%llu p0=%d draw=%d p1=%d wall=%.3fs rate=%.1f games/s\n",
        total_games, n_threads, static_cast<unsigned long long>(total_turns.load()),
        p0_wins.load(), draws.load(), p1_wins.load(), sec, total_games / std::max(1e-6, sec));
    return 0;
}
