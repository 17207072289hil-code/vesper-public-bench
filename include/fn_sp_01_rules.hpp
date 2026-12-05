#pragma once
// =============================================================================
// public_fixed_node_selfplay.cpp — Public Cloud Fixed-Node Heavy Self-Play Forge
// Pure C++20 Multi-Threaded Engine | Zero External Dependencies
// - 4-ISA SIMD SCReLU+Pairwise Delta-NNUE Trunk + D4 Coset FiLM16 Policy
// - 100% Official 7x7 Simultaneous-Move Physics Rules (INIT_ENERGY=10, 9-Phase)
// - Fixed-Node MCTS + KataGo PCR (25% Deep 512n / 75% Fast 96n) — Zero Clock Drift
// - Paired Color-Swap Openings + Exact Rem1-Rem3 Simplex/IESDS Endgame Ground Truth
// - Compact Soft-Label JSONL (Value + Policy + Territory/Energy Diff) + SHA-256
// =============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <random>
#include <tuple>
#include <cassert>
#include <cerrno>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__unix__)
#include <poll.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#define VESPER_V5_POSIX 1
#else
#define VESPER_V5_POSIX 0
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define VESPER_V5_X86_64 1
#else
#define VESPER_V5_X86_64 0
#endif

// M0: Strict 4-ISA Compile-Time Dispatch & Gate-0 Invariants
#if defined(VESPER_V5_FORCE_SCALAR) || defined(VESPER_FORCE_SCALAR)
  #define V5_NNUE_ISA_SCALAR 1
#elif defined(VESPER_V5_FORCE_SSE2)
  #define V5_NNUE_ISA_SSE2 1
  #include <emmintrin.h>
#elif defined(VESPER_V5_FORCE_AVX2)
  #define V5_NNUE_ISA_AVX2 1
  #include <immintrin.h>
#elif defined(VESPER_V5_FORCE_AVX512)
  #define V5_NNUE_ISA_AVX512 1
  #include <immintrin.h>
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
  #define V5_NNUE_ISA_AVX512 1
  #include <immintrin.h>
#elif defined(__AVX2__)
  #define V5_NNUE_ISA_AVX2 1
  #include <immintrin.h>
#elif defined(__SSE2__)
  #define V5_NNUE_ISA_SSE2 1
  #include <emmintrin.h>
#else
  #define V5_NNUE_ISA_SCALAR 1
#endif

#if defined(V5_NNUE_ISA_AVX512) && defined(__AVX512VNNI__)
  #define V5_NNUE_HAS_VNNI 1
#else
  #define V5_NNUE_HAS_VNNI 0
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define V5_ALWAYS_INLINE __attribute__((always_inline)) inline
  #define V5_NOINLINE      __attribute__((noinline))
  #define V5_HOT           __attribute__((hot))
  #define V5_COLD          __attribute__((cold))
  #define V5_RESTRICT      __restrict__
#else
  #define V5_ALWAYS_INLINE inline
  #define V5_NOINLINE
  #define V5_HOT
  #define V5_COLD
  #define V5_RESTRICT
#endif

#define VESPER5_ANTI_MIRROR_ENABLE 0
#ifndef VESPER_V5_USE_DET_TEST_WEIGHTS
#define VESPER_V5_USE_DET_TEST_WEIGHTS 0
#endif
#ifndef VESPER_V5_THP_ARENA_BYTES
#define VESPER_V5_THP_ARENA_BYTES (48u << 20)
#endif

inline constexpr float REG_DECAY        = 0.994f;
inline constexpr float PUCT_SCALE       = 0.55f;
inline constexpr int   SOFT_CAP_US      = 38500;
inline constexpr int   HARD_CAP_US      = 41000;
inline constexpr int   MAX_SEARCH_DEPTH = 64;

// =============================================================================
// M1: Global 64B State (natural alignment), BoardLUTs, Hot step_state & Rules
// =============================================================================
struct State {
    uint64_t own[2];
    uint64_t trap[2];
    uint64_t orb_mask;
    uint64_t ovl_mask;
    int16_t  energy[2];
    int8_t   pos[2];
    int8_t   spawn[2];
    uint8_t  stunned[2];
    int8_t   turn;
    int8_t   terminal;
    uint8_t  pad[4];
};
static_assert(sizeof(State) == 64, "State must be 64 bytes");

inline constexpr int GRID_N = 7, NUM_CELLS = 49, MAX_TURNS = 60, CENTER_CELL = 24;
inline constexpr int ACT_MOVE_U = 0, ACT_MOVE_D = 1, ACT_MOVE_L = 2, ACT_MOVE_R = 3;
inline constexpr int ACT_DASH_U = 4, ACT_DASH_D = 5, ACT_DASH_L = 6, ACT_DASH_R = 7;
inline constexpr int ACT_TRAP = 8, ACT_SHIELD = 9, ACT_WAIT = 10, ACT_STUN = ACT_WAIT, NUM_ACTIONS = 11;
inline constexpr uint64_t BOARD_MASK = (1ULL << NUM_CELLS) - 1ULL;
inline constexpr uint64_t NOT_COL0   = 0x0001fbf7efdfbf7eULL & BOARD_MASK;
inline constexpr uint64_t NOT_COL6   = 0x0000fdfbf7efdfbfULL & BOARD_MASK;
inline constexpr uint64_t CENTER3x3  = (0x7ULL << 16) | (0x7ULL << 23) | (0x7ULL << 30);
inline constexpr int DR4[4] = {-1, 1, 0, 0};
inline constexpr int DC4[4] = {0, 0, -1, 1};

struct BoardLUTs {
    int8_t   dir_sq[NUM_CELLS][4];
    int8_t   dir2_sq[NUM_CELLS][4];
    uint64_t adj_mask[NUM_CELLS];
    uint8_t  d4_cell[8][NUM_CELLS];
    uint8_t  d4_dir[8][4];
    uint8_t  d4_inv[8];
    uint8_t  d4_comp[8][8];
    float    sqrt_lut[4096];
    float    inv_vis_lut[512];
    bool     initialized;
};

inline BoardLUTs G_LUTS{};
inline int MANHATTAN_LUT[49][49]{};

V5_ALWAYS_INLINE int fast_popcnt(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return static_cast<int>((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

V5_ALWAYS_INLINE int fast_ctz64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int n = 0; while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; } return n;
#endif
}

V5_ALWAYS_INLINE uint64_t expand1(uint64_t b) noexcept {
    return (b >> 7) | ((b << 7) & BOARD_MASK) | ((b & NOT_COL0) >> 1) | ((b & NOT_COL6) << 1);
}
V5_ALWAYS_INLINE int clamp_cell(int c) noexcept { return (c < 0) ? 0 : ((c >= NUM_CELLS) ? (NUM_CELLS - 1) : c); }
V5_ALWAYS_INLINE float fast_sqrt_int(int n) noexcept { return (n <= 0) ? 0.0f : ((n < 4096) ? G_LUTS.sqrt_lut[n] : std::sqrt(static_cast<float>(n))); }
V5_ALWAYS_INLINE float fast_inv_vis(uint32_t v) noexcept { return (v < 512u) ? G_LUTS.inv_vis_lut[v] : (1.0f / (1.0f + static_cast<float>(v))); }

inline int d4_cell_raw(int cid, int sym) noexcept {
    int r = cid / GRID_N, c = cid % GRID_N;
    if (sym & 4) c = 6 - c;
    int nr = r, nc = c;
    switch (sym & 3) {
        case 1: nr = c; nc = 6 - r; break;
        case 2: nr = 6 - r; nc = 6 - c; break;
        case 3: nr = 6 - c; nc = r; break;
        default: break;
    }
    return nr * GRID_N + nc;
}

inline int d4_dir_raw(int d, int sym) noexcept {
    int dr = DR4[d], dc = (sym & 4) ? -DC4[d] : DC4[d], ndr = dr, ndc = dc;
    switch (sym & 3) {
        case 1: ndr = dc; ndc = -dr; break;
        case 2: ndr = -dr; ndc = -dc; break;
        case 3: ndr = -dc; ndc = dr; break;
        default: break;
    }
    return (ndr == -1) ? 0 : ((ndr == 1) ? 1 : ((ndc == -1) ? 2 : 3));
}

V5_NOINLINE V5_COLD inline void init_board_luts() noexcept {
    if (G_LUTS.initialized) return;
    for (int a = 0; a < NUM_CELLS; ++a) {
        const int ar = a / GRID_N, ac = a % GRID_N;
        uint64_t adj = 0ULL;
        for (int d = 0; d < 4; ++d) {
            const int r1 = ar + DR4[d], c1 = ac + DC4[d];
            if (r1 >= 0 && r1 < GRID_N && c1 >= 0 && c1 < GRID_N) {
                const int s1 = r1 * GRID_N + c1;
                G_LUTS.dir_sq[a][d] = static_cast<int8_t>(s1);
                adj |= (1ULL << s1);
                const int r2 = r1 + DR4[d], c2 = c1 + DC4[d];
                G_LUTS.dir2_sq[a][d] = (r2 >= 0 && r2 < GRID_N && c2 >= 0 && c2 < GRID_N)
                                           ? static_cast<int8_t>(r2 * GRID_N + c2) : -1;
            } else { G_LUTS.dir_sq[a][d] = -1; G_LUTS.dir2_sq[a][d] = -1; }
        }
        G_LUTS.adj_mask[a] = adj;
        for (int b = 0; b < NUM_CELLS; ++b)
            MANHATTAN_LUT[a][b] = std::abs(ar - b / GRID_N) + std::abs(ac - b % GRID_N);
    }
    for (int sym = 0; sym < 8; ++sym) {
        for (int sq = 0; sq < NUM_CELLS; ++sq) G_LUTS.d4_cell[sym][sq] = static_cast<uint8_t>(d4_cell_raw(sq, sym));
        for (int d = 0; d < 4; ++d) G_LUTS.d4_dir[sym][d] = static_cast<uint8_t>(d4_dir_raw(d, sym));
    }
    for (int a = 0; a < 8; ++a) {
        for (int b = 0; b < 8; ++b) {
            int found = 0;
            for (int c = 0; c < 8; ++c) {
                bool ok = true;
                for (int sq = 0; sq < 10; ++sq)
                    if (G_LUTS.d4_cell[a][G_LUTS.d4_cell[b][sq]] != G_LUTS.d4_cell[c][sq]) { ok = false; break; }
                if (ok) { found = c; break; }
            }
            G_LUTS.d4_comp[a][b] = static_cast<uint8_t>(found);
            if (found == 0) G_LUTS.d4_inv[a] = static_cast<uint8_t>(b);
        }
    }
    for (int i = 0; i < 4096; ++i) G_LUTS.sqrt_lut[i] = std::sqrt(static_cast<float>(i));
    for (int i = 0; i < 512; ++i) G_LUTS.inv_vis_lut[i] = 1.0f / (1.0f + static_cast<float>(i));
    G_LUTS.initialized = true;
}

// Official 7x7 rules aligned with Vesper 3.7 / 4.0:
// res: 0=noop/failed-trap, 1=MOVE, 2=DASH, 3=TRAP, 4=SHIELD, 5=STUN/WAIT
V5_HOT inline void step_state(const State& cur, int a0, int a1, State& nxt) noexcept {
    nxt = cur;
    if (cur.terminal) return;

    const int sp[2]    = {clamp_cell(cur.pos[0]), clamp_cell(cur.pos[1])};
    const int spawn[2] = {clamp_cell(cur.spawn[0]), clamp_cell(cur.spawn[1])};
    int e[2] = {cur.energy[0], cur.energy[1]};
    int s1[2] = {sp[0], sp[1]}, dest[2] = {sp[0], sp[1]}, plen[2] = {1, 1};
    int pend_trap[2] = {-1, -1};
    uint8_t res[2] = {5u, 5u}, next_stun[2] = {0u, 0u};
    uint64_t pm[2] = {1ULL << sp[0], 1ULL << sp[1]};
    bool trap_mid[2] = {false, false};
    const int raw_act[2] = {a0, a1};

    for (int p = 0; p < 2; ++p) {
        if (cur.stunned[p]) { res[p] = 5u; continue; }
        int eff = raw_act[p];
        if (eff >= ACT_DASH_U && eff <= ACT_DASH_R && e[p] < 3) eff -= 4;
        if (eff < 0 || eff >= NUM_ACTIONS) eff = ACT_WAIT;
        if (eff == ACT_SHIELD) {
            res[p] = 4u; e[p] += 2;
        } else if (eff == ACT_TRAP) {
            res[p] = 0u;
            const uint64_t bit = 1ULL << sp[p];
            if (e[p] >= 2 && !(cur.trap[p] & bit) && fast_popcnt(cur.trap[p] & BOARD_MASK) < 3) {
                e[p] -= 2; pend_trap[p] = sp[p]; res[p] = 3u;
            }
        } else if (eff >= ACT_MOVE_U && eff <= ACT_MOVE_R) {
            const int d = eff - ACT_MOVE_U;
            const int c1 = G_LUTS.dir_sq[sp[p]][d];
            s1[p] = (c1 >= 0) ? c1 : sp[p];
            dest[p] = s1[p]; plen[p] = 1; res[p] = 1u; pm[p] = 1ULL << s1[p];
        } else if (eff >= ACT_DASH_U && eff <= ACT_DASH_R) {
            const int d = eff - ACT_DASH_U;
            e[p] -= 3; res[p] = 2u;
            const int c1 = G_LUTS.dir_sq[sp[p]][d];
            const int c2 = G_LUTS.dir2_sq[sp[p]][d];
            s1[p] = (c1 >= 0) ? c1 : sp[p];
            if (c2 >= 0) {
                dest[p] = c2; plen[p] = 2; pm[p] = (1ULL << s1[p]) | (1ULL << c2);
            } else {
                dest[p] = s1[p]; plen[p] = 1; pm[p] = 1ULL << s1[p];
            }
        } else {
            res[p] = 5u;
        }
    }

    // Mid-dash trap check: stops at s1, consumes enemy trap, stuns, and clears dash state (res=1).
    const uint64_t any_traps = (nxt.trap[0] | nxt.trap[1]) & BOARD_MASK;
    if (any_traps != 0ULL) {
        for (int p = 0; p < 2; ++p) {
            if (res[p] == 2u && plen[p] == 2) {
                const uint64_t bit = 1ULL << s1[p];
                if ((nxt.trap[p ^ 1] & bit) != 0ULL) {
                    nxt.trap[p ^ 1] ^= bit;
                    e[p] -= 6; next_stun[p] = 1u;
                    plen[p] = 1; dest[p] = s1[p]; pm[p] = bit;
                    trap_mid[p] = true; // [Gen4 Rules P0-1 FIX] Keep res[p]==2u (RES_DASH), matching official v6 rules
                }
            }
        }
    }

    // Collision & KO-to-spawn resolution (strictly preserves npos[0] != npos[1]).
    bool rev[2] = {false, false}, ko[2] = {false, false};
    const uint64_t sp0_bit = 1ULL << sp[0], sp1_bit = 1ULL << sp[1];
    if (res[0] == 2u || res[1] == 2u) {
        if (res[0] == 2u && res[1] == 2u) {
            const bool overlap = ((pm[0] & pm[1]) != 0ULL) || (((pm[1] & sp0_bit) != 0ULL) && ((pm[0] & sp1_bit) != 0ULL));
            if (overlap) { rev[0] = rev[1] = true; e[0] -= 2; e[1] -= 2; }
        } else {
            const int w = (res[0] == 2u) ? 0 : 1;
            const int l = w ^ 1;
            const uint64_t spw_bit = 1ULL << sp[w], spl_bit = 1ULL << sp[l];
            const bool hit = ((pm[w] & (1ULL << dest[l])) != 0ULL) ||
                             (res[l] == 1u && dest[l] == sp[w] && ((pm[w] & spl_bit) != 0ULL));
            if (hit) {
                if (res[l] == 4u) {
                    rev[w] = true; e[w] -= 5; next_stun[w] = 1u;
                } else {
                    ko[l] = true; e[w] += 4; e[l] -= 4;
                    if (dest[w] == spawn[l]) {
                        if (plen[w] == 2 && s1[w] != spawn[l]) {
                            plen[w] = 1; dest[w] = s1[w]; pm[w] = 1ULL << s1[w];
                        } else {
                            plen[w] = 1; s1[w] = sp[w]; dest[w] = sp[w]; pm[w] = 0ULL;
                        }
                    }
                }
            }
            (void)spw_bit;
        }
    } else if (dest[0] == dest[1] || (dest[0] == sp[1] && dest[1] == sp[0])) {
        rev[0] = rev[1] = true;
    }

    int npos[2] = {sp[0], sp[1]};
    uint64_t fmask[2] = {0ULL, 0ULL};
    uint64_t own0 = nxt.own[0] & BOARD_MASK, own1 = nxt.own[1] & BOARD_MASK;
    for (int p = 0; p < 2; ++p) {
        if (!ko[p]) {
            if (rev[p]) {
                npos[p] = sp[p];
            } else {
                npos[p] = dest[p];
                if ((res[p] == 1u || res[p] == 2u) && !(plen[p] == 1 && s1[p] == sp[p])) {
                    fmask[p] = pm[p];
                    if (p == 0) { own0 |= pm[0]; own1 &= ~pm[0]; }
                    else        { own1 |= pm[1]; own0 &= ~pm[1]; }
                }
            }
        }
    }
    if (ko[0]) { const uint64_t b = 1ULL << spawn[0]; npos[0] = spawn[0]; own0 |= b; own1 &= ~b; }
    if (ko[1]) { const uint64_t b = 1ULL << spawn[1]; npos[1] = spawn[1]; own1 |= b; own0 &= ~b; }

    nxt.pos[0] = static_cast<int8_t>(npos[0]);
    nxt.pos[1] = static_cast<int8_t>(npos[1]);
    nxt.own[0] = own0;
    nxt.own[1] = own1;

    if (any_traps != 0ULL) {
        for (int p = 0; p < 2; ++p) {
            if (!rev[p] && !ko[p] && !trap_mid[p] && (res[p] == 1u || res[p] == 2u) && npos[p] != sp[p]) {
                const uint64_t bit = 1ULL << npos[p];
                if ((nxt.trap[p ^ 1] & bit) != 0ULL) { nxt.trap[p ^ 1] ^= bit; e[p] -= 6; next_stun[p] = 1u; }
            }
        }
    }
    if (pend_trap[0] >= 0 && !ko[0]) nxt.trap[0] |= (1ULL << pend_trap[0]);
    if (pend_trap[1] >= 0 && !ko[1]) nxt.trap[1] |= (1ULL << pend_trap[1]);

    if ((nxt.orb_mask | nxt.ovl_mask) != 0ULL) {
        for (int p = 0; p < 2; ++p) {
            if (!fmask[p]) continue;
            const uint64_t ho = nxt.orb_mask & fmask[p];
            if (ho) { nxt.orb_mask ^= ho; e[p] += 4 * fast_popcnt(ho); }
            const uint64_t hv = nxt.ovl_mask & (fmask[p] & ~ho);
            if (hv) { nxt.ovl_mask ^= hv; e[p] += 10 * fast_popcnt(hv); next_stun[p] = 1u; }
        }
    }

    nxt.energy[0] = static_cast<int16_t>(e[0]); nxt.energy[1] = static_cast<int16_t>(e[1]);
    nxt.stunned[0] = next_stun[0]; nxt.stunned[1] = next_stun[1];
    nxt.turn = static_cast<int8_t>(cur.turn + 1);
    nxt.terminal = (e[0] <= 0 || e[1] <= 0 || nxt.turn >= MAX_TURNS) ? 1 : 0;
}

V5_ALWAYS_INLINE float terminal_value_p0(const State& s) noexcept {
    const bool ko0 = (s.energy[0] <= 0), ko1 = (s.energy[1] <= 0);
    if (ko0 && ko1) return 0.5f; // [Gen4 Rules P0-2 FIX] DOUBLE_KO is strictly 0.5 draw
    if (ko0 != ko1) return ko1 ? 1.0f : 0.0f;
    const int t0 = fast_popcnt(s.own[0] & BOARD_MASK), t1 = fast_popcnt(s.own[1] & BOARD_MASK);
    if (t0 != t1) return (t0 > t1) ? 1.0f : 0.0f;
    return (s.energy[0] != s.energy[1]) ? ((s.energy[0] > s.energy[1]) ? 1.0f : 0.0f) : 0.5f;
}

inline int gen_actions_i8(const State& s, int player, int8_t out_acts[10]) noexcept {
    if (s.stunned[player]) { out_acts[0] = static_cast<int8_t>(ACT_WAIT); return 1; }
    const int sq = clamp_cell(s.pos[player]);
    int n = 0;
    for (int d = 0; d < 4; ++d) if (G_LUTS.dir_sq[sq][d] >= 0) out_acts[n++] = static_cast<int8_t>(ACT_MOVE_U + d);
    if (s.energy[player] >= 3)
        for (int d = 0; d < 4; ++d) if (G_LUTS.dir_sq[sq][d] >= 0) out_acts[n++] = static_cast<int8_t>(ACT_DASH_U + d); // [Gen4 Rules P0-3 FIX]
    if (s.energy[player] >= 2 && ((s.trap[player] & (1ULL << sq)) == 0ULL) &&
        fast_popcnt(s.trap[player] & BOARD_MASK) < 3 && n < 9)
        out_acts[n++] = static_cast<int8_t>(ACT_TRAP);
    if (n < 10) out_acts[n++] = static_cast<int8_t>(ACT_SHIELD);
    if (n == 0) out_acts[n++] = static_cast<int8_t>(ACT_WAIT);
    return n;
}

namespace vesper5::rules {

inline constexpr int spawns_remaining_after_turn(int turn) noexcept {
    return (turn < 0) ? 20 : ((turn <= 56) ? ((59 - turn) / 3) : 0);
}

inline int conservative_max_dashes_v5(int enemy_energy, uint64_t orb_mask, uint64_t ovl_mask,
                                      int turn, int rem_turns, bool strict_dual = false) noexcept {
    if (rem_turns <= 0) return 0;
    const int per_spawn = (strict_dual && rem_turns >= 3) ? 20 : 10;
    int max_e = enemy_energy + 4 * fast_popcnt(orb_mask & BOARD_MASK) +
                10 * fast_popcnt(ovl_mask & BOARD_MASK) + per_spawn * spawns_remaining_after_turn(turn);
    if (max_e < 0) max_e = 0;
    return std::clamp((max_e + 2 * rem_turns - 1) / 5, 0, rem_turns);
}

struct T59ActionOutcome { int post_energy_min, terr_delta; bool hits_overload, hits_trap, legal_survive; };

inline T59ActionOutcome evaluate_t59_action(int act, int my_pos, int my_energy, uint64_t my_own,
                                            uint64_t en_own, uint64_t en_traps, uint64_t orb_mask, uint64_t ovl_mask) noexcept {
    T59ActionOutcome out{my_energy, 0, false, false, my_energy >= 1};
    if (act == ACT_WAIT) return out;
    if (act == ACT_SHIELD) { out.post_energy_min = my_energy + 2; out.legal_survive = (out.post_energy_min >= 1); return out; }
    if (act == ACT_TRAP)   { out.post_energy_min = my_energy - 2; out.legal_survive = (out.post_energy_min >= 1); return out; }
    const bool is_dash_req = (act >= ACT_DASH_U && act <= ACT_DASH_R);
    const int d = is_dash_req ? (act - ACT_DASH_U) : (act - ACT_MOVE_U);
    if (d < 0 || d >= 4) return out;
    const bool is_dash = is_dash_req && (my_energy >= 3);
    int e = is_dash ? (my_energy - 3) : my_energy;
    const int mp = clamp_cell(my_pos), s1 = G_LUTS.dir_sq[mp][d];
    if (s1 < 0) { out.post_energy_min = e; out.legal_survive = (e >= 1); return out; }
    int steps = 1, path[2] = {s1, -1}; bool mid_trap = false;
    if (is_dash) {
        const int s2 = G_LUTS.dir2_sq[mp][d];
        if (s2 >= 0) {
            if ((en_traps & (1ULL << s1)) != 0ULL) { e -= 6; out.hits_trap = true; mid_trap = true; }
            else { path[1] = s2; steps = 2; }
        }
    }
    if (!mid_trap && ((en_traps & (1ULL << path[steps - 1])) != 0ULL)) { e -= 6; out.hits_trap = true; }
    for (int i = 0; i < steps; ++i) {
        const uint64_t bp = 1ULL << path[i];
        if ((en_own & bp) != 0ULL) out.terr_delta += 2; else if ((my_own & bp) == 0ULL) out.terr_delta += 1;
        if ((orb_mask & bp) != 0ULL) e += 4;
        if ((ovl_mask & bp) != 0ULL) { e += 10; out.hits_overload = true; }
    }
    out.post_energy_min = e; out.legal_survive = (e >= 1);
    return out;
}

inline void apply_t59_prior_patch(float logits[NUM_ACTIONS], int turn, int my_pos, int my_energy, int en_energy,
                                  uint64_t my_own, uint64_t en_own, uint64_t en_traps,
                                  uint64_t orb_mask, uint64_t ovl_mask) noexcept {
    if (turn != 59) return;
    const int terr_diff = fast_popcnt(my_own & BOARD_MASK) - fast_popcnt(en_own & BOARD_MASK);
    bool any_survive = false;
    T59ActionOutcome outcomes[NUM_ACTIONS];
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        outcomes[a] = evaluate_t59_action(a, my_pos, my_energy, my_own, en_own, en_traps, orb_mask, ovl_mask);
        if (outcomes[a].legal_survive) any_survive = true;
    }
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        const auto& o = outcomes[a];
        if (!o.legal_survive && any_survive) { logits[a] -= 8.0f; continue; }
        if (o.hits_overload && o.legal_survive) {
            logits[a] += 1.65f;
            if (terr_diff >= -2 && terr_diff <= 2 && my_energy <= en_energy + 10) logits[a] += 0.90f;
        }
        if (o.hits_trap && o.legal_survive && o.terr_delta > 0)
            logits[a] += 1.40f + 0.55f * static_cast<float>(o.terr_delta);
        if (o.terr_delta > 0 && o.legal_survive) logits[a] += 0.35f * static_cast<float>(o.terr_delta);
    }
}

} // namespace vesper5::rules

// =============================================================================
// M2: Safe-Base91 V5B9 Codec + constructor(65530) 2 MiB THP Prewarm Armor
// =============================================================================
namespace vesper5::codec {

inline constexpr char kSafe91Alphabet[92] =
    "!#$%&'()*+,-./0123456789:;<=>@ABCDEFGHIJKLMNOPQRSTUVWXYZ[]^_`abcdefghijklmnopqrstuvwxyz{|}~";

constexpr std::array<int8_t, 256> make_safe91_dec_lut() noexcept {
    std::array<int8_t, 256> lut{};
    for (std::size_t i = 0; i < 256u; ++i) lut[i] = -1;
    for (int8_t i = 0; i < 91; ++i) lut[static_cast<unsigned char>(kSafe91Alphabet[static_cast<std::size_t>(i)])] = i;
    return lut;
}
inline constexpr std::array<int8_t, 256> kSafe91DecLut = make_safe91_dec_lut();

constexpr uint32_t fnv1a_32(const uint8_t* data, std::size_t len) noexcept {
    uint32_t h = 0x811C9DC5u;
    for (std::size_t i = 0; i < len; ++i) { h ^= static_cast<uint32_t>(data[i]); h *= 0x01000193u; }
    return h;
}
constexpr uint32_t fnv1a_32_str(const char* s) noexcept {
    uint32_t h = 0x811C9DC5u;
    for (; s && *s != '\0'; ++s) { h ^= static_cast<uint8_t>(*s); h *= 0x01000193u; }
    return h;
}

V5_NOINLINE V5_COLD inline std::size_t decode_safe91_chunks(const char* const* chunks, std::size_t num_chunks,
                                                            uint8_t* out, std::size_t out_cap) noexcept {
    uint32_t bitbuf = 0u; int bitcnt = 0, val = -1; std::size_t pos = 0u;
    for (std::size_t c = 0; c < num_chunks; ++c) {
        if (!chunks[c]) continue;
        for (const char* p = chunks[c]; *p != '\0'; ++p) {
            const int d = static_cast<int>(kSafe91DecLut[static_cast<unsigned char>(*p)]);
            if (d < 0) continue;
            if (val < 0) { val = d; } else {
                val += d * 91;
                bitbuf |= static_cast<uint32_t>(val) << static_cast<unsigned>(bitcnt);
                bitcnt += ((val & 8191) > 88) ? 13 : 14;
                while (bitcnt >= 8) { if (pos < out_cap) out[pos++] = static_cast<uint8_t>(bitbuf & 0xFFu); bitbuf >>= 8u; bitcnt -= 8; }
                val = -1;
            }
        }
    }
    if (val >= 0 && pos < out_cap) out[pos++] = static_cast<uint8_t>((bitbuf | (static_cast<uint32_t>(val) << static_cast<unsigned>(bitcnt))) & 0xFFu);
    return pos;
}

V5_NOINLINE V5_COLD inline std::size_t encode_safe91(const uint8_t* src, std::size_t src_len,
                                                     char* out, std::size_t out_cap) noexcept {
    uint32_t bitbuf = 0u; int bitcnt = 0; std::size_t pos = 0u;
    for (std::size_t i = 0; i < src_len; ++i) {
        bitbuf |= static_cast<uint32_t>(src[i]) << static_cast<unsigned>(bitcnt);
        bitcnt += 8;
        if (bitcnt > 13) {
            uint32_t v = bitbuf & 8191u;
            if (v > 88u) { bitbuf >>= 13u; bitcnt -= 13; } else { v = bitbuf & 16383u; bitbuf >>= 14u; bitcnt -= 14; }
            if (pos + 2u <= out_cap) { out[pos++] = kSafe91Alphabet[v % 91u]; out[pos++] = kSafe91Alphabet[v / 91u]; }
        }
    }
    if (bitcnt > 0) {
        if (pos < out_cap) out[pos++] = kSafe91Alphabet[bitbuf % 91u];
        if ((bitcnt > 7 || bitbuf > 90u) && pos < out_cap) out[pos++] = kSafe91Alphabet[bitbuf / 91u];
    }
    if (pos < out_cap) out[pos] = '\0';
    return pos;
}

inline constexpr int32_t zigzag_decode32(uint32_t u) noexcept { return static_cast<int32_t>((u >> 1u) ^ (0u - (u & 1u))); }
inline uint32_t read_varint_u32(const uint8_t* s, std::size_t len, std::size_t& si) noexcept {
    uint32_t u = 0u; unsigned sh = 0u;
    while (si < len) { const uint8_t b = s[si++]; if (sh < 32u) u |= static_cast<uint32_t>(b & 0x7Fu) << sh; if (!(b & 0x80u)) break; sh += 7u; }
    return u;
}
inline uint16_t read_le16(const uint8_t* p) noexcept { return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8u)); }
inline uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

template <typename IntT>
inline std::size_t decode_int_stream(const uint8_t* s, std::size_t len, IntT* dst, std::size_t cap, uint8_t cmode) noexcept {
    if (cmode < 1u || cmode > 3u) return 0u;
    std::size_t si = 0u, di = 0u; uint32_t uacc = 0u;
    while (si < len && di < cap) {
        const uint32_t u = read_varint_u32(s, len, si);
        if (cmode == 3u && u == 0u) {
            const uint32_t run = read_varint_u32(s, len, si);
            if (run == 0u || static_cast<std::size_t>(run) > cap - di) return 0u;
            std::memset(dst + di, 0, static_cast<std::size_t>(run) * sizeof(IntT)); di += static_cast<std::size_t>(run);
        } else {
            const uint32_t uv = static_cast<uint32_t>(zigzag_decode32(u));
            uacc = (cmode == 2u) ? (uacc + uv) : uv;
            dst[di++] = static_cast<IntT>(static_cast<int32_t>(uacc));
        }
    }
    return (si == len) ? di : 0u;
}

enum class ElemType : uint8_t { I8 = 0, I16 = 1, I32 = 2, F32Raw = 3 };
struct TensorBinding { uint32_t name_hash; ElemType elem_type; void* dst_ptr; std::size_t elem_count; };
struct UnpackStats { bool ok = false; uint16_t tensors_found = 0u, tensors_bound = 0u; uint32_t crc_exp = 0u, crc_act = 0u; };

V5_NOINLINE V5_COLD inline UnpackStats unpack_v5b9_buffer(const uint8_t* raw, std::size_t raw_len,
                                                          const TensorBinding* bindings, std::size_t num_bindings) noexcept {
    UnpackStats st{};
    if (!raw || raw_len < 16u || read_le32(raw) != 0x39423556u || read_le16(raw + 4u) != 1u) return st;
    st.tensors_found = read_le16(raw + 6u);
    const uint32_t pbytes = read_le32(raw + 8u);
    st.crc_exp = read_le32(raw + 12u);
    if (16u + static_cast<std::size_t>(pbytes) > raw_len) return st;
    const uint8_t* payload = raw + 16u;
    st.crc_act = fnv1a_32(payload, pbytes);
    if (st.crc_act != st.crc_exp) return st;
    if (num_bindings > 64u || st.tensors_found != num_bindings) return st;
    uint64_t bound_mask = 0ULL;
    std::size_t off = 0u;
    for (uint16_t t = 0u; t < st.tensors_found; ++t) {
        if (off + 16u > pbytes) return st;
        const uint32_t nh = read_le32(payload + off);
        const auto et = static_cast<ElemType>(payload[off + 4u]);
        const uint8_t cm = payload[off + 5u];
        const uint32_t ec = read_le32(payload + off + 8u), eb = read_le32(payload + off + 12u);
        off += 16u;
        if (off + eb > pbytes) return st;
        const uint8_t* td = payload + off; off += eb;
        bool matched = false;
        for (std::size_t b = 0u; b < num_bindings; ++b) {
            const auto& tb = bindings[b];
            if (tb.name_hash != nh || !tb.dst_ptr) continue;
            if ((bound_mask & (1ULL << b)) != 0ULL) return st; // Reject duplicate name_hash spoof
            if (tb.elem_type != et || tb.elem_count != ec) return st;
            std::size_t dec = 0u;
            if (cm == 0u) {
                const std::size_t need = tb.elem_count * ((et == ElemType::I8) ? 1u : ((et == ElemType::I16) ? 2u : 4u));
                if (eb != need) return st;
                std::memcpy(tb.dst_ptr, td, need); dec = tb.elem_count;
            } else if (et == ElemType::I8)  dec = decode_int_stream<int8_t>(td, eb, static_cast<int8_t*>(tb.dst_ptr), tb.elem_count, cm);
            else if   (et == ElemType::I16) dec = decode_int_stream<int16_t>(td, eb, static_cast<int16_t*>(tb.dst_ptr), tb.elem_count, cm);
            else if   (et == ElemType::I32) dec = decode_int_stream<int32_t>(td, eb, static_cast<int32_t*>(tb.dst_ptr), tb.elem_count, cm);
            else return st;
            if (dec != tb.elem_count) return st;
            bound_mask |= (1ULL << b);
            ++st.tensors_bound; matched = true; break;
        }
        if (!matched) return st; // Reject unknown tensor
    }
    st.ok = (off == pbytes) && (st.tensors_bound == num_bindings);
    return st;
}

} // namespace vesper5::codec

namespace vesper5::boot {

inline constexpr std::size_t kHugePageBytes = 2u << 20, kBasePageBytes = 4096u, kCacheLineBytes = 64u, kFallbackPoolBytes = 4u << 20;
inline constexpr std::size_t kDefaultThpArenaBytes = static_cast<std::size_t>(VESPER_V5_THP_ARENA_BYTES);

struct CpuCaps { bool avx2_fma_bmi2, avx512_vnni_gfni, avx512_fp16, fast_pext; };
struct ThpArenaState { uint8_t* base; std::size_t capacity, used; bool is_thp_aligned, madvise_ok, prewarmed; CpuCaps caps; };

alignas(64) inline uint8_t g_fallback_arena[kFallbackPoolBytes];
inline ThpArenaState g_arena = {nullptr, 0u, 0u, false, false, false, {false, false, false, false}};
inline constexpr std::size_t align_up(std::size_t n, std::size_t a) noexcept { return (n + (a - 1u)) & ~(a - 1u); }

#if VESPER_V5_X86_64
inline void cpuid_ex(uint32_t leaf, uint32_t sub, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) noexcept {
    __asm__ __volatile__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(leaf), "c"(sub));
}
inline uint64_t xgetbv0() noexcept {
    uint32_t a = 0u, d = 0u; __asm__ __volatile__("xgetbv" : "=a"(a), "=d"(d) : "c"(0u));
    return (static_cast<uint64_t>(d) << 32u) | a;
}
V5_NOINLINE V5_COLD inline CpuCaps detect_cpu_caps() noexcept {
    CpuCaps cap{false, false, false, false};
    uint32_t ml = 0u, eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    cpuid_ex(0u, 0u, ml, ebx, ecx, edx);
    const bool is_amd = (ebx == 0x68747541u && edx == 0x69746E65u && ecx == 0x444D4163u);
    if (ml < 7u) return cap;
    cpuid_ex(1u, 0u, eax, ebx, ecx, edx);
    if (!((ecx & (1u << 27u)) && (ecx & (1u << 28u)))) return cap;
    const uint64_t xcr0 = xgetbv0();
    if ((xcr0 & 0x06u) != 0x06u) return cap;
    const uint32_t bf = (eax >> 8u) & 0xFu, fam = (bf == 0xFu) ? (bf + ((eax >> 20u) & 0xFFu)) : bf;
    uint32_t e7a = 0u, e7b = 0u, e7c = 0u, e7d = 0u;
    cpuid_ex(7u, 0u, e7a, e7b, e7c, e7d);
    cap.avx2_fma_bmi2 = (e7b & (1u << 5u)) && (ecx & (1u << 12u)) && (e7b & (1u << 3u)) && (e7b & (1u << 8u)) && (ecx & (1u << 23u));
    cap.fast_pext = (e7b & (1u << 8u)) && !(is_amd && fam == 0x17u);
    if ((xcr0 & 0xE6u) == 0xE6u) {
        cap.avx512_vnni_gfni = (e7b & (1u << 16u)) && (e7b & (1u << 17u)) && (e7b & (1u << 30u)) &&
                               (e7b & (1u << 31u)) && (e7c & (1u << 8u)) && (e7c & (1u << 11u));
        cap.avx512_fp16 = cap.avx512_vnni_gfni && ((e7d & (1u << 23u)) != 0u);
    }
    return cap;
}
#else
V5_NOINLINE V5_COLD inline CpuCaps detect_cpu_caps() noexcept { return CpuCaps{false, false, false, false}; }
#endif

V5_NOINLINE V5_COLD inline void vesper_v5_prewarm_impl() noexcept {
    if (g_arena.prewarmed) return;
    g_arena.prewarmed = true;
    g_arena.caps = detect_cpu_caps();
    const std::size_t aligned = align_up(kDefaultThpArenaBytes, kHugePageBytes);
#if defined(__linux__)
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kHugePageBytes, aligned) == 0 && ptr != nullptr) {
        g_arena.is_thp_aligned = true;
#if defined(MADV_HUGEPAGE)
        g_arena.madvise_ok = (madvise(ptr, aligned, MADV_HUGEPAGE) == 0);
#endif
        auto* vp = static_cast<volatile uint8_t*>(ptr);
        const std::size_t stride = g_arena.madvise_ok ? kHugePageBytes : kBasePageBytes;
        for (std::size_t off = 0u; off < aligned; off += stride) vp[off] = 0u;
        g_arena.base = static_cast<uint8_t*>(ptr); g_arena.capacity = aligned; g_arena.used = 0u;
        return;
    }
#endif
    auto* vp = static_cast<volatile uint8_t*>(g_fallback_arena);
    for (std::size_t off = 0u; off < kFallbackPoolBytes; off += kBasePageBytes) vp[off] = 0u;
    g_arena.base = g_fallback_arena; g_arena.capacity = kFallbackPoolBytes; g_arena.used = 0u;
}

inline void* arena_alloc_64(std::size_t bytes) noexcept {
    const std::size_t st = align_up(g_arena.used, kCacheLineBytes), need = align_up(bytes, kCacheLineBytes);
    if (!g_arena.base || st + need > g_arena.capacity) return nullptr;
    g_arena.used = st + need;
    return g_arena.base + st;
}
inline std::size_t arena_remaining() noexcept {
    const std::size_t st = align_up(g_arena.used, kCacheLineBytes);
    return (!g_arena.base || st >= g_arena.capacity) ? 0u : (g_arena.capacity - st);
}
inline void arena_reset_cursor() noexcept { g_arena.used = 0u; }
inline void ensure_prewarmed() noexcept { if (!g_arena.prewarmed) vesper_v5_prewarm_impl(); }

#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor(65530), used)) static void vesper_v5_boot_constructor() noexcept { vesper_v5_prewarm_impl(); }
#endif

} // namespace vesper5::boot
