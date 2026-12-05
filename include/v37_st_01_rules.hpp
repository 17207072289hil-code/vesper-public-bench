#pragma once
// V3.7 Super-Teacher Core — Part 01: Rules, Bitboard LUTs, State & Transition

#ifndef VESPER4_LOGIT_SHARPEN
#define VESPER4_LOGIT_SHARPEN 1.22f
#endif
#ifndef VESPER4_PUCT_SCALE
#define VESPER4_PUCT_SCALE 0.58f
#endif
#ifndef VESPER4_LAZY_EXP_K
#define VESPER4_LAZY_EXP_K 1
#endif
#ifndef VESPER4_LAZY_EXP_K_DEEP
#define VESPER4_LAZY_EXP_K_DEEP 1
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__AVX2__) && !defined(TB_FORCE_SCALAR) && !defined(VESPER_FORCE_SCALAR)
#define TB_USE_AVX512_VNNI 1
#include <immintrin.h>
#elif defined(__AVX2__) && defined(__FMA__) && !defined(TB_FORCE_SCALAR) && !defined(VESPER_FORCE_SCALAR)
#define TB_USE_AVX2 1
#include <immintrin.h>
#elif defined(__SSE2__) && !defined(TB_FORCE_SCALAR) && !defined(VESPER_FORCE_SCALAR)
#define TB_USE_SSE2 1
#include <emmintrin.h>
#elif defined(__aarch64__) && !defined(TB_FORCE_SCALAR) && !defined(VESPER_FORCE_SCALAR)
#define TB_USE_NEON 1
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif

namespace v37_st {

constexpr int NUM_ACTIONS = 11;

constexpr int GRID_N = 7;
constexpr int NUM_CELLS = 49;
constexpr int MAX_TURNS = 60;
constexpr uint64_t BOARD_MASK = (1ULL << NUM_CELLS) - 1;
constexpr uint64_t NOT_COL0  = 0x0001fbf7efdfbf7eULL & BOARD_MASK;
constexpr uint64_t NOT_COL6  = 0x0000fdfbf7efdfbfULL & BOARD_MASK;
constexpr uint64_t NOT_COL01 = 0x0001f3e7cf9f3e7cULL & BOARD_MASK;
constexpr uint64_t NOT_COL56 = 0x00007cf9f3e7cf9fULL & BOARD_MASK;
constexpr uint64_t CENTER3x3 = (0x7ULL << 16) | (0x7ULL << 23) | (0x7ULL << 30);

constexpr int ACT_MOVE_U = 0;
constexpr int ACT_MOVE_D = 1;
constexpr int ACT_MOVE_L = 2;
constexpr int ACT_MOVE_R = 3;
constexpr int ACT_DASH_U = 4;
constexpr int ACT_DASH_D = 5;
constexpr int ACT_DASH_L = 6;
constexpr int ACT_DASH_R = 7;
constexpr int ACT_TRAP   = 8;
constexpr int ACT_SHIELD = 9;
constexpr int ACT_STUN   = 10;

constexpr int DR[4] = {-1, 1, 0, 0};
constexpr int DC[4] = {0, 0, -1, 1};
constexpr char DIR_CH[4] = {'U', 'D', 'L', 'R'};

__attribute__((always_inline)) inline int fast_popcnt(uint64_t x) {
#if defined(__POPCNT__) || defined(__aarch64__)
    return __builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<int>((x * 0x0101010101010101ULL) >> 56);
#endif
}

struct ActEffect {
    int8_t  s1;
    int8_t  s2;
    uint8_t plen;
    uint8_t res;
};

int8_t    MOVE_DEST[NUM_CELLS][4];
int8_t    DASH_S1[NUM_CELLS][4];
int8_t    DASH_S2[NUM_CELLS][4];
uint8_t   LEGAL_DIR_CNT[NUM_CELLS];
int8_t    LEGAL_DIRS[NUM_CELLS][4];
alignas(16) int8_t PRECOMP_ACTS[NUM_CELLS][2][16];
uint8_t   PRECOMP_CNT[NUM_CELLS][2];
ActEffect ACT_LUT[NUM_CELLS][11];
uint64_t  ACT_PM_MASK[NUM_CELLS][11];
constexpr int8_t BASE_ENERGY_DELTA[11] = {0, 0, 0, 0, -3, -3, -3, -3, 0, 2, 0};

uint64_t ADJ1_MASK[NUM_CELLS];
uint64_t ADJ2_MASK[NUM_CELLS];
uint64_t DASH1_MASK[NUM_CELLS];
uint64_t WITHIN2_MASK[NUM_CELLS];
uint64_t VOR_ME_MASK[NUM_CELLS][NUM_CELLS];
uint64_t REACH_LUT[NUM_CELLS][16][8];
__attribute__((always_inline)) inline uint64_t expand1(uint64_t b) {
    return (b >> 7) | ((b << 7) & BOARD_MASK) | ((b & NOT_COL0) >> 1) | ((b & NOT_COL6) << 1);
}
__attribute__((always_inline)) inline uint64_t expand_dash(uint64_t b) {
    return (b >> 14) | ((b << 14) & BOARD_MASK) | ((b & NOT_COL01) >> 2) | ((b & NOT_COL56) << 2);
}
uint8_t  MANHATTAN_LUT[NUM_CELLS][NUM_CELLS];
uint8_t  CENTER_DIST[NUM_CELLS];
uint8_t  CELL_R[NUM_CELLS];
uint8_t  CELL_C[NUM_CELLS];
float    ORB_DIST_VAL[15];
constexpr float E_LOW_LUT[8]     = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.35f, 0.35f, 0.0f};
constexpr float E_CRIT_LUT[5]    = {1.0f, 1.0f, 1.0f, 0.5f, 0.0f};
constexpr float CHOKE_INV[5]     = {0.25f, 0.25f, 0.25f, 0.5f / 3.0f, 0.125f};
constexpr float PROX_MUL_LUT[15] = {1.5f, 1.5f, 1.5f, 1.0f, 1.0f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f, 0.6f};
constexpr float UNIF_PRIOR_LUT[11] = {
    0.0f, 0.08f / 1.0f, 0.08f / 2.0f, 0.08f / 3.0f, 0.08f / 4.0f,
    0.08f / 5.0f, 0.08f / 6.0f, 0.08f / 7.0f, 0.08f / 8.0f, 0.08f / 9.0f, 0.08f / 10.0f
};
alignas(64) float SQRT_LUT[65536];
alignas(64) float INV_LUT[4096];
alignas(64) float INV_PRIOR_K_LUT[4096];

__attribute__((always_inline)) inline float fast_expf(float x) {
    if (__builtin_expect(std::isnan(x), 0)) return 1.0f;
    if (x < -16.0f) return 0.0f;
    if (x > 16.0f) return 8886110.0f;
    uint32_t i = static_cast<uint32_t>(12102203.0f * x + 1064866805.0f);
    float f;
    std::memcpy(&f, &i, sizeof(float));
    return f;
}

__attribute__((always_inline)) inline float fast_sigmoid(float x) {
    if (x >= 0.0f) {
        if (x >= 16.0f) return 1.0f;
        return 1.0f / (1.0f + fast_expf(-x));
    }
    if (x <= -16.0f) return 0.0f;
    return 1.0f - 1.0f / (1.0f + fast_expf(x));
}

inline int cell_id(int r, int c) { return r * GRID_N + c; }
inline int cell_r(int id) { return id / GRID_N; }
inline int cell_c(int id) { return id % GRID_N; }
inline bool in_bounds(int r, int c) { return r >= 0 && r < GRID_N && c >= 0 && c < GRID_N; }

inline void init_tb_luts();
inline void init_tables() {
    for (int i = 0; i < NUM_CELLS; ++i) {
        int r = i / GRID_N, c = i % GRID_N;
        CELL_R[i] = static_cast<uint8_t>(r);
        CELL_C[i] = static_cast<uint8_t>(c);
        DASH1_MASK[i] = expand_dash(1ULL << i);
        CENTER_DIST[i] = static_cast<uint8_t>(std::abs(r - 3) + std::abs(c - 3));
        uint64_t m1 = 0, m2 = 0, w2 = 0;
        for (int j = 0; j < NUM_CELLS; ++j) {
            int r2 = j / GRID_N, c2 = j % GRID_N;
            int d = std::abs(r - r2) + std::abs(c - c2);
            MANHATTAN_LUT[i][j] = static_cast<uint8_t>(d);
            if (d == 1) m1 |= (1ULL << j);
            if (d == 2) m2 |= (1ULL << j);
            if (d <= 2) w2 |= (1ULL << j);
        }
        ADJ1_MASK[i] = m1;
        ADJ2_MASK[i] = m2;
        WITHIN2_MASK[i] = w2;
        uint64_t bit = 1ULL << i;
        for (int d = 0; d < 8; ++d) REACH_LUT[i][0][d] = bit;
        for (int t = 1; t < 16; ++t) {
            REACH_LUT[i][t][0] = REACH_LUT[i][t - 1][0] | expand1(REACH_LUT[i][t - 1][0]);
            for (int d = 1; d < 8; ++d) {
                uint64_t ps = REACH_LUT[i][t - 1][d];
                uint64_t pd = REACH_LUT[i][t - 1][d - 1];
                REACH_LUT[i][t][d] = ps | expand1(ps) | expand_dash(pd);
            }
        }

        uint8_t dcnt = 0;
        for (int d = 0; d < 4; ++d) {
            int r1 = r + DR[d], c1 = c + DC[d];
            if (in_bounds(r1, c1)) {
                LEGAL_DIRS[i][dcnt++] = static_cast<int8_t>(d);
                int s1 = cell_id(r1, c1);
                MOVE_DEST[i][d] = static_cast<int8_t>(s1);
                DASH_S1[i][d]   = static_cast<int8_t>(s1);
                int r2 = r1 + DR[d], c2 = c1 + DC[d];
                DASH_S2[i][d] = in_bounds(r2, c2) ? static_cast<int8_t>(cell_id(r2, c2)) : static_cast<int8_t>(-1);
            } else {
                MOVE_DEST[i][d] = static_cast<int8_t>(i);
                DASH_S1[i][d]   = static_cast<int8_t>(i);
                DASH_S2[i][d]   = static_cast<int8_t>(-1);
            }
        }
        LEGAL_DIR_CNT[i] = dcnt;
        for (int d = 0; d < 4; ++d) {
            int8_t md = MOVE_DEST[i][d];
            ACT_LUT[i][ACT_MOVE_U + d] = {md, md, 1, 1};
            int8_t s1 = DASH_S1[i][d];
            int8_t s2 = DASH_S2[i][d];
            if (s2 >= 0) ACT_LUT[i][ACT_DASH_U + d] = {s1, s2, 2, 2};
            else         ACT_LUT[i][ACT_DASH_U + d] = {s1, s1, 1, 2};
        }
        ACT_LUT[i][ACT_TRAP]   = {static_cast<int8_t>(i), static_cast<int8_t>(i), 1, 0};
        ACT_LUT[i][ACT_SHIELD] = {static_cast<int8_t>(i), static_cast<int8_t>(i), 1, 4};
        ACT_LUT[i][ACT_STUN]   = {static_cast<int8_t>(i), static_cast<int8_t>(i), 1, 5};

        for (int a = 0; a < 11; ++a) {
            ACT_PM_MASK[i][a] = (1ULL << ACT_LUT[i][a].s1) | (1ULL << ACT_LUT[i][a].s2);
        }

        int n0 = 0;
        PRECOMP_ACTS[i][0][n0++] = ACT_SHIELD;
        for (int k = 0; k < dcnt; ++k) PRECOMP_ACTS[i][0][n0++] = static_cast<int8_t>(ACT_MOVE_U + LEGAL_DIRS[i][k]);
        PRECOMP_CNT[i][0] = static_cast<uint8_t>(n0);

        int n1 = n0;
        std::memcpy(PRECOMP_ACTS[i][1], PRECOMP_ACTS[i][0], n0);
        for (int k = 0; k < dcnt; ++k) PRECOMP_ACTS[i][1][n1++] = static_cast<int8_t>(ACT_DASH_U + LEGAL_DIRS[i][k]);
        PRECOMP_CNT[i][1] = static_cast<uint8_t>(n1);
    }

    for (int p0 = 0; p0 < NUM_CELLS; ++p0) {
        for (int p1 = 0; p1 < NUM_CELLS; ++p1) {
            uint64_t vm = 0;
            for (int c = 0; c < NUM_CELLS; ++c) {
                if (MANHATTAN_LUT[p0][c] < MANHATTAN_LUT[p1][c]) vm |= (1ULL << c);
            }
            VOR_ME_MASK[p0][p1] = vm;
        }
    }
    for (int d = 0; d < 15; ++d) ORB_DIST_VAL[d] = 1.0f / (1.0f + 0.5f * static_cast<float>(d));
    for (int v = 0; v < 65536; ++v) SQRT_LUT[v] = std::sqrt(static_cast<float>(v + 1));
    INV_LUT[0] = 0.0f;
    for (int v = 1; v < 4096; ++v) INV_LUT[v] = 1.0f / static_cast<float>(v);
    for (int v = 0; v < 4096; ++v) INV_PRIOR_K_LUT[v] = 1.0f / (static_cast<float>(v) + 1.7990f);
    // init_tb_luts() called by init_v37_all()
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 0x9e3779b97f4a7c15ULL) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    __attribute__((always_inline)) inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s = x;
        return x * 2685821657736338717ULL;
    }
    __attribute__((always_inline)) inline double next_double() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct State {
    uint64_t own[2];
    uint64_t trap[2];
    uint64_t orb_mask;
    uint64_t ovl_mask;
    int16_t energy[2];
    int8_t pos[2];
    int8_t spawn[2];
    uint8_t stunned[2];
    int8_t turn;
    int8_t terminal;

    inline void set_cell(int idx, int p_col) {
        uint64_t bit = 1ULL << idx;
        if (p_col == 1) { own[0] |= bit; own[1] &= ~bit; }
        else if (p_col == 2) { own[1] |= bit; own[0] &= ~bit; }
        else { own[0] &= ~bit; own[1] &= ~bit; }
    }
    inline int cnt_me() const { return fast_popcnt(own[0]); }
    inline int cnt_en() const { return fast_popcnt(own[1]); }
};

__attribute__((always_inline)) inline void step_state(State& __restrict st, int a0, int a1) {
    const int sp0 = st.pos[0];
    const int sp1 = st.pos[1];
    int e0 = st.energy[0];
    int e1 = st.energy[1];
    uint64_t own0 = st.own[0];
    uint64_t own1 = st.own[1];
    uint8_t next_stun0 = 0, next_stun1 = 0;
    bool trap_mid0 = false, trap_mid1 = false;
    int pend_trap0 = -1, pend_trap1 = -1;

    const bool st0 = (st.stunned[0] != 0);
    int eff_a0 = st0 ? ACT_STUN : a0;
    if (static_cast<unsigned>(eff_a0 - ACT_DASH_U) < 4U && e0 < 3) eff_a0 -= 4;
    if (__builtin_expect(static_cast<unsigned>(eff_a0) > 10U, 0)) eff_a0 = ACT_TRAP;
    const ActEffect ef0 = ACT_LUT[sp0][eff_a0];
    int p0_0 = ef0.s1, dest0 = ef0.s2, plen0 = ef0.plen;
    uint8_t res0 = ef0.res;
    uint64_t pm0 = ACT_PM_MASK[sp0][eff_a0];
    e0 += BASE_ENERGY_DELTA[eff_a0];
    if (__builtin_expect(a0 == ACT_TRAP && !st0, 0)) {
        const uint64_t bit = 1ULL << sp0;
        if (e0 >= 2 && !(st.trap[0] & bit) && fast_popcnt(st.trap[0]) < 3) {
            e0 -= 2; pend_trap0 = sp0; res0 = 3;
        }
    }

    const bool st1 = (st.stunned[1] != 0);
    int eff_a1 = st1 ? ACT_STUN : a1;
    if (static_cast<unsigned>(eff_a1 - ACT_DASH_U) < 4U && e1 < 3) eff_a1 -= 4;
    if (__builtin_expect(static_cast<unsigned>(eff_a1) > 10U, 0)) eff_a1 = ACT_TRAP;
    const ActEffect ef1 = ACT_LUT[sp1][eff_a1];
    int p1_0 = ef1.s1, dest1 = ef1.s2, plen1 = ef1.plen;
    uint8_t res1 = ef1.res;
    uint64_t pm1 = ACT_PM_MASK[sp1][eff_a1];
    e1 += BASE_ENERGY_DELTA[eff_a1];
    if (__builtin_expect(a1 == ACT_TRAP && !st1, 0)) {
        const uint64_t bit = 1ULL << sp1;
        if (e1 >= 2 && !(st.trap[1] & bit) && fast_popcnt(st.trap[1]) < 3) {
            e1 -= 2; pend_trap1 = sp1; res1 = 3;
        }
    }

    const uint64_t any_traps = st.trap[0] | st.trap[1];
    if (__builtin_expect(any_traps != 0, 0)) {
        if (res0 == 2 && plen0 == 2) {
            const uint64_t bit = 1ULL << p0_0;
            if (st.trap[1] & bit) {
                st.trap[1] ^= bit; e0 -= 6; next_stun0 = 1;
                plen0 = 1; dest0 = p0_0; pm0 = bit; trap_mid0 = true;
            }
        }
        if (res1 == 2 && plen1 == 2) {
            const uint64_t bit = 1ULL << p1_0;
            if (st.trap[0] & bit) {
                st.trap[0] ^= bit; e1 -= 6; next_stun1 = 1;
                plen1 = 1; dest1 = p1_0; pm1 = bit; trap_mid1 = true;
            }
        }
    }

    bool rev0 = false, rev1 = false, ko0 = false, ko1 = false;
    const uint64_t sp0_bit = 1ULL << sp0;
    const uint64_t sp1_bit = 1ULL << sp1;

    if (res0 == 2 || res1 == 2) {
        if (res0 == 2 && res1 == 2) {
            bool overlap = ((pm0 & pm1) != 0) || (((pm1 & sp0_bit) != 0) && ((pm0 & sp1_bit) != 0));
            if (overlap) { rev0 = rev1 = true; e0 -= 2; e1 -= 2; }
        } else if (res0 == 2) {
            bool hit = ((pm0 & (1ULL << dest1)) != 0) || (res1 == 1 && dest1 == sp0 && ((pm0 & sp1_bit) != 0));
            if (hit) {
                if (res1 == 4) { rev0 = true; e0 -= 5; next_stun0 = 1; }
                else {
                    ko1 = true; e0 += 4; e1 -= 4;
                    if (dest0 == st.spawn[1]) {
                        if (plen0 == 2) { plen0 = 1; dest0 = p0_0; pm0 = (1ULL << p0_0); }
                        else { plen0 = 1; p0_0 = sp0; dest0 = sp0; pm0 = 0ULL; }
                    }
                }
            }
        } else {
            bool hit = ((pm1 & (1ULL << dest0)) != 0) || (res0 == 1 && dest0 == sp1 && ((pm1 & sp0_bit) != 0));
            if (hit) {
                if (res0 == 4) { rev1 = true; e1 -= 5; next_stun1 = 1; }
                else {
                    ko0 = true; e1 += 4; e0 -= 4;
                    if (dest1 == st.spawn[0]) {
                        if (plen1 == 2) { plen1 = 1; dest1 = p1_0; pm1 = (1ULL << p1_0); }
                        else { plen1 = 1; p1_0 = sp1; dest1 = sp1; pm1 = 0ULL; }
                    }
                }
            }
        }
    } else if (dest0 == dest1 || (dest0 == sp1 && dest1 == sp0)) {
        rev0 = true; rev1 = true;
    }

    int npos0 = sp0, npos1 = sp1;
    uint64_t fmask0 = 0, fmask1 = 0;
    if (__builtin_expect(!ko0, 1)) {
        if (rev0) npos0 = sp0;
        else {
            npos0 = dest0;
            if ((res0 == 1 || res0 == 2) && !(plen0 == 1 && p0_0 == sp0)) {
                fmask0 = pm0; own0 |= pm0; own1 &= ~pm0;
            }
        }
    }
    if (__builtin_expect(!ko1, 1)) {
        if (rev1) npos1 = sp1;
        else {
            npos1 = dest1;
            if ((res1 == 1 || res1 == 2) && !(plen1 == 1 && p1_0 == sp1)) {
                fmask1 = pm1; own1 |= pm1; own0 &= ~pm1;
            }
        }
    }
    if (__builtin_expect(ko0, 0)) {
        const uint64_t b = 1ULL << st.spawn[0]; npos0 = st.spawn[0]; own0 |= b; own1 &= ~b;
    }
    if (__builtin_expect(ko1, 0)) {
        const uint64_t b = 1ULL << st.spawn[1]; npos1 = st.spawn[1]; own1 |= b; own0 &= ~b;
    }

    st.pos[0] = static_cast<int8_t>(npos0);
    st.pos[1] = static_cast<int8_t>(npos1);
    st.own[0] = own0;
    st.own[1] = own1;

    if (__builtin_expect(any_traps != 0, 0)) {
        if (!rev0 && !ko0 && !trap_mid0 && (res0 == 1 || res0 == 2) && npos0 != sp0) {
            const uint64_t bit = 1ULL << npos0;
            if (st.trap[1] & bit) { st.trap[1] ^= bit; e0 -= 6; next_stun0 = 1; }
        }
        if (!rev1 && !ko1 && !trap_mid1 && (res1 == 1 || res1 == 2) && npos1 != sp1) {
            const uint64_t bit = 1ULL << npos1;
            if (st.trap[0] & bit) { st.trap[0] ^= bit; e1 -= 6; next_stun1 = 1; }
        }
    }

    if (__builtin_expect(pend_trap0 >= 0 && !ko0, 0)) st.trap[0] |= (1ULL << pend_trap0);
    if (__builtin_expect(pend_trap1 >= 0 && !ko1, 0)) st.trap[1] |= (1ULL << pend_trap1);

    if (__builtin_expect((st.orb_mask | st.ovl_mask) != 0, 1)) {
        if (fmask0) {
            uint64_t ho = st.orb_mask & fmask0;
            if (ho) { st.orb_mask ^= ho; e0 += 4 * fast_popcnt(ho); }
            uint64_t hv = st.ovl_mask & (fmask0 & ~ho);
            if (hv) { st.ovl_mask ^= hv; e0 += 10 * fast_popcnt(hv); next_stun0 = 1; }
        }
        if (fmask1) {
            uint64_t ho = st.orb_mask & fmask1;
            if (ho) { st.orb_mask ^= ho; e1 += 4 * fast_popcnt(ho); }
            uint64_t hv = st.ovl_mask & (fmask1 & ~ho);
            if (hv) { st.ovl_mask ^= hv; e1 += 10 * fast_popcnt(hv); next_stun1 = 1; }
        }
    }

    st.energy[0] = static_cast<int16_t>(e0);
    st.energy[1] = static_cast<int16_t>(e1);
    st.stunned[0] = next_stun0;
    st.stunned[1] = next_stun1;
    const int nturn = st.turn + 1;
    st.turn = static_cast<int8_t>(nturn);

    if (__builtin_expect((e0 > 0) & (e1 > 0) & (nturn < MAX_TURNS), 1)) {
        st.terminal = 0;
        return;
    }
    if (e0 <= 0 && e1 <= 0) st.terminal = 2;
    else if (e0 <= 0) st.terminal = -1;
    else if (e1 <= 0) st.terminal = 1;
    else {
        int c0 = fast_popcnt(own0), c1 = fast_popcnt(own1);
        if (c0 > c1) st.terminal = 1;
        else if (c1 > c0) st.terminal = -1;
        else if (e0 > e1) st.terminal = 1;
        else if (e1 > e0) st.terminal = -1;
        else st.terminal = 2;
    }
}

__attribute__((always_inline)) inline int gen_actions_i8(const State& __restrict st, int p, int8_t out[10]) {
    if (__builtin_expect(st.stunned[p] != 0, 0)) { out[0] = ACT_STUN; return 1; }
    const int pos = st.pos[p];
    const int ep = st.energy[p];
    const int cd = (ep >= 3) ? 1 : 0;
    int n = PRECOMP_CNT[pos][cd];
    std::memcpy(out, PRECOMP_ACTS[pos][cd], 8);
    out[8] = PRECOMP_ACTS[pos][cd][8];
    if (ep >= 2 && st.turn < MAX_TURNS - 1) {
        const uint64_t tp = st.trap[p];
        if (tp == 0 || (!(tp & (1ULL << pos)) && fast_popcnt(tp) < 3)) {
            out[n++] = ACT_TRAP;
        }
    }
    return n;
}



struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed = 0x9e3779b97f4a7c15ULL) noexcept : state(seed) {}
    __attribute__((always_inline)) inline uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    __attribute__((always_inline)) inline double next_unit() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    __attribute__((always_inline)) inline float next_float() noexcept {
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
    __attribute__((always_inline)) inline int next_int(int bound) noexcept {
        return (bound <= 1) ? 0 : static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
};

inline int clamp_cell(int c) noexcept {
    return (c < 0) ? 0 : ((c >= NUM_CELLS) ? (NUM_CELLS - 1) : c);
}

inline State make_initial_state() noexcept {
    State s{};
    s.own[0] = 1ULL << 0;
    s.own[1] = 1ULL << (NUM_CELLS - 1);
    s.trap[0] = 0ULL;
    s.trap[1] = 0ULL;
    s.orb_mask = 0ULL;
    s.ovl_mask = 0ULL;
    s.energy[0] = 10;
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

inline void spawn_items_official(State& s, SplitMix64& rng) noexcept {
    const uint64_t occ = (s.orb_mask | s.ovl_mask
                          | (1ULL << clamp_cell(s.pos[0]))
                          | (1ULL << clamp_cell(s.pos[1]))) & BOARD_MASK;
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
    if (f.terminal == 1) f.terminal = -1;
    else if (f.terminal == -1) f.terminal = 1;
    return f;
}

inline int spawns_remaining_after_turn(int turn) noexcept {
    int cnt = 0;
    for (int t = turn + 1; t < MAX_TURNS; ++t) {
        if (t % 3 == 0) ++cnt;
    }
    return cnt;
}

inline float terminal_value_p0(const State& s) noexcept {
    if (s.terminal == 1) return 1.0f;
    if (s.terminal == -1) return 0.0f;
    if (s.terminal == 2) return 0.5f;
    const int c0 = fast_popcnt(s.own[0] & BOARD_MASK);
    const int c1 = fast_popcnt(s.own[1] & BOARD_MASK);
    if (c0 > c1) return 1.0f;
    if (c0 < c1) return 0.0f;
    if (s.energy[0] > s.energy[1]) return 1.0f;
    if (s.energy[0] < s.energy[1]) return 0.0f;
    return 0.5f;
}

} // namespace v37_st
