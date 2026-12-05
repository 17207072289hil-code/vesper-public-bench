#pragma once
#ifndef VESPER_KT_00_STANDALONE_RULES_HPP
#define VESPER_KT_00_STANDALONE_RULES_HPP 1
// =============================================================================
// kt_00_standalone_rules.hpp
// Standalone Rule v5 7x7 Simultaneous-Move Physics Fallback (<15 KB, Zero Deps)
// Activated automatically when host fn_sp_01_rules.hpp is not present.
// Strictly enforces BL-04 (Rule v5 physics), BL-17 (64B State, alignof<=8),
// and BL-19 (zero cold attributes).
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if !defined(VESPER_STATE_DEFINED) && !defined(VESPER_V5_STATE_DEFINED) && !defined(VESPER_V6_STATE_DEFINED)
#define VESPER_STATE_DEFINED 1
#define VESPER_V5_STATE_DEFINED 1
#define VESPER_V6_STATE_DEFINED 1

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
static_assert(sizeof(State) == 64 && alignof(State) <= 8,
              "BL-17: State must be 64B with natural alignment <= 8B");

inline constexpr int GRID_N = 7;
inline constexpr int NUM_CELLS = 49;
inline constexpr int MAX_TURNS = 60;
inline constexpr int CENTER_CELL = 24;

inline constexpr int ACT_MOVE_U = 0;
inline constexpr int ACT_MOVE_D = 1;
inline constexpr int ACT_MOVE_L = 2;
inline constexpr int ACT_MOVE_R = 3;
inline constexpr int ACT_DASH_U = 4;
inline constexpr int ACT_DASH_D = 5;
inline constexpr int ACT_DASH_L = 6;
inline constexpr int ACT_DASH_R = 7;
inline constexpr int ACT_TRAP   = 8;
inline constexpr int ACT_SHIELD = 9;
inline constexpr int ACT_WAIT   = 10;
inline constexpr int NUM_ACTIONS = 11;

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
    bool     initialized;
};

inline BoardLUTs G_LUTS{};
inline int MANHATTAN_LUT[NUM_CELLS][NUM_CELLS]{};

inline int fast_popcnt(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return static_cast<int>((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

inline int fast_ctz64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return x ? __builtin_ctzll(x) : 64;
#else
    if (!x) return 64;
    int n = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; }
    return n;
#endif
}

inline uint64_t expand1(uint64_t b) noexcept {
    return (b >> 7) | ((b << 7) & BOARD_MASK) | ((b & NOT_COL0) >> 1) | ((b & NOT_COL6) << 1);
}

inline int clamp_cell(int c) noexcept {
    return (c < 0) ? 0 : ((c >= NUM_CELLS) ? (NUM_CELLS - 1) : c);
}

inline int d4_cell_raw(int cid, int sym) noexcept {
    int r = cid / GRID_N;
    int c = cid % GRID_N;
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
    const int dr = DR4[d];
    const int dc = (sym & 4) ? -DC4[d] : DC4[d];
    int ndr = dr, ndc = dc;
    switch (sym & 3) {
        case 1: ndr = dc; ndc = -dr; break;
        case 2: ndr = -dr; ndc = -dc; break;
        case 3: ndr = -dc; ndc = dr; break;
        default: break;
    }
    return (ndr == -1) ? 0 : ((ndr == 1) ? 1 : ((ndc == -1) ? 2 : 3));
}

inline void init_board_luts() noexcept {
    if (G_LUTS.initialized) return;
    for (int a = 0; a < NUM_CELLS; ++a) {
        const int ar = a / GRID_N;
        const int ac = a % GRID_N;
        uint64_t adj = 0ULL;
        for (int d = 0; d < 4; ++d) {
            const int r1 = ar + DR4[d];
            const int c1 = ac + DC4[d];
            if (r1 >= 0 && r1 < GRID_N && c1 >= 0 && c1 < GRID_N) {
                const int s1 = r1 * GRID_N + c1;
                G_LUTS.dir_sq[a][d] = static_cast<int8_t>(s1);
                adj |= (1ULL << s1);
                const int r2 = r1 + DR4[d];
                const int c2 = c1 + DC4[d];
                G_LUTS.dir2_sq[a][d] = (r2 >= 0 && r2 < GRID_N && c2 >= 0 && c2 < GRID_N)
                                           ? static_cast<int8_t>(r2 * GRID_N + c2)
                                           : static_cast<int8_t>(-1);
            } else {
                G_LUTS.dir_sq[a][d] = -1;
                G_LUTS.dir2_sq[a][d] = -1;
            }
        }
        G_LUTS.adj_mask[a] = adj;
        for (int b = 0; b < NUM_CELLS; ++b) {
            MANHATTAN_LUT[a][b] = std::abs(ar - b / GRID_N) + std::abs(ac - b % GRID_N);
        }
    }
    for (int sym = 0; sym < 8; ++sym) {
        for (int sq = 0; sq < NUM_CELLS; ++sq) {
            G_LUTS.d4_cell[sym][sq] = static_cast<uint8_t>(d4_cell_raw(sq, sym));
        }
        for (int d = 0; d < 4; ++d) {
            G_LUTS.d4_dir[sym][d] = static_cast<uint8_t>(d4_dir_raw(d, sym));
        }
    }
    for (int a = 0; a < 8; ++a) {
        for (int b = 0; b < 8; ++b) {
            int found = 0;
            for (int c = 0; c < 8; ++c) {
                bool ok = true;
                for (int sq = 0; sq < 10; ++sq) {
                    if (G_LUTS.d4_cell[a][G_LUTS.d4_cell[b][sq]] != G_LUTS.d4_cell[c][sq]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) { found = c; break; }
            }
            G_LUTS.d4_comp[a][b] = static_cast<uint8_t>(found);
            if (found == 0) G_LUTS.d4_inv[a] = static_cast<uint8_t>(b);
        }
    }
    G_LUTS.initialized = true;
}

// 100% Rule v5 bit-exact step_state (BL-04)
inline void step_state(const State& cur, int a0, int a1, State& nxt) noexcept {
    nxt = cur;
    if (cur.terminal) return;

    const int sp[2]    = {clamp_cell(cur.pos[0]), clamp_cell(cur.pos[1])};
    const int spawn[2] = {clamp_cell(cur.spawn[0]), clamp_cell(cur.spawn[1])};
    int e[2] = {cur.energy[0], cur.energy[1]};
    int s1[2] = {sp[0], sp[1]};
    int dest[2] = {sp[0], sp[1]};
    int plen[2] = {1, 1};
    int pend_trap[2] = {-1, -1};
    uint8_t res[2] = {5u, 5u};
    uint8_t next_stun[2] = {0u, 0u};
    uint64_t pm[2] = {1ULL << sp[0], 1ULL << sp[1]};
    bool trap_mid[2] = {false, false};
    const int raw_act[2] = {a0, a1};

    for (int p = 0; p < 2; ++p) {
        if (cur.stunned[p]) { res[p] = 5u; continue; }
        int eff = raw_act[p];
        if (eff >= ACT_DASH_U && eff <= ACT_DASH_R && e[p] < 3) eff -= 4;
        if (eff < 0 || eff >= NUM_ACTIONS) eff = ACT_WAIT;
        if (eff == ACT_SHIELD) {
            res[p] = 4u;
            e[p] += 2;
        } else if (eff == ACT_TRAP) {
            res[p] = 0u;
            const uint64_t bit = 1ULL << sp[p];
            if (e[p] >= 2 && !(cur.trap[p] & bit) && fast_popcnt(cur.trap[p] & BOARD_MASK) < 3) {
                e[p] -= 2;
                pend_trap[p] = sp[p];
                res[p] = 3u;
            }
        } else if (eff >= ACT_MOVE_U && eff <= ACT_MOVE_R) {
            const int d = eff - ACT_MOVE_U;
            const int c1 = G_LUTS.dir_sq[sp[p]][d];
            s1[p] = (c1 >= 0) ? c1 : sp[p];
            dest[p] = s1[p];
            plen[p] = 1;
            res[p] = 1u;
            pm[p] = 1ULL << s1[p];
        } else if (eff >= ACT_DASH_U && eff <= ACT_DASH_R) {
            const int d = eff - ACT_DASH_U;
            e[p] -= 3;
            res[p] = 2u;
            const int c1 = G_LUTS.dir_sq[sp[p]][d];
            const int c2 = G_LUTS.dir2_sq[sp[p]][d];
            s1[p] = (c1 >= 0) ? c1 : sp[p];
            if (c2 >= 0) {
                dest[p] = c2;
                plen[p] = 2;
                pm[p] = (1ULL << s1[p]) | (1ULL << c2);
            } else {
                dest[p] = s1[p];
                plen[p] = 1;
                pm[p] = 1ULL << s1[p];
            }
        } else {
            res[p] = 5u;
        }
    }

    const uint64_t any_traps = (nxt.trap[0] | nxt.trap[1]) & BOARD_MASK;
    if (any_traps != 0ULL) {
        for (int p = 0; p < 2; ++p) {
            if (res[p] == 2u && plen[p] == 2) {
                const uint64_t bit = 1ULL << s1[p];
                if ((nxt.trap[p ^ 1] & bit) != 0ULL) {
                    nxt.trap[p ^ 1] ^= bit;
                    e[p] -= 6;
                    next_stun[p] = 1u;
                    plen[p] = 1;
                    dest[p] = s1[p];
                    pm[p] = bit;
                    trap_mid[p] = true;
                }
            }
        }
    }

    bool rev[2] = {false, false};
    bool ko[2] = {false, false};
    const uint64_t sp0_bit = 1ULL << sp[0];
    const uint64_t sp1_bit = 1ULL << sp[1];
    if (res[0] == 2u || res[1] == 2u) {
        if (res[0] == 2u && res[1] == 2u) {
            const bool overlap = ((pm[0] & pm[1]) != 0ULL) ||
                                 (((pm[1] & sp0_bit) != 0ULL) && ((pm[0] & sp1_bit) != 0ULL));
            if (overlap) {
                rev[0] = rev[1] = true;
                e[0] -= 2;
                e[1] -= 2;
            }
        } else {
            const int w = (res[0] == 2u) ? 0 : 1;
            const int l = w ^ 1;
            const uint64_t spl_bit = 1ULL << sp[l];
            const bool hit = ((pm[w] & (1ULL << dest[l])) != 0ULL) ||
                             (res[l] == 1u && dest[l] == sp[w] && ((pm[w] & spl_bit) != 0ULL));
            if (hit) {
                if (res[l] == 4u) {
                    rev[w] = true;
                    e[w] -= 5;
                    next_stun[w] = 1u;
                } else {
                    ko[l] = true;
                    e[w] += 4;
                    e[l] -= 4;
                    if (dest[w] == spawn[l]) {
                        if (plen[w] == 2 && s1[w] != spawn[l]) {
                            plen[w] = 1;
                            dest[w] = s1[w];
                            pm[w] = 1ULL << s1[w];
                        } else {
                            plen[w] = 1;
                            s1[w] = sp[w];
                            dest[w] = sp[w];
                            pm[w] = 0ULL;
                        }
                    }
                }
            }
        }
    } else if (dest[0] == dest[1] || (dest[0] == sp[1] && dest[1] == sp[0])) {
        rev[0] = rev[1] = true;
    }

    int npos[2] = {sp[0], sp[1]};
    uint64_t fmask[2] = {0ULL, 0ULL};
    uint64_t own0 = nxt.own[0] & BOARD_MASK;
    uint64_t own1 = nxt.own[1] & BOARD_MASK;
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
                if ((nxt.trap[p ^ 1] & bit) != 0ULL) {
                    nxt.trap[p ^ 1] ^= bit;
                    e[p] -= 6;
                    next_stun[p] = 1u;
                }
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

    nxt.energy[0] = static_cast<int16_t>(e[0]);
    nxt.energy[1] = static_cast<int16_t>(e[1]);
    nxt.stunned[0] = next_stun[0];
    nxt.stunned[1] = next_stun[1];
    nxt.turn = static_cast<int8_t>(cur.turn + 1);
    nxt.terminal = (e[0] <= 0 || e[1] <= 0 || nxt.turn >= MAX_TURNS) ? 1 : 0;
}

inline float terminal_value_p0(const State& s) noexcept {
    const bool ko0 = (s.energy[0] <= 0);
    const bool ko1 = (s.energy[1] <= 0);
    if (ko0 && ko1) return 0.5f;
    if (ko0 != ko1) return ko1 ? 1.0f : 0.0f;
    const int t0 = fast_popcnt(s.own[0] & BOARD_MASK);
    const int t1 = fast_popcnt(s.own[1] & BOARD_MASK);
    if (t0 != t1) return (t0 > t1) ? 1.0f : 0.0f;
    return (s.energy[0] != s.energy[1]) ? ((s.energy[0] > s.energy[1]) ? 1.0f : 0.0f) : 0.5f;
}

inline int gen_actions_i8(const State& s, int player, int8_t out_acts[10]) noexcept {
    if (s.stunned[player]) {
        out_acts[0] = static_cast<int8_t>(ACT_WAIT);
        return 1;
    }
    const int sq = clamp_cell(s.pos[player]);
    int n = 0;
    for (int d = 0; d < 4; ++d) {
        if (G_LUTS.dir_sq[sq][d] >= 0) out_acts[n++] = static_cast<int8_t>(ACT_MOVE_U + d);
    }
    if (s.energy[player] >= 3) {
        for (int d = 0; d < 4; ++d) {
            if (G_LUTS.dir_sq[sq][d] >= 0) out_acts[n++] = static_cast<int8_t>(ACT_DASH_U + d);
        }
    }
    if (s.energy[player] >= 2 && ((s.trap[player] & (1ULL << sq)) == 0ULL) &&
        fast_popcnt(s.trap[player] & BOARD_MASK) < 3 && n < 9) {
        out_acts[n++] = static_cast<int8_t>(ACT_TRAP);
    }
    if (n < 10) out_acts[n++] = static_cast<int8_t>(ACT_SHIELD);
    if (n == 0) out_acts[n++] = static_cast<int8_t>(ACT_WAIT);
    return n;
}

namespace vesper5::rules {
inline constexpr int spawns_remaining_after_turn(int turn) noexcept {
    return (turn < 0) ? 20 : ((turn <= 56) ? ((59 - turn) / 3) : 0);
}
} // namespace vesper5::rules

inline State make_initial_state() noexcept {
    State s{};
    s.own[0] = 1ULL << 0;
    s.own[1] = 1ULL << (NUM_CELLS - 1);
    s.energy[0] = 10;
    s.energy[1] = 10;
    s.pos[0] = 0;
    s.pos[1] = static_cast<int8_t>(NUM_CELLS - 1);
    s.spawn[0] = 0;
    s.spawn[1] = static_cast<int8_t>(NUM_CELLS - 1);
    return s;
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

#endif // !VESPER_STATE_DEFINED

#endif // VESPER_KT_00_STANDALONE_RULES_HPP
