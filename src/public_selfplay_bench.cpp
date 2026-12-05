// ============================================================================
// PulseGrid 7x7 Exact Endgame Enumerator (C++20, Zero External Dependencies)
// Pure-Rule Simultaneous-Move Endgame Solver: IESDS + Exact Simplex LP
// Target: Multi-core public benchmark compute (e.g. 16-core AMD EPYC)
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace pulsegrid {

// ============================================================================
// 1. Official 7x7 Simultaneous Pulse Grid Constants & Actions
// ============================================================================

constexpr int kGridN = 7;
constexpr int kNumCells = kGridN * kGridN; // 49
constexpr int kMaxTurns = 60;
constexpr int kInitEnergy = 10;
constexpr int kSpawnP0 = 0;                 // (0, 0)
constexpr int kSpawnP1 = kNumCells - 1;     // (6, 6)
constexpr int kNumActions = 11;
constexpr uint64_t kBoardMask = (1ULL << kNumCells) - 1ULL;

enum Action : int {
    ACT_WAIT   = 0,
    ACT_MOVE_U = 1,
    ACT_MOVE_D = 2,
    ACT_MOVE_L = 3,
    ACT_MOVE_R = 4,
    ACT_DASH_U = 5,
    ACT_DASH_D = 6,
    ACT_DASH_L = 7,
    ACT_DASH_R = 8,
    ACT_TRAP   = 9,
    ACT_SHIELD = 10
};

enum ResolvedKind : uint8_t {
    RES_WAIT    = 0,
    RES_MOVE    = 1,
    RES_DASH    = 2,
    RES_TRAP    = 3,
    RES_SHIELD  = 4,
    RES_STUNNED = 5
};

constexpr int kDr[4] = {-1, 1, 0, 0};
constexpr int kDc[4] = {0, 0, -1, 1};

inline constexpr int cell_id(int r, int c) noexcept { return r * kGridN + c; }
inline constexpr int cell_r(int id) noexcept { return id / kGridN; }
inline constexpr int cell_c(int id) noexcept { return id % kGridN; }
inline constexpr bool in_bounds(int r, int c) noexcept {
    return r >= 0 && r < kGridN && c >= 0 && c < kGridN;
}

// ============================================================================
// 2. Deterministic SplitMix64 PRNG
// ============================================================================

struct SplitMix64 {
    uint64_t state = 0;

    explicit SplitMix64(uint64_t seed = 0) noexcept
        : state(seed ^ 0x9e3779b97f4a7c15ULL) {}

    inline uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    inline int next_int(int bound) noexcept {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }

    inline double next_unit() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// ============================================================================
// 3. Compact Bitboard Game State & Exact 9-Phase Physics Engine
// ============================================================================

struct BoardState {
    uint64_t own[2] = {1ULL << kSpawnP0, 1ULL << kSpawnP1};
    uint64_t trap[2] = {0ULL, 0ULL};
    uint64_t orb = 0ULL;
    uint64_t ovl = 0ULL;
    int16_t energy[2] = {kInitEnergy, kInitEnergy};
    uint8_t pos[2] = {static_cast<uint8_t>(kSpawnP0), static_cast<uint8_t>(kSpawnP1)};
    uint8_t stunned[2] = {0, 0};
    uint8_t turn = 0;

    inline bool operator==(const BoardState& o) const noexcept {
        return own[0] == o.own[0] && own[1] == o.own[1] &&
               trap[0] == o.trap[0] && trap[1] == o.trap[1] &&
               orb == o.orb && ovl == o.ovl &&
               energy[0] == o.energy[0] && energy[1] == o.energy[1] &&
               pos[0] == o.pos[0] && pos[1] == o.pos[1] &&
               stunned[0] == o.stunned[0] && stunned[1] == o.stunned[1] &&
               turn == o.turn;
    }

    inline int territory(int p) const noexcept {
        return std::popcount(own[p] & kBoardMask);
    }

    inline int trap_count(int p) const noexcept {
        return std::popcount(trap[p] & kBoardMask);
    }

    inline void paint_cell(int idx, int p) noexcept {
        const uint64_t bit = 1ULL << idx;
        own[p] |= bit;
        own[1 - p] &= ~bit;
    }

    inline bool is_terminal() const noexcept {
        return energy[0] <= 0 || energy[1] <= 0 || turn >= kMaxTurns;
    }

    // Exact terminal payoff from P0 perspective: +1.0 (P0 win), -1.0 (P1 win), 0.0 (Draw)
    inline double terminal_value() const noexcept {
        if (energy[0] <= 0 && energy[1] <= 0) return 0.0;
        if (energy[0] <= 0) return -1.0;
        if (energy[1] <= 0) return 1.0;
        const int t0 = territory(0);
        const int t1 = territory(1);
        if (t0 > t1) return 1.0;
        if (t1 > t0) return -1.0;
        if (energy[0] > energy[1]) return 1.0;
        if (energy[1] > energy[0]) return -1.0;
        return 0.0;
    }

    // Exact symmetric item spawn (used during opening/midgame playout before endgame)
    void spawn_items(SplitMix64& rng) noexcept {
        const uint64_t occ = orb | ovl | (1ULL << pos[0]) | (1ULL << pos[1]);
        int cand[25];
        int nc = 0;
        for (int id1 = 0; id1 <= 24; ++id1) {
            const int id2 = (kNumCells - 1) - id1;
            if (!(occ & (1ULL << id1)) && !(occ & (1ULL << id2))) {
                cand[nc++] = id1;
            }
        }
        if (nc == 0) return;
        const int id1 = cand[rng.next_int(nc)];
        const int id2 = (kNumCells - 1) - id1;
        if (rng.next_unit() < 0.2) {
            ovl |= (1ULL << id1);
            if (id2 != id1) ovl |= (1ULL << id2);
        } else {
            orb |= (1ULL << id1);
            if (id2 != id1) orb |= (1ULL << id2);
        }
    }
};

// Pure-function 9-phase simultaneous step aligned 100% with official 7x7 rules
inline BoardState step_state(const BoardState& cur, int a0, int a1) noexcept {
    BoardState st = cur;
    constexpr int kSpawn[2] = {kSpawnP0, kSpawnP1};
    const int raw_act[2] = {a0, a1};
    const int start_pos[2] = {static_cast<int>(cur.pos[0]), static_cast<int>(cur.pos[1])};

    uint8_t next_stun[2] = {0, 0};
    uint8_t res[2] = {RES_WAIT, RES_WAIT};
    int path[2][2] = {{start_pos[0], start_pos[0]}, {start_pos[1], start_pos[1]}};
    int plen[2] = {1, 1};
    bool trap_hit_mid[2] = {false, false};
    int pending_trap[2] = {-1, -1};

    // Phase 1: Action resolution & energy deductions
    for (int p = 0; p < 2; ++p) {
        if (cur.stunned[p]) {
            res[p] = RES_STUNNED;
            continue;
        }
        int a = raw_act[p];
        if (a >= ACT_DASH_U && a <= ACT_DASH_R) {
            const int d = a - ACT_DASH_U;
            if (st.energy[p] >= 3) {
                st.energy[p] = static_cast<int16_t>(st.energy[p] - 3);
                res[p] = RES_DASH;
                const int r1 = cell_r(start_pos[p]) + kDr[d];
                const int c1 = cell_c(start_pos[p]) + kDc[d];
                if (in_bounds(r1, c1)) {
                    path[p][0] = cell_id(r1, c1);
                    plen[p] = 1;
                    const int r2 = r1 + kDr[d];
                    const int c2 = c1 + kDc[d];
                    if (in_bounds(r2, c2)) {
                        path[p][1] = cell_id(r2, c2);
                        plen[p] = 2;
                    }
                }
            } else {
                a = ACT_MOVE_U + d; // Insufficient energy: DASH downgrades to MOVE
            }
        }

        if (a >= ACT_MOVE_U && a <= ACT_MOVE_R) {
            const int d = a - ACT_MOVE_U;
            res[p] = RES_MOVE;
            const int r1 = cell_r(start_pos[p]) + kDr[d];
            const int c1 = cell_c(start_pos[p]) + kDc[d];
            path[p][0] = in_bounds(r1, c1) ? cell_id(r1, c1) : start_pos[p];
            plen[p] = 1;
        } else if (a == ACT_TRAP) {
            const uint64_t bit = 1ULL << start_pos[p];
            if (st.energy[p] >= 2 && st.trap_count(p) < 3 && !(st.trap[p] & bit)) {
                st.energy[p] = static_cast<int16_t>(st.energy[p] - 2);
                pending_trap[p] = start_pos[p];
                res[p] = RES_TRAP;
            } else {
                res[p] = RES_WAIT;
            }
        } else if (a == ACT_SHIELD) {
            st.energy[p] = static_cast<int16_t>(st.energy[p] + 2);
            res[p] = RES_SHIELD;
        } else if (res[p] != RES_DASH) {
            res[p] = RES_WAIT;
        }
    }

    // Phase 2: Mid-DASH trap trigger on step 1
    for (int p = 0; p < 2; ++p) {
        const int opp = 1 - p;
        if (res[p] == RES_DASH && plen[p] == 2) {
            const int s1 = path[p][0];
            const uint64_t bit = 1ULL << s1;
            if (st.trap[opp] & bit) {
                st.trap[opp] &= ~bit;
                st.energy[p] = static_cast<int16_t>(st.energy[p] - 6);
                next_stun[p] = 1;
                plen[p] = 1;
                trap_hit_mid[p] = true;
            }
        }
    }

    // Phase 3: Collision resolution
    int dest[2] = {path[0][plen[0] - 1], path[1][plen[1] - 1]};
    bool reverted[2] = {false, false};
    bool knocked[2] = {false, false};

    auto in_path = [&](int p, int c) noexcept -> bool {
        return path[p][0] == c || (plen[p] == 2 && path[p][1] == c);
    };
    auto dash_hits = [&](int d_id, int o_id) noexcept -> bool {
        if (in_path(d_id, dest[o_id])) return true;
        if (res[o_id] == RES_MOVE && dest[o_id] == start_pos[d_id] && in_path(d_id, start_pos[o_id])) {
            return true;
        }
        return false;
    };

    if (res[0] == RES_DASH && res[1] == RES_DASH) {
        bool overlap = false;
        for (int i = 0; i < plen[0]; ++i) {
            if (in_path(1, path[0][i])) {
                overlap = true;
                break;
            }
        }
        if (!overlap && in_path(1, start_pos[0]) && in_path(0, start_pos[1])) {
            overlap = true;
        }
        if (overlap) {
            reverted[0] = true;
            reverted[1] = true;
            st.energy[0] = static_cast<int16_t>(st.energy[0] - 2);
            st.energy[1] = static_cast<int16_t>(st.energy[1] - 2);
        }
    } else if (res[0] == RES_DASH || res[1] == RES_DASH) {
        const int d_id = (res[0] == RES_DASH) ? 0 : 1;
        const int o_id = 1 - d_id;
        if (dash_hits(d_id, o_id)) {
            if (res[o_id] == RES_SHIELD) {
                reverted[d_id] = true;
                st.energy[d_id] = static_cast<int16_t>(st.energy[d_id] - 5);
                next_stun[d_id] = 1;
            } else {
                knocked[o_id] = true;
                st.energy[d_id] = static_cast<int16_t>(st.energy[d_id] + 4);
                st.energy[o_id] = static_cast<int16_t>(st.energy[o_id] - 4);
                if (dest[d_id] == kSpawn[o_id]) {
                    if (plen[d_id] >= 2) {
                        plen[d_id] = 1;
                        dest[d_id] = path[d_id][0];
                    } else {
                        path[d_id][0] = start_pos[d_id];
                        plen[d_id] = 1;
                        dest[d_id] = start_pos[d_id];
                    }
                }
            }
        }
    } else if (res[0] == RES_MOVE && res[1] == RES_MOVE) {
        if (dest[0] == dest[1] || (dest[0] == start_pos[1] && dest[1] == start_pos[0])) {
            reverted[0] = true;
            reverted[1] = true;
        }
    } else {
        for (int p = 0; p < 2; ++p) {
            if (res[p] == RES_MOVE && dest[p] == dest[1 - p]) {
                reverted[p] = true;
            }
        }
    }

    // Phase 4: Position updates & territory painting
    int fpath[2][2] = {{0, 0}, {0, 0}};
    int fplen[2] = {0, 0};
    for (int p = 0; p < 2; ++p) {
        if (!knocked[p]) {
            if (reverted[p]) {
                st.pos[p] = static_cast<uint8_t>(start_pos[p]);
                fplen[p] = 0;
            } else {
                st.pos[p] = static_cast<uint8_t>(dest[p]);
                const bool moved = (res[p] == RES_MOVE || res[p] == RES_DASH) &&
                                   !(plen[p] == 1 && path[p][0] == start_pos[p]);
                if (moved) {
                    for (int i = 0; i < plen[p]; ++i) {
                        st.paint_cell(path[p][i], p);
                        fpath[p][i] = path[p][i];
                    }
                    fplen[p] = plen[p];
                }
            }
        }
    }
    for (int p = 0; p < 2; ++p) {
        if (knocked[p]) {
            st.pos[p] = static_cast<uint8_t>(kSpawn[p]);
            st.paint_cell(kSpawn[p], p);
            fplen[p] = 0;
        }
    }

    // Phase 5: Endpoint trap trigger
    for (int p = 0; p < 2; ++p) {
        const int opp = 1 - p;
        if (!reverted[p] && !knocked[p] && !trap_hit_mid[p] &&
            (res[p] == RES_MOVE || res[p] == RES_DASH) &&
            static_cast<int>(st.pos[p]) != start_pos[p]) {
            const uint64_t bit = 1ULL << st.pos[p];
            if (st.trap[opp] & bit) {
                st.trap[opp] &= ~bit;
                st.energy[p] = static_cast<int16_t>(st.energy[p] - 6);
                next_stun[p] = 1;
            }
        }
    }

    // Phase 6: Pending trap placement
    for (int p = 0; p < 2; ++p) {
        if (pending_trap[p] >= 0 && !knocked[p]) {
            const uint64_t bit = 1ULL << pending_trap[p];
            if (!(st.trap[p] & bit) && st.trap_count(p) < 3) {
                st.trap[p] |= bit;
            }
        }
    }

    // Phase 7: Item pickup (P0 then P1)
    for (int p = 0; p < 2; ++p) {
        for (int i = 0; i < fplen[p]; ++i) {
            const uint64_t bit = 1ULL << fpath[p][i];
            if (st.orb & bit) {
                st.orb &= ~bit;
                st.energy[p] = static_cast<int16_t>(st.energy[p] + 4);
            } else if (st.ovl & bit) {
                st.ovl &= ~bit;
                st.energy[p] = static_cast<int16_t>(st.energy[p] + 10);
                next_stun[p] = 1;
            }
        }
    }

    // Phase 8 & 9: Stun update & turn increment
    st.stunned[0] = next_stun[0];
    st.stunned[1] = next_stun[1];
    st.turn = static_cast<uint8_t>(cur.turn + 1);
    return st;
}

// Collect physically distinct legal actions (skipping only actions that
// downgrade identically in Phase 1 to another already-included action)
inline int list_effective_actions(const BoardState& st, int p, int out_acts[kNumActions]) noexcept {
    if (st.stunned[p]) {
        out_acts[0] = ACT_WAIT;
        return 1;
    }
    int n = 0;
    const int r = cell_r(st.pos[p]);
    const int c = cell_c(st.pos[p]);

    out_acts[n++] = ACT_SHIELD; // Always valid (+2 energy, blocks DASH)
    out_acts[n++] = ACT_WAIT;   // Baseline wait

    for (int d = 0; d < 4; ++d) {
        if (in_bounds(r + kDr[d], c + kDc[d])) {
            out_acts[n++] = ACT_MOVE_U + d;
        }
    }
    if (st.energy[p] >= 3) {
        for (int d = 0; d < 4; ++d) {
            out_acts[n++] = ACT_DASH_U + d;
        }
    }
    const uint64_t pos_bit = 1ULL << st.pos[p];
    if (st.energy[p] >= 2 && st.trap_count(p) < 3 && !(st.trap[p] & pos_bit)) {
        out_acts[n++] = ACT_TRAP;
    }
    return n;
}

// ============================================================================
// 4. Exact Matrix Game Solver: Saddle + IESDS + 2x2 + Exact Simplex LP
// ============================================================================

enum class SolverPath : uint8_t {
    Saddle = 0,
    IesdsPure = 1,
    Iesds2x2 = 2,
    SimplexLP = 3
};

inline const char* solver_path_name(SolverPath sp) noexcept {
    switch (sp) {
        case SolverPath::Saddle:    return "saddle";
        case SolverPath::IesdsPure: return "iesds_pure";
        case SolverPath::Iesds2x2:  return "iesds_2x2";
        case SolverPath::SimplexLP: return "simplex_lp";
    }
    return "simplex_lp";
}

struct MatrixSolution {
    double value = 0.0;
    double nash_gap = 0.0;
    std::array<double, kNumActions> p0{};
    std::array<double, kNumActions> p1{};
    SolverPath path = SolverPath::Saddle;
};

// Computes exact primal-dual Nash gap on full R x C matrix
inline double compute_nash_gap(const double mat[kNumActions][kNumActions],
                               int R, int C,
                               const double* p_row, const double* q_col) noexcept {
    double best_p0 = -1e18;
    for (int i = 0; i < R; ++i) {
        double v = 0.0;
        for (int j = 0; j < C; ++j) v += mat[i][j] * q_col[j];
        if (v > best_p0) best_p0 = v;
    }
    double best_p1 = 1e18;
    for (int j = 0; j < C; ++j) {
        double v = 0.0;
        for (int i = 0; i < R; ++i) v += p_row[i] * mat[i][j];
        if (v < best_p1) best_p1 = v;
    }
    return std::max(0.0, best_p0 - best_p1);
}

// Exact Simplex LP with Bland's anti-cycling rule for zero-sum matrix game (r <= 11, c <= 11)
// Solves: max sum(y_j) s.t. M * y <= 1, y >= 0, where M_ij = A_ij + shift >= 2.0 > 0
inline void solve_simplex_exact(const double sub[kNumActions][kNumActions],
                                int r, int c,
                                double& out_val,
                                double out_p[kNumActions],
                                double out_q[kNumActions]) noexcept {
    constexpr double kEps = 1e-12;
    double min_a = sub[0][0];
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < c; ++j) {
            if (sub[i][j] < min_a) min_a = sub[i][j];
        }
    }
    const double shift = 2.0 - min_a; // All shifted entries >= 2.0

    // Tableau layout: (r + 1) rows x (c + r + 1) cols
    // Columns 0..c-1: primal y_j; columns c..c+r-1: slacks s_i; column c+r: RHS
    // Row r: objective row (initial -1 for y_j, 0 for slacks, 0 for RHS)
    const int nvars = c + r;
    const int rhs = nvars;
    double tab[kNumActions + 1][2 * kNumActions + 1]{};
    int basis[kNumActions];

    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < c; ++j) {
            tab[i][j] = sub[i][j] + shift;
        }
        tab[i][c + i] = 1.0;
        tab[i][rhs] = 1.0;
        basis[i] = c + i;
    }
    for (int j = 0; j < c; ++j) {
        tab[r][j] = -1.0;
    }

    // Bland's rule simplex iterations (guaranteed finite termination)
    constexpr int kMaxIter = 2000;
    for (int iter = 0; iter < kMaxIter; ++iter) {
        int enter = -1;
        for (int j = 0; j < nvars; ++j) {
            if (tab[r][j] < -kEps) {
                enter = j;
                break; // Bland's rule: smallest index
            }
        }
        if (enter < 0) break; // Optimal reached

        int leave = -1;
        double best_ratio = std::numeric_limits<double>::infinity();
        for (int i = 0; i < r; ++i) {
            const double a = tab[i][enter];
            if (a > kEps) {
                const double ratio = tab[i][rhs] / a;
                if (ratio < best_ratio - kEps ||
                    (std::abs(ratio - best_ratio) <= kEps &&
                     (leave < 0 || basis[i] < basis[leave]))) {
                    best_ratio = ratio;
                    leave = i;
                }
            }
        }
        if (leave < 0) break;

        // Pivot on (leave, enter)
        const double piv = tab[leave][enter];
        const double inv_piv = 1.0 / piv;
        for (int j = 0; j <= rhs; ++j) {
            tab[leave][j] *= inv_piv;
        }
        for (int i = 0; i <= r; ++i) {
            if (i == leave) continue;
            const double f = tab[i][enter];
            if (std::abs(f) > 0.0) {
                for (int j = 0; j <= rhs; ++j) {
                    tab[i][j] -= f * tab[leave][j];
                }
                tab[i][enter] = 0.0;
            }
        }
        basis[leave] = enter;
    }

    double y[kNumActions]{};
    for (int i = 0; i < r; ++i) {
        if (basis[i] < c) {
            y[basis[i]] = std::max(0.0, tab[i][rhs]);
        }
    }
    double sum_y = 0.0;
    for (int j = 0; j < c; ++j) sum_y += y[j];

    double x[kNumActions]{};
    double sum_x = 0.0;
    for (int i = 0; i < r; ++i) {
        x[i] = std::max(0.0, tab[r][c + i]);
        sum_x += x[i];
    }

    const double z_opt = (sum_y > kEps) ? sum_y : 1.0;
    out_val = (1.0 / z_opt) - shift;
    for (int j = 0; j < c; ++j) out_q[j] = (sum_y > kEps) ? (y[j] / sum_y) : (1.0 / c);
    for (int i = 0; i < r; ++i) out_p[i] = (sum_x > kEps) ? (x[i] / sum_x) : (1.0 / r);
}

// Solves R x C zero-sum game with saddle check -> IESDS -> 2x2 -> Exact Simplex LP
inline void solve_matrix_game(const double mat[kNumActions][kNumActions],
                              int R, int C,
                              const int row_acts[kNumActions],
                              const int col_acts[kNumActions],
                              bool need_policy,
                              MatrixSolution& sol) noexcept {
    constexpr double kTol = 1e-11;
    sol.p0.fill(0.0);
    sol.p1.fill(0.0);

    // 1. Fast saddle-point check on full matrix
    double maximin = -1e18;
    int best_r = 0;
    for (int i = 0; i < R; ++i) {
        double rmin = mat[i][0];
        for (int j = 1; j < C; ++j) {
            if (mat[i][j] < rmin) rmin = mat[i][j];
        }
        if (rmin > maximin) {
            maximin = rmin;
            best_r = i;
        }
    }
    double minimax = 1e18;
    int best_c = 0;
    for (int j = 0; j < C; ++j) {
        double cmax = mat[0][j];
        for (int i = 1; i < R; ++i) {
            if (mat[i][j] > cmax) cmax = mat[i][j];
        }
        if (cmax < minimax) {
            minimax = cmax;
            best_c = j;
        }
    }
    if (minimax - maximin <= kTol) {
        sol.value = 0.5 * (maximin + minimax);
        sol.path = SolverPath::Saddle;
        sol.nash_gap = 0.0;
        if (need_policy) {
            sol.p0[row_acts[best_r]] = 1.0;
            sol.p1[col_acts[best_c]] = 1.0;
        }
        return;
    }

    // 2. Iterative Elimination of Weakly Dominated Strategies (IESDS)
    int act_r[kNumActions], act_c[kNumActions];
    int nr = R, nc = C;
    for (int i = 0; i < R; ++i) act_r[i] = i;
    for (int j = 0; j < C; ++j) act_c[j] = j;

    bool changed = true;
    while (changed && nr > 1 && nc > 1) {
        changed = false;
        // Eliminate dominated rows
        for (int a = 0; a < nr && nr > 1; ++a) {
            const int ri = act_r[a];
            bool dom = false;
            for (int b = 0; b < nr; ++b) {
                if (a == b) continue;
                const int rk = act_r[b];
                bool ge_all = true;
                for (int c_idx = 0; c_idx < nc; ++c_idx) {
                    const int cj = act_c[c_idx];
                    if (mat[rk][cj] + kTol < mat[ri][cj]) {
                        ge_all = false;
                        break;
                    }
                }
                if (ge_all) {
                    dom = true;
                    break;
                }
            }
            if (dom) {
                act_r[a] = act_r[--nr];
                --a;
                changed = true;
            }
        }
        // Eliminate dominated columns
        for (int a = 0; a < nc && nc > 1; ++a) {
            const int cj = act_c[a];
            bool dom = false;
            for (int b = 0; b < nc; ++b) {
                if (a == b) continue;
                const int cl = act_c[b];
                bool le_all = true;
                for (int r_idx = 0; r_idx < nr; ++r_idx) {
                    const int ri = act_r[r_idx];
                    if (mat[ri][cl] - kTol > mat[ri][cj]) {
                        le_all = false;
                        break;
                    }
                }
                if (le_all) {
                    dom = true;
                    break;
                }
            }
            if (dom) {
                act_c[a] = act_c[--nc];
                --a;
                changed = true;
            }
        }
    }

    // 3. Check reduced pure equilibrium
    if (nr == 1 || nc == 1) {
        int pick_r = act_r[0];
        int pick_c = act_c[0];
        if (nr == 1) {
            double best = mat[pick_r][act_c[0]];
            for (int j = 1; j < nc; ++j) {
                if (mat[pick_r][act_c[j]] < best) {
                    best = mat[pick_r][act_c[j]];
                    pick_c = act_c[j];
                }
            }
        } else {
            double best = mat[act_r[0]][pick_c];
            for (int i = 1; i < nr; ++i) {
                if (mat[act_r[i]][pick_c] > best) {
                    best = mat[act_r[i]][pick_c];
                    pick_r = act_r[i];
                }
            }
        }
        sol.value = mat[pick_r][pick_c];
        sol.path = SolverPath::IesdsPure;
        sol.nash_gap = 0.0;
        if (need_policy) {
            sol.p0[row_acts[pick_r]] = 1.0;
            sol.p1[col_acts[pick_c]] = 1.0;
        }
        return;
    }

    double sub[kNumActions][kNumActions]{};
    for (int i = 0; i < nr; ++i) {
        for (int j = 0; j < nc; ++j) {
            sub[i][j] = mat[act_r[i]][act_c[j]];
        }
    }

    double sub_p[kNumActions]{};
    double sub_q[kNumActions]{};

    // 4. Exact 2x2 closed-form shortcut
    if (nr == 2 && nc == 2) {
        const double a = sub[0][0], b = sub[0][1], c = sub[1][0], d = sub[1][1];
        const double denom = a - b - c + d;
        if (std::abs(denom) > kTol) {
            const double p0 = (d - c) / denom;
            const double q0 = (d - b) / denom;
            if (p0 >= -kTol && p0 <= 1.0 + kTol && q0 >= -kTol && q0 <= 1.0 + kTol) {
                sub_p[0] = std::clamp(p0, 0.0, 1.0);
                sub_p[1] = 1.0 - sub_p[0];
                sub_q[0] = std::clamp(q0, 0.0, 1.0);
                sub_q[1] = 1.0 - sub_q[0];
                sol.value = (a * d - b * c) / denom;
                sol.path = SolverPath::Iesds2x2;
                double full_p[kNumActions]{}, full_q[kNumActions]{};
                for (int i = 0; i < nr; ++i) full_p[act_r[i]] = sub_p[i];
                for (int j = 0; j < nc; ++j) full_q[act_c[j]] = sub_q[j];
                sol.nash_gap = compute_nash_gap(mat, R, C, full_p, full_q);
                if (need_policy) {
                    for (int i = 0; i < nr; ++i) sol.p0[row_acts[act_r[i]]] = sub_p[i];
                    for (int j = 0; j < nc; ++j) sol.p1[col_acts[act_c[j]]] = sub_q[j];
                }
                return;
            }
        }
    }

    // 5. Exact Simplex LP on reduced matrix
    solve_simplex_exact(sub, nr, nc, sol.value, sub_p, sub_q);
    sol.path = SolverPath::SimplexLP;

    double full_p[kNumActions]{}, full_q[kNumActions]{};
    for (int i = 0; i < nr; ++i) full_p[act_r[i]] = sub_p[i];
    for (int j = 0; j < nc; ++j) full_q[act_c[j]] = sub_q[j];
    sol.nash_gap = compute_nash_gap(mat, R, C, full_p, full_q);

    if (need_policy) {
        for (int i = 0; i < nr; ++i) sol.p0[row_acts[act_r[i]]] = sub_p[i];
        for (int j = 0; j < nc; ++j) sol.p1[col_acts[act_c[j]]] = sub_q[j];
    }
}

// ============================================================================
// 5. Thread-Local Exact Transposition Table (Collision-Free State Verification)
// ============================================================================

inline uint64_t hash_state(const BoardState& st) noexcept {
    auto mix = [](uint64_t x) noexcept -> uint64_t {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    uint64_t h = mix(st.own[0] ^ 0x1111111111111111ULL);
    h ^= mix(st.own[1] + 0x2222222222222222ULL);
    h ^= mix((st.trap[0] << 1) ^ (st.trap[1] << 7) ^ 0x3333333333333333ULL);
    h ^= mix((st.orb << 3) ^ (st.ovl << 11) ^ 0x4444444444444444ULL);
    const uint64_t meta =
        static_cast<uint64_t>(static_cast<uint16_t>(st.energy[0])) |
        (static_cast<uint64_t>(static_cast<uint16_t>(st.energy[1])) << 16) |
        (static_cast<uint64_t>(st.pos[0]) << 32) |
        (static_cast<uint64_t>(st.pos[1]) << 40) |
        (static_cast<uint64_t>(st.stunned[0]) << 48) |
        (static_cast<uint64_t>(st.stunned[1]) << 49) |
        (static_cast<uint64_t>(st.turn) << 52);
    h ^= mix(meta ^ 0x5555555555555555ULL);
    return h;
}

struct ExactTT {
    struct Entry {
        uint32_t epoch = 0;
        BoardState key{};
        double value = 0.0;
    };

    std::vector<Entry> table;
    uint32_t mask = 0;
    uint32_t epoch = 1;

    explicit ExactTT(size_t pow2_size = (1u << 18)) : table(pow2_size), mask(static_cast<uint32_t>(pow2_size - 1)) {}

    void clear_fast() noexcept {
        ++epoch;
        if (epoch == 0) {
            for (auto& e : table) e.epoch = 0;
            epoch = 1;
        }
    }

    bool probe(const BoardState& st, uint64_t h, double& out_val) const noexcept {
        uint32_t idx = static_cast<uint32_t>(h) & mask;
        for (int p = 0; p < 8; ++p) {
            const Entry& e = table[(idx + p) & mask];
            if (e.epoch != epoch) return false;
            if (e.key == st) {
                out_val = e.value;
                return true;
            }
        }
        return false;
    }

    void store(const BoardState& st, uint64_t h, double val) noexcept {
        uint32_t idx = static_cast<uint32_t>(h) & mask;
        for (int p = 0; p < 8; ++p) {
            Entry& e = table[(idx + p) & mask];
            if (e.epoch != epoch || e.key == st) {
                e.epoch = epoch;
                e.key = st;
                e.value = val;
                return;
            }
        }
        // Fallback overwrite on primary slot
        Entry& e = table[idx];
        e.epoch = epoch;
        e.key = st;
        e.value = val;
    }
};

// ============================================================================
// 6. Recursive Exact Backward-Induction Endgame Solver
// ============================================================================

struct EndgameSolver {
    ExactTT tt;
    uint64_t nodes = 0;

    explicit EndgameSolver(size_t tt_entries = (1u << 18)) : tt(tt_entries) {}

    // Exact mathematical dominance bound:
    // Max energy loss per turn is 14 (DASH -3 + mid-trap -6 + shield-recoil -5).
    // Max territory-diff swing per turn is <= 5 (2 cells flipped = 4, +1 spawn paint).
    // If neither player can be KO'd and territory lead exceeds 5 * rem, outcome is locked.
    static inline bool exact_locked_outcome(const BoardState& st, int rem, double& out_val) noexcept {
        if (st.energy[0] > 15 * rem && st.energy[1] > 15 * rem) {
            const int diff = st.territory(0) - st.territory(1);
            if (diff > 5 * rem) {
                out_val = 1.0;
                return true;
            }
            if (diff < -5 * rem) {
                out_val = -1.0;
                return true;
            }
        }
        return false;
    }

    double solve_value(const BoardState& st, int rem) noexcept {
        if (st.is_terminal() || rem <= 0) {
            return st.terminal_value();
        }
        double locked = 0.0;
        if (exact_locked_outcome(st, rem, locked)) {
            return locked;
        }
        const uint64_t h = hash_state(st);
        double cached = 0.0;
        if (tt.probe(st, h, cached)) {
            return cached;
        }
        ++nodes;

        int acts0[kNumActions], acts1[kNumActions];
        const int n0 = list_effective_actions(st, 0, acts0);
        const int n1 = list_effective_actions(st, 1, acts1);

        double mat[kNumActions][kNumActions]{};
        for (int i = 0; i < n0; ++i) {
            for (int j = 0; j < n1; ++j) {
                const BoardState nxt = step_state(st, acts0[i], acts1[j]);
                mat[i][j] = (rem == 1 || nxt.is_terminal())
                    ? nxt.terminal_value()
                    : solve_value(nxt, rem - 1);
            }
        }

        MatrixSolution sol;
        solve_matrix_game(mat, n0, n1, acts0, acts1, false, sol);
        tt.store(st, h, sol.value);
        return sol.value;
    }

    MatrixSolution solve_root(const BoardState& root, int rem) noexcept {
        tt.clear_fast();
        nodes = 1;

        int acts0[kNumActions], acts1[kNumActions];
        const int n0 = list_effective_actions(root, 0, acts0);
        const int n1 = list_effective_actions(root, 1, acts1);

        double mat[kNumActions][kNumActions]{};
        for (int i = 0; i < n0; ++i) {
            for (int j = 0; j < n1; ++j) {
                const BoardState nxt = step_state(root, acts0[i], acts1[j]);
                mat[i][j] = (rem == 1 || nxt.is_terminal())
                    ? nxt.terminal_value()
                    : solve_value(nxt, rem - 1);
            }
        }

        MatrixSolution sol;
        solve_matrix_game(mat, n0, n1, acts0, acts1, true, sol);
        return sol;
    }
};

// ============================================================================
// 7. Pure-Rule Reachable Endgame Position Sampler (Zero Private Weights)
// ============================================================================

inline int pick_rule_playout_action(const BoardState& st, int p, SplitMix64& rng) noexcept {
    int acts[kNumActions];
    const int n = list_effective_actions(st, p, acts);
    if (n <= 1) return acts[0];

    // 70% lightweight pure-rule territorial/safety heuristic, 30% uniform exploration
    if (rng.next_unit() < 0.30) {
        return acts[rng.next_int(n)];
    }

    const int r = cell_r(st.pos[p]);
    const int c = cell_c(st.pos[p]);
    const int opp = 1 - p;
    int best_act = acts[0];
    int best_score = -100000;

    for (int i = 0; i < n; ++i) {
        const int a = acts[i];
        int score = rng.next_int(7); // Tie-breaking jitter
        if (a == ACT_SHIELD) {
            score += (st.energy[p] <= 5) ? 28 : 8;
        } else if (a == ACT_WAIT) {
            score -= 5;
        } else if (a == ACT_TRAP) {
            score += (st.energy[p] >= 8) ? 14 : 2;
        } else if (a >= ACT_MOVE_U && a <= ACT_MOVE_R) {
            const int d = a - ACT_MOVE_U;
            const int nr = r + kDr[d];
            const int nc = c + kDc[d];
            const int nid = cell_id(nr, nc);
            const uint64_t bit = 1ULL << nid;
            if (!(st.own[p] & bit)) score += (st.own[opp] & bit) ? 22 : 16;
            if (st.orb & bit) score += 18;
            if (st.ovl & bit) score += 10;
        } else if (a >= ACT_DASH_U && a <= ACT_DASH_R) {
            const int d = a - ACT_DASH_U;
            const int r1 = r + kDr[d], c1 = c + kDc[d];
            if (!in_bounds(r1, c1)) {
                score -= 25;
            } else {
                const int id1 = cell_id(r1, c1);
                if (!(st.own[p] & (1ULL << id1))) score += 12;
                const int r2 = r1 + kDr[d], c2 = c1 + kDc[d];
                if (in_bounds(r2, c2)) {
                    const int id2 = cell_id(r2, c2);
                    if (!(st.own[p] & (1ULL << id2))) score += 14;
                    if (id2 == st.pos[opp] || id1 == st.pos[opp]) score += 20;
                }
                if (st.energy[p] < 6) score -= 12;
            }
        }
        if (score > best_score) {
            best_score = score;
            best_act = a;
        }
    }
    return best_act;
}

inline BoardState sample_reachable_endgame(uint64_t base_seed, int rem, uint64_t idx) noexcept {
    const int target_turn = kMaxTurns - rem;
    for (uint64_t attempt = 0; attempt < 64; ++attempt) {
        SplitMix64 rng(base_seed ^ (idx * 0x9e3779b97f4a7c15ULL) ^
                       (static_cast<uint64_t>(rem) << 56) ^ (attempt * 0xbf58476d1ce4e5b9ULL));
        BoardState st{};
        bool ok = true;
        for (int t = 0; t < target_turn; ++t) {
            if (t % 3 == 0) {
                st.spawn_items(rng);
            }
            const int a0 = pick_rule_playout_action(st, 0, rng);
            const int a1 = pick_rule_playout_action(st, 1, rng);
            st = step_state(st, a0, a1);
            if (st.is_terminal()) {
                ok = false;
                break;
            }
        }
        if (ok && !st.is_terminal()) {
            // If target_turn % 3 == 0 (e.g. rem == 3 -> turn 57), items spawn at start of turn
            if (target_turn % 3 == 0) {
                st.spawn_items(rng);
            }
            return st;
        }
    }
    // Guaranteed fallback non-terminal endgame at target_turn
    BoardState fallback{};
    fallback.turn = static_cast<uint8_t>(target_turn);
    return fallback;
}

// ============================================================================
// 8. Self-Contained FIPS 180-4 SHA-256 Digest
// ============================================================================

class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_bits_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        size_t i = 0;
        if (buf_len_ > 0) {
            while (i < len && buf_len_ < 64) {
                buf_[buf_len_++] = data[i++];
            }
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (i + 64 <= len) {
            compress(data + i);
            i += 64;
        }
        while (i < len) {
            buf_[buf_len_++] = data[i++];
        }
    }

    void update(const std::string& s) noexcept {
        update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }

    std::string final_hex() noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buf_[buf_len_++] = 0x00u;
            compress(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buf_[buf_len_++] = 0x00u;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<uint8_t>((total_bits_ >> (i * 8)) & 0xFFu);
        }
        compress(buf_);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[i * 8 + j] = kHex[(h_[i] >> (28 - 4 * j)) & 0xFu];
            }
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];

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
    uint64_t total_bits_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
};

// ============================================================================
// 9. JSONL Record Formatter
// ============================================================================

inline std::string format_record_jsonl(uint64_t idx, uint64_t seed, int rem,
                                       const BoardState& st, const MatrixSolution& sol,
                                       uint64_t nodes) {
    char buf[1024];
    int n = std::snprintf(
        buf, sizeof(buf),
        "{\"idx\":%llu,\"seed\":%llu,\"rem\":%d,\"turn\":%u,\"spawn_mode\":\"fixed_endgame\","
        "\"state\":{\"own0\":\"0x%013llx\",\"own1\":\"0x%013llx\","
        "\"trap0\":\"0x%013llx\",\"trap1\":\"0x%013llx\","
        "\"orb\":\"0x%013llx\",\"ovl\":\"0x%013llx\","
        "\"pos\":[%u,%u],\"energy\":[%d,%d],\"stunned\":[%u,%u]},"
        "\"value\":%.10f,\"nash_gap\":%.3e,\"solver\":\"%s\",\"nodes\":%llu,\"p0_policy\":[",
        static_cast<unsigned long long>(idx),
        static_cast<unsigned long long>(seed),
        rem,
        static_cast<unsigned>(st.turn),
        static_cast<unsigned long long>(st.own[0] & kBoardMask),
        static_cast<unsigned long long>(st.own[1] & kBoardMask),
        static_cast<unsigned long long>(st.trap[0] & kBoardMask),
        static_cast<unsigned long long>(st.trap[1] & kBoardMask),
        static_cast<unsigned long long>(st.orb & kBoardMask),
        static_cast<unsigned long long>(st.ovl & kBoardMask),
        static_cast<unsigned>(st.pos[0]),
        static_cast<unsigned>(st.pos[1]),
        static_cast<int>(st.energy[0]),
        static_cast<int>(st.energy[1]),
        static_cast<unsigned>(st.stunned[0]),
        static_cast<unsigned>(st.stunned[1]),
        sol.value,
        sol.nash_gap,
        solver_path_name(sol.path),
        static_cast<unsigned long long>(nodes));

    std::string line(buf, static_cast<size_t>(std::max(0, n)));
    char pbuf[32];
    for (int i = 0; i < kNumActions; ++i) {
        if (i > 0) line.push_back(',');
        int pn = std::snprintf(pbuf, sizeof(pbuf), "%.8f", sol.p0[i]);
        line.append(pbuf, static_cast<size_t>(pn));
    }
    line += "],\"p1_policy\":[";
    for (int i = 0; i < kNumActions; ++i) {
        if (i > 0) line.push_back(',');
        int pn = std::snprintf(pbuf, sizeof(pbuf), "%.8f", sol.p1[i]);
        line.append(pbuf, static_cast<size_t>(pn));
    }
    line += "]}\n";
    return line;
}

} // namespace pulsegrid

// ============================================================================
// 10. CLI Entrypoint & Multi-Threaded Batch Driver
// ============================================================================

struct CliConfig {
    int rem = 3;
    uint64_t samples = 1000;
    uint64_t seed = 20261205ULL;
    std::string out_path = "endgame_rem2.jsonl";
    int threads = 0;
};

static void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " --rem <1..4> --samples <N> --seed <S> --out <file.jsonl> [--threads <T>]\n";
}

static bool parse_cli(int argc, char** argv, CliConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--rem") {
            const char* v = need_val("--rem");
            if (!v) return false;
            cfg.rem = std::atoi(v);
        } else if (arg == "--samples" || arg == "--games") {
            const char* v = need_val("--samples");
            if (!v) return false;
            cfg.samples = std::strtoull(v, nullptr, 10);
        } else if (arg == "--seed") {
            const char* v = need_val("--seed");
            if (!v) return false;
            cfg.seed = std::strtoull(v, nullptr, 10);
        } else if (arg == "--out") {
            const char* v = need_val("--out");
            if (!v) return false;
            cfg.out_path = v;
        } else if (arg == "--threads") {
            const char* v = need_val("--threads");
            if (!v) return false;
            cfg.threads = std::atoi(v);
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            return false;
        }
    }
    if (cfg.rem < 1 || cfg.rem > 4) {
        std::cerr << "Error: --rem must be in [1, 4], got " << cfg.rem << "\n";
        return false;
    }
    if (cfg.samples == 0) {
        std::cerr << "Error: --samples must be > 0\n";
        return false;
    }
    if (cfg.threads <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        cfg.threads = (hc > 0) ? static_cast<int>(hc) : 1;
    }
    return true;
}

int main(int argc, char** argv) {
    using namespace pulsegrid;

    CliConfig cfg;
    if (!parse_cli(argc, argv, cfg)) {
        print_usage(argv[0]);
        return 2;
    }

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<std::string> lines(cfg.samples);
    std::atomic<uint64_t> next_idx{0};
    std::atomic<uint64_t> total_nodes{0};
    std::atomic<uint64_t> simplex_hits{0};
    std::atomic<double> max_gap{0.0};

    const int n_threads = static_cast<int>(std::min<uint64_t>(
        static_cast<uint64_t>(cfg.threads), cfg.samples));
    const size_t tt_size = (cfg.rem >= 4) ? (1u << 19) : (1u << 16);

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_threads));

    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tt_size]() {
            EndgameSolver solver(tt_size);
            uint64_t local_nodes = 0;
            uint64_t local_simplex = 0;
            double local_max_gap = 0.0;

            while (true) {
                const uint64_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= cfg.samples) break;

                const BoardState st = sample_reachable_endgame(cfg.seed, cfg.rem, idx);
                const MatrixSolution sol = solver.solve_root(st, cfg.rem);
                lines[idx] = format_record_jsonl(idx, cfg.seed, cfg.rem, st, sol, solver.nodes);

                local_nodes += solver.nodes;
                if (sol.path == SolverPath::SimplexLP) ++local_simplex;
                if (sol.nash_gap > local_max_gap) local_max_gap = sol.nash_gap;
            }

            total_nodes.fetch_add(local_nodes, std::memory_order_relaxed);
            simplex_hits.fetch_add(local_simplex, std::memory_order_relaxed);
            double prev = max_gap.load(std::memory_order_relaxed);
            while (local_max_gap > prev &&
                   !max_gap.compare_exchange_weak(prev, local_max_gap, std::memory_order_relaxed)) {}
        });
    }

    for (auto& th : workers) th.join();

    // Ensure parent directory exists
    const std::filesystem::path out_p(cfg.out_path);
    if (out_p.has_parent_path()) {
        std::filesystem::create_directories(out_p.parent_path());
    }

    // Write JSONL deterministically in sample order while streaming SHA-256
    std::ofstream ofs(cfg.out_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        std::cerr << "Error: cannot open output file: " << cfg.out_path << "\n";
        return 1;
    }

    Sha256 sha;
    for (uint64_t i = 0; i < cfg.samples; ++i) {
        ofs.write(lines[i].data(), static_cast<std::streamsize>(lines[i].size()));
        sha.update(lines[i]);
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

    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    const double sps = (elapsed > 0.0) ? (static_cast<double>(cfg.samples) / elapsed) : 0.0;

    std::cout << "{\"rem\":" << cfg.rem
              << ",\"samples\":" << cfg.samples
              << ",\"seed\":" << cfg.seed
              << ",\"threads\":" << n_threads
              << ",\"elapsed_sec\":" << std::fixed << std::setprecision(4) << elapsed
              << ",\"samples_per_sec\":" << std::setprecision(2) << sps
              << ",\"total_nodes\":" << total_nodes.load()
              << ",\"simplex_lp_roots\":" << simplex_hits.load()
              << ",\"max_nash_gap\":" << std::scientific << std::setprecision(3) << max_gap.load()
              << ",\"out\":\"" << cfg.out_path << "\""
              << ",\"sha256\":\"" << digest << "\"}\n";
    return 0;
}
