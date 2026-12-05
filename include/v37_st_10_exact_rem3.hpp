#pragma once
// V3.7 Super-Teacher Core — Part 10: Exact Rem1/Rem2/Rem3/Rem4 Endgame Solver & Anchor
namespace v37_st {
__attribute__((always_inline)) inline int conservative_max_dashes(const State& st, int p, int eff_rem) {
    if (eff_rem <= 0) return 0;
    int max_e = st.energy[p];
    if (st.orb_mask) max_e += 4 * fast_popcnt(st.orb_mask);
    if (st.ovl_mask) max_e += 10 * fast_popcnt(st.ovl_mask);
    int d_cap = (max_e + 2 * eff_rem) / 5;
    if (d_cap < 0) d_cap = 0;
    if (d_cap > eff_rem) d_cap = eff_rem;
    return std::min(7, d_cap);
}

// Returns +1 if P0 guaranteed win (1.0), -1 if P1 guaranteed win (0.0), 0 if undecided.
__attribute__((always_inline)) inline int admissible_cutoff(const State& st, int rem) {
    const int c0 = fast_popcnt(st.own[0]);
    const int c1 = fast_popcnt(st.own[1]);
    const int cdiff = c0 - c1;
    const uint64_t empty = (~(st.own[0] | st.own[1])) & BOARD_MASK;

    if (cdiff > 0 && st.stunned[0] == 0) {
        const int eff1 = std::max(0, rem - static_cast<int>(st.stunned[1]));
        const int md1 = conservative_max_dashes(st, 1, eff1);
        const uint64_t r1 = REACH_LUT[st.pos[1]][eff1][md1] & ~(1ULL << st.pos[0]);
        const int cap1 = eff1 + md1;
        const int steal1 = std::min(cap1, fast_popcnt(r1 & st.own[0]));
        const int emp1 = std::min(cap1 - steal1, fast_popcnt(r1 & empty));
        if (cdiff - (2 * steal1 + emp1) > 0) return +1;
    }
    if (cdiff < 0 && st.stunned[1] == 0) {
        const int eff0 = std::max(0, rem - static_cast<int>(st.stunned[0]));
        const int md0 = conservative_max_dashes(st, 0, eff0);
        const uint64_t r0 = REACH_LUT[st.pos[0]][eff0][md0] & ~(1ULL << st.pos[1]);
        const int cap0 = eff0 + md0;
        const int steal0 = std::min(cap0, fast_popcnt(r0 & st.own[1]));
        const int emp0 = std::min(cap0 - steal0, fast_popcnt(r0 & empty));
        if (cdiff + (2 * steal0 + emp0) < 0) return -1;
    }
    return 0;
}

// R12 SearchPlus Proposal #1: Pure, non-recursive, zero-global, Z2-symmetric 1-ply leaf solver (cached in EVAL_TT)
inline float solve_rem1_leaf(const State& st) {
    if (__builtin_expect(st.terminal != 0, 0)) {
        return (st.terminal == 1) ? 1.0f : ((st.terminal == 2) ? 0.5f : 0.0f);
    }
    const int cut = admissible_cutoff(st, 1);
    if (cut != 0) return (cut > 0) ? 1.0f : 0.0f;

    int8_t a0[10], a1[10];
    const int n0 = gen_actions_i8(st, 0, a0);
    const int n1 = gen_actions_i8(st, 1, a1);

    const bool fast_ok = ((st.trap[0] | st.trap[1]) == 0);
    struct PreAct {
        uint64_t pm;
        int8_t dest;
        int8_t res;
        int16_t e_after;
        uint8_t paints;
    };
    PreAct pa0[10], pa1[10];
    const int sp0 = st.pos[0], sp1 = st.pos[1];
    if (fast_ok) {
        for (int i = 0; i < n0; ++i) {
            int ea = st.stunned[0] ? ACT_STUN : static_cast<int>(a0[i]);
            if (static_cast<unsigned>(ea - ACT_DASH_U) < 4U && st.energy[0] < 3) ea -= 4;
            const ActEffect ef = ACT_LUT[sp0][ea];
            const uint64_t pm = ACT_PM_MASK[sp0][ea];
            int e = st.energy[0] + BASE_ENERGY_DELTA[ea];
            if (a0[i] == ACT_TRAP && !st.stunned[0] && e >= 2) e -= 2;
            const uint8_t paints = ((ef.res == 1 || ef.res == 2) && !(ef.plen == 1 && ef.s1 == sp0)) ? 1 : 0;
            if (paints) {
                if (st.orb_mask & pm) e += 4 * fast_popcnt(st.orb_mask & pm);
                if (st.ovl_mask & pm) e += 10 * fast_popcnt(st.ovl_mask & pm);
            }
            pa0[i] = {pm, ef.s2, static_cast<int8_t>(ef.res), static_cast<int16_t>(e), paints};
        }
        for (int j = 0; j < n1; ++j) {
            int ea = st.stunned[1] ? ACT_STUN : static_cast<int>(a1[j]);
            if (static_cast<unsigned>(ea - ACT_DASH_U) < 4U && st.energy[1] < 3) ea -= 4;
            const ActEffect ef = ACT_LUT[sp1][ea];
            const uint64_t pm = ACT_PM_MASK[sp1][ea];
            int e = st.energy[1] + BASE_ENERGY_DELTA[ea];
            if (a1[j] == ACT_TRAP && !st.stunned[1] && e >= 2) e -= 2;
            const uint8_t paints = ((ef.res == 1 || ef.res == 2) && !(ef.plen == 1 && ef.s1 == sp1)) ? 1 : 0;
            if (paints) {
                if (st.orb_mask & pm) e += 4 * fast_popcnt(st.orb_mask & pm);
                if (st.ovl_mask & pm) e += 10 * fast_popcnt(st.ovl_mask & pm);
            }
            pa1[j] = {pm, ef.s2, static_cast<int8_t>(ef.res), static_cast<int16_t>(e), paints};
        }
    }

    float M[10][10] = {{0}};
    float maxmin = -1.0f;
    for (int i = 0; i < n0; ++i) {
        float rmin = 2.0f;
        for (int j = 0; j < n1; ++j) {
            float v;
            if (fast_ok && !(pa0[i].pm & pa1[j].pm) && pa0[i].dest != pa1[j].dest
                && pa0[i].dest != sp1 && pa1[j].dest != sp0
                && pa0[i].res != 2 && pa1[j].res != 2) {
                uint64_t own0 = st.own[0], own1 = st.own[1];
                if (pa0[i].paints) { own0 |= pa0[i].pm; own1 &= ~pa0[i].pm; }
                if (pa1[j].paints) { own1 |= pa1[j].pm; own0 &= ~pa1[j].pm; }
                const int e0 = pa0[i].e_after, e1 = pa1[j].e_after;
                if (e0 <= 0 && e1 <= 0) v = 0.5f;
                else if (e0 <= 0) v = 0.0f;
                else if (e1 <= 0) v = 1.0f;
                else {
                    const int c0 = fast_popcnt(own0), c1 = fast_popcnt(own1);
                    if (c0 > c1) v = 1.0f;
                    else if (c1 > c0) v = 0.0f;
                    else if (e0 > e1) v = 1.0f;
                    else if (e1 > e0) v = 0.0f;
                    else v = 0.5f;
                }
            } else {
                State nxt = st;
                step_state(nxt, a0[i], a1[j]);
                v = (nxt.terminal == 1) ? 1.0f : ((nxt.terminal == 2) ? 0.5f : 0.0f);
            }
            M[i][j] = v;
            if (v < rmin) rmin = v;
        }
        if (rmin > maxmin) maxmin = rmin;
        if (maxmin >= 1.0f - 1e-6f) return 1.0f;
    }
    float minmax = 2.0f;
    for (int j = 0; j < n1; ++j) {
        float cmax = -1.0f;
        for (int i = 0; i < n0; ++i) if (M[i][j] > cmax) cmax = M[i][j];
        if (cmax < minmax) minmax = cmax;
    }
    if (maxmin >= minmax - 1e-6f) return maxmin;
    float p0[10], p1[10];
    const float v0 = fast_solve_matrix(n0, n1, M, p0, p1, false);
    float Mt[10][10] = {{0}};
    for (int i = 0; i < n0; ++i)
        for (int j = 0; j < n1; ++j)
            Mt[j][i] = 1.0f - M[i][j];
    const float v1 = fast_solve_matrix(n1, n0, Mt, p1, p0, false);
    return 0.5f * (v0 + (1.0f - v1));
}

struct FastRem4Solver {
    using Clock = std::chrono::steady_clock;
    uint16_t cur_gen = 1;
    uint64_t node_cnt = 0;
    uint64_t node_limit = 0;
    uint64_t cutoff_hits = 0;
    Clock::time_point deadline{};
    bool aborted = false;

    void new_search(uint64_t max_nodes, Clock::time_point dl) {
        cur_gen++;
        if (cur_gen == 0) {
            std::memset(tls_caches().fast_tt, 0, sizeof(tls_caches().fast_tt));
            cur_gen = 1;
        }
        node_cnt = 0;
        node_limit = max_nodes;
        deadline = dl;
        aborted = false;
    }

    __attribute__((always_inline)) inline bool check_abort() {
        ++node_cnt;
        if (node_limit > 0 && node_cnt >= node_limit) { aborted = true; return true; }
        if ((node_cnt & 63ULL) == 0ULL) {
            if (Clock::now() >= deadline) { aborted = true; return true; }
        }
        return false;
    }

    float solve_rem1(const State& st) {
        if (st.terminal != 0) {
            return (st.terminal == 1) ? 1.0f : ((st.terminal == 2) ? 0.5f : 0.0f);
        }
        const int cut = admissible_cutoff(st, 1);
        if (cut != 0) {
            cutoff_hits++;
            tls_caches().stats.eg_cutoffs++;
            return (cut > 0) ? 1.0f : 0.0f;
        }
        if (check_abort()) return 0.5f;

        const uint64_t key = hash_state(st);
        FastTTEntry& tte = tls_caches().fast_tt[key & FAST_TT_MASK];
        if (tte.gen == cur_gen && tte.key == key && tte.rem == 1) {
            return tte.lb;
        }

        int8_t a0[10], a1[10];
        const int n0 = gen_actions_i8(st, 0, a0);
        const int n1 = gen_actions_i8(st, 1, a1);

        const bool fast_ok = ((st.trap[0] | st.trap[1]) == 0);
        struct PreAct {
            uint64_t pm;
            int8_t dest;
            int8_t res;
            int16_t e_after;
            uint8_t paints;
        };
        PreAct pa0[10], pa1[10];
        const int sp0 = st.pos[0], sp1 = st.pos[1];
        if (fast_ok) {
            for (int i = 0; i < n0; ++i) {
                int ea = st.stunned[0] ? ACT_STUN : static_cast<int>(a0[i]);
                if (static_cast<unsigned>(ea - ACT_DASH_U) < 4U && st.energy[0] < 3) ea -= 4;
                const ActEffect ef = ACT_LUT[sp0][ea];
                const uint64_t pm = ACT_PM_MASK[sp0][ea];
                int e = st.energy[0] + BASE_ENERGY_DELTA[ea];
                if (a0[i] == ACT_TRAP && !st.stunned[0] && e >= 2) e -= 2;
                const uint8_t paints = ((ef.res == 1 || ef.res == 2) && !(ef.plen == 1 && ef.s1 == sp0)) ? 1 : 0;
                if (paints) {
                    if (st.orb_mask & pm) e += 4 * fast_popcnt(st.orb_mask & pm);
                    if (st.ovl_mask & pm) e += 10 * fast_popcnt(st.ovl_mask & pm);
                }
                pa0[i] = {pm, ef.s2, static_cast<int8_t>(ef.res), static_cast<int16_t>(e), paints};
            }
            for (int j = 0; j < n1; ++j) {
                int ea = st.stunned[1] ? ACT_STUN : static_cast<int>(a1[j]);
                if (static_cast<unsigned>(ea - ACT_DASH_U) < 4U && st.energy[1] < 3) ea -= 4;
                const ActEffect ef = ACT_LUT[sp1][ea];
                const uint64_t pm = ACT_PM_MASK[sp1][ea];
                int e = st.energy[1] + BASE_ENERGY_DELTA[ea];
                if (a1[j] == ACT_TRAP && !st.stunned[1] && e >= 2) e -= 2;
                const uint8_t paints = ((ef.res == 1 || ef.res == 2) && !(ef.plen == 1 && ef.s1 == sp1)) ? 1 : 0;
                if (paints) {
                    if (st.orb_mask & pm) e += 4 * fast_popcnt(st.orb_mask & pm);
                    if (st.ovl_mask & pm) e += 10 * fast_popcnt(st.ovl_mask & pm);
                }
                pa1[j] = {pm, ef.s2, static_cast<int8_t>(ef.res), static_cast<int16_t>(e), paints};
            }
        }

        float M[10][10] = {{0}};
        float maxmin = -1.0f;
        for (int i = 0; i < n0; ++i) {
            float rmin = 2.0f;
            for (int j = 0; j < n1; ++j) {
                float v;
                if (fast_ok && !(pa0[i].pm & pa1[j].pm) && pa0[i].dest != pa1[j].dest
                    && pa0[i].dest != sp1 && pa1[j].dest != sp0
                    && pa0[i].res != 2 && pa1[j].res != 2) {
                    uint64_t own0 = st.own[0], own1 = st.own[1];
                    if (pa0[i].paints) { own0 |= pa0[i].pm; own1 &= ~pa0[i].pm; }
                    if (pa1[j].paints) { own1 |= pa1[j].pm; own0 &= ~pa1[j].pm; }
                    const int e0 = pa0[i].e_after, e1 = pa1[j].e_after;
                    if (e0 <= 0 && e1 <= 0) v = 0.5f;
                    else if (e0 <= 0) v = 0.0f;
                    else if (e1 <= 0) v = 1.0f;
                    else {
                        const int c0 = fast_popcnt(own0), c1 = fast_popcnt(own1);
                        if (c0 > c1) v = 1.0f;
                        else if (c1 > c0) v = 0.0f;
                        else if (e0 > e1) v = 1.0f;
                        else if (e1 > e0) v = 0.0f;
                        else v = 0.5f;
                    }
                } else {
                    State nxt = st;
                    step_state(nxt, a0[i], a1[j]);
                    v = (nxt.terminal == 1) ? 1.0f : ((nxt.terminal == 2) ? 0.5f : 0.0f);
                }
                M[i][j] = v;
                if (v < rmin) rmin = v;
            }
            if (rmin > maxmin) maxmin = rmin;
            if (maxmin >= 1.0f - 1e-6f) {
                tte.key = key; tte.lb = 1.0f; tte.ub = 1.0f;
                tte.gen = cur_gen; tte.rem = 1; tte.best_a = static_cast<uint8_t>(a0[i]); tte.best_b = 255;
                return 1.0f;
            }
        }
        float minmax = 2.0f;
        for (int j = 0; j < n1; ++j) {
            float cmax = -1.0f;
            for (int i = 0; i < n0; ++i) if (M[i][j] > cmax) cmax = M[i][j];
            if (cmax < minmax) minmax = cmax;
        }
        float v;
        if (maxmin >= minmax - 1e-6f) {
            v = maxmin;
        } else {
            float p0[10], p1[10];
            v = fast_solve_matrix(n0, n1, M, p0, p1, false);
        }
        tte.key = key; tte.lb = v; tte.ub = v;
        tte.gen = cur_gen; tte.rem = 1; tte.best_a = 255; tte.best_b = 255;
        return v;
    }

    // Exact recursive solver for rem >= 2 (O(1) Admissible Cutoff + Alpha-Beta Saddle + Exact Full Matrix)
    float solve_rec(const State& st, int rem, float alpha, float beta) {
        if (st.terminal != 0) {
            return (st.terminal == 1) ? 1.0f : ((st.terminal == 2) ? 0.5f : 0.0f);
        }
        if (rem == 1) return solve_rem1(st);

        const int cut = admissible_cutoff(st, rem);
        if (cut != 0) {
            cutoff_hits++;
            tls_caches().stats.eg_cutoffs++;
            return (cut > 0) ? 1.0f : 0.0f;
        }
        if (check_abort()) return 0.5f;

        const uint64_t key = hash_state(st);
        FastTTEntry& tte = tls_caches().fast_tt[key & FAST_TT_MASK];
        int tt_ba = -1, tt_bb = -1;
        if (tte.gen == cur_gen && tte.key == key && tte.rem == rem) {
            if (tte.lb >= tte.ub - 1e-6f) return tte.lb;
            if (tte.lb >= beta - 1e-6f) return tte.lb;
            if (tte.ub <= alpha + 1e-6f) return tte.ub;
            if (tte.lb > alpha) alpha = tte.lb;
            if (tte.ub < beta) beta = tte.ub;
            if (tte.best_a <= 10) tt_ba = tte.best_a;
            if (tte.best_b <= 10) tt_bb = tte.best_b;
        }

        int8_t a0[10], a1[10];
        const int n0 = gen_actions_i8(st, 0, a0);
        const int n1 = gen_actions_i8(st, 1, a1);
        order_eg_actions(st, 0, a0, n0, tt_ba);
        order_eg_actions(st, 1, a1, n1, tt_bb);

        float M[10][10] = {{0}};
        uint8_t done[10][10] = {{0}};

        auto get_cell = [&](int i, int j, float ca, float cb) -> float {
            if (done[i][j]) return M[i][j];
            State nxt = st;
            step_state(nxt, a0[i], a1[j]);
            const float v = (rem == 2) ? solve_rem1(nxt) : solve_rec(nxt, rem - 1, ca, cb);
            if (!aborted && ((rem == 2) || (ca <= 0.0f && cb >= 1.0f) || (v > ca + 1e-6f && v < cb - 1e-6f))) {
                M[i][j] = v;
                done[i][j] = 1;
            }
            return v;
        };

        float lb = 0.0f;
        int best_a = 0;
        for (int i = 0; i < n0; ++i) {
            float rmin = 1.0f;
            for (int j = 0; j < n1; ++j) {
                const float v = get_cell(i, j, lb, rmin);
                if (aborted) return 0.5f;
                if (v < rmin) rmin = v;
                if (rmin <= lb + 1e-6f) break;
            }
            if (rmin > lb) {
                lb = rmin; best_a = i;
                if (lb >= beta - 1e-6f) {
                    if (!(tte.gen == cur_gen && tte.key == key && tte.rem == rem)) {
                        tte.key = key; tte.lb = lb; tte.ub = 1.0f;
                        tte.gen = cur_gen; tte.rem = static_cast<uint8_t>(rem);
                        tte.best_a = static_cast<uint8_t>(a0[best_a]); tte.best_b = 255;
                    } else if (lb > tte.lb) {
                        tte.lb = lb; tte.best_a = static_cast<uint8_t>(a0[best_a]);
                    }
                    return lb;
                }
            }
        }

        float ub = 1.0f;
        int best_b = 0;
        for (int j = 0; j < n1; ++j) {
            float cmax = 0.0f;
            for (int i = 0; i < n0; ++i) {
                const float v = get_cell(i, j, cmax, ub);
                if (aborted) return 0.5f;
                if (v > cmax) cmax = v;
                if (cmax >= ub - 1e-6f) break;
            }
            if (cmax < ub) {
                ub = cmax; best_b = j;
                if (ub <= lb + 1e-6f) {
                    tte.key = key; tte.lb = lb; tte.ub = lb;
                    tte.gen = cur_gen; tte.rem = static_cast<uint8_t>(rem);
                    tte.best_a = static_cast<uint8_t>(a0[best_a]);
                    tte.best_b = static_cast<uint8_t>(a1[best_b]);
                    return lb;
                }
                if (ub <= alpha + 1e-6f) {
                    if (!(tte.gen == cur_gen && tte.key == key && tte.rem == rem)) {
                        tte.key = key; tte.lb = lb; tte.ub = ub;
                        tte.gen = cur_gen; tte.rem = static_cast<uint8_t>(rem);
                        tte.best_a = static_cast<uint8_t>(a0[best_a]);
                        tte.best_b = static_cast<uint8_t>(a1[best_b]);
                    } else {
                        if (lb > tte.lb) { tte.lb = lb; tte.best_a = static_cast<uint8_t>(a0[best_a]); }
                        if (ub < tte.ub) { tte.ub = ub; tte.best_b = static_cast<uint8_t>(a1[best_b]); }
                    }
                    return ub;
                }
            }
        }

        // Exact full matrix completion (NO approximate Double-Oracle!)
        for (int i = 0; i < n0; ++i) {
            for (int j = 0; j < n1; ++j) {
                if (!done[i][j]) {
                    get_cell(i, j, 0.0f, 1.0f);
                    if (aborted) return 0.5f;
                }
            }
        }
        float p0[10], p1[10];
        const float v = fast_solve_matrix(n0, n1, M, p0, p1, false);
        tte.key = key; tte.lb = v; tte.ub = v;
        tte.gen = cur_gen; tte.rem = static_cast<uint8_t>(rem);
        tte.best_a = static_cast<uint8_t>(a0[best_a]);
        tte.best_b = static_cast<uint8_t>(a1[best_b]);
        return v;
    }

    static inline int sample_exact_nash(const float pi0[10], const int8_t a0[10], int n0, Rng& rng) {
        int argmax_i = 0;
        for (int i = 1; i < n0; ++i) if (pi0[i] > pi0[argmax_i]) argmax_i = i;
        float wsum = 0.0f;
        float w[10];
        for (int i = 0; i < n0; ++i) {
            w[i] = (pi0[i] > 1e-4f) ? pi0[i] : 0.0f;
            wsum += w[i];
        }
        if (wsum <= 1e-6f) return a0[argmax_i];
        const double r = rng.next_double() * static_cast<double>(wsum);
        double acc = 0.0;
        int chosen = argmax_i;
        for (int i = 0; i < n0; ++i) {
            if (w[i] <= 0.0f) continue;
            chosen = i;
            acc += static_cast<double>(w[i]);
            if (r <= acc) break;
        }
        return a0[chosen];
    }

    bool solve_root(
        const State& root, int rem, Clock::time_point dl,
        uint64_t max_nodes, Rng& rng, int& best_act_out
    ) {
        tls_caches().stats.eg_triggers++;
        new_search(max_nodes, dl);

        int8_t a0_orig[10], a1_orig[10];
        const int n0 = gen_actions_i8(root, 0, a0_orig);
        const int n1 = gen_actions_i8(root, 1, a1_orig);
        if (n0 == 1) {
            best_act_out = a0_orig[0];
            tls_caches().stats.eg_solved++;
            tls_caches().stats.eg_saddles++;
            return true;
        }

        // O(1) root admissible cutoff: if P0 is guaranteed win by SHIELD fortress, play SHIELD immediately!
        const int root_cut = admissible_cutoff(root, rem);
        if (root_cut > 0) {
            cutoff_hits++;
            tls_caches().stats.eg_cutoffs++;
            tls_caches().stats.eg_solved++;
            tls_caches().stats.eg_saddles++;
            best_act_out = ACT_SHIELD;
            return true;
        }
        if (root_cut < 0 && rem >= 2) {
            cutoff_hits++;
            tls_caches().stats.eg_cutoffs++;
            return false; // swindle fallback to MCTS
        }

        float pr0[10], pr1[10];
        compute_priors(root, 0, a0_orig, n0, pr0);
        compute_priors(root, 1, a1_orig, n1, pr1);

        auto score_move = [&](int p, int8_t act, float prior) -> float {
            float s = prior;
            if (act >= ACT_DASH_U && act <= ACT_DASH_R) {
                const uint64_t pm = ACT_PM_MASK[root.pos[p]][act];
                if (pm & (1ULL << root.pos[1 - p])) s += 0.35f;
                if (fast_popcnt(pm & root.own[1 - p]) >= 2) s += 0.10f;
            }
            return s;
        };

        int ord0[10], ord1[10];
        float sc0[10], sc1[10];
        for (int i = 0; i < n0; ++i) { ord0[i] = i; sc0[i] = score_move(0, a0_orig[i], pr0[i]); }
        for (int j = 0; j < n1; ++j) { ord1[j] = j; sc1[j] = score_move(1, a1_orig[j], pr1[j]); }
        for (int i = 1; i < n0; ++i) { int k = ord0[i]; float sk = sc0[k]; int j = i - 1; while (j >= 0 && sc0[ord0[j]] < sk) { ord0[j + 1] = ord0[j]; --j; } ord0[j + 1] = k; }
        for (int i = 1; i < n1; ++i) { int k = ord1[i]; float sk = sc1[k]; int j = i - 1; while (j >= 0 && sc1[ord1[j]] < sk) { ord1[j + 1] = ord1[j]; --j; } ord1[j + 1] = k; }

        float M[10][10] = {{0}};
        uint8_t done[10][10] = {{0}};
        const bool swindle_on_loss = (rem >= 2);

        auto eval_ij = [&](int ci, int cj, float alpha, float beta) -> float {
            if (done[ci][cj]) return M[ci][cj];
            State nxt = root;
            step_state(nxt, a0_orig[ord0[ci]], a1_orig[ord1[cj]]);
            float v;
            if (rem == 1) {
                v = (nxt.terminal == 1) ? 1.0f : ((nxt.terminal == 2) ? 0.5f : 0.0f);
                M[ci][cj] = v;
                done[ci][cj] = 1;
                return v;
            } else if (rem == 2) {
                v = solve_rem1(nxt);
                if (!aborted) {
                    M[ci][cj] = v;
                    done[ci][cj] = 1;
                }
                return v;
            } else {
                v = solve_rec(nxt, rem - 1, alpha, beta);
                if (!aborted && ((alpha <= 0.0f && beta >= 1.0f) || (v > alpha + 1e-6f && v < beta - 1e-6f))) {
                    M[ci][cj] = v;
                    done[ci][cj] = 1;
                }
                return v;
            }
        };

        if (rem >= 2) {
            float lb = 0.0f;
            int best_ci = 0;
            for (int ci = 0; ci < n0; ++ci) {
                float rmin = 1.0f;
                for (int cj = 0; cj < n1; ++cj) {
                    const float v = eval_ij(ci, cj, lb, rmin);
                    if (aborted) {
                        tls_caches().stats.eg_nodes += node_cnt;
                        tls_caches().stats.eg_aborted++;
                        return false;
                    }
                    if (v < rmin) rmin = v;
                    if (rmin <= lb + 1e-6f) break;
                }
                if (rmin > lb) {
                    lb = rmin;
                    best_ci = ci;
                    if (lb >= 1.0f - 1e-6f) {
                        best_act_out = a0_orig[ord0[best_ci]];
                        tls_caches().stats.eg_nodes += node_cnt;
                        tls_caches().stats.eg_solved++;
                        tls_caches().stats.eg_saddles++;
                        return true;
                    }
                }
            }

            float ub = 1.0f;
            for (int cj = 0; cj < n1; ++cj) {
                float cmax = 0.0f;
                for (int ci = 0; ci < n0; ++ci) {
                    const float v = eval_ij(ci, cj, cmax, ub);
                    if (aborted) {
                        tls_caches().stats.eg_nodes += node_cnt;
                        tls_caches().stats.eg_aborted++;
                        return false;
                    }
                    if (v > cmax) cmax = v;
                    if (cmax >= ub - 1e-6f) break;
                }
                if (cmax < ub) {
                    ub = cmax;
                    if (ub <= 0.01f && swindle_on_loss) {
                        tls_caches().stats.eg_nodes += node_cnt;
                        return false;
                    }
                    if (ub <= lb + 1e-6f) {
                        best_act_out = a0_orig[ord0[best_ci]];
                        tls_caches().stats.eg_nodes += node_cnt;
                        tls_caches().stats.eg_solved++;
                        tls_caches().stats.eg_saddles++;
                        return true;
                    }
                }
            }
        }

        for (int ci = 0; ci < n0; ++ci) {
            for (int cj = 0; cj < n1; ++cj) {
                eval_ij(ci, cj, 0.0f, 1.0f);
                if (aborted) {
                    tls_caches().stats.eg_nodes += node_cnt;
                    tls_caches().stats.eg_aborted++;
                    return false;
                }
            }
        }

        tls_caches().stats.eg_nodes += node_cnt;

        float maxmin = -1e9f, minmax = 1e9f;
        for (int ci = 0; ci < n0; ++ci) {
            float rmin = M[ci][0];
            for (int cj = 1; cj < n1; ++cj) if (M[ci][cj] < rmin) rmin = M[ci][cj];
            if (rmin > maxmin) maxmin = rmin;
        }
        for (int cj = 0; cj < n1; ++cj) {
            float cmax = M[0][cj];
            for (int ci = 1; ci < n0; ++ci) if (M[ci][cj] > cmax) cmax = M[ci][cj];
            if (cmax < minmax) minmax = cmax;
        }

        if (minmax <= 0.01f && swindle_on_loss) return false;

        if (maxmin >= minmax - 1e-6f) {
            tls_caches().stats.eg_solved++;
            tls_caches().stats.eg_saddles++;
            int best_ci = 0;
            float best_tb = -1e9f;
            for (int ci = 0; ci < n0; ++ci) {
                float rmin = M[ci][0];
                for (int cj = 1; cj < n1; ++cj) if (M[ci][cj] < rmin) rmin = M[ci][cj];
                if (rmin < maxmin - 1e-5f) continue;
                float ev = 0.0f;
                for (int cj = 0; cj < n1; ++cj) ev += pr1[ord1[cj]] * M[ci][cj];
                const float tb = ev + 0.02f * pr0[ord0[ci]];
                if (tb > best_tb) { best_tb = tb; best_ci = ci; }
            }
            best_act_out = a0_orig[ord0[best_ci]];
            return true;
        }

        float p0_sub[10] = {0}, p1_sub[10] = {0};
        const float v_nash = fast_solve_matrix(n0, n1, M, p0_sub, p1_sub, true);
        if (v_nash <= 0.01f && swindle_on_loss) return false;

        float pi0_orig[10] = {0};
        for (int ci = 0; ci < n0; ++ci) pi0_orig[ord0[ci]] = p0_sub[ci];
        tls_caches().stats.eg_solved++;
        best_act_out = sample_exact_nash(pi0_orig, a0_orig, n0, rng);
        return true;
    }
};


struct ExactAnchorSol {
    float value = 0.5f;
    std::array<float, NUM_ACTIONS> p0{};
    std::array<float, NUM_ACTIONS> p1{};
    uint64_t nodes_visited = 0ULL;
    bool solved = false;
};

inline ExactAnchorSol solve_exact_rem3_anchor(FastRem4Solver& solver, const State& st, int rem) {
    ExactAnchorSol out{};
    out.p0.fill(0.0f);
    out.p1.fill(0.0f);
    if (st.terminal != 0 || rem <= 0 || rem > 3) {
        out.value = terminal_value_p0(st);
        out.p0[ACT_SHIELD] = 1.0f;
        out.p1[ACT_SHIELD] = 1.0f;
        out.solved = true;
        return out;
    }

    int8_t a0[10], a1[10];
    const int n0 = gen_actions_i8(st, 0, a0);
    const int n1 = gen_actions_i8(st, 1, a1);

    solver.new_search(2000000ULL, FastRem4Solver::Clock::now() + std::chrono::milliseconds(500));

    float M[10][10];
    for (int i = 0; i < n0; ++i) {
        for (int j = 0; j < n1; ++j) {
            State nxt = st;
            step_state(nxt, a0[i], a1[j]);
            float v = 0.5f;
            if (nxt.terminal != 0 || rem == 1) {
                v = terminal_value_p0(nxt);
            } else if (rem == 2) {
                v = solver.solve_rem1(nxt);
            } else {
                v = solver.solve_rec(nxt, rem - 1, 0.0f, 1.0f);
            }
            M[i][j] = v;
        }
    }

    float pi0[10]{}, pi1[10]{};
    const float v_nash = fast_solve_matrix(n0, n1, M, pi0, pi1, true);
    out.value = std::clamp(v_nash, 0.0f, 1.0f);
    for (int i = 0; i < n0; ++i) {
        const int act = static_cast<int>(a0[i]);
        if (act >= 0 && act < NUM_ACTIONS) out.p0[act] += pi0[i];
    }
    for (int j = 0; j < n1; ++j) {
        const int act = static_cast<int>(a1[j]);
        if (act >= 0 && act < NUM_ACTIONS) out.p1[act] += pi1[j];
    }
    out.nodes_visited = solver.node_cnt + static_cast<uint64_t>(n0 * n1);
    out.solved = !solver.aborted;
    return out;
}

} // namespace v37_st
