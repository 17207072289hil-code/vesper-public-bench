#pragma once
namespace vesper5::nnue {
// =============================================================================
// 8. Incremental Delta-NNUE Resolver (Lazy-XOR + Crossover Gate + Full Fallback)
// =============================================================================
V5G2_ALWAYS_INLINE void refresh_full_slot(const State& s,
                                          const UnifiedWeights& w,
                                          AccSlot& out) noexcept {
    std::memcpy(out.acc0, w.hot.dense.b_sp, sizeof(out.acc0));
    std::memcpy(out.acc1, w.hot.dense.b_sp, sizeof(out.acc1));
    for (int b = 0; b < NUM_BUCKETS; ++b) {
        out.psqt_diff[b] = 0;
    }

    uint64_t bb = s.own[0] & BOARD_MASK;
    while (bb) {
        const int sq = fast_ctz64(bb);
        bb &= bb - 1ULL;
        simd::acc_add_i8_128(out.acc0, w.hot.sp_hot.w[HOT_PLANE_OWN_ME][sq]);
        simd::acc_add_i8_128(out.acc1, w.hot.sp_hot.w[HOT_PLANE_OWN_EN][sq]);
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] + w.hot.psqt.w[b][PSQT_OWN_ME * NUM_CELLS + sq]);
        }
    }

    bb = s.own[1] & BOARD_MASK;
    while (bb) {
        const int sq = fast_ctz64(bb);
        bb &= bb - 1ULL;
        simd::acc_add_i8_128(out.acc0, w.hot.sp_hot.w[HOT_PLANE_OWN_EN][sq]);
        simd::acc_add_i8_128(out.acc1, w.hot.sp_hot.w[HOT_PLANE_OWN_ME][sq]);
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] - w.hot.psqt.w[b][PSQT_OWN_ME * NUM_CELLS + sq]);
        }
    }

    bb = s.trap[0] & BOARD_MASK;
    while (bb) {
        const int sq = fast_ctz64(bb);
        bb &= bb - 1ULL;
        simd::acc_add_i8_128(out.acc0, w.sp_cold.w[COLD_PLANE_TRAP_ME][sq]);
        simd::acc_add_i8_128(out.acc1, w.sp_cold.w[COLD_PLANE_TRAP_EN][sq]);
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] + w.hot.psqt.w[b][PSQT_TRAP_ME * NUM_CELLS + sq]);
        }
    }

    bb = s.trap[1] & BOARD_MASK;
    while (bb) {
        const int sq = fast_ctz64(bb);
        bb &= bb - 1ULL;
        simd::acc_add_i8_128(out.acc0, w.sp_cold.w[COLD_PLANE_TRAP_EN][sq]);
        simd::acc_add_i8_128(out.acc1, w.sp_cold.w[COLD_PLANE_TRAP_ME][sq]);
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] - w.hot.psqt.w[b][PSQT_TRAP_ME * NUM_CELLS + sq]);
        }
    }

    bb = s.orb_mask & BOARD_MASK;
    while (bb) {
        const int sq = fast_ctz64(bb);
        bb &= bb - 1ULL;
        simd::acc_add_neutral_i8_128(out.acc0, out.acc1, w.sp_cold.w[COLD_PLANE_ORB][sq]);
    }

    bb = s.ovl_mask & BOARD_MASK;
    while (bb) {
        const int sq = fast_ctz64(bb);
        bb &= bb - 1ULL;
        simd::acc_add_neutral_i8_128(out.acc0, out.acc1, w.sp_cold.w[COLD_PLANE_OVL][sq]);
    }

    out.own[0]   = s.own[0] & BOARD_MASK;
    out.own[1]   = s.own[1] & BOARD_MASK;
    out.trap[0]  = s.trap[0] & BOARD_MASK;
    out.trap[1]  = s.trap[1] & BOARD_MASK;
    out.orb_mask = s.orb_mask & BOARD_MASK;
    out.ovl_mask = s.ovl_mask & BOARD_MASK;
    out.nid      = -1;
}

V5G2_ALWAYS_INLINE void resolve_acc_slot(const State& s,
                                         const AccSlot* anc,
                                         const UnifiedWeights& w,
                                         AccSlot& out) noexcept {
    if (anc == nullptr) {
        refresh_full_slot(s, w, out);
        return;
    }

    const uint64_t own0  = s.own[0]  & BOARD_MASK;
    const uint64_t own1  = s.own[1]  & BOARD_MASK;
    const uint64_t trap0 = s.trap[0] & BOARD_MASK;
    const uint64_t trap1 = s.trap[1] & BOARD_MASK;
    const uint64_t orb   = s.orb_mask & BOARD_MASK;
    const uint64_t ovl   = s.ovl_mask & BOARD_MASK;

    const uint64_t d_own0  = own0  ^ anc->own[0];
    const uint64_t d_own1  = own1  ^ anc->own[1];
    const uint64_t d_trap0 = trap0 ^ anc->trap[0];
    const uint64_t d_trap1 = trap1 ^ anc->trap[1];
    const uint64_t d_orb   = orb   ^ anc->orb_mask;
    const uint64_t d_ovl   = ovl   ^ anc->ovl_mask;

    const int delta_ops = fast_popcnt(d_own0) + fast_popcnt(d_own1) +
                          fast_popcnt(d_trap0) + fast_popcnt(d_trap1) +
                          fast_popcnt(d_orb) + fast_popcnt(d_ovl);
    const int full_ops  = fast_popcnt(own0) + fast_popcnt(own1) +
                          fast_popcnt(trap0) + fast_popcnt(trap1) +
                          fast_popcnt(orb) + fast_popcnt(ovl);

    if (delta_ops >= full_ops) {
        refresh_full_slot(s, w, out);
        return;
    }

    if (&out != anc) {
        std::memcpy(out.acc0, anc->acc0, sizeof(out.acc0));
        std::memcpy(out.acc1, anc->acc1, sizeof(out.acc1));
        std::memcpy(out.psqt_diff, anc->psqt_diff, sizeof(out.psqt_diff));
    }

    uint64_t add_bb = d_own0 & own0;
    uint64_t sub_bb = d_own0 & anc->own[0];
    while (add_bb) {
        const int sq = fast_ctz64(add_bb);
        add_bb &= add_bb - 1ULL;
        simd::acc_add_i8_128(out.acc0, w.hot.sp_hot.w[HOT_PLANE_OWN_ME][sq]);
        simd::acc_add_i8_128(out.acc1, w.hot.sp_hot.w[HOT_PLANE_OWN_EN][sq]);
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] + w.hot.psqt.w[b][PSQT_OWN_ME * NUM_CELLS + sq]);
        }
    }
    while (sub_bb) {
        const int sq = fast_ctz64(sub_bb);
        sub_bb &= sub_bb - 1ULL;
        simd::acc_sub_i8_128(out.acc0, w.hot.sp_hot.w[HOT_PLANE_OWN_ME][sq]);
        simd::acc_sub_i8_128(out.acc1, w.hot.sp_hot.w[HOT_PLANE_OWN_EN][sq]);
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] - w.hot.psqt.w[b][PSQT_OWN_ME * NUM_CELLS + sq]);
        }
    }

    add_bb = d_own1 & own1;
    sub_bb = d_own1 & anc->own[1];
    while (add_bb) {
        const int sq = fast_ctz64(add_bb);
        add_bb &= add_bb - 1ULL;
        simd::acc_add_i8_128(out.acc0, w.hot.sp_hot.w[HOT_PLANE_OWN_EN][sq]);
        simd::acc_add_i8_128(out.acc1, w.hot.sp_hot.w[HOT_PLANE_OWN_ME][sq]);
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] - w.hot.psqt.w[b][PSQT_OWN_ME * NUM_CELLS + sq]);
        }
    }
    while (sub_bb) {
        const int sq = fast_ctz64(sub_bb);
        sub_bb &= sub_bb - 1ULL;
        simd::acc_sub_i8_128(out.acc0, w.hot.sp_hot.w[HOT_PLANE_OWN_EN][sq]);
        simd::acc_sub_i8_128(out.acc1, w.hot.sp_hot.w[HOT_PLANE_OWN_ME][sq]);
        for (int b = 0; b < NUM_BUCKETS; ++b) {
            out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] + w.hot.psqt.w[b][PSQT_OWN_ME * NUM_CELLS + sq]);
        }
    }

    if (d_trap0) {
        add_bb = d_trap0 & trap0;
        sub_bb = d_trap0 & anc->trap[0];
        while (add_bb) {
            const int sq = fast_ctz64(add_bb);
            add_bb &= add_bb - 1ULL;
            simd::acc_add_i8_128(out.acc0, w.sp_cold.w[COLD_PLANE_TRAP_ME][sq]);
            simd::acc_add_i8_128(out.acc1, w.sp_cold.w[COLD_PLANE_TRAP_EN][sq]);
            for (int b = 0; b < NUM_BUCKETS; ++b) {
                out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] + w.hot.psqt.w[b][PSQT_TRAP_ME * NUM_CELLS + sq]);
            }
        }
        while (sub_bb) {
            const int sq = fast_ctz64(sub_bb);
            sub_bb &= sub_bb - 1ULL;
            simd::acc_sub_i8_128(out.acc0, w.sp_cold.w[COLD_PLANE_TRAP_ME][sq]);
            simd::acc_sub_i8_128(out.acc1, w.sp_cold.w[COLD_PLANE_TRAP_EN][sq]);
            for (int b = 0; b < NUM_BUCKETS; ++b) {
                out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] - w.hot.psqt.w[b][PSQT_TRAP_ME * NUM_CELLS + sq]);
            }
        }
    }

    if (d_trap1) {
        add_bb = d_trap1 & trap1;
        sub_bb = d_trap1 & anc->trap[1];
        while (add_bb) {
            const int sq = fast_ctz64(add_bb);
            add_bb &= add_bb - 1ULL;
            simd::acc_add_i8_128(out.acc0, w.sp_cold.w[COLD_PLANE_TRAP_EN][sq]);
            simd::acc_add_i8_128(out.acc1, w.sp_cold.w[COLD_PLANE_TRAP_ME][sq]);
            for (int b = 0; b < NUM_BUCKETS; ++b) {
                out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] - w.hot.psqt.w[b][PSQT_TRAP_ME * NUM_CELLS + sq]);
            }
        }
        while (sub_bb) {
            const int sq = fast_ctz64(sub_bb);
            sub_bb &= sub_bb - 1ULL;
            simd::acc_sub_i8_128(out.acc0, w.sp_cold.w[COLD_PLANE_TRAP_EN][sq]);
            simd::acc_sub_i8_128(out.acc1, w.sp_cold.w[COLD_PLANE_TRAP_ME][sq]);
            for (int b = 0; b < NUM_BUCKETS; ++b) {
                out.psqt_diff[b] = static_cast<int16_t>(out.psqt_diff[b] + w.hot.psqt.w[b][PSQT_TRAP_ME * NUM_CELLS + sq]);
            }
        }
    }

    if (d_orb) {
        add_bb = d_orb & orb;
        sub_bb = d_orb & anc->orb_mask;
        while (add_bb) {
            const int sq = fast_ctz64(add_bb);
            add_bb &= add_bb - 1ULL;
            simd::acc_add_neutral_i8_128(out.acc0, out.acc1, w.sp_cold.w[COLD_PLANE_ORB][sq]);
        }
        while (sub_bb) {
            const int sq = fast_ctz64(sub_bb);
            sub_bb &= sub_bb - 1ULL;
            simd::acc_sub_neutral_i8_128(out.acc0, out.acc1, w.sp_cold.w[COLD_PLANE_ORB][sq]);
        }
    }
    if (d_ovl) {
        add_bb = d_ovl & ovl;
        sub_bb = d_ovl & anc->ovl_mask;
        while (add_bb) {
            const int sq = fast_ctz64(add_bb);
            add_bb &= add_bb - 1ULL;
            simd::acc_add_neutral_i8_128(out.acc0, out.acc1, w.sp_cold.w[COLD_PLANE_OVL][sq]);
        }
        while (sub_bb) {
            const int sq = fast_ctz64(sub_bb);
            sub_bb &= sub_bb - 1ULL;
            simd::acc_sub_neutral_i8_128(out.acc0, out.acc1, w.sp_cold.w[COLD_PLANE_OVL][sq]);
        }
    }

    out.own[0]   = own0;
    out.own[1]   = own1;
    out.trap[0]  = trap0;
    out.trap[1]  = trap1;
    out.orb_mask = orb;
    out.ovl_mask = ovl;
    out.nid      = -1;
}

// =============================================================================
// 9. Symmetric 32D Scalar + 4-Step Energy Wavefront Feature Extractor
// =============================================================================
V5G2_ALWAYS_INLINE void extract_symmetric_scalar32(const State& s,
                                                   int p,
                                                   uint8_t* V5G2_RESTRICT x) noexcept {
    const int opp = p ^ 1;
    const uint64_t my_own  = s.own[p] & BOARD_MASK;
    const uint64_t en_own  = s.own[opp] & BOARD_MASK;
    const uint64_t empty   = BOARD_MASK & ~(my_own | en_own);
    const uint64_t my_trap = s.trap[p] & BOARD_MASK;
    const uint64_t en_trap = s.trap[opp] & BOARD_MASK;
    const uint64_t orb     = s.orb_mask & BOARD_MASK;
    const uint64_t ovl     = s.ovl_mask & BOARD_MASK;

    const int p_sq   = clamp_cell(s.pos[p]);
    const int o_sq   = clamp_cell(s.pos[opp]);
    const int sp_sq  = clamp_cell(s.spawn[p]);
    const int pr     = p_sq / GRID_N, pc = p_sq % GRID_N;
    const int orow   = o_sq / GRID_N, ocol = o_sq % GRID_N;
    const int sr     = sp_sq / GRID_N, sc = sp_sq % GRID_N;

    const uint64_t p_bit = 1ULL << p_sq;
    const uint64_t o_bit = 1ULL << o_sq;

    const uint64_t w1_me = expand1(p_bit);
    const uint64_t w2_me = w1_me | expand1(w1_me);
    const uint64_t w3_me = w2_me | expand1(w2_me);
    const uint64_t w4_me = w3_me | expand1(w3_me);

    const uint64_t w1_en = expand1(o_bit);
    const uint64_t w2_en = w1_en | expand1(w1_en);

    const int my_cnt  = fast_popcnt(my_own);
    const int en_cnt  = fast_popcnt(en_own);
    const int emp_cnt = fast_popcnt(empty);
    const int rem     = std::max(0, MAX_TURNS - static_cast<int>(s.turn));
    const int dist_po = std::abs(pr - orow) + std::abs(pc - ocol);
    const int dist_c  = std::abs(pr - 3) + std::abs(pc - 3);
    const int dist_sp = std::abs(pr - sr) + std::abs(pc - sc);

    x[0]  = clamp_u8_127(my_cnt * 2);
    x[1]  = clamp_u8_127(en_cnt * 2);
    x[2]  = clamp_u8_127(emp_cnt * 2);
    x[3]  = clamp_u8_127(64 + (my_cnt - en_cnt));
    x[4]  = clamp_u8_127(s.energy[p] * 4);
    x[5]  = clamp_u8_127(s.energy[opp] * 4);
    x[6]  = clamp_u8_127(64 + (s.energy[p] - s.energy[opp]) * 2);
    x[7]  = clamp_u8_127(s.stunned[p] ? 127 : 0);
    x[8]  = clamp_u8_127(s.stunned[opp] ? 127 : 0);
    x[9]  = clamp_u8_127(rem * 2);
    x[10] = clamp_u8_127(static_cast<int>(s.turn) * 2);
    x[11] = clamp_u8_127(dist_po * 10);
    x[12] = clamp_u8_127(dist_c * 20);
    x[13] = clamp_u8_127(dist_sp * 10);
    x[14] = clamp_u8_127(fast_popcnt(my_own & CENTER3x3) * 14);
    x[15] = clamp_u8_127(fast_popcnt(en_own & CENTER3x3) * 14);
    x[16] = clamp_u8_127(fast_popcnt(my_trap) * 20);
    x[17] = clamp_u8_127(fast_popcnt(en_trap) * 20);
    x[18] = clamp_u8_127(fast_popcnt(orb) * 20);
    x[19] = clamp_u8_127(fast_popcnt(ovl) * 20);
    x[20] = clamp_u8_127(fast_popcnt(w1_me & ~my_own) * 30);
    x[21] = clamp_u8_127(fast_popcnt(w2_me & ~my_own) * 10);
    x[22] = clamp_u8_127(fast_popcnt(w3_me & empty) * 6);
    x[23] = clamp_u8_127(fast_popcnt(w4_me & ~my_own) * 3);
    x[24] = clamp_u8_127(fast_popcnt(w1_me & en_own) * 30);
    x[25] = clamp_u8_127(fast_popcnt(w2_me & en_own) * 10);
    x[26] = clamp_u8_127(fast_popcnt(w2_me & orb) * 40);
    x[27] = clamp_u8_127(fast_popcnt(w2_me & ovl) * 40);
    x[28] = clamp_u8_127(fast_popcnt(w1_me & en_trap) * 30);
    x[29] = clamp_u8_127(fast_popcnt(w1_en & my_own) * 30);
    x[30] = clamp_u8_127(fast_popcnt(w2_en & my_own) * 10);
    x[31] = clamp_u8_127(fast_popcnt((w2_me & ~w2_en) & ~my_own) * 8);
}

// =============================================================================
// 10. Shared Siamese Trunk Forward Pass (Value + Cliff + Shared u0/u1 Cache)
// =============================================================================
struct alignas(64) TrunkOutput {
    alignas(64) uint8_t u0[TRUNK_DIM]; // Player 0 shared 64D embedding
    alignas(64) uint8_t u1[TRUNK_DIM]; // Player 1 shared 64D embedding
    int32_t             logit_v;       // Strict antisymmetric: logit_v(swap) == -logit_v
    int32_t             logit_c;       // Strict even-symmetric: logit_c(swap) == logit_c
    float               value;         // V(S) in [0,1], V(S)+V(swap(S)) == 1.0f
    float               cliff_prob;    // Even-symmetric cliff risk in [0,1]
    int                 bucket;        // Active static phase bucket [0..7]
};

// Evaluates V5.0-Gen2 shared trunk + 2-layer Value head + Cliff head:
//   - On-the-fly pos addition + CReLU-into-Pairwise (128 -> 64)
//   - Shared W_SC1 (32 -> 32) + SCReLU
//   - Shared W_V1  (96 -> 64) + SCReLU + zero-weight vpavgb spatial residual skip
//   - 2-Layer Phase-Bucketed Nonlinear Value Head (64 -> 32 -> 1) + direct skip
//   - Strict zero-bias antisymmetric readout + odd_fast_sigmoid (SymErr == 0.0f)
//   - L1d-compact scratch (448 B total, reusing buffers across p=0/p=1; saves 1,216 B L1d)
V5_NOINLINE V5_HOT inline void eval_shared_trunk(const State& s,
                                          const AccSlot& slot,
                                          const UnifiedWeights& w,
                                          TrunkOutput& out) noexcept {
    const int p0  = clamp_cell(s.pos[0]);
    const int p1  = clamp_cell(s.pos[1]);
    const int sp0 = clamp_cell(s.spawn[0]);
    const int sp1 = clamp_cell(s.spawn[1]);
    const int b   = phase_bucket(s);
    out.bucket    = b;

    // Compact 64B-aligned L1d scratch (128 + 256 + 64 = 448 B total, down from 1,664 B)
    alignas(64) uint8_t e_buf[L1_IN_DIM];
    alignas(64) int32_t raw_buf[TRUNK_DIM];
    alignas(64) uint8_t act_buf[TRUNK_DIM];

    auto eval_persp = [&](int p, const int16_t* V5G2_RESTRICT acc, int p_me, int p_en,
                          uint8_t* V5G2_RESTRICT out_u,
                          int32_t& out_vh, int32_t& out_vs, int32_t& out_c) noexcept {
        // 1) On-the-fly Pos + CReLU -> Pairwise Multiplication (128 -> 64) into e_buf[0..63]
        simd::ft_pos_pairwise_128_to_64(acc,
                                        w.hot.sp_hot.w[HOT_PLANE_POS_ME][p_me],
                                        w.hot.sp_hot.w[HOT_PLANE_POS_EN][p_en],
                                        e_buf);
        // 2) Symmetric 32D Scalar + Wavefront -> W_SC1 (32->32) -> SCReLU into e_buf[64..95]
        extract_symmetric_scalar32(s, p, act_buf);
        simd::linear_u8_i8_k4<SCALAR_DIM, SCALAR_DIM>(act_buf, w.hot.dense.w_sc1, w.hot.dense.b_sc1, raw_buf);
        simd::screlu_i32_to_u8_vec<SCALAR_DIM, SC1_SHIFT>(raw_buf, e_buf + PAIR_DIM);

        // 3) Shared Siamese Trunk: W_V1 (96->64) -> SCReLU + zero-weight vpavgb residual skip
        simd::linear_u8_i8_k4<L1_IN_DIM, TRUNK_DIM>(e_buf, w.hot.dense.w_v1, w.hot.dense.b_v1, raw_buf);
        simd::screlu_i32_to_u8_vec<TRUNK_DIM, V1_SHIFT>(raw_buf, act_buf);
        simd::pavgb_u8_64(out_u, act_buf, e_buf);

        // 4) 2-Layer Phase-Bucketed Nonlinear Value Head (64 -> 32 -> 1) + Direct Skip + Cliff
        simd::linear_u8_i8_k4<TRUNK_DIM, VAL_H_DIM>(out_u, w.hot.dense.w_vh1, w.hot.dense.b_vh1[b], raw_buf);
        simd::screlu_i32_to_u8_vec<VAL_H_DIM, VH1_SHIFT>(raw_buf, act_buf);

        out_vh = simd::dot_u8_i8_32(act_buf, w.hot.dense.w_vh2[b]);
        out_vs = simd::dot_u8_i8_64(out_u,   w.hot.dense.w_v2_skip[b]);
        out_c  = simd::dot_u8_i8_64(out_u,   w.hot.dense.w_cliff);
    };

    int32_t vh0 = 0, vs0 = 0, c0 = 0;
    int32_t vh1 = 0, vs1 = 0, c1 = 0;
    eval_persp(0, slot.acc0, p0, p1, out.u0, vh0, vs0, c0);
    eval_persp(1, slot.acc1, p1, p0, out.u1, vh1, vs1, c1);

    const int32_t psqt_otf =
        (static_cast<int32_t>(w.hot.psqt.w[b][PSQT_POS_ME * NUM_CELLS + p0]) -
         static_cast<int32_t>(w.hot.psqt.w[b][PSQT_POS_ME * NUM_CELLS + p1])) +
        (static_cast<int32_t>(w.hot.psqt.w[b][PSQT_SPAWN_ME * NUM_CELLS + sp0]) -
         static_cast<int32_t>(w.hot.psqt.w[b][PSQT_SPAWN_ME * NUM_CELLS + sp1]));
    const int32_t psqt_total = static_cast<int32_t>(slot.psqt_diff[b]) + psqt_otf;

    out.logit_v    = (vh0 - vh1) + (vs0 - vs1) + 16 * psqt_total;
    out.value      = odd_fast_sigmoid(out.logit_v);
    out.logit_c    = c0 + c1 + w.hot.dense.b_cliff;
    out.cliff_prob = odd_fast_sigmoid(out.logit_c);
}

// =============================================================================
// 11. Shared-Trunk D4 Directional Coset + INT8 SetPool-FiLM16 Policy Head
// =============================================================================
V5_NOINLINE V5_HOT inline void eval_policy_head_from_trunk(const uint8_t (&u_p)[TRUNK_DIM],
                                                    const uint8_t (&act_feats)[NUM_ACTIONS][ACT_FEAT_DIM],
                                                    uint16_t legal_mask,
                                                    const UnifiedWeights& w,
                                                    float (&probs)[NUM_ACTIONS],
                                                    const State* st_ptr = nullptr, int pol_player = 0) noexcept {
    static constexpr uint8_t COSET_G[4][2] = {
        {0, 4}, // U
        {2, 6}, // D
        {3, 7}, // L
        {1, 5}  // R
    };

    alignas(64) uint8_t u_inv[POL_CTX_DIM];
    alignas(64) uint8_t u_dir[4][POL_CTX_DIM];
    for (int m = 0; m < POL_CTX_DIM; ++m) {
        const int base = m * 8;
        int sum8 = 0;
        for (int g = 0; g < 8; ++g) sum8 += u_p[base + g];
        u_inv[m] = static_cast<uint8_t>((sum8 + 4) >> 3);
        for (int d = 0; d < 4; ++d) {
            u_dir[d][m] = static_cast<uint8_t>(
                (static_cast<int>(u_p[base + COSET_G[d][0]]) +
                 static_cast<int>(u_p[base + COSET_G[d][1]]) + 1) >> 1);
        }
    }

    alignas(64) int32_t ctx_inv[TRUNK_DIM];
    alignas(64) int32_t ctx_dir[4][TRUNK_DIM];
    simd::linear_u8_i8_k4<POL_CTX_DIM, TRUNK_DIM>(u_inv, w.hot.dense.w_p_ctx_inv, w.hot.dense.b_p_act, ctx_inv);
    for (int d = 0; d < 4; ++d) {
        simd::linear_u8_i8_k4<POL_CTX_DIM, TRUNK_DIM>(u_dir[d], w.hot.dense.w_p_ctx_dir, nullptr, ctx_dir[d]);
    }

    alignas(64) uint8_t  h_act[NUM_ACTIONS][TRUNK_DIM];
    alignas(64) uint32_t sum_pool[TRUNK_DIM] = {};
    alignas(64) uint8_t  max_pool[TRUNK_DIM] = {};
    int legal_cnt = 0;

    for (int a = 0; a < NUM_ACTIONS; ++a) {
        if ((legal_mask & (1u << a)) == 0) {
            probs[a] = 0.0f;
            continue;
        }
        ++legal_cnt;
        alignas(64) int32_t raw[TRUNK_DIM];
        simd::linear_u8_i8_k4<ACT_FEAT_DIM, TRUNK_DIM>(act_feats[a], w.hot.dense.w_p_act, ctx_inv, raw);
        if (a < 8) {
            const int d = a & 3;
            for (int i = 0; i < TRUNK_DIM; ++i) raw[i] += ctx_dir[d][i];
        }
        simd::screlu_i32_to_u8_vec<TRUNK_DIM, P_ACT_SHIFT>(raw, h_act[a]);
        for (int i = 0; i < TRUNK_DIM; ++i) {
            sum_pool[i] += h_act[a][i];
            if (h_act[a][i] > max_pool[i]) max_pool[i] = h_act[a][i];
        }
    }

    if (legal_cnt == 0) return;

    alignas(64) uint8_t mean_pool[TRUNK_DIM];
    for (int i = 0; i < TRUNK_DIM; ++i) {
        mean_pool[i] = static_cast<uint8_t>(sum_pool[i] / static_cast<uint32_t>(legal_cnt));
    }

    alignas(64) int32_t pm_raw[POL_FILM_DIM];
    alignas(64) int32_t px_raw[POL_FILM_DIM];
    simd::linear_u8_i8_k4<TRUNK_DIM, POL_FILM_DIM>(mean_pool, w.hot.dense.w_p_mean, w.hot.dense.b_p_mean, pm_raw);
    simd::linear_u8_i8_k4<TRUNK_DIM, POL_FILM_DIM>(max_pool,  w.hot.dense.w_p_max,  w.hot.dense.b_p_max,  px_raw);

    alignas(64) uint8_t film_in[POL_FILM_DIM];
    for (int i = 0; i < POL_FILM_DIM; ++i) {
        film_in[i] = screlu_i32_to_u8(pm_raw[i] + px_raw[i], P_ACT_SHIFT);
    }

    alignas(64) int32_t film_g[TRUNK_DIM];
    simd::linear_u8_i8_k4<POL_FILM_DIM, TRUNK_DIM>(film_in, w.hot.dense.w_p_film_g, nullptr, film_g);

    float logits[NUM_ACTIONS];
    float max_l = -1e30f;
    const float scale = (w.hot.dense.pol_logit_scale > 0.0f) ? w.hot.dense.pol_logit_scale : (1.0f / 4096.0f);

    for (int a = 0; a < NUM_ACTIONS; ++a) {
        if ((legal_mask & (1u << a)) == 0) continue;
        alignas(64) uint8_t mod[TRUNK_DIM];
        for (int i = 0; i < TRUNK_DIM; ++i) {
            int32_t g = 64 + (film_g[i] >> 6);
            if (g < 0) g = 0;
            if (g > 127) g = 127;
            mod[i] = static_cast<uint8_t>((static_cast<int32_t>(h_act[a][i]) * g) >> 6);
            if (mod[i] > 127) mod[i] = 127;
        }
        const int32_t l_i32 = simd::dot_u8_i8_64(mod, w.hot.dense.w_p_out);
        logits[a] = static_cast<float>(l_i32) * scale;
        if (logits[a] > max_l) max_l = logits[a];
    }

    if (st_ptr != nullptr && st_ptr->turn == 59) {
        const int mp = pol_player & 1;
        vesper5::rules::apply_t59_prior_patch(
            logits, static_cast<int>(st_ptr->turn),
            static_cast<int>(st_ptr->pos[mp]),
            static_cast<int>(st_ptr->energy[mp]),
            static_cast<int>(st_ptr->energy[mp ^ 1]),
            st_ptr->own[mp], st_ptr->own[mp ^ 1], st_ptr->trap[mp ^ 1],
            st_ptr->orb_mask, st_ptr->ovl_mask);
        max_l = -1e30f;
        for (int a = 0; a < NUM_ACTIONS; ++a) {
            if ((legal_mask & (1u << a)) != 0 && logits[a] > max_l) max_l = logits[a];
        }
    }
    float sum_exp = 0.0f;
    for (int a = 0; a < NUM_ACTIONS; ++a) {
        if ((legal_mask & (1u << a)) == 0) continue;
        probs[a] = fast_expf(logits[a] - max_l);
        sum_exp += probs[a];
    }

    float inv_sum = 0.0f;
#if V5G2_HAS_FP16
    if (sum_exp > 0.0f) {
        __m128h h  = _mm_cvtss_sh(_mm_setzero_ph(), _mm_set_ss(sum_exp));
        __m128h hr = _mm_rcp_sh(h, h);
        float r    = _mm_cvtss_f32(_mm_cvtsh_ss(_mm_setzero_ps(), hr));
        inv_sum = r * (2.0f - sum_exp * r);
    }
#else
    inv_sum = (sum_exp > 0.0f) ? fast_rcp_f32(sum_exp) : 0.0f;
#endif

    for (int a = 0; a < NUM_ACTIONS; ++a) {
        if ((legal_mask & (1u << a)) != 0) probs[a] *= inv_sum;
    }
}

// =============================================================================
// 12. High-Level Search Engine Context
// =============================================================================
struct alignas(64) DeltaNNUEContext {
    LazyPrefixStack prefix_stack; // 12.500 KiB
    D1AnchorPool    d1_pool;      // 63.125 KiB L2-resident

    V5G2_ALWAYS_INLINE void reset_turn() noexcept {
        prefix_stack.reset_turn();
        d1_pool.reset_turn();
    }

    V5G2_ALWAYS_INLINE void set_root(const State& root_state,
                                     int32_t root_nid,
                                     const UnifiedWeights& w) noexcept {
        refresh_full_slot(root_state, w, d1_pool.root_slot());
        d1_pool.root_slot().nid = root_nid;
        prefix_stack.commit(0, root_nid, d1_pool.root_slot());
    }

    V5G2_ALWAYS_INLINE void eval_leaf(const State& s,
                                      int depth,
                                      int32_t nid,
                                      const AccSlot* last_anc,
                                      const UnifiedWeights& w,
                                      TrunkOutput& out,
                                      bool commit_prefix = true) noexcept {
        alignas(64) AccSlot leaf_slot;
        resolve_acc_slot(s, last_anc, w, leaf_slot);
        eval_shared_trunk(s, leaf_slot, w, out);
        if (commit_prefix) {
            prefix_stack.commit(depth, nid, leaf_slot);
        }
    }
};

// =============================================================================
// 13. Deterministic Test-Weight Initializer & Built-In Self-Checks
// =============================================================================
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif



inline void init_deterministic_test_weights(UnifiedWeights& w, uint64_t seed = 0x56455350455235ULL) noexcept {
    auto nxt = [&seed]() -> uint64_t { seed += 0x9E3779B97F4A7C15ULL; uint64_t z = seed; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); };
    auto ri8 = [&](int lim = 32) { return static_cast<int8_t>(static_cast<int>(nxt() % static_cast<uint64_t>(2 * lim + 1)) - lim); };
    std::memset(&w, 0, sizeof(w));
    for (int c = 0; c < FT_DIM; ++c) w.hot.dense.b_sp[c] = static_cast<int16_t>(32);
    for (int pl = 0; pl < 4; ++pl) for (int sq = 0; sq < NUM_CELLS; ++sq) for (int c = 0; c < FT_DIM; ++c) {
        w.hot.sp_hot.w[pl][sq][c] = ri8(24);
        w.sp_cold.w[pl][sq][c] = ri8(24);
    }
    w.hot.dense.pol_logit_scale = 1.0f / 4096.0f;
}

inline void extract_action_features_24(const State& s, int player, const int8_t* acts, int n_acts,
                                       uint8_t out_feats[NUM_ACTIONS][ACT_FEAT_DIM]) noexcept {
    const int opp = player ^ 1;
    const int my_pos = clamp_cell(s.pos[player]), en_pos = clamp_cell(s.pos[opp]), my_sp = clamp_cell(s.spawn[player]);
    const uint64_t my_own = s.own[player] & BOARD_MASK, en_own = s.own[opp] & BOARD_MASK;
    const uint64_t my_trap = s.trap[player] & BOARD_MASK, en_trap = s.trap[opp] & BOARD_MASK;
    const uint64_t orb = s.orb_mask & BOARD_MASK, ovl = s.ovl_mask & BOARD_MASK, empty = BOARD_MASK & ~(my_own | en_own);
    auto min_d = [](int sq, uint64_t m) noexcept -> int {
        int best = 12; for (; m; m &= m - 1ULL) best = std::min(best, ::MANHATTAN_LUT[sq][fast_ctz64(m)]); return best;
    };
    const int cur_en_d = ::MANHATTAN_LUT[my_pos][en_pos], cur_orb_d = min_d(my_pos, orb), cur_ovl_d = min_d(my_pos, ovl), my_e = s.energy[player];
    for (int k = 0; k < n_acts; ++k) {
        const int a = acts[k]; if (a < 0 || a >= NUM_ACTIONS) continue;
        uint8_t* f = out_feats[a]; std::memset(f, 0, ACT_FEAT_DIM);
        int dest = my_pos, mid = -1, ed = 0, tg = 0; bool ho = false, hv = false, ht = false;
        if (a < 4) { const int s1 = ::G_LUTS.dir_sq[my_pos][a]; if (s1 >= 0) dest = s1; }
        else if (a < 8) {
            const int d = a - 4, s1 = ::G_LUTS.dir_sq[my_pos][d];
            if (my_e >= 3) ed -= 3;
            if (s1 >= 0) {
                dest = s1; const int s2 = ::G_LUTS.dir2_sq[my_pos][d];
                if (my_e >= 3 && s2 >= 0) {
                    if (en_trap & (1ULL << s1)) { ht = true; ed -= 6; } else { mid = s1; dest = s2; }
                }
            }
        } else if (a == ACT_TRAP) ed = -2; else if (a == ACT_SHIELD) ed = 2;
        auto ec = [&](int sq) {
            const uint64_t b = 1ULL << sq;
            if (en_own & b) tg += 2; else if (!(my_own & b)) tg += 1;
            if (orb & b) { ho = true; ed += 4; } if (ovl & b) { hv = true; ed += 10; }
        };
        if (mid >= 0) ec(mid);
        if (dest != my_pos) { ec(dest); if (!ht && (en_trap & (1ULL << dest))) { ht = true; ed -= 6; } }
        const uint64_t da = ::G_LUTS.adj_mask[dest]; const int ned = ::MANHATTAN_LUT[dest][en_pos];
        f[0] = clamp_u8_127(tg * 32); f[1] = ho ? 127u : 0u; f[2] = hv ? 127u : 0u; f[3] = ht ? 127u : 0u;
        f[4] = clamp_u8_127(64 + ed * 8); f[5] = clamp_u8_127((my_e + ed) * 4); f[6] = (my_e + ed <= 0) ? 127u : 0u;
        f[7] = clamp_u8_127(ned * 10); f[8] = clamp_u8_127(64 + (cur_en_d - ned) * 20);
        f[9] = clamp_u8_127(::MANHATTAN_LUT[dest][::CENTER_CELL] * 20); f[10] = clamp_u8_127(::MANHATTAN_LUT[dest][my_sp] * 10);
        f[11] = clamp_u8_127(64 + (cur_orb_d - min_d(dest, orb)) * 24); f[12] = clamp_u8_127(64 + (cur_ovl_d - min_d(dest, ovl)) * 24);
        f[13] = clamp_u8_127(fast_popcnt(da & en_own) * 30); f[14] = clamp_u8_127(fast_popcnt(da & empty) * 30);
        f[15] = clamp_u8_127(fast_popcnt(da & orb) * 40); f[16] = (ned <= 1) ? 127u : ((ned == 2) ? 64u : 0u);
        f[17] = (my_trap & (1ULL << dest)) ? 127u : 0u; f[18] = (a == ACT_SHIELD) ? 127u : 0u; f[19] = (a == ACT_TRAP) ? 127u : 0u;
        f[20] = clamp_u8_127(static_cast<int>(s.turn) * 2); f[21] = (a < 4) ? 127u : 0u;
        f[22] = (a >= 4 && a < 8) ? 127u : 0u; f[23] = (a >= 8) ? 127u : 0u;
    }
}

} // namespace vesper5::nnue


// Vesper V5 Wave-6 A3: 480-State <4 KiB Exact Nash Opening Book (turn=0..1)
// Zero deps, C++17 constexpr. Scope: Klein V4={I,T,R180,A} x Z2 for standard
// spawns (0,48)/(48,0); non-V4 spawns (6,42)/(42,6) return hit=false.
// Reachability: 478/480 slots (idx 74,89 double-DASH cmask==0 map to 44,59).

// Vesper V5 Wave-8 A2: Exact Nash Opening Book + True Mixed-Strategy PRNG Sampler (turn=0..2, <= 12 KiB)
// Zero external deps, C++17. Full D4 (8 elements) x Z2 equivariance + unbiased Lemire-252 Xoshiro256++ sampler.
// T0=30 + T1=450 (exact 100%) + T2=952 (100% of 1-sided Nash states:
// 40 both-Nash + all 1-sided Nash (incl. opp TRAP at T1), CHD perfect hash, 24-bit tag).
