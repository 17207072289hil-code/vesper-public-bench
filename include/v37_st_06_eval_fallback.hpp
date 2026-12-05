#pragma once
// V3.7 Super-Teacher Core — Part 06: Value Network Fallback Kernels (SSE2 / NEON / Scalar)
namespace v37_st {
#if !defined(TB_USE_AVX512_VNNI) && !defined(TB_USE_AVX2)
#if defined(TB_USE_SSE2)
// Pure 128-bit SSE2 Path (Strictly 0 %ymm, 0 XMM Spills, 100% Bit-Exact with Scalar Reference)
__attribute__((noinline)) inline float eval_prob(const State& __restrict st, bool smooth_endgame) {
    if (__builtin_expect(st.terminal != 0, 0)) return eval_terminal(st, smooth_endgame);

    const uint64_t own0 = st.own[0], own1 = st.own[1];
    const int p0 = st.pos[0], p1 = st.pos[1];
    const int r0 = CELL_R[p0], c0 = CELL_C[p0];
    const int r1 = CELL_R[p1], c1 = CELL_C[p1];
    const int bkt = std::min(P11_BKT - 1, std::max(0, static_cast<int>(st.turn) / 10));
    const int16_t* __restrict psqt_b = PSQT_BKT[bkt];

    const uint32_t r0_0 = static_cast<uint32_t>((own0 >>  0) & 0x7FU);
    const uint32_t r0_1 = static_cast<uint32_t>((own0 >>  7) & 0x7FU);
    const uint32_t r0_2 = static_cast<uint32_t>((own0 >> 14) & 0x7FU);
    const uint32_t r0_3 = static_cast<uint32_t>((own0 >> 21) & 0x7FU);
    const uint32_t r0_4 = static_cast<uint32_t>((own0 >> 28) & 0x7FU);
    const uint32_t r0_5 = static_cast<uint32_t>((own0 >> 35) & 0x7FU);
    const uint32_t r0_6 = static_cast<uint32_t>((own0 >> 42) & 0x7FU);

    const uint32_t r1_0 = static_cast<uint32_t>((own1 >>  0) & 0x7FU);
    const uint32_t r1_1 = static_cast<uint32_t>((own1 >>  7) & 0x7FU);
    const uint32_t r1_2 = static_cast<uint32_t>((own1 >> 14) & 0x7FU);
    const uint32_t r1_3 = static_cast<uint32_t>((own1 >> 21) & 0x7FU);
    const uint32_t r1_4 = static_cast<uint32_t>((own1 >> 28) & 0x7FU);
    const uint32_t r1_5 = static_cast<uint32_t>((own1 >> 35) & 0x7FU);
    const uint32_t r1_6 = static_cast<uint32_t>((own1 >> 42) & 0x7FU);

    const uint16_t ego_own0_p0 = extract_ego3x3_fast(own0, r0, c0);
    const uint16_t ego_own1_p0 = extract_ego3x3_fast(own1, r0, c0);
    const uint16_t ego_own1_p1 = extract_ego3x3_fast(own1, r1, c1);
    const uint16_t ego_own0_p1 = extract_ego3x3_fast(own0, r1, c1);

    if (ego_own0_p0) { __builtin_prefetch(EGO_LUT[0][ego_own0_p0], 0, 3); __builtin_prefetch(EGO_LUT[0][ego_own0_p0] + 64, 0, 3); }
    if (ego_own1_p0) { __builtin_prefetch(EGO_LUT[1][ego_own1_p0], 0, 3); __builtin_prefetch(EGO_LUT[1][ego_own1_p0] + 64, 0, 3); }
    if (ego_own1_p1) { __builtin_prefetch(EGO_LUT[2][ego_own1_p1], 0, 3); __builtin_prefetch(EGO_LUT[2][ego_own1_p1] + 64, 0, 3); }
    if (ego_own0_p1) { __builtin_prefetch(EGO_LUT[3][ego_own0_p1], 0, 3); __builtin_prefetch(EGO_LUT[3][ego_own0_p1] + 64, 0, 3); }

    // 1. Extract 48 scalar features & fuse Quantize -> Scalar Layer 1 (zero stack roundtrip)
    alignas(16) float f[P11_N_SC];
    compute_48_scalar_features(st, f);

    const __m128i vzero = _mm_setzero_si128();
    const __m128i v127  = _mm_set1_epi16(127);

    __m128i sc[8];
    for (int g = 0; g < 8; ++g) sc[g] = _mm_load_si128(reinterpret_cast<const __m128i*>(P11_B_SC1_ADJ + g * 4));
    {
        const __m128  v32   = _mm_set1_ps(32.0f);
        const __m128i vmin16 = _mm_set1_epi16(-63);
        const __m128i vmax16 = _mm_set1_epi16(63);
        const __m128i v64_16 = _mm_set1_epi16(64);
        auto sc_step = [&](__m128i x, int k) __attribute__((always_inline)) {
            const __m128i* wk = reinterpret_cast<const __m128i*>(W_SC1_T_I16[k]);
            for (int g = 0; g < 8; ++g) sc[g] = _mm_add_epi32(sc[g], _mm_madd_epi16(x, _mm_load_si128(wk + g)));
        };
        for (int blk = 0; blk < 6; ++blk) {
            __m128i q0 = _mm_cvtps_epi32(_mm_mul_ps(_mm_load_ps(f + blk * 8 + 0), v32));
            __m128i q1 = _mm_cvtps_epi32(_mm_mul_ps(_mm_load_ps(f + blk * 8 + 4), v32));
            __m128i u  = _mm_add_epi16(_mm_min_epi16(_mm_max_epi16(_mm_packs_epi32(q0, q1), vmin16), vmax16), v64_16);
            sc_step(_mm_shuffle_epi32(u, _MM_SHUFFLE(0, 0, 0, 0)), blk * 4 + 0);
            sc_step(_mm_shuffle_epi32(u, _MM_SHUFFLE(1, 1, 1, 1)), blk * 4 + 1);
            sc_step(_mm_shuffle_epi32(u, _MM_SHUFFLE(2, 2, 2, 2)), blk * 4 + 2);
            sc_step(_mm_shuffle_epi32(u, _MM_SHUFFLE(3, 3, 3, 3)), blk * 4 + 3);
        }
    }

    alignas(16) int16_t h1_i16[P11_H1];
    uint32_t sc_nz_mask = 0;
    for (int g = 0; g < 8; g += 2) {
        __m128i p = _mm_packs_epi32(_mm_srai_epi32(sc[g], 4), _mm_srai_epi32(sc[g + 1], 4));
        p = _mm_min_epi16(_mm_max_epi16(p, vzero), v127);
        __m128i sq = _mm_srli_epi16(_mm_mullo_epi16(p, p), 7);
        _mm_store_si128(reinterpret_cast<__m128i*>(h1_i16 + 64 + g * 4), sq);
        uint32_t m4 = static_cast<uint32_t>(~_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(sq, vzero)))) & 0xFU;
        sc_nz_mask |= m4 << (g * 2);
    }

    // 2. PSQT[bkt] + Gather active Spatial LUT pointers
    int32_t psqt_sum = static_cast<int32_t>(psqt_b[98 + p0]) + static_cast<int32_t>(psqt_b[147 + p1])
        + ROW_LUT_PSQT_OWN0[bkt][0][r0_0] + ROW_LUT_PSQT_OWN0[bkt][1][r0_1]
        + ROW_LUT_PSQT_OWN0[bkt][2][r0_2] + ROW_LUT_PSQT_OWN0[bkt][3][r0_3]
        + ROW_LUT_PSQT_OWN0[bkt][4][r0_4] + ROW_LUT_PSQT_OWN0[bkt][5][r0_5]
        + ROW_LUT_PSQT_OWN0[bkt][6][r0_6]
        + ROW_LUT_PSQT_OWN1[bkt][0][r1_0] + ROW_LUT_PSQT_OWN1[bkt][1][r1_1]
        + ROW_LUT_PSQT_OWN1[bkt][2][r1_2] + ROW_LUT_PSQT_OWN1[bkt][3][r1_3]
        + ROW_LUT_PSQT_OWN1[bkt][4][r1_4] + ROW_LUT_PSQT_OWN1[bkt][5][r1_5]
        + ROW_LUT_PSQT_OWN1[bkt][6][r1_6]
        + EGO_LUT_PSQT[bkt][0][ego_own0_p0] + EGO_LUT_PSQT[bkt][1][ego_own1_p0]
        + EGO_LUT_PSQT[bkt][2][ego_own1_p1] + EGO_LUT_PSQT[bkt][3][ego_own0_p1];

    const int16_t* ptrs[256];
    int n_ptrs = 0;
    ptrs[n_ptrs++] = SP_SINGLE_I16[98 + p0];
    ptrs[n_ptrs++] = SP_SINGLE_I16[147 + p1];
    if (r0_0) ptrs[n_ptrs++] = ROW_LUT_OWN0[0][r0_0];
    if (r0_1) ptrs[n_ptrs++] = ROW_LUT_OWN0[1][r0_1];
    if (r0_2) ptrs[n_ptrs++] = ROW_LUT_OWN0[2][r0_2];
    if (r0_3) ptrs[n_ptrs++] = ROW_LUT_OWN0[3][r0_3];
    if (r0_4) ptrs[n_ptrs++] = ROW_LUT_OWN0[4][r0_4];
    if (r0_5) ptrs[n_ptrs++] = ROW_LUT_OWN0[5][r0_5];
    if (r0_6) ptrs[n_ptrs++] = ROW_LUT_OWN0[6][r0_6];
    if (r1_0) ptrs[n_ptrs++] = ROW_LUT_OWN1[0][r1_0];
    if (r1_1) ptrs[n_ptrs++] = ROW_LUT_OWN1[1][r1_1];
    if (r1_2) ptrs[n_ptrs++] = ROW_LUT_OWN1[2][r1_2];
    if (r1_3) ptrs[n_ptrs++] = ROW_LUT_OWN1[3][r1_3];
    if (r1_4) ptrs[n_ptrs++] = ROW_LUT_OWN1[4][r1_4];
    if (r1_5) ptrs[n_ptrs++] = ROW_LUT_OWN1[5][r1_5];
    if (r1_6) ptrs[n_ptrs++] = ROW_LUT_OWN1[6][r1_6];
    if (ego_own0_p0) ptrs[n_ptrs++] = EGO_LUT[0][ego_own0_p0];
    if (ego_own1_p0) ptrs[n_ptrs++] = EGO_LUT[1][ego_own1_p0];
    if (ego_own1_p1) ptrs[n_ptrs++] = EGO_LUT[2][ego_own1_p1];
    if (ego_own0_p1) ptrs[n_ptrs++] = EGO_LUT[3][ego_own0_p1];

    if (st.orb_mask) {
        uint64_t m = st.orb_mask;
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; ptrs[n_ptrs++] = SP_SINGLE_I16[196 + sq]; psqt_sum += psqt_b[196 + sq]; }
        uint16_t em0 = extract_ego3x3_fast(st.orb_mask, r0, c0);
        while (em0) { int b = __builtin_ctz(em0); em0 &= em0 - 1; ptrs[n_ptrs++] = SP_SINGLE_I16[410 + b]; psqt_sum += psqt_b[410 + b]; }
        uint16_t em1 = extract_ego3x3_fast(st.orb_mask, r1, c1);
        while (em1) { int b = __builtin_ctz(em1); em1 &= em1 - 1; ptrs[n_ptrs++] = SP_SINGLE_I16[446 + b]; psqt_sum += psqt_b[446 + b]; }
    }
    if (st.ovl_mask) {
        uint64_t m = st.ovl_mask;
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; ptrs[n_ptrs++] = SP_SINGLE_I16[245 + sq]; psqt_sum += psqt_b[245 + sq]; }
    }
    if (st.trap[0]) {
        uint64_t m = st.trap[0];
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; ptrs[n_ptrs++] = SP_SINGLE_I16[294 + sq]; psqt_sum += psqt_b[294 + sq]; }
        uint16_t em1 = extract_ego3x3_fast(st.trap[0], r1, c1);
        while (em1) { int b = __builtin_ctz(em1); em1 &= em1 - 1; ptrs[n_ptrs++] = SP_SINGLE_I16[455 + b]; psqt_sum += psqt_b[455 + b]; }
    }
    if (st.trap[1]) {
        uint64_t m = st.trap[1];
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; ptrs[n_ptrs++] = SP_SINGLE_I16[343 + sq]; psqt_sum += psqt_b[343 + sq]; }
        uint16_t em0 = extract_ego3x3_fast(st.trap[1], r0, c0);
        while (em0) { int b = __builtin_ctz(em0); em0 &= em0 - 1; ptrs[n_ptrs++] = SP_SINGLE_I16[419 + b]; psqt_sum += psqt_b[419 + b]; }
    }

    // 3. Contiguous-Pair Two-Pass Spatial FT + Pairwise Clipped Mul (8 XMM regs/pass, 2x unrolled, 0 spills)
    for (int pass = 0; pass < 2; ++pass) {
        const int off = pass * 8;
        __m128i b0 = _mm_load_si128(reinterpret_cast<const __m128i*>(B_SP_SSE2) + off + 0);
        __m128i b1 = _mm_load_si128(reinterpret_cast<const __m128i*>(B_SP_SSE2) + off + 1);
        __m128i b2 = _mm_load_si128(reinterpret_cast<const __m128i*>(B_SP_SSE2) + off + 2);
        __m128i b3 = _mm_load_si128(reinterpret_cast<const __m128i*>(B_SP_SSE2) + off + 3);
        __m128i c0 = _mm_load_si128(reinterpret_cast<const __m128i*>(B_SP_SSE2) + off + 4);
        __m128i c1 = _mm_load_si128(reinterpret_cast<const __m128i*>(B_SP_SSE2) + off + 5);
        __m128i c2 = _mm_load_si128(reinterpret_cast<const __m128i*>(B_SP_SSE2) + off + 6);
        __m128i c3 = _mm_load_si128(reinterpret_cast<const __m128i*>(B_SP_SSE2) + off + 7);
        int i = 0;
        for (; i + 1 < n_ptrs; i += 2) {
            const __m128i* pA = reinterpret_cast<const __m128i*>(ptrs[i]) + off;
            const __m128i* pB = reinterpret_cast<const __m128i*>(ptrs[i + 1]) + off;
            b0 = _mm_add_epi16(b0, _mm_load_si128(pA + 0));
            b1 = _mm_add_epi16(b1, _mm_load_si128(pA + 1));
            b2 = _mm_add_epi16(b2, _mm_load_si128(pA + 2));
            b3 = _mm_add_epi16(b3, _mm_load_si128(pA + 3));
            c0 = _mm_add_epi16(c0, _mm_load_si128(pA + 4));
            c1 = _mm_add_epi16(c1, _mm_load_si128(pA + 5));
            c2 = _mm_add_epi16(c2, _mm_load_si128(pA + 6));
            c3 = _mm_add_epi16(c3, _mm_load_si128(pA + 7));
            b0 = _mm_add_epi16(b0, _mm_load_si128(pB + 0));
            b1 = _mm_add_epi16(b1, _mm_load_si128(pB + 1));
            b2 = _mm_add_epi16(b2, _mm_load_si128(pB + 2));
            b3 = _mm_add_epi16(b3, _mm_load_si128(pB + 3));
            c0 = _mm_add_epi16(c0, _mm_load_si128(pB + 4));
            c1 = _mm_add_epi16(c1, _mm_load_si128(pB + 5));
            c2 = _mm_add_epi16(c2, _mm_load_si128(pB + 6));
            c3 = _mm_add_epi16(c3, _mm_load_si128(pB + 7));
        }
        if (i < n_ptrs) {
            const __m128i* p = reinterpret_cast<const __m128i*>(ptrs[i]) + off;
            b0 = _mm_add_epi16(b0, _mm_load_si128(p + 0));
            b1 = _mm_add_epi16(b1, _mm_load_si128(p + 1));
            b2 = _mm_add_epi16(b2, _mm_load_si128(p + 2));
            b3 = _mm_add_epi16(b3, _mm_load_si128(p + 3));
            c0 = _mm_add_epi16(c0, _mm_load_si128(p + 4));
            c1 = _mm_add_epi16(c1, _mm_load_si128(p + 5));
            c2 = _mm_add_epi16(c2, _mm_load_si128(p + 6));
            c3 = _mm_add_epi16(c3, _mm_load_si128(p + 7));
        }
        const int h_base = pass * 4;
        auto pair_mul = [&](__m128i x0, __m128i x1, int idx) __attribute__((always_inline)) {
            __m128i q0 = _mm_min_epi16(_mm_max_epi16(x0, vzero), v127);
            __m128i q1 = _mm_min_epi16(_mm_max_epi16(x1, vzero), v127);
            _mm_store_si128(reinterpret_cast<__m128i*>(h1_i16 + idx * 8), _mm_srli_epi16(_mm_mullo_epi16(q0, q1), 7));
        };
        pair_mul(b0, c0, h_base + 0); pair_mul(b1, c1, h_base + 1);
        pair_mul(b2, c2, h_base + 2); pair_mul(b3, c3, h_base + 3);
    }

    // 4a. P12-DeepHead Layer 2a (96 -> 96 SCReLU) + Z2 ResSkip (pavgw = (a+b+1)>>1)
    const __m128i* h1v = reinterpret_cast<const __m128i*>(h1_i16);
    alignas(16) int16_t h2a_i16[P12_H2A];
    const int skip_src_i16[12] = {0, 8, 16, 24, 64, 72, 32, 40, 48, 56, 80, 88};
    for (int t = 0; t < 3; ++t) {
        const int h_off = t * 32;
        __m128i lv[8];
        for (int g = 0; g < 8; ++g) lv[g] = _mm_load_si128(reinterpret_cast<const __m128i*>(P12_B2A + h_off + g * 4));
        const int16_t (*w2a_t)[64] = W2A_T_I16_THIRD[t];
        auto l2a_step = [&](__m128i x, int k) __attribute__((always_inline)) {
            const __m128i* wk = reinterpret_cast<const __m128i*>(w2a_t[k]);
            for (int g = 0; g < 8; ++g) lv[g] = _mm_add_epi32(lv[g], _mm_madd_epi16(x, _mm_load_si128(wk + g)));
        };
        for (int blk = 0; blk < 8; ++blk) {
            __m128i v = _mm_load_si128(h1v + blk);
            l2a_step(_mm_shuffle_epi32(v, _MM_SHUFFLE(0, 0, 0, 0)), blk * 4 + 0);
            l2a_step(_mm_shuffle_epi32(v, _MM_SHUFFLE(1, 1, 1, 1)), blk * 4 + 1);
            l2a_step(_mm_shuffle_epi32(v, _MM_SHUFFLE(2, 2, 2, 2)), blk * 4 + 2);
            l2a_step(_mm_shuffle_epi32(v, _MM_SHUFFLE(3, 3, 3, 3)), blk * 4 + 3);
        }
        uint32_t m = sc_nz_mask;
        while (m) {
            const int k = 32 + __builtin_ctz(m);
            m &= m - 1;
            uint32_t pair_val = 0;
            std::memcpy(&pair_val, h1_i16 + k * 2, sizeof(uint32_t));
            l2a_step(_mm_set1_epi32(static_cast<int32_t>(pair_val)), k);
        }
        for (int g = 0; g < 8; g += 2) {
            __m128i p = _mm_packs_epi32(_mm_srai_epi32(lv[g], 6), _mm_srai_epi32(lv[g + 1], 6));
            p = _mm_min_epi16(_mm_max_epi16(p, vzero), v127);
            __m128i sq = _mm_srli_epi16(_mm_mullo_epi16(p, p), 7);
            __m128i sk = _mm_load_si128(reinterpret_cast<const __m128i*>(h1_i16 + skip_src_i16[t * 4 + (g >> 1)]));
            _mm_store_si128(reinterpret_cast<__m128i*>(h2a_i16 + h_off + g * 4), _mm_avg_epu16(sq, sk));
        }
    }

    // 4b. P12-DeepHead Layer 2b (96 -> 64 SCReLU) + Output Layer 3 (6-Bucket) + PSQT[bkt]
    const __m128i* h2av = reinterpret_cast<const __m128i*>(h2a_i16);
    const int16_t* w3i = W3_I16[bkt];
    __m128i acc3_v = _mm_setzero_si128();

    for (int half = 0; half < 2; ++half) {
        const int h_off = half * 32;
        __m128i lv[8];
        for (int g = 0; g < 8; ++g) lv[g] = _mm_load_si128(reinterpret_cast<const __m128i*>(P11_B2 + h_off + g * 4));
        const int16_t (*w2_half)[64] = W2_T_I16_HALF[half];
        auto l2_step = [&](__m128i x, int k) __attribute__((always_inline)) {
            const __m128i* wk = reinterpret_cast<const __m128i*>(w2_half[k]);
            for (int g = 0; g < 8; ++g) lv[g] = _mm_add_epi32(lv[g], _mm_madd_epi16(x, _mm_load_si128(wk + g)));
        };
        for (int blk = 0; blk < 12; ++blk) {
            __m128i v = _mm_load_si128(h2av + blk);
            l2_step(_mm_shuffle_epi32(v, _MM_SHUFFLE(0, 0, 0, 0)), blk * 4 + 0);
            l2_step(_mm_shuffle_epi32(v, _MM_SHUFFLE(1, 1, 1, 1)), blk * 4 + 1);
            l2_step(_mm_shuffle_epi32(v, _MM_SHUFFLE(2, 2, 2, 2)), blk * 4 + 2);
            l2_step(_mm_shuffle_epi32(v, _MM_SHUFFLE(3, 3, 3, 3)), blk * 4 + 3);
        }
        for (int g = 0; g < 8; g += 2) {
            __m128i p = _mm_packs_epi32(_mm_srai_epi32(lv[g], 6), _mm_srai_epi32(lv[g + 1], 6));
            p = _mm_min_epi16(_mm_max_epi16(p, vzero), v127);
            __m128i sq = _mm_srli_epi16(_mm_mullo_epi16(p, p), 7);
            acc3_v = _mm_add_epi32(acc3_v, _mm_madd_epi16(sq, _mm_load_si128(reinterpret_cast<const __m128i*>(w3i + h_off + g * 4))));
        }
    }

    __m128i s2  = _mm_add_epi32(acc3_v, _mm_shuffle_epi32(acc3_v, _MM_SHUFFLE(1, 0, 3, 2)));
    __m128i s1v = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
    int32_t acc3 = P11_B3[bkt] + (psqt_sum * 16) + _mm_cvtsi128_si32(s1v);
    return fast_sigmoid(static_cast<float>(acc3) * (VESPER4_LOGIT_SHARPEN * (1.0f / 8192.0f)));
}

#elif defined(TB_USE_NEON)
// 128-bit ARM64 NEON Fallback Path (100% Bit-Exact with Scalar Reference)
__attribute__((noinline)) inline float eval_prob(const State& __restrict st, bool smooth_endgame) {
    if (__builtin_expect(st.terminal != 0, 0)) return eval_terminal(st, smooth_endgame);

    const uint64_t own0 = st.own[0], own1 = st.own[1];
    const int p0 = st.pos[0], p1 = st.pos[1];
    const int r0 = CELL_R[p0], c0 = CELL_C[p0];
    const int r1 = CELL_R[p1], c1 = CELL_C[p1];
    const int bkt = std::min(P11_BKT - 1, std::max(0, static_cast<int>(st.turn) / 10));
    const int16_t* __restrict psqt_b = PSQT_BKT[bkt];

    const uint32_t r0_0 = static_cast<uint32_t>((own0 >>  0) & 0x7FU);
    const uint32_t r0_1 = static_cast<uint32_t>((own0 >>  7) & 0x7FU);
    const uint32_t r0_2 = static_cast<uint32_t>((own0 >> 14) & 0x7FU);
    const uint32_t r0_3 = static_cast<uint32_t>((own0 >> 21) & 0x7FU);
    const uint32_t r0_4 = static_cast<uint32_t>((own0 >> 28) & 0x7FU);
    const uint32_t r0_5 = static_cast<uint32_t>((own0 >> 35) & 0x7FU);
    const uint32_t r0_6 = static_cast<uint32_t>((own0 >> 42) & 0x7FU);

    const uint32_t r1_0 = static_cast<uint32_t>((own1 >>  0) & 0x7FU);
    const uint32_t r1_1 = static_cast<uint32_t>((own1 >>  7) & 0x7FU);
    const uint32_t r1_2 = static_cast<uint32_t>((own1 >> 14) & 0x7FU);
    const uint32_t r1_3 = static_cast<uint32_t>((own1 >> 21) & 0x7FU);
    const uint32_t r1_4 = static_cast<uint32_t>((own1 >> 28) & 0x7FU);
    const uint32_t r1_5 = static_cast<uint32_t>((own1 >> 35) & 0x7FU);
    const uint32_t r1_6 = static_cast<uint32_t>((own1 >> 42) & 0x7FU);

    const uint16_t ego_own0_p0 = extract_ego3x3_fast(own0, r0, c0);
    const uint16_t ego_own1_p0 = extract_ego3x3_fast(own1, r0, c0);
    const uint16_t ego_own1_p1 = extract_ego3x3_fast(own1, r1, c1);
    const uint16_t ego_own0_p1 = extract_ego3x3_fast(own0, r1, c1);

    alignas(16) float f[P11_N_SC];
    compute_48_scalar_features(st, f);

    alignas(16) uint8_t uqf[P11_N_SC];
    for (int k = 0; k < P11_N_SC; ++k) {
        int q = static_cast<int>(std::nearbyintf(f[k] * 32.0f));
        if (q < -63) q = -63;
        else if (q > 63) q = 63;
        uqf[k] = static_cast<uint8_t>(q + 64);
    }

    int32_t psqt_sum = static_cast<int32_t>(psqt_b[98 + p0]) + static_cast<int32_t>(psqt_b[147 + p1])
        + ROW_LUT_PSQT_OWN0[bkt][0][r0_0] + ROW_LUT_PSQT_OWN0[bkt][1][r0_1]
        + ROW_LUT_PSQT_OWN0[bkt][2][r0_2] + ROW_LUT_PSQT_OWN0[bkt][3][r0_3]
        + ROW_LUT_PSQT_OWN0[bkt][4][r0_4] + ROW_LUT_PSQT_OWN0[bkt][5][r0_5]
        + ROW_LUT_PSQT_OWN0[bkt][6][r0_6]
        + ROW_LUT_PSQT_OWN1[bkt][0][r1_0] + ROW_LUT_PSQT_OWN1[bkt][1][r1_1]
        + ROW_LUT_PSQT_OWN1[bkt][2][r1_2] + ROW_LUT_PSQT_OWN1[bkt][3][r1_3]
        + ROW_LUT_PSQT_OWN1[bkt][4][r1_4] + ROW_LUT_PSQT_OWN1[bkt][5][r1_5]
        + ROW_LUT_PSQT_OWN1[bkt][6][r1_6]
        + EGO_LUT_PSQT[bkt][0][ego_own0_p0] + EGO_LUT_PSQT[bkt][1][ego_own1_p0]
        + EGO_LUT_PSQT[bkt][2][ego_own1_p1] + EGO_LUT_PSQT[bkt][3][ego_own0_p1];

    int16x8_t a[16];
    for (int k = 0; k < 16; ++k) a[k] = vld1q_s16(P11_B_SP + k * 8);
    auto add_sp_vec = [&](const int16_t* ptr) __attribute__((always_inline)) {
        for (int k = 0; k < 16; ++k) a[k] = vaddq_s16(a[k], vld1q_s16(ptr + k * 8));
    };

    add_sp_vec(SP_SINGLE_I16[98 + p0]);
    add_sp_vec(SP_SINGLE_I16[147 + p1]);
    if (r0_0) add_sp_vec(ROW_LUT_OWN0[0][r0_0]);
    if (r0_1) add_sp_vec(ROW_LUT_OWN0[1][r0_1]);
    if (r0_2) add_sp_vec(ROW_LUT_OWN0[2][r0_2]);
    if (r0_3) add_sp_vec(ROW_LUT_OWN0[3][r0_3]);
    if (r0_4) add_sp_vec(ROW_LUT_OWN0[4][r0_4]);
    if (r0_5) add_sp_vec(ROW_LUT_OWN0[5][r0_5]);
    if (r0_6) add_sp_vec(ROW_LUT_OWN0[6][r0_6]);
    if (r1_0) add_sp_vec(ROW_LUT_OWN1[0][r1_0]);
    if (r1_1) add_sp_vec(ROW_LUT_OWN1[1][r1_1]);
    if (r1_2) add_sp_vec(ROW_LUT_OWN1[2][r1_2]);
    if (r1_3) add_sp_vec(ROW_LUT_OWN1[3][r1_3]);
    if (r1_4) add_sp_vec(ROW_LUT_OWN1[4][r1_4]);
    if (r1_5) add_sp_vec(ROW_LUT_OWN1[5][r1_5]);
    if (r1_6) add_sp_vec(ROW_LUT_OWN1[6][r1_6]);
    if (ego_own0_p0) add_sp_vec(EGO_LUT[0][ego_own0_p0]);
    if (ego_own1_p0) add_sp_vec(EGO_LUT[1][ego_own1_p0]);
    if (ego_own1_p1) add_sp_vec(EGO_LUT[2][ego_own1_p1]);
    if (ego_own0_p1) add_sp_vec(EGO_LUT[3][ego_own0_p1]);

    if (st.orb_mask) {
        uint64_t m = st.orb_mask;
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; add_sp_vec(SP_SINGLE_I16[196 + sq]); psqt_sum += psqt_b[196 + sq]; }
        uint16_t em0 = extract_ego3x3_fast(st.orb_mask, r0, c0);
        while (em0) { int b = __builtin_ctz(em0); em0 &= em0 - 1; add_sp_vec(SP_SINGLE_I16[410 + b]); psqt_sum += psqt_b[410 + b]; }
        uint16_t em1 = extract_ego3x3_fast(st.orb_mask, r1, c1);
        while (em1) { int b = __builtin_ctz(em1); em1 &= em1 - 1; add_sp_vec(SP_SINGLE_I16[446 + b]); psqt_sum += psqt_b[446 + b]; }
    }
    if (st.ovl_mask) {
        uint64_t m = st.ovl_mask;
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; add_sp_vec(SP_SINGLE_I16[245 + sq]); psqt_sum += psqt_b[245 + sq]; }
    }
    if (st.trap[0]) {
        uint64_t m = st.trap[0];
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; add_sp_vec(SP_SINGLE_I16[294 + sq]); psqt_sum += psqt_b[294 + sq]; }
        uint16_t em1 = extract_ego3x3_fast(st.trap[0], r1, c1);
        while (em1) { int b = __builtin_ctz(em1); em1 &= em1 - 1; add_sp_vec(SP_SINGLE_I16[455 + b]); psqt_sum += psqt_b[455 + b]; }
    }
    if (st.trap[1]) {
        uint64_t m = st.trap[1];
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; add_sp_vec(SP_SINGLE_I16[343 + sq]); psqt_sum += psqt_b[343 + sq]; }
        uint16_t em0 = extract_ego3x3_fast(st.trap[1], r0, c0);
        while (em0) { int b = __builtin_ctz(em0); em0 &= em0 - 1; add_sp_vec(SP_SINGLE_I16[419 + b]); psqt_sum += psqt_b[419 + b]; }
    }

    int16x8_t vz = vdupq_n_s16(0), v127 = vdupq_n_s16(127);
    uint8_t h1[P11_H1];
    for (int k = 0; k < 8; ++k) {
        int16x8_t c0v = vminq_s16(vmaxq_s16(a[k], vz), v127);
        int16x8_t c1v = vminq_s16(vmaxq_s16(a[k + 8], vz), v127);
        int16x8_t pr  = vshrq_n_s16(vmulq_s16(c0v, c1v), 7);
        vst1_u8(h1 + k * 8, vqmovun_s16(pr));
    }
    for (int h = 0; h < P11_H_SC; ++h) {
        int32_t acc = P11_B_SC1_ADJ[h];
        for (int k = 0; k < P11_N_SC; ++k) acc += static_cast<int32_t>(uqf[k]) * static_cast<int32_t>(P11_W_SC1[h][k]);
        int c = std::max(0, std::min(127, acc >> 4));
        h1[P11_H_SP + h] = static_cast<uint8_t>((c * c) >> 7);
    }
    uint8_t h2a[P12_H2A];
    for (int h = 0; h < P12_H2A; ++h) {
        int32_t acc = P12_B2A[h];
        for (int k = 0; k < P11_H1; ++k) acc += static_cast<int32_t>(h1[k]) * static_cast<int32_t>(P12_W2A[h][k]);
        int c = std::max(0, std::min(127, acc >> 6));
        int raw = (c * c) >> 7;
        const int sk_idx = (h < 32) ? h : ((h < 48) ? (64 + h - 32) : ((h < 80) ? (32 + h - 48) : (80 + h - 80)));
        h2a[h] = static_cast<uint8_t>((raw + static_cast<int>(h1[sk_idx]) + 1) >> 1);
    }
    uint8_t h2[P11_H2];
    for (int h = 0; h < P11_H2; ++h) {
        int32_t acc = P11_B2[h];
        for (int k = 0; k < P12_H2A; ++k) acc += static_cast<int32_t>(h2a[k]) * static_cast<int32_t>(P11_W2[h][k]);
        int c = std::max(0, std::min(127, acc >> 6));
        h2[h] = static_cast<uint8_t>((c * c) >> 7);
    }
    int32_t acc3 = P11_B3[bkt] + (psqt_sum * 16);
    for (int k = 0; k < P11_H2; ++k) acc3 += static_cast<int32_t>(h2[k]) * static_cast<int32_t>(P11_W3[bkt][k]);
    return fast_sigmoid(static_cast<float>(acc3) * (VESPER4_LOGIT_SHARPEN * (1.0f / 8192.0f)));
}

#else
// Pure Scalar Reference Path (Zero SIMD, 100% Portable & Bit-Exact)
__attribute__((noinline)) inline float eval_prob(const State& __restrict st, bool smooth_endgame) {
    if (__builtin_expect(st.terminal != 0, 0)) return eval_terminal(st, smooth_endgame);

    alignas(32) float f[P11_N_SC];
    compute_48_scalar_features(st, f);

    uint8_t uqf[P11_N_SC];
    for (int k = 0; k < P11_N_SC; ++k) {
        int q = static_cast<int>(std::nearbyintf(f[k] * 32.0f));
        if (q < -63) q = -63;
        else if (q > 63) q = 63;
        uqf[k] = static_cast<uint8_t>(q + 64);
    }

    const int p0 = st.pos[0], p1 = st.pos[1];
    const int r0 = CELL_R[p0], c0 = CELL_C[p0];
    const int r1 = CELL_R[p1], c1 = CELL_C[p1];
    const int bkt = std::min(P11_BKT - 1, std::max(0, static_cast<int>(st.turn) / 10));
    const int16_t* __restrict psqt_b = PSQT_BKT[bkt];

    int16_t acc_sp[P11_H_SP_IN];
    for (int h = 0; h < P11_H_SP_IN; ++h) acc_sp[h] = P11_B_SP[h];
    int32_t psqt_sum = 0;

    auto add_idx = [&](int idx) {
        const int8_t* row = P11_W_SP[idx];
        for (int h = 0; h < P11_H_SP_IN; ++h) acc_sp[h] += static_cast<int16_t>(row[h]);
        psqt_sum += static_cast<int32_t>(psqt_b[idx]);
    };
    auto add_bb = [&](uint64_t bb, int base) {
        while (bb) { int sq = __builtin_ctzll(bb); bb &= bb - 1; add_idx(base + sq); }
    };
    auto add_m9 = [&](uint16_t m9, int base) {
        while (m9) { int b = __builtin_ctz(m9); m9 &= m9 - 1; add_idx(base + b); }
    };

    add_bb(st.own[0], 0);
    add_bb(st.own[1], 49);
    add_idx(98 + p0);
    add_idx(147 + p1);
    if (st.orb_mask) {
        add_bb(st.orb_mask, 196);
        add_m9(extract_ego3x3_fast(st.orb_mask, r0, c0), 410);
        add_m9(extract_ego3x3_fast(st.orb_mask, r1, c1), 446);
    }
    if (st.ovl_mask) add_bb(st.ovl_mask, 245);
    if (st.trap[0]) {
        add_bb(st.trap[0], 294);
        add_m9(extract_ego3x3_fast(st.trap[0], r1, c1), 455);
    }
    if (st.trap[1]) {
        add_bb(st.trap[1], 343);
        add_m9(extract_ego3x3_fast(st.trap[1], r0, c0), 419);
    }
    add_m9(extract_ego3x3_fast(st.own[0], r0, c0), 392);
    add_m9(extract_ego3x3_fast(st.own[1], r0, c0), 401);
    add_m9(extract_ego3x3_fast(st.own[1], r1, c1), 428);
    add_m9(extract_ego3x3_fast(st.own[0], r1, c1), 437);

    uint8_t h1[P11_H1];
    for (int h = 0; h < P11_H_SP; ++h) {
        int a = std::max(0, std::min(127, static_cast<int>(acc_sp[h])));
        int b = std::max(0, std::min(127, static_cast<int>(acc_sp[h + P11_H_SP])));
        h1[h] = static_cast<uint8_t>((a * b) >> 7);
    }
    for (int h = 0; h < P11_H_SC; ++h) {
        int32_t acc = P11_B_SC1_ADJ[h];
        for (int k = 0; k < P11_N_SC; ++k) acc += static_cast<int32_t>(uqf[k]) * static_cast<int32_t>(P11_W_SC1[h][k]);
        int c = std::max(0, std::min(127, acc >> 4));
        h1[P11_H_SP + h] = static_cast<uint8_t>((c * c) >> 7);
    }
    uint8_t h2a[P12_H2A];
    for (int h = 0; h < P12_H2A; ++h) {
        int32_t acc = P12_B2A[h];
        for (int k = 0; k < P11_H1; ++k) acc += static_cast<int32_t>(h1[k]) * static_cast<int32_t>(P12_W2A[h][k]);
        int c = std::max(0, std::min(127, acc >> 6));
        int raw = (c * c) >> 7;
        const int sk_idx = (h < 32) ? h : ((h < 48) ? (64 + h - 32) : ((h < 80) ? (32 + h - 48) : (80 + h - 80)));
        h2a[h] = static_cast<uint8_t>((raw + static_cast<int>(h1[sk_idx]) + 1) >> 1);
    }
    uint8_t h2[P11_H2];
    for (int h = 0; h < P11_H2; ++h) {
        int32_t acc = P11_B2[h];
        for (int k = 0; k < P12_H2A; ++k) acc += static_cast<int32_t>(h2a[k]) * static_cast<int32_t>(P11_W2[h][k]);
        int c = std::max(0, std::min(127, acc >> 6));
        h2[h] = static_cast<uint8_t>((c * c) >> 7);
    }
    int32_t acc3 = P11_B3[bkt] + (psqt_sum * 16);
    for (int k = 0; k < P11_H2; ++k) acc3 += static_cast<int32_t>(h2[k]) * static_cast<int32_t>(P11_W3[bkt][k]);
    return fast_sigmoid(static_cast<float>(acc3) * (VESPER4_LOGIT_SHARPEN * (1.0f / 8192.0f)));
}
#endif

#endif
} // namespace v37_st
