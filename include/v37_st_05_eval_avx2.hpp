#pragma once
// V3.7 Super-Teacher Core — Part 05: Value Network AVX2 Kernel
namespace v37_st {
#if !defined(TB_USE_AVX512_VNNI) && defined(TB_USE_AVX2)
__attribute__((always_inline)) inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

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

    alignas(32) float f[P11_N_SC];
    compute_48_scalar_features(st, f);

    alignas(32) uint32_t uqf_u32[12];
    {
        const __m256  v32  = _mm256_set1_ps(32.0f);
        const __m256i vmin = _mm256_set1_epi32(-63);
        const __m256i vmax = _mm256_set1_epi32(63);
        const __m256i v64  = _mm256_set1_epi32(64);
        auto q8 = [&](const float* src) __attribute__((always_inline)) -> __m256i {
            __m256i qi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(src), v32));
            return _mm256_add_epi32(_mm256_min_epi32(_mm256_max_epi32(qi, vmin), vmax), v64);
        };
        auto pack16 = [&](__m256i a, __m256i b) __attribute__((always_inline)) -> __m128i {
            __m128i pa = _mm_packus_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
            __m128i pb = _mm_packus_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
            return _mm_packus_epi16(pa, pb);
        };
        _mm_store_si128(reinterpret_cast<__m128i*>(uqf_u32 + 0), pack16(q8(f +  0), q8(f +  8)));
        _mm_store_si128(reinterpret_cast<__m128i*>(uqf_u32 + 4), pack16(q8(f + 16), q8(f + 24)));
        _mm_store_si128(reinterpret_cast<__m128i*>(uqf_u32 + 8), pack16(q8(f + 32), q8(f + 40)));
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

    __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SP +   0));
    __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SP +  16));
    __m256i a2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SP +  32));
    __m256i a3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SP +  48));
    __m256i a4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SP +  64));
    __m256i a5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SP +  80));
    __m256i a6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SP +  96));
    __m256i a7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SP + 112));

    auto add_sp_vec = [&](const int16_t* ptr) __attribute__((always_inline)) {
        a0 = _mm256_add_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr +   0)));
        a1 = _mm256_add_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr +  16)));
        a2 = _mm256_add_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr +  32)));
        a3 = _mm256_add_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr +  48)));
        a4 = _mm256_add_epi16(a4, _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr +  64)));
        a5 = _mm256_add_epi16(a5, _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr +  80)));
        a6 = _mm256_add_epi16(a6, _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr +  96)));
        a7 = _mm256_add_epi16(a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + 112)));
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

    const __m256i vzero = _mm256_setzero_si256();
    const __m256i v127  = _mm256_set1_epi16(127);
    const __m256i vones = _mm256_set1_epi16(1);

    __m256i p0v = _mm256_srli_epi16(_mm256_mullo_epi16(
        _mm256_min_epi16(_mm256_max_epi16(a0, vzero), v127),
        _mm256_min_epi16(_mm256_max_epi16(a4, vzero), v127)), 7);
    __m256i p1v = _mm256_srli_epi16(_mm256_mullo_epi16(
        _mm256_min_epi16(_mm256_max_epi16(a1, vzero), v127),
        _mm256_min_epi16(_mm256_max_epi16(a5, vzero), v127)), 7);
    __m256i p2v = _mm256_srli_epi16(_mm256_mullo_epi16(
        _mm256_min_epi16(_mm256_max_epi16(a2, vzero), v127),
        _mm256_min_epi16(_mm256_max_epi16(a6, vzero), v127)), 7);
    __m256i p3v = _mm256_srli_epi16(_mm256_mullo_epi16(
        _mm256_min_epi16(_mm256_max_epi16(a3, vzero), v127),
        _mm256_min_epi16(_mm256_max_epi16(a7, vzero), v127)), 7);

    alignas(32) uint32_t h1_u32[24];
    _mm256_store_si256(reinterpret_cast<__m256i*>(h1_u32 + 0), _mm256_permute4x64_epi64(_mm256_packus_epi16(p0v, p1v), 0xD8));
    _mm256_store_si256(reinterpret_cast<__m256i*>(h1_u32 + 8), _mm256_permute4x64_epi64(_mm256_packus_epi16(p2v, p3v), 0xD8));

    __m256i sc0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SC1_ADJ +  0));
    __m256i sc1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SC1_ADJ +  8));
    __m256i sc2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SC1_ADJ + 16));
    __m256i sc3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B_SC1_ADJ + 24));
    for (int k = 0; k < 12; ++k) {
        const __m256i x = _mm256_set1_epi32(static_cast<int32_t>(uqf_u32[k]));
        const int8_t* wk = W_SC1_T[k];
        sc0 = _mm256_add_epi32(sc0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk +  0))), vones));
        sc1 = _mm256_add_epi32(sc1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 32))), vones));
        sc2 = _mm256_add_epi32(sc2, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 64))), vones));
        sc3 = _mm256_add_epi32(sc3, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 96))), vones));
    }
    const __m256i v127_32 = _mm256_set1_epi32(127);
    auto screlu_shift = [&](__m256i v, int sh) __attribute__((always_inline)) -> __m256i {
        __m256i cl = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(v, sh), vzero), v127_32);
        return _mm256_srli_epi32(_mm256_mullo_epi32(cl, cl), 7);
    };
    sc0 = screlu_shift(sc0, 4); sc1 = screlu_shift(sc1, 4);
    sc2 = screlu_shift(sc2, 4); sc3 = screlu_shift(sc3, 4);

    const __m256i sc_lin_perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    _mm256_store_si256(reinterpret_cast<__m256i*>(h1_u32 + 16),
                       _mm256_permutevar8x32_epi32(_mm256_packus_epi16(_mm256_packus_epi32(sc0, sc1), _mm256_packus_epi32(sc2, sc3)), sc_lin_perm));

    // P12-DeepHead L2a (96->96, 3 passes of 32 outputs, 0 spills) + Z2 ResSkip
    alignas(32) uint32_t h2a_u32[24];
    for (int t = 0; t < 3; ++t) {
        const int off = t * 32;
        __m256i a0_t = _mm256_load_si256(reinterpret_cast<const __m256i*>(P12_B2A + off +  0));
        __m256i a1_t = _mm256_load_si256(reinterpret_cast<const __m256i*>(P12_B2A + off +  8));
        __m256i a2_t = _mm256_load_si256(reinterpret_cast<const __m256i*>(P12_B2A + off + 16));
        __m256i a3_t = _mm256_load_si256(reinterpret_cast<const __m256i*>(P12_B2A + off + 24));
        for (int k = 0; k < 24; ++k) {
            const uint32_t xv = h1_u32[k];
            if (!xv) continue;
            const __m256i x = _mm256_set1_epi32(static_cast<int32_t>(xv));
            const int8_t* wk = W2A_T_LIN[k] + off * 4;
            a0_t = _mm256_add_epi32(a0_t, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk +  0))), vones));
            a1_t = _mm256_add_epi32(a1_t, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 32))), vones));
            a2_t = _mm256_add_epi32(a2_t, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 64))), vones));
            a3_t = _mm256_add_epi32(a3_t, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 96))), vones));
        }
        a0_t = screlu_shift(a0_t, 6); a1_t = screlu_shift(a1_t, 6);
        a2_t = screlu_shift(a2_t, 6); a3_t = screlu_shift(a3_t, 6);
        __m256i packed = _mm256_permutevar8x32_epi32(
            _mm256_packus_epi16(_mm256_packus_epi32(a0_t, a1_t), _mm256_packus_epi32(a2_t, a3_t)), sc_lin_perm);
        _mm256_store_si256(reinterpret_cast<__m256i*>(h2a_u32 + t * 8), packed);
    }
    // Apply Z2-equivariant residual skip: h2a = pavgb(h2a_raw, [sp_A(32), sc_A(16), sp_B(32), sc_B(16)])
    _mm256_store_si256(reinterpret_cast<__m256i*>(h2a_u32 +  0), _mm256_avg_epu8(_mm256_load_si256(reinterpret_cast<const __m256i*>(h2a_u32 +  0)), _mm256_load_si256(reinterpret_cast<const __m256i*>(h1_u32 + 0))));
    _mm_store_si128   (reinterpret_cast<__m128i*>(h2a_u32 +  8), _mm_avg_epu8   (_mm_load_si128   (reinterpret_cast<const __m128i*>(h2a_u32 +  8)), _mm_load_si128   (reinterpret_cast<const __m128i*>(h1_u32 + 16))));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(h2a_u32 + 12), _mm256_avg_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(h2a_u32 + 12)), _mm256_load_si256(reinterpret_cast<const __m256i*>(h1_u32 + 8))));
    _mm_store_si128   (reinterpret_cast<__m128i*>(h2a_u32 + 20), _mm_avg_epu8   (_mm_load_si128   (reinterpret_cast<const __m128i*>(h2a_u32 + 20)), _mm_load_si128   (reinterpret_cast<const __m128i*>(h1_u32 + 20))));

    __m256i l0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B2 +  0));
    __m256i l1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B2 +  8));
    __m256i l2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B2 + 16));
    __m256i l3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B2 + 24));
    __m256i l4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B2 + 32));
    __m256i l5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B2 + 40));
    __m256i l6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B2 + 48));
    __m256i l7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(P11_B2 + 56));

    for (int k = 0; k < 24; ++k) {
        const uint32_t xv = h2a_u32[k];
        if (!xv) continue;
        const __m256i x = _mm256_set1_epi32(static_cast<int32_t>(xv));
        const int8_t* wk = W2_T_PERM[k];
        l0 = _mm256_add_epi32(l0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk +   0))), vones));
        l1 = _mm256_add_epi32(l1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk +  32))), vones));
        l2 = _mm256_add_epi32(l2, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk +  64))), vones));
        l3 = _mm256_add_epi32(l3, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk +  96))), vones));
        l4 = _mm256_add_epi32(l4, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 128))), vones));
        l5 = _mm256_add_epi32(l5, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 160))), vones));
        l6 = _mm256_add_epi32(l6, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 192))), vones));
        l7 = _mm256_add_epi32(l7, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(reinterpret_cast<const __m256i*>(wk + 224))), vones));
    }

    l0 = screlu_shift(l0, 6); l1 = screlu_shift(l1, 6);
    l2 = screlu_shift(l2, 6); l3 = screlu_shift(l3, 6);
    l4 = screlu_shift(l4, 6); l5 = screlu_shift(l5, 6);
    l6 = screlu_shift(l6, 6); l7 = screlu_shift(l7, 6);

    __m256i v_h2_0 = _mm256_packus_epi16(_mm256_packus_epi32(l0, l1), _mm256_packus_epi32(l2, l3));
    __m256i v_h2_1 = _mm256_packus_epi16(_mm256_packus_epi32(l4, l5), _mm256_packus_epi32(l6, l7));

    const int8_t* w3b = W3_PERM[bkt];
    __m256i o0 = _mm256_madd_epi16(_mm256_maddubs_epi16(v_h2_0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3b +  0))), vones);
    __m256i o1 = _mm256_madd_epi16(_mm256_maddubs_epi16(v_h2_1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w3b + 32))), vones);
    int32_t acc3 = P11_B3[bkt] + (psqt_sum * 16) + hsum_epi32_avx2(_mm256_add_epi32(o0, o1));
    return fast_sigmoid(static_cast<float>(acc3) * (VESPER4_LOGIT_SHARPEN * (1.0f / 8192.0f)));
}


#endif
} // namespace v37_st
