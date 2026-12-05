#pragma once
// V3.7 Super-Teacher Core — Part 04: Value Network AVX-512 VNNI Kernel
namespace v37_st {
#if defined(TB_USE_AVX512_VNNI)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#pragma GCC diagnostic ignored "-Wuninitialized"
#endif
// Hybrid AVX2-Spatial (8xYMM, 18.41 ns) + AVX-512-VNNI-MLP (vpdpbusd, 49.76 ns, 100% Bit-Exact)
__attribute__((noinline)) inline float eval_prob(const State& __restrict st, bool smooth_endgame) {
    if (__builtin_expect(st.terminal != 0, 0)) return eval_terminal(st, smooth_endgame);

    const uint64_t own0 = st.own[0], own1 = st.own[1];
    const int p0 = st.pos[0], p1 = st.pos[1];
    const int c0 = CELL_C[p0], c1 = CELL_C[p1];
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

    const uint16_t ego_own0_p0 = extract_ego3x3_branchless(own0, p0, c0);
    const uint16_t ego_own1_p0 = extract_ego3x3_branchless(own1, p0, c0);
    const uint16_t ego_own1_p1 = extract_ego3x3_branchless(own1, p1, c1);
    const uint16_t ego_own0_p1 = extract_ego3x3_branchless(own0, p1, c1);

    if (ego_own0_p0) { __builtin_prefetch(EGO_LUT[0][ego_own0_p0], 0, 3); __builtin_prefetch(EGO_LUT[0][ego_own0_p0] + 64, 0, 3); }
    if (ego_own1_p0) { __builtin_prefetch(EGO_LUT[1][ego_own1_p0], 0, 3); __builtin_prefetch(EGO_LUT[1][ego_own1_p0] + 64, 0, 3); }
    if (ego_own1_p1) { __builtin_prefetch(EGO_LUT[2][ego_own1_p1], 0, 3); __builtin_prefetch(EGO_LUT[2][ego_own1_p1] + 64, 0, 3); }
    if (ego_own0_p1) { __builtin_prefetch(EGO_LUT[3][ego_own0_p1], 0, 3); __builtin_prefetch(EGO_LUT[3][ego_own0_p1] + 64, 0, 3); }

    alignas(64) float f[P11_N_SC];
    compute_48_scalar_features(st, f);

    // 1. AVX-512 Symmetric Scalar Quantize (SYM_Q: round-to-even, clamp [-63,63], +64)
    alignas(64) uint32_t uqf_u32[12];
    {
        const __m512  v32  = _mm512_set1_ps(32.0f);
        const __m512i vmin = _mm512_set1_epi32(-63);
        const __m512i vmax = _mm512_set1_epi32(63);
        const __m512i v64  = _mm512_set1_epi32(64);
        auto q16 = [&](const float* src) __attribute__((always_inline)) -> __m128i {
            __m512i qi = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(src), v32));
            qi = _mm512_add_epi32(_mm512_min_epi32(_mm512_max_epi32(qi, vmin), vmax), v64);
            return _mm512_cvtusepi32_epi8(qi);
        };
        _mm_store_si128(reinterpret_cast<__m128i*>(uqf_u32 + 0), q16(f +  0));
        _mm_store_si128(reinterpret_cast<__m128i*>(uqf_u32 + 4), q16(f + 16));
        _mm_store_si128(reinterpret_cast<__m128i*>(uqf_u32 + 8), q16(f + 32));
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

    // 2. P12-Fast AVX-512 4xZMM Spatial Accumulator (80 insns vs 160 for 8xYMM, 0-LSB Bit-Exact)
    __m512i z0 = _mm512_load_si512(HOT_L1.B_SP_512 +  0);
    __m512i z1 = _mm512_load_si512(HOT_L1.B_SP_512 + 32);
    __m512i z2 = _mm512_load_si512(HOT_L1.B_SP_512 + 64);
    __m512i z3 = _mm512_load_si512(HOT_L1.B_SP_512 + 96);

    auto add_sp_vec = [&](const int16_t* ptr) __attribute__((always_inline)) {
        z0 = _mm512_add_epi16(z0, _mm512_load_si512(ptr +  0));
        z1 = _mm512_add_epi16(z1, _mm512_load_si512(ptr + 32));
        z2 = _mm512_add_epi16(z2, _mm512_load_si512(ptr + 64));
        z3 = _mm512_add_epi16(z3, _mm512_load_si512(ptr + 96));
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
        uint16_t em0 = extract_ego3x3_branchless(st.orb_mask, p0, c0);
        while (em0) { int b = __builtin_ctz(em0); em0 &= em0 - 1; add_sp_vec(SP_SINGLE_I16[410 + b]); psqt_sum += psqt_b[410 + b]; }
        uint16_t em1 = extract_ego3x3_branchless(st.orb_mask, p1, c1);
        while (em1) { int b = __builtin_ctz(em1); em1 &= em1 - 1; add_sp_vec(SP_SINGLE_I16[446 + b]); psqt_sum += psqt_b[446 + b]; }
    }
    if (st.ovl_mask) {
        uint64_t m = st.ovl_mask;
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; add_sp_vec(SP_SINGLE_I16[245 + sq]); psqt_sum += psqt_b[245 + sq]; }
    }
    if (st.trap[0]) {
        uint64_t m = st.trap[0];
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; add_sp_vec(SP_SINGLE_I16[294 + sq]); psqt_sum += psqt_b[294 + sq]; }
        uint16_t em1 = extract_ego3x3_branchless(st.trap[0], p1, c1);
        while (em1) { int b = __builtin_ctz(em1); em1 &= em1 - 1; add_sp_vec(SP_SINGLE_I16[455 + b]); psqt_sum += psqt_b[455 + b]; }
    }
    if (st.trap[1]) {
        uint64_t m = st.trap[1];
        while (m) { int sq = __builtin_ctzll(m); m &= m - 1; add_sp_vec(SP_SINGLE_I16[343 + sq]); psqt_sum += psqt_b[343 + sq]; }
        uint16_t em0 = extract_ego3x3_branchless(st.trap[1], p0, c0);
        while (em0) { int b = __builtin_ctz(em0); em0 &= em0 - 1; add_sp_vec(SP_SINGLE_I16[419 + b]); psqt_sum += psqt_b[419 + b]; }
    }

    const __m512i vzero = _mm512_setzero_si512();
    const __m512i v127_16 = _mm512_set1_epi16(127);
    const __m512i v127_32 = _mm512_set1_epi32(127);

    // 2-ZMM Pairwise Clipped Mul -> linear h1_sp_a(32B), h1_sp_b(32B), packed into h1_z0(64B)
    const __m512i p01 = _mm512_srli_epi16(_mm512_mullo_epi16(
        _mm512_min_epi16(_mm512_max_epi16(z0, vzero), v127_16),
        _mm512_min_epi16(_mm512_max_epi16(z2, vzero), v127_16)), 7);
    const __m512i p23 = _mm512_srli_epi16(_mm512_mullo_epi16(
        _mm512_min_epi16(_mm512_max_epi16(z1, vzero), v127_16),
        _mm512_min_epi16(_mm512_max_epi16(z3, vzero), v127_16)), 7);

    const __m256i h1_sp_a = _mm256_permute4x64_epi64(
        _mm256_packus_epi16(_mm512_castsi512_si256(p01), _mm512_extracti64x4_epi64(p01, 1)), 0xD8);
    const __m256i h1_sp_b = _mm256_permute4x64_epi64(
        _mm256_packus_epi16(_mm512_castsi512_si256(p23), _mm512_extracti64x4_epi64(p23, 1)), 0xD8);
    const __m512i h1_z0 = _mm512_inserti64x4(_mm512_castsi256_si512(h1_sp_a), h1_sp_b, 1);

    // 3. Scalar Layer 1: AVX-512 VNNI (2 ZMMs, 24 vpdpbusd, kept register-resident in h1_z1)
    __m512i sc0 = _mm512_load_si512(HOT_L1.B_SC1_512 +  0);
    __m512i sc1 = _mm512_load_si512(HOT_L1.B_SC1_512 + 16);
    #pragma GCC unroll 4
    for (int k = 0; k < 12; ++k) {
        const __m512i x = _mm512_set1_epi32(static_cast<int32_t>(uqf_u32[k]));
        const int8_t* wk = HOT_L1.W_SC1_512[k];
        sc0 = _mm512_dpbusd_epi32(sc0, x, _mm512_load_si512(wk +  0));
        sc1 = _mm512_dpbusd_epi32(sc1, x, _mm512_load_si512(wk + 64));
    }
    auto screlu_shift_512 = [&](__m512i v, int sh) __attribute__((always_inline)) -> __m512i {
        __m512i cl = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(v, sh), vzero), v127_32);
        return _mm512_srli_epi32(_mm512_mullo_epi32(cl, cl), 7);
    };
    const __m128i h1_sc_a = _mm512_cvtusepi32_epi8(screlu_shift_512(sc0, 4));
    const __m128i h1_sc_b = _mm512_cvtusepi32_epi8(screlu_shift_512(sc1, 4));
    const __m512i h1_z1   = _mm512_castsi256_si512(_mm256_inserti128_si256(_mm256_castsi128_si256(h1_sc_a), h1_sc_b, 1));

    // 4a. P12-Fast Layer 2a: 96 -> 96 (Branchless, Zero Stack STLF via vpermd register broadcast, L1d prefetch)
    __m512i a0_2a = _mm512_load_si512(HOT_L1.B2A_512 +  0);
    __m512i a1_2a = _mm512_load_si512(HOT_L1.B2A_512 + 16);
    __m512i a2_2a = _mm512_load_si512(HOT_L1.B2A_512 + 32);
    __m512i a3_2a = _mm512_load_si512(HOT_L1.B2A_512 + 48);
    __m512i a4_2a = _mm512_load_si512(HOT_L1.B2A_512 + 64);
    __m512i a5_2a = _mm512_load_si512(HOT_L1.B2A_512 + 80);

    #pragma GCC unroll 4
    for (int k = 0; k < 16; ++k) {
        if ((k & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(HOT_L1.W2A_512[k + 2]), _MM_HINT_T0);
        const __m512i x = _mm512_permutexvar_epi32(_mm512_set1_epi32(k), h1_z0);
        const int8_t* wk = HOT_L1.W2A_512[k];
        a0_2a = _mm512_dpbusd_epi32(a0_2a, x, _mm512_load_si512(wk +   0));
        a1_2a = _mm512_dpbusd_epi32(a1_2a, x, _mm512_load_si512(wk +  64));
        a2_2a = _mm512_dpbusd_epi32(a2_2a, x, _mm512_load_si512(wk + 128));
        a3_2a = _mm512_dpbusd_epi32(a3_2a, x, _mm512_load_si512(wk + 192));
        a4_2a = _mm512_dpbusd_epi32(a4_2a, x, _mm512_load_si512(wk + 256));
        a5_2a = _mm512_dpbusd_epi32(a5_2a, x, _mm512_load_si512(wk + 320));
    }
    #pragma GCC unroll 4
    for (int k = 0; k < 8; ++k) {
        const __m512i x = _mm512_permutexvar_epi32(_mm512_set1_epi32(k), h1_z1);
        const int8_t* wk = HOT_L1.W2A_512[16 + k];
        a0_2a = _mm512_dpbusd_epi32(a0_2a, x, _mm512_load_si512(wk +   0));
        a1_2a = _mm512_dpbusd_epi32(a1_2a, x, _mm512_load_si512(wk +  64));
        a2_2a = _mm512_dpbusd_epi32(a2_2a, x, _mm512_load_si512(wk + 128));
        a3_2a = _mm512_dpbusd_epi32(a3_2a, x, _mm512_load_si512(wk + 192));
        a4_2a = _mm512_dpbusd_epi32(a4_2a, x, _mm512_load_si512(wk + 256));
        a5_2a = _mm512_dpbusd_epi32(a5_2a, x, _mm512_load_si512(wk + 320));
    }

    // 2-op Vectorized Z2-Equivariant Residual Skip (ZMM + YMM pavgb, 100% Register-Resident in h2a_z0 / h2a_z1!)
    __m512i h2a_raw_0 = _mm512_castsi128_si512(_mm512_cvtusepi32_epi8(screlu_shift_512(a0_2a, 6)));
    h2a_raw_0 = _mm512_inserti32x4(h2a_raw_0, _mm512_cvtusepi32_epi8(screlu_shift_512(a1_2a, 6)), 1);
    h2a_raw_0 = _mm512_inserti32x4(h2a_raw_0, _mm512_cvtusepi32_epi8(screlu_shift_512(a2_2a, 6)), 2);
    h2a_raw_0 = _mm512_inserti32x4(h2a_raw_0, _mm512_cvtusepi32_epi8(screlu_shift_512(a3_2a, 6)), 3);

    __m256i h2a_raw_1 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm512_cvtusepi32_epi8(screlu_shift_512(a4_2a, 6))),
        _mm512_cvtusepi32_epi8(screlu_shift_512(a5_2a, 6)), 1);

    __m512i h1_skip_0 = _mm512_castsi256_si512(h1_sp_a);
    h1_skip_0 = _mm512_inserti32x4(h1_skip_0, h1_sc_a, 2);
    h1_skip_0 = _mm512_inserti32x4(h1_skip_0, _mm256_castsi256_si128(h1_sp_b), 3);
    const __m256i h1_skip_1 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm256_extracti128_si256(h1_sp_b, 1)), h1_sc_b, 1);

    const __m512i h2a_z0 = _mm512_avg_epu8(h2a_raw_0, h1_skip_0);
    const __m512i h2a_z1 = _mm512_castsi256_si512(_mm256_avg_epu8(h2a_raw_1, h1_skip_1));

    // 4b. P12-Fast Layer 2b: 96 -> 64 (Branchless, Zero Stack STLF via vpermd register broadcast)
    __m512i l0 = _mm512_load_si512(HOT_L1.B2_512 +  0);
    __m512i l1 = _mm512_load_si512(HOT_L1.B2_512 + 16);
    __m512i l2 = _mm512_load_si512(HOT_L1.B2_512 + 32);
    __m512i l3 = _mm512_load_si512(HOT_L1.B2_512 + 48);

    #pragma GCC unroll 4
    for (int k = 0; k < 16; ++k) {
        if ((k & 1) == 0) _mm_prefetch(reinterpret_cast<const char*>(HOT_L1.W2_512[k + 2]), _MM_HINT_T0);
        const __m512i x = _mm512_permutexvar_epi32(_mm512_set1_epi32(k), h2a_z0);
        const int8_t* wk = HOT_L1.W2_512[k];
        l0 = _mm512_dpbusd_epi32(l0, x, _mm512_load_si512(wk +   0));
        l1 = _mm512_dpbusd_epi32(l1, x, _mm512_load_si512(wk +  64));
        l2 = _mm512_dpbusd_epi32(l2, x, _mm512_load_si512(wk + 128));
        l3 = _mm512_dpbusd_epi32(l3, x, _mm512_load_si512(wk + 192));
    }
    #pragma GCC unroll 4
    for (int k = 0; k < 8; ++k) {
        const __m512i x = _mm512_permutexvar_epi32(_mm512_set1_epi32(k), h2a_z1);
        const int8_t* wk = HOT_L1.W2_512[16 + k];
        l0 = _mm512_dpbusd_epi32(l0, x, _mm512_load_si512(wk +   0));
        l1 = _mm512_dpbusd_epi32(l1, x, _mm512_load_si512(wk +  64));
        l2 = _mm512_dpbusd_epi32(l2, x, _mm512_load_si512(wk + 128));
        l3 = _mm512_dpbusd_epi32(l3, x, _mm512_load_si512(wk + 192));
    }

    l0 = screlu_shift_512(l0, 6);
    l1 = screlu_shift_512(l1, 6);
    l2 = screlu_shift_512(l2, 6);
    l3 = screlu_shift_512(l3, 6);

    __m512i v_h2 = _mm512_castsi128_si512(_mm512_cvtusepi32_epi8(l0));
    v_h2 = _mm512_inserti32x4(v_h2, _mm512_cvtusepi32_epi8(l1), 1);
    v_h2 = _mm512_inserti32x4(v_h2, _mm512_cvtusepi32_epi8(l2), 2);
    v_h2 = _mm512_inserti32x4(v_h2, _mm512_cvtusepi32_epi8(l3), 3);

    // 5. Output L3: Single vpdpbusd + reduce_add
    __m512i o = _mm512_dpbusd_epi32(vzero, v_h2, _mm512_load_si512(HOT_L1.W3_512[bkt]));
    int32_t acc3 = HOT_L1.B3_512[bkt] + (psqt_sum * 16) + _mm512_reduce_add_epi32(o);
    return fast_sigmoid(static_cast<float>(acc3) * (VESPER4_LOGIT_SHARPEN * (1.0f / 8192.0f)));
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif


#endif
} // namespace v37_st
