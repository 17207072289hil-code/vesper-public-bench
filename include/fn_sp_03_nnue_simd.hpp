#pragma once
namespace vesper5::nnue {
namespace simd {

// -----------------------------------------------------------------------------
// 7.1 Spatial Accumulator Delta Update: acc[0..127] += / -= int8_row[0..127]
//     4x ZMM on AVX-512; zero overflow (|acc| < 8500).
// -----------------------------------------------------------------------------
V5G2_ALWAYS_INLINE void acc_add_i8_128(int16_t* V5G2_RESTRICT acc,
                                       const int8_t* V5G2_RESTRICT row) noexcept {
#if defined(V5G2_ISA_AVX512)
    __m512i a0 = _mm512_load_si512(acc);
    __m512i a1 = _mm512_load_si512(acc + 32);
    __m512i a2 = _mm512_load_si512(acc + 64);
    __m512i a3 = _mm512_load_si512(acc + 96);
    __m512i w0 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row)));
    __m512i w1 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
    __m512i w2 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 64)));
    __m512i w3 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 96)));
    _mm512_store_si512(acc,      _mm512_add_epi16(a0, w0));
    _mm512_store_si512(acc + 32, _mm512_add_epi16(a1, w1));
    _mm512_store_si512(acc + 64, _mm512_add_epi16(a2, w2));
    _mm512_store_si512(acc + 96, _mm512_add_epi16(a3, w3));
#elif defined(V5G2_ISA_AVX2)
    for (int i = 0; i < 128; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i w = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(row + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, w));
    }
#elif defined(V5G2_ISA_SSE2)
    const __m128i zero = _mm_setzero_si128();
    for (int i = 0; i < 128; i += 16) {
        __m128i w8   = _mm_load_si128(reinterpret_cast<const __m128i*>(row + i));
        __m128i sign = _mm_cmpgt_epi8(zero, w8);
        __m128i wlo  = _mm_unpacklo_epi8(w8, sign);
        __m128i whi  = _mm_unpackhi_epi8(w8, sign);
        __m128i alo  = _mm_load_si128(reinterpret_cast<const __m128i*>(acc + i));
        __m128i ahi  = _mm_load_si128(reinterpret_cast<const __m128i*>(acc + i + 8));
        _mm_store_si128(reinterpret_cast<__m128i*>(acc + i),     _mm_add_epi16(alo, wlo));
        _mm_store_si128(reinterpret_cast<__m128i*>(acc + i + 8), _mm_add_epi16(ahi, whi));
    }
#else
    for (int i = 0; i < 128; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] + static_cast<int16_t>(row[i]));
    }
#endif
}

V5G2_ALWAYS_INLINE void acc_sub_i8_128(int16_t* V5G2_RESTRICT acc,
                                       const int8_t* V5G2_RESTRICT row) noexcept {
#if defined(V5G2_ISA_AVX512)
    __m512i a0 = _mm512_load_si512(acc);
    __m512i a1 = _mm512_load_si512(acc + 32);
    __m512i a2 = _mm512_load_si512(acc + 64);
    __m512i a3 = _mm512_load_si512(acc + 96);
    __m512i w0 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row)));
    __m512i w1 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
    __m512i w2 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 64)));
    __m512i w3 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + 96)));
    _mm512_store_si512(acc,      _mm512_sub_epi16(a0, w0));
    _mm512_store_si512(acc + 32, _mm512_sub_epi16(a1, w1));
    _mm512_store_si512(acc + 64, _mm512_sub_epi16(a2, w2));
    _mm512_store_si512(acc + 96, _mm512_sub_epi16(a3, w3));
#elif defined(V5G2_ISA_AVX2)
    for (int i = 0; i < 128; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i w = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(row + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi16(a, w));
    }
#elif defined(V5G2_ISA_SSE2)
    const __m128i zero = _mm_setzero_si128();
    for (int i = 0; i < 128; i += 16) {
        __m128i w8   = _mm_load_si128(reinterpret_cast<const __m128i*>(row + i));
        __m128i sign = _mm_cmpgt_epi8(zero, w8);
        __m128i wlo  = _mm_unpacklo_epi8(w8, sign);
        __m128i whi  = _mm_unpackhi_epi8(w8, sign);
        __m128i alo  = _mm_load_si128(reinterpret_cast<const __m128i*>(acc + i));
        __m128i ahi  = _mm_load_si128(reinterpret_cast<const __m128i*>(acc + i + 8));
        _mm_store_si128(reinterpret_cast<__m128i*>(acc + i),     _mm_sub_epi16(alo, wlo));
        _mm_store_si128(reinterpret_cast<__m128i*>(acc + i + 8), _mm_sub_epi16(ahi, whi));
    }
#else
    for (int i = 0; i < 128; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] - static_cast<int16_t>(row[i]));
    }
#endif
}

V5G2_ALWAYS_INLINE void acc_add_neutral_i8_128(int16_t* V5G2_RESTRICT acc0,
                                               int16_t* V5G2_RESTRICT acc1,
                                               const int8_t* V5G2_RESTRICT row) noexcept {
#if defined(V5G2_ISA_AVX512)
    for (int off = 0; off < 128; off += 64) {
        __m512i w0 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + off)));
        __m512i w1 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + off + 32)));
        _mm512_store_si512(acc0 + off,      _mm512_add_epi16(_mm512_load_si512(acc0 + off),      w0));
        _mm512_store_si512(acc0 + off + 32, _mm512_add_epi16(_mm512_load_si512(acc0 + off + 32), w1));
        _mm512_store_si512(acc1 + off,      _mm512_add_epi16(_mm512_load_si512(acc1 + off),      w0));
        _mm512_store_si512(acc1 + off + 32, _mm512_add_epi16(_mm512_load_si512(acc1 + off + 32), w1));
    }
#elif defined(V5G2_ISA_AVX2)
    for (int i = 0; i < 128; i += 16) {
        __m256i w  = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(row + i)));
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc0 + i));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc1 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc0 + i), _mm256_add_epi16(a0, w));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc1 + i), _mm256_add_epi16(a1, w));
    }
#elif defined(V5G2_ISA_SSE2)
    const __m128i zero = _mm_setzero_si128();
    for (int i = 0; i < 128; i += 16) {
        __m128i w8   = _mm_load_si128(reinterpret_cast<const __m128i*>(row + i));
        __m128i sign = _mm_cmpgt_epi8(zero, w8);
        __m128i wlo  = _mm_unpacklo_epi8(w8, sign);
        __m128i whi  = _mm_unpackhi_epi8(w8, sign);
        _mm_store_si128(reinterpret_cast<__m128i*>(acc0 + i),
                        _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc0 + i)), wlo));
        _mm_store_si128(reinterpret_cast<__m128i*>(acc0 + i + 8),
                        _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc0 + i + 8)), whi));
        _mm_store_si128(reinterpret_cast<__m128i*>(acc1 + i),
                        _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc1 + i)), wlo));
        _mm_store_si128(reinterpret_cast<__m128i*>(acc1 + i + 8),
                        _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc1 + i + 8)), whi));
    }
#else
    for (int i = 0; i < 128; ++i) {
        int16_t v = static_cast<int16_t>(row[i]);
        acc0[i] = static_cast<int16_t>(acc0[i] + v);
        acc1[i] = static_cast<int16_t>(acc1[i] + v);
    }
#endif
}

V5G2_ALWAYS_INLINE void acc_sub_neutral_i8_128(int16_t* V5G2_RESTRICT acc0,
                                               int16_t* V5G2_RESTRICT acc1,
                                               const int8_t* V5G2_RESTRICT row) noexcept {
#if defined(V5G2_ISA_AVX512)
    for (int off = 0; off < 128; off += 64) {
        __m512i w0 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + off)));
        __m512i w1 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + off + 32)));
        _mm512_store_si512(acc0 + off,      _mm512_sub_epi16(_mm512_load_si512(acc0 + off),      w0));
        _mm512_store_si512(acc0 + off + 32, _mm512_sub_epi16(_mm512_load_si512(acc0 + off + 32), w1));
        _mm512_store_si512(acc1 + off,      _mm512_sub_epi16(_mm512_load_si512(acc1 + off),      w0));
        _mm512_store_si512(acc1 + off + 32, _mm512_sub_epi16(_mm512_load_si512(acc1 + off + 32), w1));
    }
#elif defined(V5G2_ISA_AVX2)
    for (int i = 0; i < 128; i += 16) {
        __m256i w  = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(row + i)));
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc0 + i));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc1 + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc0 + i), _mm256_sub_epi16(a0, w));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc1 + i), _mm256_sub_epi16(a1, w));
    }
#elif defined(V5G2_ISA_SSE2)
    const __m128i zero = _mm_setzero_si128();
    for (int i = 0; i < 128; i += 16) {
        __m128i w8   = _mm_load_si128(reinterpret_cast<const __m128i*>(row + i));
        __m128i sign = _mm_cmpgt_epi8(zero, w8);
        __m128i wlo  = _mm_unpacklo_epi8(w8, sign);
        __m128i whi  = _mm_unpackhi_epi8(w8, sign);
        _mm_store_si128(reinterpret_cast<__m128i*>(acc0 + i),
                        _mm_sub_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc0 + i)), wlo));
        _mm_store_si128(reinterpret_cast<__m128i*>(acc0 + i + 8),
                        _mm_sub_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc0 + i + 8)), whi));
        _mm_store_si128(reinterpret_cast<__m128i*>(acc1 + i),
                        _mm_sub_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc1 + i)), wlo));
        _mm_store_si128(reinterpret_cast<__m128i*>(acc1 + i + 8),
                        _mm_sub_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc1 + i + 8)), whi));
    }
#else
    for (int i = 0; i < 128; ++i) {
        int16_t v = static_cast<int16_t>(row[i]);
        acc0[i] = static_cast<int16_t>(acc0[i] - v);
        acc1[i] = static_cast<int16_t>(acc1[i] - v);
    }
#endif
}

// -----------------------------------------------------------------------------
// 7.2 On-the-Fly Pos Add + Stockfish CReLU -> Pairwise Multiplication (128 -> 64)
//     t[i]   = acc[i] + pos_me[i] + pos_en[i]
//     out[i] = (clamp(t[i], 0, 127) * clamp(t[i + 64], 0, 127)) >> 7
// -----------------------------------------------------------------------------
V5G2_ALWAYS_INLINE void ft_pos_pairwise_128_to_64(const int16_t* V5G2_RESTRICT acc,
                                                  const int8_t* V5G2_RESTRICT pos_me,
                                                  const int8_t* V5G2_RESTRICT pos_en,
                                                  uint8_t* V5G2_RESTRICT out64) noexcept {
#if defined(V5G2_ISA_AVX512)
    const __m512i zero = _mm512_setzero_si512();
    const __m512i c127 = _mm512_set1_epi16(QA_MAX);

    for (int blk = 0; blk < 64; blk += 32) {
        __m512i lo = _mm512_load_si512(acc + blk);
        __m512i hi = _mm512_load_si512(acc + blk + 64);

        lo = _mm512_add_epi16(lo, _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(pos_me + blk))));
        lo = _mm512_add_epi16(lo, _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(pos_en + blk))));
        hi = _mm512_add_epi16(hi, _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(pos_me + blk + 64))));
        hi = _mm512_add_epi16(hi, _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(pos_en + blk + 64))));

        lo = _mm512_min_epi16(_mm512_max_epi16(lo, zero), c127);
        hi = _mm512_min_epi16(_mm512_max_epi16(hi, zero), c127);

        __m512i prod = _mm512_srli_epi16(_mm512_mullo_epi16(lo, hi), PAIR_SHIFT);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out64 + blk), _mm512_maskz_cvtepi16_epi8(0xFFFFFFFFu, prod));
    }

#elif defined(V5G2_ISA_AVX2)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i c127 = _mm256_set1_epi16(QA_MAX);

    auto calc16 = [&](int off) -> __m256i {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + off));
        a = _mm256_add_epi16(a, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(pos_me + off))));
        a = _mm256_add_epi16(a, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(pos_en + off))));
        return _mm256_min_epi16(_mm256_max_epi16(a, zero), c127);
    };

    for (int blk = 0; blk < 64; blk += 32) {
        __m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(calc16(blk),      calc16(blk + 64)), PAIR_SHIFT);
        __m256i p1 = _mm256_srli_epi16(_mm256_mullo_epi16(calc16(blk + 16), calc16(blk + 80)), PAIR_SHIFT);
        __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out64 + blk), packed);
    }

#elif defined(V5G2_ISA_SSE2)
    const __m128i zero = _mm_setzero_si128();
    const __m128i c127 = _mm_set1_epi16(QA_MAX);

    auto load_pos_i16 = [&](const int8_t* ptr, __m128i& out_lo, __m128i& out_hi) {
        __m128i v8   = _mm_load_si128(reinterpret_cast<const __m128i*>(ptr));
        __m128i sign = _mm_cmpgt_epi8(zero, v8);
        out_lo = _mm_unpacklo_epi8(v8, sign);
        out_hi = _mm_unpackhi_epi8(v8, sign);
    };

    for (int blk = 0; blk < 64; blk += 16) {
        __m128i m_lo0, m_lo1, e_lo0, e_lo1;
        __m128i m_hi0, m_hi1, e_hi0, e_hi1;
        load_pos_i16(pos_me + blk,      m_lo0, m_lo1);
        load_pos_i16(pos_en + blk,      e_lo0, e_lo1);
        load_pos_i16(pos_me + blk + 64, m_hi0, m_hi1);
        load_pos_i16(pos_en + blk + 64, e_hi0, e_hi1);

        __m128i a_lo0 = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc + blk)),      _mm_add_epi16(m_lo0, e_lo0));
        __m128i a_lo1 = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc + blk + 8)),  _mm_add_epi16(m_lo1, e_lo1));
        __m128i a_hi0 = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc + blk + 64)), _mm_add_epi16(m_hi0, e_hi0));
        __m128i a_hi1 = _mm_add_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(acc + blk + 72)), _mm_add_epi16(m_hi1, e_hi1));

        a_lo0 = _mm_min_epi16(_mm_max_epi16(a_lo0, zero), c127);
        a_lo1 = _mm_min_epi16(_mm_max_epi16(a_lo1, zero), c127);
        a_hi0 = _mm_min_epi16(_mm_max_epi16(a_hi0, zero), c127);
        a_hi1 = _mm_min_epi16(_mm_max_epi16(a_hi1, zero), c127);

        __m128i p0 = _mm_srli_epi16(_mm_mullo_epi16(a_lo0, a_hi0), PAIR_SHIFT);
        __m128i p1 = _mm_srli_epi16(_mm_mullo_epi16(a_lo1, a_hi1), PAIR_SHIFT);
        _mm_store_si128(reinterpret_cast<__m128i*>(out64 + blk), _mm_packus_epi16(p0, p1));
    }

#else
    for (int i = 0; i < 64; ++i) {
        int16_t lo = static_cast<int16_t>(acc[i]      + pos_me[i]      + pos_en[i]);
        int16_t hi = static_cast<int16_t>(acc[i + 64] + pos_me[i + 64] + pos_en[i + 64]);
        out64[i] = pairwise_i16_to_u8(lo, hi);
    }
#endif
}

// -----------------------------------------------------------------------------
// 7.3 Generic K4-Packed INT8 Linear Layer: out_i32[M] = bias[M] + W[K/4][M][4] * x[K]
//     4-byte blocked zero-skip (find_nnz style); 0-LSB bit-exact across 4 ISAs.
// -----------------------------------------------------------------------------
template <int K, int M>
V5G2_ALWAYS_INLINE void linear_u8_i8_k4(const uint8_t* V5G2_RESTRICT x,
                                        const int8_t (&w)[K / 4][M][4],
                                        const int32_t* V5G2_RESTRICT bias,
                                        int32_t* V5G2_RESTRICT out) noexcept {
    static_assert((K % 4) == 0, "K must be multiple of 4");
    static_assert((M % 16) == 0, "M must be multiple of 16");

#if defined(V5G2_ISA_AVX512)
    constexpr int N_VEC = M / 16;
    __m512i acc[N_VEC];
    if (bias != nullptr) {
        for (int n = 0; n < N_VEC; ++n) {
            acc[n] = _mm512_load_si512(bias + n * 16);
        }
    } else {
        for (int n = 0; n < N_VEC; ++n) {
            acc[n] = _mm512_setzero_si512();
        }
    }

  #if !V5G2_HAS_VNNI
    const __m512i ones16 = _mm512_set1_epi16(1);
  #endif

    for (int kg = 0; kg < K / 4; ++kg) {
        int32_t x4;
        std::memcpy(&x4, x + kg * 4, sizeof(int32_t));
        if (x4 == 0) continue;
        __m512i xv = _mm512_set1_epi32(x4);
        for (int n = 0; n < N_VEC; ++n) {
            __m512i wv = _mm512_load_si512(&w[kg][n * 16][0]);
  #if V5G2_HAS_VNNI
            acc[n] = _mm512_dpbusd_epi32(acc[n], xv, wv);
  #else
            __m512i p16 = _mm512_maddubs_epi16(xv, wv);
            acc[n] = _mm512_add_epi32(acc[n], _mm512_madd_epi16(p16, ones16));
  #endif
        }
    }
    for (int n = 0; n < N_VEC; ++n) {
        _mm512_store_si512(out + n * 16, acc[n]);
    }

#elif defined(V5G2_ISA_AVX2)
    constexpr int N_VEC = M / 8;
    __m256i acc[N_VEC];
    if (bias != nullptr) {
        for (int n = 0; n < N_VEC; ++n) {
            acc[n] = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + n * 8));
        }
    } else {
        for (int n = 0; n < N_VEC; ++n) {
            acc[n] = _mm256_setzero_si256();
        }
    }
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int kg = 0; kg < K / 4; ++kg) {
        int32_t x4;
        std::memcpy(&x4, x + kg * 4, sizeof(int32_t));
        if (x4 == 0) continue;
        __m256i xv = _mm256_set1_epi32(x4);
        for (int n = 0; n < N_VEC; ++n) {
            __m256i wv  = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w[kg][n * 8][0]));
            __m256i p16 = _mm256_maddubs_epi16(xv, wv);
            acc[n] = _mm256_add_epi32(acc[n], _mm256_madd_epi16(p16, ones16));
        }
    }
    for (int n = 0; n < N_VEC; ++n) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + n * 8), acc[n]);
    }

#elif defined(V5G2_ISA_SSE2)
    constexpr int N_GRP = M / 4;
    __m128i acc_lo[N_GRP];
    __m128i acc_hi[N_GRP];
    const __m128i zero = _mm_setzero_si128();
    for (int n = 0; n < N_GRP; ++n) {
        acc_lo[n] = zero;
        acc_hi[n] = zero;
    }

    for (int kg = 0; kg < K / 4; ++kg) {
        int32_t x4;
        std::memcpy(&x4, x + kg * 4, sizeof(int32_t));
        if (x4 == 0) continue;
        __m128i xv  = _mm_set1_epi32(x4);
        __m128i u16 = _mm_unpacklo_epi8(xv, zero);
        for (int n = 0; n < N_GRP; ++n) {
            __m128i w8   = _mm_load_si128(reinterpret_cast<const __m128i*>(&w[kg][n * 4][0]));
            __m128i sign = _mm_cmpgt_epi8(zero, w8);
            __m128i wlo  = _mm_unpacklo_epi8(w8, sign);
            __m128i whi  = _mm_unpackhi_epi8(w8, sign);
            acc_lo[n] = _mm_add_epi32(acc_lo[n], _mm_madd_epi16(u16, wlo));
            acc_hi[n] = _mm_add_epi32(acc_hi[n], _mm_madd_epi16(u16, whi));
        }
    }

    for (int n = 0; n < N_GRP; ++n) {
        __m128i even = _mm_castps_si128(_mm_shuffle_ps(
            _mm_castsi128_ps(acc_lo[n]), _mm_castsi128_ps(acc_hi[n]), _MM_SHUFFLE(2, 0, 2, 0)));
        __m128i odd  = _mm_castps_si128(_mm_shuffle_ps(
            _mm_castsi128_ps(acc_lo[n]), _mm_castsi128_ps(acc_hi[n]), _MM_SHUFFLE(3, 1, 3, 1)));
        __m128i sum  = _mm_add_epi32(even, odd);
        if (bias != nullptr) {
            sum = _mm_add_epi32(sum, _mm_load_si128(reinterpret_cast<const __m128i*>(bias + n * 4)));
        }
        _mm_store_si128(reinterpret_cast<__m128i*>(out + n * 4), sum);
    }

#else
    for (int m = 0; m < M; ++m) {
        out[m] = (bias != nullptr) ? bias[m] : 0;
    }
    for (int kg = 0; kg < K / 4; ++kg) {
        const int32_t x0 = x[kg * 4 + 0];
        const int32_t x1 = x[kg * 4 + 1];
        const int32_t x2 = x[kg * 4 + 2];
        const int32_t x3 = x[kg * 4 + 3];
        if ((x0 | x1 | x2 | x3) == 0) continue;
        for (int m = 0; m < M; ++m) {
            out[m] += x0 * static_cast<int32_t>(w[kg][m][0]) +
                      x1 * static_cast<int32_t>(w[kg][m][1]) +
                      x2 * static_cast<int32_t>(w[kg][m][2]) +
                      x3 * static_cast<int32_t>(w[kg][m][3]);
        }
    }
#endif
}

// -----------------------------------------------------------------------------
// 7.4 Vectorized SCReLU: out_u8[N] = (clamp(in_i32[i] >> SHIFT, 0, 127)^2) >> 7
// -----------------------------------------------------------------------------
template <int N, int SHIFT>
V5G2_ALWAYS_INLINE void screlu_i32_to_u8_vec(const int32_t* V5G2_RESTRICT in,
                                             uint8_t* V5G2_RESTRICT out) noexcept {
    static_assert((N % 32) == 0, "N must be multiple of 32");

#if defined(V5G2_ISA_AVX512)
    const __m512i z32  = _mm512_setzero_si512();
    const __m512i c127 = _mm512_set1_epi32(127);
    for (int i = 0; i < N; i += 32) {
        __m512i v0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_load_si512(in + i),      SHIFT), z32), c127);
        __m512i v1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_load_si512(in + i + 16), SHIFT), z32), c127);
        __m256i p0 = _mm512_cvtepi32_epi16(v0);
        __m256i p1 = _mm512_cvtepi32_epi16(v1);
        __m512i p  = _mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1);
        __m512i sq = _mm512_srli_epi16(_mm512_mullo_epi16(p, p), 7);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + i), _mm512_maskz_cvtepi16_epi8(0xFFFFFFFFu, sq));
    }

#elif defined(V5G2_ISA_AVX2)
    const __m256i z32  = _mm256_setzero_si256();
    const __m256i c127 = _mm256_set1_epi32(127);
    for (int i = 0; i < N; i += 32) {
        auto clamp8 = [&](int off) -> __m256i {
            __m256i v = _mm256_srai_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(in + off)), SHIFT);
            return _mm256_min_epi32(_mm256_max_epi32(v, z32), c127);
        };
        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(clamp8(i),      clamp8(i + 8)),  0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(clamp8(i + 16), clamp8(i + 24)), 0xD8);
        __m256i s01 = _mm256_srli_epi16(_mm256_mullo_epi16(p01, p01), 7);
        __m256i s23 = _mm256_srli_epi16(_mm256_mullo_epi16(p23, p23), 7);
        __m256i u32 = _mm256_permute4x64_epi64(_mm256_packus_epi16(s01, s23), 0xD8);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + i), u32);
    }

#elif defined(V5G2_ISA_SSE2)
    const __m128i z32  = _mm_setzero_si128();
    const __m128i c127 = _mm_set1_epi32(127);
    for (int i = 0; i < N; i += 16) {
        auto clamp4 = [&](int off) -> __m128i {
            __m128i v     = _mm_srai_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(in + off)), SHIFT);
            __m128i gt0   = _mm_cmpgt_epi32(v, z32);
            v             = _mm_and_si128(v, gt0);
            __m128i gt127 = _mm_cmpgt_epi32(v, c127);
            return _mm_or_si128(_mm_and_si128(gt127, c127), _mm_andnot_si128(gt127, v));
        };
        __m128i p01 = _mm_packs_epi32(clamp4(i),     clamp4(i + 4));
        __m128i p23 = _mm_packs_epi32(clamp4(i + 8), clamp4(i + 12));
        __m128i s01 = _mm_srli_epi16(_mm_mullo_epi16(p01, p01), 7);
        __m128i s23 = _mm_srli_epi16(_mm_mullo_epi16(p23, p23), 7);
        _mm_store_si128(reinterpret_cast<__m128i*>(out + i), _mm_packus_epi16(s01, s23));
    }

#else
    for (int i = 0; i < N; ++i) {
        out[i] = screlu_i32_to_u8(in[i], SHIFT);
    }
#endif
}

// -----------------------------------------------------------------------------
// 7.5 Zero-Weight Residual Skip: out[i] = (a[i] + b[i] + 1) >> 1 (vpavgb)
// -----------------------------------------------------------------------------
V5G2_ALWAYS_INLINE void pavgb_u8_64(uint8_t* V5G2_RESTRICT dst,
                                    const uint8_t* V5G2_RESTRICT a,
                                    const uint8_t* V5G2_RESTRICT b) noexcept {
#if defined(V5G2_ISA_AVX512)
    _mm512_store_si512(dst, _mm512_avg_epu8(_mm512_load_si512(a), _mm512_load_si512(b)));
#elif defined(V5G2_ISA_AVX2)
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst),
                       _mm256_avg_epu8(_mm256_load_si256(reinterpret_cast<const __m256i*>(a)),
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(b))));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32),
                       _mm256_avg_epu8(_mm256_load_si256(reinterpret_cast<const __m256i*>(a + 32)),
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(b + 32))));
#elif defined(V5G2_ISA_SSE2)
    for (int i = 0; i < 64; i += 16) {
        _mm_store_si128(reinterpret_cast<__m128i*>(dst + i),
                        _mm_avg_epu8(_mm_load_si128(reinterpret_cast<const __m128i*>(a + i)),
                                     _mm_load_si128(reinterpret_cast<const __m128i*>(b + i))));
    }
#else
    for (int i = 0; i < 64; ++i) {
        dst[i] = static_cast<uint8_t>((static_cast<int>(a[i]) + static_cast<int>(b[i]) + 1) >> 1);
    }
#endif
}

// -----------------------------------------------------------------------------
// 7.6 Dot Products: 32D and 64D (u8 * i8 -> int32, 0-LSB bit-exact across 4 ISAs)
// -----------------------------------------------------------------------------
V5G2_ALWAYS_INLINE int32_t dot_u8_i8_32(const uint8_t* V5G2_RESTRICT u,
                                        const int8_t* V5G2_RESTRICT w) noexcept {
#if defined(V5G2_ISA_AVX512)
  #if V5G2_HAS_VNNI
    __m256i s32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(),
                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(u)),
                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
  #else
    __m256i p16 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(u)),
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
    __m256i s32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
  #endif
    __m128i lo  = _mm256_castsi256_si128(s32);
    __m128i hi  = _mm256_extracti128_si256(s32, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
#elif defined(V5G2_ISA_AVX2)
    __m256i p16 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(u)),
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
    __m256i s32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    __m128i lo  = _mm256_castsi256_si128(s32);
    __m128i hi  = _mm256_extracti128_si256(s32, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
#elif defined(V5G2_ISA_SSE2)
    const __m128i zero = _mm_setzero_si128();
    __m128i acc = zero;
    for (int i = 0; i < 32; i += 16) {
        __m128i uv   = _mm_load_si128(reinterpret_cast<const __m128i*>(u + i));
        __m128i wv   = _mm_load_si128(reinterpret_cast<const __m128i*>(w + i));
        __m128i sign = _mm_cmpgt_epi8(zero, wv);
        __m128i ulo  = _mm_unpacklo_epi8(uv, zero);
        __m128i uhi  = _mm_unpackhi_epi8(uv, zero);
        __m128i wlo  = _mm_unpacklo_epi8(wv, sign);
        __m128i whi  = _mm_unpackhi_epi8(wv, sign);
        acc = _mm_add_epi32(acc, _mm_madd_epi16(ulo, wlo));
        acc = _mm_add_epi32(acc, _mm_madd_epi16(uhi, whi));
    }
    acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, _MM_SHUFFLE(1, 0, 3, 2)));
    acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(acc);
#else
    int32_t sum = 0;
    for (int i = 0; i < 32; ++i) {
        sum += static_cast<int32_t>(u[i]) * static_cast<int32_t>(w[i]);
    }
    return sum;
#endif
}

V5G2_ALWAYS_INLINE int32_t dot_u8_i8_64(const uint8_t* V5G2_RESTRICT u,
                                        const int8_t* V5G2_RESTRICT w) noexcept {
#if defined(V5G2_ISA_AVX512)
  #if V5G2_HAS_VNNI
    __m512i s = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                    _mm512_load_si512(u),
                                    _mm512_load_si512(w));
    return _mm512_reduce_add_epi32(s);
  #else
    __m512i p16 = _mm512_maddubs_epi16(_mm512_load_si512(u), _mm512_load_si512(w));
    __m512i s32 = _mm512_madd_epi16(p16, _mm512_set1_epi16(1));
    return _mm512_reduce_add_epi32(s32);
  #endif
#elif defined(V5G2_ISA_AVX2)
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i p0 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(u)),
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
    __m256i p1 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(u + 32)),
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
    __m256i s32 = _mm256_add_epi32(_mm256_madd_epi16(p0, ones16),
                                   _mm256_madd_epi16(p1, ones16));
    __m128i lo  = _mm256_castsi256_si128(s32);
    __m128i hi  = _mm256_extracti128_si256(s32, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
    sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(sum);
#elif defined(V5G2_ISA_SSE2)
    const __m128i zero = _mm_setzero_si128();
    __m128i acc = zero;
    for (int i = 0; i < 64; i += 16) {
        __m128i uv   = _mm_load_si128(reinterpret_cast<const __m128i*>(u + i));
        __m128i wv   = _mm_load_si128(reinterpret_cast<const __m128i*>(w + i));
        __m128i sign = _mm_cmpgt_epi8(zero, wv);
        __m128i ulo  = _mm_unpacklo_epi8(uv, zero);
        __m128i uhi  = _mm_unpackhi_epi8(uv, zero);
        __m128i wlo  = _mm_unpacklo_epi8(wv, sign);
        __m128i whi  = _mm_unpackhi_epi8(wv, sign);
        acc = _mm_add_epi32(acc, _mm_madd_epi16(ulo, wlo));
        acc = _mm_add_epi32(acc, _mm_madd_epi16(uhi, whi));
    }
    acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, _MM_SHUFFLE(1, 0, 3, 2)));
    acc = _mm_add_epi32(acc, _mm_shuffle_epi32(acc, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(acc);
#else
    int32_t sum = 0;
    for (int i = 0; i < 64; ++i) {
        sum += static_cast<int32_t>(u[i]) * static_cast<int32_t>(w[i]);
    }
    return sum;
#endif
}

} // namespace simd


} // namespace vesper5::nnue
