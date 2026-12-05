#pragma once
// V3.7 Super-Teacher Core — Part 07: Policy FiLM16 SIMD Kernels (AVX-512 VNNI / AVX2)
namespace v37_st {
#if defined(TB_USE_AVX512_VNNI) || defined(TB_USE_AVX2)
inline void compute_priors(const State& st, int p, const int8_t* acts, int n, float* priors) {
    if (n <= 0) return;
    if (n == 1) { priors[0] = 1.0f; return; }
    const int opp = 1 - p;
    const int myp = st.pos[p], enp = st.pos[opp];
    const uint64_t en_own = st.own[opp];
    const uint64_t my_own = st.own[p];
    const uint64_t empty = (~(en_own | my_own)) & BOARD_MASK;
    const uint64_t en_trap = st.trap[opp];
    const int dist = MANHATTAN_LUT[myp][enp];
    const int rem = MAX_TURNS - st.turn;
    const float prog = st.turn * (1.0f / 60.0f);
    const int e0 = st.energy[p], e1 = st.energy[opp];
    const bool en_can_dash = (e1 >= 3 && !st.stunned[opp]);
    const bool en_in_dash = (dist <= 2 && en_can_dash);

    int near_orb = -1, d_orb_cur = 14;
    if (st.orb_mask) {
        uint64_t m = st.orb_mask;
        const uint8_t* drow = MANHATTAN_LUT[myp];
        while (m) {
            int idx = __builtin_ctzll(m); m &= m - 1;
            if (drow[idx] < d_orb_cur) { d_orb_cur = drow[idx]; near_orb = idx; }
        }
    }
    const float aggro_sign = (e0 >= e1 + 3 || st.stunned[opp]) ? 1.0f : ((e0 <= 5) ? -1.0f : 0.0f);
    const float terr_diff = (fast_popcnt(my_own) - fast_popcnt(en_own)) * 0.05f;
    const float energy_diff = std::max(-30, std::min(30, e0 - e1)) * (1.0f / 15.0f);
    const float dist_norm = dist * (1.0f / 12.0f);
    const float e0_norm = std::min(e0, 40) * 0.05f;
    const float e1_norm = std::min(e1, 40) * 0.05f;
    const float stunned_opp_f = st.stunned[opp] ? 1.0f : 0.0f;
    const float en_in_dash_f = en_in_dash ? 1.0f : 0.0f;
    const float center_scale = (1.0f - 0.7f * prog) * 0.5f;
    const int my_cdist = static_cast<int>(CENTER_DIST[myp]);
    const bool dash_hi_e = (st.stunned[opp] || e1 <= 4 || e0 >= 9);
    const bool has_dash = (e0 >= 3);
    int bkt = st.turn / 15;
    if (bkt < 0) bkt = 0; else if (bkt >= TB_POL_BKT) bkt = TB_POL_BKT - 1;
    const float* w2_bkt = POL_W2_ALIGNED[bkt];
    const float* w2_mean_bkt = POL_W2_MEAN_ALIGNED[bkt];
#if TB_POL_SETPOOL_MODE >= 1
    const float* w2_max_bkt = POL_W2_MAX_ALIGNED[bkt];
#endif

    float logits[10];
    float max_l = -1e9f;
    const float inv_n_f = 1.0f / static_cast<float>(n);

#if defined(TB_USE_AVX512_VNNI)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#pragma GCC diagnostic ignored "-Wuninitialized"
#endif
    // 32xZMM Zero-Spill FP32 SetPool-FiLM16 Policy Head (uses 17.2 KiB HOT_L1 base weights)
    const __m512 vprog = _mm512_set1_ps(prog);
    const __m512 vtd   = _mm512_set1_ps(terr_diff);
    const __m512 ved   = _mm512_set1_ps(energy_diff);
    const __m512 vd    = _mm512_set1_ps(dist_norm);
    const __m512 ve0   = _mm512_set1_ps(e0_norm);
    const __m512 ve1   = _mm512_set1_ps(e1_norm);
    __m512 b[4], db[4];
    for (int g = 0; g < 4; ++g) {
        const int off = g * 16;
        __m512 v = _mm512_fmadd_ps(_mm512_load_ps(HOT_L1.POL_W1_512[22] + off), ved,
                   _mm512_fmadd_ps(_mm512_load_ps(HOT_L1.POL_W1_512[21] + off), vtd,
                   _mm512_fmadd_ps(_mm512_load_ps(HOT_L1.POL_W1_512[20] + off), vprog,
                                   _mm512_load_ps(HOT_L1.POL_B1_512 + off))));
        v = _mm512_fmadd_ps(_mm512_load_ps(HOT_L1.POL_W1_512[23] + off), vd, v);
        v = _mm512_fmadd_ps(_mm512_load_ps(HOT_L1.POL_W1_512[24] + off), ve0, v);
        v = _mm512_fmadd_ps(_mm512_load_ps(HOT_L1.POL_W1_512[25] + off), ve1, v);
        if (st.stunned[opp]) v = _mm512_add_ps(v, _mm512_load_ps(HOT_L1.POL_W1_512[26] + off));
        if (en_in_dash)      v = _mm512_add_ps(v, _mm512_load_ps(HOT_L1.POL_W1_512[27] + off));
        b[g] = v;
        if (has_dash) {
            __m512 dv = _mm512_add_ps(v, _mm512_load_ps(HOT_L1.POL_W1_512[2] + off));
            if (e0 <= 5 && rem > 4) dv = _mm512_add_ps(dv, _mm512_load_ps(HOT_L1.POL_W1_512[14] + off));
            else if (rem <= 8 && e0 >= 4) dv = _mm512_fmadd_ps(_mm512_set1_ps(-0.6f), _mm512_load_ps(HOT_L1.POL_W1_512[14] + off), dv);
            db[g] = dv;
        }
    }

    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vone  = _mm512_set1_ps(1.0f);
    alignas(64) float H_buf[10][64];
    __m512 s0 = vzero, s1 = vzero, s2 = vzero, s3 = vzero;
#if TB_POL_SETPOOL_MODE >= 1
    __m512 m0 = vzero, m1 = vzero, m2 = vzero, m3 = vzero;
#endif

    for (int i = 0; i < n; ++i) {
        const int a = acts[i];
        const bool is_dash = (a >= ACT_DASH_U && a <= ACT_DASH_R);
        __m512 a0 = is_dash ? db[0] : b[0];
        __m512 a1 = is_dash ? db[1] : b[1];
        __m512 a2 = is_dash ? db[2] : b[2];
        __m512 a3 = is_dash ? db[3] : b[3];

        auto add_1 = [&](int k) __attribute__((always_inline)) {
            const float* wk = HOT_L1.POL_W1_512[k];
            a0 = _mm512_add_ps(a0, _mm512_load_ps(wk +  0));
            a1 = _mm512_add_ps(a1, _mm512_load_ps(wk + 16));
            a2 = _mm512_add_ps(a2, _mm512_load_ps(wk + 32));
            a3 = _mm512_add_ps(a3, _mm512_load_ps(wk + 48));
        };
        auto add_v = [&](int k, float v) __attribute__((always_inline)) {
            __m512 vx = _mm512_set1_ps(v);
            const float* wk = HOT_L1.POL_W1_512[k];
            a0 = _mm512_fmadd_ps(vx, _mm512_load_ps(wk +  0), a0);
            a1 = _mm512_fmadd_ps(vx, _mm512_load_ps(wk + 16), a1);
            a2 = _mm512_fmadd_ps(vx, _mm512_load_ps(wk + 32), a2);
            a3 = _mm512_fmadd_ps(vx, _mm512_load_ps(wk + 48), a3);
        };

        int dest = myp;
        uint64_t painted = 0;

        if (a == ACT_SHIELD) {
            add_1(0);
            if (e0 <= 3) add_1(13);
            else if (e0 <= 5 && dist <= 3) add_v(13, 0.6f);
            else if (en_in_dash) add_v(13, 0.5f);
        } else if (a == ACT_TRAP) {
            add_1(1);
            float v15 = (rem > 8 && e0 >= 5) ? (1.0f - my_cdist * (1.0f / 6.0f)) * (dist <= 4 ? 1.2f : 0.7f) : -0.5f;
            if (v15 != 0.0f) add_v(15, v15);
        } else if (a <= ACT_MOVE_R) {
            int id1 = MOVE_DEST[myp][a];
            uint64_t b_1 = 1ULL << id1;
            dest = id1; painted = b_1;
            if (en_own & b_1) add_v(3, 0.5f);
            else if (!(my_own & b_1)) add_v(4, 0.5f);
            else add_1(5);
            if (en_trap & b_1) add_1(6);
            if (st.orb_mask & b_1) add_1(7);
            if (st.ovl_mask & b_1) { if (dist >= 4) add_1(8); else add_1(9); }
            if (id1 == enp) add_1(12);
        } else {
            int d = a - ACT_DASH_U;
            int id1 = DASH_S1[myp][d];
            int raw2 = DASH_S2[myp][d];
            bool has2 = (raw2 >= 0);
            int id2 = has2 ? raw2 : id1;
            uint64_t b_1 = 1ULL << id1;
            uint64_t b_2 = 1ULL << id2;
            dest = id2; painted = b_1 | b_2;

            int pe = ((en_own & b_1) ? 1 : 0) + (has2 && (en_own & b_2) ? 1 : 0);
            int pm = ((empty & b_1) ? 1 : 0) + (has2 && (empty & b_2) ? 1 : 0);
            if (pe) add_v(3, pe * 0.5f);
            if (pm) add_v(4, pm * 0.5f);
            if (pe == 0 && pm == 0) add_1(5);
            if (en_trap & painted) add_1(6);
            if (st.orb_mask & painted) add_1(7);
            if (st.ovl_mask & painted) { if (dist >= 4) add_1(8); else add_1(9); }
            if (id1 == enp || id2 == enp) {
                if (dash_hi_e) add_1(10);
                else add_1(11);
            }
        }

        uint64_t adj = ADJ1_MASK[dest] & ~painted;
        int front = fast_popcnt(adj & en_own) * 2 + fast_popcnt(adj & empty);
        if (front) add_v(16, front * 0.125f);
        if (near_orb >= 0 && dest != myp) {
            int d_delta = d_orb_cur - static_cast<int>(MANHATTAN_LUT[dest][near_orb]);
            if (d_delta) add_v(17, d_delta * 0.5f);
        }
        int c_delta = my_cdist - static_cast<int>(CENTER_DIST[dest]);
        if (c_delta) add_v(18, c_delta * center_scale);
        int e_delta = dist - static_cast<int>(MANHATTAN_LUT[dest][enp]);
        if (aggro_sign != 0.0f && e_delta) add_v(19, e_delta * 0.5f * aggro_sign);

        a0 = _mm512_min_ps(_mm512_max_ps(a0, vzero), vone); a0 = _mm512_mul_ps(a0, a0);
        a1 = _mm512_min_ps(_mm512_max_ps(a1, vzero), vone); a1 = _mm512_mul_ps(a1, a1);
        a2 = _mm512_min_ps(_mm512_max_ps(a2, vzero), vone); a2 = _mm512_mul_ps(a2, a2);
        a3 = _mm512_min_ps(_mm512_max_ps(a3, vzero), vone); a3 = _mm512_mul_ps(a3, a3);

        _mm512_store_ps(H_buf[i] +  0, a0);
        _mm512_store_ps(H_buf[i] + 16, a1);
        _mm512_store_ps(H_buf[i] + 32, a2);
        _mm512_store_ps(H_buf[i] + 48, a3);

        s0 = _mm512_add_ps(s0, a0); s1 = _mm512_add_ps(s1, a1);
        s2 = _mm512_add_ps(s2, a2); s3 = _mm512_add_ps(s3, a3);
#if TB_POL_SETPOOL_MODE >= 1
        m0 = _mm512_max_ps(m0, a0); m1 = _mm512_max_ps(m1, a1);
        m2 = _mm512_max_ps(m2, a2); m3 = _mm512_max_ps(m3, a3);
#endif
    }

    const __m512 vinv_n = _mm512_set1_ps(inv_n_f);
    s0 = _mm512_mul_ps(s0, vinv_n); s1 = _mm512_mul_ps(s1, vinv_n);
    s2 = _mm512_mul_ps(s2, vinv_n); s3 = _mm512_mul_ps(s3, vinv_n);

    __m512 we0 = _mm512_fmadd_ps(_mm512_load_ps(w2_mean_bkt +  0), s0, _mm512_load_ps(HOT_L1.POL_W2_512[bkt] +  0));
    __m512 we1 = _mm512_fmadd_ps(_mm512_load_ps(w2_mean_bkt + 16), s1, _mm512_load_ps(HOT_L1.POL_W2_512[bkt] + 16));
    __m512 we2 = _mm512_fmadd_ps(_mm512_load_ps(w2_mean_bkt + 32), s2, _mm512_load_ps(HOT_L1.POL_W2_512[bkt] + 32));
    __m512 we3 = _mm512_fmadd_ps(_mm512_load_ps(w2_mean_bkt + 48), s3, _mm512_load_ps(HOT_L1.POL_W2_512[bkt] + 48));

#if TB_POL_SETPOOL_MODE >= 1
    we0 = _mm512_fmadd_ps(_mm512_load_ps(w2_max_bkt +  0), m0, we0);
    we1 = _mm512_fmadd_ps(_mm512_load_ps(w2_max_bkt + 16), m1, we1);
    we2 = _mm512_fmadd_ps(_mm512_load_ps(w2_max_bkt + 32), m2, we2);
    we3 = _mm512_fmadd_ps(_mm512_load_ps(w2_max_bkt + 48), m3, we3);
#endif

#if TB_POL_SETPOOL_MODE == 2
    static_assert((TB_POL_FILM_R % 4) == 0, "TB_POL_FILM_R must be a multiple of 4");
    auto sum512_to_128 = [](__m512 v) __attribute__((always_inline)) -> __m128 {
        __m256 lo256 = _mm512_castps512_ps256(v);
        __m256 hi256 = _mm512_extractf32x8_ps(v, 1);
        __m256 s256  = _mm256_add_ps(lo256, hi256);
        return _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
    };
    const __m128 vzero128 = _mm_setzero_ps();
    const __m128 vone128  = _mm_set1_ps(1.0f);
    for (int r = 0; r < TB_POL_FILM_R; r += 4) {
        const float* um0 = POL_U_MEAN_ALIGNED[r + 0];
        const float* um1 = POL_U_MEAN_ALIGNED[r + 1];
        const float* um2 = POL_U_MEAN_ALIGNED[r + 2];
        const float* um3 = POL_U_MEAN_ALIGNED[r + 3];
        const float* ux0 = POL_U_MAX_ALIGNED[r + 0];
        const float* ux1 = POL_U_MAX_ALIGNED[r + 1];
        const float* ux2 = POL_U_MAX_ALIGNED[r + 2];
        const float* ux3 = POL_U_MAX_ALIGNED[r + 3];

        __m512 d0 = _mm512_mul_ps(_mm512_load_ps(um0 +  0), s0);
        __m512 d1 = _mm512_mul_ps(_mm512_load_ps(um1 +  0), s0);
        __m512 d2 = _mm512_mul_ps(_mm512_load_ps(um2 +  0), s0);
        __m512 d3 = _mm512_mul_ps(_mm512_load_ps(um3 +  0), s0);

        d0 = _mm512_fmadd_ps(_mm512_load_ps(um0 + 16), s1, d0);
        d1 = _mm512_fmadd_ps(_mm512_load_ps(um1 + 16), s1, d1);
        d2 = _mm512_fmadd_ps(_mm512_load_ps(um2 + 16), s1, d2);
        d3 = _mm512_fmadd_ps(_mm512_load_ps(um3 + 16), s1, d3);

        d0 = _mm512_fmadd_ps(_mm512_load_ps(um0 + 32), s2, d0);
        d1 = _mm512_fmadd_ps(_mm512_load_ps(um1 + 32), s2, d1);
        d2 = _mm512_fmadd_ps(_mm512_load_ps(um2 + 32), s2, d2);
        d3 = _mm512_fmadd_ps(_mm512_load_ps(um3 + 32), s2, d3);

        d0 = _mm512_fmadd_ps(_mm512_load_ps(um0 + 48), s3, d0);
        d1 = _mm512_fmadd_ps(_mm512_load_ps(um1 + 48), s3, d1);
        d2 = _mm512_fmadd_ps(_mm512_load_ps(um2 + 48), s3, d2);
        d3 = _mm512_fmadd_ps(_mm512_load_ps(um3 + 48), s3, d3);

        d0 = _mm512_fmadd_ps(_mm512_load_ps(ux0 +  0), m0, d0);
        d1 = _mm512_fmadd_ps(_mm512_load_ps(ux1 +  0), m0, d1);
        d2 = _mm512_fmadd_ps(_mm512_load_ps(ux2 +  0), m0, d2);
        d3 = _mm512_fmadd_ps(_mm512_load_ps(ux3 +  0), m0, d3);

        d0 = _mm512_fmadd_ps(_mm512_load_ps(ux0 + 16), m1, d0);
        d1 = _mm512_fmadd_ps(_mm512_load_ps(ux1 + 16), m1, d1);
        d2 = _mm512_fmadd_ps(_mm512_load_ps(ux2 + 16), m1, d2);
        d3 = _mm512_fmadd_ps(_mm512_load_ps(ux3 + 16), m1, d3);

        d0 = _mm512_fmadd_ps(_mm512_load_ps(ux0 + 32), m2, d0);
        d1 = _mm512_fmadd_ps(_mm512_load_ps(ux1 + 32), m2, d1);
        d2 = _mm512_fmadd_ps(_mm512_load_ps(ux2 + 32), m2, d2);
        d3 = _mm512_fmadd_ps(_mm512_load_ps(ux3 + 32), m2, d3);

        d0 = _mm512_fmadd_ps(_mm512_load_ps(ux0 + 48), m3, d0);
        d1 = _mm512_fmadd_ps(_mm512_load_ps(ux1 + 48), m3, d1);
        d2 = _mm512_fmadd_ps(_mm512_load_ps(ux2 + 48), m3, d2);
        d3 = _mm512_fmadd_ps(_mm512_load_ps(ux3 + 48), m3, d3);

        __m128 r0 = sum512_to_128(d0);
        __m128 r1 = sum512_to_128(d1);
        __m128 r2 = sum512_to_128(d2);
        __m128 r3 = sum512_to_128(d3);
        _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
        __m128 vz = _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
        vz = _mm_add_ps(vz, _mm_loadu_ps(POL_B_U_ALIGNED + r));
        __m128 vc = _mm_min_ps(_mm_max_ps(vz, vzero128), vone128);
        __m128 vhu4 = _mm_mul_ps(vc, vc);
        alignas(16) float hu4[4];
        _mm_store_ps(hu4, vhu4);
        for (int k = 0; k < 4; ++k) {
            if (hu4[k] > 0.0f) {
                __m512 vhu = _mm512_set1_ps(hu4[k]);
                const float* vo = POL_V_OUT_ALIGNED[r + k];
                we0 = _mm512_fmadd_ps(vhu, _mm512_load_ps(vo +  0), we0);
                we1 = _mm512_fmadd_ps(vhu, _mm512_load_ps(vo + 16), we1);
                we2 = _mm512_fmadd_ps(vhu, _mm512_load_ps(vo + 32), we2);
                we3 = _mm512_fmadd_ps(vhu, _mm512_load_ps(vo + 48), we3);
            }
        }
    }
#endif

    for (int i = 0; i < n; ++i) {
        const float* hi_p = H_buf[i];
        __m512 vs0 = _mm512_mul_ps(_mm512_load_ps(hi_p +  0), we0);
        __m512 vs1 = _mm512_mul_ps(_mm512_load_ps(hi_p + 16), we1);
        vs0 = _mm512_fmadd_ps(_mm512_load_ps(hi_p + 32), we2, vs0);
        vs1 = _mm512_fmadd_ps(_mm512_load_ps(hi_p + 48), we3, vs1);
        float l = _mm512_reduce_add_ps(_mm512_add_ps(vs0, vs1));
        logits[i] = l;
        if (l > max_l) max_l = l;
    }
    (void)w2_bkt; (void)stunned_opp_f; (void)en_in_dash_f;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#elif defined(TB_USE_AVX2)
    const __m256 vprog = _mm256_set1_ps(prog);
    const __m256 vtd   = _mm256_set1_ps(terr_diff);
    const __m256 ved   = _mm256_set1_ps(energy_diff);
    const __m256 vd    = _mm256_set1_ps(dist_norm);
    const __m256 ve0   = _mm256_set1_ps(e0_norm);
    const __m256 ve1   = _mm256_set1_ps(e1_norm);
    __m256 b[8], db[8];
    for (int g = 0; g < 8; ++g) {
        const int off = g * 8;
        __m256 v = _mm256_fmadd_ps(_mm256_load_ps(POL_W1_T[22] + off), ved,
                   _mm256_fmadd_ps(_mm256_load_ps(POL_W1_T[21] + off), vtd,
                   _mm256_fmadd_ps(_mm256_load_ps(POL_W1_T[20] + off), vprog, _mm256_load_ps(POL_B1_ALIGNED + off))));
        v = _mm256_fmadd_ps(_mm256_load_ps(POL_W1_T[23] + off), vd, v);
        v = _mm256_fmadd_ps(_mm256_load_ps(POL_W1_T[24] + off), ve0, v);
        v = _mm256_fmadd_ps(_mm256_load_ps(POL_W1_T[25] + off), ve1, v);
        if (st.stunned[opp]) v = _mm256_add_ps(v, _mm256_load_ps(POL_W1_T[26] + off));
        if (en_in_dash)      v = _mm256_add_ps(v, _mm256_load_ps(POL_W1_T[27] + off));
        b[g] = v;
        if (has_dash) {
            __m256 dv = _mm256_add_ps(v, _mm256_load_ps(POL_W1_T[2] + off));
            if (e0 <= 5 && rem > 4) dv = _mm256_add_ps(dv, _mm256_load_ps(POL_W1_T[14] + off));
            else if (rem <= 8 && e0 >= 4) dv = _mm256_fmadd_ps(_mm256_set1_ps(-0.6f), _mm256_load_ps(POL_W1_T[14] + off), dv);
            db[g] = dv;
        }
    }

    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vone  = _mm256_set1_ps(1.0f);
    alignas(32) float H_buf[10][64];
    __m256 s0 = vzero, s1 = vzero, s2 = vzero, s3 = vzero, s4 = vzero, s5 = vzero, s6 = vzero, s7 = vzero;
#if TB_POL_SETPOOL_MODE >= 1
    __m256 m0 = vzero, m1 = vzero, m2 = vzero, m3 = vzero, m4 = vzero, m5 = vzero, m6 = vzero, m7 = vzero;
#endif

    for (int i = 0; i < n; ++i) {
        const int a = acts[i];
        const bool is_dash = (a >= ACT_DASH_U && a <= ACT_DASH_R);
        __m256 a0 = is_dash ? db[0] : b[0];
        __m256 a1 = is_dash ? db[1] : b[1];
        __m256 a2 = is_dash ? db[2] : b[2];
        __m256 a3 = is_dash ? db[3] : b[3];
        __m256 a4 = is_dash ? db[4] : b[4];
        __m256 a5 = is_dash ? db[5] : b[5];
        __m256 a6 = is_dash ? db[6] : b[6];
        __m256 a7 = is_dash ? db[7] : b[7];
        auto add_1 = [&](int k) __attribute__((always_inline)) {
            const float* wk = POL_W1_T[k];
            a0 = _mm256_add_ps(a0, _mm256_load_ps(wk +  0));
            a1 = _mm256_add_ps(a1, _mm256_load_ps(wk +  8));
            a2 = _mm256_add_ps(a2, _mm256_load_ps(wk + 16));
            a3 = _mm256_add_ps(a3, _mm256_load_ps(wk + 24));
            a4 = _mm256_add_ps(a4, _mm256_load_ps(wk + 32));
            a5 = _mm256_add_ps(a5, _mm256_load_ps(wk + 40));
            a6 = _mm256_add_ps(a6, _mm256_load_ps(wk + 48));
            a7 = _mm256_add_ps(a7, _mm256_load_ps(wk + 56));
        };
        auto add_v = [&](int k, float v) __attribute__((always_inline)) {
            __m256 vx = _mm256_set1_ps(v);
            const float* wk = POL_W1_T[k];
            a0 = _mm256_fmadd_ps(vx, _mm256_load_ps(wk +  0), a0);
            a1 = _mm256_fmadd_ps(vx, _mm256_load_ps(wk +  8), a1);
            a2 = _mm256_fmadd_ps(vx, _mm256_load_ps(wk + 16), a2);
            a3 = _mm256_fmadd_ps(vx, _mm256_load_ps(wk + 24), a3);
            a4 = _mm256_fmadd_ps(vx, _mm256_load_ps(wk + 32), a4);
            a5 = _mm256_fmadd_ps(vx, _mm256_load_ps(wk + 40), a5);
            a6 = _mm256_fmadd_ps(vx, _mm256_load_ps(wk + 48), a6);
            a7 = _mm256_fmadd_ps(vx, _mm256_load_ps(wk + 56), a7);
        };

        int dest = myp;
        uint64_t painted = 0;

        if (a == ACT_SHIELD) {
            add_1(0);
            if (e0 <= 3) add_1(13);
            else if (e0 <= 5 && dist <= 3) add_v(13, 0.6f);
            else if (en_in_dash) add_v(13, 0.5f);
        } else if (a == ACT_TRAP) {
            add_1(1);
            float v15 = (rem > 8 && e0 >= 5) ? (1.0f - my_cdist * (1.0f / 6.0f)) * (dist <= 4 ? 1.2f : 0.7f) : -0.5f;
            if (v15 != 0.0f) add_v(15, v15);
        } else if (a <= ACT_MOVE_R) {
            int id1 = MOVE_DEST[myp][a];
            uint64_t b_1 = 1ULL << id1;
            dest = id1; painted = b_1;
            if (en_own & b_1) add_v(3, 0.5f);
            else if (!(my_own & b_1)) add_v(4, 0.5f);
            else add_1(5);
            if (en_trap & b_1) add_1(6);
            if (st.orb_mask & b_1) add_1(7);
            if (st.ovl_mask & b_1) { if (dist >= 4) add_1(8); else add_1(9); }
            if (id1 == enp) add_1(12);
        } else {
            int d = a - ACT_DASH_U;
            int id1 = DASH_S1[myp][d];
            int raw2 = DASH_S2[myp][d];
            bool has2 = (raw2 >= 0);
            int id2 = has2 ? raw2 : id1;
            uint64_t b_1 = 1ULL << id1;
            uint64_t b_2 = 1ULL << id2;
            dest = id2; painted = b_1 | b_2;

            int pe = ((en_own & b_1) ? 1 : 0) + (has2 && (en_own & b_2) ? 1 : 0);
            int pm = ((empty & b_1) ? 1 : 0) + (has2 && (empty & b_2) ? 1 : 0);
            if (pe) add_v(3, pe * 0.5f);
            if (pm) add_v(4, pm * 0.5f);
            if (pe == 0 && pm == 0) add_1(5);
            if (en_trap & painted) add_1(6);
            if (st.orb_mask & painted) add_1(7);
            if (st.ovl_mask & painted) { if (dist >= 4) add_1(8); else add_1(9); }
            if (id1 == enp || id2 == enp) {
                if (dash_hi_e) add_1(10);
                else add_1(11);
            }
        }

        uint64_t adj = ADJ1_MASK[dest] & ~painted;
        int front = fast_popcnt(adj & en_own) * 2 + fast_popcnt(adj & empty);
        if (front) add_v(16, front * 0.125f);
        if (near_orb >= 0 && dest != myp) {
            int d_delta = d_orb_cur - static_cast<int>(MANHATTAN_LUT[dest][near_orb]);
            if (d_delta) add_v(17, d_delta * 0.5f);
        }
        int c_delta = my_cdist - static_cast<int>(CENTER_DIST[dest]);
        if (c_delta) add_v(18, c_delta * center_scale);
        int e_delta = dist - static_cast<int>(MANHATTAN_LUT[dest][enp]);
        if (aggro_sign != 0.0f && e_delta) add_v(19, e_delta * 0.5f * aggro_sign);

        a0 = _mm256_min_ps(_mm256_max_ps(a0, vzero), vone); a0 = _mm256_mul_ps(a0, a0);
        a1 = _mm256_min_ps(_mm256_max_ps(a1, vzero), vone); a1 = _mm256_mul_ps(a1, a1);
        a2 = _mm256_min_ps(_mm256_max_ps(a2, vzero), vone); a2 = _mm256_mul_ps(a2, a2);
        a3 = _mm256_min_ps(_mm256_max_ps(a3, vzero), vone); a3 = _mm256_mul_ps(a3, a3);
        a4 = _mm256_min_ps(_mm256_max_ps(a4, vzero), vone); a4 = _mm256_mul_ps(a4, a4);
        a5 = _mm256_min_ps(_mm256_max_ps(a5, vzero), vone); a5 = _mm256_mul_ps(a5, a5);
        a6 = _mm256_min_ps(_mm256_max_ps(a6, vzero), vone); a6 = _mm256_mul_ps(a6, a6);
        a7 = _mm256_min_ps(_mm256_max_ps(a7, vzero), vone); a7 = _mm256_mul_ps(a7, a7);

        _mm256_store_ps(H_buf[i] +  0, a0);
        _mm256_store_ps(H_buf[i] +  8, a1);
        _mm256_store_ps(H_buf[i] + 16, a2);
        _mm256_store_ps(H_buf[i] + 24, a3);
        _mm256_store_ps(H_buf[i] + 32, a4);
        _mm256_store_ps(H_buf[i] + 40, a5);
        _mm256_store_ps(H_buf[i] + 48, a6);
        _mm256_store_ps(H_buf[i] + 56, a7);

        s0 = _mm256_add_ps(s0, a0); s1 = _mm256_add_ps(s1, a1);
        s2 = _mm256_add_ps(s2, a2); s3 = _mm256_add_ps(s3, a3);
        s4 = _mm256_add_ps(s4, a4); s5 = _mm256_add_ps(s5, a5);
        s6 = _mm256_add_ps(s6, a6); s7 = _mm256_add_ps(s7, a7);
#if TB_POL_SETPOOL_MODE >= 1
        m0 = _mm256_max_ps(m0, a0); m1 = _mm256_max_ps(m1, a1);
        m2 = _mm256_max_ps(m2, a2); m3 = _mm256_max_ps(m3, a3);
        m4 = _mm256_max_ps(m4, a4); m5 = _mm256_max_ps(m5, a5);
        m6 = _mm256_max_ps(m6, a6); m7 = _mm256_max_ps(m7, a7);
#endif
    }

    const __m256 vinv_n = _mm256_set1_ps(inv_n_f);
    s0 = _mm256_mul_ps(s0, vinv_n); s1 = _mm256_mul_ps(s1, vinv_n);
    s2 = _mm256_mul_ps(s2, vinv_n); s3 = _mm256_mul_ps(s3, vinv_n);
    s4 = _mm256_mul_ps(s4, vinv_n); s5 = _mm256_mul_ps(s5, vinv_n);
    s6 = _mm256_mul_ps(s6, vinv_n); s7 = _mm256_mul_ps(s7, vinv_n);

    __m256 we0 = _mm256_fmadd_ps(_mm256_load_ps(w2_mean_bkt +  0), s0, _mm256_load_ps(w2_bkt +  0));
    __m256 we1 = _mm256_fmadd_ps(_mm256_load_ps(w2_mean_bkt +  8), s1, _mm256_load_ps(w2_bkt +  8));
    __m256 we2 = _mm256_fmadd_ps(_mm256_load_ps(w2_mean_bkt + 16), s2, _mm256_load_ps(w2_bkt + 16));
    __m256 we3 = _mm256_fmadd_ps(_mm256_load_ps(w2_mean_bkt + 24), s3, _mm256_load_ps(w2_bkt + 24));
    __m256 we4 = _mm256_fmadd_ps(_mm256_load_ps(w2_mean_bkt + 32), s4, _mm256_load_ps(w2_bkt + 32));
    __m256 we5 = _mm256_fmadd_ps(_mm256_load_ps(w2_mean_bkt + 40), s5, _mm256_load_ps(w2_bkt + 40));
    __m256 we6 = _mm256_fmadd_ps(_mm256_load_ps(w2_mean_bkt + 48), s6, _mm256_load_ps(w2_bkt + 48));
    __m256 we7 = _mm256_fmadd_ps(_mm256_load_ps(w2_mean_bkt + 56), s7, _mm256_load_ps(w2_bkt + 56));

#if TB_POL_SETPOOL_MODE >= 1
    we0 = _mm256_fmadd_ps(_mm256_load_ps(w2_max_bkt +  0), m0, we0);
    we1 = _mm256_fmadd_ps(_mm256_load_ps(w2_max_bkt +  8), m1, we1);
    we2 = _mm256_fmadd_ps(_mm256_load_ps(w2_max_bkt + 16), m2, we2);
    we3 = _mm256_fmadd_ps(_mm256_load_ps(w2_max_bkt + 24), m3, we3);
    we4 = _mm256_fmadd_ps(_mm256_load_ps(w2_max_bkt + 32), m4, we4);
    we5 = _mm256_fmadd_ps(_mm256_load_ps(w2_max_bkt + 40), m5, we5);
    we6 = _mm256_fmadd_ps(_mm256_load_ps(w2_max_bkt + 48), m6, we6);
    we7 = _mm256_fmadd_ps(_mm256_load_ps(w2_max_bkt + 56), m7, we7);
#endif

#if TB_POL_SETPOOL_MODE == 2
    static_assert((TB_POL_FILM_R % 4) == 0, "TB_POL_FILM_R must be a multiple of 4");
    auto sum256_to_128 = [](__m256 v) __attribute__((always_inline)) -> __m128 {
        return _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    };
    const __m128 vzero128 = _mm_setzero_ps();
    const __m128 vone128  = _mm_set1_ps(1.0f);
    const __m256 sv[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    const __m256 mv[8] = {m0, m1, m2, m3, m4, m5, m6, m7};
    for (int r = 0; r < TB_POL_FILM_R; r += 4) {
        const float* um0 = POL_U_MEAN_ALIGNED[r + 0];
        const float* um1 = POL_U_MEAN_ALIGNED[r + 1];
        const float* um2 = POL_U_MEAN_ALIGNED[r + 2];
        const float* um3 = POL_U_MEAN_ALIGNED[r + 3];
        const float* ux0 = POL_U_MAX_ALIGNED[r + 0];
        const float* ux1 = POL_U_MAX_ALIGNED[r + 1];
        const float* ux2 = POL_U_MAX_ALIGNED[r + 2];
        const float* ux3 = POL_U_MAX_ALIGNED[r + 3];

        __m256 d0 = _mm256_mul_ps(_mm256_load_ps(um0), sv[0]);
        __m256 d1 = _mm256_mul_ps(_mm256_load_ps(um1), sv[0]);
        __m256 d2 = _mm256_mul_ps(_mm256_load_ps(um2), sv[0]);
        __m256 d3 = _mm256_mul_ps(_mm256_load_ps(um3), sv[0]);
        d0 = _mm256_fmadd_ps(_mm256_load_ps(ux0), mv[0], d0);
        d1 = _mm256_fmadd_ps(_mm256_load_ps(ux1), mv[0], d1);
        d2 = _mm256_fmadd_ps(_mm256_load_ps(ux2), mv[0], d2);
        d3 = _mm256_fmadd_ps(_mm256_load_ps(ux3), mv[0], d3);

        for (int g = 1; g < 8; ++g) {
            const int off = g * 8;
            const __m256 sg = sv[g];
            const __m256 mg = mv[g];
            d0 = _mm256_fmadd_ps(_mm256_load_ps(um0 + off), sg, d0);
            d1 = _mm256_fmadd_ps(_mm256_load_ps(um1 + off), sg, d1);
            d2 = _mm256_fmadd_ps(_mm256_load_ps(um2 + off), sg, d2);
            d3 = _mm256_fmadd_ps(_mm256_load_ps(um3 + off), sg, d3);
            d0 = _mm256_fmadd_ps(_mm256_load_ps(ux0 + off), mg, d0);
            d1 = _mm256_fmadd_ps(_mm256_load_ps(ux1 + off), mg, d1);
            d2 = _mm256_fmadd_ps(_mm256_load_ps(ux2 + off), mg, d2);
            d3 = _mm256_fmadd_ps(_mm256_load_ps(ux3 + off), mg, d3);
        }

        __m128 r0 = sum256_to_128(d0);
        __m128 r1 = sum256_to_128(d1);
        __m128 r2 = sum256_to_128(d2);
        __m128 r3 = sum256_to_128(d3);
        _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
        __m128 vz = _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
        vz = _mm_add_ps(vz, _mm_loadu_ps(POL_B_U_ALIGNED + r));
        __m128 vc = _mm_min_ps(_mm_max_ps(vz, vzero128), vone128);
        __m128 vhu4 = _mm_mul_ps(vc, vc);
        alignas(16) float hu4[4];
        _mm_store_ps(hu4, vhu4);
        for (int k = 0; k < 4; ++k) {
            if (hu4[k] > 0.0f) {
                __m256 vhu = _mm256_set1_ps(hu4[k]);
                const float* vo = POL_V_OUT_ALIGNED[r + k];
                we0 = _mm256_fmadd_ps(vhu, _mm256_load_ps(vo +  0), we0);
                we1 = _mm256_fmadd_ps(vhu, _mm256_load_ps(vo +  8), we1);
                we2 = _mm256_fmadd_ps(vhu, _mm256_load_ps(vo + 16), we2);
                we3 = _mm256_fmadd_ps(vhu, _mm256_load_ps(vo + 24), we3);
                we4 = _mm256_fmadd_ps(vhu, _mm256_load_ps(vo + 32), we4);
                we5 = _mm256_fmadd_ps(vhu, _mm256_load_ps(vo + 40), we5);
                we6 = _mm256_fmadd_ps(vhu, _mm256_load_ps(vo + 48), we6);
                we7 = _mm256_fmadd_ps(vhu, _mm256_load_ps(vo + 56), we7);
            }
        }
    }
#endif

    for (int i = 0; i < n; ++i) {
        const float* hi_p = H_buf[i];
        __m256 vs0 = _mm256_mul_ps(_mm256_load_ps(hi_p +  0), we0);
        __m256 vs1 = _mm256_mul_ps(_mm256_load_ps(hi_p +  8), we1);
        vs0 = _mm256_fmadd_ps(_mm256_load_ps(hi_p + 16), we2, vs0);
        vs1 = _mm256_fmadd_ps(_mm256_load_ps(hi_p + 24), we3, vs1);
        vs0 = _mm256_fmadd_ps(_mm256_load_ps(hi_p + 32), we4, vs0);
        vs1 = _mm256_fmadd_ps(_mm256_load_ps(hi_p + 40), we5, vs1);
        vs0 = _mm256_fmadd_ps(_mm256_load_ps(hi_p + 48), we6, vs0);
        vs1 = _mm256_fmadd_ps(_mm256_load_ps(hi_p + 56), we7, vs1);
        __m256 vs = _mm256_add_ps(vs0, vs1);
        __m128 hi = _mm256_extractf128_ps(vs, 1);
        __m128 lo = _mm256_castps256_ps128(vs);
        __m128 sum4 = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(sum4);
        __m128 sum2 = _mm_add_ps(sum4, shuf);
        shuf = _mm_movehl_ps(shuf, sum2);
        float l = _mm_cvtss_f32(_mm_add_ss(sum2, shuf));
        logits[i] = l;
        if (l > max_l) max_l = l;
    }
    (void)stunned_opp_f; (void)en_in_dash_f;
#endif

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        priors[i] = fast_expf(logits[i] - max_l);
        sum += priors[i];
    }
    if (__builtin_expect(!std::isfinite(sum) || sum <= 1e-12f, 0)) {
        const float u = 1.0f / static_cast<float>(n);
        for (int i = 0; i < n; ++i) priors[i] = u;
        return;
    }
    const float inv = 0.92f / sum;
    const float unif = UNIF_PRIOR_LUT[n];
    for (int i = 0; i < n; ++i) {
        priors[i] = priors[i] * inv + unif;
    }
}


#endif
} // namespace v37_st
