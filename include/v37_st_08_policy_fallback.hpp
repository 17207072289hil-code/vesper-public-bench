#pragma once
// V3.7 Super-Teacher Core — Part 08: Policy FiLM16 Fallback Kernels (SSE2 / NEON / Scalar)
namespace v37_st {
#if !defined(TB_USE_AVX512_VNNI) && !defined(TB_USE_AVX2)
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

#if defined(TB_USE_SSE2)
    const __m128 vprog = _mm_set1_ps(prog);
    const __m128 vtd   = _mm_set1_ps(terr_diff);
    const __m128 ved   = _mm_set1_ps(energy_diff);
    const __m128 vd    = _mm_set1_ps(dist_norm);
    const __m128 ve0   = _mm_set1_ps(e0_norm);
    const __m128 ve1   = _mm_set1_ps(e1_norm);
    __m128 b[16], db[16];
    for (int g = 0; g < 16; ++g) {
        const int off = g * 4;
        __m128 v = _mm_load_ps(POL_B1_ALIGNED + off);
        v = _mm_add_ps(v, _mm_mul_ps(_mm_load_ps(POL_W1_T[20] + off), vprog));
        v = _mm_add_ps(v, _mm_mul_ps(_mm_load_ps(POL_W1_T[21] + off), vtd));
        v = _mm_add_ps(v, _mm_mul_ps(_mm_load_ps(POL_W1_T[22] + off), ved));
        v = _mm_add_ps(v, _mm_mul_ps(_mm_load_ps(POL_W1_T[23] + off), vd));
        v = _mm_add_ps(v, _mm_mul_ps(_mm_load_ps(POL_W1_T[24] + off), ve0));
        v = _mm_add_ps(v, _mm_mul_ps(_mm_load_ps(POL_W1_T[25] + off), ve1));
        if (st.stunned[opp]) v = _mm_add_ps(v, _mm_load_ps(POL_W1_T[26] + off));
        if (en_in_dash)      v = _mm_add_ps(v, _mm_load_ps(POL_W1_T[27] + off));
        b[g] = v;
        if (has_dash) {
            __m128 dv = _mm_add_ps(v, _mm_load_ps(POL_W1_T[2] + off));
            if (e0 <= 5 && rem > 4) dv = _mm_add_ps(dv, _mm_load_ps(POL_W1_T[14] + off));
            else if (rem <= 8 && e0 >= 4) dv = _mm_add_ps(dv, _mm_mul_ps(_mm_set1_ps(-0.6f), _mm_load_ps(POL_W1_T[14] + off)));
            db[g] = dv;
        }
    }
    const __m128 vzero = _mm_setzero_ps();
    const __m128 vone  = _mm_set1_ps(1.0f);
    alignas(16) float H_buf[10][64];
    __m128 s_acc[16], m_acc[16];
    for (int g = 0; g < 16; ++g) { s_acc[g] = vzero; m_acc[g] = vzero; }

    for (int i = 0; i < n; ++i) {
        const int a = acts[i];
        const bool is_dash = (a >= ACT_DASH_U && a <= ACT_DASH_R);
        __m128 acc[16];
        for (int g = 0; g < 16; ++g) acc[g] = is_dash ? db[g] : b[g];
        auto add_1 = [&](int k) __attribute__((always_inline)) {
            const float* wk = POL_W1_T[k];
            for (int g = 0; g < 16; ++g) acc[g] = _mm_add_ps(acc[g], _mm_load_ps(wk + g * 4));
        };
        auto add_v = [&](int k, float v) __attribute__((always_inline)) {
            const float* wk = POL_W1_T[k];
            __m128 vx = _mm_set1_ps(v);
            for (int g = 0; g < 16; ++g) acc[g] = _mm_add_ps(acc[g], _mm_mul_ps(vx, _mm_load_ps(wk + g * 4)));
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

        for (int g = 0; g < 16; ++g) {
            __m128 c = _mm_min_ps(_mm_max_ps(acc[g], vzero), vone);
            __m128 h = _mm_mul_ps(c, c);
            _mm_store_ps(H_buf[i] + g * 4, h);
            s_acc[g] = _mm_add_ps(s_acc[g], h);
#if TB_POL_SETPOOL_MODE >= 1
            m_acc[g] = _mm_max_ps(m_acc[g], h);
#endif
        }
    }

    const __m128 vinv_n = _mm_set1_ps(inv_n_f);
    __m128 we[16];
    for (int g = 0; g < 16; ++g) {
        s_acc[g] = _mm_mul_ps(s_acc[g], vinv_n);
        __m128 w = _mm_add_ps(_mm_load_ps(w2_bkt + g * 4), _mm_mul_ps(_mm_load_ps(w2_mean_bkt + g * 4), s_acc[g]));
#if TB_POL_SETPOOL_MODE >= 1
        w = _mm_add_ps(w, _mm_mul_ps(_mm_load_ps(w2_max_bkt + g * 4), m_acc[g]));
#endif
        we[g] = w;
    }
#if TB_POL_SETPOOL_MODE == 2
    static_assert((TB_POL_FILM_R % 4) == 0, "TB_POL_FILM_R must be a multiple of 4");
    for (int r = 0; r < TB_POL_FILM_R; r += 4) {
        const float* um0 = POL_U_MEAN_ALIGNED[r + 0];
        const float* um1 = POL_U_MEAN_ALIGNED[r + 1];
        const float* um2 = POL_U_MEAN_ALIGNED[r + 2];
        const float* um3 = POL_U_MEAN_ALIGNED[r + 3];
        const float* ux0 = POL_U_MAX_ALIGNED[r + 0];
        const float* ux1 = POL_U_MAX_ALIGNED[r + 1];
        const float* ux2 = POL_U_MAX_ALIGNED[r + 2];
        const float* ux3 = POL_U_MAX_ALIGNED[r + 3];
        __m128 r0 = vzero, r1 = vzero, r2 = vzero, r3 = vzero;
        for (int g = 0; g < 16; ++g) {
            const int off = g * 4;
            const __m128 sg = s_acc[g];
            const __m128 mg = m_acc[g];
            r0 = _mm_add_ps(r0, _mm_mul_ps(_mm_load_ps(um0 + off), sg));
            r1 = _mm_add_ps(r1, _mm_mul_ps(_mm_load_ps(um1 + off), sg));
            r2 = _mm_add_ps(r2, _mm_mul_ps(_mm_load_ps(um2 + off), sg));
            r3 = _mm_add_ps(r3, _mm_mul_ps(_mm_load_ps(um3 + off), sg));
            r0 = _mm_add_ps(r0, _mm_mul_ps(_mm_load_ps(ux0 + off), mg));
            r1 = _mm_add_ps(r1, _mm_mul_ps(_mm_load_ps(ux1 + off), mg));
            r2 = _mm_add_ps(r2, _mm_mul_ps(_mm_load_ps(ux2 + off), mg));
            r3 = _mm_add_ps(r3, _mm_mul_ps(_mm_load_ps(ux3 + off), mg));
        }
        _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
        __m128 vz = _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
        vz = _mm_add_ps(vz, _mm_loadu_ps(POL_B_U_ALIGNED + r));
        __m128 vc = _mm_min_ps(_mm_max_ps(vz, vzero), vone);
        __m128 vhu4 = _mm_mul_ps(vc, vc);
        alignas(16) float hu4[4];
        _mm_store_ps(hu4, vhu4);
        for (int k = 0; k < 4; ++k) {
            if (hu4[k] > 0.0f) {
                __m128 vhu = _mm_set1_ps(hu4[k]);
                const float* vo = POL_V_OUT_ALIGNED[r + k];
                for (int g = 0; g < 16; ++g) {
                    we[g] = _mm_add_ps(we[g], _mm_mul_ps(vhu, _mm_load_ps(vo + g * 4)));
                }
            }
        }
    }
#endif
    for (int i = 0; i < n; ++i) {
        __m128 vs = vzero;
        for (int g = 0; g < 16; ++g) vs = _mm_add_ps(vs, _mm_mul_ps(_mm_load_ps(H_buf[i] + g * 4), we[g]));
        __m128 shuf = _mm_shuffle_ps(vs, vs, _MM_SHUFFLE(2, 3, 0, 1));
        __m128 sum2 = _mm_add_ps(vs, shuf);
        shuf = _mm_movehl_ps(shuf, sum2);
        float l = _mm_cvtss_f32(_mm_add_ss(sum2, shuf));
        logits[i] = l;
        if (l > max_l) max_l = l;
    }
    (void)stunned_opp_f; (void)en_in_dash_f;
#elif defined(TB_USE_NEON)
    float32x4_t b[16], db[16];
    float32x4_t vprog = vdupq_n_f32(prog), vtd = vdupq_n_f32(terr_diff), ved = vdupq_n_f32(energy_diff);
    float32x4_t vd = vdupq_n_f32(dist_norm), ve0 = vdupq_n_f32(e0_norm), ve1 = vdupq_n_f32(e1_norm);
    for (int g = 0; g < 16; ++g) {
        const int off = g * 4;
        float32x4_t v = vld1q_f32(POL_B1_ALIGNED + off);
        v = vfmaq_f32(v, vld1q_f32(POL_W1_T[20] + off), vprog);
        v = vfmaq_f32(v, vld1q_f32(POL_W1_T[21] + off), vtd);
        v = vfmaq_f32(v, vld1q_f32(POL_W1_T[22] + off), ved);
        v = vfmaq_f32(v, vld1q_f32(POL_W1_T[23] + off), vd);
        v = vfmaq_f32(v, vld1q_f32(POL_W1_T[24] + off), ve0);
        v = vfmaq_f32(v, vld1q_f32(POL_W1_T[25] + off), ve1);
        if (st.stunned[opp]) v = vaddq_f32(v, vld1q_f32(POL_W1_T[26] + off));
        if (en_in_dash)      v = vaddq_f32(v, vld1q_f32(POL_W1_T[27] + off));
        b[g] = v;
        if (has_dash) {
            float32x4_t dv = vaddq_f32(v, vld1q_f32(POL_W1_T[2] + off));
            if (e0 <= 5 && rem > 4) dv = vaddq_f32(dv, vld1q_f32(POL_W1_T[14] + off));
            else if (rem <= 8 && e0 >= 4) dv = vfmaq_f32(dv, vdupq_n_f32(-0.6f), vld1q_f32(POL_W1_T[14] + off));
            db[g] = dv;
        }
    }
    const float32x4_t vzero = vdupq_n_f32(0.0f), vone = vdupq_n_f32(1.0f);
    alignas(16) float H_buf[10][64];
    float32x4_t s_acc[16], m_acc[16];
    for (int g = 0; g < 16; ++g) { s_acc[g] = vzero; m_acc[g] = vzero; }

    for (int i = 0; i < n; ++i) {
        const int a = acts[i];
        const bool is_dash = (a >= ACT_DASH_U && a <= ACT_DASH_R);
        float32x4_t acc[16];
        for (int g = 0; g < 16; ++g) acc[g] = is_dash ? db[g] : b[g];
        auto add_1 = [&](int k) __attribute__((always_inline)) {
            const float* wk = POL_W1_T[k];
            for (int g = 0; g < 16; ++g) acc[g] = vaddq_f32(acc[g], vld1q_f32(wk + g * 4));
        };
        auto add_v = [&](int k, float v) __attribute__((always_inline)) {
            const float* wk = POL_W1_T[k];
            float32x4_t vx = vdupq_n_f32(v);
            for (int g = 0; g < 16; ++g) acc[g] = vfmaq_f32(acc[g], vx, vld1q_f32(wk + g * 4));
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

        for (int g = 0; g < 16; ++g) {
            float32x4_t c = vminq_f32(vmaxq_f32(acc[g], vzero), vone);
            float32x4_t h = vmulq_f32(c, c);
            vst1q_f32(H_buf[i] + g * 4, h);
            s_acc[g] = vaddq_f32(s_acc[g], h);
#if TB_POL_SETPOOL_MODE >= 1
            m_acc[g] = vmaxq_f32(m_acc[g], h);
#endif
        }
    }
    const float32x4_t vinv_n = vdupq_n_f32(inv_n_f);
    float32x4_t we[16];
    for (int g = 0; g < 16; ++g) {
        s_acc[g] = vmulq_f32(s_acc[g], vinv_n);
        float32x4_t w = vfmaq_f32(vld1q_f32(w2_bkt + g * 4), vld1q_f32(w2_mean_bkt + g * 4), s_acc[g]);
#if TB_POL_SETPOOL_MODE >= 1
        w = vfmaq_f32(w, vld1q_f32(w2_max_bkt + g * 4), m_acc[g]);
#endif
        we[g] = w;
    }
#if TB_POL_SETPOOL_MODE == 2
    static_assert((TB_POL_FILM_R % 4) == 0, "TB_POL_FILM_R must be a multiple of 4");
    for (int r = 0; r < TB_POL_FILM_R; r += 4) {
        const float* um0 = POL_U_MEAN_ALIGNED[r + 0];
        const float* um1 = POL_U_MEAN_ALIGNED[r + 1];
        const float* um2 = POL_U_MEAN_ALIGNED[r + 2];
        const float* um3 = POL_U_MEAN_ALIGNED[r + 3];
        const float* ux0 = POL_U_MAX_ALIGNED[r + 0];
        const float* ux1 = POL_U_MAX_ALIGNED[r + 1];
        const float* ux2 = POL_U_MAX_ALIGNED[r + 2];
        const float* ux3 = POL_U_MAX_ALIGNED[r + 3];
        float32x4_t d0 = vzero, d1 = vzero, d2 = vzero, d3 = vzero;
        for (int g = 0; g < 16; ++g) {
            const int off = g * 4;
            const float32x4_t sg = s_acc[g];
            const float32x4_t mg = m_acc[g];
            d0 = vfmaq_f32(d0, vld1q_f32(um0 + off), sg);
            d1 = vfmaq_f32(d1, vld1q_f32(um1 + off), sg);
            d2 = vfmaq_f32(d2, vld1q_f32(um2 + off), sg);
            d3 = vfmaq_f32(d3, vld1q_f32(um3 + off), sg);
            d0 = vfmaq_f32(d0, vld1q_f32(ux0 + off), mg);
            d1 = vfmaq_f32(d1, vld1q_f32(ux1 + off), mg);
            d2 = vfmaq_f32(d2, vld1q_f32(ux2 + off), mg);
            d3 = vfmaq_f32(d3, vld1q_f32(ux3 + off), mg);
        }
        float32x4_t p01 = vpaddq_f32(d0, d1);
        float32x4_t p23 = vpaddq_f32(d2, d3);
        float32x4_t vz  = vaddq_f32(vpaddq_f32(p01, p23), vld1q_f32(POL_B_U_ALIGNED + r));
        float32x4_t vc  = vminq_f32(vmaxq_f32(vz, vzero), vone);
        float32x4_t vhu4 = vmulq_f32(vc, vc);
        alignas(16) float hu4[4];
        vst1q_f32(hu4, vhu4);
        for (int k = 0; k < 4; ++k) {
            if (hu4[k] > 0.0f) {
                float32x4_t vhu = vdupq_n_f32(hu4[k]);
                const float* vo = POL_V_OUT_ALIGNED[r + k];
                for (int g = 0; g < 16; ++g) we[g] = vfmaq_f32(we[g], vhu, vld1q_f32(vo + g * 4));
            }
        }
    }
#endif
    for (int i = 0; i < n; ++i) {
        float32x4_t vs = vzero;
        for (int g = 0; g < 16; ++g) vs = vfmaq_f32(vs, vld1q_f32(H_buf[i] + g * 4), we[g]);
        float l = vaddvq_f32(vs);
        logits[i] = l;
        if (l > max_l) max_l = l;
    }
    (void)stunned_opp_f; (void)en_in_dash_f;
#else
    float b1_eff[TB_POL_H], db1_eff[TB_POL_H];
    for (int h = 0; h < TB_POL_H; ++h) {
        float v = POL_B1_ALIGNED[h]
                + POL_W1_T[20][h] * prog
                + POL_W1_T[21][h] * terr_diff
                + POL_W1_T[22][h] * energy_diff
                + POL_W1_T[23][h] * dist_norm
                + POL_W1_T[24][h] * e0_norm
                + POL_W1_T[25][h] * e1_norm
                + POL_W1_T[26][h] * stunned_opp_f
                + POL_W1_T[27][h] * en_in_dash_f;
        b1_eff[h] = v;
        if (has_dash) {
            float dv = v + POL_W1_T[2][h];
            if (e0 <= 5 && rem > 4) dv += POL_W1_T[14][h];
            else if (rem <= 8 && e0 >= 4) dv += POL_W1_T[14][h] * (-0.6f);
            db1_eff[h] = dv;
        }
    }
    float H_buf[10][TB_POL_H];
    float ctx_mean[TB_POL_H] = {};
    float ctx_max[TB_POL_H] = {};
    for (int i = 0; i < n; ++i) {
        const int a = acts[i];
        const bool is_dash = (a >= ACT_DASH_U && a <= ACT_DASH_R);
        float acc[TB_POL_H];
        std::memcpy(acc, is_dash ? db1_eff : b1_eff, sizeof(acc));
        auto add_1 = [&](int k) {
            const float* wk = POL_W1_T[k];
            for (int h = 0; h < TB_POL_H; ++h) acc[h] += wk[h];
        };
        auto add_v = [&](int k, float v) {
            const float* wk = POL_W1_T[k];
            for (int h = 0; h < TB_POL_H; ++h) acc[h] += wk[h] * v;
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

        for (int h = 0; h < TB_POL_H; ++h) {
            float c = (acc[h] <= 0.0f) ? 0.0f : ((acc[h] >= 1.0f) ? 1.0f : acc[h]);
            float hv = c * c;
            H_buf[i][h] = hv;
            ctx_mean[h] += hv;
            if (hv > ctx_max[h]) ctx_max[h] = hv;
        }
    }
    float w_eff[TB_POL_H];
    for (int h = 0; h < TB_POL_H; ++h) {
        ctx_mean[h] *= inv_n_f;
        float w = w2_bkt[h] + w2_mean_bkt[h] * ctx_mean[h];
#if TB_POL_SETPOOL_MODE >= 1
        w += w2_max_bkt[h] * ctx_max[h];
#endif
        w_eff[h] = w;
    }
#if TB_POL_SETPOOL_MODE == 2
    static_assert((TB_POL_FILM_R % 4) == 0, "TB_POL_FILM_R must be a multiple of 4");
    for (int r = 0; r < TB_POL_FILM_R; r += 4) {
        float z0 = POL_B_U_ALIGNED[r + 0];
        float z1 = POL_B_U_ALIGNED[r + 1];
        float z2 = POL_B_U_ALIGNED[r + 2];
        float z3 = POL_B_U_ALIGNED[r + 3];
        const float* um0 = POL_U_MEAN_ALIGNED[r + 0];
        const float* um1 = POL_U_MEAN_ALIGNED[r + 1];
        const float* um2 = POL_U_MEAN_ALIGNED[r + 2];
        const float* um3 = POL_U_MEAN_ALIGNED[r + 3];
        const float* ux0 = POL_U_MAX_ALIGNED[r + 0];
        const float* ux1 = POL_U_MAX_ALIGNED[r + 1];
        const float* ux2 = POL_U_MAX_ALIGNED[r + 2];
        const float* ux3 = POL_U_MAX_ALIGNED[r + 3];
        for (int h = 0; h < TB_POL_H; ++h) {
            const float sm = ctx_mean[h];
            const float sx = ctx_max[h];
            z0 += um0[h] * sm + ux0[h] * sx;
            z1 += um1[h] * sm + ux1[h] * sx;
            z2 += um2[h] * sm + ux2[h] * sx;
            z3 += um3[h] * sm + ux3[h] * sx;
        }
        const float zs[4] = {z0, z1, z2, z3};
        for (int k = 0; k < 4; ++k) {
            if (zs[k] > 0.0f) {
                const float hu = (zs[k] < 1.0f) ? (zs[k] * zs[k]) : 1.0f;
                const float* vo = POL_V_OUT_ALIGNED[r + k];
                for (int h = 0; h < TB_POL_H; ++h) w_eff[h] += hu * vo[h];
            }
        }
    }
#endif
    for (int i = 0; i < n; ++i) {
        float l = 0.0f;
        for (int h = 0; h < TB_POL_H; ++h) l += H_buf[i][h] * w_eff[h];
        logits[i] = l;
        if (l > max_l) max_l = l;
    }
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
