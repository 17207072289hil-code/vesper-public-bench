#pragma once
// V3.7 Super-Teacher Core — Part 03: L1 HotWeights, Row/Ego LUTs & 48 Scalar Features
namespace v37_st {
alignas(64) int16_t SP_SINGLE_I16[P11_N_SP][P11_H_SP_IN];
alignas(64) int16_t ROW_LUT_OWN0[7][128][P11_H_SP_IN];
alignas(64) int16_t ROW_LUT_OWN1[7][128][P11_H_SP_IN];
alignas(64) int16_t EGO_LUT[4][512][P11_H_SP_IN];

alignas(64) int16_t PSQT_BKT[P11_BKT][P11_N_SP];
alignas(64) int16_t ROW_LUT_PSQT_OWN0[P11_BKT][7][128];
alignas(64) int16_t ROW_LUT_PSQT_OWN1[P11_BKT][7][128];
alignas(64) int16_t EGO_LUT_PSQT[P11_BKT][4][512];

#if defined(TB_USE_AVX512_VNNI)
// 48 KiB L1d Compact Hot Weight Packing (17,600 B = 17.19 KiB / 35.8% L1d)
// Hybrid AVX2-Spatial (8xYMM) + AVX-512-VNNI-MLP (vpdpbusd) + 32xZMM Policy
struct alignas(64) HotWeightsL1 {
    // Value L1/L2/L3 weights (~8.5 KiB)
    alignas(64) int8_t  W_SC1_512[12][128];   // 1,536 B (12 * 32 * 4)
    alignas(64) int8_t  W2A_512[24][384];     // 9,216 B (24 * 96 * 4) — P12-DeepHead L2a
    alignas(64) int8_t  W2_512[24][256];      // 6,144 B (24 * 64 * 4) — P12-DeepHead L2b
    alignas(64) int8_t  W3_512[P11_BKT][64];   //   384 B
    alignas(64) int16_t B_SP_512[128];        //   256 B
    alignas(64) int32_t B_SC1_512[32];        //   128 B
    alignas(64) int32_t B2A_512[P12_H2A];     //   384 B
    alignas(64) int32_t B2_512[64];           //   256 B
    alignas(64) int32_t B3_512[P11_BKT];       //    24 B
    // Policy base FP32 weights (~8.4 KiB)
    alignas(64) float   POL_W1_512[28][64];   // 7,168 B
    alignas(64) float   POL_B1_512[64];       //   256 B
    alignas(64) float   POL_W2_512[4][64];    // 1,024 B
    // Branchless Ego 3x3 shift/mask LUT (49 * 3 * 2 = 294 B)
    alignas(64) uint8_t EGO_SH0[49], EGO_SH1[49], EGO_SH2[49];
    alignas(64) uint8_t EGO_M0[49],  EGO_M1[49],  EGO_M2[49];
};
static_assert(sizeof(HotWeightsL1) <= 28672, "HotWeightsL1 (P12-DeepHead) must fit <= 28 KiB in 48 KiB L1d");
alignas(64) HotWeightsL1 HOT_L1;

[[maybe_unused]] constexpr int PACK16_PERM[32] = {
     0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23,
     8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
};

__attribute__((always_inline)) inline uint16_t extract_ego3x3_branchless(uint64_t bb, int sq, int c) {
    uint32_t r0 = static_cast<uint32_t>((bb >> HOT_L1.EGO_SH0[sq]) & HOT_L1.EGO_M0[sq]);
    uint32_t r1 = static_cast<uint32_t>((bb >> HOT_L1.EGO_SH1[sq]) & HOT_L1.EGO_M1[sq]);
    uint32_t r2 = static_cast<uint32_t>((bb >> HOT_L1.EGO_SH2[sq]) & HOT_L1.EGO_M2[sq]);
    uint32_t m0 = ((r0 << 1) >> c) & 7U;
    uint32_t m1 = ((r1 << 1) >> c) & 7U;
    uint32_t m2 = ((r2 << 1) >> c) & 7U;
    return static_cast<uint16_t>(m0 | (m1 << 3) | (m2 << 6));
}
#elif defined(TB_USE_AVX2)
// AVX2 Zero-HSUM 4-byte-blocked outer-product weights
alignas(64) int8_t W_SC1_T[12][128];
alignas(64) int8_t W2A_T_LIN[24][384];
alignas(64) int8_t W2_T_PERM[24][256];
alignas(64) int8_t W3_PERM[P11_BKT][P11_H2];

[[maybe_unused]] constexpr int PACK16_PERM[32] = {
     0, 1, 2, 3, 4, 5, 6, 7, 16,17,18,19,20,21,22,23,
     8, 9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31
};
constexpr int PACK32_PERM[32] = {
     0, 1, 2, 3, 8, 9,10,11, 16,17,18,19,24,25,26,27,
     4, 5, 6, 7,12,13,14,15, 20,21,22,23,28,29,30,31
};
#elif defined(TB_USE_SSE2)
// Pure 128-bit SSE2 PMADDWD (2-input x 4-output int16) outer-product weights
// Contiguous-pair spatial bias: [0..31 | 64..95 | 32..63 | 96..127]
alignas(64) int16_t B_SP_SSE2[P11_H_SP_IN];
alignas(64) int16_t W_SC1_T_I16[24][64];        // 24 pairs (48 inputs) x 32 outputs x 2 int16 = 3 KiB
alignas(64) int16_t W2A_T_I16_THIRD[3][48][64]; // 3 thirds x 48 pairs (96 inputs) x 32 outputs x 2 int16 = 3 x 6 KiB
alignas(64) int16_t W2_T_I16_HALF[2][48][64];   // 2 halves x 48 pairs (96 inputs) x 32 outputs x 2 int16 = 2 x 6 KiB
alignas(64) int16_t W3_I16[P11_BKT][P11_H2];      // 6 buckets x 64 int16 = 768 B
#endif

inline void init_tb_luts() {
#if defined(TB_USE_SSE2)
    // Contiguous-pair spatial layout [0..31 | 64..95 | 32..63 | 96..127]
    // Each paired 8-XMM pass reads 128 contiguous bytes (2 adjacent cache lines)
    for (int i = 0; i < 32; ++i) {
        B_SP_SSE2[0  + i] = P11_B_SP[0  + i];
        B_SP_SSE2[32 + i] = P11_B_SP[64 + i];
        B_SP_SSE2[64 + i] = P11_B_SP[32 + i];
        B_SP_SSE2[96 + i] = P11_B_SP[96 + i];
    }
    for (int idx = 0; idx < P11_N_SP; ++idx) {
        for (int i = 0; i < 32; ++i) {
            SP_SINGLE_I16[idx][0  + i] = static_cast<int16_t>(P11_W_SP[idx][0  + i]);
            SP_SINGLE_I16[idx][32 + i] = static_cast<int16_t>(P11_W_SP[idx][64 + i]);
            SP_SINGLE_I16[idx][64 + i] = static_cast<int16_t>(P11_W_SP[idx][32 + i]);
            SP_SINGLE_I16[idx][96 + i] = static_cast<int16_t>(P11_W_SP[idx][96 + i]);
        }
        for (int b = 0; b < P11_BKT; ++b) PSQT_BKT[b][idx] = P11_W_PSQT[idx][b];
    }
#else
    for (int i = 0; i < P11_N_SP; ++i) {
        for (int h = 0; h < P11_H_SP_IN; ++h) SP_SINGLE_I16[i][h] = static_cast<int16_t>(P11_W_SP[i][h]);
        for (int b = 0; b < P11_BKT; ++b)     PSQT_BKT[b][i] = P11_W_PSQT[i][b];
    }
#endif
    for (int r = 0; r < 7; ++r) {
        for (int m = 0; m < 128; ++m) {
            for (int h = 0; h < P11_H_SP_IN; ++h) {
                int16_t s0 = 0, s1 = 0;
                for (int c = 0; c < 7; ++c) {
                    if (m & (1 << c)) {
                        s0 += SP_SINGLE_I16[r * 7 + c][h];
                        s1 += SP_SINGLE_I16[49 + r * 7 + c][h];
                    }
                }
                ROW_LUT_OWN0[r][m][h] = s0;
                ROW_LUT_OWN1[r][m][h] = s1;
            }
            for (int b = 0; b < P11_BKT; ++b) {
                int16_t p0 = 0, p1 = 0;
                for (int c = 0; c < 7; ++c) {
                    if (m & (1 << c)) {
                        p0 += PSQT_BKT[b][r * 7 + c];
                        p1 += PSQT_BKT[b][49 + r * 7 + c];
                    }
                }
                ROW_LUT_PSQT_OWN0[b][r][m] = p0;
                ROW_LUT_PSQT_OWN1[b][r][m] = p1;
            }
        }
    }
    constexpr int EGO_BASE[4] = {392, 401, 428, 437};
    for (int ch = 0; ch < 4; ++ch) {
        int base = EGO_BASE[ch];
        for (int m = 0; m < 512; ++m) {
            for (int h = 0; h < P11_H_SP_IN; ++h) {
                int16_t s = 0;
                for (int bit = 0; bit < 9; ++bit) if (m & (1 << bit)) s += SP_SINGLE_I16[base + bit][h];
                EGO_LUT[ch][m][h] = s;
            }
            for (int b = 0; b < P11_BKT; ++b) {
                int16_t p = 0;
                for (int bit = 0; bit < 9; ++bit) if (m & (1 << bit)) p += PSQT_BKT[b][base + bit];
                EGO_LUT_PSQT[b][ch][m] = p;
            }
        }
    }
#if defined(TB_USE_AVX512_VNNI)
    std::memcpy(HOT_L1.B_SP_512,  P11_B_SP,      sizeof(P11_B_SP));
    std::memcpy(HOT_L1.B_SC1_512, P11_B_SC1_ADJ, sizeof(P11_B_SC1_ADJ));
    std::memcpy(HOT_L1.B2A_512,   P12_B2A,       sizeof(P12_B2A));
    std::memcpy(HOT_L1.B2_512,    P11_B2,        sizeof(P11_B2));
    std::memcpy(HOT_L1.B3_512,    P11_B3,        sizeof(P11_B3));
    std::memcpy(HOT_L1.W3_512,    P11_W3,        sizeof(P11_W3));

    for (int k = 0; k < 12; ++k) {
        for (int out = 0; out < P11_H_SC; ++out) {
            for (int c = 0; c < 4; ++c) {
                HOT_L1.W_SC1_512[k][out * 4 + c] = P11_W_SC1[out][k * 4 + c];
            }
        }
    }
    // P12-DeepHead: h1 and h2a are linear (unpermuted in 1 cycle via vpermq 0xD8)
    for (int k = 0; k < 24; ++k) {
        for (int out = 0; out < P12_H2A; ++out) {
            for (int c = 0; c < 4; ++c) {
                HOT_L1.W2A_512[k][out * 4 + c] = P12_W2A[out][k * 4 + c];
            }
        }
        for (int out = 0; out < P11_H2; ++out) {
            for (int c = 0; c < 4; ++c) {
                HOT_L1.W2_512[k][out * 4 + c] = P11_W2[out][k * 4 + c];
            }
        }
    }

    std::memcpy(HOT_L1.POL_W1_512, POL_W1_T,       sizeof(POL_W1_T));
    std::memcpy(HOT_L1.POL_B1_512, POL_B1_ALIGNED, sizeof(POL_B1_ALIGNED));
    std::memcpy(HOT_L1.POL_W2_512, POL_W2_ALIGNED, sizeof(POL_W2_ALIGNED));

    for (int sq = 0; sq < 49; ++sq) {
        int r = sq / 7;
        HOT_L1.EGO_SH0[sq] = (r > 0) ? static_cast<uint8_t>((r - 1) * 7) : 0;
        HOT_L1.EGO_M0[sq]  = (r > 0) ? 0x7FU : 0;
        HOT_L1.EGO_SH1[sq] = static_cast<uint8_t>(r * 7);
        HOT_L1.EGO_M1[sq]  = 0x7FU;
        HOT_L1.EGO_SH2[sq] = (r < 6) ? static_cast<uint8_t>((r + 1) * 7) : 0;
        HOT_L1.EGO_M2[sq]  = (r < 6) ? 0x7FU : 0;
    }
#elif defined(TB_USE_AVX2)
    for (int k = 0; k < 12; ++k) {
        for (int out = 0; out < P11_H_SC; ++out) {
            for (int c = 0; c < 4; ++c) {
                W_SC1_T[k][out * 4 + c] = P11_W_SC1[out][k * 4 + c];
            }
        }
    }
    for (int k = 0; k < 24; ++k) {
        for (int out = 0; out < P12_H2A; ++out) {
            for (int c = 0; c < 4; ++c) {
                W2A_T_LIN[k][out * 4 + c] = P12_W2A[out][k * 4 + c];
            }
        }
        for (int out = 0; out < P11_H2; ++out) {
            for (int c = 0; c < 4; ++c) {
                W2_T_PERM[k][out * 4 + c] = P11_W2[out][k * 4 + c];
            }
        }
    }
    for (int b = 0; b < P11_BKT; ++b) {
        for (int i = 0; i < 32; ++i) {
            W3_PERM[b][i]      = P11_W3[b][PACK32_PERM[i]];
            W3_PERM[b][32 + i] = P11_W3[b][32 + PACK32_PERM[i]];
        }
    }
#elif defined(TB_USE_SSE2)
    for (int k = 0; k < 24; ++k) {
        for (int out = 0; out < P11_H_SC; ++out) {
            W_SC1_T_I16[k][out * 2 + 0] = static_cast<int16_t>(P11_W_SC1[out][k * 2 + 0]);
            W_SC1_T_I16[k][out * 2 + 1] = static_cast<int16_t>(P11_W_SC1[out][k * 2 + 1]);
        }
    }
    for (int t = 0; t < 3; ++t) {
        const int h_off = t * 32;
        for (int k = 0; k < 48; ++k) {
            for (int out = 0; out < 32; ++out) {
                W2A_T_I16_THIRD[t][k][out * 2 + 0] = static_cast<int16_t>(P12_W2A[h_off + out][k * 2 + 0]);
                W2A_T_I16_THIRD[t][k][out * 2 + 1] = static_cast<int16_t>(P12_W2A[h_off + out][k * 2 + 1]);
            }
        }
    }
    for (int half = 0; half < 2; ++half) {
        const int h_off = half * 32;
        for (int k = 0; k < 48; ++k) {
            for (int out = 0; out < 32; ++out) {
                W2_T_I16_HALF[half][k][out * 2 + 0] = static_cast<int16_t>(P11_W2[h_off + out][k * 2 + 0]);
                W2_T_I16_HALF[half][k][out * 2 + 1] = static_cast<int16_t>(P11_W2[h_off + out][k * 2 + 1]);
            }
        }
    }
    for (int b = 0; b < P11_BKT; ++b) {
        for (int i = 0; i < P11_H2; ++i) {
            W3_I16[b][i] = static_cast<int16_t>(P11_W3[b][i]);
        }
    }
#endif
}

__attribute__((always_inline)) inline uint16_t extract_ego3x3_fast(uint64_t bb, int r, int c) {
    uint16_t m = 0;
    if (r > 0) {
        uint32_t row = static_cast<uint32_t>((bb >> ((r - 1) * 7)) & 0x7FU);
        m |= static_cast<uint16_t>(((row << 1) >> c) & 7U);
    }
    {
        uint32_t row = static_cast<uint32_t>((bb >> (r * 7)) & 0x7FU);
        m |= static_cast<uint16_t>((((row << 1) >> c) & 7U) << 3);
    }
    if (r < 6) {
        uint32_t row = static_cast<uint32_t>((bb >> ((r + 1) * 7)) & 0x7FU);
        m |= static_cast<uint16_t>((((row << 1) >> c) & 7U) << 6);
    }
    return m;
}

__attribute__((always_inline)) inline void compute_48_scalar_features(const State& __restrict st, float f[48]) {
    const int rem = MAX_TURNS - st.turn;
    const float prog = st.turn * (1.0f / 60.0f);
    const uint64_t own0 = st.own[0], own1 = st.own[1];
    const int c0_cnt = fast_popcnt(own0), c1_cnt = fast_popcnt(own1);
    const int cdiff = c0_cnt - c1_cnt;
    const float terr_diff = cdiff * 0.05f;
    const int e0 = st.energy[0], e1 = st.energy[1];
    const int p0 = st.pos[0], p1 = st.pos[1];
    const int dist = MANHATTAN_LUT[p0][p1];

    f[0] = prog;
    f[1] = rem * (1.0f / 60.0f);
    f[2] = terr_diff;
    f[3] = terr_diff * prog * prog;
    f[4] = std::max(-30, std::min(30, e0 - e1)) * (1.0f / 15.0f);
    f[5] = E_LOW_LUT[std::min(7, std::max(0, e0))];
    f[6] = E_LOW_LUT[std::min(7, std::max(0, e1))];
    f[7] = std::min(e0, 40) * 0.05f;
    f[8] = std::min(e1, 40) * 0.05f;
    f[9] = static_cast<float>(st.stunned[0] != 0);
    f[10] = static_cast<float>(st.stunned[1] != 0);
    f[11] = dist * (1.0f / 12.0f);
    const bool dash_ok0 = (dist <= 2) & (e0 >= 3) & (!st.stunned[0]);
    const bool dash_ok1 = (dist <= 2) & (e1 >= 3) & (!st.stunned[1]);
    f[12] = static_cast<float>(dash_ok0);
    f[13] = static_cast<float>(dash_ok1);

    const uint64_t empty = (~(own0 | own1)) & BOARD_MASK;
    const uint64_t adj1_p0 = ADJ1_MASK[p0], adj1_p1 = ADJ1_MASK[p1];
    const uint64_t adj2_p0 = ADJ2_MASK[p0], adj2_p1 = ADJ2_MASK[p1];

    const int f1_me = fast_popcnt(adj1_p0 & own1) * 2 + fast_popcnt(adj1_p0 & empty);
    const int f1_en = fast_popcnt(adj1_p1 & own0) * 2 + fast_popcnt(adj1_p1 & empty);
    f[14] = (f1_me - f1_en) * 0.125f;

    const int a2_me_en = fast_popcnt(adj2_p0 & own1);
    const int a2_en_me = fast_popcnt(adj2_p1 & own0);
    const int f2_me = a2_me_en * 2 + fast_popcnt(adj2_p0 & empty);
    const int f2_en = a2_en_me * 2 + fast_popcnt(adj2_p1 & empty);
    f[15] = (f2_me - f2_en) * 0.0625f;

    const int vor_me = fast_popcnt(VOR_ME_MASK[p0][p1] & ~own0);
    const int vor_en = fast_popcnt(VOR_ME_MASK[p1][p0] & ~own1);
    f[16] = (vor_me - vor_en) * 0.04f;
    f[17] = (static_cast<int>(CENTER_DIST[p1]) - static_cast<int>(CENTER_DIST[p0])) * (1.0f / 6.0f);

    const uint8_t* d0_row = MANHATTAN_LUT[p0];
    const uint8_t* d1_row = MANHATTAN_LUT[p1];
    if (st.orb_mask) {
        int bd0 = 14, bd1 = 14;
        uint64_t m = st.orb_mask;
        while (m) {
            int idx = __builtin_ctzll(m); m &= m - 1;
            int d0 = d0_row[idx], d1 = d1_row[idx];
            bd0 = (d0 < bd0) ? d0 : bd0;
            bd1 = (d1 < bd1) ? d1 : bd1;
        }
        f[18] = ORB_DIST_VAL[bd0] - ORB_DIST_VAL[bd1];
    } else f[18] = 0.0f;

    if (st.ovl_mask) {
        int bd0 = 14, bd1 = 14;
        uint64_t m = st.ovl_mask;
        while (m) {
            int idx = __builtin_ctzll(m); m &= m - 1;
            int d0 = d0_row[idx], d1 = d1_row[idx];
            bd0 = (d0 < bd0) ? d0 : bd0;
            bd1 = (d1 < bd1) ? d1 : bd1;
        }
        f[19] = ORB_DIST_VAL[bd0] - ORB_DIST_VAL[bd1];
    } else f[19] = 0.0f;

    f[20] = fast_popcnt(st.trap[0]) * (1.0f / 3.0f);
    f[21] = fast_popcnt(st.trap[1]) * (1.0f / 3.0f);
    const int tp_me = fast_popcnt(st.trap[0] & WITHIN2_MASK[p1]);
    const int tp_en = fast_popcnt(st.trap[1] & WITHIN2_MASK[p0]);
    f[22] = (tp_me - tp_en) * (1.0f / 3.0f);

    if (__builtin_expect(rem <= 15, 0)) {
        f[23] = (std::min(e0 / 3, rem) - std::min(e1 / 3, rem)) * 0.1f;
        const int eff0 = std::max(0, std::min(15, rem - static_cast<int>(st.stunned[0])));
        const int eff1 = std::max(0, std::min(15, rem - static_cast<int>(st.stunned[1])));
        const int raw_md0 = std::max(0, (e0 - 1) / 3);
        const int raw_md1 = std::max(0, (e1 - 1) / 3);
        const int md0_7 = std::min(7, raw_md0);
        const int md1_7 = std::min(7, raw_md1);
        const int lm35 = fast_popcnt(own0 & ~REACH_LUT[p1][eff1][md1_7]);
        const int le35 = fast_popcnt(own1 & ~REACH_LUT[p0][eff0][md0_7]);
        f[35] = (lm35 - le35) * 0.05f;
        if (rem <= 11) {
            const int md0_6 = std::min(6, raw_md0);
            const int md1_6 = std::min(6, raw_md1);
            if (md0_6 == md0_7 && md1_6 == md1_7) {
                f[24] = f[35];
            } else {
                const int lm = fast_popcnt(own0 & ~REACH_LUT[p1][eff1][md1_6]);
                const int le = fast_popcnt(own1 & ~REACH_LUT[p0][eff0][md0_6]);
                f[24] = (lm - le) * 0.05f;
            }
        } else {
            f[24] = 0.0f;
        }
        float urg = static_cast<float>(cdiff) * INV_LUT[std::max(2, rem)];
        f[46] = std::max(-2.0f, std::min(2.0f, urg));
    } else {
        f[23] = 0.0f;
        f[24] = 0.0f;
        f[35] = 0.0f;
        f[46] = 0.0f;
    }

    const uint64_t safe0 = BOARD_MASK & ~st.trap[1];
    const uint64_t safe1 = BOARD_MASK & ~st.trap[0];
    uint64_t s0 = 1ULL << p0, s1 = 1ULL << p1;
    uint64_t fr0, fr1;
    uint64_t v0_m = 0, v1_m = 0;
    {
        uint64_t n0 = st.stunned[0] ? 0ULL : ((adj1_p0 | ((e0 >= 4) ? DASH1_MASK[p0] : 0ULL)) & safe0);
        uint64_t n1 = st.stunned[1] ? 0ULL : ((adj1_p1 | ((e1 >= 4) ? DASH1_MASK[p1] : 0ULL)) & safe1);
        v0_m = (n0 & ~s1 & ~n1);
        v1_m = (n1 & ~s0 & ~n0);
        s0 |= n0; s1 |= n1;
        fr0 = st.stunned[0] ? s0 : n0;
        fr1 = st.stunned[1] ? s1 : n1;
    }
    {
        uint64_t n0 = expand1(fr0) & safe0 & ~s0;
        uint64_t n1 = expand1(fr1) & safe1 & ~s1;
        v0_m |= (n0 & ~s1 & ~n1);
        v1_m |= (n1 & ~s0 & ~n0);
        s0 |= n0; s1 |= n1;
        fr0 = n0; fr1 = n1;
    }
    {
        uint64_t n0 = expand1(fr0) & safe0 & ~s0;
        uint64_t n1 = expand1(fr1) & safe1 & ~s1;
        v0_m |= (n0 & ~s1 & ~n1);
        v1_m |= (n1 & ~s0 & ~n0);
    }
    const int dyn_v0 = fast_popcnt(v0_m & own1) * 2 + fast_popcnt(v0_m & empty);
    const int dyn_v1 = fast_popcnt(v1_m & own0) * 2 + fast_popcnt(v1_m & empty);
    f[25] = (dyn_v0 - dyn_v1) * 0.04f;
    f[26] = (f1_me + f2_me) * 0.05f;
    f[27] = (f1_en + f2_en) * 0.05f;
    f[28] = E_CRIT_LUT[std::min(4, std::max(0, e0))];
    f[29] = E_CRIT_LUT[std::min(4, std::max(0, e1))];
    f[30] = static_cast<float>(dash_ok0 & (e0 > e1));
    f[31] = static_cast<float>(dash_ok1 & (e1 > e0));

    const int deg0 = static_cast<int>(LEGAL_DIR_CNT[p0]);
    const int deg1 = static_cast<int>(LEGAL_DIR_CNT[p1]);
    const int trap_adj0 = fast_popcnt(st.trap[1] & adj1_p0);
    const int trap_adj1 = fast_popcnt(st.trap[0] & adj1_p1);
    const int safe_deg0 = deg0 - trap_adj0;
    const int safe_deg1 = deg1 - trap_adj1;
    f[32] = safe_deg0 * 0.25f;
    f[33] = safe_deg1 * 0.25f;
    const int esum = std::max(4, e0 + e1);
    f[34] = static_cast<float>(e0 - e1) * ((esum < 4096) ? INV_LUT[esum] : (1.0f / static_cast<float>(esum)));
    f[36] = (fast_popcnt(own0 & CENTER3x3) - fast_popcnt(own1 & CENTER3x3)) * (1.0f / 9.0f);
    f[37] = trap_adj0 * (1.0f / 3.0f);
    f[38] = trap_adj1 * (1.0f / 3.0f);
    f[39] = (a2_me_en - a2_en_me) * 0.125f;

    uint64_t r2_safe0, r2_safe1;
    if (__builtin_expect(st.trap[1] == 0, 1)) {
        r2_safe0 = adj1_p0 | adj2_p0;
    } else {
        const uint64_t r1_0 = adj1_p0 & safe0;
        r2_safe0 = (r1_0 | expand1(r1_0)) & safe0 & ~(1ULL << p0);
    }
    if (__builtin_expect(st.trap[0] == 0, 1)) {
        r2_safe1 = adj1_p1 | adj2_p1;
    } else {
        const uint64_t r1_1 = adj1_p1 & safe1;
        r2_safe1 = (r1_1 | expand1(r1_1)) & safe1 & ~(1ULL << p1);
    }
    f[40] = (fast_popcnt(r2_safe0 & empty) - fast_popcnt(r2_safe1 & empty)) * 0.125f;

    const int choke0 = trap_adj0 * 2 + fast_popcnt(st.trap[1] & adj2_p0);
    const int choke1 = trap_adj1 * 2 + fast_popcnt(st.trap[0] & adj2_p1);
    f[41] = static_cast<float>(choke0) * CHOKE_INV[deg0];
    f[42] = static_cast<float>(choke1) * CHOKE_INV[deg1];
    f[43] = f[4] * f[1];

    const float prox_mul = PROX_MUL_LUT[dist];
    f[44] = (1.0f - f[32]) * prox_mul;
    f[45] = (1.0f - f[33]) * prox_mul;

    const uint64_t reach_atk0 = ((e0 >= 3 && !st.stunned[0]) ? (adj1_p0 | DASH1_MASK[p0]) : adj1_p0) & safe0;
    const uint64_t reach_atk1 = ((e1 >= 3 && !st.stunned[1]) ? (adj1_p1 | DASH1_MASK[p1]) : adj1_p1) & safe1;
    const int steal0 = fast_popcnt(reach_atk0 & own1) + fast_popcnt(reach_atk0 & st.orb_mask) * 2;
    const int steal1 = fast_popcnt(reach_atk1 & own0) + fast_popcnt(reach_atk1 & st.orb_mask) * 2;
    f[47] = std::max(-2.0f, std::min(2.0f, (steal0 - steal1) * 0.25f));
}

__attribute__((always_inline)) inline float eval_terminal(const State& st, bool smooth_endgame) {
    if (!smooth_endgame) {
        if (st.terminal == 1) return 1.0f;
        if (st.terminal == -1) return 0.0f;
        return 0.5f;
    }
    if (st.terminal == 2) return 0.5f;
    int cdiff = fast_popcnt(st.own[0]) - fast_popcnt(st.own[1]);
    float frac = std::min(1.0f, std::max(0.0f, std::abs(cdiff) * 0.1f));
    if (st.terminal == 1) return (st.energy[1] <= 0) ? 1.0f : (0.95f + 0.05f * frac);
    return (st.energy[0] <= 0) ? 0.0f : (0.05f - 0.05f * frac);
}


inline void init_v37_all() {
    static std::once_flag once;
    std::call_once(once, []() {
        decode_v37_weights();
        init_tables();
        init_tb_luts();
    });
}
} // namespace v37_st
