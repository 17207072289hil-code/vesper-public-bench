#pragma once
// V5.0-Gen7 Super-Teacher Core -- Part 02: RFC1924 Base85 Weight Codec & CRC32 Verification

namespace v37_st {

constexpr int TB_POL_IN   = 28;
constexpr int TB_POL_H    = 64;
constexpr int TB_POL_BKT  = 4;
#define TB_POL_SETPOOL_MODE 2
#define TB_POL_FILM_R 16

constexpr int P12_H2A     = 96;
constexpr int P11_N_SP    = 464;
constexpr int P11_N_SC    = 48;
constexpr int P11_H_SP_IN = 128;
constexpr int P11_H_SP    = 64;
constexpr int P11_H_SC    = 32;
constexpr int P11_H1      = 96;
constexpr int P11_H2      = 64;
constexpr int P11_BKT     = 6;

constexpr uint32_t V37_WEIGHTS_CRC32 = 0x3C9D8070u;
constexpr std::size_t V37_WEIGHTS_BYTES = 106136u;

alignas(64) inline float   POL_W1_T[28][64]{};
alignas(64) inline float   POL_B1_ALIGNED[64]{};
alignas(64) inline float   POL_W2_ALIGNED[4][64]{};
alignas(64) inline float   POL_W2_MEAN_ALIGNED[4][64]{};
alignas(64) inline float   POL_W2_MAX_ALIGNED[4][64]{};
alignas(64) inline float   POL_U_MEAN_ALIGNED[16][64]{};
alignas(64) inline float   POL_U_MAX_ALIGNED[16][64]{};
alignas(64) inline float   POL_B_U_ALIGNED[16]{};
alignas(64) inline float   POL_V_OUT_ALIGNED[16][64]{};

alignas(32) inline int8_t  P11_W_SP[464][128]{};
alignas(32) inline int16_t P11_B_SP[128]{};
alignas(32) inline int16_t P11_W_PSQT[464][6]{};
alignas(32) inline int8_t  P11_W_SC1[32][48]{};
alignas(32) inline int32_t P11_B_SC1_ADJ[32]{};
alignas(64) inline int8_t  P12_W2A[96][96]{};
alignas(64) inline int32_t P12_B2A[96]{};
alignas(64) inline int8_t  P11_W2[64][96]{};
alignas(32) inline int32_t P11_B2[64]{};
alignas(32) inline int8_t  P11_W3[6][64]{};
alignas(32) inline int32_t P11_B3[6]{};

inline uint32_t v37_crc32(const uint8_t* data, std::size_t n) noexcept {
    uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < n; ++i) {
        c ^= data[i];
        for (int b = 0; b < 8; ++b) {
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        }
    }
    return ~c;
}

inline void decode_v37_weights() {
    static constexpr const char B85_ALPHA[] =
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";
    int8_t lut[128];
    std::memset(lut, -1, sizeof(lut));
    for (int i = 0; i < 85; ++i) {
        lut[static_cast<unsigned char>(B85_ALPHA[i])] = static_cast<int8_t>(i);
    }

    const char* parts[5] = { V37_W_B85_1, V37_W_B85_2, V37_W_B85_3, V37_W_B85_4, V37_W_B85_5 };
    std::vector<uint8_t> raw;
    raw.reserve(V37_WEIGHTS_BYTES);

    for (int p = 0; p < 5; ++p) {
        const char* s = parts[p];
        const std::size_t len = std::strlen(s);
        for (std::size_t i = 0; i + 4 < len; i += 5) {
            uint32_t acc = 0u;
            for (int k = 0; k < 5; ++k) {
                const unsigned char ch = static_cast<unsigned char>(s[i + static_cast<std::size_t>(k)]);
                const int v = (ch < 128u) ? static_cast<int>(lut[ch]) : -1;
                if (v < 0) {
                    std::fprintf(stderr, "[FATAL] Invalid Base85 char in V5.0-Gen7 weight blob\n");
                    std::abort();
                }
                acc = acc * 85u + static_cast<uint32_t>(v);
            }
            raw.push_back(static_cast<uint8_t>((acc >> 24) & 0xFFu));
            raw.push_back(static_cast<uint8_t>((acc >> 16) & 0xFFu));
            raw.push_back(static_cast<uint8_t>((acc >> 8) & 0xFFu));
            raw.push_back(static_cast<uint8_t>(acc & 0xFFu));
        }
    }

    if (raw.size() != V37_WEIGHTS_BYTES) {
        std::fprintf(stderr, "[FATAL] Weight size mismatch: got %zu, expected %zu\n",
                     raw.size(), V37_WEIGHTS_BYTES);
        std::abort();
    }
    const uint32_t got_crc = v37_crc32(raw.data(), raw.size());
    if (got_crc != V37_WEIGHTS_CRC32) {
        std::fprintf(stderr, "[FATAL] Weight CRC32 mismatch: got 0x%08X, expected 0x%08X\n",
                     got_crc, V37_WEIGHTS_CRC32);
        std::abort();
    }

    std::size_t off = 0u;
    auto pull = [&](void* dst, std::size_t bytes) {
        std::memcpy(dst, raw.data() + off, bytes);
        off += bytes;
    };

    pull(POL_W1_T, sizeof(POL_W1_T));
    pull(POL_B1_ALIGNED, sizeof(POL_B1_ALIGNED));
    pull(POL_W2_ALIGNED, sizeof(POL_W2_ALIGNED));
    pull(POL_W2_MEAN_ALIGNED, sizeof(POL_W2_MEAN_ALIGNED));
    pull(POL_W2_MAX_ALIGNED, sizeof(POL_W2_MAX_ALIGNED));
    pull(POL_U_MEAN_ALIGNED, sizeof(POL_U_MEAN_ALIGNED));
    pull(POL_U_MAX_ALIGNED, sizeof(POL_U_MAX_ALIGNED));
    pull(POL_B_U_ALIGNED, sizeof(POL_B_U_ALIGNED));
    pull(POL_V_OUT_ALIGNED, sizeof(POL_V_OUT_ALIGNED));
    pull(P11_W_SP, sizeof(P11_W_SP));
    pull(P11_B_SP, sizeof(P11_B_SP));
    pull(P11_W_PSQT, sizeof(P11_W_PSQT));
    pull(P11_W_SC1, sizeof(P11_W_SC1));
    pull(P11_B_SC1_ADJ, sizeof(P11_B_SC1_ADJ));
    pull(P12_W2A, sizeof(P12_W2A));
    pull(P12_B2A, sizeof(P12_B2A));
    pull(P11_W2, sizeof(P11_W2));
    pull(P11_B2, sizeof(P11_B2));
    pull(P11_W3, sizeof(P11_W3));
    pull(P11_B3, sizeof(P11_B3));
}

} // namespace v37_st
