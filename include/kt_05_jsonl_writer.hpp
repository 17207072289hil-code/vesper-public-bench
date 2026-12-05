#pragma once
#ifndef VESPER_KT_05_JSONL_WRITER_HPP
#define VESPER_KT_05_JSONL_WRITER_HPP 1
// =============================================================================
// kt_05_jsonl_writer.hpp
// Dual-Compatible High-Speed JSONL Writer + Streaming SHA-256 (<18 KB, Zero Deps)
//
// Guarantees:
//   1. 64 KiB thread-local staging buffer with low-lock batched fwrite.
//   2. 100% backward-compatible with pull_public_release_to_hot96.py required fields:
//      own0/1, trap0/1, orb, ovl, final_own0/1, pos0/1, energy0/1, stunned0/1,
//      turn, rem, value [-1,1], y_distill [0,1], y_q [0,1], wdl, p0_policy,
//      p1_policy, score_diff, score_norm, outcome, is_exact_eg, nodes.
//   3. Embeds full `oracle_v1` extension block:
//      tier, nodes, exact_rem, policy_24d, soft_policy_t4, terr_49_cls,
//      terr_49_q8, terr_diff_3t, energy_diff_3t, v_short, cliff, canon16,
//      nash_gap, z2_ulp_err.
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

namespace vesper_cloud_teacher {

// =============================================================================
// 1. Self-Contained Streaming SHA-256 (Zero External Dependencies)
// =============================================================================
class StreamingSha256 {
public:
    StreamingSha256() noexcept { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_bits_ = 0ULL;
        buf_len_ = 0u;
    }

    void update(const uint8_t* data, std::size_t len) noexcept {
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        std::size_t off = 0u;
        if (buf_len_ > 0u) {
            const std::size_t take = std::min(64u - buf_len_, len);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
        while (off + 64u <= len) {
            compress(data + off);
            off += 64u;
        }
        if (off < len) {
            buf_len_ = len - off;
            std::memcpy(buf_, data + off, buf_len_);
        }
    }

    void update(const char* data, std::size_t len) noexcept {
        update(reinterpret_cast<const uint8_t*>(data), len);
    }

    std::string hex_digest() noexcept {
        uint8_t pad[64]{};
        pad[0] = 0x80u;
        const std::size_t pad_len = (buf_len_ < 56u) ? (56u - buf_len_) : (120u - buf_len_);
        uint64_t saved_bits = total_bits_;
        update(pad, pad_len);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((saved_bits >> (56 - 8 * i)) & 0xFFu);
        }
        update(len_be, 8u);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[static_cast<std::size_t>(i * 8 + j)] = kHex[(h_[i] >> (28 - 4 * j)) & 0xFu];
            }
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t    h_[8]{};
    uint64_t    total_bits_ = 0ULL;
    uint8_t     buf_[64]{};
    std::size_t buf_len_ = 0u;
};

// =============================================================================
// 2. Dual-Compatible JSONL Line Formatter
// =============================================================================
inline float safe_f32(float x, float lo, float hi) noexcept {
    if (!std::isfinite(x)) return 0.0f;
    return std::clamp(x, lo, hi);
}

inline void append_float_array(std::string& dst, const float* arr, int n, int prec = 4) {
    char tmp[32];
    dst.push_back('[');
    for (int i = 0; i < n; ++i) {
        if (i > 0) dst.push_back(',');
        const float v = std::isfinite(arr[i]) ? arr[i] : 0.0f;
        const int len = (prec == 5)
                            ? std::snprintf(tmp, sizeof(tmp), "%.5f", v)
                            : std::snprintf(tmp, sizeof(tmp), "%.4f", v);
        if (len > 0) dst.append(tmp, static_cast<std::size_t>(len));
    }
    dst.push_back(']');
}

inline void append_u8_array(std::string& dst, const uint8_t* arr, int n) {
    char tmp[16];
    dst.push_back('[');
    for (int i = 0; i < n; ++i) {
        if (i > 0) dst.push_back(',');
        const int len = std::snprintf(tmp, sizeof(tmp), "%u", static_cast<unsigned>(arr[i]));
        if (len > 0) dst.append(tmp, static_cast<std::size_t>(len));
    }
    dst.push_back(']');
}

inline void format_sample_jsonl(std::string& dst,
                                const EnrichedTeacherSample& s,
                                const char* tier_str) {
    // Clamp energies to [0, 100] in JSONL view only if negative (Rule v5 non-terminal is >0)
    const int e0 = std::clamp(static_cast<int>(s.st.energy[0]), 0, 100);
    const int e1 = std::clamp(static_cast<int>(s.st.energy[1]), 0, 100);
    const float val_s  = safe_f32(s.value_signed, -1.0f, 1.0f);
    const float y_dist = safe_f32(s.y_distill, 0.0f, 1.0f);
    const float y_q    = safe_f32(s.y_q, 0.0f, 1.0f);
    const float sc_n   = safe_f32(s.score_norm, -1.0f, 1.0f);

    char head[768];
    const int hlen = std::snprintf(
        head, sizeof(head),
        "{\"game_id\":%llu,\"pair_id\":%llu,\"swap\":%d,"
        "\"own0\":%llu,\"own1\":%llu,\"trap0\":%llu,\"trap1\":%llu,"
        "\"orb\":%llu,\"ovl\":%llu,\"final_own0\":%llu,\"final_own1\":%llu,"
        "\"pos0\":%d,\"pos1\":%d,\"energy0\":%d,\"energy1\":%d,"
        "\"stunned0\":%u,\"stunned1\":%u,\"turn\":%d,\"rem\":%d,"
        "\"value\":%.5f,\"y_distill\":%.5f,\"y_q\":%.5f,\"outcome\":%.1f,"
        "\"wdl\":[%.4f,%.4f,%.4f],\"score_diff\":%.3f,\"score_norm\":%.5f,"
        "\"is_exact_eg\":%u,\"nodes\":%u,\"p0_policy\":",
        static_cast<unsigned long long>(s.game_id),
        static_cast<unsigned long long>(s.pair_id),
        s.swap_flag,
        static_cast<unsigned long long>(s.st.own[0] & BOARD_MASK),
        static_cast<unsigned long long>(s.st.own[1] & BOARD_MASK),
        static_cast<unsigned long long>(s.st.trap[0] & BOARD_MASK),
        static_cast<unsigned long long>(s.st.trap[1] & BOARD_MASK),
        static_cast<unsigned long long>(s.st.orb_mask & BOARD_MASK),
        static_cast<unsigned long long>(s.st.ovl_mask & BOARD_MASK),
        static_cast<unsigned long long>(s.final_own0 & BOARD_MASK),
        static_cast<unsigned long long>(s.final_own1 & BOARD_MASK),
        static_cast<int>(clamp_cell(s.st.pos[0])),
        static_cast<int>(clamp_cell(s.st.pos[1])),
        e0, e1,
        static_cast<unsigned>(s.st.stunned[0] & 1u),
        static_cast<unsigned>(s.st.stunned[1] & 1u),
        static_cast<int>(s.st.turn),
        s.exact_rem,
        val_s, y_dist, y_q, s.outcome_signed,
        safe_f32(s.wdl[0], 0.0f, 1.0f),
        safe_f32(s.wdl[1], 0.0f, 1.0f),
        safe_f32(s.wdl[2], 0.0f, 1.0f),
        safe_f32(s.score_diff, -49.0f, 49.0f),
        sc_n,
        static_cast<unsigned>(s.is_exact_eg),
        static_cast<unsigned>(s.nodes_done));
    if (hlen > 0) dst.append(head, static_cast<std::size_t>(hlen));

    append_float_array(dst, s.p0.data(), NUM_ACTIONS, 4);
    dst.append(",\"p1_policy\":");
    append_float_array(dst, s.p1.data(), NUM_ACTIONS, 4);

    // oracle_v1 extension block for Stage-2 100x distillation (ZeroTaxAuxDistillHead)
    char mid[384];
    const int mlen = std::snprintf(
        mid, sizeof(mid),
        ",\"oracle_v1\":{\"tier\":\"%s\",\"nodes\":%u,\"exact_rem\":%d,"
        "\"nash_gap\":%.6f,\"cliff\":%.4f,\"z2_ulp_err\":%u,"
        "\"v_short\":[%.5f,%.5f],\"terr_diff_3t\":[%d,%d,%d],"
        "\"energy_diff_3t\":[%d,%d,%d],\"canon16\":\"%016llx\",\"policy_24d\":",
        tier_str,
        static_cast<unsigned>(s.nodes_done),
        s.exact_rem,
        safe_f32(s.nash_gap, 0.0f, 2.0f),
        safe_f32(s.cliff, 0.0f, 1.0f),
        static_cast<unsigned>(s.z2_ulp_err),
        safe_f32(s.v_short_3, -1.0f, 1.0f),
        safe_f32(s.v_short_8, -1.0f, 1.0f),
        static_cast<int>(s.terr_diff_3t[0]),
        static_cast<int>(s.terr_diff_3t[1]),
        static_cast<int>(s.terr_diff_3t[2]),
        static_cast<int>(s.energy_diff_3t[0]),
        static_cast<int>(s.energy_diff_3t[1]),
        static_cast<int>(s.energy_diff_3t[2]),
        static_cast<unsigned long long>(s.canon16));
    if (mlen > 0) dst.append(mid, static_cast<std::size_t>(mlen));

    append_float_array(dst, s.policy_24d.data(), kPolicy24Dim, 4);
    dst.append(",\"soft_policy_t4\":");
    append_float_array(dst, s.soft_policy_t4.data(), 22, 4);
    dst.append(",\"terr_49_cls\":");
    append_u8_array(dst, s.terr_49_cls.data(), NUM_CELLS);
    dst.append(",\"terr_49_q8\":");
    append_u8_array(dst, s.terr_49_q8.data(), NUM_CELLS);
    dst.append("}}\n");
}

// =============================================================================
// 3. 64 KiB Thread-Local Buffered JSONL Sink with Streaming SHA-256
// =============================================================================
class SharedJsonlSink {
public:
    static constexpr std::size_t kChunkBytes = 64u * 1024u;

    SharedJsonlSink() = default;
    ~SharedJsonlSink() { close(); }

    bool open(const std::string& path) noexcept {
        path_ = path;
        fp_ = std::fopen(path.c_str(), "wb");
        if (!fp_) return false;
        sha_.reset();
        bytes_written_ = 0ULL;
        lines_written_ = 0ULL;
        return true;
    }

    void write_chunk(const std::string& chunk, uint64_t line_count) noexcept {
        if (chunk.empty() || !fp_) return;
        std::lock_guard<std::mutex> lk(mtx_);
        const std::size_t n = std::fwrite(chunk.data(), 1u, chunk.size(), fp_);
        if (n > 0u) {
            sha_.update(chunk.data(), n);
            bytes_written_ += static_cast<uint64_t>(n);
            lines_written_ += line_count;
        }
    }

    std::string close_and_finalize_sha256() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (fp_) {
            std::fflush(fp_);
            std::fclose(fp_);
            fp_ = nullptr;
        }
        return sha_.hex_digest();
    }

    void close() noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        if (fp_) {
            std::fflush(fp_);
            std::fclose(fp_);
            fp_ = nullptr;
        }
    }

    uint64_t bytes_written() const noexcept { return bytes_written_; }
    uint64_t lines_written() const noexcept { return lines_written_; }

private:
    std::string     path_;
    std::FILE*      fp_ = nullptr;
    std::mutex      mtx_;
    StreamingSha256 sha_;
    uint64_t        bytes_written_ = 0ULL;
    uint64_t        lines_written_ = 0ULL;
};

class ThreadLocalJsonlBuffer {
public:
    explicit ThreadLocalJsonlBuffer(SharedJsonlSink& sink) : sink_(sink) {
        buf_.reserve(SharedJsonlSink::kChunkBytes + 4096u);
    }

    void push_sample(const EnrichedTeacherSample& s, const char* tier_str) {
        format_sample_jsonl(buf_, s, tier_str);
        ++pending_lines_;
        if (buf_.size() >= SharedJsonlSink::kChunkBytes) {
            flush();
        }
    }

    void flush() {
        if (!buf_.empty()) {
            sink_.write_chunk(buf_, pending_lines_);
            buf_.clear();
            pending_lines_ = 0ULL;
        }
    }

private:
    SharedJsonlSink& sink_;
    std::string      buf_;
    uint64_t         pending_lines_ = 0ULL;
};

} // namespace vesper_cloud_teacher

#endif // VESPER_KT_05_JSONL_WRITER_HPP
