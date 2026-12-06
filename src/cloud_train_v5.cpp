// Cloud Multi-Core Dual-Head Trainer — V5.0 P12-128 Value (QAT) + Policy-V2 (FiLM16)
// Pure C++20, zero third-party dependencies, streams *.jsonl / *.jsonl.gz directly.
// Supports cosine LR, soft-temperature RHO-LOSS, STE QAT (max_dv <= 0.011), and Base85 export.
#include "../include/v37_st_00_all.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>

namespace v5_train {

using namespace v37_st;

struct TrainSample {
    State st{};
    float root_q = 0.5f;
    float v_nn = 0.5f;
    float z = 0.5f;
    uint8_t is_exact = 0u;
    uint8_t has_pi = 0u;
    std::array<float, NUM_ACTIONS> pi{};
};

struct TrainConfig {
    int shard = 1;
    std::string data_dir = "train_data";
    std::string out_dir = "out_pkg";
    int threads = 0;
    uint64_t steps = 300000ULL;
    int batch_size = 256;
    float lr_val = 2.0e-3f;
    float lr_pol = 1.5e-3f;
    float lr_min_ratio = 0.05f;
    float wd = 1.0e-4f;
    float q_blend = 0.70f;
    float pol_weight = 0.35f;
    float rho_temp = 0.25f;
    float pol_temp = 1.0f;
    uint64_t max_samples = 2000000ULL;
    uint64_t seed = 20261206ULL;
};

// Lightweight JSONL line field parsers (zero external JSON deps)
inline bool parse_u64_field(const char* line, const char* key, uint64_t& out) noexcept {
    const char* p = std::strstr(line, key);
    if (!p) return false;
    p += std::strlen(key);
    char* end = nullptr;
    out = std::strtoull(p, &end, 10);
    return end != p;
}

inline bool parse_f32_field(const char* line, const char* key, float& out) noexcept {
    const char* p = std::strstr(line, key);
    if (!p) return false;
    p += std::strlen(key);
    char* end = nullptr;
    out = std::strtof(p, &end);
    return end != p;
}

inline bool parse_u64_pair(const char* line, const char* key, uint64_t& a, uint64_t& b) noexcept {
    const char* p = std::strstr(line, key);
    if (!p) return false;
    p += std::strlen(key);
    char* end = nullptr;
    a = std::strtoull(p, &end, 10);
    if (end == p || *end != ',') return false;
    p = end + 1;
    b = std::strtoull(p, &end, 10);
    return end != p;
}

inline bool parse_i32_pair(const char* line, const char* key, int& a, int& b) noexcept {
    const char* p = std::strstr(line, key);
    if (!p) return false;
    p += std::strlen(key);
    char* end = nullptr;
    a = static_cast<int>(std::strtol(p, &end, 10));
    if (end == p || *end != ',') return false;
    p = end + 1;
    b = static_cast<int>(std::strtol(p, &end, 10));
    return end != p;
}

inline bool parse_f32_arr11(const char* line, const char* key, std::array<float, NUM_ACTIONS>& arr) noexcept {
    const char* p = std::strstr(line, key);
    if (!p) return false;
    p += std::strlen(key);
    for (int i = 0; i < NUM_ACTIONS; ++i) {
        char* end = nullptr;
        arr[static_cast<std::size_t>(i)] = std::strtof(p, &end);
        if (end == p) return false;
        p = end;
        if (i + 1 < NUM_ACTIONS) {
            if (*p != ',') return false;
            ++p;
        }
    }
    return true;
}

inline bool parse_jsonl_sample(const char* line, TrainSample& out) noexcept {
    uint64_t turn_u = 0, ex_u = 0, ob_u = 0, ov_u = 0;
    uint64_t own0 = 0, own1 = 0, tr0 = 0, tr1 = 0;
    int pos0 = 0, pos1 = 0, sp0 = 0, sp1 = 0, e0 = 0, e1 = 0, st0 = 0, st1 = 0;
    if (!parse_u64_field(line, "\"t\":", turn_u)) return false;
    if (!parse_u64_pair(line, "\"own\":[", own0, own1)) return false;
    if (!parse_u64_pair(line, "\"tr\":[", tr0, tr1)) return false;
    if (!parse_u64_field(line, "\"ob\":", ob_u)) return false;
    if (!parse_u64_field(line, "\"ov\":", ov_u)) return false;
    if (!parse_i32_pair(line, "\"pos\":[", pos0, pos1)) return false;
    if (!parse_i32_pair(line, "\"sp\":[", sp0, sp1)) return false;
    if (!parse_i32_pair(line, "\"e\":[", e0, e1)) return false;
    if (!parse_i32_pair(line, "\"st\":[", st0, st1)) return false;

    float rq = 0.5f, vnn = 0.5f, zf = 0.5f;
    if (!parse_f32_field(line, "\"root_q\":", rq)) {
        if (!parse_f32_field(line, "\"v\":", rq)) return false;
    }
    if (!parse_f32_field(line, "\"v_nn\":", vnn)) vnn = rq;
    if (!parse_f32_field(line, "\"z\":", zf)) zf = rq;
    parse_u64_field(line, "\"ex\":", ex_u);

    out = TrainSample{};
    out.st.own[0] = own0 & BOARD_MASK;
    out.st.own[1] = own1 & BOARD_MASK;
    out.st.trap[0] = tr0 & BOARD_MASK;
    out.st.trap[1] = tr1 & BOARD_MASK;
    out.st.orb_mask = ob_u & BOARD_MASK;
    out.st.ovl_mask = ov_u & BOARD_MASK;
    out.st.pos[0] = static_cast<int8_t>(clamp_cell(pos0));
    out.st.pos[1] = static_cast<int8_t>(clamp_cell(pos1));
    out.st.spawn[0] = static_cast<int8_t>(clamp_cell(sp0));
    out.st.spawn[1] = static_cast<int8_t>(clamp_cell(sp1));
    out.st.energy[0] = static_cast<int8_t>(std::clamp(e0, 0, 120));
    out.st.energy[1] = static_cast<int8_t>(std::clamp(e1, 0, 120));
    out.st.stunned[0] = static_cast<uint8_t>(st0 != 0 ? 1u : 0u);
    out.st.stunned[1] = static_cast<uint8_t>(st1 != 0 ? 1u : 0u);
    out.st.turn = static_cast<uint8_t>(std::clamp<uint64_t>(turn_u, 0ULL, static_cast<uint64_t>(MAX_TURNS)));
    out.st.terminal = 0u;
    out.root_q = std::clamp(rq, 0.001f, 0.999f);
    out.v_nn = std::clamp(vnn, 0.001f, 0.999f);
    out.z = std::clamp(zf, 0.0f, 1.0f);
    out.is_exact = (ex_u != 0ULL) ? 1u : 0u;

    if (parse_f32_arr11(line, "\"pi0\":[", out.pi) || parse_f32_arr11(line, "\"pol\":[", out.pi)) {
        out.has_pi = 1u;
    }
    return true;
}

inline bool ends_with(const std::string& s, const char* suf) noexcept {
    const std::size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

inline void load_corpus(const std::string& data_dir, uint64_t max_samples, std::vector<TrainSample>& out) {
    DIR* dir = opendir(data_dir.c_str());
    if (!dir) {
        std::fprintf(stderr, "[cloud_train] Cannot open data dir: %s\n", data_dir.c_str());
        return;
    }
    std::vector<std::string> files;
    while (const struct dirent* ent = readdir(dir)) {
        const std::string name = ent->d_name;
        if (ends_with(name, ".jsonl.gz") || ends_with(name, ".jsonl")) {
            files.push_back(data_dir + "/" + name);
        }
    }
    closedir(dir);
    std::sort(files.begin(), files.end());

    char buf[4096];
    for (const auto& path : files) {
        if (out.size() >= max_samples) break;
        const bool is_gz = ends_with(path, ".gz");
        std::FILE* fp = nullptr;
        if (is_gz) {
            std::string cmd = "gzip -dc \"" + path + "\" 2>/dev/null";
            fp = popen(cmd.c_str(), "r");
        } else {
            fp = std::fopen(path.c_str(), "rb");
        }
        if (!fp) continue;
        while (out.size() < max_samples && std::fgets(buf, static_cast<int>(sizeof(buf)), fp)) {
            TrainSample ts{};
            if (parse_jsonl_sample(buf, ts)) out.push_back(ts);
        }
        if (is_gz) pclose(fp);
        else std::fclose(fp);
    }
}

// Extract active sparse feature indices for P12-128 Value network
inline int extract_sparse_indices(const State& st, int* idx_out) noexcept {
    int cnt = 0;
    auto push_bb = [&](uint64_t bb, int base) {
        while (bb) {
            const int sq = __builtin_ctzll(bb);
            bb &= bb - 1;
            idx_out[cnt++] = base + sq;
        }
    };
    auto push_m9 = [&](uint16_t m9, int base) {
        while (m9) {
            const int b = __builtin_ctz(m9);
            m9 &= m9 - 1;
            idx_out[cnt++] = base + b;
        }
    };
    const int p0 = st.pos[0], p1 = st.pos[1];
    const int r0 = CELL_R[p0], c0 = CELL_C[p0];
    const int r1 = CELL_R[p1], c1 = CELL_C[p1];
    push_bb(st.own[0] & BOARD_MASK, 0);
    push_bb(st.own[1] & BOARD_MASK, 49);
    idx_out[cnt++] = 98 + p0;
    idx_out[cnt++] = 147 + p1;
    if (st.orb_mask) {
        push_bb(st.orb_mask & BOARD_MASK, 196);
        push_m9(extract_ego3x3_fast(st.orb_mask, r0, c0), 410);
        push_m9(extract_ego3x3_fast(st.orb_mask, r1, c1), 446);
    }
    if (st.ovl_mask) push_bb(st.ovl_mask & BOARD_MASK, 245);
    if (st.trap[0]) {
        push_bb(st.trap[0] & BOARD_MASK, 294);
        push_m9(extract_ego3x3_fast(st.trap[0], r1, c1), 455);
    }
    if (st.trap[1]) {
        push_bb(st.trap[1] & BOARD_MASK, 343);
        push_m9(extract_ego3x3_fast(st.trap[1], r0, c0), 419);
    }
    push_m9(extract_ego3x3_fast(st.own[0], r0, c0), 392);
    push_m9(extract_ego3x3_fast(st.own[1], r0, c0), 401);
    push_m9(extract_ego3x3_fast(st.own[1], r1, c1), 428);
    push_m9(extract_ego3x3_fast(st.own[0], r1, c1), 437);
    return cnt;
}

// Extract exact 28-dim Policy-V2 features per legal action for player 0
inline void extract_policy_features(const State& st, const int8_t* acts, int n, float X[10][TB_POL_IN]) noexcept {
    const int myp = st.pos[0], enp = st.pos[1];
    const uint64_t en_own = st.own[1], my_own = st.own[0];
    const uint64_t empty = (~(en_own | my_own)) & BOARD_MASK;
    const uint64_t en_trap = st.trap[1];
    const int dist = MANHATTAN_LUT[myp][enp];
    const int rem = MAX_TURNS - st.turn;
    const float prog = st.turn * (1.0f / 60.0f);
    const int e0 = st.energy[0], e1 = st.energy[1];
    const bool en_in_dash = (dist <= 2 && e1 >= 3 && !st.stunned[1]);

    int near_orb = -1, d_orb_cur = 14;
    if (st.orb_mask) {
        uint64_t m = st.orb_mask;
        const uint8_t* drow = MANHATTAN_LUT[myp];
        while (m) {
            const int idx = __builtin_ctzll(m);
            m &= m - 1;
            if (drow[idx] < d_orb_cur) { d_orb_cur = drow[idx]; near_orb = idx; }
        }
    }
    const float aggro_sign = (e0 >= e1 + 3 || st.stunned[1]) ? 1.0f : ((e0 <= 5) ? -1.0f : 0.0f);
    const float terr_diff = (fast_popcnt(my_own) - fast_popcnt(en_own)) * 0.05f;
    const float energy_diff = std::max(-30, std::min(30, e0 - e1)) * (1.0f / 15.0f);
    const float dist_norm = dist * (1.0f / 12.0f);
    const float e0_norm = std::min(e0, 40) * 0.05f;
    const float e1_norm = std::min(e1, 40) * 0.05f;
    const float center_scale = (1.0f - 0.7f * prog) * 0.5f;
    const int my_cdist = static_cast<int>(CENTER_DIST[myp]);
    const bool dash_hi_e = (st.stunned[1] || e1 <= 4 || e0 >= 9);

    for (int i = 0; i < n; ++i) {
        float* x = X[i];
        std::memset(x, 0, sizeof(float) * TB_POL_IN);
        x[20] = prog;
        x[21] = terr_diff;
        x[22] = energy_diff;
        x[23] = dist_norm;
        x[24] = e0_norm;
        x[25] = e1_norm;
        x[26] = st.stunned[1] ? 1.0f : 0.0f;
        x[27] = en_in_dash ? 1.0f : 0.0f;

        const int a = acts[i];
        int dest = myp;
        uint64_t painted = 0ULL;
        if (a == ACT_SHIELD) {
            x[0] = 1.0f;
            if (e0 <= 3) x[13] = 1.0f;
            else if (e0 <= 5 && dist <= 3) x[13] = 0.6f;
            else if (en_in_dash) x[13] = 0.5f;
        } else if (a == ACT_TRAP) {
            x[1] = 1.0f;
            x[15] = (rem > 8 && e0 >= 5) ? (1.0f - my_cdist * (1.0f / 6.0f)) * (dist <= 4 ? 1.2f : 0.7f) : -0.5f;
        } else if (a <= ACT_MOVE_R) {
            const int id1 = MOVE_DEST[myp][a];
            const uint64_t b1 = 1ULL << id1;
            dest = id1; painted = b1;
            if (en_own & b1) x[3] = 0.5f;
            else if (!(my_own & b1)) x[4] = 0.5f;
            else x[5] = 1.0f;
            if (en_trap & b1) x[6] = 1.0f;
            if (st.orb_mask & b1) x[7] = 1.0f;
            if (st.ovl_mask & b1) { if (dist >= 4) x[8] = 1.0f; else x[9] = 1.0f; }
            if (id1 == enp) x[12] = 1.0f;
        } else {
            x[2] = 1.0f;
            if (e0 <= 5 && rem > 4) x[14] = 1.0f;
            else if (rem <= 8 && e0 >= 4) x[14] = -0.6f;
            const int d = a - ACT_DASH_U;
            const int id1 = DASH_S1[myp][d];
            const int raw2 = DASH_S2[myp][d];
            const bool has2 = (raw2 >= 0);
            const int id2 = has2 ? raw2 : id1;
            const uint64_t b1 = 1ULL << id1;
            const uint64_t b2 = 1ULL << id2;
            dest = id2; painted = b1 | b2;
            const int pe = ((en_own & b1) ? 1 : 0) + (has2 && (en_own & b2) ? 1 : 0);
            const int pm = ((empty & b1) ? 1 : 0) + (has2 && (empty & b2) ? 1 : 0);
            if (pe) x[3] = pe * 0.5f;
            if (pm) x[4] = pm * 0.5f;
            if (pe == 0 && pm == 0) x[5] = 1.0f;
            if (en_trap & painted) x[6] = 1.0f;
            if (st.orb_mask & painted) x[7] = 1.0f;
            if (st.ovl_mask & painted) { if (dist >= 4) x[8] = 1.0f; else x[9] = 1.0f; }
            if (id1 == enp || id2 == enp) { if (dash_hi_e) x[10] = 1.0f; else x[11] = 1.0f; }
        }
        const uint64_t adj = ADJ1_MASK[dest] & ~painted;
        const int front = fast_popcnt(adj & en_own) * 2 + fast_popcnt(adj & empty);
        if (front) x[16] = front * 0.125f;
        if (near_orb >= 0 && dest != myp) {
            const int d_delta = d_orb_cur - static_cast<int>(MANHATTAN_LUT[dest][near_orb]);
            if (d_delta) x[17] = d_delta * 0.5f;
        }
        const int c_delta = my_cdist - static_cast<int>(CENTER_DIST[dest]);
        if (c_delta) x[18] = c_delta * center_scale;
        const int e_delta = dist - static_cast<int>(MANHATTAN_LUT[dest][enp]);
        if (aggro_sign != 0.0f && e_delta) x[19] = e_delta * 0.5f * aggro_sign;
    }
}

// Flat FP32 master parameters for Value (P12-128 QAT) + Policy (FiLM16)
struct DualParams {
    // Policy-V2 FiLM16 (exact FP32)
    float pol_w1[28][64]{};
    float pol_b1[64]{};
    float pol_w2[4][64]{};
    float pol_w2_mean[4][64]{};
    float pol_w2_max[4][64]{};
    float pol_u_mean[16][64]{};
    float pol_u_max[16][64]{};
    float pol_b_u[16]{};
    float pol_v_out[16][64]{};

    // Value P12-128 (master FP32 in native integer-quantized units for zero-drift STE QAT)
    float w_sp[464][128]{};
    float b_sp[128]{};
    float w_psqt[464][6]{};
    float w_sc1[32][48]{};
    float b_sc1[32]{};
    float w2a[96][96]{};
    float b2a[96]{};
    float w2[64][96]{};
    float b2[64]{};
    float w3[6][64]{};
    float b3[6]{};

    void zero() noexcept { std::memset(this, 0, sizeof(DualParams)); }

    void load_from_loaded_engine() noexcept {
        std::memcpy(pol_w1, POL_W1_T, sizeof(pol_w1));
        std::memcpy(pol_b1, POL_B1_ALIGNED, sizeof(pol_b1));
        std::memcpy(pol_w2, POL_W2_ALIGNED, sizeof(pol_w2));
        std::memcpy(pol_w2_mean, POL_W2_MEAN_ALIGNED, sizeof(pol_w2_mean));
        std::memcpy(pol_w2_max, POL_W2_MAX_ALIGNED, sizeof(pol_w2_max));
        std::memcpy(pol_u_mean, POL_U_MEAN_ALIGNED, sizeof(pol_u_mean));
        std::memcpy(pol_u_max, POL_U_MAX_ALIGNED, sizeof(pol_u_max));
        std::memcpy(pol_b_u, POL_B_U_ALIGNED, sizeof(pol_b_u));
        std::memcpy(pol_v_out, POL_V_OUT_ALIGNED, sizeof(pol_v_out));

        for (int i = 0; i < 464; ++i)
            for (int h = 0; h < 128; ++h) w_sp[i][h] = static_cast<float>(P11_W_SP[i][h]);
        for (int h = 0; h < 128; ++h) b_sp[h] = static_cast<float>(P11_B_SP[h]);
        for (int i = 0; i < 464; ++i)
            for (int b = 0; b < 6; ++b) w_psqt[i][b] = static_cast<float>(P11_W_PSQT[i][b]);
        for (int h = 0; h < 32; ++h) {
            for (int k = 0; k < 48; ++k) w_sc1[h][k] = static_cast<float>(P11_W_SC1[h][k]);
            b_sc1[h] = static_cast<float>(P11_B_SC1_ADJ[h]);
        }
        for (int h = 0; h < 96; ++h) {
            for (int k = 0; k < 96; ++k) w2a[h][k] = static_cast<float>(P12_W2A[h][k]);
            b2a[h] = static_cast<float>(P12_B2A[h]);
        }
        for (int h = 0; h < 64; ++h) {
            for (int k = 0; k < 96; ++k) w2[h][k] = static_cast<float>(P11_W2[h][k]);
            b2[h] = static_cast<float>(P11_B2[h]);
        }
        for (int b = 0; b < 6; ++b) {
            for (int k = 0; k < 64; ++k) w3[b][k] = static_cast<float>(P11_W3[b][k]);
            b3[b] = static_cast<float>(P11_B3[b]);
        }
    }

    void commit_to_engine_quantized() const noexcept {
        std::memcpy(POL_W1_T, pol_w1, sizeof(pol_w1));
        std::memcpy(POL_B1_ALIGNED, pol_b1, sizeof(pol_b1));
        std::memcpy(POL_W2_ALIGNED, pol_w2, sizeof(pol_w2));
        std::memcpy(POL_W2_MEAN_ALIGNED, pol_w2_mean, sizeof(pol_w2_mean));
        std::memcpy(POL_W2_MAX_ALIGNED, pol_w2_max, sizeof(pol_w2_max));
        std::memcpy(POL_U_MEAN_ALIGNED, pol_u_mean, sizeof(pol_u_mean));
        std::memcpy(POL_U_MAX_ALIGNED, pol_u_max, sizeof(pol_u_max));
        std::memcpy(POL_B_U_ALIGNED, pol_b_u, sizeof(pol_b_u));
        std::memcpy(POL_V_OUT_ALIGNED, pol_v_out, sizeof(pol_v_out));

        auto qi8  = [](float v) -> int8_t  { return static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(v)), -127, 127)); };
        auto qi16 = [](float v) -> int16_t { return static_cast<int16_t>(std::clamp(static_cast<int>(std::lrintf(v)), -32767, 32767)); };
        auto qi32 = [](float v) -> int32_t { return static_cast<int32_t>(std::lrintf(v)); };

        for (int i = 0; i < 464; ++i)
            for (int h = 0; h < 128; ++h) P11_W_SP[i][h] = qi8(w_sp[i][h]);
        for (int h = 0; h < 128; ++h) P11_B_SP[h] = qi16(b_sp[h]);
        for (int i = 0; i < 464; ++i)
            for (int b = 0; b < 6; ++b) P11_W_PSQT[i][b] = qi16(w_psqt[i][b]);
        for (int h = 0; h < 32; ++h) {
            for (int k = 0; k < 48; ++k) P11_W_SC1[h][k] = qi8(w_sc1[h][k]);
            P11_B_SC1_ADJ[h] = qi32(b_sc1[h]);
        }
        for (int h = 0; h < 96; ++h) {
            for (int k = 0; k < 96; ++k) P12_W2A[h][k] = qi8(w2a[h][k]);
            P12_B2A[h] = qi32(b2a[h]);
        }
        for (int h = 0; h < 64; ++h) {
            for (int k = 0; k < 96; ++k) P11_W2[h][k] = qi8(w2[h][k]);
            P11_B2[h] = qi32(b2[h]);
        }
        for (int b = 0; b < 6; ++b) {
            for (int k = 0; k < 64; ++k) P11_W3[b][k] = qi8(w3[b][k]);
            P11_B3[b] = qi32(b3[b]);
        }
    }

    void add_inplace(const DualParams& o) noexcept {
        float* dst = reinterpret_cast<float*>(this);
        const float* src = reinterpret_cast<const float*>(&o);
        constexpr std::size_t N = sizeof(DualParams) / sizeof(float);
        for (std::size_t i = 0; i < N; ++i) dst[i] += src[i];
    }
};

static constexpr int SKIP_SRC[96] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
    64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,
    32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,
    80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95
};

inline float q_ste_i8(float v) noexcept { return std::nearbyintf(std::clamp(v, -127.0f, 127.0f)); }
inline float q_ste_i16(float v) noexcept { return std::nearbyintf(std::clamp(v, -32767.0f, 32767.0f)); }
inline float q_ste_i32(float v) noexcept { return std::nearbyintf(v); }
inline float sigf(float x) noexcept { return 1.0f / (1.0f + std::exp(-std::clamp(x, -20.0f, 20.0f))); }

// Forward + optional backward for P12-128 Value with exact STE quantization
inline float value_forward_backward(const DualParams& P, const TrainSample& smp, float q_blend,
                                    float rho_temp, bool do_bwd, DualParams* G, float& out_bce) noexcept {
    int sp_idx[256];
    const int n_sp = extract_sparse_indices(smp.st, sp_idx);
    const int bkt = std::min(P11_BKT - 1, std::max(0, static_cast<int>(smp.st.turn) / 10));

    float f_sc[P11_N_SC];
    compute_48_scalar_features(smp.st, f_sc);
    float uqf[P11_N_SC];
    for (int k = 0; k < P11_N_SC; ++k) {
        int q = static_cast<int>(std::nearbyintf(f_sc[k] * 32.0f));
        q = std::clamp(q, -63, 63);
        uqf[k] = static_cast<float>(q + 64);
    }

    float acc_sp[128];
    for (int h = 0; h < 128; ++h) acc_sp[h] = q_ste_i16(P.b_sp[h]);
    float psqt_sum = 0.0f;
    for (int i = 0; i < n_sp; ++i) {
        const int idx = sp_idx[i];
        psqt_sum += q_ste_i16(P.w_psqt[idx][bkt]);
        const float* row = P.w_sp[idx];
        for (int h = 0; h < 128; ++h) acc_sp[h] += q_ste_i8(row[h]);
    }

    float a_cl[64], b_cl[64], h1[96];
    for (int h = 0; h < 64; ++h) {
        a_cl[h] = std::clamp(acc_sp[h], 0.0f, 127.0f);
        b_cl[h] = std::clamp(acc_sp[h + 64], 0.0f, 127.0f);
        h1[h] = (a_cl[h] * b_cl[h]) * (1.0f / 128.0f);
    }

    float sc_pre[32], sc_cl[32];
    for (int h = 0; h < 32; ++h) {
        float acc = q_ste_i32(P.b_sc1[h]);
        for (int k = 0; k < 48; ++k) acc += uqf[k] * q_ste_i8(P.w_sc1[h][k]);
        sc_pre[h] = acc * (1.0f / 16.0f);
        sc_cl[h] = std::clamp(sc_pre[h], 0.0f, 127.0f);
        h1[64 + h] = (sc_cl[h] * sc_cl[h]) * (1.0f / 128.0f);
    }

    float l2a_pre[96], l2a_cl[96], h2a[96];
    for (int h = 0; h < 96; ++h) {
        float acc = q_ste_i32(P.b2a[h]);
        for (int k = 0; k < 96; ++k) acc += h1[k] * q_ste_i8(P.w2a[h][k]);
        l2a_pre[h] = acc * (1.0f / 64.0f);
        l2a_cl[h] = std::clamp(l2a_pre[h], 0.0f, 127.0f);
        const float raw = (l2a_cl[h] * l2a_cl[h]) * (1.0f / 128.0f);
        h2a[h] = 0.5f * (raw + h1[SKIP_SRC[h]]);
    }

    float l2_pre[64], l2_cl[64], h2[64];
    for (int h = 0; h < 64; ++h) {
        float acc = q_ste_i32(P.b2[h]);
        for (int k = 0; k < 96; ++k) acc += h2a[k] * q_ste_i8(P.w2[h][k]);
        l2_pre[h] = acc * (1.0f / 64.0f);
        l2_cl[h] = std::clamp(l2_pre[h], 0.0f, 127.0f);
        h2[h] = (l2_cl[h] * l2_cl[h]) * (1.0f / 128.0f);
    }

    float acc3 = q_ste_i32(P.b3[bkt]) + psqt_sum * 16.0f;
    for (int k = 0; k < 64; ++k) acc3 += h2[k] * q_ste_i8(P.w3[bkt][k]);
    constexpr float LOGIT_SCALE = VESPER4_LOGIT_SHARPEN * (1.0f / 8192.0f);
    const float pred = sigf(acc3 * LOGIT_SCALE);

    const float target = smp.is_exact ? smp.root_q : (q_blend * smp.root_q + (1.0f - q_blend) * smp.z);
    const float p_safe = std::clamp(pred, 1e-6f, 1.0f - 1e-6f);
    const float bce = -(target * std::log(p_safe) + (1.0f - target) * std::log(1.0f - p_safe));
    out_bce = bce;

    if (!do_bwd || !G) return pred;

    // Soft-temperature RHO-LOSS sample weighting vs reference prior
    const float ref_p = std::clamp(smp.v_nn, 1e-6f, 1.0f - 1e-6f);
    const float ref_bce = -(target * std::log(ref_p) + (1.0f - target) * std::log(1.0f - ref_p));
    const float rho_w = (0.5f + 0.5f * sigf((bce - ref_bce) / std::max(0.05f, rho_temp)))
                      * (smp.is_exact ? 1.25f : 1.0f);

    const float d_acc3 = rho_w * (pred - target) * LOGIT_SCALE;
    G->b3[bkt] += d_acc3;
    const float d_psqt = d_acc3 * 16.0f;
    for (int i = 0; i < n_sp; ++i) G->w_psqt[sp_idx[i]][bkt] += d_psqt;

    float d_h2a[96]{};
    for (int h = 0; h < 64; ++h) {
        G->w3[bkt][h] += d_acc3 * h2[h];
        const float d_h2 = d_acc3 * q_ste_i8(P.w3[bkt][h]);
        if (l2_pre[h] > 0.0f && l2_pre[h] < 127.0f) {
            const float d_acc = d_h2 * (l2_cl[h] * (1.0f / 64.0f)) * (1.0f / 64.0f);
            G->b2[h] += d_acc;
            for (int k = 0; k < 96; ++k) {
                G->w2[h][k] += d_acc * h2a[k];
                d_h2a[k] += d_acc * q_ste_i8(P.w2[h][k]);
            }
        }
    }

    float d_h1[96]{};
    for (int h = 0; h < 96; ++h) {
        d_h1[SKIP_SRC[h]] += 0.5f * d_h2a[h];
        if (l2a_pre[h] > 0.0f && l2a_pre[h] < 127.0f) {
            const float d_acc = (0.5f * d_h2a[h]) * (l2a_cl[h] * (1.0f / 64.0f)) * (1.0f / 64.0f);
            G->b2a[h] += d_acc;
            for (int k = 0; k < 96; ++k) {
                G->w2a[h][k] += d_acc * h1[k];
                d_h1[k] += d_acc * q_ste_i8(P.w2a[h][k]);
            }
        }
    }

    for (int h = 0; h < 32; ++h) {
        if (sc_pre[h] > 0.0f && sc_pre[h] < 127.0f) {
            const float d_acc = d_h1[64 + h] * (sc_cl[h] * (1.0f / 64.0f)) * (1.0f / 16.0f);
            G->b_sc1[h] += d_acc;
            for (int k = 0; k < 48; ++k) G->w_sc1[h][k] += d_acc * uqf[k];
        }
    }

    float d_acc_sp[128]{};
    for (int h = 0; h < 64; ++h) {
        const float dh = d_h1[h] * (1.0f / 128.0f);
        if (acc_sp[h] > 0.0f && acc_sp[h] < 127.0f) d_acc_sp[h] = dh * b_cl[h];
        if (acc_sp[h + 64] > 0.0f && acc_sp[h + 64] < 127.0f) d_acc_sp[h + 64] = dh * a_cl[h];
    }
    for (int h = 0; h < 128; ++h) G->b_sp[h] += d_acc_sp[h];
    for (int i = 0; i < n_sp; ++i) {
        float* grow = G->w_sp[sp_idx[i]];
        for (int h = 0; h < 128; ++h) grow[h] += d_acc_sp[h];
    }
    return pred;
}

// Forward + optional backward for Policy-V2 (FiLM16) on 11-dim root policy target
inline float policy_forward_backward(const DualParams& P, const TrainSample& smp, float pol_weight,
                                     float pol_temp, bool do_bwd, DualParams* G) noexcept {
    if (!smp.has_pi) return 0.0f;
    int8_t acts[10];
    const int n = gen_actions_i8(smp.st, 0, acts);
    if (n <= 1) return 0.0f;

    float tgt[10]{};
    float tsum = 0.0f;
    for (int i = 0; i < n; ++i) {
        const int a = static_cast<int>(acts[i]);
        const float p = (a >= 0 && a < NUM_ACTIONS) ? std::max(0.0f, smp.pi[static_cast<std::size_t>(a)]) : 0.0f;
        tgt[i] = (pol_temp != 1.0f && p > 0.0f) ? std::pow(p, 1.0f / pol_temp) : p;
        tsum += tgt[i];
    }
    if (tsum <= 1e-6f) return 0.0f;
    for (int i = 0; i < n; ++i) tgt[i] /= tsum;

    float X[10][TB_POL_IN];
    extract_policy_features(smp.st, acts, n, X);

    const int bkt = std::clamp(static_cast<int>(smp.st.turn) / 15, 0, TB_POL_BKT - 1);
    float pre[10][64], H[10][64];
    float s_mean[64]{}, s_max[64]{};
    int argm[64]{};
    for (int h = 0; h < 64; ++h) s_max[h] = -1.0f;

    for (int i = 0; i < n; ++i) {
        for (int h = 0; h < 64; ++h) {
            float acc = P.pol_b1[h];
            for (int k = 0; k < TB_POL_IN; ++k) acc += X[i][k] * P.pol_w1[k][h];
            pre[i][h] = acc;
            const float c = std::clamp(acc, 0.0f, 1.0f);
            const float hv = c * c;
            H[i][h] = hv;
            s_mean[h] += hv;
            if (hv > s_max[h]) { s_max[h] = hv; argm[h] = i; }
        }
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    for (int h = 0; h < 64; ++h) s_mean[h] *= inv_n;

    float z_u[16], hu[16];
    for (int r = 0; r < 16; ++r) {
        float z = P.pol_b_u[r];
        for (int h = 0; h < 64; ++h) z += P.pol_u_mean[r][h] * s_mean[h] + P.pol_u_max[r][h] * s_max[h];
        z_u[r] = z;
        const float c = std::clamp(z, 0.0f, 1.0f);
        hu[r] = c * c;
    }

    float we[64];
    for (int h = 0; h < 64; ++h) {
        float w = P.pol_w2[bkt][h] + P.pol_w2_mean[bkt][h] * s_mean[h] + P.pol_w2_max[bkt][h] * s_max[h];
        for (int r = 0; r < 16; ++r) w += hu[r] * P.pol_v_out[r][h];
        we[h] = w;
    }

    float logits[10], max_l = -1e9f;
    for (int i = 0; i < n; ++i) {
        float l = 0.0f;
        for (int h = 0; h < 64; ++h) l += H[i][h] * we[h];
        logits[i] = l;
        if (l > max_l) max_l = l;
    }

    float probs[10], esum = 0.0f;
    for (int i = 0; i < n; ++i) { probs[i] = std::exp(std::clamp(logits[i] - max_l, -20.0f, 0.0f)); esum += probs[i]; }
    const float inv_e = 1.0f / std::max(1e-9f, esum);
    float ce = 0.0f;
    for (int i = 0; i < n; ++i) {
        probs[i] *= inv_e;
        if (tgt[i] > 1e-7f) ce -= tgt[i] * std::log(std::max(1e-7f, probs[i]));
    }

    if (!do_bwd || !G) return ce;

    float d_we[64]{};
    float d_H[10][64]{};
    for (int i = 0; i < n; ++i) {
        const float dl = pol_weight * (probs[i] - tgt[i]);
        for (int h = 0; h < 64; ++h) {
            d_H[i][h] += dl * we[h];
            d_we[h] += dl * H[i][h];
        }
    }

    float d_s_mean[64]{}, d_s_max[64]{};
    for (int h = 0; h < 64; ++h) {
        G->pol_w2[bkt][h] += d_we[h];
        G->pol_w2_mean[bkt][h] += d_we[h] * s_mean[h];
        G->pol_w2_max[bkt][h] += d_we[h] * s_max[h];
        d_s_mean[h] += d_we[h] * P.pol_w2_mean[bkt][h];
        d_s_max[h] += d_we[h] * P.pol_w2_max[bkt][h];
    }

    for (int r = 0; r < 16; ++r) {
        float d_hu = 0.0f;
        for (int h = 0; h < 64; ++h) {
            G->pol_v_out[r][h] += d_we[h] * hu[r];
            d_hu += d_we[h] * P.pol_v_out[r][h];
        }
        if (z_u[r] > 0.0f && z_u[r] < 1.0f) {
            const float d_z = d_hu * (2.0f * z_u[r]);
            G->pol_b_u[r] += d_z;
            for (int h = 0; h < 64; ++h) {
                G->pol_u_mean[r][h] += d_z * s_mean[h];
                G->pol_u_max[r][h] += d_z * s_max[h];
                d_s_mean[h] += d_z * P.pol_u_mean[r][h];
                d_s_max[h] += d_z * P.pol_u_max[r][h];
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        for (int h = 0; h < 64; ++h) {
            float dh = d_H[i][h] + d_s_mean[h] * inv_n + ((i == argm[h]) ? d_s_max[h] : 0.0f);
            if (pre[i][h] > 0.0f && pre[i][h] < 1.0f) {
                const float d_pre = dh * (2.0f * pre[i][h]);
                G->pol_b1[h] += d_pre;
                for (int k = 0; k < TB_POL_IN; ++k) G->pol_w1[k][h] += d_pre * X[i][k];
            }
        }
    }
    return ce;
}

inline void adamw_update_range(float* w, const float* g, float* m, float* v, std::size_t n,
                               float lr, float wd, float b1_corr, float b2_corr, float clip_lo, float clip_hi) noexcept {
    constexpr float B1 = 0.9f, B2 = 0.999f, EPS = 1e-8f;
    for (std::size_t i = 0; i < n; ++i) {
        const float gi = std::clamp(g[i], -5.0f, 5.0f);
        m[i] = B1 * m[i] + (1.0f - B1) * gi;
        v[i] = B2 * v[i] + (1.0f - B2) * gi * gi;
        const float mh = m[i] * b1_corr;
        const float vh = v[i] * b2_corr;
        float nw = w[i] * (1.0f - lr * wd) - lr * (mh / (std::sqrt(vh) + EPS));
        if (clip_lo < clip_hi) nw = std::clamp(nw, clip_lo, clip_hi);
        w[i] = nw;
    }
}

inline uint32_t export_weights_package(const std::string& out_dir) {
    std::vector<uint8_t> raw;
    raw.reserve(V37_WEIGHTS_BYTES);
    auto push = [&](const void* src, std::size_t bytes) {
        const auto* p = static_cast<const uint8_t*>(src);
        raw.insert(raw.end(), p, p + bytes);
    };
    push(POL_W1_T, sizeof(POL_W1_T));
    push(POL_B1_ALIGNED, sizeof(POL_B1_ALIGNED));
    push(POL_W2_ALIGNED, sizeof(POL_W2_ALIGNED));
    push(POL_W2_MEAN_ALIGNED, sizeof(POL_W2_MEAN_ALIGNED));
    push(POL_W2_MAX_ALIGNED, sizeof(POL_W2_MAX_ALIGNED));
    push(POL_U_MEAN_ALIGNED, sizeof(POL_U_MEAN_ALIGNED));
    push(POL_U_MAX_ALIGNED, sizeof(POL_U_MAX_ALIGNED));
    push(POL_B_U_ALIGNED, sizeof(POL_B_U_ALIGNED));
    push(POL_V_OUT_ALIGNED, sizeof(POL_V_OUT_ALIGNED));
    push(P11_W_SP, sizeof(P11_W_SP));
    push(P11_B_SP, sizeof(P11_B_SP));
    push(P11_W_PSQT, sizeof(P11_W_PSQT));
    push(P11_W_SC1, sizeof(P11_W_SC1));
    push(P11_B_SC1_ADJ, sizeof(P11_B_SC1_ADJ));
    push(P12_W2A, sizeof(P12_W2A));
    push(P12_B2A, sizeof(P12_B2A));
    push(P11_W2, sizeof(P11_W2));
    push(P11_B2, sizeof(P11_B2));
    push(P11_W3, sizeof(P11_W3));
    push(P11_B3, sizeof(P11_B3));

    const uint32_t crc = v37_crc32(raw.data(), raw.size());
    const std::string bin_path = out_dir + "/v5_trained_weights.bin";
    if (std::FILE* bf = std::fopen(bin_path.c_str(), "wb")) {
        std::fwrite(raw.data(), 1u, raw.size(), bf);
        std::fclose(bf);
    }

    static constexpr const char B85[] =
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";
    std::string b85;
    b85.reserve((raw.size() / 4u) * 5u + 8u);
    for (std::size_t i = 0; i + 3 < raw.size(); i += 4) {
        uint32_t v = (static_cast<uint32_t>(raw[i]) << 24)
                   | (static_cast<uint32_t>(raw[i + 1]) << 16)
                   | (static_cast<uint32_t>(raw[i + 2]) << 8)
                   | static_cast<uint32_t>(raw[i + 3]);
        char c[5];
        for (int k = 4; k >= 0; --k) { c[k] = B85[v % 85u]; v /= 85u; }
        b85.append(c, 5u);
    }

    const std::size_t chunk_sz = 26535u;
    for (int part = 0; part < 5; ++part) {
        const std::size_t s0 = static_cast<std::size_t>(part) * chunk_sz;
        const std::size_t s1 = std::min(b85.size(), s0 + chunk_sz);
        char fname[256];
        std::snprintf(fname, sizeof(fname), "%s/v5_trained_w%02d.hpp", out_dir.c_str(), part + 1);
        std::FILE* hf = std::fopen(fname, "wb");
        if (!hf) continue;
        std::fprintf(hf, "#pragma once\n// Cloud-trained V5 weights part %d/5 (CRC32 0x%08X)\nnamespace v37_st {\n"
                         "inline constexpr const char V37_W_B85_%d[] =\n", part + 1, crc, part + 1);
        for (std::size_t pos = s0; pos < s1; pos += 120u) {
            const std::size_t len = std::min<std::size_t>(120u, s1 - pos);
            std::fputc('"', hf);
            for (std::size_t j = 0; j < len; ++j) {
                const char ch = b85[pos + j];
                if (ch == '?' && j + 1 < len && b85[pos + j + 1] == '?') {
                    std::fputs("?\" \"?", hf);
                    ++j;
                } else {
                    std::fputc(ch, hf);
                }
            }
            std::fputs("\"\n", hf);
        }
        std::fputs(";\n} // namespace v37_st\n", hf);
        std::fclose(hf);
    }
    return crc;
}

inline bool parse_train_cli(int argc, char** argv, TrainConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); return nullptr; }
            return argv[++i];
        };
        if (a == "--shard") { const char* v = need("--shard"); if (!v) return false; cfg.shard = std::atoi(v); }
        else if (a == "--data-dir") { const char* v = need("--data-dir"); if (!v) return false; cfg.data_dir = v; }
        else if (a == "--out-dir") { const char* v = need("--out-dir"); if (!v) return false; cfg.out_dir = v; }
        else if (a == "--threads") { const char* v = need("--threads"); if (!v) return false; cfg.threads = std::atoi(v); }
        else if (a == "--steps") { const char* v = need("--steps"); if (!v) return false; cfg.steps = std::strtoull(v, nullptr, 10); }
        else if (a == "--batch") { const char* v = need("--batch"); if (!v) return false; cfg.batch_size = std::max(8, std::atoi(v)); }
        else if (a == "--lr-val") { const char* v = need("--lr-val"); if (!v) return false; cfg.lr_val = std::strtof(v, nullptr); }
        else if (a == "--lr-pol") { const char* v = need("--lr-pol"); if (!v) return false; cfg.lr_pol = std::strtof(v, nullptr); }
        else if (a == "--wd") { const char* v = need("--wd"); if (!v) return false; cfg.wd = std::strtof(v, nullptr); }
        else if (a == "--q-blend") { const char* v = need("--q-blend"); if (!v) return false; cfg.q_blend = std::clamp(std::strtof(v, nullptr), 0.0f, 1.0f); }
        else if (a == "--pol-weight") { const char* v = need("--pol-weight"); if (!v) return false; cfg.pol_weight = std::strtof(v, nullptr); }
        else if (a == "--rho-temp") { const char* v = need("--rho-temp"); if (!v) return false; cfg.rho_temp = std::strtof(v, nullptr); }
        else if (a == "--pol-temp") { const char* v = need("--pol-temp"); if (!v) return false; cfg.pol_temp = std::max(0.1f, std::strtof(v, nullptr)); }
        else if (a == "--max-samples") { const char* v = need("--max-samples"); if (!v) return false; cfg.max_samples = std::strtoull(v, nullptr, 10); }
        else if (a == "--seed") { const char* v = need("--seed"); if (!v) return false; cfg.seed = std::strtoull(v, nullptr, 10); }
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); return false; }
    }
    return true;
}

inline int run_cloud_train_main(int argc, char** argv) {
    TrainConfig cfg{};
    if (!parse_train_cli(argc, argv, cfg)) return 2;

    init_v37_all();
    init_zobrist();

    int n_threads = cfg.threads;
    if (n_threads <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        n_threads = (hc > 0u) ? static_cast<int>(hc) : 4;
    }
    n_threads = std::clamp(n_threads, 1, 64);

    std::vector<TrainSample> corpus;
    load_corpus(cfg.data_dir, cfg.max_samples, corpus);
    if (corpus.size() < 16u) {
        std::fprintf(stderr, "[cloud_train] Insufficient corpus samples (%zu) in %s\n",
                     corpus.size(), cfg.data_dir.c_str());
        return 1;
    }

    SplitMix64 rng(cfg.seed + static_cast<uint64_t>(cfg.shard) * 0x9e3779b97f4a7c15ULL);
    for (std::size_t i = corpus.size() - 1; i > 0; --i) {
        const std::size_t j = static_cast<std::size_t>(rng.next_u64() % (i + 1));
        std::swap(corpus[i], corpus[j]);
    }
    const std::size_t n_val = std::clamp<std::size_t>(corpus.size() / 10u, 8u, 4096u);
    const std::size_t n_trn = corpus.size() - n_val;

    auto P = std::make_unique<DualParams>();
    auto M = std::make_unique<DualParams>();
    auto V = std::make_unique<DualParams>();
    P->load_from_loaded_engine();
    M->zero();
    V->zero();

    std::vector<std::unique_ptr<DualParams>> tgrads(static_cast<std::size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) tgrads[static_cast<std::size_t>(t)] = std::make_unique<DualParams>();

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::size_t> batch_idx(static_cast<std::size_t>(cfg.batch_size));

    for (uint64_t step = 1ULL; step <= cfg.steps; ++step) {
        for (int b = 0; b < cfg.batch_size; ++b) {
            batch_idx[static_cast<std::size_t>(b)] = static_cast<std::size_t>(rng.next_u64() % n_trn);
        }

        if (n_threads == 1) {
            tgrads[0]->zero();
            for (int b = 0; b < cfg.batch_size; ++b) {
                float bce_tmp = 0.0f;
                const TrainSample& s = corpus[batch_idx[static_cast<std::size_t>(b)]];
                value_forward_backward(*P, s, cfg.q_blend, cfg.rho_temp, true, tgrads[0].get(), bce_tmp);
                policy_forward_backward(*P, s, cfg.pol_weight, cfg.pol_temp, true, tgrads[0].get());
            }
        } else {
            std::vector<std::thread> ths;
            ths.reserve(static_cast<std::size_t>(n_threads));
            for (int tid = 0; tid < n_threads; ++tid) {
                ths.emplace_back([&, tid]() {
                    DualParams* g = tgrads[static_cast<std::size_t>(tid)].get();
                    g->zero();
                    const int b0 = (cfg.batch_size * tid) / n_threads;
                    const int b1 = (cfg.batch_size * (tid + 1)) / n_threads;
                    for (int b = b0; b < b1; ++b) {
                        float bce_tmp = 0.0f;
                        const TrainSample& s = corpus[batch_idx[static_cast<std::size_t>(b)]];
                        value_forward_backward(*P, s, cfg.q_blend, cfg.rho_temp, true, g, bce_tmp);
                        policy_forward_backward(*P, s, cfg.pol_weight, cfg.pol_temp, true, g);
                    }
                });
            }
            for (auto& th : ths) th.join();
            for (int tid = 1; tid < n_threads; ++tid) tgrads[0]->add_inplace(*tgrads[static_cast<std::size_t>(tid)]);
        }

        const float inv_bs = 1.0f / static_cast<float>(cfg.batch_size);
        float* g0 = reinterpret_cast<float*>(tgrads[0].get());
        constexpr std::size_t TOTAL_F = sizeof(DualParams) / sizeof(float);
        for (std::size_t i = 0; i < TOTAL_F; ++i) g0[i] *= inv_bs;

        const double prog = static_cast<double>(step - 1ULL) / static_cast<double>(std::max<uint64_t>(1ULL, cfg.steps));
        const float cos_mul = cfg.lr_min_ratio + (1.0f - cfg.lr_min_ratio) * 0.5f * (1.0f + static_cast<float>(std::cos(3.14159265358979323846 * prog)));
        const float lr_p = cfg.lr_pol * cos_mul;
        const float lr_v = cfg.lr_val * cos_mul;
        const float b1c = 1.0f / (1.0f - std::pow(0.9f, static_cast<float>(step)));
        const float b2c = 1.0f / (1.0f - std::pow(0.999f, static_cast<float>(step)));

        // Policy AdamW (FP32 unconstrained)
        constexpr std::size_t POL_FLOATS = (sizeof(P->pol_w1) + sizeof(P->pol_b1) + sizeof(P->pol_w2)
            + sizeof(P->pol_w2_mean) + sizeof(P->pol_w2_max) + sizeof(P->pol_u_mean)
            + sizeof(P->pol_u_max) + sizeof(P->pol_b_u) + sizeof(P->pol_v_out)) / sizeof(float);
        adamw_update_range(&P->pol_w1[0][0], &tgrads[0]->pol_w1[0][0], &M->pol_w1[0][0], &V->pol_w1[0][0],
                           POL_FLOATS, lr_p, cfg.wd, b1c, b2c, 0.0f, 0.0f);

        // Value QAT AdamW (clipped to exact integer quantization bounds)
        adamw_update_range(&P->w_sp[0][0], &tgrads[0]->w_sp[0][0], &M->w_sp[0][0], &V->w_sp[0][0], 464u * 128u, lr_v, cfg.wd, b1c, b2c, -127.0f, 127.0f);
        adamw_update_range(P->b_sp, tgrads[0]->b_sp, M->b_sp, V->b_sp, 128u, lr_v, 0.0f, b1c, b2c, -32767.0f, 32767.0f);
        adamw_update_range(&P->w_psqt[0][0], &tgrads[0]->w_psqt[0][0], &M->w_psqt[0][0], &V->w_psqt[0][0], 464u * 6u, lr_v, cfg.wd, b1c, b2c, -32767.0f, 32767.0f);
        adamw_update_range(&P->w_sc1[0][0], &tgrads[0]->w_sc1[0][0], &M->w_sc1[0][0], &V->w_sc1[0][0], 32u * 48u, lr_v, cfg.wd, b1c, b2c, -127.0f, 127.0f);
        adamw_update_range(P->b_sc1, tgrads[0]->b_sc1, M->b_sc1, V->b_sc1, 32u, lr_v, 0.0f, b1c, b2c, 0.0f, 0.0f);
        adamw_update_range(&P->w2a[0][0], &tgrads[0]->w2a[0][0], &M->w2a[0][0], &V->w2a[0][0], 96u * 96u, lr_v, cfg.wd, b1c, b2c, -127.0f, 127.0f);
        adamw_update_range(P->b2a, tgrads[0]->b2a, M->b2a, V->b2a, 96u, lr_v, 0.0f, b1c, b2c, 0.0f, 0.0f);
        adamw_update_range(&P->w2[0][0], &tgrads[0]->w2[0][0], &M->w2[0][0], &V->w2[0][0], 64u * 96u, lr_v, cfg.wd, b1c, b2c, -127.0f, 127.0f);
        adamw_update_range(P->b2, tgrads[0]->b2, M->b2, V->b2, 64u, lr_v, 0.0f, b1c, b2c, 0.0f, 0.0f);
        adamw_update_range(&P->w3[0][0], &tgrads[0]->w3[0][0], &M->w3[0][0], &V->w3[0][0], 6u * 64u, lr_v, cfg.wd, b1c, b2c, -127.0f, 127.0f);
        adamw_update_range(P->b3, tgrads[0]->b3, M->b3, V->b3, 6u, lr_v, 0.0f, b1c, b2c, 0.0f, 0.0f);
    }

    // Commit quantized weights into live engine LUTs and verify exact max_dv + metrics on validation split
    P->commit_to_engine_quantized();
    init_tb_luts();

    double val_mse = 0.0, val_bce = 0.0, val_pol_ce = 0.0, sum_dv = 0.0;
    float max_dv = 0.0f;
    std::size_t pol_cnt = 0u;

    for (std::size_t i = n_trn; i < corpus.size(); ++i) {
        const TrainSample& s = corpus[i];
        float bce = 0.0f;
        const float qat_v = value_forward_backward(*P, s, cfg.q_blend, cfg.rho_temp, false, nullptr, bce);
        const float int_v = eval_prob(s.st, false);
        const float dv = std::fabs(qat_v - int_v);
        if (dv > max_dv) max_dv = dv;
        sum_dv += dv;
        const float tgt = s.is_exact ? s.root_q : (cfg.q_blend * s.root_q + (1.0f - cfg.q_blend) * s.z);
        const float err = int_v - tgt;
        val_mse += static_cast<double>(err * err);
        val_bce += static_cast<double>(bce);
        if (s.has_pi) {
            val_pol_ce += static_cast<double>(policy_forward_backward(*P, s, 1.0f, cfg.pol_temp, false, nullptr));
            ++pol_cnt;
        }
    }

    const double inv_val = 1.0 / static_cast<double>(n_val);
    val_mse *= inv_val;
    val_bce *= inv_val;
    const double mean_dv = sum_dv * inv_val;
    const double avg_pol_ce = (pol_cnt > 0u) ? (val_pol_ce / static_cast<double>(pol_cnt)) : 0.0;
    const uint32_t new_crc = export_weights_package(cfg.out_dir);
    const double elapsed = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    const char* qat_gate = (max_dv <= 0.011f) ? "PASS" : "WARN";

    char summary[768];
    std::snprintf(
        summary, sizeof(summary),
        "{\"mode\":\"cloud_train\",\"shard\":%d,\"threads\":%d,\"steps\":%llu,\"batch\":%d,"
        "\"corpus\":%zu,\"train\":%zu,\"val\":%zu,\"val_mse\":%.6f,\"val_bce\":%.6f,"
        "\"pol_ce\":%.6f,\"max_dv\":%.6f,\"mean_dv\":%.6f,\"qat_gate\":\"%s\","
        "\"weights_crc32\":\"0x%08X\",\"elapsed_sec\":%.3f}\n",
        cfg.shard, n_threads, static_cast<unsigned long long>(cfg.steps), cfg.batch_size,
        corpus.size(), n_trn, n_val, val_mse, val_bce, avg_pol_ce, max_dv, mean_dv, qat_gate,
        new_crc, elapsed);

    std::fputs(summary, stdout);
    char mpath[256];
    std::snprintf(mpath, sizeof(mpath), "%s/train_metrics_shard_%d.json", cfg.out_dir.c_str(), cfg.shard);
    if (std::FILE* mf = std::fopen(mpath, "wb")) {
        std::fputs(summary, mf);
        std::fclose(mf);
    }
    return 0;
}

} // namespace v5_train

int main(int argc, char** argv) {
    return v5_train::run_cloud_train_main(argc, argv);
}
