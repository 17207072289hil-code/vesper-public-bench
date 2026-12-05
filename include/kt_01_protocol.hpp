#pragma once
#ifndef VESPER_KT_01_PROTOCOL_HPP
#define VESPER_KT_01_PROTOCOL_HPP 1
// =============================================================================
// kt_01_protocol.hpp
// Zero-Modify .yml Protocol Decoder, 600s Soft Deadline Guard & Charter Locks
// Pure C++20 | Zero External Dependencies | Zero Privacy Footprints
//
// Compatible with public_selfplay_4way.yml:
//   ./public_selfplay --games "${{ inputs.games_per_shard }}" --seed "$SEED" --out "shard_X.jsonl"
//
// Routing table for --games:
//   - Positive integer < 900000          -> Legacy fixed-node mode
//   - "teacher:n1024:t600:eg4" / 911024  -> Tier-A (1,024n + exact rem<=4 + aux)
//   - "teacher:n2048:t600:eg4" / 912048  -> Tier-B (2,048n + exact rem<=4 + aux)
//   - "teacher:n1024:t600:eg4:hybrid" / 921024 -> Tier-C (1,024n + root 32ch TTA-8)
//   - "teacher:n2048:t600:eg4:hybrid" / 922048 -> Tier-D (2,048n + root 32ch TTA-8)
// =============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__linux__)
#  include <pthread.h>
#  include <sched.h>
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace vesper_cloud_teacher {

// =============================================================================
// 1. Compile-Time Charter & Blacklist Hard Locks (BL-01 / BL-04 / BL-17 / BL-19)
// =============================================================================
inline constexpr bool kBl01ZeroMoe            = true;
inline constexpr bool kBl04RuleV5Locked       = true;
inline constexpr bool kBl17NaturalStateAlign  = true;
inline constexpr bool kBl19ZeroColdAttr       = true;

inline constexpr int  kRuleV5InitEnergy       = 10;
inline constexpr int  kRuleV5DashCost         = 3;
inline constexpr int  kRuleV5TrapCost         = 2;
inline constexpr int  kRuleV5TrapDmg          = 6;
inline constexpr int  kRuleV5OrbGain          = 4;
inline constexpr int  kRuleV5OvlGain          = 10;
inline constexpr int  kRuleV5ShieldGain       = 2;
inline constexpr int  kRuleV5DashShieldDmg    = 5;
inline constexpr int  kPolicy24Dim            = 24; // 11 P0 + 11 P1 + 2 Shannon entropies
inline constexpr int  kFutureHorizon          = 3;  // +1, +2, +3 turns

static_assert(kBl01ZeroMoe, "BL-01: MoE / dynamic expert routing is forbidden");
static_assert(kBl04RuleV5Locked && kRuleV5TrapDmg == 6 && kRuleV5OvlGain == 10 &&
                  kRuleV5DashCost == 3 && kRuleV5DashShieldDmg == 5,
              "BL-04: Rule v5 physics constants mismatch");
static_assert(sizeof(State) == 64 && alignof(State) <= 8,
              "BL-17: State must remain 64B with natural alignment <= 8B");
static_assert(kBl19ZeroColdAttr, "BL-19: cold function attributes are forbidden");

// =============================================================================
// 2. Deterministic SplitMix64 PRNG & Seed Derivation
// =============================================================================
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t s = 0x9E3779B97F4A7C15ULL) noexcept : state(s) {}

    inline uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    inline double next_unit() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline float next_float() noexcept {
        return static_cast<float>(next_unit());
    }

    inline int next_int(int bound) noexcept {
        if (bound <= 1) return 0;
        return static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }

    // Marsaglia-Tsang gamma sampler for Dirichlet exploration noise
    inline float next_gamma(float alpha) noexcept {
        if (alpha <= 0.0f) return 0.0f;
        if (alpha < 1.0f) {
            const float u = std::max(1e-7f, next_float());
            return next_gamma(alpha + 1.0f) * std::pow(u, 1.0f / alpha);
        }
        const float d = alpha - 1.0f / 3.0f;
        const float c = 1.0f / std::sqrt(9.0f * d);
        for (int iter = 0; iter < 64; ++iter) {
            const float u1 = std::max(1e-7f, next_float());
            const float u2 = next_float();
            const float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
            const float v = 1.0f + c * z;
            if (v <= 0.0f) continue;
            const float v3 = v * v * v;
            const float u = next_float();
            if (u < 1.0f - 0.0331f * z * z * z * z) return d * v3;
            if (std::log(std::max(1e-7f, u)) < 0.5f * z * z + d * (1.0f - v3 + std::log(v3))) return d * v3;
        }
        return d;
    }
};

inline uint64_t derive_seed(uint64_t base_seed, uint64_t stream_id, uint64_t salt) noexcept {
    SplitMix64 mix(base_seed ^ (stream_id * 0xD1B54A32D192ED03ULL) ^ salt);
    return mix.next_u64();
}

// =============================================================================
// 3. Hardware Detection, Thread Pinning & Cache-Line Aligned Per-Thread Stats
// =============================================================================
inline uint32_t detect_vcpu_count() noexcept {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        const int c = CPU_COUNT(&set);
        if (c > 0) return static_cast<uint32_t>(c);
    }
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    return (hc > 0u) ? static_cast<uint32_t>(hc) : 1u;
}

inline int pin_worker_thread(uint32_t worker_idx) noexcept {
#if defined(__linux__)
    cpu_set_t avail;
    CPU_ZERO(&avail);
    if (sched_getaffinity(0, sizeof(avail), &avail) != 0) return -1;
    std::vector<int> cpus;
    cpus.reserve(64u);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &avail)) cpus.push_back(cpu);
    }
    if (cpus.empty()) return -1;
    const int target = cpus[worker_idx % cpus.size()];
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(target, &one);
    if (pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0) {
        return target;
    }
#else
    (void)worker_idx;
#endif
    return -1;
}

inline void advise_hugepage_region(void* ptr, std::size_t bytes) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (ptr && bytes >= (2u * 1024u * 1024u)) {
        (void)madvise(ptr, bytes, MADV_HUGEPAGE);
    }
#else
    (void)ptr;
    (void)bytes;
#endif
}

struct alignas(64) AlignedAtomicU64 {
    std::atomic<uint64_t> value{0ULL};
    uint8_t pad[56]{};
};

struct alignas(64) ThreadRunStats {
    uint64_t games_completed  = 0ULL;
    uint64_t positions_emitted = 0ULL;
    uint64_t exact_eg_positions = 0ULL;
    uint64_t deep_positions   = 0ULL;
    uint64_t total_search_nodes = 0ULL;
    uint64_t total_exact_nodes  = 0ULL;
    uint64_t p0_wins          = 0ULL;
    uint64_t p1_wins          = 0ULL;
    uint64_t draws            = 0ULL;
    uint64_t z2_ulp_violations = 0ULL;
    int      pinned_cpu       = -1;

    void merge_from(const ThreadRunStats& o) noexcept {
        games_completed   += o.games_completed;
        positions_emitted += o.positions_emitted;
        exact_eg_positions += o.exact_eg_positions;
        deep_positions    += o.deep_positions;
        total_search_nodes += o.total_search_nodes;
        total_exact_nodes  += o.total_exact_nodes;
        p0_wins           += o.p0_wins;
        p1_wins           += o.p1_wins;
        draws             += o.draws;
        z2_ulp_violations += o.z2_ulp_violations;
    }
};

// =============================================================================
// 4. 600s Soft Deadline Guard (Zero Hard-Timeout Data Loss)
// =============================================================================
class SoftDeadlineGuard {
public:
    using Clock = std::chrono::steady_clock;

    explicit SoftDeadlineGuard(double soft_seconds = 600.0) noexcept
        : start_(Clock::now()), soft_seconds_(soft_seconds) {}

    inline double elapsed_seconds() const noexcept {
        const auto now = Clock::now();
        return std::chrono::duration<double>(now - start_).count();
    }

    inline bool should_stop_new_games() const noexcept {
        if (soft_seconds_ <= 0.0) return false;
        return elapsed_seconds() >= soft_seconds_;
    }

    inline double remaining_seconds() const noexcept {
        if (soft_seconds_ <= 0.0) return 1e9;
        return std::max(0.0, soft_seconds_ - elapsed_seconds());
    }

private:
    Clock::time_point start_;
    double soft_seconds_;
};

// =============================================================================
// 5. Teacher Tier & Zero-Modify .yml CLI Protocol Decoder
// =============================================================================
enum class RunMode : uint8_t {
    LegacyFixedNode = 0,
    SuperTeacher    = 1
};

enum class TeacherTier : uint8_t {
    TierA_1024       = 0,
    TierB_2048       = 1,
    TierC_1024Hybrid = 2,
    TierD_2048Hybrid = 3,
    Custom           = 4
};

inline const char* tier_name(TeacherTier t) noexcept {
    switch (t) {
        case TeacherTier::TierA_1024:       return "TierA_n1024_eg4";
        case TeacherTier::TierB_2048:       return "TierB_n2048_eg4";
        case TeacherTier::TierC_1024Hybrid: return "TierC_n1024_eg4_hybrid";
        case TeacherTier::TierD_2048Hybrid: return "TierD_n2048_eg4_hybrid";
        default:                            return "Custom_Teacher";
    }
}

struct TeacherConfig {
    RunMode     mode                = RunMode::SuperTeacher;
    TeacherTier tier                = TeacherTier::TierA_1024;
    uint64_t    max_games           = 0ULL;     // 0 => time-boxed by soft_deadline_sec
    uint64_t    legacy_games        = 2000ULL;
    uint64_t    seed                = 20261205ULL;
    std::string out_path            = "shard_teacher.jsonl";
    std::string raw_games_spec      = "teacher:n1024:t600:eg4";
    uint32_t    nodes_per_move      = 1024u;
    int         exact_eg_max_rem    = 4;
    double      soft_deadline_sec   = 600.0;
    int         threads             = 0;        // 0 => auto-detect available vCPUs
    int         temp_turns          = 8;
    float       soft_policy_temp    = 4.0f;     // Stage-2 Soft Policy T=4
    bool        enable_root_hybrid  = false;    // 32-plane explicit feature + D4xZ2 TTA-8
    bool        self_test           = false;
    bool        force_teacher       = false;
};

inline bool parse_u64_strict(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) return false;
    uint64_t acc = 0ULL;
    for (char ch : sv) {
        if (ch < '0' || ch > '9') return false;
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (acc > (UINT64_MAX - digit) / 10ULL) return false;
        acc = acc * 10ULL + digit;
    }
    out = acc;
    return true;
}

// Decodes --games string into TeacherConfig without modifying public_selfplay_4way.yml
inline bool decode_games_protocol(std::string_view spec, TeacherConfig& cfg) noexcept {
    cfg.raw_games_spec = std::string(spec);

    // 1) Pure numeric routing (handles strict integer validation if ever imposed)
    uint64_t num = 0ULL;
    if (parse_u64_strict(spec, num)) {
        if (num == 911024ULL) {
            cfg.mode = RunMode::SuperTeacher;
            cfg.tier = TeacherTier::TierA_1024;
            cfg.nodes_per_move = 1024u;
            cfg.soft_deadline_sec = 600.0;
            cfg.exact_eg_max_rem = 4;
            cfg.enable_root_hybrid = false;
            cfg.max_games = 0ULL;
            return true;
        }
        if (num == 912048ULL) {
            cfg.mode = RunMode::SuperTeacher;
            cfg.tier = TeacherTier::TierB_2048;
            cfg.nodes_per_move = 2048u;
            cfg.soft_deadline_sec = 600.0;
            cfg.exact_eg_max_rem = 4;
            cfg.enable_root_hybrid = false;
            cfg.max_games = 0ULL;
            return true;
        }
        if (num == 921024ULL) {
            cfg.mode = RunMode::SuperTeacher;
            cfg.tier = TeacherTier::TierC_1024Hybrid;
            cfg.nodes_per_move = 1024u;
            cfg.soft_deadline_sec = 600.0;
            cfg.exact_eg_max_rem = 4;
            cfg.enable_root_hybrid = true;
            cfg.max_games = 0ULL;
            return true;
        }
        if (num == 922048ULL) {
            cfg.mode = RunMode::SuperTeacher;
            cfg.tier = TeacherTier::TierD_2048Hybrid;
            cfg.nodes_per_move = 2048u;
            cfg.soft_deadline_sec = 600.0;
            cfg.exact_eg_max_rem = 4;
            cfg.enable_root_hybrid = true;
            cfg.max_games = 0ULL;
            return true;
        }
        if (num > 0ULL && num < 900000ULL) {
            cfg.mode = cfg.force_teacher ? RunMode::SuperTeacher : RunMode::LegacyFixedNode;
            cfg.legacy_games = num;
            cfg.max_games = num;
            cfg.soft_deadline_sec = 600.0;
            return true;
        }
        return false;
    }

    // 2) String protocol: "teacher:n1024:t600:eg4[:hybrid][:gN]"
    if (spec.rfind("teacher", 0) != 0) return false;

    cfg.mode = RunMode::SuperTeacher;
    cfg.tier = TeacherTier::Custom;
    cfg.nodes_per_move = 1024u;
    cfg.soft_deadline_sec = 600.0;
    cfg.exact_eg_max_rem = 4;
    cfg.enable_root_hybrid = false;
    cfg.max_games = 0ULL;

    std::size_t pos = 0u;
    while (pos < spec.size()) {
        std::size_t next = spec.find(':', pos);
        if (next == std::string_view::npos) next = spec.size();
        const std::string_view tok = spec.substr(pos, next - pos);
        if (tok == "teacher") {
            // prefix
        } else if (tok == "hybrid") {
            cfg.enable_root_hybrid = true;
        } else if (tok.size() > 1 && tok[0] == 'n') {
            uint64_t v = 0ULL;
            if (!parse_u64_strict(tok.substr(1), v) || v < 16ULL || v > 65536ULL) return false;
            cfg.nodes_per_move = static_cast<uint32_t>(v);
        } else if (tok.size() > 1 && tok[0] == 't') {
            uint64_t v = 0ULL;
            if (!parse_u64_strict(tok.substr(1), v) || v > 86400ULL) return false;
            cfg.soft_deadline_sec = static_cast<double>(v);
        } else if (tok.size() > 2 && tok.substr(0, 2) == "eg") {
            uint64_t v = 0ULL;
            if (!parse_u64_strict(tok.substr(2), v) || v > 6ULL) return false;
            cfg.exact_eg_max_rem = static_cast<int>(v);
        } else if (tok.size() > 1 && tok[0] == 'g') {
            uint64_t v = 0ULL;
            if (!parse_u64_strict(tok.substr(1), v)) return false;
            cfg.max_games = v;
        } else if (!tok.empty()) {
            return false;
        }
        pos = (next < spec.size()) ? (next + 1u) : spec.size();
    }

    if (cfg.nodes_per_move == 1024u && !cfg.enable_root_hybrid) cfg.tier = TeacherTier::TierA_1024;
    else if (cfg.nodes_per_move == 2048u && !cfg.enable_root_hybrid) cfg.tier = TeacherTier::TierB_2048;
    else if (cfg.nodes_per_move == 1024u && cfg.enable_root_hybrid) cfg.tier = TeacherTier::TierC_1024Hybrid;
    else if (cfg.nodes_per_move == 2048u && cfg.enable_root_hybrid) cfg.tier = TeacherTier::TierD_2048Hybrid;
    return true;
}

inline void print_teacher_usage(const char* prog) noexcept {
    std::fprintf(stderr,
                 "Usage: %s --games <N | teacher:n1024:t600:eg4[:hybrid][:gM] | 911024..922048>\n"
                 "          [--seed S] [--out file.jsonl] [--threads T]\n"
                 "          [--nodes N] [--deadline SEC] [--eg-rem R] [--hybrid 0|1] [--self-test]\n",
                 prog);
}

inline bool parse_teacher_cli(int argc, char** argv, TeacherConfig& cfg) noexcept {
    bool saw_games = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--games" || arg == "--samples") {
            const char* v = need("--games");
            if (!v || !decode_games_protocol(v, cfg)) {
                std::fprintf(stderr, "Invalid --games protocol spec: %s\n", v ? v : "(null)");
                return false;
            }
            saw_games = true;
        } else if (arg == "--seed") {
            const char* v = need("--seed");
            if (!v || !parse_u64_strict(v, cfg.seed)) return false;
        } else if (arg == "--out") {
            const char* v = need("--out");
            if (!v) return false;
            cfg.out_path = v;
        } else if (arg == "--threads") {
            const char* v = need("--threads");
            if (!v) return false;
            cfg.threads = std::max(0, std::atoi(v));
        } else if (arg == "--nodes" || arg == "--deep-nodes" || arg == "--visits") {
            const char* v = need("--nodes");
            if (!v) return false;
            cfg.nodes_per_move = static_cast<uint32_t>(std::clamp(std::atoi(v), 16, 65536));
        } else if (arg == "--deadline") {
            const char* v = need("--deadline");
            if (!v) return false;
            cfg.soft_deadline_sec = std::max(0.0, std::atof(v));
        } else if (arg == "--eg-rem") {
            const char* v = need("--eg-rem");
            if (!v) return false;
            cfg.exact_eg_max_rem = std::clamp(std::atoi(v), 0, 6);
        } else if (arg == "--hybrid") {
            const char* v = need("--hybrid");
            if (!v) return false;
            cfg.enable_root_hybrid = (std::atoi(v) != 0);
        } else if (arg == "--temp-turns") {
            const char* v = need("--temp-turns");
            if (!v) return false;
            cfg.temp_turns = std::clamp(std::atoi(v), 0, MAX_TURNS);
        } else if (arg == "--teacher") {
            cfg.force_teacher = true;
            cfg.mode = RunMode::SuperTeacher;
        } else if (arg == "--self-test") {
            cfg.self_test = true;
            cfg.mode = RunMode::SuperTeacher;
        } else if (arg == "-h" || arg == "--help") {
            print_teacher_usage(argv[0]);
            std::exit(0);
        } else {
            // Allow legacy flags silently when routing to LegacyFixedNode
            if (arg == "--fast-nodes" || arg == "--pcr-prob" || arg == "--emit-fast") {
                if (i + 1 < argc) ++i;
            } else {
                std::fprintf(stderr, "Unknown option: %.*s\n", static_cast<int>(arg.size()), arg.data());
                return false;
            }
        }
    }
    if (!cfg.self_test && !saw_games) {
        cfg.mode = RunMode::SuperTeacher;
    }
    if (cfg.threads <= 0) {
        cfg.threads = static_cast<int>(detect_vcpu_count());
    }
    return true;
}

} // namespace vesper_cloud_teacher

#endif // VESPER_KT_01_PROTOCOL_HPP
