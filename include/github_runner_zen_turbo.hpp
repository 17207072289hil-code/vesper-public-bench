// ============================================================================
// github_runner_zen_turbo.hpp
// Vesper Public Bench — GitHub Actions Linux Runner (AMD EPYC Zen3/Zen4/Zen5)
// Hardware Adaptation, Anti-SIGILL ISA Dispatch & Batch-128 Scheduler
// ============================================================================
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#  include <pthread.h>
#  include <sched.h>
#  include <sys/mman.h>
#  include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#  include <cpuid.h>
#  include <immintrin.h>
#  include <x86intrin.h>
#  define VESPER_GH_X86_64 1
#else
#  define VESPER_GH_X86_64 0
#endif

#if defined(VESPER_GH_PORTABLE_BUILD) && VESPER_GH_PORTABLE_BUILD
#  if defined(__AVX512F__)
#    error "[VESPER_GH_PORTABLE_BUILD] -mavx512f is FORBIDDEN for cross-runner binaries! Use -march=x86-64-v3 -mtune=znver3, or build natively on each runner."
#  endif
#endif

namespace vesper::gh_runner {

struct ArchLimits {
    static constexpr std::size_t CACHE_LINE_BYTES       = 64;
    static constexpr std::size_t L1D_BYTES              = 32 * 1024;
    static constexpr std::size_t L2_BYTES_ZEN3          = 512 * 1024;
    static constexpr std::size_t L2_BYTES_ZEN4          = 1024 * 1024;
    static constexpr std::size_t L3_CCX_BYTES           = 32 * 1024 * 1024;
    static constexpr std::size_t TT_MIN_MIB             = 4;
    static constexpr std::size_t TT_DEFAULT_TOTAL_MIB   = 16;
    static constexpr std::size_t TT_MAX_TOTAL_MIB       = 24;
    static constexpr std::size_t DEFAULT_GAMES_PER_CORE = 32;
    static constexpr std::size_t HUGE_PAGE_2MB          = 2 * 1024 * 1024;
};

enum class CpuTier : uint8_t { Unknown = 0, GenericX64 = 1, Zen3_Milan = 2, Zen4_Genoa = 3, Zen5_Turin = 4, Intel_Other = 5 };
enum class SimdProfile : uint8_t { Scalar = 0, AVX2_FMA = 1, AVX512_Zen4 = 2, AVX512_Full = 3 };

struct HostHwProfile {
    CpuTier     tier           = CpuTier::Unknown;
    SimdProfile simd_profile   = SimdProfile::Scalar;
    uint32_t    family         = 0;
    uint32_t    model          = 0;
    uint32_t    vcpu_available = 1;
    std::size_t l2_bytes       = ArchLimits::L2_BYTES_ZEN3;
    std::size_t l3_ccx_bytes   = ArchLimits::L3_CCX_BYTES;
    bool        is_amd         = false;
    bool        has_avx2       = false;
    bool        has_fma        = false;
    bool        has_bmi2       = false;
    bool        has_avx512f    = false;
    bool        has_avx512bw   = false;
    bool        has_avx512vl   = false;
    bool        has_avx512vnni = false;
    bool        os_avx_ok      = false;
    bool        os_avx512_ok   = false;
    char        vendor[13]     = {0};
};

inline uint32_t detect_available_vcpus() noexcept {
#if defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    if (sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0) {
        int count = CPU_COUNT(&cpuset);
        if (count > 0) return static_cast<uint32_t>(count);
    }
#endif
    unsigned hc = std::thread::hardware_concurrency();
    return hc > 0 ? static_cast<uint32_t>(hc) : 1u;
}

inline HostHwProfile detect_host_hw() noexcept {
    HostHwProfile p{};
    p.vcpu_available = detect_available_vcpus();
#if VESPER_GH_X86_64
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid(0, eax, ebx, ecx, edx);
    const unsigned int max_leaf = eax;
    std::memcpy(p.vendor + 0, &ebx, 4);
    std::memcpy(p.vendor + 4, &edx, 4);
    std::memcpy(p.vendor + 8, &ecx, 4);
    p.vendor[12] = '\0';
    p.is_amd = (std::strcmp(p.vendor, "AuthenticAMD") == 0);
    bool osxsave = false;
    if (max_leaf >= 1) {
        __cpuid(1, eax, ebx, ecx, edx);
        uint32_t bf = (eax >> 8) & 0xFu, ef = (eax >> 20) & 0xFFu;
        uint32_t bm = (eax >> 4) & 0xFu, em = (eax >> 16) & 0xFu;
        p.family = (bf == 0xFu) ? (bf + ef) : bf;
        p.model  = (bf == 0x6u || bf == 0xFu) ? ((em << 4) | bm) : bm;
        osxsave  = (ecx & (1u << 27)) != 0;
        p.has_fma = (ecx & (1u << 12)) != 0;
    }
    if (osxsave) {
        unsigned int lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        p.os_avx_ok    = ((lo & 0x06u) == 0x06u);
        p.os_avx512_ok = ((lo & 0xE6u) == 0xE6u);
    }
    if (max_leaf >= 7) {
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        p.has_avx2       = p.os_avx_ok    && ((ebx & (1u << 5))  != 0);
        p.has_bmi2       =                   ((ebx & (1u << 8))  != 0);
        p.has_avx512f    = p.os_avx512_ok && ((ebx & (1u << 16)) != 0);
        p.has_avx512bw   = p.os_avx512_ok && ((ebx & (1u << 30)) != 0);
        p.has_avx512vl   = p.os_avx512_ok && ((ebx & (1u << 31)) != 0);
        p.has_avx512vnni = p.os_avx512_ok && ((ecx & (1u << 11)) != 0);
    }
    if (p.is_amd) {
        if (p.family == 0x19u && !p.has_avx512f) { p.tier = CpuTier::Zen3_Milan; p.l2_bytes = ArchLimits::L2_BYTES_ZEN3; }
        else if (p.family == 0x19u && p.has_avx512f) { p.tier = CpuTier::Zen4_Genoa; p.l2_bytes = ArchLimits::L2_BYTES_ZEN4; }
        else if (p.family >= 0x1Au) { p.tier = CpuTier::Zen5_Turin; p.l2_bytes = ArchLimits::L2_BYTES_ZEN4; }
        else { p.tier = CpuTier::GenericX64; }
    } else if (std::strcmp(p.vendor, "GenuineIntel") == 0) {
        p.tier = CpuTier::Intel_Other;
    } else {
        p.tier = CpuTier::GenericX64;
    }
    if (p.has_avx512f && p.has_avx512bw && p.has_avx512vl)
        p.simd_profile = (p.tier == CpuTier::Zen4_Genoa) ? SimdProfile::AVX512_Zen4 : SimdProfile::AVX512_Full;
    else if (p.has_avx2 && p.has_fma) p.simd_profile = SimdProfile::AVX2_FMA;
    else p.simd_profile = SimdProfile::Scalar;
#endif
    return p;
}

inline const char* cpu_tier_name(CpuTier t) noexcept {
    switch (t) {
        case CpuTier::Zen3_Milan:  return "AMD_EPYC_Zen3_Milan";
        case CpuTier::Zen4_Genoa:  return "AMD_EPYC_Zen4_Genoa";
        case CpuTier::Zen5_Turin:  return "AMD_EPYC_Zen5_Turin";
        case CpuTier::Intel_Other: return "Intel_x86_64";
        case CpuTier::GenericX64:  return "Generic_x86_64";
        default:                   return "Unknown";
    }
}

inline const char* simd_profile_name(SimdProfile s) noexcept {
    switch (s) {
        case SimdProfile::AVX512_Full: return "AVX512_Full";
        case SimdProfile::AVX512_Zen4: return "AVX512_Zen4_DoublePumped";
        case SimdProfile::AVX2_FMA:    return "AVX2_FMA3_BMI2";
        default:                       return "Scalar";
    }
}

struct CloudBatchConfig {
    uint32_t    worker_threads    = 4;
    uint32_t    games_per_thread  = 32;
    uint32_t    total_batch_games = 128;
    std::size_t tt_total_mib      = 16;
    std::size_t tt_per_worker_mib = 4;

    static CloudBatchConfig for_host(const HostHwProfile& hw,
                                     std::size_t requested_total_tt_mib = ArchLimits::TT_DEFAULT_TOTAL_MIB,
                                     uint32_t games_per_core = ArchLimits::DEFAULT_GAMES_PER_CORE) noexcept {
        CloudBatchConfig cfg{};
        cfg.worker_threads = std::max<uint32_t>(1u, std::min<uint32_t>(hw.vcpu_available, 8u));
        cfg.games_per_thread = std::max<uint32_t>(1u, games_per_core);
        cfg.total_batch_games = cfg.worker_threads * cfg.games_per_thread;
        std::size_t clamped = std::clamp(requested_total_tt_mib, ArchLimits::TT_MIN_MIB, ArchLimits::TT_MAX_TOTAL_MIB);
        std::size_t raw = std::max<std::size_t>(1, clamped / cfg.worker_threads);
        std::size_t pow2 = 1;
        while ((pow2 << 1) <= raw) pow2 <<= 1;
        cfg.tt_per_worker_mib = pow2;
        cfg.tt_total_mib      = pow2 * cfg.worker_threads;
        return cfg;
    }
};

inline std::string format_runner_banner(const HostHwProfile& hw, const CloudBatchConfig& cfg) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "[GH-ZEN-TURBO] vendor=%s tier=%s vcpu=%u L2=%zuKiB L3=%zuMiB simd=%s avx2=%d avx512=%d vnni=%d | batch=%u(%ux%u) tt=%zuMiB",
        hw.vendor, cpu_tier_name(hw.tier), hw.vcpu_available, hw.l2_bytes / 1024, hw.l3_ccx_bytes / (1024 * 1024),
        simd_profile_name(hw.simd_profile), hw.has_avx2 ? 1 : 0, hw.has_avx512f ? 1 : 0, hw.has_avx512vnni ? 1 : 0,
        cfg.total_batch_games, cfg.worker_threads, cfg.games_per_thread, cfg.tt_total_mib);
    return std::string(buf);
}

} // namespace vesper::gh_runner
