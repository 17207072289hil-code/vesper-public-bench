// ============================================================================
// github_runner_zen_turbo_v2.hpp
// AMD EPYC Zen3/Zen4/Zen5 Deep Overclock Upgrade Patch (<35 KB, Zero Deps)
//
// Overclock 1: 4x4 Vertical AVX-512 VNNI / 4x2 AVX2 Batch-8 NNUE Kernel
//   - Consumes K4-packed W[K/4][M][4] directly (0-LSB exact, CRC 0x395CFCB8)
//   - 8-state (16-perspective) batched forward pass + 8-way wavefront queue
// Overclock 2: AMD Zen CCX Zero-False-Sharing & Low-Syscall Runtime
//   - alignas(64) per-thread stats & 7.5 KiB L1d Batch8Workspace
//   - cgroup-aware pthread_setaffinity_np + MADV_HUGEPAGE + 64 KiB JSONL buf
// Flags: -O3 -std=c++20 -march=native -Wall -Wextra -Werror -pthread
// ============================================================================
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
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
#    error "[VESPER_GH_PORTABLE_BUILD] -mavx512f is FORBIDDEN for portable builds!"
#  endif
#endif

#if defined(VESPER_ZT2_FORCE_SCALAR) || defined(VESPER_FORCE_SCALAR)
#  define VESPER_ZT2_HAS_AVX512_VNNI 0
#  define VESPER_ZT2_HAS_AVX512_BW   0
#  define VESPER_ZT2_HAS_AVX2        0
#else
#  if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
#    define VESPER_ZT2_HAS_AVX512_VNNI 1
#  else
#    define VESPER_ZT2_HAS_AVX512_VNNI 0
#  endif
#  if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#    define VESPER_ZT2_HAS_AVX512_BW 1
#  else
#    define VESPER_ZT2_HAS_AVX512_BW 0
#  endif
#  if defined(__AVX2__)
#    define VESPER_ZT2_HAS_AVX2 1
#  else
#    define VESPER_ZT2_HAS_AVX2 0
#  endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define VESPER_ZT2_INLINE   __attribute__((always_inline)) inline
#  define VESPER_ZT2_RESTRICT __restrict__
#else
#  define VESPER_ZT2_INLINE   inline
#  define VESPER_ZT2_RESTRICT
#endif

namespace vesper::gh_runner {

// ============================================================================
// 1. AMD EPYC Zen Hardware Profile & Runtime CPUID / OSXSAVE Dispatch
// ============================================================================
struct ArchLimits {
  static constexpr std::size_t CACHE_LINE_BYTES       = 64u;
  static constexpr std::size_t L1D_BYTES              = 32u * 1024u;
  static constexpr std::size_t L2_BYTES_ZEN3          = 512u * 1024u;
  static constexpr std::size_t L2_BYTES_ZEN4          = 1024u * 1024u;
  static constexpr std::size_t L3_CCX_BYTES           = 32u * 1024u * 1024u;
  static constexpr std::size_t TT_MIN_MIB             = 4u;
  static constexpr std::size_t TT_DEFAULT_TOTAL_MIB   = 16u;
  static constexpr std::size_t TT_MAX_TOTAL_MIB       = 32u;
  static constexpr std::size_t DEFAULT_GAMES_PER_CORE = 32u;
  static constexpr std::size_t HUGE_PAGE_2MB          = 2u * 1024u * 1024u;
  static constexpr std::size_t BATCH_WIDTH            = 8u;
  static constexpr std::size_t JSONL_BUF_BYTES        = 64u * 1024u;
  static constexpr uint32_t    EXPECTED_WEIGHT_CRC    = 0x395CFCB8u;
};

enum class CpuTier : uint8_t {
  Unknown = 0, GenericX64 = 1, Zen3_Milan = 2, Zen4_Genoa = 3, Zen5_Turin = 4, Intel_Other = 5
};
enum class SimdProfile : uint8_t {
  Scalar = 0, AVX2_FMA = 1, AVX512_Zen4 = 2, AVX512_Full = 3
};

struct HostHwProfile {
  CpuTier     tier           = CpuTier::Unknown;
  SimdProfile simd_profile   = SimdProfile::Scalar;
  uint32_t    family         = 0u;
  uint32_t    model          = 0u;
  uint32_t    vcpu_available = 1u;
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
  return hc > 0u ? static_cast<uint32_t>(hc) : 1u;
}

inline HostHwProfile detect_host_hw() noexcept {
  HostHwProfile p{};
  p.vcpu_available = detect_available_vcpus();
#if VESPER_GH_X86_64
  unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
  __cpuid(0, eax, ebx, ecx, edx);
  const unsigned int max_leaf = eax;
  std::memcpy(p.vendor + 0, &ebx, 4);
  std::memcpy(p.vendor + 4, &edx, 4);
  std::memcpy(p.vendor + 8, &ecx, 4);
  p.vendor[12] = '\0';
  p.is_amd = (std::strcmp(p.vendor, "AuthenticAMD") == 0);
  bool osxsave = false;
  if (max_leaf >= 1u) {
    __cpuid(1, eax, ebx, ecx, edx);
    uint32_t bf = (eax >> 8) & 0xFu, ef = (eax >> 20) & 0xFFu;
    uint32_t bm = (eax >> 4) & 0xFu, em = (eax >> 16) & 0xFu;
    p.family = (bf == 0xFu) ? (bf + ef) : bf;
    p.model  = (bf == 0x6u || bf == 0xFu) ? ((em << 4) | bm) : bm;
    osxsave  = (ecx & (1u << 27)) != 0u;
    p.has_fma = (ecx & (1u << 12)) != 0u;
  }
  if (osxsave) {
    unsigned int lo = 0u, hi = 0u;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    p.os_avx_ok    = ((lo & 0x06u) == 0x06u);
    p.os_avx512_ok = ((lo & 0xE6u) == 0xE6u);
  }
  if (max_leaf >= 7u) {
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    p.has_avx2       = p.os_avx_ok    && ((ebx & (1u << 5))  != 0u);
    p.has_bmi2       =                   ((ebx & (1u << 8))  != 0u);
    p.has_avx512f    = p.os_avx512_ok && ((ebx & (1u << 16)) != 0u);
    p.has_avx512bw   = p.os_avx512_ok && ((ebx & (1u << 30)) != 0u);
    p.has_avx512vl   = p.os_avx512_ok && ((ebx & (1u << 31)) != 0u);
    p.has_avx512vnni = p.os_avx512_ok && ((ecx & (1u << 11)) != 0u);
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

inline constexpr const char* compiled_batch8_isa() noexcept {
#if VESPER_ZT2_HAS_AVX512_VNNI
  return "AVX512_VNNI_4x4";
#elif VESPER_ZT2_HAS_AVX512_BW
  return "AVX512_BW_4x4";
#elif VESPER_ZT2_HAS_AVX2
  return "AVX2_4x2";
#else
  return "Scalar_B8";
#endif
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
  uint32_t    worker_threads    = 4u;
  uint32_t    games_per_thread  = 32u;
  uint32_t    total_batch_games = 128u;
  uint32_t    eval_batch_width  = static_cast<uint32_t>(ArchLimits::BATCH_WIDTH);
  std::size_t tt_total_mib      = 16u;
  std::size_t tt_per_worker_mib = 4u;
  std::size_t jsonl_buf_bytes   = ArchLimits::JSONL_BUF_BYTES;

  static CloudBatchConfig for_host(const HostHwProfile& hw,
                                   std::size_t req_tt_mib = ArchLimits::TT_DEFAULT_TOTAL_MIB,
                                   uint32_t games_per_core = ArchLimits::DEFAULT_GAMES_PER_CORE) noexcept {
    CloudBatchConfig cfg{};
    cfg.worker_threads = std::max<uint32_t>(1u, std::min<uint32_t>(hw.vcpu_available, 16u));
    cfg.games_per_thread = std::max<uint32_t>(1u, games_per_core);
    cfg.total_batch_games = cfg.worker_threads * cfg.games_per_thread;
    cfg.eval_batch_width = static_cast<uint32_t>(ArchLimits::BATCH_WIDTH);
    cfg.jsonl_buf_bytes = ArchLimits::JSONL_BUF_BYTES;
    std::size_t clamped = std::clamp(req_tt_mib, ArchLimits::TT_MIN_MIB, ArchLimits::TT_MAX_TOTAL_MIB);
    std::size_t raw = std::max<std::size_t>(1u, clamped / cfg.worker_threads);
    std::size_t pow2 = 1u;
    while ((pow2 << 1u) <= raw) pow2 <<= 1u;
    cfg.tt_per_worker_mib = pow2;
    cfg.tt_total_mib = pow2 * cfg.worker_threads;
    return cfg;
  }
};

inline std::string format_runner_banner(const HostHwProfile& hw, const CloudBatchConfig& cfg) {
  char buf[512];
  std::snprintf(buf, sizeof(buf),
    "[GH-ZEN-TURBO-V2] vendor=%s tier=%s vcpu=%u L2=%zuKiB L3=%zuMiB simd=%s kernel=%s avx2=%d avx512=%d vnni=%d | batch=%u(%ux%u) b8=%u io=%zuKiB tt=%zuMiB",
    hw.vendor, cpu_tier_name(hw.tier), hw.vcpu_available, hw.l2_bytes / 1024u, hw.l3_ccx_bytes / (1024u * 1024u),
    simd_profile_name(hw.simd_profile), compiled_batch8_isa(),
    hw.has_avx2 ? 1 : 0, hw.has_avx512f ? 1 : 0, hw.has_avx512vnni ? 1 : 0,
    cfg.total_batch_games, cfg.worker_threads, cfg.games_per_thread,
    cfg.eval_batch_width, cfg.jsonl_buf_bytes / 1024u, cfg.tt_total_mib);
  return std::string(buf);
}

// ============================================================================
// 2. Overclock 2: Zen CCX Zero-False-Sharing, Pinning, HugePages, 64KiB JSONL
// ============================================================================
struct alignas(64) ZenThreadStats {
  uint64_t positions = 0ULL, deep_positions = 0ULL, exact_positions = 0ULL;
  uint64_t mcts_nodes = 0ULL, exact_nodes = 0ULL;
  uint64_t p0_wins = 0ULL, p1_wins = 0ULL, draws = 0ULL;
  uint64_t batch8_calls = 0ULL, batch8_items = 0ULL;
  uint64_t jsonl_flushes = 0ULL, jsonl_bytes = 0ULL;
  int32_t  pinned_cpu = -1;
  uint32_t hugepage_advised = 0u;
  uint8_t  pad[24] = {};

  void merge_from(const ZenThreadStats& o) noexcept {
    positions += o.positions; deep_positions += o.deep_positions; exact_positions += o.exact_positions;
    mcts_nodes += o.mcts_nodes; exact_nodes += o.exact_nodes;
    p0_wins += o.p0_wins; p1_wins += o.p1_wins; draws += o.draws;
    batch8_calls += o.batch8_calls; batch8_items += o.batch8_items;
    jsonl_flushes += o.jsonl_flushes; jsonl_bytes += o.jsonl_bytes;
  }
};
static_assert(alignof(ZenThreadStats) == 64u && (sizeof(ZenThreadStats) % 64u) == 0u,
              "ZenThreadStats must be 64B-aligned multiple of cache line size");

struct alignas(64) AlignedAtomicCounter {
  std::atomic<uint64_t> value{0ULL};
  uint8_t pad[64u - sizeof(std::atomic<uint64_t>)] = {};
  VESPER_ZT2_INLINE uint64_t fetch_add(uint64_t n) noexcept { return value.fetch_add(n, std::memory_order_relaxed); }
  VESPER_ZT2_INLINE uint64_t load() const noexcept { return value.load(std::memory_order_relaxed); }
};
static_assert(sizeof(AlignedAtomicCounter) == 64u && alignof(AlignedAtomicCounter) == 64u,
              "AlignedAtomicCounter must occupy one exclusive 64B cache line");

inline int pin_thread_to_zen_core(uint32_t worker_idx) noexcept {
#if defined(__linux__)
  cpu_set_t avail;
  CPU_ZERO(&avail);
  if (sched_getaffinity(0, sizeof(avail), &avail) != 0) return -1;
  int cpus[256], n_cpus = 0;
  for (int c = 0; c < CPU_SETSIZE && n_cpus < 256; ++c) {
    if (CPU_ISSET(c, &avail)) cpus[n_cpus++] = c;
  }
  if (n_cpus <= 0) return -1;
  const int target = cpus[worker_idx % static_cast<uint32_t>(n_cpus)];
  cpu_set_t pin;
  CPU_ZERO(&pin);
  CPU_SET(target, &pin);
  return (pthread_setaffinity_np(pthread_self(), sizeof(pin), &pin) == 0) ? target : -1;
#else
  (void)worker_idx;
  return -1;
#endif
}

inline bool advise_hugepage(void* ptr, std::size_t bytes) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  if (!ptr || bytes < 4096u) return false;
  const long ps = sysconf(_SC_PAGESIZE);
  const std::size_t pg = (ps > 0) ? static_cast<std::size_t>(ps) : 4096u;
  const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(ptr);
  const std::uintptr_t base = a & ~(pg - 1u);
  const std::size_t len = ((a - base) + bytes + pg - 1u) & ~(pg - 1u);
  return (madvise(reinterpret_cast<void*>(base), len, MADV_HUGEPAGE) == 0);
#else
  (void)ptr; (void)bytes;
  return false;
#endif
}

template <typename T>
class HugePageArray {
public:
  HugePageArray() noexcept = default;
  explicit HugePageArray(std::size_t n) { allocate(n); }
  ~HugePageArray() { reset(); }
  HugePageArray(const HugePageArray&) = delete;
  HugePageArray& operator=(const HugePageArray&) = delete;
  HugePageArray(HugePageArray&& o) noexcept : ptr_(o.ptr_), size_(o.size_), hp_(o.hp_) {
    o.ptr_ = nullptr; o.size_ = 0u; o.hp_ = false;
  }
  HugePageArray& operator=(HugePageArray&& o) noexcept {
    if (this != &o) { reset(); ptr_ = o.ptr_; size_ = o.size_; hp_ = o.hp_; o.ptr_ = nullptr; o.size_ = 0u; o.hp_ = false; }
    return *this;
  }

  bool allocate(std::size_t n) noexcept {
    reset();
    if (n == 0u) return true;
    const std::size_t raw = n * sizeof(T);
    const std::size_t align = (raw >= ArchLimits::HUGE_PAGE_2MB)
        ? ArchLimits::HUGE_PAGE_2MB : std::max<std::size_t>(64u, alignof(T));
    const std::size_t alloc_sz = (raw + align - 1u) & ~(align - 1u);
    void* mem = nullptr;
#if defined(__linux__)
    if (posix_memalign(&mem, align, alloc_sz) != 0) mem = nullptr;
#else
    mem = std::aligned_alloc(align, alloc_sz);
#endif
    if (!mem) return false;
    hp_ = advise_hugepage(mem, alloc_sz);
    std::memset(mem, 0, raw);
    ptr_ = static_cast<T*>(mem);
    size_ = n;
    return true;
  }

  void reset() noexcept {
    if (ptr_) { std::free(ptr_); ptr_ = nullptr; size_ = 0u; hp_ = false; }
  }
  VESPER_ZT2_INLINE T* data() noexcept { return ptr_; }
  VESPER_ZT2_INLINE const T* data() const noexcept { return ptr_; }
  VESPER_ZT2_INLINE std::size_t size() const noexcept { return size_; }
  VESPER_ZT2_INLINE bool hugepage_advised() const noexcept { return hp_; }
  VESPER_ZT2_INLINE T& operator[](std::size_t i) noexcept { return ptr_[i]; }
  VESPER_ZT2_INLINE const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }

private:
  T* ptr_ = nullptr;
  std::size_t size_ = 0u;
  bool hp_ = false;
};

class alignas(64) ThreadLocalJsonlWriter {
public:
  static constexpr std::size_t kCapacity = ArchLimits::JSONL_BUF_BYTES;
  ThreadLocalJsonlWriter() noexcept = default;
  explicit ThreadLocalJsonlWriter(std::FILE* fp, std::mutex* mtx = nullptr) noexcept : fp_(fp), mtx_(mtx) {}
  explicit ThreadLocalJsonlWriter(std::string* s, std::mutex* mtx = nullptr) noexcept : str_(s), mtx_(mtx) {}
  ~ThreadLocalJsonlWriter() { flush(); }
  ThreadLocalJsonlWriter(const ThreadLocalJsonlWriter&) = delete;
  ThreadLocalJsonlWriter& operator=(const ThreadLocalJsonlWriter&) = delete;

  void bind_file(std::FILE* fp, std::mutex* mtx = nullptr) noexcept { flush(); fp_ = fp; str_ = nullptr; mtx_ = mtx; }
  void bind_string(std::string* s, std::mutex* mtx = nullptr) noexcept { flush(); fp_ = nullptr; str_ = s; mtx_ = mtx; }

  VESPER_ZT2_INLINE void append(const char* data, std::size_t n) {
    if (n == 0u) return;
    if (len_ + n > kCapacity) {
      flush();
      if (n >= kCapacity) { write_sink(data, n); return; }
    }
    std::memcpy(buf_ + len_, data, n);
    len_ += n;
  }
  VESPER_ZT2_INLINE void append(const std::string& s) { append(s.data(), s.size()); }

  void flush() {
    if (len_ == 0u) return;
    write_sink(buf_, len_);
    len_ = 0u;
  }
  VESPER_ZT2_INLINE std::size_t buffered_bytes() const noexcept { return len_; }
  VESPER_ZT2_INLINE uint64_t flush_count() const noexcept { return flushes_; }
  VESPER_ZT2_INLINE uint64_t total_bytes() const noexcept { return bytes_; }

private:
  void write_sink(const char* data, std::size_t n) {
    if (fp_) {
      if (mtx_) { std::lock_guard<std::mutex> lk(*mtx_); std::fwrite(data, 1u, n, fp_); }
      else { std::fwrite(data, 1u, n, fp_); }
    } else if (str_) {
      if (mtx_) { std::lock_guard<std::mutex> lk(*mtx_); str_->append(data, n); }
      else { str_->append(data, n); }
    }
    ++flushes_;
    bytes_ += static_cast<uint64_t>(n);
  }
  alignas(64) char buf_[kCapacity];
  std::size_t len_ = 0u;
  std::FILE* fp_ = nullptr;
  std::string* str_ = nullptr;
  std::mutex* mtx_ = nullptr;
  uint64_t flushes_ = 0ULL, bytes_ = 0ULL;
};

// ============================================================================
// 3. Overclock 1: 4x4 Vertical AVX-512 VNNI / 4x2 AVX2 Batch-8 INT8 GEMM
//    Consumes W[K/4][M][4] directly. 0-LSB bit-exact across all ISAs.
//    Domain: u8 in [0,127], s8 in [-127,127] => 127*127*2 = 32,258 < 32,767.
// ============================================================================
template <int K, int M>
VESPER_ZT2_INLINE void linear_u8_i8_k4_batch4(
    const uint8_t* VESPER_ZT2_RESTRICT x0, const uint8_t* VESPER_ZT2_RESTRICT x1,
    const uint8_t* VESPER_ZT2_RESTRICT x2, const uint8_t* VESPER_ZT2_RESTRICT x3,
    const int8_t (&w)[K / 4][M][4],
    const int32_t* VESPER_ZT2_RESTRICT b0, const int32_t* VESPER_ZT2_RESTRICT b1,
    const int32_t* VESPER_ZT2_RESTRICT b2, const int32_t* VESPER_ZT2_RESTRICT b3,
    int32_t* VESPER_ZT2_RESTRICT out0, int32_t* VESPER_ZT2_RESTRICT out1,
    int32_t* VESPER_ZT2_RESTRICT out2, int32_t* VESPER_ZT2_RESTRICT out3) noexcept {
  static_assert((K % 4) == 0 && (M % 16) == 0, "K%4==0 and M%16==0 required");

#if VESPER_ZT2_HAS_AVX512_BW
  constexpr int N_VEC = M / 16;
  #if !VESPER_ZT2_HAS_AVX512_VNNI
  const __m512i ones16 = _mm512_set1_epi16(1);
  #endif
  auto mac512 = [&](__m512i a, __m512i xv, __m512i wv) noexcept -> __m512i {
  #if VESPER_ZT2_HAS_AVX512_VNNI
    return _mm512_dpbusd_epi32(a, xv, wv);
  #else
    return _mm512_add_epi32(a, _mm512_madd_epi16(_mm512_maddubs_epi16(xv, wv), ones16));
  #endif
  };
  __m512i a0[N_VEC], a1[N_VEC], a2[N_VEC], a3[N_VEC];
  for (int n = 0; n < N_VEC; ++n) {
    a0[n] = b0 ? _mm512_load_si512(b0 + n * 16) : _mm512_setzero_si512();
    a1[n] = b1 ? _mm512_load_si512(b1 + n * 16) : _mm512_setzero_si512();
    a2[n] = b2 ? _mm512_load_si512(b2 + n * 16) : _mm512_setzero_si512();
    a3[n] = b3 ? _mm512_load_si512(b3 + n * 16) : _mm512_setzero_si512();
  }
  for (int kg = 0; kg < K / 4; ++kg) {
    int32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    std::memcpy(&p0, x0 + kg * 4, 4); std::memcpy(&p1, x1 + kg * 4, 4);
    std::memcpy(&p2, x2 + kg * 4, 4); std::memcpy(&p3, x3 + kg * 4, 4);
    if ((p0 | p1 | p2 | p3) == 0) continue;
    const __m512i v0 = _mm512_set1_epi32(p0), v1 = _mm512_set1_epi32(p1);
    const __m512i v2 = _mm512_set1_epi32(p2), v3 = _mm512_set1_epi32(p3);
    for (int n = 0; n < N_VEC; ++n) {
      const __m512i wv = _mm512_load_si512(&w[kg][n * 16][0]);
      a0[n] = mac512(a0[n], v0, wv); a1[n] = mac512(a1[n], v1, wv);
      a2[n] = mac512(a2[n], v2, wv); a3[n] = mac512(a3[n], v3, wv);
    }
  }
  for (int n = 0; n < N_VEC; ++n) {
    _mm512_store_si512(out0 + n * 16, a0[n]); _mm512_store_si512(out1 + n * 16, a1[n]);
    _mm512_store_si512(out2 + n * 16, a2[n]); _mm512_store_si512(out3 + n * 16, a3[n]);
  }

#elif VESPER_ZT2_HAS_AVX2
  const __m256i ones16 = _mm256_set1_epi16(1);
  auto mac256 = [&](__m256i a, __m256i xv, __m256i wv) noexcept -> __m256i {
    return _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, wv), ones16));
  };
  for (int col = 0; col < M; col += 16) {
    __m256i a0l = b0 ? _mm256_load_si256(reinterpret_cast<const __m256i*>(b0 + col))     : _mm256_setzero_si256();
    __m256i a0h = b0 ? _mm256_load_si256(reinterpret_cast<const __m256i*>(b0 + col + 8)) : _mm256_setzero_si256();
    __m256i a1l = b1 ? _mm256_load_si256(reinterpret_cast<const __m256i*>(b1 + col))     : _mm256_setzero_si256();
    __m256i a1h = b1 ? _mm256_load_si256(reinterpret_cast<const __m256i*>(b1 + col + 8)) : _mm256_setzero_si256();
    __m256i a2l = b2 ? _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + col))     : _mm256_setzero_si256();
    __m256i a2h = b2 ? _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + col + 8)) : _mm256_setzero_si256();
    __m256i a3l = b3 ? _mm256_load_si256(reinterpret_cast<const __m256i*>(b3 + col))     : _mm256_setzero_si256();
    __m256i a3h = b3 ? _mm256_load_si256(reinterpret_cast<const __m256i*>(b3 + col + 8)) : _mm256_setzero_si256();
    for (int kg = 0; kg < K / 4; ++kg) {
      int32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
      std::memcpy(&p0, x0 + kg * 4, 4); std::memcpy(&p1, x1 + kg * 4, 4);
      std::memcpy(&p2, x2 + kg * 4, 4); std::memcpy(&p3, x3 + kg * 4, 4);
      if ((p0 | p1 | p2 | p3) == 0) continue;
      const __m256i wl = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w[kg][col][0]));
      const __m256i wh = _mm256_load_si256(reinterpret_cast<const __m256i*>(&w[kg][col + 8][0]));
      const __m256i v0 = _mm256_set1_epi32(p0); a0l = mac256(a0l, v0, wl); a0h = mac256(a0h, v0, wh);
      const __m256i v1 = _mm256_set1_epi32(p1); a1l = mac256(a1l, v1, wl); a1h = mac256(a1h, v1, wh);
      const __m256i v2 = _mm256_set1_epi32(p2); a2l = mac256(a2l, v2, wl); a2h = mac256(a2h, v2, wh);
      const __m256i v3 = _mm256_set1_epi32(p3); a3l = mac256(a3l, v3, wl); a3h = mac256(a3h, v3, wh);
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(out0 + col), a0l); _mm256_store_si256(reinterpret_cast<__m256i*>(out0 + col + 8), a0h);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out1 + col), a1l); _mm256_store_si256(reinterpret_cast<__m256i*>(out1 + col + 8), a1h);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out2 + col), a2l); _mm256_store_si256(reinterpret_cast<__m256i*>(out2 + col + 8), a2h);
    _mm256_store_si256(reinterpret_cast<__m256i*>(out3 + col), a3l); _mm256_store_si256(reinterpret_cast<__m256i*>(out3 + col + 8), a3h);
  }

#else
  const uint8_t* xs[4] = {x0, x1, x2, x3};
  const int32_t* bs[4] = {b0, b1, b2, b3};
  int32_t* outs[4] = {out0, out1, out2, out3};
  for (int r = 0; r < 4; ++r)
    for (int m = 0; m < M; ++m) outs[r][m] = bs[r] ? bs[r][m] : 0;
  for (int kg = 0; kg < K / 4; ++kg) {
    for (int r = 0; r < 4; ++r) {
      const int32_t v0 = xs[r][kg * 4 + 0], v1 = xs[r][kg * 4 + 1];
      const int32_t v2 = xs[r][kg * 4 + 2], v3 = xs[r][kg * 4 + 3];
      if ((v0 | v1 | v2 | v3) == 0) continue;
      for (int m = 0; m < M; ++m) {
        outs[r][m] += v0 * static_cast<int32_t>(w[kg][m][0]) + v1 * static_cast<int32_t>(w[kg][m][1]) +
                      v2 * static_cast<int32_t>(w[kg][m][2]) + v3 * static_cast<int32_t>(w[kg][m][3]);
      }
    }
  }
#endif
}

template <int K, int M>
VESPER_ZT2_INLINE void linear_u8_i8_k4_batch8(
    const uint8_t* const (&x)[8], const int8_t (&w)[K / 4][M][4],
    const int32_t* const (&b)[8], int32_t* const (&out)[8]) noexcept {
  linear_u8_i8_k4_batch4<K, M>(x[0], x[1], x[2], x[3], w, b[0], b[1], b[2], b[3], out[0], out[1], out[2], out[3]);
  linear_u8_i8_k4_batch4<K, M>(x[4], x[5], x[6], x[7], w, b[4], b[5], b[6], b[7], out[4], out[5], out[6], out[7]);
}

// ============================================================================
// 4. Direct NNUE Batch-8 Bridge & 8-Way Wavefront Queue (Auto-Enabled)
//    100% 0-LSB bit-identical to vesper5::nnue::eval_shared_trunk().
// ============================================================================
#if defined(V5G2_ALWAYS_INLINE)

struct alignas(64) Batch8Workspace {
  static constexpr int kMaxBatch = 8;
  static constexpr int kMaxRows  = 16;
  alignas(64) uint8_t e_buf[kMaxRows][vesper5::nnue::L1_IN_DIM]{};
  alignas(64) int32_t raw_buf[kMaxRows][vesper5::nnue::TRUNK_DIM]{};
  alignas(64) uint8_t act_buf[kMaxRows][vesper5::nnue::TRUNK_DIM]{};
  alignas(64) uint8_t u_tmp[kMaxRows][vesper5::nnue::TRUNK_DIM]{};
  int buckets[kMaxBatch]{};
};
static_assert(alignof(Batch8Workspace) == 64u, "Batch8Workspace must be 64B aligned");

inline void eval_batch8(const vesper5::nnue::State* states,
                        const vesper5::nnue::AccSlot* slots,
                        int count,
                        const vesper5::nnue::UnifiedWeights& w,
                        vesper5::nnue::TrunkOutput* outs,
                        Batch8Workspace& ws) noexcept {
  namespace nn = vesper5::nnue;
  if (count <= 0) return;
  if (count > Batch8Workspace::kMaxBatch) count = Batch8Workspace::kMaxBatch;
  const int active_rows = count * 2;
  const int padded_rows = (active_rows + 3) & ~3;

  for (int i = 0; i < count; ++i) {
    const nn::State& s = states[i];
    const nn::AccSlot& sl = slots[i];
    const int p0 = nn::clamp_cell(s.pos[0]), p1 = nn::clamp_cell(s.pos[1]);
    ws.buckets[i] = nn::phase_bucket(s);
    outs[i].bucket = ws.buckets[i];
    const int r0 = i * 2, r1 = r0 + 1;
    nn::simd::ft_pos_pairwise_128_to_64(sl.acc0, w.hot.sp_hot.w[nn::HOT_PLANE_POS_ME][p0],
                                        w.hot.sp_hot.w[nn::HOT_PLANE_POS_EN][p1], ws.e_buf[r0]);
    nn::extract_symmetric_scalar32(s, 0, ws.act_buf[r0]);
    nn::simd::ft_pos_pairwise_128_to_64(sl.acc1, w.hot.sp_hot.w[nn::HOT_PLANE_POS_ME][p1],
                                        w.hot.sp_hot.w[nn::HOT_PLANE_POS_EN][p0], ws.e_buf[r1]);
    nn::extract_symmetric_scalar32(s, 1, ws.act_buf[r1]);
  }
  for (int r = active_rows; r < padded_rows; ++r) {
    std::memset(ws.e_buf[r], 0, nn::L1_IN_DIM);
    std::memset(ws.act_buf[r], 0, nn::SCALAR_DIM);
  }

  for (int r = 0; r < padded_rows; r += 4) {
    linear_u8_i8_k4_batch4<nn::SCALAR_DIM, nn::SCALAR_DIM>(
        ws.act_buf[r], ws.act_buf[r + 1], ws.act_buf[r + 2], ws.act_buf[r + 3], w.hot.dense.w_sc1,
        w.hot.dense.b_sc1, w.hot.dense.b_sc1, w.hot.dense.b_sc1, w.hot.dense.b_sc1,
        ws.raw_buf[r], ws.raw_buf[r + 1], ws.raw_buf[r + 2], ws.raw_buf[r + 3]);
  }
  for (int r = 0; r < active_rows; ++r)
    nn::simd::screlu_i32_to_u8_vec<nn::SCALAR_DIM, nn::SC1_SHIFT>(ws.raw_buf[r], ws.e_buf[r] + nn::PAIR_DIM);

  for (int r = 0; r < padded_rows; r += 4) {
    linear_u8_i8_k4_batch4<nn::L1_IN_DIM, nn::TRUNK_DIM>(
        ws.e_buf[r], ws.e_buf[r + 1], ws.e_buf[r + 2], ws.e_buf[r + 3], w.hot.dense.w_v1,
        w.hot.dense.b_v1, w.hot.dense.b_v1, w.hot.dense.b_v1, w.hot.dense.b_v1,
        ws.raw_buf[r], ws.raw_buf[r + 1], ws.raw_buf[r + 2], ws.raw_buf[r + 3]);
  }
  for (int i = 0; i < count; ++i) {
    const int r0 = i * 2, r1 = r0 + 1;
    nn::simd::screlu_i32_to_u8_vec<nn::TRUNK_DIM, nn::V1_SHIFT>(ws.raw_buf[r0], ws.act_buf[r0]);
    nn::simd::pavgb_u8_64(outs[i].u0, ws.act_buf[r0], ws.e_buf[r0]);
    std::memcpy(ws.u_tmp[r0], outs[i].u0, nn::TRUNK_DIM);
    nn::simd::screlu_i32_to_u8_vec<nn::TRUNK_DIM, nn::V1_SHIFT>(ws.raw_buf[r1], ws.act_buf[r1]);
    nn::simd::pavgb_u8_64(outs[i].u1, ws.act_buf[r1], ws.e_buf[r1]);
    std::memcpy(ws.u_tmp[r1], outs[i].u1, nn::TRUNK_DIM);
  }
  for (int r = active_rows; r < padded_rows; ++r) std::memset(ws.u_tmp[r], 0, nn::TRUNK_DIM);

  for (int r = 0; r < padded_rows; r += 4) {
    const int b0 = (r + 0 < active_rows) ? ws.buckets[(r + 0) >> 1] : 0;
    const int b1 = (r + 1 < active_rows) ? ws.buckets[(r + 1) >> 1] : 0;
    const int b2 = (r + 2 < active_rows) ? ws.buckets[(r + 2) >> 1] : 0;
    const int b3 = (r + 3 < active_rows) ? ws.buckets[(r + 3) >> 1] : 0;
    linear_u8_i8_k4_batch4<nn::TRUNK_DIM, nn::VAL_H_DIM>(
        ws.u_tmp[r], ws.u_tmp[r + 1], ws.u_tmp[r + 2], ws.u_tmp[r + 3], w.hot.dense.w_vh1,
        w.hot.dense.b_vh1[b0], w.hot.dense.b_vh1[b1], w.hot.dense.b_vh1[b2], w.hot.dense.b_vh1[b3],
        ws.raw_buf[r], ws.raw_buf[r + 1], ws.raw_buf[r + 2], ws.raw_buf[r + 3]);
  }

  for (int i = 0; i < count; ++i) {
    const int r0 = i * 2, r1 = r0 + 1, b = ws.buckets[i];
    nn::simd::screlu_i32_to_u8_vec<nn::VAL_H_DIM, nn::VH1_SHIFT>(ws.raw_buf[r0], ws.act_buf[r0]);
    nn::simd::screlu_i32_to_u8_vec<nn::VAL_H_DIM, nn::VH1_SHIFT>(ws.raw_buf[r1], ws.act_buf[r1]);
    const int32_t vh0 = nn::simd::dot_u8_i8_32(ws.act_buf[r0], w.hot.dense.w_vh2[b]);
    const int32_t vs0 = nn::simd::dot_u8_i8_64(outs[i].u0,     w.hot.dense.w_v2_skip[b]);
    const int32_t c0  = nn::simd::dot_u8_i8_64(outs[i].u0,     w.hot.dense.w_cliff);
    const int32_t vh1 = nn::simd::dot_u8_i8_32(ws.act_buf[r1], w.hot.dense.w_vh2[b]);
    const int32_t vs1 = nn::simd::dot_u8_i8_64(outs[i].u1,     w.hot.dense.w_v2_skip[b]);
    const int32_t c1  = nn::simd::dot_u8_i8_64(outs[i].u1,     w.hot.dense.w_cliff);
    const nn::State& s = states[i];
    const int p0 = nn::clamp_cell(s.pos[0]), p1 = nn::clamp_cell(s.pos[1]);
    const int sp0 = nn::clamp_cell(s.spawn[0]), sp1 = nn::clamp_cell(s.spawn[1]);
    const int32_t psqt_otf =
        (static_cast<int32_t>(w.hot.psqt.w[b][nn::PSQT_POS_ME * nn::NUM_CELLS + p0]) -
         static_cast<int32_t>(w.hot.psqt.w[b][nn::PSQT_POS_ME * nn::NUM_CELLS + p1])) +
        (static_cast<int32_t>(w.hot.psqt.w[b][nn::PSQT_SPAWN_ME * nn::NUM_CELLS + sp0]) -
         static_cast<int32_t>(w.hot.psqt.w[b][nn::PSQT_SPAWN_ME * nn::NUM_CELLS + sp1]));
    outs[i].logit_v    = (vh0 - vh1) + (vs0 - vs1) + 16 * (static_cast<int32_t>(slots[i].psqt_diff[b]) + psqt_otf);
    outs[i].value      = nn::odd_fast_sigmoid(outs[i].logit_v);
    outs[i].logit_c    = c0 + c1 + w.hot.dense.b_cliff;
    outs[i].cliff_prob = nn::odd_fast_sigmoid(outs[i].logit_c);
  }
}

struct alignas(64) WavefrontBatch8Queue {
  static constexpr int kWidth = 8;
  vesper5::nnue::State states[kWidth]{};
  alignas(64) vesper5::nnue::AccSlot slots[kWidth]{};
  uint32_t tags[kWidth]{};
  int count = 0;

  VESPER_ZT2_INLINE void clear() noexcept { count = 0; }
  VESPER_ZT2_INLINE bool empty() const noexcept { return count == 0; }
  VESPER_ZT2_INLINE bool full() const noexcept { return count >= kWidth; }
  VESPER_ZT2_INLINE int  size() const noexcept { return count; }

  VESPER_ZT2_INLINE int push(const vesper5::nnue::State& s, const vesper5::nnue::AccSlot* anc,
                             const vesper5::nnue::UnifiedWeights& w, uint32_t tag = 0u) noexcept {
    if (count >= kWidth) return -1;
    const int idx = count++;
    states[idx] = s; tags[idx] = tag;
    vesper5::nnue::resolve_acc_slot(s, anc, w, slots[idx]);
    return idx;
  }

  VESPER_ZT2_INLINE int flush(const vesper5::nnue::UnifiedWeights& w, vesper5::nnue::TrunkOutput* outs,
                              Batch8Workspace& ws, ZenThreadStats* stats = nullptr) noexcept {
    const int n = count;
    if (n <= 0) return 0;
    eval_batch8(states, slots, n, w, outs, ws);
    if (stats) { ++stats->batch8_calls; stats->batch8_items += static_cast<uint64_t>(n); }
    count = 0;
    return n;
  }
};

#endif // defined(V5G2_ALWAYS_INLINE)

} // namespace vesper::gh_runner
