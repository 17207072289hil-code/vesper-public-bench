#pragma once
// =============================================================================
// M3: Stockfish SCReLU + Pairwise Delta-NNUE Shared Trunk (39,744 B L1d SSOT)
// =============================================================================
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#if defined(VESPER_V5_FORCE_SCALAR) || defined(VESPER_FORCE_SCALAR)
  #define V5G2_ISA_SCALAR 1
#elif defined(VESPER_V5_FORCE_SSE2)
  #define V5G2_ISA_SSE2 1
  #include <emmintrin.h>
#elif defined(VESPER_V5_FORCE_AVX2)
  #define V5G2_ISA_AVX2 1
  #include <immintrin.h>
#elif defined(VESPER_V5_FORCE_AVX512)
  #define V5G2_ISA_AVX512 1
  #include <immintrin.h>
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
  #define V5G2_ISA_AVX512 1
  #include <immintrin.h>
#elif defined(__AVX2__)
  #define V5G2_ISA_AVX2 1
  #include <immintrin.h>
#elif defined(__SSE2__)
  #define V5G2_ISA_SSE2 1
  #include <emmintrin.h>
#else
  #define V5G2_ISA_SCALAR 1
#endif

#if defined(V5G2_ISA_AVX512) && defined(__AVX512VNNI__)
  #define V5G2_HAS_VNNI 1
#else
  #define V5G2_HAS_VNNI 0
#endif

#if defined(V5G2_ISA_AVX512) && defined(__AVX512FP16__) && \
    (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12))
  #define V5G2_HAS_FP16 1
#else
  #define V5G2_HAS_FP16 0
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define V5G2_ALWAYS_INLINE __attribute__((always_inline)) inline
  #define V5G2_RESTRICT      __restrict__
#else
  #define V5G2_ALWAYS_INLINE inline
  #define V5G2_RESTRICT
#endif

// =============================================================================
// 1.5 Global Game State (Host ABI Compatible — Natural Alignment ONLY, BL-16/17)
// =============================================================================
namespace vesper5::nnue {

// =============================================================================
// 2. Architecture Constants, L1d Budget Anchors & Board Geometry
// =============================================================================
constexpr int GRID_N       = 7;
constexpr int NUM_CELLS    = 49;
constexpr int MAX_TURNS    = 60;
constexpr int NUM_ACTIONS  = 11;

// Hardware cache anchors (Intel Xeon 6985P-C Granite Rapids-AP)
constexpr std::size_t CACHELINE_BYTES     = 64u;
constexpr std::size_t L1D_CAPACITY_BYTES  = 48u * 1024u;       // 48 KiB / 12-way
constexpr std::size_t L1D_SWEET_MIN_BYTES = 44u * 1024u;       // 44 KiB floor
constexpr std::size_t L1D_SWEET_MAX_BYTES = 46u * 1024u;       // 46 KiB ceiling
constexpr std::size_t L2_CAPACITY_BYTES   = 2u * 1024u * 1024u;// 2 MiB / 16-way

// V5.0-Gen2 Scaled Topology (1.8x-2.0x expressivity vs V5.0-alpha)
constexpr int FT_DIM       = 128;  // 2.0x vs alpha(64): int16[128] = 256 B (4 ZMM)
constexpr int PAIR_DIM     = 64;   // 2.0x vs alpha(32): FT_DIM / 2 Pairwise output
constexpr int SCALAR_DIM   = 32;   // 32D symmetric scalar + wavefront features
constexpr int L1_IN_DIM    = PAIR_DIM + SCALAR_DIM; // 96 (1.5x vs alpha(64))
constexpr int TRUNK_DIM    = 64;   // Shared Siamese trunk u0, u1 in u8^64 (8x8 D4 fibers)
constexpr int VAL_H_DIM    = 32;   // 2-layer Value bottleneck <= 32 (<= 2 ZMM, anti-WideHead)
constexpr int NUM_BUCKETS  = 8;    // 8 static phase buckets (1.33x vs alpha(6), 0 extra FLOPs)
constexpr int ACT_FEAT_DIM = 24;   // D4-equivariant local action features
constexpr int POL_CTX_DIM  = 8;    // 8 D4 fibers (64 = 8 fibers x 8 D4 slots)
constexpr int POL_FILM_DIM = 16;   // INT8 SetPool-FiLM16 bottleneck

// Spatial plane indices:
//   Hot L1d planes (0..3, >95% of incremental updates):
//     0: own_me, 1: own_en, 2: pos_me (on-the-fly), 3: pos_en (on-the-fly)
//   Cold L2 planes (4..7, sparse traps & items):
//     0: trap_me, 1: trap_en, 2: orb (neutral), 3: ovl (neutral)
constexpr int HOT_PLANE_OWN_ME   = 0;
constexpr int HOT_PLANE_OWN_EN   = 1;
constexpr int HOT_PLANE_POS_ME   = 2;
constexpr int HOT_PLANE_POS_EN   = 3;

constexpr int COLD_PLANE_TRAP_ME = 0;
constexpr int COLD_PLANE_TRAP_EN = 1;
constexpr int COLD_PLANE_ORB     = 2;
constexpr int COLD_PLANE_OVL     = 3;

// PSQT plane offsets inside psqt.w[NUM_BUCKETS][196] (4 planes x 49 cells)
constexpr int PSQT_OWN_ME   = 0;
constexpr int PSQT_POS_ME   = 1; // on-the-fly
constexpr int PSQT_TRAP_ME  = 2;
constexpr int PSQT_SPAWN_ME = 3; // on-the-fly

// Search stack & D1 anchor pool sizes
constexpr int PREFIX_STACK_DEPTH = 20;  // 20 x 640 B = 12.50 KiB
constexpr int D1_ANCHOR_SLOTS    = 101; // 0..99 D1 children, 100 = Root (63.125 KiB L2)

// Bitboard masks (7x7)
constexpr uint64_t BOARD_MASK = (1ULL << NUM_CELLS) - 1ULL;
constexpr uint64_t NOT_COL0   = 0x0001fbf7efdfbf7eULL & BOARD_MASK;
constexpr uint64_t NOT_COL6   = 0x0000fdfbf7efdfbfULL & BOARD_MASK;
constexpr uint64_t NOT_COL01  = 0x0001f3e7cf9f3e7cULL & BOARD_MASK;
constexpr uint64_t NOT_COL56  = 0x00007cf9f3e7cf9fULL & BOARD_MASK;
constexpr uint64_t CENTER3x3  = (0x7ULL << 16) | (0x7ULL << 23) | (0x7ULL << 30);

// Action IDs
constexpr int ACT_MOVE_U = 0;
constexpr int ACT_MOVE_D = 1;
constexpr int ACT_MOVE_L = 2;
constexpr int ACT_MOVE_R = 3;
constexpr int ACT_DASH_U = 4;
constexpr int ACT_DASH_D = 5;
constexpr int ACT_DASH_L = 6;
constexpr int ACT_DASH_R = 7;
constexpr int ACT_TRAP   = 8;
constexpr int ACT_SHIELD = 9;
constexpr int ACT_STUN   = 10;

// Quantization constants (Stockfish power-of-2 shift alignment)
constexpr int16_t QA_MAX        = 127;
constexpr int     PAIR_SHIFT    = 7;    // (127 * 127) >> 7 == 126
constexpr int     SC1_SHIFT     = 6;    // W_SC1 dequant shift before SCReLU
constexpr int     V1_SHIFT      = 6;    // W_V1 dequant shift before SCReLU
constexpr int     VH1_SHIFT     = 6;    // W_VH1 dequant shift before SCReLU
constexpr int     P_ACT_SHIFT   = 6;    // Policy action hidden shift
constexpr float   VAL_LOGIT_INV = 1.0f / 8192.0f;

static_assert((FT_DIM % 64) == 0, "FT_DIM must be a multiple of 64");
static_assert(PAIR_DIM == FT_DIM / 2, "PAIR_DIM must equal FT_DIM / 2");
static_assert((L1_IN_DIM % 4) == 0, "L1_IN_DIM must be VNNI K4 divisible");
static_assert((TRUNK_DIM % 32) == 0, "TRUNK_DIM must be multiple of 32");
static_assert(VAL_H_DIM <= 32 && (VAL_H_DIM % 16) == 0,
              "Iron Law: VAL_H_DIM must stay <= 32 (<= 2 ZMM accumulators, anti-WideHead-128)");

constexpr const char* active_isa_name() noexcept {
#if defined(V5G2_ISA_AVX512)
  #if V5G2_HAS_VNNI && V5G2_HAS_FP16
    return "AVX-512-VNNI-FP16";
  #elif V5G2_HAS_VNNI
    return "AVX-512-VNNI";
  #elif V5G2_HAS_FP16
    return "AVX-512-FP16";
  #else
    return "AVX-512-BW";
  #endif
#elif defined(V5G2_ISA_AVX2)
    return "AVX2";
#elif defined(V5G2_ISA_SSE2)
    return "SSE2";
#else
    return "Scalar";
#endif
}

// =============================================================================
// 3. Bitboard & Scalar Math Primitives (UBSan-Safe, Strict SymErr == 0)
// =============================================================================
V5G2_ALWAYS_INLINE int fast_popcnt(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<int>((x * 0x0101010101010101ULL) >> 56);
#endif
}

V5G2_ALWAYS_INLINE int fast_ctz64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int n = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; }
    return n;
#endif
}

V5G2_ALWAYS_INLINE uint64_t expand1(uint64_t b) noexcept {
    return (b >> 7) | ((b << 7) & BOARD_MASK) |
           ((b & NOT_COL0) >> 1) | ((b & NOT_COL6) << 1);
}

V5G2_ALWAYS_INLINE int clamp_cell(int c) noexcept {
    return (c < 0) ? 0 : ((c >= NUM_CELLS) ? (NUM_CELLS - 1) : c);
}

V5G2_ALWAYS_INLINE uint8_t clamp_u8_127(int32_t v) noexcept {
    if (v <= 0)   return 0;
    if (v >= 127) return 127;
    return static_cast<uint8_t>(v);
}

// Stockfish SCReLU: clamp(v >> shift, 0, 127)^2 >> 7  in [0, 126]
V5G2_ALWAYS_INLINE uint8_t screlu_i32_to_u8(int32_t v, int shift) noexcept {
    int32_t c = v >> shift;
    if (c <= 0)   return 0;
    if (c >= 127) return 126;
    return static_cast<uint8_t>((c * c) >> 7);
}

// Stockfish Pairwise Multiplication: clamp(a,0,127) * clamp(b,0,127) >> 7
V5G2_ALWAYS_INLINE uint8_t pairwise_i16_to_u8(int16_t a, int16_t b) noexcept {
    int32_t ca = (a <= 0) ? 0 : ((a >= 127) ? 127 : static_cast<int32_t>(a));
    int32_t cb = (b <= 0) ? 0 : ((b >= 127) ? 127 : static_cast<int32_t>(b));
    return static_cast<uint8_t>((ca * cb) >> PAIR_SHIFT);
}

V5G2_ALWAYS_INLINE float fast_rcp_f32(float x) noexcept {
#if defined(V5G2_ISA_AVX512)
    __m128 vx = _mm_set_ss(x);
    __m128 r  = _mm_rcp14_ss(_mm_setzero_ps(), vx);
    __m128 t  = _mm_sub_ss(_mm_set_ss(2.0f), _mm_mul_ss(vx, r));
    r = _mm_mul_ss(r, t);
    return _mm_cvtss_f32(r);
#else
    return 1.0f / x;
#endif
}

V5G2_ALWAYS_INLINE float fast_expf(float x) noexcept {
    if (x < -16.0f) return 0.0f;
    if (x >  16.0f) return 8886110.0f;
    uint32_t bits = static_cast<uint32_t>(12102203.0 * static_cast<double>(x) + 1064986823.0);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

V5G2_ALWAYS_INLINE float fast_sigmoid_pos(float pos_x) noexcept {
    if (pos_x >= 16.0f) return 1.0f;
    return fast_rcp_f32(1.0f + fast_expf(-pos_x));
}

// Strict odd-symmetric sigmoid: V(S) + V(swap(S)) == 1.0f bit-exact (0-ULP)
V5G2_ALWAYS_INLINE float odd_fast_sigmoid(int32_t logit) noexcept {
    if (logit == 0) return 0.5f;
    const uint32_t mag = (logit > 0) ? static_cast<uint32_t>(logit)
                                     : (0u - static_cast<uint32_t>(logit));
    const float p = fast_sigmoid_pos(static_cast<float>(mag) * VAL_LOGIT_INV);
    return (logit > 0) ? p : (1.0f - p);
}

// =============================================================================
// 4. Game State Alias (Host ::State, Natural 8B Alignment — BL-16/17 Compliant)
// =============================================================================
using State = ::State;
static_assert(sizeof(State) == 64 && alignof(State) <= 8,
              "State must be 64 B with natural alignment (BL-16/17: never alignas(64))");

V5G2_ALWAYS_INLINE State swap_state(const State& s) noexcept {
    State r = s;
    r.own[0]     = s.own[1];     r.own[1]     = s.own[0];
    r.trap[0]    = s.trap[1];    r.trap[1]    = s.trap[0];
    r.energy[0]  = s.energy[1];  r.energy[1]  = s.energy[0];
    r.pos[0]     = s.pos[1];     r.pos[1]     = s.pos[0];
    r.spawn[0]   = s.spawn[1];   r.spawn[1]   = s.spawn[0];
    r.stunned[0] = s.stunned[1]; r.stunned[1] = s.stunned[0];
    return r;
}

// Symmetric 8-bucket phase selector: b(swap(S)) == b(S)
V5G2_ALWAYS_INLINE int phase_bucket(const State& s) noexcept {
    int t = static_cast<int>(s.turn);
    if (t < 0) t = 0;
    if (t >= MAX_TURNS) t = MAX_TURNS - 1;
    int b = (t * NUM_BUCKETS) / MAX_TURNS;
    return (b >= NUM_BUCKETS) ? (NUM_BUCKETS - 1) : b;
}

// =============================================================================
// 5. AccSlot (640 B = 10 CL), Lazy Prefix Stack & D1 Anchor Pool
// =============================================================================
struct alignas(64) AccSlot {
    int16_t  acc0[FT_DIM];             // 256 B (4 CL): Player 0 perspective
    int16_t  acc1[FT_DIM];             // 256 B (4 CL): Player 1 perspective
    uint64_t own[2];                   //  16 B: Ancestor snapshot for Lazy-XOR
    uint64_t trap[2];                  //  16 B
    uint64_t orb_mask;                 //   8 B
    uint64_t ovl_mask;                 //   8 B
    int16_t  psqt_diff[NUM_BUCKETS];   //  16 B: Strict antisymmetric psqt0 - psqt1
    int32_t  nid;                      //   4 B: Tree node ID (-1 = invalid)
    uint8_t  pad[60];                  //  60 B: Exact 64B cache-line padding
};
static_assert(sizeof(AccSlot) == 640 && alignof(AccSlot) == 64,
              "AccSlot must be 640 B (10 cache lines, 64B aligned)");

struct alignas(64) LazyPrefixStack {
    AccSlot slots[PREFIX_STACK_DEPTH];

    V5G2_ALWAYS_INLINE void reset_turn() noexcept {
        for (int d = 0; d < PREFIX_STACK_DEPTH; ++d) {
            slots[d].nid = -1;
        }
    }

    V5G2_ALWAYS_INLINE const AccSlot* probe(int depth, int32_t nid) const noexcept {
        if (depth >= 0 && depth < PREFIX_STACK_DEPTH && slots[depth].nid == nid) {
            return &slots[depth];
        }
        return nullptr;
    }

    V5G2_ALWAYS_INLINE void commit(int depth, int32_t nid, const AccSlot& src) noexcept {
        if (depth >= 0 && depth < PREFIX_STACK_DEPTH) {
            slots[depth] = src;
            slots[depth].nid = nid;
        }
    }
};
static_assert(sizeof(LazyPrefixStack) == 12800 && alignof(LazyPrefixStack) == 64,
              "LazyPrefixStack == 12.50 KiB");

struct alignas(64) D1AnchorPool {
    AccSlot slots[D1_ANCHOR_SLOTS];

    V5G2_ALWAYS_INLINE void reset_turn() noexcept {
        for (int i = 0; i < D1_ANCHOR_SLOTS; ++i) {
            slots[i].nid = -1;
        }
    }

    V5G2_ALWAYS_INLINE AccSlot& root_slot() noexcept { return slots[100]; }
    V5G2_ALWAYS_INLINE const AccSlot& root_slot() const noexcept { return slots[100]; }

    V5G2_ALWAYS_INLINE AccSlot* d1_slot(int idx) noexcept {
        return (idx >= 0 && idx < 100) ? &slots[idx] : nullptr;
    }
    V5G2_ALWAYS_INLINE const AccSlot* d1_slot(int idx) const noexcept {
        return (idx >= 0 && idx < 100) ? &slots[idx] : nullptr;
    }
};
static_assert(sizeof(D1AnchorPool) == 64640 && alignof(D1AnchorPool) == 64,
              "D1AnchorPool == 63.125 KiB");

// =============================================================================
// 6. L1d-Locked Core Weights: 46,208 B (45.125 KiB in 44-46 KiB Sweet Spot!)
// =============================================================================
// All dense matrices use VNNI K4-packed layout W[K/4][M][4]:
//   - Zero horizontal reductions on AVX-512 VNNI, AVX-512 BW, and AVX2
//   - Single weight layout shared across all 4 ISAs (0-LSB bit-exact)
//   - Weights clipped to [-127, 127]: maddubs_epi16 never saturates
struct alignas(64) HotDenseL1 {
    // 1) Spatial bias (128D) + 32D scalar/wavefront encoder (1,408 B = 22 CL)
    alignas(64) int16_t b_sp[FT_DIM];                              //   256 B
    alignas(64) int8_t  w_sc1[SCALAR_DIM / 4][SCALAR_DIM][4];      // 1,024 B
    alignas(64) int32_t b_sc1[SCALAR_DIM];                         //   128 B

    // 2) Shared Siamese Trunk: 96 (Pairwise 64 + Scalar 32) -> 64 (6,400 B = 100 CL)
    alignas(64) int8_t  w_v1[L1_IN_DIM / 4][TRUNK_DIM][4];         // 6,144 B
    alignas(64) int32_t b_v1[TRUNK_DIM];                           //   256 B

    // 3) 2-Layer Phase-Bucketed Nonlinear Value Head (64 -> 32 -> 1) + Direct Skip
    //    + Even-Symmetric Cliff Risk Head (3,968 B = 62 CL, VAL_H_DIM = 32 <= 2 ZMM)
    alignas(64) int8_t  w_vh1[TRUNK_DIM / 4][VAL_H_DIM][4];        // 2,048 B
    alignas(64) int32_t b_vh1[NUM_BUCKETS][VAL_H_DIM];             // 1,024 B
    alignas(64) int8_t  w_vh2[NUM_BUCKETS][VAL_H_DIM];             //   256 B
    alignas(64) int8_t  w_v2_skip[NUM_BUCKETS][TRUNK_DIM];         //   512 B
    alignas(64) int8_t  w_cliff[TRUNK_DIM];                        //    64 B
    alignas(64) int32_t b_cliff;                                   //     4 B
    uint8_t             pad_val[60];                               //    60 B

    // 4) Shared-Trunk D4 Directional Coset + INT8 SetPool-FiLM16 Policy Head (6,144 B = 96 CL)
    alignas(64) int8_t  w_p_ctx_inv[POL_CTX_DIM / 4][TRUNK_DIM][4]; //   512 B
    alignas(64) int8_t  w_p_ctx_dir[POL_CTX_DIM / 4][TRUNK_DIM][4]; //   512 B
    alignas(64) int8_t  w_p_act[ACT_FEAT_DIM / 4][TRUNK_DIM][4];    // 1,536 B
    alignas(64) int32_t b_p_act[TRUNK_DIM];                         //   256 B
    alignas(64) int8_t  w_p_mean[TRUNK_DIM / 4][POL_FILM_DIM][4];   // 1,024 B
    alignas(64) int8_t  w_p_max[TRUNK_DIM / 4][POL_FILM_DIM][4];    // 1,024 B
    alignas(64) int8_t  w_p_film_g[POL_FILM_DIM / 4][TRUNK_DIM][4]; // 1,024 B
    alignas(64) int8_t  w_p_out[TRUNK_DIM];                         //    64 B
    alignas(64) int32_t b_p_mean[POL_FILM_DIM];                     //    64 B
    alignas(64) int32_t b_p_max[POL_FILM_DIM];                      //    64 B
    alignas(64) float   pol_logit_scale;                            //     4 B
    uint8_t             pad_pol[60];                                //    60 B
};
static_assert(sizeof(HotDenseL1) == 17920 && alignof(HotDenseL1) == 64,
              "HotDenseL1 must be 17,920 B (17.50 KiB = 280 CL, 64B aligned)");

// Hot Spatial Planes: own_me, own_en, pos_me, pos_en (4 x 49 x 128 = 25,088 B = 24.50 KiB)
struct alignas(64) HotSpatialL1 {
    alignas(64) int8_t w[4][NUM_CELLS][FT_DIM]; // 25,088 B (392 CL, 2 CL/cell)
};
static_assert(sizeof(HotSpatialL1) == 25088 && alignof(HotSpatialL1) == 64,
              "HotSpatialL1 must be 25,088 B (24.50 KiB = 392 CL)");

// PSQT Table: 8 phase buckets x 4 role planes x 49 cells (3,136 B = 49 CL exact)
struct alignas(64) PsqtTable {
    alignas(64) int16_t w[NUM_BUCKETS][4 * NUM_CELLS]; // 3,136 B (49 CL, 0 pad)
};
static_assert(sizeof(PsqtTable) == 3136 && alignof(PsqtTable) == 64,
              "PsqtTable must be 3,136 B (3.0625 KiB = 49 CL)");

// Hottest Core L1d-Resident Block:
//   HotDenseL1 (17,920 B) + odd-CL stagger (64 B) + HotSpatialL1 (25,088 B) + PsqtTable (3,136 B)
//   = 46,208 B (45.125 KiB) -> Dead-center in 44-46 KiB L1d sweet spot!
struct alignas(64) HotCoreWeightsL1 {
    HotDenseL1            dense;          // 17,920 B (offset      0)
    alignas(64) uint8_t   stagger_cl[64]; //     64 B (odd-CL stagger vs 4 KiB L1d aliasing)
    HotSpatialL1          sp_hot;         // 25,088 B (offset 17,984 = 281 CL)
    PsqtTable             psqt;           //  3,136 B (offset 43,072 = 673 CL)
};
static_assert(sizeof(HotCoreWeightsL1) == 46208 && alignof(HotCoreWeightsL1) == 64,
              "HotCoreWeightsL1 must be 46,208 B (45.125 KiB = 722 CL)");
static_assert(sizeof(HotCoreWeightsL1) >= L1D_SWEET_MIN_BYTES &&
              sizeof(HotCoreWeightsL1) <= L1D_SWEET_MAX_BYTES,
              "HotCoreWeightsL1 MUST sit tightly in 44-46 KiB L1d sweet spot!");
static_assert(sizeof(HotCoreWeightsL1) + 2u * sizeof(AccSlot) <= L1D_CAPACITY_BYTES,
              "HotCoreWeightsL1 + 2 active AccSlots must strictly fit inside 48 KiB L1d!");

// Cold Spatial Planes: trap_me, trap_en, orb, ovl (isolated in 2 MiB L2)
struct alignas(64) ColdSpatialL2 {
    alignas(64) int8_t w[4][NUM_CELLS][FT_DIM]; // 25,088 B (392 CL)
};
static_assert(sizeof(ColdSpatialL2) == 25088 && alignof(ColdSpatialL2) == 64,
              "ColdSpatialL2 must be 25,088 B (24.50 KiB = 392 CL)");

// Complete Unified Weights: 71,296 B (69.625 KiB, 3.4% of 2 MiB L2)
struct alignas(64) UnifiedWeights {
    HotCoreWeightsL1 hot;     // 46,208 B (45.125 KiB, L1d-locked)
    ColdSpatialL2    sp_cold; // 25,088 B (24.500 KiB, L2-resident)
};
static_assert(sizeof(UnifiedWeights) == 71296 && alignof(UnifiedWeights) == 64,
              "UnifiedWeights must be 71,296 B (69.625 KiB = 1,114 CL)");
static_assert(sizeof(UnifiedWeights) + sizeof(LazyPrefixStack) + sizeof(D1AnchorPool) <= (256u * 1024u),
              "Total weights + prefix stack + D1 pool must stay well inside 2 MiB L2");

// =============================================================================
// 7. 4-ISA SIMD Microkernels (AVX-512 -> AVX2 -> SSE2 -> Scalar)
//    All kernels produce 100% 0-LSB bit-identical integer results.
// =============================================================================

} // namespace vesper5::nnue
