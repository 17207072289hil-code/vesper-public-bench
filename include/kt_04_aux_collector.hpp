#pragma once
#ifndef VESPER_KT_04_AUX_COLLECTOR_HPP
#define VESPER_KT_04_AUX_COLLECTOR_HPP 1
// =============================================================================
// kt_04_aux_collector.hpp
// Stage-2 Zero-Tax Auxiliary Target Backfiller (<16 KB, Zero Deps)
//
// Backfills along every complete game trajectory:
//   - final_own0 / final_own1 (49-bit disjoint terminal territory bitboards)
//   - terr_49_cls[49] (0=Neutral, 1=P0, 2=P1) & terr_49_q8[49] (Q8 soft prob)
//   - terr_diff_3t[3] (future +1, +2, +3 turn territory delta)
//   - energy_diff_3t[3] (future +1, +2, +3 turn energy delta)
//   - v_short_3 (lambda=0.67) & v_short_8 (lambda=0.875) discounted value
//   - canon16 (exact 64-bit canonical hash under 16-element D4 x Z2 group)
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace vesper_cloud_teacher {

struct RawStepTrace {
    State    st{};
    float    value_p0       = 0.5f;   // [0, 1]
    float    value_signed   = 0.0f;   // [-1, 1]
    float    wdl[3]         = {0.0f, 1.0f, 0.0f};
    float    score_diff     = 0.0f;
    float    cliff          = 0.0f;
    float    nash_gap       = 0.0f;
    uint32_t nodes_done     = 0u;
    uint32_t z2_ulp_err     = 0u;
    uint8_t  is_exact_eg    = 0u;
    int      chosen_a0      = ACT_WAIT;
    int      chosen_a1      = ACT_WAIT;
    std::array<float, NUM_ACTIONS>  p0{};
    std::array<float, NUM_ACTIONS>  p1{};
    std::array<float, kPolicy24Dim> policy_24d{};
    std::array<float, 22>           soft_policy_t4{};
    std::array<uint8_t, NUM_CELLS>  terr_49_pred{};
};

struct EnrichedTeacherSample {
    uint64_t game_id        = 0ULL;
    uint64_t pair_id        = 0ULL;
    uint64_t canon16        = 0ULL;
    int      swap_flag      = 0;
    State    st{};
    uint64_t final_own0     = 0ULL;
    uint64_t final_own1     = 0ULL;
    float    value_signed   = 0.0f;   // [-1, 1]
    float    y_distill      = 0.5f;   // [0, 1]
    float    y_q            = 0.5f;   // [0, 1]
    float    outcome_signed = 0.0f;   // -1, 0, +1
    float    wdl[3]         = {0.0f, 1.0f, 0.0f};
    float    score_diff     = 0.0f;
    float    score_norm     = 0.0f;   // [-1, 1]
    float    cliff          = 0.0f;
    float    nash_gap       = 0.0f;
    float    v_short_3      = 0.0f;   // [-1, 1] lambda=0.67
    float    v_short_8      = 0.0f;   // [-1, 1] lambda=0.875
    int16_t  terr_diff_3t[kFutureHorizon]{};
    int16_t  energy_diff_3t[kFutureHorizon]{};
    uint32_t nodes_done     = 0u;
    uint32_t z2_ulp_err     = 0u;
    uint8_t  is_exact_eg    = 0u;
    int      exact_rem      = 0;
    std::array<float, NUM_ACTIONS>  p0{};
    std::array<float, NUM_ACTIONS>  p1{};
    std::array<float, kPolicy24Dim> policy_24d{};
    std::array<float, 22>           soft_policy_t4{};
    std::array<uint8_t, NUM_CELLS>  terr_49_cls{};  // Final 49-cell ownership (0/1/2)
    std::array<uint8_t, NUM_CELLS>  terr_49_q8{};   // Packed Q8 soft ownership [0..255]
};

// =============================================================================
// 1. Exact D4 x Z2 (16-Element Symmetry Group) Canonical 64-bit Hash
// =============================================================================
inline uint64_t compute_canon16_hash(const State& s) noexcept {
    auto state_key = [](const State& x) noexcept {
        return std::make_tuple(
            x.turn, x.pos[0], x.pos[1], x.energy[0], x.energy[1],
            x.stunned[0], x.stunned[1],
            x.own[0] & BOARD_MASK, x.own[1] & BOARD_MASK,
            x.trap[0] & BOARD_MASK, x.trap[1] & BOARD_MASK,
            x.orb_mask & BOARD_MASK, x.ovl_mask & BOARD_MASK);
    };

    State best = s;
    auto best_k = state_key(best);

    const State views[2] = {s, flip_perspective(s)};
    for (int z = 0; z < 2; ++z) {
        for (int sym = 0; sym < 8; ++sym) {
            if (z == 0 && sym == 0) continue;
            const State cand = kt_d4_xst(views[z], sym);
            const auto ck = state_key(cand);
            if (ck < best_k) {
                best_k = ck;
                best = cand;
            }
        }
    }

    auto mix64 = [](uint64_t x) noexcept -> uint64_t {
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        x *= 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };

    uint64_t h = mix64((best.own[0] & BOARD_MASK) ^ 0x9E3779B97F4A7C15ULL);
    h ^= mix64((best.own[1] & BOARD_MASK) + 0xBF58476D1CE4E5B9ULL);
    h ^= mix64(((best.trap[0] & BOARD_MASK) << 1) ^ (best.trap[1] & BOARD_MASK));
    h ^= mix64(((best.orb_mask & BOARD_MASK) << 3) ^ (best.ovl_mask & BOARD_MASK));
    const uint64_t meta = (static_cast<uint64_t>(static_cast<uint16_t>(best.energy[0])) << 0) |
                          (static_cast<uint64_t>(static_cast<uint16_t>(best.energy[1])) << 16) |
                          (static_cast<uint64_t>(static_cast<uint8_t>(best.pos[0])) << 32) |
                          (static_cast<uint64_t>(static_cast<uint8_t>(best.pos[1])) << 40) |
                          (static_cast<uint64_t>(best.stunned[0] & 1u) << 48) |
                          (static_cast<uint64_t>(best.stunned[1] & 1u) << 49) |
                          (static_cast<uint64_t>(static_cast<uint8_t>(best.turn)) << 52);
    h ^= mix64(meta);
    return h;
}

// =============================================================================
// 2. Trajectory Backfiller (Final Ownership, +1..+3 Deltas, TD(lambda) Short-V)
// =============================================================================
inline void backfill_game_auxiliary_targets(uint64_t game_id,
                                            uint64_t pair_id,
                                            int swap_flag,
                                            const std::vector<RawStepTrace>& trace,
                                            const State& terminal_state,
                                            std::vector<EnrichedTeacherSample>& out_samples) {
    out_samples.clear();
    if (trace.empty()) return;
    out_samples.reserve(trace.size());

    const uint64_t fin_own0 = terminal_state.own[0] & BOARD_MASK;
    const uint64_t fin_own1 = (terminal_state.own[1] & BOARD_MASK) & ~fin_own0; // Guaranteed disjoint
    const float z01 = terminal_value_p0(terminal_state);
    const float outcome_signed = (z01 > 0.75f) ? 1.0f : ((z01 < 0.25f) ? -1.0f : 0.0f);

    const std::size_t T = trace.size();
    std::vector<int> td_seq(T + 1u, 0);
    std::vector<int> ed_seq(T + 1u, 0);
    std::vector<float> v_seq(T + 1u, outcome_signed);

    for (std::size_t t = 0; t < T; ++t) {
        const State& s = trace[t].st;
        td_seq[t] = fast_popcnt(s.own[0] & BOARD_MASK) - fast_popcnt(s.own[1] & BOARD_MASK);
        ed_seq[t] = static_cast<int>(s.energy[0]) - static_cast<int>(s.energy[1]);
        v_seq[t]  = trace[t].value_signed;
    }
    td_seq[T] = fast_popcnt(fin_own0) - fast_popcnt(fin_own1);
    ed_seq[T] = static_cast<int>(terminal_state.energy[0]) - static_cast<int>(terminal_state.energy[1]);
    v_seq[T]  = outcome_signed;

    // Precompute TD(lambda) short-horizon value targets (lambda=0.67 and lambda=0.875)
    std::vector<float> v_s3(T + 1u, outcome_signed);
    std::vector<float> v_s8(T + 1u, outcome_signed);
    constexpr float kLam3 = 0.67f;
    constexpr float kLam8 = 0.875f;
    for (std::size_t idx = T; idx > 0; --idx) {
        const std::size_t t = idx - 1u;
        v_s3[t] = (1.0f - kLam3) * v_seq[t + 1u] + kLam3 * v_s3[t + 1u];
        v_s8[t] = (1.0f - kLam8) * v_seq[t + 1u] + kLam8 * v_s8[t + 1u];
    }

    for (std::size_t t = 0; t < T; ++t) {
        const RawStepTrace& tr = trace[t];
        EnrichedTeacherSample smp{};
        smp.game_id = game_id;
        smp.pair_id = pair_id;
        smp.swap_flag = swap_flag;
        smp.st = tr.st;
        smp.st.own[0] &= BOARD_MASK;
        smp.st.own[1] = (smp.st.own[1] & BOARD_MASK) & ~smp.st.own[0];
        smp.st.trap[0] &= BOARD_MASK;
        smp.st.trap[1] &= BOARD_MASK;
        smp.st.orb_mask &= BOARD_MASK;
        smp.st.ovl_mask &= BOARD_MASK;

        smp.canon16 = compute_canon16_hash(smp.st);
        smp.final_own0 = fin_own0;
        smp.final_own1 = fin_own1;

        smp.value_signed = std::clamp(tr.value_signed, -1.0f, 1.0f);
        smp.y_distill = std::clamp(0.5f * (smp.value_signed + 1.0f), 0.0f, 1.0f);
        smp.y_q = std::clamp(tr.value_p0, 0.0f, 1.0f);
        smp.outcome_signed = outcome_signed;
        smp.wdl[0] = tr.wdl[0];
        smp.wdl[1] = tr.wdl[1];
        smp.wdl[2] = tr.wdl[2];
        smp.score_diff = tr.score_diff;
        smp.score_norm = std::clamp(tr.score_diff / 49.0f, -1.0f, 1.0f);
        smp.cliff = std::clamp(tr.cliff, 0.0f, 1.0f);
        smp.nash_gap = std::max(0.0f, tr.nash_gap);
        smp.v_short_3 = std::clamp(v_s3[t], -1.0f, 1.0f);
        smp.v_short_8 = std::clamp(v_s8[t], -1.0f, 1.0f);

        for (int k = 0; k < kFutureHorizon; ++k) {
            const std::size_t fut = std::min(T, t + static_cast<std::size_t>(k + 1));
            smp.terr_diff_3t[k]   = static_cast<int16_t>(td_seq[fut] - td_seq[t]);
            smp.energy_diff_3t[k] = static_cast<int16_t>(ed_seq[fut] - ed_seq[t]);
        }

        smp.nodes_done = tr.nodes_done;
        smp.z2_ulp_err = tr.z2_ulp_err;
        smp.is_exact_eg = tr.is_exact_eg;
        smp.exact_rem = MAX_TURNS - static_cast<int>(tr.st.turn);
        smp.p0 = tr.p0;
        smp.p1 = tr.p1;
        smp.policy_24d = tr.policy_24d;
        smp.soft_policy_t4 = tr.soft_policy_t4;

        // 49-cell final territory ownership + Q8 soft target (0=P1, 128=Neutral, 255=P0)
        for (int sq = 0; sq < NUM_CELLS; ++sq) {
            const uint64_t bit = 1ULL << sq;
            const uint8_t fin_cls = (fin_own0 & bit) ? 1u : ((fin_own1 & bit) ? 2u : 0u);
            smp.terr_49_cls[static_cast<std::size_t>(sq)] = fin_cls;

            const float fin_p0 = (fin_cls == 1u) ? 1.0f : ((fin_cls == 2u) ? 0.0f : 0.5f);
            const uint8_t pred = tr.terr_49_pred[static_cast<std::size_t>(sq)];
            const float pred_p0 = (pred == 1u) ? 1.0f : ((pred == 2u) ? 0.0f : 0.5f);
            const float fused = tr.is_exact_eg ? fin_p0 : (0.75f * fin_p0 + 0.25f * pred_p0);
            const int q8 = static_cast<int>(std::lround(std::clamp(fused, 0.0f, 1.0f) * 255.0f));
            smp.terr_49_q8[static_cast<std::size_t>(sq)] = static_cast<uint8_t>(std::clamp(q8, 0, 255));
        }

        out_samples.push_back(smp);
    }
}

} // namespace vesper_cloud_teacher

#endif // VESPER_KT_04_AUX_COLLECTOR_HPP
