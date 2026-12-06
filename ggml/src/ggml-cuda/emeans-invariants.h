#pragma once

// Shared pure-logic invariants for E-Means expert cache, LRU pinning,
// async staging/ring buffers, and Looped-Qwen4 virtual layer mapping.
// Included by emeans.cu, llama-model.cpp/qwen4exp.cpp, and tests/test-emeans-invariants.cpp.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

struct EmStagingReq {
    size_t ids_elems  = 0;
    size_t x_elems    = 0;
    size_t y_elems    = 0;
    size_t meta_elems = 0;
    bool   valid      = false;
};

// Safe capacity calculation (prevents Bug 1: Staging ids_cap overflow & n_tokens==0 underflow)
static inline EmStagingReq em_staging_calc(
    int n_tokens, int n_used, int ne11, int K, int N,
    int64_t ids_nb1_i32, int64_t x_nb1_f32, int64_t x_nb2_f32)
{
    EmStagingReq r{};
    if (n_tokens <= 0 || n_used <= 0 || ne11 <= 0 || K <= 0 || N <= 0) {
        return r;
    }
    if (ids_nb1_i32 < n_used || x_nb1_f32 < K) {
        return r;
    }
    if (n_tokens > 1 && x_nb2_f32 < (int64_t)ne11 * x_nb1_f32 && x_nb2_f32 < K) {
        return r;
    }
    r.ids_elems  = (size_t)(n_tokens - 1) * (size_t)ids_nb1_i32 + (size_t)n_used;
    r.x_elems    = (size_t)(n_tokens - 1) * (size_t)x_nb2_f32 +
                   (size_t)(ne11 - 1)     * (size_t)x_nb1_f32 + (size_t)K;
    r.y_elems    = (size_t)n_tokens * (size_t)n_used * (size_t)N;
    r.meta_elems = (size_t)n_tokens * (size_t)n_used * 2u;
    r.valid      = true;
    return r;
}

// Guarded wave-size planner (fixes Invariant I-P1 & I-C3: never evicts pinned or active slots)
struct EmWavePlan {
    int unpinned_slots = 0;
    int wave_size      = 0; // 0 => static-only cache (must use direct/CPU cold, never LRU evict)
    bool single_wave   = false;
};

static inline EmWavePlan em_compute_wave_plan(int P, int n_experts, int cache_slots, int n_pinned) {
    EmWavePlan wp{};
    const int unp = std::max(0, cache_slots - n_pinned);
    wp.unpinned_slots = unp;
    if (unp <= 0 || n_experts <= 0) {
        wp.wave_size = 0;
        wp.single_wave = false;
        return wp;
    }
    if (P <= unp) {
        // Even in worst case (100% unique cold misses), all P fits in unpinned slots!
        wp.wave_size = n_experts;
        wp.single_wave = true;
    } else {
        wp.wave_size = std::min(unp, 256);
        wp.single_wave = false;
    }
    return wp;
}

// Budget-conserving Looped-Qwen4 per-layer cache ratio (fixes Invariant I-P4)
static inline double em_loop_layer_cache_ratio(
    double base_ratio, int blk_id, int n_layers,
    int core_start, int core_end, double w_core)
{
    if (blk_id < 0 || blk_id >= n_layers || core_start < 0 || core_end > n_layers || core_end <= core_start) {
        return base_ratio;
    }
    const int n_core = core_end - core_start;
    const int n_outer = n_layers - n_core;
    const double budget = base_ratio * (double)n_layers;

    // Solve exact constrained allocation: outer = clamp(r_o, 0.08, 0.95), core = clamp(w_core * r_o, 0.08, 0.95)
    // such that n_outer * outer + n_core * core <= budget (no VRAM overrun!).
    const double avg_w = ((double)n_outer + (double)n_core * w_core) / (double)n_layers;
    double r_outer = base_ratio / avg_w;
    double r_core  = r_outer * w_core;
    if (r_outer < 0.08) {
        r_outer = 0.08;
        r_core  = (n_core > 0) ? (budget - (double)n_outer * r_outer) / (double)n_core : r_outer;
    }
    if (r_core > 0.95) {
        r_core  = 0.95;
        r_outer = (n_outer > 0) ? (budget - (double)n_core * r_core) / (double)n_outer : r_core;
    }
    r_outer = std::max(0.05, std::min(0.95, r_outer));
    r_core  = std::max(0.05, std::min(0.95, r_core));
    const bool is_core = (blk_id >= core_start && blk_id < core_end);
    return is_core ? r_core : r_outer;
}

// Deduplicated profile-ordered initial expert assignment (Invariant I-P2)
static inline std::vector<int32_t> em_build_init_exps(
    const std::vector<int> * prof_ids,
    const int32_t * remap_ptr, int n_orig_experts, int n_experts, int c_slots)
{
    std::vector<int32_t> init_exps;
    if (c_slots <= 0 || n_experts <= 0) return init_exps;
    if (c_slots > n_experts) c_slots = n_experts;
    init_exps.reserve((size_t)c_slots);
    std::vector<uint8_t> seen((size_t)n_experts, 0);
    if (prof_ids && !prof_ids->empty()) {
        for (int orig_e : *prof_ids) {
            if ((int)init_exps.size() >= c_slots) break;
            int e = orig_e;
            if (remap_ptr && e >= 0 && e < n_orig_experts) {
                e = remap_ptr[e];
            }
            if (e >= 0 && e < n_experts && !seen[(size_t)e]) {
                seen[(size_t)e] = 1;
                init_exps.push_back(e);
            }
        }
    }
    for (int e = 0; e < n_experts && (int)init_exps.size() < c_slots; ++e) {
        if (!seen[(size_t)e]) {
            seen[(size_t)e] = 1;
            init_exps.push_back(e);
        }
    }
    return init_exps;
}

// Looped-Qwen4 virtual layer mapping helpers (Invariants I-L1, I-L2, I-L3, I-L4)
struct EmLoopMapConfig {
    uint32_t n_layer      = 40;
    uint32_t n_layer_all  = 41;
    uint32_t core_start   = 12;
    uint32_t core_end     = 28;
    uint32_t num_passes   = 1;
    uint32_t max_layers   = 512;

    uint32_t core_len() const { return (core_end > core_start) ? (core_end - core_start) : 0u; }
    uint32_t n_layer_loop_extra() const { return (num_passes > 1) ? (num_passes - 1u) * core_len() : 0u; }
    uint32_t n_layer_mem() const { return n_layer_all + n_layer_loop_extra(); }

    bool valid() const {
        if (n_layer == 0 || n_layer > n_layer_all || n_layer_all > max_layers) return false;
        if (num_passes == 0) return false;
        if (num_passes > 1) {
            if (core_start >= core_end || core_end > n_layer) return false;
            if (n_layer_mem() > max_layers) return false;
        }
        return true;
    }

    int virtual_layer(uint32_t pass, uint32_t phys_il) const {
        if (pass == 0 || phys_il < core_start || phys_il >= core_end) {
            return (int)phys_il;
        }
        return (int)(n_layer_all + (pass - 1u) * core_len() + (phys_il - core_start));
    }

    int physical_layer(int il_mem) const {
        if (il_mem < 0 || (uint32_t)il_mem >= n_layer_mem()) return -1;
        if ((uint32_t)il_mem < n_layer_all) return il_mem;
        const uint32_t cl = core_len();
        if (cl == 0) return -1;
        return (int)(core_start + (((uint32_t)il_mem - n_layer_all) % cl));
    }
};

// LoopCD RMS-match reference helper (Invariant I-L7)
static inline void em_loop_cd_rms_match_row(
    const float * res_hc, const float * m_ref, float * out,
    int n_embd, float omega, float eps = 1e-6f)
{
    if (omega == 0.0f) {
        for (int i = 0; i < n_embd; ++i) out[i] = res_hc[i];
        return;
    }
    double h_ss = 0.0, r_ss = 0.0;
    for (int i = 0; i < n_embd; ++i) {
        const float h = res_hc[i] + omega * (res_hc[i] - m_ref[i]);
        out[i] = h;
        h_ss += (double)h * (double)h;
        r_ss += (double)res_hc[i] * (double)res_hc[i];
    }
    const float h_inv_rms = 1.0f / std::sqrt((float)(h_ss / (double)n_embd) + eps);
    float r_ms = (float)(r_ss / (double)n_embd);
    if (r_ms < eps) r_ms = eps;
    if (r_ms > 1e30f) r_ms = 1e30f;
    const float scale = std::sqrt(r_ms) * h_inv_rms;
    for (int i = 0; i < n_embd; ++i) {
        out[i] *= scale;
    }
}
