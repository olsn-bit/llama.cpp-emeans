#pragma once

// Shared pure-logic invariants for the E-Means expert cache:
// guarded wave planning and profile-ordered, deduplicated expert preload.

#include <algorithm>
#include <cstdint>
#include <vector>

// Guarded wave-size planner (fixes Invariant I-P1 & I-C3: never evicts pinned or active slots)
struct EmWavePlan {
    int unpinned_slots = 0;
    int wave_size      = 0; // 0 => static-only cache (never LRU evict)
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
