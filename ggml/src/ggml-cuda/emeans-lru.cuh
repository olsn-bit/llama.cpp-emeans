#pragma once

#include "emeans-codec.cuh"

#if defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(GGML_USE_CUDA)

struct EmExpertCache {
    static constexpr int MAX_USED = 64;
    int        n_experts      = 0;
    int        cache_slots    = 0;
    int        n_pinned       = 0;
    int        n_orig_experts = 0;

    uint8_t *       h_backing       = nullptr;
    uint8_t *       d_host_backing  = nullptr;
    uint8_t *       d_cache         = nullptr;
    const uint8_t * h_plane_dptr[4] = {}; // canonical [0..3], GPU-accessible PCIe ptrs
    const uint8_t * h_plane_cpu[4]  = {}; // canonical [0..3], cached CPU DDR4 ptrs
    uint64_t        h_plane_off[4]  = {};
    uint64_t        d_plane_off[4]  = {};
    uint64_t        exp_bytes[4]    = {}; // 0 for unused canonical plane
    const int32_t * d_remap         = nullptr;
    int32_t       * d_remap_buf     = nullptr; // owned device copy when !zc_host && remap_ptr != nullptr
    const int32_t * h_remap         = nullptr;

    // GPU-resident state (zero CPU sync for SMART LRU/Direct-Cold modes)
    int32_t  * d_exp_to_slot = nullptr; // [n_experts] (>=0 VRAM slot, -1 GPU Direct-Cold PCIe)
    int32_t  * d_slot_to_exp = nullptr; // [cache_slots]
    uint64_t * d_slot_tick   = nullptr; // [cache_slots]
    uint64_t * d_tick        = nullptr; // [1]
    int32_t  * d_slot_ids    = nullptr; // [MAX_USED]
    int32_t  * d_miss_exp    = nullptr; // [miss_cap]
    int32_t  * d_miss_slot   = nullptr; // [miss_cap]
    int32_t  * d_n_misses    = nullptr; // [1]
    uint64_t * d_stats       = nullptr; // [2]

    ~EmExpertCache() {
        if (h_backing)     (void)hipHostFree(h_backing);
        if (d_cache)       (void)hipFree(d_cache);
        if (d_exp_to_slot) (void)hipFree(d_exp_to_slot);
        if (d_slot_to_exp) (void)hipFree(d_slot_to_exp);
        if (d_slot_tick)   (void)hipFree(d_slot_tick);
        if (d_tick)        (void)hipFree(d_tick);
        if (d_slot_ids)    (void)hipFree(d_slot_ids);
        if (d_miss_exp)    (void)hipFree(d_miss_exp);
        if (d_miss_slot)   (void)hipFree(d_miss_slot);
        if (d_n_misses)    (void)hipFree(d_n_misses);
        if (d_stats)       (void)hipFree(d_stats);
        if (d_remap_buf)   (void)hipFree(d_remap_buf);
    }

    EmPlanePack d_pack() const {
        EmPlanePack pk;
        for (int i = 0; i < 4; ++i) pk.p[i] = exp_bytes[i] ? (d_cache + d_plane_off[i]) : nullptr;
        return pk;
    }
    EmPlanePack h_pack() const {
        EmPlanePack pk;
        for (int i = 0; i < 4; ++i) pk.p[i] = exp_bytes[i] ? h_plane_dptr[i] : nullptr;
        return pk;
    }
    uint64_t total_exp_bytes() const {
        return exp_bytes[0] + exp_bytes[1] + exp_bytes[2] + exp_bytes[3];
    }
};

struct EmTensor {
    std::string name;
    uint32_t fmt = 0;
    int      blk_id = -1;
    uint8_t  role   = 0; // 1=up, 2=gate, 3=down
    bool     is_w13 = false;
    bool     hadamard = false;
    int64_t  n_orig_experts = 0;
    std::vector<int64_t> shape;
    std::unordered_map<std::string, EmPlane> planes;
    std::unique_ptr<EmExpertCache> cache;

    const EmPlane * plane(const char * key) const {
        if (!key) return nullptr;
        auto it = planes.find(key);
        return (it == planes.end()) ? nullptr : &it->second;
    }
    template <typename T>
    const T * ptr(const char * key) const {
        const EmPlane * p = plane(key);
        return p ? reinterpret_cast<const T *>(p->d_ptr) : nullptr;
    }
    EmPlanePack pack() const {
        EmPlanePack pk;
        const EmFmtDesc * d = em_fmt_desc(fmt);
        if (!d) return pk;
        for (int i = 0; i < 4; ++i) {
            const EmPlane * pl = plane(d->pkeys[i]);
            pk.p[i] = pl ? pl->d_ptr : nullptr;
        }
        return pk;
    }
};

struct EmLayerTriple {
    EmTensor * up      = nullptr;
    EmTensor * gate    = nullptr;
    EmTensor * down    = nullptr;
    EmTensor * canon_t = nullptr; // Single canonical LRU map for up/gate/down in SMART triple decode
    bool       smart_ok = false;

    // Smart intra-layer shared decode state (eliminates 2/3 redundant build_tiles+lru_resolve, 100% single-stream HIP-Graph!)
    bool         smart_active     = false;
    uint8_t      smart_first_role = 0;
    const void * smart_ids        = nullptr;
    uint32_t   * d_s_pairs        = nullptr;
    uint2      * d_s_allt         = nullptr;
    uint2      * d_s_wavt         = nullptr;
    int32_t    * d_s_tott         = nullptr;
    int32_t    * d_s_wavnt        = nullptr;

    // Dedicated FP16 (WHT128-rotated) x rows shared by {gate, up} of this triple. PHASE 1 writes it
    // with em_f32_wht128_to_f16_moe_kernel, PHASE 2 (the other of gate/up, identical src1->data/shape/strides/rotation)
    // reads it and skips the cast launch entirely. Static buffer + static grid => 100% HIP-Graph capturable.
    __half *     d_x_f16     = nullptr;
    size_t       d_x_f16_cap = 0;      // capacity in __half elements
    const void * x_f16_src   = nullptr;
    int          x_f16_ntok  = 0;
    int          x_f16_ne11  = 0;
    int          x_f16_K     = 0;
    int64_t      x_f16_nb1   = 0;
    int64_t      x_f16_nb2   = 0;
    bool         x_f16_wht   = false;
    bool         x_f16_valid = false;

    bool ensure_x_f16(size_t elems) { return ensure_x_f16(elems, elems); }
    // `reserve` fixes the capacity for the whole decode phase (4 rows) on the FIRST call, so a later graph
    // captured with a different (still <= 4) n_tokens never reallocates => no hipMalloc during capture.
    bool ensure_x_f16(size_t elems, size_t reserve) {
        const size_t need = (reserve > elems) ? reserve : elems;
        if (d_x_f16 && d_x_f16_cap >= need) return true;
        if (d_x_f16) { (void)hipFree(d_x_f16); d_x_f16 = nullptr; d_x_f16_cap = 0; x_f16_valid = false; }
        const size_t cap = (need + 1023) & ~(size_t)1023;
        if (hipMalloc((void **)&d_x_f16, cap * sizeof(__half)) != hipSuccess) {
            (void)hipGetLastError(); d_x_f16 = nullptr; d_x_f16_cap = 0; return false;
        }
        d_x_f16_cap = cap;
        return true;
    }
    // PHASE-2 hit test: same src1 pointer + shape + strides + Hadamard => byte-identical FP16 rows, zero re-cast.
    bool x_f16_ready(size_t elems, const void * src, int ntok, int ne11, int k, int64_t nb1, int64_t nb2, bool wht) const {
        return d_x_f16 && x_f16_valid && d_x_f16_cap >= elems && x_f16_src == src &&
               x_f16_ntok == ntok && x_f16_ne11 == ne11 && x_f16_K == k &&
               x_f16_nb1 == nb1 && x_f16_nb2 == nb2 && x_f16_wht == wht;
    }
    void x_f16_set(const void * src, int ntok, int ne11, int k, int64_t nb1, int64_t nb2, bool wht) {
        x_f16_src = src; x_f16_ntok = ntok; x_f16_ne11 = ne11; x_f16_K = k;
        x_f16_nb1 = nb1; x_f16_nb2 = nb2; x_f16_wht = wht; x_f16_valid = true;
    }

    void ensure_smart_bufs() {
        if (!d_s_pairs) {
            (void)hipMalloc((void **)&d_s_pairs, 256 * sizeof(uint32_t));
            (void)hipMalloc((void **)&d_s_allt,  256 * sizeof(uint2));
            (void)hipMalloc((void **)&d_s_wavt,  256 * sizeof(uint2));
            (void)hipMalloc((void **)&d_s_tott,  sizeof(int32_t));
            (void)hipMalloc((void **)&d_s_wavnt, sizeof(int32_t));
        }
    }
    ~EmLayerTriple() {
        if (d_s_pairs) (void)hipFree(d_s_pairs);
        if (d_s_allt)  (void)hipFree(d_s_allt);
        if (d_s_wavt)  (void)hipFree(d_s_wavt);
        if (d_s_tott)  (void)hipFree(d_s_tott);
        if (d_s_wavnt) (void)hipFree(d_s_wavnt);
        if (d_x_f16)   (void)hipFree(d_x_f16);
    }
};

// ============================================================================
// 3. Guarded GPU-LRU Kernels (Structurally Preserves I-P1 & I-C3!)
// ============================================================================
// Warp-wide lexicographic (tick, slot) minimum: every lane of the 32-lane group ends up with the same
// (best_t, best_s). Ties resolve to the LOWEST slot index, exactly like the serial scan above.
__device__ __forceinline__ void em_warp_min_tick(uint64_t & best_t, int & best_s) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ot = EM_SHFL_XOR(best_t, off);
        const int      os = EM_SHFL_XOR(best_s, off);
        if (os >= 0 && (best_s < 0 || ot < best_t || (ot == best_t && os < best_s))) { best_t = ot; best_s = os; }
    }
}

// Wave32-parallel guard-checked LRU victim scan: O(cache_slots/32) instead of O(cache_slots) global loads.
// Bit-identical guard-checked victim selection (min tick, lowest slot index on ties,
// skipping s < n_pinned and every active/pinned slot in pinned_mask). Requires the whole 32-lane group
// to reach this call (no divergence around it) so the XOR shuffles stay in lockstep.
__device__ __forceinline__ int em_lru_pick_victim_warp(
    const uint64_t * __restrict__ slot_tick, const uint64_t pinned_mask[8], int cache_slots, int n_pinned)
{
    const int lane = threadIdx.x & 31;
    uint64_t best_t = ~0ULL; int best_s = -1;
    for (int s = n_pinned + lane; s < cache_slots; s += 32) {
        if (s < 512 && (pinned_mask[s >> 6] & (1ULL << (s & 63)))) continue;
        const uint64_t t = slot_tick[s];
        if (best_s < 0 || t < best_t) { best_t = t; best_s = s; }
    }
    em_warp_min_tick(best_t, best_s);
    return best_s; // -1 if all unpinned slots are active -> overflow Direct-Cold (preserves I-P1 & I-C3!)
}

// Pass 4a: the sequential id/LRU bookkeeping below is executed redundantly by all 32 lanes so the warp-parallel
// victim scan (shuffles) never diverges; every lane computes the exact same values and writes the exact same
// bytes (multi-lane stores of identical values are collapsed by the hardware), so each lane observes its own
// Warp-parallel LRU resolve (blockDim.x == 32): lane 0 performs all global mutations and __syncthreads()
// keeps all 32 lanes in strict lockstep before/after mutations so NVIDIA Volta+ ITS and AMD Wave32 both
// observe identical state and enter em_lru_pick_victim_warp() together with zero races or deadlocks.
__global__ void em_lru_resolve_kernel(
    const int32_t * __restrict__ ids, const int32_t * __restrict__ remap,
    int32_t * __restrict__ e2s, int32_t * __restrict__ s2e, uint64_t * __restrict__ stk, uint64_t * __restrict__ g_tick,
    int32_t * __restrict__ out_slots, int32_t * __restrict__ miss_exp, int32_t * __restrict__ miss_slot,
    int32_t * __restrict__ n_misses_out, uint64_t * __restrict__ stats_hm,
    int n_used, int n_orig, int n_exp, int cache_slots, int n_pinned)
{
    const int lane = threadIdx.x & 31;
    uint64_t pmask[8] = {0,0,0,0,0,0,0,0};
    __shared__ int32_t s_res[64];
    uint64_t tick = g_tick[0], hits = 0, misses = 0;
    for (int u = 0; u < n_used; ++u) {
        int e = em_resolve_expert(ids[u], remap, n_orig, n_exp);
        if (lane == 0) s_res[u] = e;
        int s = e2s[e];
        if (s >= 0) {
            ++tick;
            if (lane == 0) { stk[s] = tick; out_slots[u] = s; }
            if (s < 512) pmask[s >> 6] |= (1ULL << (s & 63));
            hits++;
        } else {
            if (lane == 0) out_slots[u] = -1;
        }
    }
    __syncthreads();
    int nm = 0;
    for (int u = 0; u < n_used; ++u) {
        if (out_slots[u] >= 0) continue;
        int e = s_res[u];
        int cur_s = e2s[e];
        if (cur_s >= 0) {
            if (lane == 0) out_slots[u] = cur_s;
            hits++;
            __syncthreads();
            continue;
        }
        int v = em_lru_pick_victim_warp(stk, pmask, cache_slots, n_pinned);
        if (v < 0) {
            if (lane == 0) out_slots[u] = -(e + 1); // Direct-Cold overflow: never evicts pinned or active!
            misses++;
            __syncthreads();
            continue;
        }
        ++tick;
        if (v < 512) pmask[v >> 6] |= (1ULL << (v & 63));
        if (lane == 0) {
            int old_e = s2e[v]; if (old_e >= 0) e2s[old_e] = -1;
            s2e[v] = e; e2s[e] = v; stk[v] = tick;
            out_slots[u] = v; miss_exp[nm] = e; miss_slot[nm] = v;
        }
        nm++; misses++;
        __syncthreads();
    }
    if (lane == 0) {
        g_tick[0] = tick; n_misses_out[0] = nm; stats_hm[0] += hits; stats_hm[1] += misses;
    }
}

// Single-wave guarded decode LRU resolver (BT=8, SHIFT=4): NEVER evicts pinned slots (I-P1)
// and NEVER splits decode into 22 waves on T=3 Prelude/Coda; excess cold misses tag bit-31 for Direct-Cold!
__global__ void em_lru_resolve_decode_wave_kernel(
    const uint2 * __restrict__ all_tiles, const int32_t * __restrict__ total_tiles_ptr,
    int32_t * __restrict__ e2s, int32_t * __restrict__ s2e, uint64_t * __restrict__ stk, uint64_t * __restrict__ g_tick,
    int32_t * __restrict__ miss_exp, int32_t * __restrict__ miss_slot, int32_t * __restrict__ n_misses_out,
    uint2 * __restrict__ wave_tiles, int32_t * __restrict__ wave_nt_out, uint64_t * __restrict__ stats_hm,
    int cache_slots, int n_pinned)
{
    const int lane = threadIdx.x & 31;
    const int nt = total_tiles_ptr[0];
    uint64_t pmask[8] = {0,0,0,0,0,0,0,0};
    uint64_t tick = g_tick[0], hits = 0, misses = 0;
    for (int i = 0; i < nt; ++i) {
        const int e = (int)(all_tiles[i].x >> 4);
        const int s = e2s[e];
        if (s >= 0) {
            ++tick;
            if (lane == 0) stk[s] = tick;
            if (s < 512) pmask[s >> 6] |= (1ULL << (s & 63));
            hits++;
        }
    }
    __syncthreads();
    int nm = 0;
    for (int i = 0; i < nt; ++i) {
        const int e = (int)(all_tiles[i].x >> 4);
        if (e2s[e] >= 0) continue;
        const int v = em_lru_pick_victim_warp(stk, pmask, cache_slots, n_pinned);
        if (v >= 0) {
            ++tick;
            if (v < 512) pmask[v >> 6] |= (1ULL << (v & 63));
            if (lane == 0) {
                const int old_e = s2e[v]; if (old_e >= 0) e2s[old_e] = -1;
                s2e[v] = e; e2s[e] = v; stk[v] = tick;
                miss_exp[nm] = e; miss_slot[nm] = v;
            }
            nm++;
        }
        misses++;
        __syncthreads();
    }
#if defined(__clang__)
    #pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (int i = lane; i < nt; i += 32) {
        const uint2 ti = all_tiles[i];
        const int e = (int)(ti.x >> 4);
        const int s = e2s[e];
        if (s >= 0) wave_tiles[i] = make_uint2(((uint32_t)s << 4) | (ti.x & 15u), ti.y);
        else        wave_tiles[i] = make_uint2(0x80000000u | ti.x, ti.y); // Direct-Cold overflow!
    }
    if (lane == 0) {
        g_tick[0] = tick; n_misses_out[0] = nm; wave_nt_out[0] = nt; stats_hm[0] += hits; stats_hm[1] += misses;
    }
}

// ============================================================================
// 3c. Pass 4a: batched {gate, up, down} PCIe cold-fill (ONE launch per layer triple)
// ============================================================================
struct EmFillTarget {
    uint8_t *       d_cache  = nullptr; // VRAM LRU base of this role
    const uint8_t * h_src[4] = {};      // per-plane PCIe-mapped host source of this role
    uint64_t        d_off[4] = {};      // per-plane offset inside d_cache
    uint64_t        eb[4]    = {};      // bytes per expert per plane (0 => plane unused)
};

static constexpr int EM_FILL_BLOCKS = 40; // 1 fixed workgroup per RDNA2 CU (gfx1031) => graph-safe dim

// Shared alignment-gated vector copy of one (miss x plane) work unit: uint4 -> uint2 -> byte tail.
// The byte path produces 100% identical results when the pointers/length are not 16B/8B aligned.
static __device__ __forceinline__ void em_fill_copy_plane(
    const uint8_t * __restrict__ s, uint8_t * __restrict__ d, uint64_t eb, uint64_t tid, uint64_t bd)
{
    if (((((uintptr_t)s | (uintptr_t)d) & 15ULL) == 0ULL) && ((eb & 15ULL) == 0ULL)) {
        const uint64_t nu4 = eb >> 4, tbase = nu4 << 4;
        const uint4 * __restrict__ s4 = reinterpret_cast<const uint4 *>(s);
        uint4       * __restrict__ d4 = reinterpret_cast<uint4 *>(d);
        uint64_t i = tid;
        for (; i + 3 * bd < nu4; i += 4 * bd) { // 4 independent 16B loads in flight per thread
            const uint4 a0 = s4[i], a1 = s4[i + bd], a2 = s4[i + 2 * bd], a3 = s4[i + 3 * bd];
            d4[i] = a0; d4[i + bd] = a1; d4[i + 2 * bd] = a2; d4[i + 3 * bd] = a3;
        }
        for (; i < nu4; i += bd) d4[i] = s4[i];
        if (eb != tbase && tid < (eb - tbase)) d[tbase + tid] = s[tbase + tid];
    } else if ((((uintptr_t)s | (uintptr_t)d) & 7ULL) == 0ULL) {
        const uint64_t nu2 = eb >> 3, tbase = nu2 << 3;
        const uint2 * __restrict__ s2 = reinterpret_cast<const uint2 *>(s);
        uint2       * __restrict__ d2 = reinterpret_cast<uint2 *>(d);
        for (uint64_t i = tid; i < nu2; i += bd) d2[i] = s2[i];
        if (eb != tbase && tid < (eb - tbase)) d[tbase + tid] = s[tbase + tid];
    } else {
        for (uint64_t i = tid; i < eb; i += bd) d[i] = s[i];
    }
}

static inline EmFillTarget em_fill_target(const EmExpertCache & ca) {
    EmFillTarget t{};
    t.d_cache = ca.d_cache;
    const EmPlanePack hp = ca.h_pack();
    for (int p = 0; p < 4; ++p) {
        t.h_src[p] = reinterpret_cast<const uint8_t *>(hp.p[p]);
        t.d_off[p] = ca.d_plane_off[p];
        t.eb[p]    = ca.exp_bytes[p];
    }
    return t;
}

__global__ void em_lru_fill_misses_triple_kernel(
    const int32_t * __restrict__ miss_exp, const int32_t * __restrict__ miss_slot,
    const int32_t * __restrict__ n_misses_ptr,
    const EmFillTarget t0, const EmFillTarget t1, const EmFillTarget t2)
{
    const int nm = (n_misses_ptr != nullptr) ? n_misses_ptr[0] : 0;
    if (nm <= 0) return; // 0-miss replay: every block exits immediately (no empty-block launch storm)
    const int units = nm * 3 * 4; // (miss x role x plane) copied fully in parallel across the grid
    const uint64_t bd = blockDim.x, tid = threadIdx.x;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
        const int p = u & 3;
        const int mr = u >> 2, m = mr / 3, r = mr - m * 3;
        const EmFillTarget & t = (r == 0) ? t0 : (r == 1) ? t1 : t2;
        const uint64_t eb = t.eb[p];
        const uint8_t * src = t.h_src[p];
        if (!eb || !src || !t.d_cache) continue;
        em_fill_copy_plane(src + (uint64_t)miss_exp[m] * eb,
                           t.d_cache + t.d_off[p] + (uint64_t)miss_slot[m] * eb, eb, tid, bd);
    }
}

static __global__ void em_lru_fill_misses_pair_kernel(
    const int32_t * __restrict__ miss_exp, const int32_t * __restrict__ miss_slot,
    const int32_t * __restrict__ n_misses_ptr,
    const EmFillTarget t0, const EmFillTarget t1)
{
    const int nm = (n_misses_ptr != nullptr) ? n_misses_ptr[0] : 0;
    if (nm <= 0) return; // 0-miss replay: every block exits immediately
    const int units = nm * 2 * 4; // (miss x role x plane) for 2-matrix MoE (up + down)
    const uint64_t bd = blockDim.x, tid = threadIdx.x;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
        const int p = u & 3;
        const int mr = u >> 2, m = mr >> 1, r = mr & 1;
        const EmFillTarget & t = (r == 0) ? t0 : t1;
        const uint64_t eb = t.eb[p];
        const uint8_t * src = t.h_src[p];
        if (!eb || !src || !t.d_cache) continue;
        em_fill_copy_plane(src + (uint64_t)miss_exp[m] * eb,
                           t.d_cache + t.d_off[p] + (uint64_t)miss_slot[m] * eb, eb, tid, bd);
    }
}

static __global__ void em_lru_fill_misses_single_kernel(
    const int32_t * __restrict__ miss_exp, const int32_t * __restrict__ miss_slot,
    const int32_t * __restrict__ n_misses_ptr,
    const EmFillTarget t0)
{
    const int nm = (n_misses_ptr != nullptr) ? n_misses_ptr[0] : 0;
    if (nm <= 0) return;
    const int units = nm * 4;
    const uint64_t bd = blockDim.x, tid = threadIdx.x;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
        const int p = u & 3, m = u >> 2;
        const uint64_t eb = t0.eb[p];
        const uint8_t * src = t0.h_src[p];
        if (!eb || !src || !t0.d_cache) continue;
        em_fill_copy_plane(src + (uint64_t)miss_exp[m] * eb,
                           t0.d_cache + t0.d_off[p] + (uint64_t)miss_slot[m] * eb, eb, tid, bd);
    }
}

#endif // defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(GGML_USE_CUDA)
