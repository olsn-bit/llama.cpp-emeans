#pragma once

#include "emeans-gemm.cuh"

#if defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(GGML_USE_CUDA)

// ============================================================================
// E-Means Prefill Bulk-DMA Double-Buffered Staging (v0.6.3-emeans)
// ============================================================================
// Env knobs (all have production-tuned defaults):
//   EMEANS_PREFILL_STAGE_MODE=2    0 = stock v0.6.2 path
//                                  1 = chunked bulk-DMA staging (single stream)
//                                  2 = chunked bulk-DMA + async double-buffered s_dma (default)
//   EMEANS_PREFILL_STAGE_W=64      Experts per ping-pong staging buffer (default 64, range [8, 128])
//   EMEANS_PREFILL_FILL_BLOCKS=40  CU/SM blocks for bulk copy kernel (default 40, range [1, 160])
//   EMEANS_PREFILL_GEMM=auto       auto | gemm2d | lds16
//   EMEANS_PREFILL_MIN_TOK=64      Minimum n_tokens to use bulk-DMA staging (default 64, min 17)

static inline int em_prefill_stage_mode() {
    static const int v = []() {
        const char * e = getenv("EMEANS_PREFILL_STAGE_MODE");
        if (!e || !e[0]) return 2;
        int m = atoi(e);
        return (m == 0 || m == 1 || m == 2) ? m : 2;
    }();
    return v;
}
static inline int em_prefill_stage_w() {
    static const int v = []() {
        const char * e = getenv("EMEANS_PREFILL_STAGE_W");
        int w = (!e || !e[0]) ? 64 : atoi(e);
        return std::max(8, std::min(128, w));
    }();
    return v;
}
static inline int em_prefill_fill_blocks() {
    static const int v = []() {
        const char * e = getenv("EMEANS_PREFILL_FILL_BLOCKS");
        int b = (!e || !e[0]) ? 40 : atoi(e);
        return std::max(1, std::min(160, b));
    }();
    return v;
}
static inline int em_prefill_min_tok() {
    static const int v = []() {
        const char * e = getenv("EMEANS_PREFILL_MIN_TOK");
        return (!e || !e[0]) ? 64 : std::max(17, atoi(e));
    }();
    return v;
}
static inline int em_prefill_gemm_mode() {
    // 0 = auto (stock min_tok), 1 = force gemm2d, 2 = force lds16
    static const int v = []() {
        const char * e = getenv("EMEANS_PREFILL_GEMM");
        if (!e || !e[0] || strcmp(e, "auto") == 0) return 0;
        if (strcmp(e, "gemm2d") == 0 || strcmp(e, "2d") == 0) return 1;
        if (strcmp(e, "lds16") == 0 || strcmp(e, "lds") == 0) return 2;
        return 0;
    }();
    return v;
}

static constexpr int EM_PF_MAX_CHUNKS = 64; // 512 / 8 = 64 max chunks
static constexpr size_t EM_PF_HEADROOM_BYTES = 256ULL * 1024 * 1024;

struct EmPrefillMeta {
    int32_t n_hot_exp;
    int32_t n_cold_exp;
    int32_t hot_nt;
    int32_t total_nt;
    int32_t n_chunks;
    int32_t cold_tiles_total;
    int32_t cold_reread_exp;
    int32_t pad0;
    int32_t chunk_exp_off[EM_PF_MAX_CHUNKS];
    int32_t chunk_exp_cnt[EM_PF_MAX_CHUNKS];
    int32_t chunk_tile_off[EM_PF_MAX_CHUNKS];
    int32_t chunk_tile_cnt[EM_PF_MAX_CHUNKS];
};

// Partition tiles into hot (already in d_cache) + cold chunks of W experts each.
// Every cold expert e gets d_prefill_e2s[e] = -(slot_in_chunk + 2), where slot_in_chunk in [0, W-1].
// Since each cold expert appears in EXACTLY one chunk, d_prefill_e2s is conflict-free across all chunks.
template <int SHIFT>
__global__ void em_prefill_partition_tiles_kernel(
    const int32_t * __restrict__ d_e2s,
    const uint2   * __restrict__ d_tiles,
    const int32_t * __restrict__ d_nt,
    int n_exp, int W,
    int32_t * __restrict__ d_prefill_e2s,
    int32_t * __restrict__ d_exp_seen,
    int32_t * __restrict__ d_cold_exp,
    int32_t * __restrict__ d_exp_chunk,
    uint2   * __restrict__ d_hot_tiles,
    uint2   * __restrict__ d_cold_tiles,
    EmPrefillMeta * __restrict__ meta)
{
    __shared__ int32_t s_hot_exp, s_cold_exp, s_hot_nt;
    __shared__ int32_t s_chunk_cnt[EM_PF_MAX_CHUNKS];
    __shared__ int32_t s_chunk_off[EM_PF_MAX_CHUNKS];
    __shared__ int32_t s_chunk_cur[EM_PF_MAX_CHUNKS];
    const int tid = threadIdx.x;
    const int nt = d_nt[0];

    if (tid == 0) {
        s_hot_exp = 0; s_cold_exp = 0; s_hot_nt = 0;
    }
    for (int e = tid; e < n_exp; e += 256) d_exp_seen[e] = 0;
    for (int c = tid; c < EM_PF_MAX_CHUNKS; c += 256) {
        s_chunk_cnt[c] = 0; s_chunk_off[c] = 0; s_chunk_cur[c] = 0;
    }
    __syncthreads();

    // Mark active experts from tiles
    for (int i = tid; i < nt; i += 256) {
        const int e = (int)((d_tiles[i].x & 0x7FFFFFFFu) >> SHIFT);
        if (e >= 0 && e < n_exp) atomicAdd(&d_exp_seen[e], 1);
    }
    __syncthreads();

    // Assign hot/cold + chunk id + per-chunk slot
    for (int e = tid; e < n_exp; e += 256) {
        const int32_t cs = d_e2s[e];
        const int seen = d_exp_seen[e];
        d_prefill_e2s[e] = cs;
        d_exp_chunk[e] = -1;
        if (seen > 0) {
            if (cs >= 0) {
                atomicAdd(&s_hot_exp, 1);
            } else {
                const int cid = atomicAdd(&s_cold_exp, 1);
                const int ch = cid / W;
                const int slot = cid - ch * W;
                d_cold_exp[cid] = e;
                d_exp_chunk[e] = ch;
                d_prefill_e2s[e] = -(slot + 2);
            }
        }
    }
    __syncthreads();

    // Count tiles per chunk (and hot tile count)
    for (int i = tid; i < nt; i += 256) {
        const int e = (int)((d_tiles[i].x & 0x7FFFFFFFu) >> SHIFT);
        const int ch = (e >= 0 && e < n_exp) ? d_exp_chunk[e] : -1;
        if (ch < 0) atomicAdd(&s_hot_nt, 1);
        else        atomicAdd(&s_chunk_cnt[ch], 1);
    }
    __syncthreads();

    // Prefix sum chunk tile offsets (tid==0, max 64 chunks)
    if (tid == 0) {
        const int nc = (s_cold_exp + W - 1) / W;
        int off = 0;
        int ctot = 0;
        for (int c = 0; c < nc; ++c) {
            s_chunk_off[c] = off;
            s_chunk_cur[c] = off;
            const int cnt = s_chunk_cnt[c];
            meta->chunk_exp_off[c]  = c * W;
            meta->chunk_exp_cnt[c]  = (c + 1 < nc) ? W : (s_cold_exp - c * W);
            meta->chunk_tile_off[c] = off;
            meta->chunk_tile_cnt[c] = cnt;
            off += cnt;
            ctot += cnt;
        }
        meta->n_hot_exp  = s_hot_exp;
        meta->n_cold_exp = s_cold_exp;
        meta->hot_nt     = s_hot_nt;
        meta->total_nt   = nt;
        meta->n_chunks   = nc;
        meta->cold_tiles_total = ctot;
        meta->cold_reread_exp  = (ctot > s_cold_exp) ? (ctot - s_cold_exp) : 0;
        s_hot_nt = 0; // reuse as cursor
    }
    __syncthreads();

    // Scatter tiles into d_hot_tiles and chunked d_cold_tiles
    for (int i = tid; i < nt; i += 256) {
        const uint2 ti = d_tiles[i];
        const int e = (int)((ti.x & 0x7FFFFFFFu) >> SHIFT);
        const int ch = (e >= 0 && e < n_exp) ? d_exp_chunk[e] : -1;
        if (ch < 0) {
            const int dst_i = atomicAdd(&s_hot_nt, 1);
            d_hot_tiles[dst_i] = ti;
        } else {
            const int dst_i = atomicAdd(&s_chunk_cur[ch], 1);
            d_cold_tiles[dst_i] = ti;
        }
    }
}

// Bulk copy one chunk of cold experts (exp_cnt experts starting at exp_off in d_cold_exp)
// into contiguous staging buffer slots [0 .. exp_cnt-1] across all 4 canonical planes.
__global__ void em_fill_cold_chunk_kernel(
    const int32_t * __restrict__ cold_exp,
    int exp_off, int exp_cnt,
    const EmFillTarget t0)
{
    if (exp_cnt <= 0) return;
    const int units = exp_cnt * 4;
    const uint64_t bd = blockDim.x, tid = threadIdx.x;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
        const int p = u & 3;
        const int s = u >> 2;
        const uint64_t eb = t0.eb[p];
        const uint8_t * src = t0.h_src[p];
        if (!eb || !src || !t0.d_cache) continue;
        const int e = cold_exp[exp_off + s];
        em_fill_copy_plane(src + (uint64_t)e * eb,
                           t0.d_cache + t0.d_off[p] + (uint64_t)s * eb,
                           eb, tid, bd);
    }
}

struct EmPrefillCtx {
    hipStream_t s_dma = nullptr;
    hipEvent_t  ev_dma_done[2]  = {};
    hipEvent_t  ev_comp_done[2] = {};
    hipEvent_t  ev_part_done    = nullptr;

    uint8_t *   d_buf[2]    = {};
    size_t      d_buf_cap   = 0;

    int32_t *   d_prefill_e2s = nullptr;
    int32_t *   d_exp_seen    = nullptr;
    int32_t *   d_cold_exp    = nullptr;
    int32_t *   d_exp_chunk   = nullptr;
    uint2   *   d_hot_tiles   = nullptr;
    uint2   *   d_cold_tiles  = nullptr;
    size_t      tiles_cap     = 0;

    EmPrefillMeta * h_meta = nullptr;
    EmPrefillMeta * d_meta = nullptr;

    bool init_done = false;
    bool init_failed = false;
    bool warn_logged = false;
    bool shrink_logged = false;
    int active_W = 0;

    // Ensures staging buffers and tile buffers are allocated.
    // Returns false (graceful fallback to stock path) if VRAM is tight/oversubscribed
    // (e.g. WDDM shared-RAM spill on 12 GB cards) or any allocation fails.
    bool ensure(size_t buf_bytes, size_t max_tiles_need) {
        if (init_failed || buf_bytes == 0) return false;
        if (!init_done) {
            // Check VRAM headroom before allocating persistent double-buffered staging pool.
            // Prevents spilling d_buf[2] into WDDM shared RAM when the model already oversubscribes VRAM.
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
                const size_t cap_est = (buf_bytes + 4095) & ~(size_t)4095;
                const size_t min_free = cap_est * 2 + EM_PF_HEADROOM_BYTES;
                if (free_b < min_free) {
                    if (!warn_logged) {
                        warn_logged = true;
                        fprintf(stderr, "[emeans-prefill] WARN: VRAM headroom tight (free=%.0f MiB < need=%.0f MiB for chunk=%.0f MiB x2 + %.0f MiB); falling back to stock prefill path (mode=0)\n",
                                (double)free_b / (1024.0 * 1024.0), (double)min_free / (1024.0 * 1024.0), (double)cap_est / (1024.0 * 1024.0),
                                (double)EM_PF_HEADROOM_BYTES / (1024.0 * 1024.0));
                    }
                    init_failed = true;
                    return false;
                }
            }
            hipError_t e = hipStreamCreateWithFlags(&s_dma, hipStreamNonBlocking);
            for (int i = 0; i < 2 && e == hipSuccess; ++i) {
                e = hipEventCreateWithFlags(&ev_dma_done[i], hipEventDisableTiming);
                if (e == hipSuccess) e = hipEventCreateWithFlags(&ev_comp_done[i], hipEventDisableTiming);
            }
            if (e == hipSuccess) e = hipEventCreateWithFlags(&ev_part_done, hipEventDisableTiming);
            if (e == hipSuccess) e = hipMalloc((void **)&d_prefill_e2s, 512 * sizeof(int32_t));
            if (e == hipSuccess) e = hipMalloc((void **)&d_exp_seen,    512 * sizeof(int32_t));
            if (e == hipSuccess) e = hipMalloc((void **)&d_cold_exp,    512 * sizeof(int32_t));
            if (e == hipSuccess) e = hipMalloc((void **)&d_exp_chunk,   512 * sizeof(int32_t));
            if (e == hipSuccess) e = hipHostMalloc((void **)&h_meta, sizeof(EmPrefillMeta), hipHostMallocMapped);
            if (e == hipSuccess) e = hipHostGetDevicePointer((void **)&d_meta, h_meta, 0);
            if (e != hipSuccess) {
                (void)hipGetLastError();
                init_failed = true;
                return false;
            }
            init_done = true;
        }
        if (buf_bytes > d_buf_cap) {
            const size_t cap = (buf_bytes + 4095) & ~(size_t)4095;
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
                const size_t peak_need = cap * 2;
                if (free_b < peak_need + (192ULL * 1024 * 1024)) {
                    if (!warn_logged) {
                        warn_logged = true;
                        fprintf(stderr, "[emeans-prefill] WARN: VRAM headroom tight for staging resize (free=%.0f MiB < need=%.0f MiB for cap=%.0f MiB x2 + %.0f MiB); falling back to stock prefill path (mode=0)\n",
                                (double)free_b / (1024.0 * 1024.0), (double)(peak_need + (192ULL * 1024 * 1024)) / (1024.0 * 1024.0), (double)cap / (1024.0 * 1024.0),
                                (double)(192ULL * 1024 * 1024) / (1024.0 * 1024.0));
                    }
                    return false;
                }
            }
            uint8_t * nb[2] = {nullptr, nullptr};
            hipError_t e = hipMalloc((void **)&nb[0], cap);
            if (e == hipSuccess) e = hipMalloc((void **)&nb[1], cap);
            if (e != hipSuccess) {
                if (nb[0]) (void)hipFree(nb[0]);
                if (nb[1]) (void)hipFree(nb[1]);
                (void)hipGetLastError();
                return false;
            }
            for (int i = 0; i < 2; ++i) {
                if (d_buf[i]) (void)hipFree(d_buf[i]);
                d_buf[i] = nb[i];
            }
            d_buf_cap = cap;
        }
        if (max_tiles_need > tiles_cap) {
            const size_t cap = ((max_tiles_need + 1023) & ~(size_t)1023);
            uint2 * nh = nullptr;
            uint2 * nc = nullptr;
            hipError_t e = hipMalloc((void **)&nh, cap * sizeof(uint2));
            if (e == hipSuccess) e = hipMalloc((void **)&nc, cap * sizeof(uint2));
            if (e != hipSuccess) {
                if (nh) (void)hipFree(nh);
                if (nc) (void)hipFree(nc);
                (void)hipGetLastError();
                return false;
            }
            if (d_hot_tiles)  (void)hipFree(d_hot_tiles);
            if (d_cold_tiles) (void)hipFree(d_cold_tiles);
            d_hot_tiles  = nh;
            d_cold_tiles = nc;
            tiles_cap    = cap;
        }
        return d_buf[0] != nullptr && d_buf[1] != nullptr && d_hot_tiles != nullptr && d_cold_tiles != nullptr;
    }

    ~EmPrefillCtx() {
        if (s_dma) (void)hipStreamDestroy(s_dma);
        for (int i = 0; i < 2; ++i) {
            if (ev_dma_done[i])  (void)hipEventDestroy(ev_dma_done[i]);
            if (ev_comp_done[i]) (void)hipEventDestroy(ev_comp_done[i]);
            if (d_buf[i])        (void)hipFree(d_buf[i]);
        }
        if (ev_part_done) (void)hipEventDestroy(ev_part_done);
        if (d_prefill_e2s) (void)hipFree(d_prefill_e2s);
        if (d_exp_seen)    (void)hipFree(d_exp_seen);
        if (d_cold_exp)    (void)hipFree(d_cold_exp);
        if (d_exp_chunk)   (void)hipFree(d_exp_chunk);
        if (d_hot_tiles)   (void)hipFree(d_hot_tiles);
        if (d_cold_tiles)  (void)hipFree(d_cold_tiles);
        if (h_meta)        (void)hipHostFree(h_meta);
    }
};

static constexpr int EM_PF_MAX_DEVICES = 16;
static EmPrefillCtx & em_prefill_ctx(int device) {
    static EmPrefillCtx ctxs[EM_PF_MAX_DEVICES];
    const int idx = (device >= 0 && device < EM_PF_MAX_DEVICES) ? device : 0;
    return ctxs[idx];
}

static inline void em_prefill_copy_chunk(
    int fill_blocks, const EmPrefillMeta & meta,
    int chunk_id, uint8_t * dst_buf, const EmFillTarget & tgt_base,
    EmPrefillCtx & pfx, hipStream_t dma_stream)
{
    const int e_off = meta.chunk_exp_off[chunk_id];
    const int e_cnt = meta.chunk_exp_cnt[chunk_id];
    if (e_cnt <= 0) return;
    EmFillTarget tgt = tgt_base;
    tgt.d_cache = dst_buf;
    em_fill_cold_chunk_kernel<<<dim3(fill_blocks, 1), 256, 0, dma_stream>>>(
        pfx.d_cold_exp, e_off, e_cnt, tgt);
}

#endif // defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(GGML_USE_CUDA)
