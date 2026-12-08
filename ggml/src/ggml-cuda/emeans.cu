#include "emeans.cuh"
#include "emeans-invariants.h"
#include "emeans_default_qwen4_profile.h"
#include "ggml-cuda.h"

#if defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(GGML_USE_CUDA)

#ifdef GGML_USE_HIP
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define EM_LAUNCH_BOUNDS      __attribute__((amdgpu_flat_work_group_size(256, 256)))
#define EM_LAUNCH_BOUNDS_GEMV __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#define EM_SHFL(v, lane, w)  __shfl((v), (lane), (w))
#define EM_SHFL_XOR(v, off)  __shfl_xor((v), (off), 32)
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#define hipStream_t             cudaStream_t
#define hipEvent_t              cudaEvent_t
#define hipError_t              cudaError_t
#define hipSuccess              cudaSuccess
#define hipErrorNotReady        cudaErrorNotReady
#define hipMalloc               cudaMalloc
#define hipFree                 cudaFree
#define hipMemcpy               cudaMemcpy
#define hipMemcpyAsync          cudaMemcpyAsync
#define hipMemcpyHostToDevice   cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost   cudaMemcpyDeviceToHost
#define hipMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define hipMemcpyDefault        cudaMemcpyDefault
#define hipMemset               cudaMemset
#define hipHostMalloc(p, s, f)  cudaHostAlloc((p), (s), (f))
#define hipHostFree             cudaFreeHost
#define hipHostMallocDefault    0
#define hipHostMallocMapped     cudaHostAllocMapped
#define hipHostGetDevicePointer cudaHostGetDevicePointer
#define hipStreamCreate         cudaStreamCreate
#define hipStreamCreateWithFlags cudaStreamCreateWithFlags
#define hipStreamNonBlocking    cudaStreamNonBlocking
#define hipStreamDestroy        cudaStreamDestroy
#define hipStreamSynchronize    cudaStreamSynchronize
#define hipStreamQuery          cudaStreamQuery
#define hipStreamWaitEvent      cudaStreamWaitEvent
#define hipEventCreate          cudaEventCreate
#define hipEventCreateWithFlags cudaEventCreateWithFlags
#define hipEventDisableTiming   cudaEventDisableTiming
#define hipEventDestroy         cudaEventDestroy
#define hipEventRecord          cudaEventRecord
#define hipEventQuery           cudaEventQuery
#define hipEventSynchronize     cudaEventSynchronize
#define hipEventElapsedTime     cudaEventElapsedTime
#define hipGetErrorString       cudaGetErrorString
#define hipGetLastError         cudaGetLastError
#define hipMemGetInfo           cudaMemGetInfo
#define EM_LAUNCH_BOUNDS        __launch_bounds__(256)
#define EM_LAUNCH_BOUNDS_GEMV   __launch_bounds__(256)
#define EM_SHFL(v, lane, w)     __shfl_sync(0xFFFFFFFFu, (v), (lane), (w))
#define EM_SHFL_XOR(v, off)     __shfl_xor_sync(0xFFFFFFFFu, (v), (off), 32)
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif

// ============================================================================
// 1. Format Descriptors, Expert Cache, Profiler & Native/.emns Registry
// ============================================================================
static constexpr char EMNS_MAGIC[8] = {'E','M','N','S','0','0','0','1'};

enum EmFormat : uint32_t {
    EM_FMT_FP32          = 0,
    EM_FMT_FP16          = 1,
    EM_FMT_BF16          = 2,
    EM_FMT_EM1D_Q4_G64   = 3,
    EM_FMT_EM1D_Q3_G64   = 4,
    EM_FMT_EM2D_K32_G128 = 5,
    EM_FMT_EM2D_K16_G128 = 6,
    EM_FMT_EM2D_K8_G128  = 7,
    EM_FMT_EM1D_Q5_G64   = 8,
    EM_FMT_EM1D_Q6_G64   = 9,
    EM_FMT_EM1D_Q8_G128  = 10,
};

struct EmFmtDesc {
    const char * pkeys[4];  // canonical: [0]=lo/q8, [1]=hi/null, [2]=scales, [3]=lut/null
    uint32_t     k_align;
    uint32_t     lo_div;    // bytes/row = K / lo_div
    uint32_t     hi_div;    // bytes/row = K / hi_div (0 if none)
    uint32_t     sc_div;    // scales/row = K / sc_div (each 2 bytes)
    uint32_t     lut_bytes; // bytes per expert in lut (0 if none)
    bool         is_2d;
    bool         dense_ok;
};

static inline const EmFmtDesc * em_fmt_desc(uint32_t fmt) {
    static const EmFmtDesc kQ4  = {{"lo4", nullptr, "scales", "lut"},  64,  2,  0,  64,  16*2, false, true };
    static const EmFmtDesc kQ3  = {{"lo2", "hi1",   "scales", "lut"},  64,  4,  8,  64,   8*2, false, false};
    static const EmFmtDesc k2D32= {{"lo4", "hi1",   "scales", "lut"}, 128,  4, 16, 128,  32*4, true,  false};
    static const EmFmtDesc k2D16= {{"lo4", nullptr, "scales", "lut"}, 128,  4,  0, 128,  16*4, true,  false};
    static const EmFmtDesc k2D8 = {{"lo2", "hi1",   "scales", "lut"}, 128,  8, 16, 128,   8*4, true,  false};
    static const EmFmtDesc kQ5  = {{"lo4", "hi1",   "scales", "lut"},  64,  2,  8,  64,  32*2, false, true };
    static const EmFmtDesc kQ6  = {{"lo4", "hi2",   "scales", "lut"},  64,  2,  4,  64,  64*2, false, true };
    static const EmFmtDesc kQ8  = {{"q8",  nullptr, "scales", nullptr},128, 1,  0, 128,     0, false, true };
    switch (fmt) {
        case EM_FMT_EM1D_Q4_G64:   return &kQ4;
        case EM_FMT_EM1D_Q3_G64:   return &kQ3;
        case EM_FMT_EM2D_K32_G128: return &k2D32;
        case EM_FMT_EM2D_K16_G128: return &k2D16;
        case EM_FMT_EM2D_K8_G128:  return &k2D8;
        case EM_FMT_EM1D_Q5_G64:   return &kQ5;
        case EM_FMT_EM1D_Q6_G64:   return &kQ6;
        case EM_FMT_EM1D_Q8_G128:  return &kQ8;
        default: return nullptr;
    }
}

static inline bool em_env_flag(const char * name, bool def = false) {
    const char * e = getenv(name);
    if (!e || !e[0]) return def;
    return (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'y' || e[0] == 'Y');
}

struct EmPlanePack {
    const void * p[4] = {nullptr, nullptr, nullptr, nullptr};
};

struct EmPlane {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    void *   d_ptr  = nullptr;
};

struct EmPerfZone {
    uint64_t calls = 0, tokens = 0, hits = 0, misses = 0, cpu_cold = 0, pcie_cold = 0, cold_bytes = 0;
    double   xcast_ms = 0, resolve_ms = 0, dma_ms = 0, kern_ms = 0, cpu_ms = 0, sync_ms = 0;
};

struct EmPerfProf {
    bool enabled = false;
    EmPerfZone z[2][4]; // [0]=decode(<=4), [1]=prefill(>4) x [Prelude, Core, Coda, MTP]
    int slots_sum[4] = {}, pinned_sum[4] = {}, tensors_cnt[4] = {};
    hipEvent_t ev[6] = {};
    bool ev_init = false;

    EmPerfProf() { enabled = em_env_flag("EMEANS_PERF_PROFILE", false); }
    void ensure_events() {
        if (!ev_init) {
            for (int i = 0; i < 6; ++i) (void)hipEventCreate(&ev[i]);
            ev_init = true;
        }
    }
    static int zone_of(const std::string & name) {
        if (name.rfind("blk.", 0) == 0) {
            int b = atoi(name.c_str() + 4);
            return (b < 12) ? 0 : (b < 28) ? 1 : (b < 40) ? 2 : 3;
        }
        return 0;
    }
    void dump() {
        if (!enabled) return;
        static const char * zn[4] = {"Prelude(L0-11)", "Core(L12-27)  ", "Coda(L28-39)  ", "MTP(L40)      "};
        fprintf(stderr, "\n================ [emeans-prof] PER-LAYER BOTTLENECK BREAKDOWN ================\n");
        for (int zi = 0; zi < 4; ++zi) {
            if (tensors_cnt[zi] > 0) {
                fprintf(stderr, "[emeans-prof] Cache %-14s: avg_slots=%.1f/256, avg_pinned=%.1f (tensors=%d)\n",
                        zn[zi], (double)slots_sum[zi]/tensors_cnt[zi], (double)pinned_sum[zi]/tensors_cnt[zi], tensors_cnt[zi]);
            }
        }
        for (int p = 0; p < 2; ++p) {
            EmPerfZone tot{};
            for (int zi = 0; zi < 4; ++zi) {
                const auto & s = z[p][zi];
                tot.calls += s.calls; tot.tokens += s.tokens; tot.hits += s.hits; tot.misses += s.misses;
                tot.cpu_cold += s.cpu_cold; tot.pcie_cold += s.pcie_cold; tot.cold_bytes += s.cold_bytes;
                tot.xcast_ms += s.xcast_ms; tot.resolve_ms += s.resolve_ms; tot.dma_ms += s.dma_ms;
                tot.kern_ms += s.kern_ms; tot.cpu_ms += s.cpu_ms; tot.sync_ms += s.sync_ms;
            }
            if (tot.calls == 0) continue;
            fprintf(stderr, "--- %s (calls=%llu) ---\n", p == 0 ? "DECODE (n_tokens<=4)" : "PREFILL (n_tokens>4)", (unsigned long long)tot.calls);
            auto pr = [&](const char * lbl, const EmPerfZone & s) {
                if (s.calls == 0) return;
                uint64_t lu = s.hits + s.misses;
                double hr = lu ? 100.0 * s.hits / lu : 0.0;
                double gb = s.cold_bytes / 1e9;
                double bw = (s.dma_ms > 0.01) ? (gb / (s.dma_ms * 1e-3)) : 0.0;
                fprintf(stderr, "[emeans-prof] %-14s | hit=%5.1f%% (%llu/%llu, cpu=%llu pcie=%llu) | cold=%.2fGB | xc=%5.1fms | res=%5.1fms | dma=%6.1fms(%4.1fGB/s) | krn=%6.1fms | cpu=%6.1fms | syn=%5.1fms\n",
                        lbl, hr, (unsigned long long)s.hits, (unsigned long long)lu,
                        (unsigned long long)s.cpu_cold, (unsigned long long)s.pcie_cold, gb,
                        s.xcast_ms, s.resolve_ms, s.dma_ms, bw, s.kern_ms, s.cpu_ms, s.sync_ms);
            };
            for (int zi = 0; zi < 4; ++zi) pr(zn[zi], z[p][zi]);
            pr("TOTAL         ", tot);
        }
        fprintf(stderr, "==============================================================================\n");
        fflush(stderr);
    }
    ~EmPerfProf() { dump(); }
};
static EmPerfProf & em_perf_prof() { static EmPerfProf p; return p; }

enum EmColdMode : uint8_t {
    EM_MODE_LRU         = 0, // Classic guarded GPU-LRU (both prefill & decode)
    EM_MODE_DIRECT_COLD = 1, // 100% GPU: static VRAM hot + direct PCIe cold
    EM_MODE_CPU_COLD    = 2, // Static VRAM hot + 100% Fused AVX2 CPU cold
    EM_MODE_HYBRID_COLD = 3, // Static VRAM hot + concurrent AVX2 CPU cold + GPU direct PCIe cold
    EM_MODE_SMART       = 4, // Default: Single-Wave Guarded GPU-LRU + Direct-Cold overflow (decode, HIP-Graph) + Zero-Pollute Pipelined DMA+AVX2 (prefill)
};

static EmColdMode em_global_cold_mode() {
    static const EmColdMode m = []() {
        if (em_env_flag("EMEANS_LEGACY_LRU", false))  return EM_MODE_LRU;
        if (em_env_flag("EMEANS_CPU_COLD", false))    return EM_MODE_CPU_COLD;
        if (em_env_flag("EMEANS_DIRECT_COLD", false)) return EM_MODE_DIRECT_COLD;
        if (em_env_flag("EMEANS_HYBRID_COLD", false)) return EM_MODE_HYBRID_COLD;
        return EM_MODE_SMART;
    }();
    return m;
}

static float em_cold_cpu_split(bool is_prefill) {
    static const float dec_split = []() {
        const char * e = getenv("EMEANS_COLD_SPLIT");
        if (e && e[0]) return std::max(0.0f, std::min(1.0f, (float)atof(e)));
        return 0.45f; // Matches measured 20.8 GB/s CPU + 25.1 GB/s PCIe = 46.0 GB/s combined
    }();
    static const float pf_split = []() {
        const char * e = getenv("EMEANS_PREFILL_CPU_SPLIT");
        if (e && e[0]) return std::max(0.0f, std::min(1.0f, (float)atof(e)));
        return 0.35f; // Low-cnt cold prefill experts on CPU AVX2 DDR4 overlapped with high-cnt GPU DMA!
    }();
    EmColdMode m = em_global_cold_mode();
    if (m == EM_MODE_CPU_COLD)    return 1.0f;
    if (m == EM_MODE_DIRECT_COLD) return 0.0f;
    return is_prefill ? pf_split : dec_split;
}

bool ggml_cuda_emeans_disable_graph() {
    if (em_perf_prof().enabled) return true;
    EmColdMode m = em_global_cold_mode();
    if (m == EM_MODE_CPU_COLD) return true;
    if (m == EM_MODE_HYBRID_COLD && em_cold_cpu_split(false) > 0.0f) return true;
    return false; // EM_MODE_SMART, EM_MODE_LRU, EM_MODE_DIRECT_COLD keep 100% HIP Graphs on decode!
}

struct EmExpertCache {
    static constexpr int MAX_USED = 64;
    int        n_experts      = 0;
    int        cache_slots    = 0;
    int        n_pinned       = 0;
    int        n_orig_experts = 0;
    EmColdMode mode           = EM_MODE_LRU;

    uint8_t *       h_backing       = nullptr;
    uint8_t *       d_host_backing  = nullptr;
    uint8_t *       d_cache         = nullptr;
    const uint8_t * h_plane_dptr[4] = {}; // canonical [0..3], GPU-accessible PCIe ptrs
    const uint8_t * h_plane_cpu[4]  = {}; // canonical [0..3], cached CPU DDR4 ptrs
    std::vector<uint8_t> h_cpu_fallback;  // only used if host buffer wasn't cached/mapped
    uint64_t        h_plane_off[4]  = {};
    uint64_t        d_plane_off[4]  = {};
    uint64_t        exp_bytes[4]    = {}; // 0 for unused canonical plane
    const int32_t * d_remap         = nullptr;
    const int32_t * h_remap         = nullptr;

    // CPU mirrors for hybrid cold-expert dispatch:
    //   >= 0: VRAM slot | -1: GPU Direct-Cold PCIe | -2: CPU Fused-Cold DDR4
    std::vector<int32_t>  h_exp_to_slot;
    std::vector<int32_t>  h_slot_to_exp;
    std::vector<uint64_t> h_slot_tick;
    uint64_t              h_tick = 0;

    // GPU-resident state (zero CPU sync for LRU/Direct modes)
    int32_t  * d_exp_to_slot = nullptr; // [n_experts] (decode split: >=0 VRAM, -1 PCIe, -2 CPU)
    int32_t  * d_e2s_gpu_all = nullptr; // [n_experts] (prefill split: >=0 VRAM, -1 PCIe)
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
        if (d_e2s_gpu_all) (void)hipFree(d_e2s_gpu_all);
        if (d_slot_to_exp) (void)hipFree(d_slot_to_exp);
        if (d_slot_tick)   (void)hipFree(d_slot_tick);
        if (d_tick)        (void)hipFree(d_tick);
        if (d_slot_ids)    (void)hipFree(d_slot_ids);
        if (d_miss_exp)    (void)hipFree(d_miss_exp);
        if (d_miss_slot)   (void)hipFree(d_miss_slot);
        if (d_n_misses)    (void)hipFree(d_n_misses);
        if (d_stats)       (void)hipFree(d_stats);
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
    EmTensor * canon_t = nullptr; // Single canonical LRU map for up/gate/down in EM_MODE_SMART!
    bool       fused_ok = false;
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

struct EmnsState {
    std::mutex mtx;
    bool loaded = false;
    std::string loaded_path;
    uint8_t * d_blob = nullptr;
    uint64_t data_bytes = 0;
    std::vector<uint8_t *> extra_blobs;
    std::vector<std::string> extra_paths;
    std::unordered_map<std::string, EmTensor> tensors;

    static constexpr size_t STUB_STRIDE = 64;
    static constexpr size_t MAX_STUBS   = 2048;
    ggml_backend_buffer_t stub_buf = nullptr;
    uint8_t * stub_base = nullptr;
    size_t stub_used = 0;
    std::unordered_map<const void *, const EmTensor *> ptr_map;
    std::unordered_map<const void *, std::unique_ptr<EmTensor>> native_tensors;
    std::unordered_map<const void *, const EmTensor *> native_ptr_map;
    std::unordered_map<int, EmLayerTriple> layer_triples;
};
static EmnsState & emns_state() { static EmnsState s; return s; }

// --- Minimal JSON manifest parser for legacy .emns sidecar ---
static void em_skip_ws(const char * s, size_t n, size_t & i) {
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}
static bool em_parse_str(const char * s, size_t n, size_t & i, std::string & out) {
    em_skip_ws(s, n, i);
    if (i >= n || s[i] != '"') return false;
    out.clear();
    for (++i; i < n && s[i] != '"'; ++i) {
        if (s[i] == '\\' && i + 1 < n) ++i;
        out.push_back(s[i]);
    }
    if (i >= n || s[i] != '"') return false;
    ++i;
    return true;
}
static bool em_parse_u64(const char * s, size_t n, size_t & i, uint64_t & out) {
    em_skip_ws(s, n, i);
    if (i >= n || s[i] < '0' || s[i] > '9') return false;
    uint64_t v = 0;
    while (i < n && s[i] >= '0' && s[i] <= '9') v = v * 10 + (uint64_t)(s[i++] - '0');
    out = v;
    return true;
}
static bool em_skip_val(const char * s, size_t n, size_t & i) {
    em_skip_ws(s, n, i);
    if (i >= n) return false;
    if (s[i] == '"') { std::string t; return em_parse_str(s, n, i, t); }
    if (s[i] == '{' || s[i] == '[') {
        char op = s[i], cl = (op == '{') ? '}' : ']';
        for (int d = 0; i < n; ) {
            if (s[i] == '"') { std::string t; if (!em_parse_str(s, n, i, t)) return false; continue; }
            if (s[i] == op) ++d; else if (s[i] == cl && --d == 0) { ++i; return true; }
            ++i;
        }
        return false;
    }
    while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    return true;
}
static bool em_parse_manifest(const std::string & json, std::unordered_map<std::string, EmTensor> & out) {
    const char * s = json.c_str(); const size_t n = json.size();
    size_t pos = json.find("\"tensors\"");
    if (pos == std::string::npos) return false;
    size_t i = pos + 9;
    em_skip_ws(s, n, i); if (i >= n || s[i++] != ':') return false;
    em_skip_ws(s, n, i); if (i >= n || s[i++] != '[') return false;
    while (i < n) {
        em_skip_ws(s, n, i);
        if (i < n && s[i] == ']') return true;
        if (i >= n || s[i++] != '{') return false;
        EmTensor t;
        while (i < n) {
            em_skip_ws(s, n, i);
            if (i < n && s[i] == '}') { ++i; break; }
            std::string k;
            if (!em_parse_str(s, n, i, k)) return false;
            em_skip_ws(s, n, i); if (i >= n || s[i++] != ':') return false;
            if (k == "name") { if (!em_parse_str(s, n, i, t.name)) return false; }
            else if (k == "fmt") { uint64_t v = 0; if (!em_parse_u64(s, n, i, v)) return false; t.fmt = (uint32_t)v; }
            else if (k == "hadamard") { uint64_t v = 0; if (!em_parse_u64(s, n, i, v)) return false; t.hadamard = (v != 0); }
            else if (k == "shape") {
                em_skip_ws(s, n, i); if (i >= n || s[i++] != '[') return false;
                while (i < n) {
                    em_skip_ws(s, n, i); if (s[i] == ']') { ++i; break; }
                    uint64_t d = 0; if (!em_parse_u64(s, n, i, d)) return false;
                    t.shape.push_back((int64_t)d);
                    em_skip_ws(s, n, i); if (i < n && s[i] == ',') ++i;
                }
            } else if (k == "planes") {
                em_skip_ws(s, n, i); if (i >= n || s[i++] != '{') return false;
                while (i < n) {
                    em_skip_ws(s, n, i); if (s[i] == '}') { ++i; break; }
                    std::string pk; EmPlane pl;
                    if (!em_parse_str(s, n, i, pk)) return false;
                    em_skip_ws(s, n, i); if (i >= n || s[i++] != ':') return false;
                    em_skip_ws(s, n, i); if (i >= n || s[i++] != '[') return false;
                    if (!em_parse_u64(s, n, i, pl.offset)) return false;
                    em_skip_ws(s, n, i); if (i >= n || s[i++] != ',') return false;
                    if (!em_parse_u64(s, n, i, pl.nbytes)) return false;
                    em_skip_ws(s, n, i); if (i >= n || s[i++] != ']') return false;
                    t.planes[pk] = pl;
                    em_skip_ws(s, n, i); if (i < n && s[i] == ',') ++i;
                }
            } else if (!em_skip_val(s, n, i)) return false;
            em_skip_ws(s, n, i); if (i < n && s[i] == ',') ++i;
        }
        out[t.name] = std::move(t);
        em_skip_ws(s, n, i); if (i < n && s[i] == ',') ++i;
    }
    return false;
}

static std::string map_gguf_to_emns(const char * gguf_name) {
    if (!gguf_name) return "";
    std::string g(gguf_name);
    if (g == "token_embd.weight") return "model.llm.embed.weight";
    if (g == "output.weight")     return "model.llm.unembed.weight";
    if (g.rfind("blk.", 0) != 0)  return "";
    size_t dot2 = g.find('.', 4);
    if (dot2 == std::string::npos) return "";
    std::string pfx = "model.llm.layers." + g.substr(4, dot2 - 4) + ".";
    std::string suf = g.substr(dot2 + 1);
    static const std::pair<const char *, const char *> tbl[] = {
        {"attn_q.weight", "attn.wq_du.weight"}, {"attn_k.weight", "attn.wk_dv.weight"},
        {"attn_v.weight", "attn.wv_dv.weight"}, {"attn_output.weight", "attn.wo_ud.weight"},
        {"attn_gate.weight", "attn.gate_attn.weight"}, {"attn_rel.weight", "attn.wr_du.weight"},
        {"ffn_gate_up_exps.weight", "mlp.experts.w13_weight"}, {"ffn_down_exps.weight", "mlp.experts.w2_weight"},
    };
    for (const auto & kv : tbl) if (suf == kv.first) return pfx + kv.second;
    const char * gc[4] = {"q", "k", "v", "ffn"}, * ec[4] = {"attn", "k", "v", "mlp"};
    for (int i = 0; i < 4; ++i) {
        std::string b = std::string("loop_") + gc[i] + "_ctrl_";
        if (suf == b + "down.weight")   return pfx + "controllers." + ec[i] + ".down_weight";
        if (suf == b + "gain.weight")   return pfx + "controllers." + ec[i] + ".gain_weight";
        if (suf == b + "forget.weight") return pfx + "controllers." + ec[i] + ".forget_weight";
    }
    return "";
}

static bool em_load_emns_file(const char * emns_path, bool is_extra) {
    if (!emns_path || !emns_path[0]) return false;
    try {
        auto & st = emns_state();
        std::lock_guard<std::mutex> lock(st.mtx);
        if (!is_extra && st.loaded && st.loaded_path == emns_path) return true;
        if (is_extra) {
            for (const auto & p : st.extra_paths) if (p == emns_path) return true;
        }
        FILE * f = fopen(emns_path, "rb");
        if (!f) return false;
        char magic[8]; uint64_t mlen = 0;
        if (fread(magic, 1, 8, f) != 8 || memcmp(magic, EMNS_MAGIC, 8) != 0 ||
            fread(&mlen, 8, 1, f) != 1 || mlen == 0 || mlen > (64ULL << 20)) { fclose(f); return false; }
        std::string mjson(mlen, '\0');
        if (fread(&mjson[0], 1, mlen, f) != mlen) { fclose(f); return false; }
        uint64_t data_base = (16 + mlen + 63ULL) & ~63ULL;
#if defined(_WIN32)
        _fseeki64(f, 0, SEEK_END); int64_t raw_size = _ftelli64(f); _fseeki64(f, (long long)data_base, SEEK_SET);
#else
        fseeko(f, 0, SEEK_END); int64_t raw_size = (int64_t)ftello(f); fseeko(f, (off_t)data_base, SEEK_SET);
#endif
        if (raw_size <= 0 || (uint64_t)raw_size <= data_base) { fclose(f); return false; }
        uint64_t data_bytes = (uint64_t)raw_size - data_base;
        std::unordered_map<std::string, EmTensor> parsed;
        if (!em_parse_manifest(mjson, parsed)) { fclose(f); return false; }
        for (const auto & kv : parsed)
            for (const auto & pk : kv.second.planes)
                if (pk.second.offset > data_bytes || pk.second.nbytes > data_bytes - pk.second.offset) { fclose(f); return false; }

        uint8_t * d_buf = nullptr;
        if (!is_extra && st.d_blob) { (void)hipFree(st.d_blob); st.d_blob = nullptr; }
        if (hipMalloc(&d_buf, data_bytes) != hipSuccess) { fclose(f); return false; }
        const size_t CHUNK = 64ULL << 20;
        std::vector<uint8_t> h_buf(CHUNK);
        for (uint64_t done = 0; done < data_bytes; ) {
            size_t want = (size_t)std::min<uint64_t>(data_bytes - done, CHUNK);
            if (fread(h_buf.data(), 1, want, f) != want ||
                hipMemcpy(d_buf + done, h_buf.data(), want, hipMemcpyHostToDevice) != hipSuccess) {
                (void)hipFree(d_buf); fclose(f); return false;
            }
            done += want;
        }
        fclose(f);
        for (auto & kv : parsed) {
            if (is_extra && !em_fmt_desc(kv.second.fmt)) continue;
            for (auto & pk : kv.second.planes) pk.second.d_ptr = d_buf + pk.second.offset;
            st.tensors[kv.first] = std::move(kv.second);
        }
        if (is_extra) { st.extra_blobs.push_back(d_buf); st.extra_paths.push_back(emns_path); }
        else { st.d_blob = d_buf; st.data_bytes = data_bytes; st.loaded_path = emns_path; st.ptr_map.clear(); st.stub_used = 0; }
        st.loaded = true;
        return true;
    } catch (...) { return false; }
}

extern "C" {

bool ggml_cuda_emeans_init(const char * emns_path)       { return em_load_emns_file(emns_path, false); }
#ifdef _WIN32
__declspec(dllexport)
#endif
bool ggml_cuda_emeans_init_extra(const char * emns_path) { return em_load_emns_file(emns_path, true); }

ggml_backend_buffer_t ggml_cuda_emeans_get_stub_buffer(ggml_backend_buffer_type_t buft) {
    auto & st = emns_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    if (!st.loaded) return nullptr;
    if (!st.stub_buf) {
        st.stub_buf = ggml_backend_buft_alloc_buffer(buft, EmnsState::MAX_STUBS * EmnsState::STUB_STRIDE);
        if (!st.stub_buf) return nullptr;
        ggml_backend_buffer_set_usage(st.stub_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        st.stub_base = (uint8_t *)ggml_backend_buffer_get_base(st.stub_buf);
    }
    return st.stub_buf;
}

void * ggml_cuda_emeans_bind_tensor(const char * gguf_name, int64_t ne0, int64_t ne1, int64_t ne2) {
    auto & st = emns_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    if (!st.loaded || !st.stub_base) return nullptr;
    std::string ename = map_gguf_to_emns(gguf_name);
    auto it = ename.empty() ? st.tensors.end() : st.tensors.find(ename);
    if (it == st.tensors.end() && gguf_name) it = st.tensors.find(std::string(gguf_name));
    if (it == st.tensors.end()) return nullptr;
    const EmTensor & em = it->second;
    const EmFmtDesc * d = em_fmt_desc(em.fmt);
    if (!d || ne0 <= 0 || (ne0 % d->k_align) != 0) return nullptr;
    if (em.shape.size() == 2 && !d->dense_ok) return nullptr;

    auto has_pl = [&](const char * k, uint64_t min_b) {
        const EmPlane * pl = em.plane(k);
        return pl && pl->d_ptr && pl->nbytes >= min_b;
    };
    const bool has_remap = (em.shape.size() == 3 && em.plane("remap") != nullptr);
    const int64_t eff_ne2 = has_remap ? em.shape[0] : ne2;
    if (has_remap && (eff_ne2 <= 0 || eff_ne2 > ne2 || !has_pl("remap", (uint64_t)ne2 * 4))) return nullptr;
    const uint64_t rows = (uint64_t)ne1 * (uint64_t)eff_ne2, k = (uint64_t)ne0;
    if (!has_pl(d->pkeys[0], rows * (k / d->lo_div))) return nullptr;
    if (d->pkeys[1] && !has_pl(d->pkeys[1], rows * (k / d->hi_div))) return nullptr;
    if (!has_pl(d->pkeys[2], rows * (k / d->sc_div) * 2)) return nullptr;
    if (d->pkeys[3] && !has_pl(d->pkeys[3], (uint64_t)eff_ne2 * d->lut_bytes)) return nullptr;

    if (em.shape.size() == 2 && (em.shape[0] != ne1 || em.shape[1] != ne0 || ne2 != 1)) return nullptr;
    if (em.shape.size() == 3 && ((!has_remap && em.shape[0] != ne2) || em.shape[1] != ne1 || em.shape[2] != ne0)) return nullptr;
    if (st.stub_used >= EmnsState::MAX_STUBS) return nullptr;
    void * stub = st.stub_base + (st.stub_used++) * EmnsState::STUB_STRIDE;
    st.ptr_map[stub] = &em;
    return stub;
}

bool ggml_cuda_emeans_is_stub(const void * ptr) {
    auto & st = emns_state();
    if (!st.loaded || !ptr || !st.stub_base) return false;
    const uint8_t * p = (const uint8_t *)ptr;
    return p >= st.stub_base && p < st.stub_base + EmnsState::MAX_STUBS * EmnsState::STUB_STRIDE;
}

size_t ggml_cuda_emeans_copy_raw_tensor(const char * gguf_name, float * dst_f32, size_t max_elems, int loop_start) {
    if (!gguf_name || !dst_f32 || max_elems == 0) return 0;
    auto & st = emns_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    if (!st.loaded) return 0;
    auto get_raw = [&](const std::string & en, const EmTensor ** oem, const EmPlane ** opl) -> bool {
        auto it = st.tensors.find(en);
        if (it == st.tensors.end() || it->second.fmt != EM_FMT_FP32) return false;
        const EmPlane * pl = it->second.plane("data");
        if (!pl || !pl->d_ptr || pl->nbytes == 0 || (pl->nbytes & 3u)) return false;
        *oem = &it->second; *opl = pl; return true;
    };
    auto copy_dir = [&](const std::string & en) -> size_t {
        const EmTensor * em = nullptr; const EmPlane * pl = nullptr;
        if (!get_raw(en, &em, &pl)) return 0;
        size_t ne = (size_t)(pl->nbytes / 4);
        if (ne > max_elems || hipMemcpy(dst_f32, pl->d_ptr, pl->nbytes, hipMemcpyDeviceToHost) != hipSuccess) return 0;
        return ne;
    };
    std::string g(gguf_name);
    if (g == "output_norm.weight")      return copy_dir("model.llm.norm.weight");
    if (g == "output_res_query.weight") return copy_dir("model.llm.attn_res.output_query");
    if (g == "token_embd_norm.weight")  return copy_dir("model.llm.embed_norm.weight");
    if (g.rfind("blk.", 0) == 0) {
        size_t dot2 = g.find('.', 4);
        if (dot2 != std::string::npos) {
            std::string idx = g.substr(4, dot2 - 4), suf = g.substr(dot2 + 1);
            int bid = atoi(idx.c_str());
            std::string pfx = "model.llm.layers." + idx + ".";
            if (suf == "loop_msg_query.weight" && bid >= loop_start && loop_start >= 0) {
                const EmTensor * eq = nullptr, * ek = nullptr; const EmPlane * pq = nullptr, * pk = nullptr;
                if (!get_raw("model.llm.middle_cycle_cross_pass_queries", &eq, &pq) ||
                    !get_raw("model.llm.middle_cycle_cross_pass_kv_queries", &ek, &pk)) return 0;
                int64_t i = bid - loop_start;
                if (eq->shape.size() != 2 || 2 * i + 1 >= eq->shape[0]) return 0;
                size_t D = (size_t)eq->shape[1], rb = D * 4;
                if (4 * D > max_elems || (size_t)(2 * i + 2) * rb > pq->nbytes || (size_t)(2 * i + 2) * rb > pk->nbytes) return 0;
                const uint8_t * qb = (const uint8_t *)pq->d_ptr, * kb = (const uint8_t *)pk->d_ptr;
                if (hipMemcpy(dst_f32 + 0*D, qb + (2*i)*rb, rb, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(dst_f32 + 1*D, kb + (2*i)*rb, rb, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(dst_f32 + 2*D, kb + (2*i+1)*rb, rb, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(dst_f32 + 3*D, qb + (2*i+1)*rb, rb, hipMemcpyDeviceToHost) != hipSuccess) return 0;
                return 4 * D;
            }
            if (suf == "attn_k_conv.weight" || suf == "attn_v_conv.weight") {
                const char * c = (suf == "attn_k_conv.weight") ? "k" : "v";
                if (size_t got = copy_dir(pfx + "attn." + c + "_sconv.weight"); got > 0) return got;
                const EmTensor * em = nullptr; const EmPlane * pl = nullptr;
                if (!get_raw(pfx + "attn." + c + "_sconv.static_w", &em, &pl) || em->shape.size() != 2) return 0;
                size_t K = (size_t)em->shape[0], C = (size_t)em->shape[1], ne = K * C;
                if (!ne || ne > max_elems || ne * 4 != pl->nbytes) return 0;
                std::vector<float> tmp(ne);
                if (hipMemcpy(tmp.data(), pl->d_ptr, pl->nbytes, hipMemcpyDeviceToHost) != hipSuccess) return 0;
                for (size_t ci = 0; ci < C; ++ci) for (size_t ki = 0; ki < K; ++ki) dst_f32[ci*K+ki] = tmp[(K-1-ki)*C+ci];
                return ne;
            }
            if (suf == "attn_rel_bias.weight") {
                const EmTensor * em = nullptr; const EmPlane * pl = nullptr;
                if (!get_raw(pfx + "attn.rel_logits_proj.proj", &em, &pl) || em->shape.size() != 2) return 0;
                size_t R = (size_t)em->shape[0], C = (size_t)em->shape[1], ne = R * C;
                if (!ne || ne > max_elems || ne * 4 != pl->nbytes) return 0;
                std::vector<float> tmp(ne);
                if (hipMemcpy(tmp.data(), pl->d_ptr, pl->nbytes, hipMemcpyDeviceToHost) != hipSuccess) return 0;
                for (size_t ci = 0; ci < C; ++ci) for (size_t ri = 0; ri < R; ++ri) dst_f32[ci*R+ri] = tmp[ri*C+ci];
                return ne;
            }
            if (suf == "attn_res_query.weight") return (bid >= 1) ? copy_dir("model.llm.attn_res.attn_queries." + std::to_string(bid - 1)) : 0;
            if (suf == "ffn_res_query.weight")  return copy_dir("model.llm.attn_res.mlp_queries." + idx);
            static const std::pair<const char *, const char *> rmap[] = {
                {"attn_norm.weight", "attn_norm.weight"}, {"attn_q_inp_norm.weight", "q_input_norm.weight"},
                {"attn_k_inp_norm.weight", "k_input_norm.weight"}, {"attn_v_inp_norm.weight", "v_input_norm.weight"},
                {"ffn_norm.weight", "mlp_norm.weight"}, {"exp_probs_b.bias", "mlp.gate.bias"},
                {"ffn_gate_inp.weight", "mlp.gate.weight"}, {"attn_post_conv.weight", "attn_sconv.weight"},
                {"ffn_post_conv.weight", "mlp_sconv.weight"}, {"attn_q_clip.weight", "attn.q_l2_clip.scale"},
                {"attn_rel_clip.weight", "attn.rel_l2_clip.scale"}, {"attn_sink_proj.weight", "attn.attn_sink_proj.weight"},
                {"attn_k_conv_proj.weight", "attn.k_sconv.weight_proj"}, {"attn_v_conv_proj.weight", "attn.v_sconv.weight_proj"},
            };
            for (const auto & kv : rmap) if (suf == kv.first) return copy_dir(pfx + kv.second);
        }
    }
    return copy_dir(g);
}

bool ggml_cuda_emeans_register_native(
        const char * name, int ggml_type_id, const void * data_ptr,
        int64_t ne0, int64_t ne1, int64_t ne2,
        const void * lut_ptr, const void * remap_ptr, int64_t n_orig_experts,
        bool hadamard) {
    if (!name || !data_ptr || ne0 <= 0 || ne1 <= 0 || ne2 <= 0 || n_orig_experts <= 0) return false;
    uint32_t fmt = 0;
    switch ((enum ggml_type) ggml_type_id) {
        case GGML_TYPE_EM1D_Q4:  fmt = EM_FMT_EM1D_Q4_G64;   break;
        case GGML_TYPE_EM1D_Q3:  fmt = EM_FMT_EM1D_Q3_G64;   break;
        case GGML_TYPE_EM2D_K32: fmt = EM_FMT_EM2D_K32_G128; break;
        case GGML_TYPE_EM2D_K16: fmt = EM_FMT_EM2D_K16_G128; break;
        case GGML_TYPE_EM2D_K8:  fmt = EM_FMT_EM2D_K8_G128;  break;
        case GGML_TYPE_EM1D_Q5:  fmt = EM_FMT_EM1D_Q5_G64;   break;
        case GGML_TYPE_EM1D_Q6:  fmt = EM_FMT_EM1D_Q6_G64;   break;
        case GGML_TYPE_EM1D_Q8:  fmt = EM_FMT_EM1D_Q8_G128;  break;
        default: return false;
    }
    const EmFmtDesc * d = em_fmt_desc(fmt);
    if (!d || (d->lut_bytes > 0 && !lut_ptr) || (ne0 % d->k_align) != 0) return false;

    auto em = std::make_unique<EmTensor>();
    em->name = name;
    em->fmt  = fmt;
    em->hadamard = hadamard;
    em->n_orig_experts = n_orig_experts;
    em->shape = (ne2 > 1 || remap_ptr) ? std::vector<int64_t>{ne2, ne1, ne0} : std::vector<int64_t>{ne1, ne0};
    if (strncmp(name, "blk.", 4) == 0) {
        em->blk_id = atoi(name + 4);
        if (strstr(name, "ffn_up_exps"))   em->role = 1;
        if (strstr(name, "ffn_gate_exps")) em->role = 2;
        if (strstr(name, "ffn_down_exps")) em->role = 3;
    }

    const uint8_t * base = reinterpret_cast<const uint8_t *>(data_ptr);
    const uint64_t rows = (uint64_t)ne1 * (uint64_t)ne2, k = (uint64_t)ne0;
    uint64_t off = 0;
    auto add_pl = [&](const char * key, uint64_t nb) {
        em->planes[key] = { off, nb, const_cast<uint8_t *>(base + off) };
        off += nb;
    };
    add_pl(d->pkeys[0], rows * (k / d->lo_div));
    if (d->pkeys[1]) add_pl(d->pkeys[1], rows * (k / d->hi_div));
    add_pl(d->pkeys[2], rows * (k / d->sc_div) * 2);
    if (d->pkeys[3]) em->planes[d->pkeys[3]] = { 0, (uint64_t)ne2 * d->lut_bytes, const_cast<void *>(lut_ptr) };
    if (remap_ptr)   em->planes["remap"]     = { 0, (uint64_t)n_orig_experts * 4, const_cast<void *>(remap_ptr) };

    const double cache_ratio = []() {
        const char * r = getenv("EMEANS_EXPERT_CACHE_RATIO_RESOLVED");
        const char * e = (r && r[0]) ? r : getenv("EMEANS_EXPERT_CACHE_RATIO");
        if (!e || !e[0] || strcmp(e, "auto") == 0 || strcmp(e, "AUTO") == 0) return 0.0;
        double v = atof(e);
        if (v <= 0.0 || v >= 1.0) return 0.0;
        return std::max(0.10, std::min(0.95, v));
    }();

    if (cache_ratio > 0.0 && ne2 >= 16 && ne2 <= 512) {
        double eff_ratio = cache_ratio;
        const char * loop_env = getenv("EMEANS_LOOP_ADAPTER");
        if (loop_env && loop_env[0] && em->blk_id >= 0 && em->blk_id < 40) {
            int depth = 3;
            if (const char * de = getenv("EMEANS_LOOP_DEPTH"); de && de[0]) depth = std::max(2, std::min(3, atoi(de)));
            double w_core = (double)depth;
            if (const char * be = getenv("EMEANS_LOOP_CACHE_BIAS"); be && be[0]) {
                double bv = atof(be); if (bv >= 1.0 && bv <= 10.0) w_core = bv;
            }
            // Budget-conserving core priority (fixes Invariant I-P4!)
            eff_ratio = em_loop_layer_cache_ratio(cache_ratio, em->blk_id, 40, 12, 28, w_core);
        }
        int c_slots = std::max(16, std::min(512, (int)((double)ne2 * eff_ratio + 0.5)));
        if (c_slots < (int)ne2) {
            auto c = std::make_unique<EmExpertCache>();
            c->n_experts = (int)ne2;
            c->cache_slots = c_slots;
            c->n_orig_experts = (int)n_orig_experts;

            uint64_t h_total = 0, d_total = 0;
            bool ok_pl = true;
            for (int p = 0; p < 4; ++p) {
                if (!d->pkeys[p]) { c->exp_bytes[p] = 0; continue; }
                const EmPlane * pl = em->plane(d->pkeys[p]);
                if (!pl || pl->nbytes == 0 || (pl->nbytes % (uint64_t)ne2) != 0) { ok_pl = false; break; }
                c->exp_bytes[p] = pl->nbytes / (uint64_t)ne2;
                if ((c->exp_bytes[p] & 15ULL) != 0) { ok_pl = false; break; }
                c->h_plane_off[p] = h_total;
                c->d_plane_off[p] = d_total;
                h_total += pl->nbytes;
                d_total += c->exp_bytes[p] * (uint64_t)c_slots;
            }

            if (ok_pl) {
                void * d_md = nullptr, * d_ml = nullptr, * d_mr = nullptr;
                bool zc_host =
                    (hipHostGetDevicePointer(&d_md, const_cast<void *>(data_ptr), 0) == hipSuccess) &&
                    (!lut_ptr   || hipHostGetDevicePointer(&d_ml, const_cast<void *>(lut_ptr),   0) == hipSuccess) &&
                    (!remap_ptr || hipHostGetDevicePointer(&d_mr, const_cast<void *>(remap_ptr), 0) == hipSuccess) &&
                    (((uintptr_t)d_md & 15ULL) == 0) && (!lut_ptr || ((uintptr_t)d_ml & 15ULL) == 0);
                if (!zc_host) (void)hipGetLastError();

                const EmColdMode gm = em_global_cold_mode();
                const EmColdMode mode = (gm == EM_MODE_SMART || gm == EM_MODE_LRU || gm == EM_MODE_DIRECT_COLD)
                    ? gm
                    : ((fmt == EM_FMT_EM1D_Q6_G64 || fmt == EM_FMT_EM1D_Q4_G64) ? gm : EM_MODE_SMART);
                c->mode = mode;

                hipError_t e = hipSuccess;
                if (!zc_host) {
                    e = hipHostMalloc((void **)&c->h_backing, (size_t)h_total, hipHostMallocMapped);
                    if (e == hipSuccess) e = hipHostGetDevicePointer((void **)&c->d_host_backing, c->h_backing, 0);
                }
                const int miss_cap = std::max(EmExpertCache::MAX_USED, c_slots);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_cache,       (size_t)d_total);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_exp_to_slot, (size_t)ne2 * 4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_e2s_gpu_all, (size_t)ne2 * 4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_slot_to_exp, (size_t)c_slots * 4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_slot_tick,   (size_t)c_slots * 8);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_tick,        8);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_slot_ids,    EmExpertCache::MAX_USED * 4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_miss_exp,    (size_t)miss_cap * 4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_miss_slot,   (size_t)miss_cap * 4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_n_misses,    4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_stats,       16);

                if (e == hipSuccess) {
                    static std::once_flag prof_once;
                    static std::unordered_map<int, std::vector<int>> prof_by_layer;
                    static bool prof_from_builtin = false;
                    std::call_once(prof_once, []() {
                        const char * ppath = getenv("EMEANS_EXPERT_PROFILE");
                        if (ppath && ppath[0]) {
                            if (strcmp(ppath, "none") == 0 || strcmp(ppath, "off") == 0 || strcmp(ppath, "0") == 0) {
                                fprintf(stderr, "[emeans] expert profile disabled via EMEANS_EXPERT_PROFILE=%s\n", ppath);
                                return;
                            }
                            FILE * fp = fopen(ppath, "r");
                            if (!fp) return;
                            std::unordered_map<int, std::vector<std::pair<uint64_t, int>>> raw;
                            int lay = 0, eid = 0; unsigned long long cnt = 0;
                            while (fscanf(fp, "%d %d %llu", &lay, &eid, &cnt) == 3) raw[lay].push_back({(uint64_t)cnt, eid});
                            fclose(fp);
                            for (auto & kv : raw) {
                                std::sort(kv.second.begin(), kv.second.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
                                std::vector<int> ids; ids.reserve(kv.second.size());
                                for (const auto & it : kv.second) ids.push_back(it.second);
                                prof_by_layer[kv.first] = std::move(ids);
                            }
                            fprintf(stderr, "[emeans] loaded expert profile '%s' (%zu layers)\n", ppath, prof_by_layer.size());
                        } else {
                            prof_from_builtin = true;
                            for (int l = 0; l < EMEANS_DEFAULT_QWEN4_PROFILE_LAYERS; ++l) {
                                std::vector<int> ids(EMEANS_DEFAULT_QWEN4_PROFILE_EXPERTS);
                                for (int e = 0; e < EMEANS_DEFAULT_QWEN4_PROFILE_EXPERTS; ++e) {
                                    ids[e] = (int) EMEANS_DEFAULT_QWEN4_PROFILE[l][e];
                                }
                                prof_by_layer[l] = std::move(ids);
                            }
                            fprintf(stderr, "[emeans] using built-in Qwen4 expert profile (%d layers; override via EMEANS_EXPERT_PROFILE)\n",
                                    EMEANS_DEFAULT_QWEN4_PROFILE_LAYERS);
                        }
                    });

                    auto it_p = prof_by_layer.find(em->blk_id);
                    const bool builtin_match = !prof_from_builtin || (n_orig_experts == EMEANS_DEFAULT_QWEN4_PROFILE_EXPERTS);
                    const std::vector<int> * prof_ptr = (builtin_match && it_p != prof_by_layer.end() && !it_p->second.empty()) ? &it_p->second : nullptr;
                    auto init_exps = em_build_init_exps(prof_ptr, reinterpret_cast<const int32_t *>(remap_ptr),
                                                        (int)n_orig_experts, (int)ne2, c_slots);

                    int n_pinned = 0;
                    if (mode == EM_MODE_LRU || mode == EM_MODE_SMART) {
                        if (prof_ptr && c_slots > 16) {
                            // Pass 4a: the BUILT-IN default profile must not auto-pin slots (0.70 => 78/112 pinned
                            // left only 34 dynamic LRU slots = -2.4..-3.8 t/s MTP-2 regression). Built-in profile is
                            // now a warm-start PRELOAD only (pin_ratio 0.0 => 100% dynamic LRU); an explicit
                            // EMEANS_EXPERT_PIN_RATIO is always honored, and external profile files keep 0.70.
                            const char * pe = getenv("EMEANS_EXPERT_PIN_RATIO");
                            const bool pin_env = (pe && pe[0]);
                            double pr = prof_from_builtin ? 0.0 : 0.70;
                            if (pin_env) { const double v = atof(pe); if (v >= 0.0 && v <= 0.95) pr = v; }
                            n_pinned = (pr > 0.0) ? std::max(0, std::min(c_slots - 16, (int)((double)c_slots * pr + 0.5))) : 0;
                            const char * pin_src = pin_env ? "EMEANS_EXPERT_PIN_RATIO"
                                                : (prof_from_builtin ? "builtin profile = warm-start preload only"
                                                                     : "external profile default");
                            static std::mutex pin_log_mu;
                            static std::vector<std::pair<int, int>> pin_logged;
                            std::lock_guard<std::mutex> lk(pin_log_mu);
                            bool seen = false;
                            for (const auto & kv : pin_logged) if (kv.first == c_slots && kv.second == n_pinned) { seen = true; break; }
                            if (!seen && pin_logged.size() < 8) {
                                pin_logged.emplace_back(c_slots, n_pinned);
                                fprintf(stderr, "[emeans] LRU cache: %d slots, %d pinned (pin_ratio=%.2f, %s) => %d dynamic LRU slots\n",
                                        c_slots, n_pinned, pr, pin_src, c_slots - n_pinned);
                            }
                        } else if (const char * pe2 = getenv("EMEANS_EXPERT_PIN_RATIO"); pe2 && pe2[0]) {
                            static std::once_flag pin_warn_once;
                            std::call_once(pin_warn_once, []() {
                                fprintf(stderr, "[emeans] EMEANS_EXPERT_PIN_RATIO ignored: no matching expert profile\n");
                            });
                        }
                    } else {
                        n_pinned = c_slots;
                    }
                    c->n_pinned = n_pinned;

                    // Bind canonical host CPU + GPU-mapped pointers (ZERO 24 GB duplicate RAM copy!)
                    for (int p = 0; p < 4; ++p) {
                        if (!c->exp_bytes[p]) continue;
                        const EmPlane * pl = em->plane(d->pkeys[p]);
                        const uint8_t * src_h = nullptr;
                        if (zc_host) {
                            c->h_plane_cpu[p]  = reinterpret_cast<const uint8_t *>(pl->d_ptr);
                            c->h_plane_dptr[p] = (p == 3)
                                ? reinterpret_cast<const uint8_t *>(d_ml)
                                : (reinterpret_cast<const uint8_t *>(d_md) + pl->offset);
                            src_h = c->h_plane_cpu[p];
                        } else {
                            c->h_plane_cpu[p]  = c->h_backing + c->h_plane_off[p];
                            c->h_plane_dptr[p] = c->d_host_backing + c->h_plane_off[p];
                            (void)hipMemcpy(c->h_backing + c->h_plane_off[p], pl->d_ptr, (size_t)pl->nbytes, hipMemcpyDefault);
                            src_h = c->h_plane_cpu[p];
                        }
                        for (int s = 0; s < c_slots; ++s) {
                            (void)hipMemcpy(c->d_cache + c->d_plane_off[p] + (uint64_t)s * c->exp_bytes[p],
                                            src_h + (uint64_t)init_exps[(size_t)s] * c->exp_bytes[p],
                                            (size_t)c->exp_bytes[p], hipMemcpyHostToDevice);
                        }
                    }
                    c->d_remap = zc_host ? reinterpret_cast<const int32_t *>(d_mr) : reinterpret_cast<const int32_t *>(remap_ptr);
                    c->h_remap = reinterpret_cast<const int32_t *>(remap_ptr);

                    // Initialize slot tables: VRAM slots >= 0; cold experts split between -1 (GPU PCIe) & -2 (CPU AVX2)
                    std::vector<int32_t> h_e2s((size_t)ne2, -1);
                    std::vector<int32_t> h_e2s_gpu((size_t)ne2, -1);
                    std::vector<int32_t> h_s2e((size_t)c_slots, -1);
                    std::vector<uint64_t> h_stk((size_t)c_slots, 0);
                    uint64_t tick = 0;
                    for (int s = 0; s < c_slots; ++s) {
                        int e_id = init_exps[(size_t)s];
                        h_e2s[(size_t)e_id]     = s;
                        h_e2s_gpu[(size_t)e_id] = s;
                        h_s2e[(size_t)s]        = e_id;
                        h_stk[(size_t)s]        = ++tick;
                    }
                    if (mode == EM_MODE_CPU_COLD || mode == EM_MODE_HYBRID_COLD) {
                        const float split = em_cold_cpu_split(false);
                        int cold_idx = 0, cold_tot = (int)ne2 - c_slots;
                        int cpu_target = (int)std::lround((double)cold_tot * (double)split);
                        // Deterministic interleaved assignment by expert rank/ID so up/gate/down match 100%!
                        for (int e_id = 0; e_id < (int)ne2; ++e_id) {
                            if (h_e2s[(size_t)e_id] >= 0) continue;
                            // Bresenham-style even distribution across expert IDs
                            const bool to_cpu = (cpu_target > 0) && (((cold_idx + 1) * cpu_target / std::max(1, cold_tot)) > (cold_idx * cpu_target / std::max(1, cold_tot)));
                            h_e2s[(size_t)e_id] = to_cpu ? -2 : -1;
                            cold_idx++;
                        }
                    }

                    c->h_exp_to_slot = h_e2s;
                    c->h_slot_to_exp = h_s2e;
                    c->h_slot_tick   = h_stk;
                    c->h_tick = tick;

                    uint64_t z2[2] = {0, 0};
                    (void)hipMemcpy(c->d_exp_to_slot, h_e2s.data(),     h_e2s.size() * 4,     hipMemcpyHostToDevice);
                    (void)hipMemcpy(c->d_e2s_gpu_all, h_e2s_gpu.data(), h_e2s_gpu.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(c->d_slot_to_exp, h_s2e.data(),     h_s2e.size() * 4,     hipMemcpyHostToDevice);
                    (void)hipMemcpy(c->d_slot_tick,   h_stk.data(),     h_stk.size() * 8,     hipMemcpyHostToDevice);
                    (void)hipMemcpy(c->d_tick,        &tick,            8,                    hipMemcpyHostToDevice);
                    (void)hipMemcpy(c->d_stats,       z2,               16,                   hipMemcpyHostToDevice);

                    int zi = EmPerfProf::zone_of(em->name);
                    auto & pp = em_perf_prof();
                    pp.slots_sum[zi] += c_slots; pp.pinned_sum[zi] += n_pinned; pp.tensors_cnt[zi]++;
                    em->cache = std::move(c);
                } else {
                    (void)hipGetLastError();
                }
            }
        }
    }

    auto & st = emns_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    EmTensor * raw = em.get();
    st.native_tensors[data_ptr] = std::move(em);
    st.native_ptr_map[data_ptr] = raw;

    // Link sibling up/gate/down MoE tensors for fused zero-stall CPU cold execution
    if (raw->blk_id >= 0 && raw->role >= 1 && raw->role <= 3) {
        auto & tr = st.layer_triples[raw->blk_id];
        if (raw->role == 1) tr.up   = raw;
        if (raw->role == 2) tr.gate = raw;
        if (raw->role == 3) tr.down = raw;
        if (tr.up && tr.gate && tr.down && tr.up->cache && tr.gate->cache && tr.down->cache) {
            const auto & cu = *tr.up->cache, & cg = *tr.gate->cache, & cd = *tr.down->cache;
            tr.smart_ok = (cu.n_experts == cg.n_experts && cu.n_experts == cd.n_experts) &&
                          (cu.cache_slots == cg.cache_slots && cu.cache_slots == cd.cache_slots) &&
                          (cu.n_pinned == cg.n_pinned && cu.n_pinned == cd.n_pinned) &&
                          (cu.h_exp_to_slot == cg.h_exp_to_slot && cu.h_exp_to_slot == cd.h_exp_to_slot);
            tr.fused_ok = tr.smart_ok &&
                          (tr.up->fmt == tr.gate->fmt && tr.up->fmt == tr.down->fmt) &&
                          (tr.up->fmt == EM_FMT_EM1D_Q6_G64 || tr.up->fmt == EM_FMT_EM1D_Q4_G64) &&
                          (!tr.up->is_w13 && !tr.gate->is_w13 && !tr.down->is_w13) &&
                          (tr.up->shape.size() == 3 && tr.down->shape.size() == 3) &&
                          (tr.up->shape[1] == tr.gate->shape[1] && tr.up->shape[1] == tr.down->shape[2]) &&
                          (tr.up->shape[2] == tr.gate->shape[2] && tr.up->shape[2] == tr.down->shape[1]);
        }
    }
    return true;
}

} // extern "C"

static inline const EmTensor * emns_lookup(const ggml_tensor * src0) {
    if (!src0 || !src0->data) return nullptr;
    auto & st = emns_state();
    if (ggml_is_emeans_type(src0->type)) {
        auto it = st.native_ptr_map.find(src0->data);
        return (it == st.native_ptr_map.end()) ? nullptr : it->second;
    }
    if (!st.loaded || !st.stub_base) return nullptr;
    const uint8_t * p = (const uint8_t *)src0->data;
    if (p < st.stub_base || p >= st.stub_base + EmnsState::MAX_STUBS * EmnsState::STUB_STRIDE) return nullptr;
    auto it = st.ptr_map.find(src0->data);
    return (it == st.ptr_map.end()) ? nullptr : it->second;
}

// ============================================================================
// 2. Unified Wave32 / Warp32 EmCodec<Fmt> + Templated GPU Kernels
// ============================================================================
#ifdef GGML_USE_HIP
typedef _Float16 em_f16x2_t __attribute__((ext_vector_type(2)));
typedef float em_gacc_t;
static __device__ __forceinline__ em_gacc_t em_gacc_zero() { return 0.0f; }
static __device__ __forceinline__ em_gacc_t em_gacc_fdot2(uint32_t a, uint32_t b, em_gacc_t acc) {
    union { uint32_t u; em_f16x2_t v; } ua{a}, ub{b};
#if !defined(__gfx1010__) && !defined(__gfx1011__) && !defined(__gfx1012__) && !defined(__gfx900__) && !defined(__gfx906__)
    return __builtin_amdgcn_fdot2(ua.v, ub.v, acc, false);
#else
    return fmaf((float)ua.v[0], (float)ub.v[0], fmaf((float)ua.v[1], (float)ub.v[1], acc));
#endif
}
static __device__ __forceinline__ float em_gacc_to_f32(em_gacc_t acc) { return acc; }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
typedef __half2 em_gacc_t;
static __device__ __forceinline__ em_gacc_t em_gacc_zero() { return __float2half2_rn(0.0f); }
static __device__ __forceinline__ em_gacc_t em_gacc_fdot2(uint32_t a, uint32_t b, em_gacc_t acc) {
    __half2 ha, hb; memcpy(&ha, &a, 4); memcpy(&hb, &b, 4); return __hfma2(ha, hb, acc);
}
static __device__ __forceinline__ float em_gacc_to_f32(em_gacc_t acc) {
    float2 f = __half22float2(acc); return f.x + f.y;
}
#else
typedef float em_gacc_t;
static __device__ __forceinline__ em_gacc_t em_gacc_zero() { return 0.0f; }
static __device__ __forceinline__ em_gacc_t em_gacc_fdot2(uint32_t a, uint32_t b, em_gacc_t acc) {
    __half2 ha, hb; memcpy(&ha, &a, 4); memcpy(&hb, &b, 4);
    float2 fa = __half22float2(ha), fb = __half22float2(hb);
    return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
}
static __device__ __forceinline__ float em_gacc_to_f32(em_gacc_t acc) { return acc; }
#endif

static __device__ __forceinline__ uint32_t em_pack_h16(uint32_t lo, uint32_t hi) { return (lo & 0xFFFFu) | (hi << 16); }
static __device__ __forceinline__ int em_i8_at(uint32_t w, int i) { return (int)(int8_t)((w >> (i * 8)) & 0xFFu); }
static __device__ __forceinline__ uint32_t em_f2_to_h2_u32(float a, float b) {
    __half2 h2 = __halves2half2(__float2half(a), __float2half(b));
    uint32_t u; memcpy(&u, &h2, 4); return u;
}
static __device__ __forceinline__ float em_wave32_sum(float v) {
    v += EM_SHFL_XOR(v, 16); v += EM_SHFL_XOR(v, 8); v += EM_SHFL_XOR(v, 4);
    v += EM_SHFL_XOR(v, 2);  v += EM_SHFL_XOR(v, 1); return v;
}
static __device__ __forceinline__ float em_wave16_sum(float v) {
    v += EM_SHFL_XOR(v, 8); v += EM_SHFL_XOR(v, 4);
    v += EM_SHFL_XOR(v, 2); v += EM_SHFL_XOR(v, 1); return v;
}
static inline bool em_use_half_w() {
    static const bool en = em_env_flag("EMEANS_HALF_W", true);
    return en;
}
static inline int em_moe_grid_x(int N, int K) {
    return (em_use_half_w() && (K >> 5) == 16) ? ((N + 15) / 16) : ((N + 7) / 8);
}
static __device__ __forceinline__ int em_resolve_expert(int e, const int32_t * __restrict__ remap, int n_orig, int n_exp) {
    if (remap) e = (e >= 0 && e < n_orig) ? remap[e] : 0;
    return (e >= 0 && e < n_exp) ? e : 0;
}

// Unified 32-weight-chunk device decoder for ALL 8 E-Means formats (0 register spills!)
template <EmFormat Fmt>
struct EmCodec {
    uint32_t lut0 = 0, lut1 = 0;
    uint4    lo_u4 = {0,0,0,0};
    uint2    lo_u2 = {0,0};
    uint2    hi_u2 = {0,0};
    uint32_t qw[8] = {0,0,0,0,0,0,0,0};
    float    sc_row = 0.0f;

    static __device__ __forceinline__ int stride_sc(int K) {
        if constexpr (Fmt == EM_FMT_EM1D_Q3_G64 || Fmt == EM_FMT_EM1D_Q4_G64 ||
                      Fmt == EM_FMT_EM1D_Q5_G64 || Fmt == EM_FMT_EM1D_Q6_G64) return K >> 6;
        else return K >> 7;
    }

    __device__ __forceinline__ void load_lut(const EmPlanePack & pk, int e, int lane) {
        if constexpr (Fmt == EM_FMT_EM1D_Q3_G64) {
            const uint16_t * lut = reinterpret_cast<const uint16_t *>(pk.p[3]);
            lut0 = (lane < 8) ? (uint32_t)lut[(size_t)e * 8 + lane] : 0u;
        } else if constexpr (Fmt == EM_FMT_EM1D_Q4_G64) {
            const uint16_t * lut = reinterpret_cast<const uint16_t *>(pk.p[3]);
            lut0 = (lane < 16) ? (uint32_t)lut[(size_t)e * 16 + lane] : 0u;
        } else if constexpr (Fmt == EM_FMT_EM1D_Q5_G64) {
            const uint16_t * lut = reinterpret_cast<const uint16_t *>(pk.p[3]);
            lut0 = (uint32_t)lut[(size_t)e * 32 + lane];
        } else if constexpr (Fmt == EM_FMT_EM1D_Q6_G64) {
            const uint16_t * lut = reinterpret_cast<const uint16_t *>(pk.p[3]);
            lut0 = (uint32_t)lut[(size_t)e * 64 + lane];
            lut1 = (uint32_t)lut[(size_t)e * 64 + lane + 32];
        } else if constexpr (Fmt == EM_FMT_EM2D_K32_G128) {
            const uint32_t * lut = reinterpret_cast<const uint32_t *>(pk.p[3]);
            lut0 = lut[(size_t)e * 32 + lane];
        } else if constexpr (Fmt == EM_FMT_EM2D_K16_G128) {
            const uint32_t * lut = reinterpret_cast<const uint32_t *>(pk.p[3]);
            lut0 = lut[(size_t)e * 16 + (lane & 15)];
        } else if constexpr (Fmt == EM_FMT_EM2D_K8_G128) {
            const uint32_t * lut = reinterpret_cast<const uint32_t *>(pk.p[3]);
            lut0 = lut[(size_t)e * 8 + (lane & 7)];
        }
    }

    __device__ __forceinline__ void load_chunk(const EmPlanePack & pk, int e, int row, int c, int N, int K, bool valid) {
        sc_row = 0.0f;
        if (!valid || row >= N) return;
        const int sc_c = K >> 5;
        const int sc_s = stride_sc(K);
        const size_t idx_c = ((size_t)e * N + row) * sc_c + c;
        const int g = (sc_s == (K >> 6)) ? (c >> 1) : (c >> 2);
        const __half * scales = reinterpret_cast<const __half *>(pk.p[2]);
        sc_row = __half2float(scales[((size_t)e * N + row) * sc_s + g]);

        if constexpr (Fmt == EM_FMT_EM1D_Q3_G64) {
            lo_u2   = reinterpret_cast<const uint2 *>(pk.p[0])[idx_c];
            hi_u2.x = reinterpret_cast<const uint32_t *>(pk.p[1])[idx_c];
        } else if constexpr (Fmt == EM_FMT_EM1D_Q4_G64) {
            lo_u4   = reinterpret_cast<const uint4 *>(pk.p[0])[idx_c];
        } else if constexpr (Fmt == EM_FMT_EM1D_Q5_G64) {
            lo_u4   = reinterpret_cast<const uint4 *>(pk.p[0])[idx_c];
            hi_u2.x = reinterpret_cast<const uint32_t *>(pk.p[1])[idx_c];
        } else if constexpr (Fmt == EM_FMT_EM1D_Q6_G64) {
            lo_u4   = reinterpret_cast<const uint4 *>(pk.p[0])[idx_c];
            hi_u2   = reinterpret_cast<const uint2 *>(pk.p[1])[idx_c];
        } else if constexpr (Fmt == EM_FMT_EM1D_Q8_G128) {
            const uint4 * q4 = reinterpret_cast<const uint4 *>(pk.p[0]);
            const uint4 qa = q4[idx_c << 1], qb = q4[(idx_c << 1) + 1];
            qw[0]=qa.x; qw[1]=qa.y; qw[2]=qa.z; qw[3]=qa.w;
            qw[4]=qb.x; qw[5]=qb.y; qw[6]=qb.z; qw[7]=qb.w;
            sc_row *= (1.0f / 127.0f);
        } else if constexpr (Fmt == EM_FMT_EM2D_K32_G128) {
            lo_u2   = reinterpret_cast<const uint2 *>(pk.p[0])[idx_c];
            hi_u2.x = (uint32_t)reinterpret_cast<const uint16_t *>(pk.p[1])[idx_c];
        } else if constexpr (Fmt == EM_FMT_EM2D_K16_G128) {
            lo_u2   = reinterpret_cast<const uint2 *>(pk.p[0])[idx_c];
        } else if constexpr (Fmt == EM_FMT_EM2D_K8_G128) {
            lo_u2.x = reinterpret_cast<const uint32_t *>(pk.p[0])[idx_c];
            hi_u2.x = (uint32_t)reinterpret_cast<const uint16_t *>(pk.p[1])[idx_c];
        }
    }

    __device__ __forceinline__ void decode_w(int w, uint32_t wh2[4]) const {
        if constexpr (Fmt == EM_FMT_EM1D_Q3_G64) {
            const uint32_t lw = (w < 2) ? lo_u2.x : lo_u2.y;
            const int lsb = (w & 1) * 16, hsb = w * 8;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t i0 = ((lw >> (lsb + p*4)) & 3u) | (((hi_u2.x >> (hsb + p*2)) & 1u) << 2);
                uint32_t i1 = ((lw >> (lsb + p*4 + 2)) & 3u) | (((hi_u2.x >> (hsb + p*2 + 1)) & 1u) << 2);
                wh2[p] = em_pack_h16(EM_SHFL(lut0, i0, 32), EM_SHFL(lut0, i1, 32));
            }
        } else if constexpr (Fmt == EM_FMT_EM1D_Q4_G64) {
            const uint32_t v = (w==0)?lo_u4.x:(w==1)?lo_u4.y:(w==2)?lo_u4.z:lo_u4.w;
            #pragma unroll
            for (int p = 0; p < 4; ++p)
                wh2[p] = em_pack_h16(EM_SHFL(lut0, (v >> (p*8)) & 0xFu, 32), EM_SHFL(lut0, (v >> (p*8+4)) & 0xFu, 32));
        } else if constexpr (Fmt == EM_FMT_EM1D_Q5_G64) {
            const uint32_t v = (w==0)?lo_u4.x:(w==1)?lo_u4.y:(w==2)?lo_u4.z:lo_u4.w;
            const int hb = w * 8;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t i0 = ((v >> (p*8)) & 0xFu) | (((hi_u2.x >> (hb + p*2)) & 1u) << 4);
                uint32_t i1 = ((v >> (p*8+4)) & 0xFu) | (((hi_u2.x >> (hb + p*2 + 1)) & 1u) << 4);
                wh2[p] = em_pack_h16(EM_SHFL(lut0, i0, 32), EM_SHFL(lut0, i1, 32));
            }
        } else if constexpr (Fmt == EM_FMT_EM1D_Q6_G64) {
            const uint32_t v = (w==0)?lo_u4.x:(w==1)?lo_u4.y:(w==2)?lo_u4.z:lo_u4.w;
            const uint32_t hw = (w < 2) ? hi_u2.x : hi_u2.y;
            const int hb = (w & 1) * 16;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t i0 = ((v >> (p*8)) & 0xFu) | (((hw >> (hb + p*4)) & 3u) << 4);
                uint32_t i1 = ((v >> (p*8+4)) & 0xFu) | (((hw >> (hb + p*4 + 2)) & 3u) << 4);
                uint32_t a0 = EM_SHFL(lut0, i0 & 31u, 32), b0 = EM_SHFL(lut1, i0 & 31u, 32);
                uint32_t a1 = EM_SHFL(lut0, i1 & 31u, 32), b1 = EM_SHFL(lut1, i1 & 31u, 32);
                wh2[p] = em_pack_h16((i0 & 32u) ? b0 : a0, (i1 & 32u) ? b1 : a1);
            }
        } else if constexpr (Fmt == EM_FMT_EM1D_Q8_G128) {
            const uint32_t wa = qw[w*2], wb = qw[w*2+1];
            wh2[0] = em_f2_to_h2_u32((float)em_i8_at(wa, 0), (float)em_i8_at(wa, 1));
            wh2[1] = em_f2_to_h2_u32((float)em_i8_at(wa, 2), (float)em_i8_at(wa, 3));
            wh2[2] = em_f2_to_h2_u32((float)em_i8_at(wb, 0), (float)em_i8_at(wb, 1));
            wh2[3] = em_f2_to_h2_u32((float)em_i8_at(wb, 2), (float)em_i8_at(wb, 3));
        } else if constexpr (Fmt == EM_FMT_EM2D_K32_G128) {
            const uint32_t lw = (w < 2) ? lo_u2.x : lo_u2.y;
            const int lsb = (w & 1) * 16, hsb = w * 4;
            #pragma unroll
            for (int p = 0; p < 4; ++p)
                wh2[p] = EM_SHFL(lut0, ((lw >> (lsb + p*4)) & 0xFu) | (((hi_u2.x >> (hsb + p)) & 1u) << 4), 32);
        } else if constexpr (Fmt == EM_FMT_EM2D_K16_G128) {
            const uint32_t lw = (w < 2) ? lo_u2.x : lo_u2.y;
            const int lsb = (w & 1) * 16;
            #pragma unroll
            for (int p = 0; p < 4; ++p)
                wh2[p] = EM_SHFL(lut0, (lw >> (lsb + p*4)) & 0xFu, 32);
        } else if constexpr (Fmt == EM_FMT_EM2D_K8_G128) {
            const int lsb = w * 8, hsb = w * 4;
            #pragma unroll
            for (int p = 0; p < 4; ++p)
                wh2[p] = EM_SHFL(lut0, ((lo_u2.x >> (lsb + p*2)) & 3u) | (((hi_u2.x >> (hsb + p)) & 1u) << 2), 32);
        }
    }
};

// --- Prep & utility kernels ---
__global__ void em_f32_to_f16_rows_kernel(const float * __restrict__ src, __half * __restrict__ dst, int K, int B, int64_t nb1) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (k < K && b < B) dst[(size_t)b * K + k] = __float2half(src[(size_t)b * nb1 + k]);
}

__global__ void em_f32_to_f16_moe_kernel(const float * __restrict__ src, __half * __restrict__ dst, int K, int ne11, int n_tok, int64_t nb1, int64_t nb2) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y, t = blockIdx.z;
    if (k < K && s < ne11 && t < n_tok) dst[((size_t)t * ne11 + s) * K + k] = __float2half(src[(size_t)t * nb2 + (size_t)s * nb1 + k]);
}

__global__ void em_f32_wht128_to_f16_moe_kernel(const float * __restrict__ src, __half * __restrict__ dst, int K, int ne11, int n_tok, int64_t nb1, int64_t nb2) {
    __shared__ float smem[128];
    const int tid = threadIdx.x, k = blockIdx.x * 128 + tid, s = blockIdx.y, t = blockIdx.z;
    if (s >= ne11 || t >= n_tok || k >= K) return;
    float v = src[(size_t)t * nb2 + (size_t)s * nb1 + k];
    smem[tid] = v; __syncthreads();
    #pragma unroll
    for (int step = 1; step < 128; step <<= 1) {
        const float o = smem[tid ^ step]; __syncthreads();
        v = (tid & step) ? (o - v) : (v + o);
        smem[tid] = v; __syncthreads();
    }
    dst[((size_t)t * ne11 + s) * K + k] = __float2half(v * 0.08838834764831845f);
}

__global__ void em_write_flag_kernel(volatile uint64_t * d_flag, uint64_t seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_flag = seq;
}

__global__ void em_scatter_cold_y_kernel(
    float * __restrict__ y_all, const float * __restrict__ cold_y, const int32_t * __restrict__ cold_meta,
    int n_cold, int N, int64_t y_nb1, int64_t y_nb2)
{
    const int ci = blockIdx.y, row = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= n_cold || row >= N) return;
    const int tok = cold_meta[ci * 2 + 0], slot = cold_meta[ci * 2 + 1];
    y_all[(size_t)tok * y_nb2 + (size_t)slot * y_nb1 + row] = cold_y[(size_t)ci * N + row];
}

__global__ void em_remap_ids_kernel(
    const int32_t * __restrict__ ids_in, const int32_t * __restrict__ remap, int32_t * __restrict__ ids_out,
    int n_tok, int n_used, int64_t ids_nb1, int n_orig, int n_eff)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * n_used) return;
    int e = ids_in[(size_t)(idx / n_used) * ids_nb1 + (idx % n_used)];
    ids_out[idx] = em_resolve_expert(e, remap, n_orig, n_eff);
}

// --- Templated Dense GEMV, BT=4 GEMM, Dequant->FP16, GET_ROWS (Q4/Q5/Q6/Q8) ---
template <EmFormat Fmt>
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_dense_kernel(EmPlanePack pk, const uint32_t * __restrict__ x_h2, float * __restrict__ y_all, int N, int K, int64_t y_nb1) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, b = blockIdx.y, row = blockIdx.x * 8 + wave;
    EmCodec<Fmt> dec; dec.load_lut(pk, 0, lane);
    const int sc_c = K >> 5, n_iters = (sc_c + 31) >> 5;
    const uint4 * x_u4 = reinterpret_cast<const uint4 *>(x_h2 + (size_t)b * (K >> 1));
    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane; const bool valid = (c < sc_c);
        dec.load_chunk(pk, 0, row, c, N, K, valid);
        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t wh2[4]; dec.decode_w(w, wh2);
            const uint4 xw = valid ? x_u4[(c << 2) + w] : make_uint4(0,0,0,0);
            gacc = em_gacc_fdot2(wh2[0], xw.x, gacc); gacc = em_gacc_fdot2(wh2[1], xw.y, gacc);
            gacc = em_gacc_fdot2(wh2[2], xw.z, gacc); gacc = em_gacc_fdot2(wh2[3], xw.w, gacc);
        }
        acc = fmaf(em_gacc_to_f32(gacc), dec.sc_row, acc);
    }
    if (row < N) { float s = em_wave32_sum(acc); if (lane == 0) y_all[(size_t)b * y_nb1 + row] = s; }
}

template <EmFormat Fmt>
__global__ EM_LAUNCH_BOUNDS
void em_gemm4_dense_kernel(EmPlanePack pk, const uint32_t * __restrict__ x_h2, float * __restrict__ y_all, int N, int K, int B, int64_t y_nb1) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, b0 = blockIdx.y * 4;
    const int cnt = (B - b0 < 4) ? (B - b0) : 4, row = blockIdx.x * 8 + wave;
    EmCodec<Fmt> dec; dec.load_lut(pk, 0, lane);
    const int sc_c = K >> 5, n_iters = (sc_c + 31) >> 5;
    const size_t kh2 = (size_t)(K >> 1);
    const uint4 * xp[4] = {
        reinterpret_cast<const uint4 *>(x_h2 + (size_t)b0 * kh2),
        reinterpret_cast<const uint4 *>(x_h2 + (size_t)(b0 + (cnt > 1 ? 1 : 0)) * kh2),
        reinterpret_cast<const uint4 *>(x_h2 + (size_t)(b0 + (cnt > 2 ? 2 : 0)) * kh2),
        reinterpret_cast<const uint4 *>(x_h2 + (size_t)(b0 + (cnt > 3 ? 3 : 0)) * kh2),
    };
    float acc[4] = {0,0,0,0};
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane; const bool valid = (c < sc_c);
        dec.load_chunk(pk, 0, row, c, N, K, valid);
        em_gacc_t gv[4] = {em_gacc_zero(), em_gacc_zero(), em_gacc_zero(), em_gacc_zero()};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t wh2[4]; dec.decode_w(w, wh2);
            if (valid) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) if (b < cnt) {
                    const uint4 xw = xp[b][(c << 2) + w];
                    gv[b] = em_gacc_fdot2(wh2[0], xw.x, gv[b]); gv[b] = em_gacc_fdot2(wh2[1], xw.y, gv[b]);
                    gv[b] = em_gacc_fdot2(wh2[2], xw.z, gv[b]); gv[b] = em_gacc_fdot2(wh2[3], xw.w, gv[b]);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) if (b < cnt) acc[b] = fmaf(em_gacc_to_f32(gv[b]), dec.sc_row, acc[b]);
    }
    if (row < N) {
        for (int b = 0; b < cnt; ++b) {
            float s = em_wave32_sum(acc[b]);
            if (lane == 0) y_all[(size_t)(b0 + b) * y_nb1 + row] = s;
        }
    }
}

template <EmFormat Fmt, bool TO_F16>
__global__ void em_dequant_or_getrows_kernel(
    EmPlanePack pk, const int32_t * __restrict__ row_ids, void * __restrict__ dst_out,
    int row_start, int n_rows, int K, int64_t dst_nb1)
{
    const int k_blk = (Fmt == EM_FMT_EM1D_Q8_G128) ? 4 : 8;
    const int u32_per_row = K / k_blk;
    int local_r, c_u32;
    if constexpr (TO_F16) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n_rows * u32_per_row) return;
        local_r = idx / u32_per_row; c_u32 = idx - local_r * u32_per_row;
    } else {
        c_u32 = blockIdx.x * blockDim.x + threadIdx.x; local_r = blockIdx.y;
        if (c_u32 >= u32_per_row || local_r >= n_rows) return;
    }
    const int row = row_ids ? row_ids[local_r] : (row_start + local_r);
    const __half * scales = reinterpret_cast<const __half *>(pk.p[2]);
    const uint16_t * lut  = reinterpret_cast<const uint16_t *>(pk.p[3]);

    if constexpr (Fmt == EM_FMT_EM1D_Q8_G128) {
        const uint32_t v = reinterpret_cast<const uint32_t *>(pk.p[0])[(size_t)row * u32_per_row + c_u32];
        const float sc = __half2float(scales[(size_t)row * (K >> 7) + (c_u32 >> 5)]) * (1.0f / 127.0f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float val = (float)em_i8_at(v, i) * sc;
            if constexpr (TO_F16) reinterpret_cast<__half *>(dst_out)[(size_t)local_r * dst_nb1 + (c_u32 << 2) + i] = __float2half(val);
            else                  reinterpret_cast<float *>(dst_out) [(size_t)local_r * dst_nb1 + (c_u32 << 2) + i] = val;
        }
    } else {
        const uint32_t v = reinterpret_cast<const uint32_t *>(pk.p[0])[(size_t)row * u32_per_row + c_u32];
        const float sc = __half2float(scales[(size_t)row * (K >> 6) + (c_u32 >> 3)]);
        uint32_t h = 0; int hb = 0;
        if constexpr (Fmt == EM_FMT_EM1D_Q5_G64) { h = reinterpret_cast<const uint32_t *>(pk.p[1])[(size_t)row * (K >> 5) + (c_u32 >> 2)]; hb = (c_u32 & 3) * 8; }
        if constexpr (Fmt == EM_FMT_EM1D_Q6_G64) { h = reinterpret_cast<const uint16_t *>(pk.p[1])[(size_t)row * (K >> 3) + c_u32]; }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t id = (v >> (i * 4)) & 0xFu;
            if constexpr (Fmt == EM_FMT_EM1D_Q5_G64) id |= (((h >> (hb + i)) & 1u) << 4);
            if constexpr (Fmt == EM_FMT_EM1D_Q6_G64) id |= (((h >> (i * 2)) & 3u) << 4);
            uint16_t bits = lut[id]; __half hh; memcpy(&hh, &bits, 2);
            float val = __half2float(hh) * sc;
            if constexpr (TO_F16) reinterpret_cast<__half *>(dst_out)[(size_t)local_r * dst_nb1 + (c_u32 << 3) + i] = __float2half(val);
            else                  reinterpret_cast<float *>(dst_out) [(size_t)local_r * dst_nb1 + (c_u32 << 3) + i] = val;
        }
    }
}

// --- Templated Unified MoE GEMV (ALL 8 formats, K=512 2-row/wave32, VRAM hot + Direct-Cold PCIe + CPU-Cold skip!) ---
template <EmFormat Fmt>
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_moe_kernel(
    EmPlanePack w_pack, const int32_t * __restrict__ ids, const int32_t * __restrict__ remap,
    const uint32_t * __restrict__ x_h2, float * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int n_orig, int n_exp,
    int64_t ids_nb1, int64_t y_nb1, int64_t y_nb2,
    const int32_t * __restrict__ d_e2s, EmPlanePack h_pack)
{
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, slot = blockIdx.y, tok = blockIdx.z;
    const int raw_id = ids[(size_t)tok * ids_nb1 + slot];
    int e;
    if (d_e2s == nullptr && remap == nullptr && h_pack.p[0] != nullptr && raw_id < 0) {
        e = -(raw_id + 1); // Overflow Direct-Cold PCIe from em_lru_resolve_kernel (preserves I-P1 & I-C3!)
        w_pack = h_pack;
    } else {
        e = em_resolve_expert(raw_id, remap, n_orig, n_exp);
        if (d_e2s != nullptr) {
            const int cs = d_e2s[e];
            if (cs >= 0) e = cs;
            else if (cs == -1 && h_pack.p[0] != nullptr) w_pack = h_pack;
            else return; // cs == -2: handled in parallel by CPU fused AVX2 engine!
        }
    }
    EmCodec<Fmt> dec; dec.load_lut(w_pack, e, lane);
    const int sc_c = K >> 5;
    const bool half_w = (sc_c == 16) && (gridDim.x == (unsigned int)((N + 15) / 16));
    const int row = half_w ? (blockIdx.x * 16 + wave * 2 + (lane >> 4)) : (blockIdx.x * 8 + wave);
    const int n_iters = half_w ? 1 : ((sc_c + 31) >> 5);
    const int x_slot = (ne11 == 1) ? 0 : slot;
    const uint4 * x_u4 = reinterpret_cast<const uint4 *>(x_h2 + ((size_t)tok * ne11 + x_slot) * (K >> 1));
    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = half_w ? (lane & 15) : ((it << 5) + lane);
        const bool valid = (c < sc_c);
        dec.load_chunk(w_pack, e, row, c, N, K, valid);
        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t wh2[4]; dec.decode_w(w, wh2);
            const uint4 xw = valid ? x_u4[(c << 2) + w] : make_uint4(0,0,0,0);
            gacc = em_gacc_fdot2(wh2[0], xw.x, gacc); gacc = em_gacc_fdot2(wh2[1], xw.y, gacc);
            gacc = em_gacc_fdot2(wh2[2], xw.z, gacc); gacc = em_gacc_fdot2(wh2[3], xw.w, gacc);
        }
        acc = fmaf(em_gacc_to_f32(gacc), dec.sc_row, acc);
    }
    if (row < N) {
        float s = half_w ? em_wave16_sum(acc) : em_wave32_sum(acc);
        if (half_w ? ((lane & 15) == 0) : (lane == 0)) {
            const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
            y_all[(size_t)tok * y_nb2 + (size_t)slot * y_nb1 + out_row] = s;
        }
    }
}

// --- Unified Expert-Sorted Tile Builder (BT=8 or BT=16, fixes Invariant I-C6 OOB clamp!) ---
template <int BT>
__global__ void em_moe_build_tiles_kernel(
    const int32_t * __restrict__ ids, uint32_t * __restrict__ sorted_pairs,
    uint2 * __restrict__ tiles, int32_t * __restrict__ d_num_tiles,
    int n_tok, int n_used, int n_exp, int64_t ids_nb1)
{
    constexpr int SHIFT = (BT == 16) ? 5 : 4;
    constexpr int DIV_S = (BT == 16) ? 4 : 3;
    __shared__ int s_cnt[256], s_off[256], s_toff[256];
    const int tid = threadIdx.x, P = n_tok * n_used;
    s_cnt[tid] = 0; __syncthreads();
    for (int p = tid; p < P; p += 256) {
        const int tok = p / n_used, slot = p - tok * n_used;
        int e = ids[(size_t)tok * ids_nb1 + slot];
        if (e < 0 || e >= n_exp) e = 0; // I-C6: matches em_resolve_expert clamp!
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int ap = 0, at = 0;
        for (int e = 0; e < n_exp; ++e) {
            int c = s_cnt[e]; s_off[e] = ap; s_toff[e] = at;
            ap += c; at += (c + BT - 1) >> DIV_S; s_cnt[e] = s_off[e];
        }
        *d_num_tiles = at;
    }
    __syncthreads();
    for (int p = tid; p < P; p += 256) {
        const int tok = p / n_used, slot = p - tok * n_used;
        int e = ids[(size_t)tok * ids_nb1 + slot];
        if (e < 0 || e >= n_exp) e = 0;
        sorted_pairs[atomicAdd(&s_cnt[e], 1)] = ((uint32_t)tok << 8) | (uint32_t)slot;
    }
    __syncthreads();
    if (tid < n_exp) {
        const int st = s_off[tid], cnt = s_cnt[tid] - st, tb = s_toff[tid];
        for (int j = 0; j < cnt; j += BT) {
            const int c = (cnt - j < BT) ? (cnt - j) : BT;
            tiles[tb + (j >> DIV_S)] = make_uint2(((uint32_t)tid << SHIFT) | (uint32_t)c, (uint32_t)(st + j));
        }
    }
}

// --- Unified LDS-Cached Expert-Sorted MoE GEMM (BT=8 for MTP, BT=16 for Prefill, K=512 2-row/wave32, ALL 8 formats!) ---
template <EmFormat Fmt, int BT>
__global__ EM_LAUNCH_BOUNDS
void em_gemm_lds_moe_kernel(
    EmPlanePack w_pack, const uint32_t * __restrict__ sorted_pairs,
    const uint2 * __restrict__ tiles, const int32_t * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2, float * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1, int64_t y_nb2,
    const int32_t * __restrict__ d_e2s, EmPlanePack h_pack)
{
    const int tile_id = blockIdx.y;
    if (d_num_tiles != nullptr && tile_id >= d_num_tiles[0]) return;
    constexpr int SHIFT = (BT == 16) ? 5 : 4;
    constexpr uint32_t MASK = (1u << SHIFT) - 1u;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const uint2 ti = tiles[tile_id];
    const bool is_direct = (ti.x & 0x80000000u) != 0u;
    int e = (int)((ti.x & 0x7FFFFFFFu) >> SHIFT);
    const int cnt = (int)(ti.x & MASK), pstart = (int)ti.y;

    if (is_direct && h_pack.p[0] != nullptr) {
        w_pack = h_pack;
    } else if (d_e2s != nullptr) {
        const int cs = d_e2s[e];
        if (cs >= 0) e = cs;
        else if (cs == -1 && h_pack.p[0] != nullptr) w_pack = h_pack;
        else return; // cs == -2: handled by CPU fused AVX2 engine!
    }

    __shared__ uint32_t s_pairs[BT];
    __shared__ size_t   s_xbase[BT];
    __shared__ uint32_t s_x0[BT][32], s_x1[BT][32], s_x2[BT][32], s_x3[BT][32];
    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok = (int)(pr >> 8), slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    EmCodec<Fmt> dec; dec.load_lut(w_pack, e, lane);
    const int sc_c = K >> 5;
    const bool half_w = (sc_c == 16) && (gridDim.x == (unsigned int)((N + 15) / 16));
    const int row = half_w ? (blockIdx.x * 16 + wave * 2 + (lane >> 4)) : (blockIdx.x * 8 + wave);
    const int n_iters = half_w ? 1 : ((sc_c + 31) >> 5);
    const uint4 * x_u4 = reinterpret_cast<const uint4 *>(x_h2);

    float acc[BT];
    #pragma unroll
    for (int b = 0; b < BT; ++b) acc[b] = 0.0f;

    for (int it = 0; it < n_iters; ++it) {
        const int c = half_w ? (lane & 15) : ((it << 5) + lane);
        const bool valid = (c < sc_c);
        dec.load_chunk(w_pack, e, row, c, N, K, valid);
        em_gacc_t gv[BT];
        #pragma unroll
        for (int b = 0; b < BT; ++b) gv[b] = em_gacc_zero();

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if constexpr (BT >= 16) {
                if (half_w) {
                    for (int idx = tid; idx < cnt * 16; idx += 256) {
                        const int lb = idx >> 4, ll = idx & 15;
                        const uint4 xv = x_u4[s_xbase[lb] + (ll << 2) + w];
                        s_x0[lb][ll] = xv.x; s_x1[lb][ll] = xv.y; s_x2[lb][ll] = xv.z; s_x3[lb][ll] = xv.w;
                    }
                } else {
                    for (int idx = tid; idx < cnt * 32; idx += 256) {
                        const int lb = idx >> 5, ll = idx & 31, lc = (it << 5) + ll;
                        const uint4 xv = (lc < sc_c) ? x_u4[s_xbase[lb] + (lc << 2) + w] : make_uint4(0,0,0,0);
                        s_x0[lb][ll] = xv.x; s_x1[lb][ll] = xv.y; s_x2[lb][ll] = xv.z; s_x3[lb][ll] = xv.w;
                    }
                }
                __syncthreads();
            }
            uint32_t wh2[4]; dec.decode_w(w, wh2);
            if (valid) {
                const int xl = half_w ? c : lane;
                #pragma unroll
                for (int b = 0; b < BT; ++b) if (b < cnt) {
                    em_gacc_t gb = gv[b];
                    if constexpr (BT >= 16) {
                        gb = em_gacc_fdot2(wh2[0], s_x0[b][xl], gb); gb = em_gacc_fdot2(wh2[1], s_x1[b][xl], gb);
                        gb = em_gacc_fdot2(wh2[2], s_x2[b][xl], gb); gb = em_gacc_fdot2(wh2[3], s_x3[b][xl], gb);
                    } else {
                        const uint4 xw = x_u4[s_xbase[b] + (c << 2) + w];
                        gb = em_gacc_fdot2(wh2[0], xw.x, gb); gb = em_gacc_fdot2(wh2[1], xw.y, gb);
                        gb = em_gacc_fdot2(wh2[2], xw.z, gb); gb = em_gacc_fdot2(wh2[3], xw.w, gb);
                    }
                    gv[b] = gb;
                }
            }
            if constexpr (BT >= 16) __syncthreads();
        }
        #pragma unroll
        for (int b = 0; b < BT; ++b) if (b < cnt) acc[b] = fmaf(em_gacc_to_f32(gv[b]), dec.sc_row, acc[b]);
    }
    if (row < N) {
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        const bool is_leader = half_w ? ((lane & 15) == 0) : (lane == 0);
        for (int b = 0; b < cnt; ++b) {
            const float sb = half_w ? em_wave16_sum(acc[b]) : em_wave32_sum(acc[b]);
            if (is_leader) {
                const uint32_t pr = s_pairs[b];
                y_all[(size_t)(pr >> 8) * y_nb2 + (size_t)(pr & 0xFFu) * y_nb1 + out_row] = sb;
            }
        }
    }
}

// --- Format runtime->template dispatcher ---
template <typename Fn>
static inline void em_dispatch_moe_fmt(uint32_t fmt, Fn && fn) {
    switch (fmt) {
        case EM_FMT_EM1D_Q3_G64:   fn(std::integral_constant<EmFormat, EM_FMT_EM1D_Q3_G64>{});   break;
        case EM_FMT_EM1D_Q4_G64:   fn(std::integral_constant<EmFormat, EM_FMT_EM1D_Q4_G64>{});   break;
        case EM_FMT_EM1D_Q5_G64:   fn(std::integral_constant<EmFormat, EM_FMT_EM1D_Q5_G64>{});   break;
        case EM_FMT_EM1D_Q6_G64:   fn(std::integral_constant<EmFormat, EM_FMT_EM1D_Q6_G64>{});   break;
        case EM_FMT_EM1D_Q8_G128:  fn(std::integral_constant<EmFormat, EM_FMT_EM1D_Q8_G128>{});  break;
        case EM_FMT_EM2D_K8_G128:  fn(std::integral_constant<EmFormat, EM_FMT_EM2D_K8_G128>{});  break;
        case EM_FMT_EM2D_K16_G128: fn(std::integral_constant<EmFormat, EM_FMT_EM2D_K16_G128>{}); break;
        case EM_FMT_EM2D_K32_G128: fn(std::integral_constant<EmFormat, EM_FMT_EM2D_K32_G128>{}); break;
        default: GGML_ABORT("[emeans] unsupported MoE format %u", fmt);
    }
}

// ============================================================================
// 3. Guarded GPU-LRU Kernels (Structurally Preserves I-P1 & I-C3!)
// ============================================================================
__device__ __forceinline__ int em_lru_pick_victim_strict(
    const uint64_t * __restrict__ slot_tick, const uint64_t pinned_mask[8], int cache_slots, int n_pinned)
{
    int victim = -1; uint64_t best_t = ~0ULL;
    for (int s = n_pinned; s < cache_slots; ++s) {
        if (s < 512 && (pinned_mask[s >> 6] & (1ULL << (s & 63)))) continue;
        if (slot_tick[s] < best_t) { best_t = slot_tick[s]; victim = s; }
    }
    return victim; // -1 if all unpinned slots are active -> overflow Direct-Cold (preserves I-P1 & I-C3!)
}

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
// Bit-identical victim selection to em_lru_pick_victim_strict (min tick, lowest slot index on ties,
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
    int32_t res[64]; uint64_t tick = g_tick[0], hits = 0, misses = 0;
    for (int u = 0; u < n_used; ++u) {
        int e = em_resolve_expert(ids[u], remap, n_orig, n_exp);
        res[u] = e;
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
        int e = res[u];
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

template <int SHIFT>
__global__ void em_lru_resolve_wave_kernel(
    const uint2 * __restrict__ all_tiles, const int32_t * __restrict__ total_tiles_ptr,
    int32_t * __restrict__ e2s, int32_t * __restrict__ s2e, uint64_t * __restrict__ stk, uint64_t * __restrict__ g_tick,
    int32_t * __restrict__ miss_exp, int32_t * __restrict__ miss_slot, int32_t * __restrict__ n_misses_out,
    uint2 * __restrict__ wave_tiles, int32_t * __restrict__ wave_nt_out, uint64_t * __restrict__ stats_hm,
    int e_start, int e_end, int cache_slots, int n_pinned)
{
    if (threadIdx.x != 0) return;
    constexpr uint32_t MASK = (1u << SHIFT) - 1u;
    const int nt = total_tiles_ptr[0];
    uint64_t amask[4] = {0,0,0,0}; int32_t aexps[256]; int na = 0;
    for (int i = 0; i < nt; ++i) {
        int e = (int)(all_tiles[i].x >> SHIFT);
        if (e >= e_start && e < e_end) {
            int rel = e - e_start;
            if (rel < 256 && !(amask[rel >> 6] & (1ULL << (rel & 63))) && na < 256) {
                amask[rel >> 6] |= (1ULL << (rel & 63)); aexps[na++] = e;
            }
        }
    }
    if (na == 0) { n_misses_out[0] = 0; wave_nt_out[0] = 0; return; }
    uint64_t pmask[8] = {0,0,0,0,0,0,0,0}; uint64_t tick = g_tick[0], hits = 0, misses = 0;
    for (int i = 0; i < na; ++i) {
        int s = e2s[aexps[i]];
        if (s >= 0) { stk[s] = ++tick; if (s < 512) pmask[s >> 6] |= (1ULL << (s & 63)); hits++; }
    }
    int nm = 0;
    for (int i = 0; i < na; ++i) {
        int e = aexps[i]; if (e2s[e] >= 0) continue;
        int v = em_lru_pick_victim_strict(stk, pmask, cache_slots, n_pinned);
        if (v < 0) v = (n_pinned < cache_slots) ? n_pinned : 0;
        int old_e = s2e[v]; if (old_e >= 0) e2s[old_e] = -1;
        s2e[v] = e; e2s[e] = v; stk[v] = ++tick;
        if (v < 512) pmask[v >> 6] |= (1ULL << (v & 63));
        miss_exp[nm] = e; miss_slot[nm] = v; nm++; misses++;
    }
    int wt = 0;
    for (int i = 0; i < nt; ++i) {
        uint2 ti = all_tiles[i]; int e = (int)(ti.x >> SHIFT);
        if (e >= e_start && e < e_end) wave_tiles[wt++] = make_uint2(((uint32_t)e2s[e] << SHIFT) | (ti.x & MASK), ti.y);
    }
    g_tick[0] = tick; n_misses_out[0] = nm; wave_nt_out[0] = wt; stats_hm[0] += hits; stats_hm[1] += misses;
}

__global__ void em_lru_fill_misses_kernel(
    uint8_t * __restrict__ d_cache, const int32_t * __restrict__ miss_exp,
    const int32_t * __restrict__ miss_slot, const int32_t * __restrict__ n_misses_ptr,
    EmPlanePack h_pack, uint64_t do0, uint64_t do1, uint64_t do2, uint64_t do3,
    uint64_t eb0, uint64_t eb1, uint64_t eb2, uint64_t eb3)
{
    const int m = blockIdx.y;
    if (n_misses_ptr != nullptr && m >= n_misses_ptr[0]) return;
    const uint64_t e = (uint64_t)miss_exp[m];
    const uint64_t slot = (miss_slot != nullptr) ? (uint64_t)miss_slot[m] : (uint64_t)m;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (uint64_t)gridDim.x * blockDim.x;
    const uint64_t d_offs[4] = {do0, do1, do2, do3}, ebs[4] = {eb0, eb1, eb2, eb3};
    for (int p = 0; p < 4; ++p) {
        if (!ebs[p]) continue;
        const uint64_t nu4 = ebs[p] >> 4;
        const uint4 * src = reinterpret_cast<const uint4 *>(reinterpret_cast<const uint8_t *>(h_pack.p[p]) + e * ebs[p]);
        uint4       * dst = reinterpret_cast<uint4 *>(d_cache + d_offs[p] + slot * ebs[p]);
        for (uint64_t i = tid; i < nu4; i += stride) dst[i] = src[i];
    }
}

// ============================================================================
// 3c. Pass 4a: batched {gate, up, down} PCIe cold-fill (EM_MODE_SMART: ONE launch per layer triple)
// ----------------------------------------------------------------------------
// PHASE 1 of a layer triple resolves the shared miss list once; this kernel then streams every missed
// expert of ALL THREE roles (4 planes each) straight from hipHostMallocMapped pinned host memory into
// each role's VRAM LRU planes. PHASE 2/3 therefore launch NO fill at all (was 512 blocks x 3 roles x 40
// layers of which 2/3 were pure waste, and the copies were serialised per role/plane).
// The grid is a FIXED dim3(EM_FILL_BLOCKS, 1) and the miss count is read on the device from
// n_misses_ptr[0] => 100% HIP-Graph capturable (no host sync, no shape-dependent launch); on a 0-miss
// replay every block exits on its first instruction instead of 512 blocks x 3 roles being launched.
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

// ============================================================================
// 4. Zero-Stall Ring-Buffered Async CPU+GPU Fused Cold Engine (AVX2+FMA+F16C)
// ============================================================================
#if !defined(__HIP_DEVICE_COMPILE__)

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER) && !defined(__clang__)
#  define EM_TARGET_AVX2_FMA_F16C
#  define EM_TARGET_AVX2_FMA
#else
#  define EM_TARGET_AVX2_FMA_F16C __attribute__((target("avx2,fma,f16c")))
#  define EM_TARGET_AVX2_FMA      __attribute__((target("avx2,fma")))
#endif

static inline EM_TARGET_AVX2_FMA_F16C float em_hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehdup_ps(s));
    s = _mm_add_ss(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(s);
}

static EM_TARGET_AVX2_FMA_F16C void em_cpu_f16_to_f32(const uint16_t * src, float * dst, int K) {
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i))));
    }
    for (; i < K; ++i) dst[i] = ggml_fp16_to_fp32((ggml_fp16_t)src[i]);
}

static EM_TARGET_AVX2_FMA_F16C void em_cpu_round_f16_inplace(float * x, int K) {
    int i = 0;
    for (; i + 8 <= K; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_ps(x + i, _mm256_cvtph_ps(h));
    }
    for (; i < K; ++i) x[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x[i]));
}

static EM_TARGET_AVX2_FMA void em_cpu_wht128_inplace(float * x, int K) {
    const __m256 inv = _mm256_set1_ps(0.08838834764831845f);
    for (int base = 0; base < K; base += 128) {
        __m256 v[16];
        for (int i = 0; i < 16; ++i) v[i] = _mm256_loadu_ps(x + base + i * 8);
        for (int i = 0; i < 16; ++i) {
            __m256 a = _mm256_moveldup_ps(v[i]), b = _mm256_movehdup_ps(v[i]);
            v[i] = _mm256_blend_ps(_mm256_add_ps(a, b), _mm256_sub_ps(a, b), 0xAA);
        }
        for (int i = 0; i < 16; ++i) {
            __m256 lo = _mm256_permute_ps(v[i], 0x44), hi = _mm256_permute_ps(v[i], 0xEE);
            v[i] = _mm256_blend_ps(_mm256_add_ps(lo, hi), _mm256_sub_ps(lo, hi), 0xCC);
        }
        for (int i = 0; i < 16; ++i) {
            __m256 lo = _mm256_permute2f128_ps(v[i], v[i], 0x00), hi = _mm256_permute2f128_ps(v[i], v[i], 0x11);
            v[i] = _mm256_blend_ps(_mm256_add_ps(lo, hi), _mm256_sub_ps(lo, hi), 0xF0);
        }
        for (int step = 1; step < 16; step <<= 1)
            for (int i = 0; i < 16; i += (step << 1))
                for (int j = 0; j < step; ++j) {
                    __m256 a = v[i + j], b = v[i + j + step];
                    v[i + j] = _mm256_add_ps(a, b); v[i + j + step] = _mm256_sub_ps(a, b);
                }
        for (int i = 0; i < 16; ++i) _mm256_storeu_ps(x + base + i * 8, _mm256_mul_ps(v[i], inv));
    }
}

// 4-way vpshufb + F16C vcvtph2ps Q6_G64 GEMV/GEMM: saturates 100% of DDR4-3200 (36.1 GB/s M=1, 93 GB/s eff M=3!)
template <int M>
static EM_TARGET_AVX2_FMA_F16C void em_cpu_q6_g64_rows_m(
    const uint8_t * __restrict__ lo4_exp, const uint8_t * __restrict__ hi2_exp,
    const uint16_t * __restrict__ sc_exp, const uint16_t * __restrict__ lut16,
    const float * const * x_ptrs, float ** y_ptrs, int N, int K, int is_w13, int r0, int r1)
{
    alignas(32) uint8_t blo[4][16], bhi[4][16];
    for (int q = 0; q < 4; ++q) {
        for (int i = 0; i < 16; ++i) {
            uint16_t u = lut16[q * 16 + i];
            blo[q][i] = (uint8_t)(u & 0xFFu);
            bhi[q][i] = (uint8_t)(u >> 8);
        }
    }
    const __m256i TL0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)blo[0]));
    const __m256i TL1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)blo[1]));
    const __m256i TL2 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)blo[2]));
    const __m256i TL3 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)blo[3]));
    const __m256i TH0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)bhi[0]));
    const __m256i TH1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)bhi[1]));
    const __m256i TH2 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)bhi[2]));
    const __m256i TH3 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)bhi[3]));
    const __m256i hi_shuf = _mm256_setr_epi8(
        0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3, 4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m256i b0m = _mm256_set1_epi32(0x40100401), b1m = _mm256_set1_epi32(0x80200802);
    const __m128i m0f = _mm_set1_epi8(0x0F);

    const int stride_c = K >> 5, stride_sc = K >> 6;
    for (int row = r0; row < r1; ++row) {
        const uint8_t  * lo_r = lo4_exp + (size_t)row * stride_c * 16;
        const uint8_t  * hi_r = hi2_exp + (size_t)row * stride_c * 8;
        const uint16_t * sc_r = sc_exp  + (size_t)row * stride_sc;
        __m256 vacc[M];
        for (int m = 0; m < M; ++m) vacc[m] = _mm256_setzero_ps();
        for (int g = 0; g < stride_sc; ++g) {
            const __m256 vsc = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)sc_r[g]))));
            __m256 gv[M];
            for (int m = 0; m < M; ++m) gv[m] = _mm256_setzero_ps();
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (g << 1) + sub;
                __m128i raw = _mm_loadu_si128((const __m128i *)(lo_r + (size_t)c * 16));
                __m128i ev = _mm_and_si128(raw, m0f);
                __m128i od = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(ev, od)), _mm_unpackhi_epi8(ev, od), 1);
                __m256i hr = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i *)(hi_r + (size_t)c * 8))), hi_shuf);
                __m256i mb0 = _mm256_cmpeq_epi8(_mm256_and_si256(hr, b0m), b0m);
                __m256i mb1 = _mm256_cmpeq_epi8(_mm256_and_si256(hr, b1m), b1m);
                __m256i bl = _mm256_blendv_epi8(
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(TL0, nib), _mm256_shuffle_epi8(TL1, nib), mb0),
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(TL2, nib), _mm256_shuffle_epi8(TL3, nib), mb0), mb1);
                __m256i bh = _mm256_blendv_epi8(
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(TH0, nib), _mm256_shuffle_epi8(TH1, nib), mb0),
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(TH2, nib), _mm256_shuffle_epi8(TH3, nib), mb0), mb1);
                __m256i ha = _mm256_unpacklo_epi8(bl, bh), hb = _mm256_unpackhi_epi8(bl, bh);
                __m256 w0 = _mm256_cvtph_ps(_mm256_castsi256_si128(ha));
                __m256 w1 = _mm256_cvtph_ps(_mm256_castsi256_si128(hb));
                __m256 w2 = _mm256_cvtph_ps(_mm256_extracti128_si256(ha, 1));
                __m256 w3 = _mm256_cvtph_ps(_mm256_extracti128_si256(hb, 1));
                const int kb = c << 5;
                for (int m = 0; m < M; ++m) {
                    const float * xp = x_ptrs[m] + kb;
                    gv[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp +  0), gv[m]);
                    gv[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp +  8), gv[m]);
                    gv[m] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), gv[m]);
                    gv[m] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), gv[m]);
                }
            }
            for (int m = 0; m < M; ++m) vacc[m] = _mm256_fmadd_ps(gv[m], vsc, vacc[m]);
        }
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        for (int m = 0; m < M; ++m) y_ptrs[m][out_row] = em_hsum256(vacc[m]);
    }
}

// 1-way vpshufb + F16C vcvtph2ps Q4_G64 GEMV/GEMM (all 16 LUT entries fit in 2 registers!)
template <int M>
static EM_TARGET_AVX2_FMA_F16C void em_cpu_q4_g64_rows_m(
    const uint8_t * __restrict__ lo4_exp, const uint16_t * __restrict__ sc_exp, const uint16_t * __restrict__ lut16,
    const float * const * x_ptrs, float ** y_ptrs, int N, int K, int is_w13, int r0, int r1)
{
    alignas(16) uint8_t blo[16], bhi[16];
    for (int i = 0; i < 16; ++i) { blo[i] = (uint8_t)(lut16[i] & 0xFFu); bhi[i] = (uint8_t)(lut16[i] >> 8); }
    const __m256i TL = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)blo));
    const __m256i TH = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)bhi));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const int stride_c = K >> 5, stride_sc = K >> 6;
    for (int row = r0; row < r1; ++row) {
        const uint8_t * lo_r = lo4_exp + (size_t)row * stride_c * 16;
        const uint16_t * sc_r = sc_exp + (size_t)row * stride_sc;
        __m256 vacc[M]; for (int m = 0; m < M; ++m) vacc[m] = _mm256_setzero_ps();
        for (int g = 0; g < stride_sc; ++g) {
            const __m256 vsc = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)sc_r[g]))));
            __m256 gv[M]; for (int m = 0; m < M; ++m) gv[m] = _mm256_setzero_ps();
            for (int sub = 0; sub < 2; ++sub) {
                const int c = (g << 1) + sub;
                __m128i raw = _mm_loadu_si128((const __m128i *)(lo_r + (size_t)c * 16));
                __m128i ev = _mm_and_si128(raw, m0f), od = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(ev, od)), _mm_unpackhi_epi8(ev, od), 1);
                __m256i bl = _mm256_shuffle_epi8(TL, nib), bh = _mm256_shuffle_epi8(TH, nib);
                __m256i ha = _mm256_unpacklo_epi8(bl, bh), hb = _mm256_unpackhi_epi8(bl, bh);
                __m256 w0 = _mm256_cvtph_ps(_mm256_castsi256_si128(ha));
                __m256 w1 = _mm256_cvtph_ps(_mm256_castsi256_si128(hb));
                __m256 w2 = _mm256_cvtph_ps(_mm256_extracti128_si256(ha, 1));
                __m256 w3 = _mm256_cvtph_ps(_mm256_extracti128_si256(hb, 1));
                const int kb = c << 5;
                for (int m = 0; m < M; ++m) {
                    const float * xp = x_ptrs[m] + kb;
                    gv[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp +  0), gv[m]);
                    gv[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp +  8), gv[m]);
                    gv[m] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), gv[m]);
                    gv[m] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), gv[m]);
                }
            }
            for (int m = 0; m < M; ++m) vacc[m] = _mm256_fmadd_ps(gv[m], vsc, vacc[m]);
        }
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        for (int m = 0; m < M; ++m) y_ptrs[m][out_row] = em_hsum256(vacc[m]);
    }
}
#else
static void em_cpu_f16_to_f32(const uint16_t * src, float * dst, int K) {
    for (int i = 0; i < K; ++i) dst[i] = ggml_fp16_to_fp32((ggml_fp16_t)src[i]);
}
static void em_cpu_round_f16_inplace(float * x, int K) {
    for (int i = 0; i < K; ++i) x[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x[i]));
}
static void em_cpu_wht128_inplace(float * x, int K) {
    for (int b = 0; b < K; b += 128) {
        float * p = x + b;
        for (int s = 1; s < 128; s <<= 1)
            for (int i = 0; i < 128; i += (s << 1))
                for (int j = 0; j < s; ++j) { float u = p[i+j], v = p[i+j+s]; p[i+j] = u+v; p[i+j+s] = u-v; }
        for (int i = 0; i < 128; ++i) p[i] *= 0.08838834764831845f;
    }
}
template <int M>
static void em_cpu_q6_g64_rows_m(
    const uint8_t * lo4, const uint8_t * hi2, const uint16_t * sc, const uint16_t * lut16,
    const float * const * xp, float ** yp, int N, int K, int is_w13, int r0, int r1)
{
    float lf[64]; for (int i = 0; i < 64; ++i) lf[i] = ggml_fp16_to_fp32((ggml_fp16_t)lut16[i]);
    for (int r = r0; r < r1; ++r) {
        float acc[M] = {};
        for (int g = 0; g < (K >> 6); ++g) {
            float s = ggml_fp16_to_fp32((ggml_fp16_t)sc[(size_t)r * (K >> 6) + g]);
            float gs[M] = {};
            for (int k = g * 64; k < g * 64 + 64; ++k) {
                uint8_t lb = lo4[(size_t)r * (K >> 1) + (k >> 1)], hb = hi2[(size_t)r * (K >> 2) + (k >> 2)];
                uint32_t id = ((k & 1) ? (lb >> 4) : (lb & 0xFu)) | (((hb >> ((k & 3) * 2)) & 3u) << 4);
                float wv = lf[id];
                for (int m = 0; m < M; ++m) gs[m] += wv * xp[m][k];
            }
            for (int m = 0; m < M; ++m) acc[m] += gs[m] * s;
        }
        int out_r = is_w13 ? ((r & 1) ? ((N >> 1) + (r >> 1)) : (r >> 1)) : r;
        for (int m = 0; m < M; ++m) yp[m][out_r] = acc[m];
    }
}
template <int M>
static void em_cpu_q4_g64_rows_m(
    const uint8_t * lo4, const uint16_t * sc, const uint16_t * lut16,
    const float * const * xp, float ** yp, int N, int K, int is_w13, int r0, int r1)
{
    float lf[16]; for (int i = 0; i < 16; ++i) lf[i] = ggml_fp16_to_fp32((ggml_fp16_t)lut16[i]);
    for (int r = r0; r < r1; ++r) {
        float acc[M] = {};
        for (int g = 0; g < (K >> 6); ++g) {
            float s = ggml_fp16_to_fp32((ggml_fp16_t)sc[(size_t)r * (K >> 6) + g]);
            float gs[M] = {};
            for (int k = g * 64; k < g * 64 + 64; ++k) {
                uint8_t lb = lo4[(size_t)r * (K >> 1) + (k >> 1)];
                float wv = lf[(k & 1) ? (lb >> 4) : (lb & 0xFu)];
                for (int m = 0; m < M; ++m) gs[m] += wv * xp[m][k];
            }
            for (int m = 0; m < M; ++m) acc[m] += gs[m] * s;
        }
        int out_r = is_w13 ? ((r & 1) ? ((N >> 1) + (r >> 1)) : (r >> 1)) : r;
        for (int m = 0; m < M; ++m) yp[m][out_r] = acc[m];
    }
}
#endif

static inline void em_cpu_gemv_rows(
    uint32_t fmt, const EmExpertCache & c, int e, const float * const * xp, float ** yp,
    int m_cnt, int N, int K, int is_w13, int r0, int r1)
{
    const uint8_t  * lo = c.h_plane_cpu[0] + (size_t)e * c.exp_bytes[0];
    const uint8_t  * hi = c.exp_bytes[1] ? (c.h_plane_cpu[1] + (size_t)e * c.exp_bytes[1]) : nullptr;
    const uint16_t * sc = reinterpret_cast<const uint16_t *>(c.h_plane_cpu[2] + (size_t)e * c.exp_bytes[2]);
    const uint16_t * lt = reinterpret_cast<const uint16_t *>(c.h_plane_cpu[3] + (size_t)e * c.exp_bytes[3]);
    auto go = [&](auto fn) {
        if      (m_cnt == 1) fn(std::integral_constant<int, 1>{});
        else if (m_cnt == 2) fn(std::integral_constant<int, 2>{});
        else if (m_cnt == 3) fn(std::integral_constant<int, 3>{});
        else                 fn(std::integral_constant<int, 4>{});
    };
    if (fmt == EM_FMT_EM1D_Q6_G64) go([&](auto mc) { em_cpu_q6_g64_rows_m<mc.value>(lo, hi, sc, lt, xp, yp, N, K, is_w13, r0, r1); });
    else                           go([&](auto mc) { em_cpu_q4_g64_rows_m<mc.value>(lo, sc, lt, xp, yp, N, K, is_w13, r0, r1); });
}

// Lock-free spinning worker pool + async coordinator thread (zero mutex/cv syscall in hot decode loop!)
struct EmCpuPool {
    int n_threads = 1;
    std::vector<std::thread> workers;
    std::thread coord;
    std::atomic<uint64_t> work_epoch{0}, coord_epoch{0}, coord_done{0};
    std::atomic<int>      done_cnt{0};
    std::atomic<bool>     stop{false};
    std::mutex            mtx_w, mtx_c;
    std::condition_variable cv_w, cv_c;
    std::function<void(int)> work_fn, coord_fn;

    static inline void spin_pause() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }

    EmCpuPool() {
        int nt = 12;
        if (const char * e = getenv("EMEANS_CPU_THREADS"); e && e[0]) nt = std::max(1, std::min(64, atoi(e)));
        int hw = (int)std::thread::hardware_concurrency();
        if (hw > 0 && nt > hw) nt = hw;
        n_threads = std::max(1, nt);
        workers.reserve((size_t)(n_threads - 1));
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this, t]() {
                uint64_t ep = 0;
                while (true) {
                    uint64_t cur = work_epoch.load(std::memory_order_acquire);
                    if (cur == ep) {
                        for (int s = 0; s < 80000 && (cur = work_epoch.load(std::memory_order_acquire)) == ep; ++s) spin_pause();
                        if (cur == ep) {
                            std::unique_lock<std::mutex> lk(mtx_w);
                            cv_w.wait(lk, [&]() { return stop.load(std::memory_order_relaxed) || work_epoch.load(std::memory_order_acquire) != ep; });
                            if (stop.load(std::memory_order_relaxed)) return;
                            cur = work_epoch.load(std::memory_order_acquire);
                        }
                    }
                    if (stop.load(std::memory_order_relaxed)) return;
                    ep = cur;
                    work_fn(t);
                    done_cnt.fetch_add(1, std::memory_order_release);
                }
            });
        }
        coord = std::thread([this]() {
            uint64_t ep = 0;
            while (true) {
                uint64_t cur = coord_epoch.load(std::memory_order_acquire);
                if (cur == ep) {
                    for (int s = 0; s < 80000 && (cur = coord_epoch.load(std::memory_order_acquire)) == ep; ++s) spin_pause();
                    if (cur == ep) {
                        std::unique_lock<std::mutex> lk(mtx_c);
                        cv_c.wait(lk, [&]() { return stop.load(std::memory_order_relaxed) || coord_epoch.load(std::memory_order_acquire) != ep; });
                        if (stop.load(std::memory_order_relaxed)) return;
                        cur = coord_epoch.load(std::memory_order_acquire);
                    }
                }
                if (stop.load(std::memory_order_relaxed)) return;
                ep = cur;
                coord_fn(0);
                coord_done.store(ep, std::memory_order_release);
            }
        });
    }
    ~EmCpuPool() {
        stop.store(true, std::memory_order_release);
        { std::lock_guard<std::mutex> lk(mtx_w); work_epoch.fetch_add(1, std::memory_order_release); } cv_w.notify_all();
        { std::lock_guard<std::mutex> lk(mtx_c); coord_epoch.fetch_add(1, std::memory_order_release); } cv_c.notify_all();
        if (coord.joinable()) coord.join();
        for (auto & th : workers) if (th.joinable()) th.join();
    }
    void run_parallel(const std::function<void(int)> & fn) {
        if (n_threads <= 1) { fn(0); return; }
        work_fn = fn;
        done_cnt.store(0, std::memory_order_relaxed);
        work_epoch.fetch_add(1, std::memory_order_release);
        cv_w.notify_all();
        fn(0);
        const int target = n_threads - 1;
        while (done_cnt.load(std::memory_order_acquire) < target) spin_pause();
    }
    uint64_t submit_async(std::function<void(int)> && fn) {
        coord_fn = std::move(fn);
        uint64_t next = coord_epoch.load(std::memory_order_relaxed) + 1;
        coord_epoch.store(next, std::memory_order_release);
        cv_c.notify_one();
        return next;
    }
    void wait_async(uint64_t ticket) {
        while (coord_done.load(std::memory_order_acquire) < ticket) spin_pause();
    }
};
static EmCpuPool & em_cpu_pool() { static EmCpuPool p; return p; }

// 16-Slot Ring-Buffered Pinned Staging (eliminates BUG-1 ids_cap overflow AND BUG-2 async h_y race with 0 hipStreamSynchronize!)
struct EmAsyncRing {
    static constexpr int RING_N = 16;
    struct Slot {
        int32_t  * h_ids  = nullptr, * h_meta = nullptr;
        float    * h_x    = nullptr, * h_y    = nullptr;
        volatile uint64_t * h_flag = nullptr;
        void     * d_flag = nullptr;
        size_t     ids_cap = 0, x_cap = 0, y_cap = 0, meta_cap = 0;
        hipEvent_t ev_consumed = nullptr;
        bool       in_flight = false;
        int        n_cold = 0, n_hot = 0, n_pcie = 0;
        uint64_t   cold_exp_cnt = 0;
        double     cpu_ms = 0.0, sync_ms = 0.0;

        void ensure(const EmStagingReq & req) {
            if (!h_flag) {
                (void)hipHostMalloc((void **)&h_flag, 64, hipHostMallocMapped);
                (void)hipHostGetDevicePointer(&d_flag, const_cast<uint64_t *>(h_flag), 0);
                *h_flag = 0;
            }
            if (!ev_consumed) (void)hipEventCreateWithFlags(&ev_consumed, hipEventDisableTiming);
            if (req.ids_elems > ids_cap) {
                if (h_ids) (void)hipHostFree(h_ids);
                ids_cap = std::max(req.ids_elems, (size_t)4096);
                (void)hipHostMalloc((void **)&h_ids, ids_cap * 4, hipHostMallocMapped);
            }
            if (req.meta_elems > meta_cap) {
                if (h_meta) (void)hipHostFree(h_meta);
                meta_cap = std::max(req.meta_elems, (size_t)1024);
                (void)hipHostMalloc((void **)&h_meta, meta_cap * 4, hipHostMallocMapped);
            }
            if (req.x_elems > x_cap) {
                if (h_x) (void)hipHostFree(h_x);
                x_cap = std::max(req.x_elems, (size_t)65536);
                (void)hipHostMalloc((void **)&h_x, x_cap * 4, hipHostMallocMapped);
            }
            if (req.y_elems > y_cap) {
                if (h_y) (void)hipHostFree(h_y);
                y_cap = std::max(req.y_elems, (size_t)131072);
                (void)hipHostMalloc((void **)&h_y, y_cap * 4, hipHostMallocMapped);
            }
        }
        ~Slot() {
            if (ev_consumed) (void)hipEventDestroy(ev_consumed);
            if (h_ids)  (void)hipHostFree(h_ids);
            if (h_meta) (void)hipHostFree(h_meta);
            if (h_x)    (void)hipHostFree(h_x);
            if (h_y)    (void)hipHostFree(h_y);
            if (h_flag) (void)hipHostFree(const_cast<uint64_t *>(h_flag));
        }
    };

    Slot slots[RING_N];
    uint64_t seq = 0;

    // Active fused triple state (order-agnostic {gate, up} -> down)
    struct ActiveTriple {
        bool       active     = false;
        int        blk_id     = -1;
        int        ring_idx   = 0;
        uint64_t   ticket     = 0;
        const void * ids_ptr  = nullptr;
        int        n_tokens   = 0, n_used = 0;
        int        first_role = 0;
    } tri;

    // Persistent CPU scratch buffers (only touched by coordinator + workers while ticket active)
    std::vector<float>   x_wht_buf, up_buf, gate_buf;
    std::vector<uint8_t> x_prepped;

    Slot & acquire(int & out_idx, uint64_t & out_seq, const EmStagingReq & req) {
        out_seq = ++seq;
        out_idx = (int)(out_seq % RING_N);
        Slot & s = slots[out_idx];
        if (s.in_flight) {
            (void)hipEventSynchronize(s.ev_consumed);
            s.in_flight = false;
        }
        s.ensure(req);
        return s;
    }
};
static EmAsyncRing & em_async_ring() { static EmAsyncRing r; return r; }
#endif // !__HIP_DEVICE_COMPILE__

// ============================================================================
// 5. Public ggml-cuda Dispatch Hooks
// ============================================================================
bool ggml_cuda_emeans_has(const ggml_tensor * src0) {
    return src0 && (ggml_is_emeans_type(src0->type) || emns_lookup(src0) != nullptr);
}

bool ggml_cuda_emeans_is_cached(const ggml_tensor * src0) {
    const EmTensor * em = emns_lookup(src0);
    return em != nullptr && em->cache != nullptr;
}

bool ggml_cuda_emeans_try_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const EmTensor * em = emns_lookup(src0);
    if (!em) return false;
    const EmFmtDesc * d = em_fmt_desc(em->fmt);
    if (!d || !d->dense_ok) return false;
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);

    const int K = (int)src0->ne[0], N = (int)src0->ne[1];
    const int B = (int)(src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const int64_t x_nb1 = src1->nb[1] / 4, y_nb1 = dst->nb[1] / 4;
    hipStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<__half> x_f16(ctx.pool(), (size_t)B * K);
    em_f32_to_f16_rows_kernel<<<dim3((K + 255) / 256, B), 256, 0, stream>>>((const float *)src1->data, x_f16.get(), K, B, x_nb1);

    const EmPlanePack pk = em->pack();
    const uint32_t * x_h2 = reinterpret_cast<const uint32_t *>(x_f16.get());
    auto run_dense = [&](auto fmt_tag) {
        constexpr EmFormat F = fmt_tag.value;
        if (B <= 3) {
            em_gemv_dense_kernel<F><<<dim3((N + 7) / 8, B), 256, 0, stream>>>(pk, x_h2, (float *)dst->data, N, K, y_nb1);
        } else if (B <= 16) {
            em_gemm4_dense_kernel<F><<<dim3((N + 7) / 8, (B + 3) / 4), 256, 0, stream>>>(pk, x_h2, (float *)dst->data, N, K, B, y_nb1);
        } else {
            const int TILE_N = std::min(N, 4096);
            ggml_cuda_pool_alloc<__half> w_f16(ctx.pool(), (size_t)TILE_N * K);
            cublasHandle_t handle = ctx.cublas_handle();
            CUBLAS_CHECK(cublasSetStream(handle, stream));
            const float alpha = 1.0f, beta = 0.0f;
            const int k_blk = (F == EM_FMT_EM1D_Q8_G128) ? 4 : 8;
            for (int r0 = 0; r0 < N; r0 += TILE_N) {
                const int tn = std::min(TILE_N, N - r0);
                const int tot = tn * (K / k_blk);
                em_dequant_or_getrows_kernel<F, true><<<(tot + 255) / 256, 256, 0, stream>>>(pk, nullptr, w_f16.get(), r0, tn, K, K);
                CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, tn, B, K,
                    &alpha, w_f16.get(), CUDA_R_16F, K, x_f16.get(), CUDA_R_16F, K,
                    &beta, (float *)dst->data + r0, CUDA_R_32F, (int)y_nb1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
        }
    };
    if      (em->fmt == EM_FMT_EM1D_Q4_G64)  run_dense(std::integral_constant<EmFormat, EM_FMT_EM1D_Q4_G64>{});
    else if (em->fmt == EM_FMT_EM1D_Q5_G64)  run_dense(std::integral_constant<EmFormat, EM_FMT_EM1D_Q5_G64>{});
    else if (em->fmt == EM_FMT_EM1D_Q6_G64)  run_dense(std::integral_constant<EmFormat, EM_FMT_EM1D_Q6_G64>{});
    else if (em->fmt == EM_FMT_EM1D_Q8_G128) run_dense(std::integral_constant<EmFormat, EM_FMT_EM1D_Q8_G128>{});
    return true;
}

bool ggml_cuda_emeans_try_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const EmTensor * em = emns_lookup(src0);
    if (!em) return false;

    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);

    const int K = (int)src0->ne[0], N = (int)src0->ne[1];
    const bool has_remap = (em->plane("remap") != nullptr);
    const int n_experts = has_remap ? (int)em->shape[0] : (int)src0->ne[2];
    const int n_orig    = (has_remap && em->n_orig_experts > 0) ? (int)em->n_orig_experts : (int)src0->ne[2];
    const int ne11      = (int)src1->ne[1];
    const int n_used    = (int)ids->ne[0];
    const int n_tokens  = (int)ids->ne[1];
    if (n_tokens <= 0 || n_used <= 0) return true; // Guards BUG-1 n_tokens==0 underflow!

    const int64_t x_nb1 = src1->nb[1] / 4, x_nb2 = src1->nb[2] / 4;
    int64_t ids_nb1     = ids->nb[1] / 4;
    const int64_t y_nb1 = dst->nb[1] / 4, y_nb2 = dst->nb[2] / 4;
    hipStream_t stream = ctx.stream();

    auto & pp = em_perf_prof();
    const bool do_prof = pp.enabled;
    const int p_phase = (n_tokens <= 4) ? 0 : 1;
    const int p_zone  = EmPerfProf::zone_of(em->name);
    if (do_prof) { pp.ensure_events(); (void)hipEventRecord(pp.ev[0], stream); }

    // Pre-cast x to FP16 (with optional Group-128 Hadamard rotation)
    // Pass 4a: in EM_MODE_SMART decode, gate & up of the same EmLayerTriple receive the exact same
    // src1->data (x_f32). PHASE 1 writes a dedicated per-triple FP16 buffer; PHASE 2 (the other of
    // gate/up) reads that same buffer and skips the cast launch entirely (was 40 redundant launches/tok
    // on std decode, 80 on MTP-2). 100% HIP-Graph safe: buffer + grid are static, and on every replay
    // PHASE 1 re-executes the cast in-stream before PHASE 2 reads it. `down` is never deduped (its src1
    // is silu(gate)*up => different pointer/content, so it always runs its own cast).
    const bool   x_wht   = em->hadamard && (K % 128 == 0);
    const size_t x_elems = (size_t)n_tokens * (size_t)ne11 * (size_t)K;
    const int    P_x     = n_tokens * n_used;
    EmLayerTriple * tr_x = nullptr;
    // Exactly the preconditions of the smart single-wave triple branch below, so the dedup can never
    // desync from the branch that actually consumes x_h2 (any other path keeps its own cast).
    if (em->cache && em->cache->mode == EM_MODE_SMART && n_tokens <= 4 && P_x <= 256 && n_experts <= 256 &&
        (em->role == 1 || em->role == 2) && em->blk_id >= 0) {
        auto & stx = emns_state();
        auto itx = stx.layer_triples.find(em->blk_id);
        if (itx != stx.layer_triples.end() && itx->second.smart_ok) tr_x = &itx->second;
    }
    // PHASE-2 test mirrors the smart-triple branch below: same ids, and this is the 2nd of {gate, up}.
    const bool x_phase2 = tr_x && tr_x->smart_active && tr_x->smart_ids == ids->data &&
                          (em->role == 1 || em->role == 2) && em->role != tr_x->smart_first_role;
    ggml_cuda_pool_alloc<__half> x_f16(ctx.pool(), x_elems);
    __half * x_f16_ptr = x_f16.get();
    if (x_phase2 && tr_x->x_f16_ready(x_elems, src1->data, n_tokens, ne11, K, x_nb1, x_nb2, x_wht)) {
        x_f16_ptr = tr_x->d_x_f16; // reuse PHASE 1's WHT128 FP16 rows: zero kernel launches here
    } else {
        if (tr_x && tr_x->ensure_x_f16(x_elems, (size_t)4 * (size_t)ne11 * (size_t)K)) x_f16_ptr = tr_x->d_x_f16;
        if (x_wht) {
            em_f32_wht128_to_f16_moe_kernel<<<dim3(K / 128, ne11, n_tokens), 128, 0, stream>>>(
                (const float *)src1->data, x_f16_ptr, K, ne11, n_tokens, x_nb1, x_nb2);
        } else {
            em_f32_to_f16_moe_kernel<<<dim3((K + 255) / 256, ne11, n_tokens), 256, 0, stream>>>(
                (const float *)src1->data, x_f16_ptr, K, ne11, n_tokens, x_nb1, x_nb2);
        }
        if (tr_x && x_f16_ptr == tr_x->d_x_f16) tr_x->x_f16_set(src1->data, n_tokens, ne11, K, x_nb1, x_nb2, x_wht);
    }
    if (do_prof) (void)hipEventRecord(pp.ev[1], stream);

    const uint32_t * x_h2 = reinterpret_cast<const uint32_t *>(x_f16_ptr);

    // ========================================================================
    // Cached MoE Path (Hybrid Fused CPU+GPU, Direct-Cold PCIe, or Guarded LRU)
    // ========================================================================
    if (em->cache != nullptr) {
        EmExpertCache & c = *em->cache;
        GGML_ASSERT(n_used <= EmExpertCache::MAX_USED);
        const EmPlanePack d_pk = c.d_pack(), h_pk = c.h_pack();
        const int is_w13 = em->is_w13 ? 1 : 0;

        // Helper: GPU dispatch for Hot + Direct-Cold (-1) [skipping -2 CPU-cold!]
        const int gx = em_moe_grid_x(N, K);
        auto launch_gpu_hybrid = [&](const int32_t * d_e2s_ptr, const EmPlanePack & cold_h_pk) {
            if (n_tokens == 1) {
                em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                    em_gemv_moe_kernel<ft.value><<<dim3(gx, n_used, 1), 256, 0, stream>>>(
                        d_pk, (const int32_t *)ids->data, has_remap ? c.d_remap : nullptr,
                        x_h2, (float *)dst->data, N, K, ne11, is_w13, n_orig, n_experts,
                        ids_nb1, y_nb1, y_nb2, d_e2s_ptr, cold_h_pk);
                });
                return;
            }
            const int32_t * ids_ptr = (const int32_t *)ids->data;
            int64_t eff_ids_nb1 = ids_nb1;
            ggml_cuda_pool_alloc<int32_t> d_remapped;
            if (has_remap) {
                d_remapped.alloc(ctx.pool(), (size_t)n_tokens * n_used);
                em_remap_ids_kernel<<<(n_tokens * n_used + 255) / 256, 256, 0, stream>>>(
                    ids_ptr, c.d_remap, d_remapped.get(), n_tokens, n_used, ids_nb1, n_orig, n_experts);
                ids_ptr = d_remapped.get(); eff_ids_nb1 = n_used;
            }
            const int P = n_tokens * n_used;
            const bool use_bt16 = (n_tokens >= 16);
            const int BT = use_bt16 ? 16 : 8;
            const int max_tiles = (P + BT - 1) / BT + n_experts;
            const int grid_tiles = (P <= n_experts) ? P : max_tiles;
            ggml_cuda_pool_alloc<uint32_t> d_pairs(ctx.pool(), (size_t)P);
            ggml_cuda_pool_alloc<uint2>    d_tiles(ctx.pool(), (size_t)max_tiles);
            ggml_cuda_pool_alloc<int32_t>  d_nt(ctx.pool(), 1);
            if (use_bt16) {
                em_moe_build_tiles_kernel<16><<<1, 256, 0, stream>>>(ids_ptr, d_pairs.get(), d_tiles.get(), d_nt.get(), n_tokens, n_used, n_experts, eff_ids_nb1);
                em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                    em_gemm_lds_moe_kernel<ft.value, 16><<<dim3(gx, grid_tiles), 256, 0, stream>>>(
                        d_pk, d_pairs.get(), d_tiles.get(), d_nt.get(), x_h2, (float *)dst->data,
                        N, K, ne11, is_w13, y_nb1, y_nb2, d_e2s_ptr, cold_h_pk);
                });
            } else {
                em_moe_build_tiles_kernel<8><<<1, 256, 0, stream>>>(ids_ptr, d_pairs.get(), d_tiles.get(), d_nt.get(), n_tokens, n_used, n_experts, eff_ids_nb1);
                em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                    em_gemm_lds_moe_kernel<ft.value, 8><<<dim3(gx, grid_tiles), 256, 0, stream>>>(
                        d_pk, d_pairs.get(), d_tiles.get(), d_nt.get(), x_h2, (float *)dst->data,
                        N, K, ne11, is_w13, y_nb1, y_nb2, d_e2s_ptr, cold_h_pk);
                });
            }
        };

        // --- S. SMART ENGINE: Zero-Sync Direct-Cold Prefill (n_tokens > 4, never pollutes decode LRU!) ---
        //        + Single-Stream Intra-Layer Shared Decode (1x build_tiles/lru_resolve, 100% HIP-Graph!) ---
        if (c.mode == EM_MODE_SMART) {
            auto & st = emns_state();
            auto it_tr = (em->blk_id >= 0) ? st.layer_triples.find(em->blk_id) : st.layer_triples.end();
            EmLayerTriple * tr = (it_tr != st.layer_triples.end() && it_tr->second.smart_ok) ? &it_tr->second : nullptr;

            if (n_tokens > 4) {
                if (tr) tr->smart_active = false;
                const int32_t * canon_e2s = (tr && tr->canon_t) ? tr->canon_t->cache->d_exp_to_slot : c.d_exp_to_slot;
                launch_gpu_hybrid(canon_e2s, h_pk);
                if (do_prof) {
                    (void)hipEventRecord(pp.ev[2], stream); (void)hipEventSynchronize(pp.ev[2]);
                    float xc = 0, kr = 0;
                    (void)hipEventElapsedTime(&xc, pp.ev[0], pp.ev[1]); (void)hipEventElapsedTime(&kr, pp.ev[1], pp.ev[2]);
                    auto & zn = pp.z[p_phase][p_zone]; zn.calls++; zn.tokens += n_tokens; zn.xcast_ms += xc; zn.kern_ms += kr;
                }
                return true;
            }

            // Single-stream shared decode for {gate, up, down} triple (n_tokens <= 4, P <= 256, 100% HIP-Graph!)
            const int P = n_tokens * n_used;
            if (tr && P <= 256 && n_experts <= 256 && em->role >= 1 && em->role <= 3) {
                // Pass 4a: ONE batched {gate, up, down} cold-fill, launched right after the shared resolve in
                // PHASE 1 (PHASE 2/3 launch no fill at all: the same miss list already filled all 3 role caches).
                // Fixed grid dim3(EM_FILL_BLOCKS, 1) + on-device miss count => 100% HIP-Graph capturable.
                auto launch_fill_triple = [&](const EmExpertCache & ref_c) {
                    if (!tr->up || !tr->gate || !tr->down) return;
                    if (!tr->up->cache || !tr->gate->cache || !tr->down->cache) return;
                    em_lru_fill_misses_triple_kernel<<<dim3(EM_FILL_BLOCKS, 1), 256, 0, stream>>>(
                        ref_c.d_miss_exp, ref_c.d_miss_slot, ref_c.d_n_misses,
                        em_fill_target(*tr->up->cache), em_fill_target(*tr->gate->cache), em_fill_target(*tr->down->cache));
                };
                auto launch_compute = [&](const EmExpertCache & ref_c) {
                    if (n_tokens == 1) {
                        em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                            em_gemv_moe_kernel<ft.value><<<dim3(gx, n_used, 1), 256, 0, stream>>>(
                                d_pk, ref_c.d_slot_ids, nullptr, x_h2, (float *)dst->data, N, K, ne11, is_w13,
                                c.cache_slots, c.cache_slots, n_used, y_nb1, y_nb2, nullptr, h_pk);
                        });
                    } else {
                        em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                            em_gemm_lds_moe_kernel<ft.value, 8><<<dim3(gx, P), 256, 0, stream>>>(
                                d_pk, tr->d_s_pairs, tr->d_s_wavt, tr->d_s_wavnt, x_h2, (float *)dst->data,
                                N, K, ne11, is_w13, y_nb1, y_nb2, nullptr, h_pk);
                        });
                    }
                };

                if ((em->role == 1 || em->role == 2) && (!tr->smart_active || tr->smart_ids != ids->data)) {
                    // PHASE 1 (first of gate/up): build tiles + resolve ONCE for the whole triple!
                    tr->ensure_smart_bufs();
                    tr->canon_t = (em->role == 1) ? tr->up : tr->gate;
                    uint64_t hm0[2] = {0, 0};
                    if (do_prof) (void)hipMemcpyAsync(hm0, c.d_stats, 16, hipMemcpyDeviceToHost, stream);

                    if (n_tokens == 1) {
                        if (do_prof) (void)hipEventRecord(pp.ev[2], stream);
                        em_lru_resolve_kernel<<<1, 32, 0, stream>>>(
                            (const int32_t *)ids->data, c.d_remap, c.d_exp_to_slot, c.d_slot_to_exp, c.d_slot_tick, c.d_tick,
                            c.d_slot_ids, c.d_miss_exp, c.d_miss_slot, c.d_n_misses, c.d_stats,
                            n_used, c.n_orig_experts, c.n_experts, c.cache_slots, c.n_pinned);
                    } else {
                        const int32_t * ids_ptr = (const int32_t *)ids->data;
                        int64_t eff_nb1 = ids_nb1;
                        ggml_cuda_pool_alloc<int32_t> d_remapped;
                        if (has_remap) {
                            d_remapped.alloc(ctx.pool(), (size_t)P);
                            em_remap_ids_kernel<<<(P + 255) / 256, 256, 0, stream>>>(
                                ids_ptr, c.d_remap, d_remapped.get(), n_tokens, n_used, ids_nb1, n_orig, n_experts);
                            ids_ptr = d_remapped.get(); eff_nb1 = n_used;
                        }
                        em_moe_build_tiles_kernel<8><<<1, 256, 0, stream>>>(ids_ptr, tr->d_s_pairs, tr->d_s_allt, tr->d_s_tott, n_tokens, n_used, n_experts, eff_nb1);
                        if (do_prof) (void)hipEventRecord(pp.ev[2], stream);
                        em_lru_resolve_decode_wave_kernel<<<1, 32, 0, stream>>>(
                            tr->d_s_allt, tr->d_s_tott, c.d_exp_to_slot, c.d_slot_to_exp, c.d_slot_tick, c.d_tick,
                            c.d_miss_exp, c.d_miss_slot, c.d_n_misses, tr->d_s_wavt, tr->d_s_wavnt, c.d_stats,
                            c.cache_slots, c.n_pinned);
                    }
                    if (do_prof) (void)hipEventRecord(pp.ev[3], stream);

                    launch_fill_triple(c);
                    if (do_prof) (void)hipEventRecord(pp.ev[4], stream);
                    launch_compute(c);

                    tr->smart_active = true;
                    tr->smart_ids = ids->data;
                    tr->smart_first_role = em->role;

                    if (do_prof) {
                        (void)hipEventRecord(pp.ev[5], stream); (void)hipEventSynchronize(pp.ev[5]);
                        uint64_t hm1[2] = {0, 0}; (void)hipMemcpy(hm1, c.d_stats, 16, hipMemcpyDeviceToHost);
                        float xc = 0, a = 0, b = 0, d = 0;
                        (void)hipEventElapsedTime(&xc, pp.ev[0], pp.ev[1]);
                        (void)hipEventElapsedTime(&a,  pp.ev[2], pp.ev[3]);
                        (void)hipEventElapsedTime(&b,  pp.ev[3], pp.ev[4]);
                        (void)hipEventElapsedTime(&d,  pp.ev[4], pp.ev[5]);
                        auto & zn = pp.z[p_phase][p_zone];
                        uint64_t dh = hm1[0] - hm0[0], dm = hm1[1] - hm0[1];
                        zn.calls++; zn.tokens += n_tokens; zn.hits += dh; zn.misses += dm;
                        zn.cold_bytes += dm * c.total_exp_bytes();
                        zn.xcast_ms += xc; zn.resolve_ms += a; zn.dma_ms += b; zn.kern_ms += d;
                    }
                    return true;
                }

                if (tr->smart_active && tr->smart_ids == ids->data &&
                    (((em->role == 1 || em->role == 2) && em->role != tr->smart_first_role) || em->role == 3))
                {
                    // PHASE 2/3 (second of gate/up, and down): reuse canonical miss list & tiles, 0 redundant resolve!
                    const EmExpertCache & ref_c = *tr->canon_t->cache;
                    if (do_prof) (void)hipEventRecord(pp.ev[4], stream);
                    launch_compute(ref_c);
                    if (em->role == 3) tr->smart_active = false;
                    if (do_prof) {
                        (void)hipEventRecord(pp.ev[5], stream); (void)hipEventSynchronize(pp.ev[5]);
                        float xc = 0, b = 0, d = 0;
                        (void)hipEventElapsedTime(&xc, pp.ev[0], pp.ev[1]);
                        (void)hipEventElapsedTime(&b,  pp.ev[1], pp.ev[4]);
                        (void)hipEventElapsedTime(&d,  pp.ev[4], pp.ev[5]);
                        auto & zn = pp.z[p_phase][p_zone];
                        zn.calls++; zn.tokens += n_tokens; zn.xcast_ms += xc; zn.dma_ms += b; zn.kern_ms += d;
                    }
                    return true;
                }
            }
        }

#if !defined(__HIP_DEVICE_COMPILE__)
        // --- A. FUSED ZERO-STALL RING-BUFFERED HYBRID CPU+GPU PATH (Optional via EMEANS_EXPERT_MODE=hybrid) ---
        const float active_cpu_split = em_cold_cpu_split(n_tokens > 4);
        if ((c.mode == EM_MODE_HYBRID_COLD || c.mode == EM_MODE_CPU_COLD) &&
            (em->fmt == EM_FMT_EM1D_Q6_G64 || em->fmt == EM_FMT_EM1D_Q4_G64) &&
            active_cpu_split > 0.0f && n_used <= 16 && c.h_plane_cpu[0] != nullptr)
        {
            auto & st = emns_state();
            auto & ring = em_async_ring();
            auto it_tr = (em->blk_id >= 0) ? st.layer_triples.find(em->blk_id) : st.layer_triples.end();
            const bool is_fused_triple = (it_tr != st.layer_triples.end() && it_tr->second.fused_ok);
            const EmPlanePack gpu_cold_pk = (c.mode == EM_MODE_CPU_COLD) ? EmPlanePack{} : h_pk;

            if (is_fused_triple && (em->role == 1 || em->role == 2) && !ring.tri.active) {
                // FUSED PHASE 1 (whichever of gate/up runs first in ggml graph): enqueue D2H ids+x+flag, launch GPU, kick CPU triple!
                EmLayerTriple & tr = it_tr->second;
                const int N_ff = (int)tr.up->shape[1], D_emb = (int)tr.up->shape[2];
                EmStagingReq req = em_staging_calc(n_tokens, n_used, ne11, D_emb, D_emb, ids_nb1, x_nb1, x_nb2);
                GGML_ASSERT(req.valid);
                int ridx = 0; uint64_t rseq = 0;
                auto & sl = ring.acquire(ridx, rseq, req);

                (void)hipMemcpyAsync(sl.h_ids, ids->data, req.ids_elems * 4, hipMemcpyDeviceToHost, stream);
                (void)hipMemcpyAsync(sl.h_x,  src1->data, req.x_elems   * 4, hipMemcpyDeviceToHost, stream);
                em_write_flag_kernel<<<1, 1, 0, stream>>>((volatile uint64_t *)sl.d_flag, rseq);
                (void)hipStreamQuery(stream); // Kick WDDM submission immediately!

                // Launch GPU hot + GPU-PCIe-cold for THIS role RIGHT NOW (overlaps with CPU!)
                launch_gpu_hybrid(c.d_exp_to_slot, gpu_cold_pk);

                // Kick async CPU coordinator to compute FUSED up + gate + SwiGLU + down for all -2 CPU-cold experts!
                const bool had_u = tr.up->hadamard, had_d = tr.down->hadamard;
                const uint32_t fmt = tr.up->fmt;
                const EmExpertCache * cu = tr.up->cache.get(), * cg = tr.gate->cache.get(), * cd = tr.down->cache.get();
                EmAsyncRing * ring_ptr = &ring;
                ring.tri = { true, em->blk_id, ridx, 0, ids->data, n_tokens, n_used, em->role };
                ring.tri.ticket = em_cpu_pool().submit_async([ring_ptr, sl_ptr=&sl, rseq, cu, cg, cd, fmt,
                                                              had_u, had_d, N_ff, D_emb, n_tokens, n_used, ne11,
                                                              ids_nb1, x_nb1, x_nb2, has_remap, n_orig, n_experts](int) {
                    using clk = std::chrono::steady_clock;
                    auto t0 = clk::now();
                    while (*sl_ptr->h_flag < rseq) EmCpuPool::spin_pause();
                    auto t1 = clk::now();
                    sl_ptr->sync_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                    struct CGrp { int e = 0, m = 0, xi[4] = {}, yi[4] = {}; };
                    std::vector<CGrp> grps;
                    const size_t nxv = (size_t)n_tokens * (size_t)ne11;
                    if (ring_ptr->x_wht_buf.size() < nxv * (size_t)D_emb) ring_ptr->x_wht_buf.resize(nxv * (size_t)D_emb);
                    ring_ptr->x_prepped.assign(nxv, 0);

                    int n_hot = 0, n_cold = 0, n_pcie = 0;
                    for (int tok = 0; tok < n_tokens; ++tok) {
                        for (int s = 0; s < n_used; ++s) {
                            int e = sl_ptr->h_ids[(size_t)tok * ids_nb1 + s];
                            if (has_remap && cu->h_remap) e = (e >= 0 && e < n_orig) ? cu->h_remap[e] : 0;
                            if (e < 0 || e >= n_experts) e = 0;
                            const int cs = cu->h_exp_to_slot[(size_t)e];
                            if (cs >= 0) {
                                n_hot++;
                            } else if (cs == -1) {
                                n_pcie++;
                            } else {
                                const int xs = (ne11 == 1) ? 0 : s, xi = tok * ne11 + xs;
                                if (!ring_ptr->x_prepped[(size_t)xi]) {
                                    float * dx = ring_ptr->x_wht_buf.data() + (size_t)xi * D_emb;
                                    memcpy(dx, sl_ptr->h_x + (size_t)tok * x_nb2 + (size_t)xs * x_nb1, (size_t)D_emb * 4);
                                    if (had_u && (D_emb % 128 == 0)) em_cpu_wht128_inplace(dx, D_emb);
                                    em_cpu_round_f16_inplace(dx, D_emb); // Exact FP16 input match with GPU!
                                    ring_ptr->x_prepped[(size_t)xi] = 1;
                                }
                                const int ci = n_cold++;
                                sl_ptr->h_meta[ci * 2 + 0] = tok;
                                sl_ptr->h_meta[ci * 2 + 1] = s;
                                int gi = -1;
                                for (int g = (int)grps.size() - 1; g >= 0; --g)
                                    if (grps[(size_t)g].e == e && grps[(size_t)g].m < 4) { gi = g; break; }
                                if (gi < 0) { gi = (int)grps.size(); grps.push_back({e, 0, {}, {}}); }
                                int mi = grps[(size_t)gi].m++;
                                grps[(size_t)gi].xi[mi] = xi; grps[(size_t)gi].yi[mi] = ci;
                            }
                        }
                    }
                    sl_ptr->n_hot = n_hot; sl_ptr->n_cold = n_cold; sl_ptr->n_pcie = n_pcie;
                    sl_ptr->cold_exp_cnt = grps.size();

                    if (n_cold > 0) {
                        const size_t need_h = (size_t)n_cold * (size_t)N_ff;
                        if (ring_ptr->up_buf.size()   < need_h) ring_ptr->up_buf.resize(need_h);
                        if (ring_ptr->gate_buf.size() < need_h) ring_ptr->gate_buf.resize(need_h);
                        const int ng = (int)grps.size();

                        // Step 1: Parallel up + gate for all cold expert groups (row-blocked across 12 threads)
                        const int rb_ff = 32, nrb_ff = (N_ff + rb_ff - 1) / rb_ff;
                        const int tot_ug = ng * 2 * nrb_ff;
                        std::atomic<int> nt_ug{0};
                        em_cpu_pool().run_parallel([&](int) {
                            while (true) {
                                int t = nt_ug.fetch_add(1, std::memory_order_relaxed);
                                if (t >= tot_ug) break;
                                int gi = t / (2 * nrb_ff), rem = t - gi * (2 * nrb_ff);
                                int is_gate = rem / nrb_ff, rb = rem % nrb_ff;
                                int r0 = rb * rb_ff, r1 = std::min(N_ff, r0 + rb_ff);
                                const CGrp & g = grps[(size_t)gi];
                                const float * xps[4]; float * yps[4];
                                float * ob = is_gate ? ring_ptr->gate_buf.data() : ring_ptr->up_buf.data();
                                for (int m = 0; m < g.m; ++m) {
                                    xps[m] = ring_ptr->x_wht_buf.data() + (size_t)g.xi[m] * D_emb;
                                    yps[m] = ob + (size_t)g.yi[m] * N_ff;
                                }
                                em_cpu_gemv_rows(fmt, is_gate ? *cg : *cu, g.e, xps, yps, g.m, N_ff, D_emb, 0, r0, r1);
                            }
                        });

                        // Step 2: SwiGLU + WHT128(h) + FP16-round in-place into up_buf (tiny 2 KB/expert in L1!)
                        for (int ci = 0; ci < n_cold; ++ci) {
                            float * u = ring_ptr->up_buf.data()   + (size_t)ci * N_ff;
                            float * g = ring_ptr->gate_buf.data() + (size_t)ci * N_ff;
                            for (int i = 0; i < N_ff; ++i) {
                                float gv = g[i];
                                u[i] = (gv / (1.0f + expf(-gv))) * u[i];
                            }
                            if (had_d && (N_ff % 128 == 0)) em_cpu_wht128_inplace(u, N_ff);
                            em_cpu_round_f16_inplace(u, N_ff); // Exact FP16 input match with GPU!
                        }

                        // Step 3: Parallel down projection directly into pinned ring[r].h_y!
                        const int rb_dn = 64, nrb_dn = (D_emb + rb_dn - 1) / rb_dn;
                        const int tot_dn = ng * nrb_dn;
                        std::atomic<int> nt_dn{0};
                        em_cpu_pool().run_parallel([&](int) {
                            while (true) {
                                int t = nt_dn.fetch_add(1, std::memory_order_relaxed);
                                if (t >= tot_dn) break;
                                int gi = t / nrb_dn, rb = t % nrb_dn;
                                int r0 = rb * rb_dn, r1 = std::min(D_emb, r0 + rb_dn);
                                const CGrp & g = grps[(size_t)gi];
                                const float * xps[4]; float * yps[4];
                                for (int m = 0; m < g.m; ++m) {
                                    xps[m] = ring_ptr->up_buf.data() + (size_t)g.yi[m] * N_ff;
                                    yps[m] = sl_ptr->h_y             + (size_t)g.yi[m] * D_emb;
                                }
                                em_cpu_gemv_rows(fmt, *cd, g.e, xps, yps, g.m, D_emb, N_ff, 0, r0, r1);
                            }
                        });
                    }
                    sl_ptr->cpu_ms = std::chrono::duration<double, std::milli>(clk::now() - t1).count();
                });
                if (do_prof) {
                    (void)hipEventRecord(pp.ev[2], stream); (void)hipEventSynchronize(pp.ev[2]);
                    float xc = 0, kr = 0;
                    (void)hipEventElapsedTime(&xc, pp.ev[0], pp.ev[1]); (void)hipEventElapsedTime(&kr, pp.ev[1], pp.ev[2]);
                    auto & zn = pp.z[p_phase][p_zone]; zn.calls++; zn.tokens += n_tokens; zn.xcast_ms += xc; zn.kern_ms += kr;
                }
                return true;
            }

            if (is_fused_triple && (em->role == 1 || em->role == 2) &&
                ring.tri.active && ring.tri.blk_id == em->blk_id && ring.tri.ids_ptr == ids->data && em->role != ring.tri.first_role)
            {
                // FUSED PHASE 2 (second of gate/up): GPU runs hot + PCIe-cold ONLY; CPU is already running fused triple in parallel!
                launch_gpu_hybrid(c.d_exp_to_slot, gpu_cold_pk);
                if (do_prof) {
                    (void)hipEventRecord(pp.ev[2], stream); (void)hipEventSynchronize(pp.ev[2]);
                    float xc = 0, kr = 0;
                    (void)hipEventElapsedTime(&xc, pp.ev[0], pp.ev[1]); (void)hipEventElapsedTime(&kr, pp.ev[1], pp.ev[2]);
                    auto & zn = pp.z[p_phase][p_zone]; zn.calls++; zn.tokens += n_tokens; zn.xcast_ms += xc; zn.kern_ms += kr;
                }
                return true;
            }

            if (is_fused_triple && em->role == 3 && ring.tri.active && ring.tri.blk_id == em->blk_id && ring.tri.ids_ptr == ids->data) {
                // FUSED PHASE 3 (ffn_down_exps): Launch GPU hot+PCIe-cold down, wait CPU ticket, scatter ring.h_y with ZERO hipStreamSynchronize!
                launch_gpu_hybrid(c.d_exp_to_slot, gpu_cold_pk);
                em_cpu_pool().wait_async(ring.tri.ticket);
                auto & sl = ring.slots[ring.tri.ring_idx];
                if (sl.n_cold > 0) {
                    ggml_cuda_pool_alloc<float>   d_cy(ctx.pool(), (size_t)sl.n_cold * N);
                    ggml_cuda_pool_alloc<int32_t> d_cm(ctx.pool(), (size_t)sl.n_cold * 2);
                    (void)hipMemcpyAsync(d_cy.get(), sl.h_y,    (size_t)sl.n_cold * N * 4, hipMemcpyHostToDevice, stream);
                    (void)hipMemcpyAsync(d_cm.get(), sl.h_meta, (size_t)sl.n_cold * 8,     hipMemcpyHostToDevice, stream);
                    em_scatter_cold_y_kernel<<<dim3((N + 255) / 256, sl.n_cold), 256, 0, stream>>>(
                        (float *)dst->data, d_cy.get(), d_cm.get(), sl.n_cold, N, y_nb1, y_nb2);
                }
                (void)hipEventRecord(sl.ev_consumed, stream);
                sl.in_flight = true;
                ring.tri.active = false;
                if (do_prof) {
                    (void)hipEventRecord(pp.ev[2], stream); (void)hipEventSynchronize(pp.ev[2]);
                    float xc = 0, kr = 0;
                    (void)hipEventElapsedTime(&xc, pp.ev[0], pp.ev[1]); (void)hipEventElapsedTime(&kr, pp.ev[1], pp.ev[2]);
                    auto & zn = pp.z[p_phase][p_zone];
                    zn.calls++; zn.tokens += n_tokens;
                    zn.hits += (uint64_t)sl.n_hot * 3; zn.misses += (uint64_t)(sl.n_cold + sl.n_pcie) * 3;
                    zn.cpu_cold += (uint64_t)sl.n_cold * 3; zn.pcie_cold += (uint64_t)sl.n_pcie * 3;
                    zn.cold_bytes += (sl.cold_exp_cnt + (uint64_t)sl.n_pcie) * c.total_exp_bytes() * 3;
                    zn.xcast_ms += xc; zn.kern_ms += kr; zn.cpu_ms += sl.cpu_ms; zn.sync_ms += sl.sync_ms;
                }
                return true;
            }
        }
#endif // !__HIP_DEVICE_COMPILE__

        // --- B. DIRECT-COLD ZERO-SYNC GPU PATH (Prefill BT=16 LDS + Decode GEMV/BT=8, 100% HIP-Graph compatible!) ---
        if (c.mode == EM_MODE_DIRECT_COLD || c.mode == EM_MODE_HYBRID_COLD || c.mode == EM_MODE_CPU_COLD) {
            launch_gpu_hybrid(c.d_e2s_gpu_all, h_pk);
            if (do_prof) {
                (void)hipEventRecord(pp.ev[2], stream); (void)hipEventSynchronize(pp.ev[2]);
                float xc = 0, kr = 0;
                (void)hipEventElapsedTime(&xc, pp.ev[0], pp.ev[1]); (void)hipEventElapsedTime(&kr, pp.ev[1], pp.ev[2]);
                auto & zn = pp.z[p_phase][p_zone]; zn.calls++; zn.tokens += n_tokens; zn.xcast_ms += xc; zn.kern_ms += kr;
#if !defined(__HIP_DEVICE_COMPILE__)
                // Exact hit/miss/cold-tile-byte accounting in profile mode (0 overhead when off!)
                const size_t ids_len = (size_t)(n_tokens - 1) * (size_t)ids_nb1 + (size_t)n_used;
                std::vector<int32_t> tmp_ids(ids_len);
                (void)hipMemcpy(tmp_ids.data(), ids->data, ids_len * 4, hipMemcpyDeviceToHost);
                std::vector<int> exp_cnt((size_t)n_experts, 0);
                uint64_t nh = 0, nm = 0;
                for (int t = 0; t < n_tokens; ++t) {
                    for (int s = 0; s < n_used; ++s) {
                        int e = tmp_ids[(size_t)t * (size_t)ids_nb1 + (size_t)s];
                        if (has_remap && c.h_remap) e = (e >= 0 && e < n_orig) ? c.h_remap[e] : 0;
                        if (e < 0 || e >= n_experts) e = 0;
                        if (c.h_exp_to_slot[(size_t)e] >= 0) nh++;
                        else { nm++; exp_cnt[(size_t)e]++; }
                    }
                }
                const int BT = (n_tokens == 1) ? 1 : ((n_tokens >= 16) ? 16 : 8);
                uint64_t cold_tiles = 0;
                for (int e = 0; e < n_experts; ++e) if (exp_cnt[(size_t)e] > 0) cold_tiles += (uint64_t)((exp_cnt[(size_t)e] + BT - 1) / BT);
                zn.hits += nh; zn.misses += nm; zn.pcie_cold += nm;
                zn.cold_bytes += cold_tiles * c.total_exp_bytes();
#endif
            }
            return true;
        }

        // --- C. SINGLE-WAVE GUARDED GPU-LRU + DIRECT-COLD OVERFLOW (EM_MODE_SMART decode & EM_MODE_LRU, 100% HIP-Graph!) ---
        if (n_tokens >= 2 && n_experts <= 256) {
            const int32_t * ids_ptr = (const int32_t *)ids->data;
            int64_t eff_nb1 = ids_nb1;
            ggml_cuda_pool_alloc<int32_t> d_remapped;
            if (has_remap) {
                d_remapped.alloc(ctx.pool(), (size_t)n_tokens * n_used);
                em_remap_ids_kernel<<<(n_tokens * n_used + 255) / 256, 256, 0, stream>>>(
                    ids_ptr, c.d_remap, d_remapped.get(), n_tokens, n_used, ids_nb1, n_orig, n_experts);
                ids_ptr = d_remapped.get(); eff_nb1 = n_used;
            }
            const int P = n_tokens * n_used;
            if (n_tokens <= 4 && c.mode == EM_MODE_SMART) {
                // ALWAYS 1 single wave on decode (even when unpinned < P on T=3 Prelude/Coda!):
                // Fills up to unpinned misses into VRAM LRU; overflows Direct-Cold via bit-31 with 0 pinned evictions!
                const int max_tiles = P;
                ggml_cuda_pool_alloc<uint32_t> d_pairs(ctx.pool(), (size_t)P);
                ggml_cuda_pool_alloc<uint2>    d_all_t(ctx.pool(), (size_t)max_tiles), d_wav_t(ctx.pool(), (size_t)max_tiles);
                ggml_cuda_pool_alloc<int32_t>  d_tot_t(ctx.pool(), 1), d_wav_nt(ctx.pool(), 1);
                uint64_t hm0[2] = {0, 0};
                if (do_prof) (void)hipMemcpyAsync(hm0, c.d_stats, 16, hipMemcpyDeviceToHost, stream);
                em_moe_build_tiles_kernel<8><<<1, 256, 0, stream>>>(ids_ptr, d_pairs.get(), d_all_t.get(), d_tot_t.get(), n_tokens, n_used, n_experts, eff_nb1);
                if (do_prof) (void)hipEventRecord(pp.ev[2], stream);
                em_lru_resolve_decode_wave_kernel<<<1, 32, 0, stream>>>(
                    d_all_t.get(), d_tot_t.get(), c.d_exp_to_slot, c.d_slot_to_exp, c.d_slot_tick, c.d_tick,
                    c.d_miss_exp, c.d_miss_slot, c.d_n_misses, d_wav_t.get(), d_wav_nt.get(), c.d_stats,
                    c.cache_slots, c.n_pinned);
                if (do_prof) (void)hipEventRecord(pp.ev[3], stream);
                const int fill_y = std::max(1, std::min(P, c.cache_slots - c.n_pinned));
                em_lru_fill_misses_kernel<<<dim3(64, fill_y), 256, 0, stream>>>(
                    c.d_cache, c.d_miss_exp, c.d_miss_slot, c.d_n_misses, h_pk,
                    c.d_plane_off[0], c.d_plane_off[1], c.d_plane_off[2], c.d_plane_off[3],
                    c.exp_bytes[0], c.exp_bytes[1], c.exp_bytes[2], c.exp_bytes[3]);
                if (do_prof) (void)hipEventRecord(pp.ev[4], stream);
                em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                    em_gemm_lds_moe_kernel<ft.value, 8><<<dim3(gx, max_tiles), 256, 0, stream>>>(
                        d_pk, d_pairs.get(), d_wav_t.get(), d_wav_nt.get(), x_h2, (float *)dst->data,
                        N, K, ne11, is_w13, y_nb1, y_nb2, nullptr, h_pk);
                });
                if (do_prof) {
                    (void)hipEventRecord(pp.ev[5], stream); (void)hipEventSynchronize(pp.ev[5]);
                    uint64_t hm1[2] = {0, 0}; (void)hipMemcpy(hm1, c.d_stats, 16, hipMemcpyDeviceToHost);
                    float xc = 0, a = 0, b = 0, d = 0;
                    (void)hipEventElapsedTime(&xc, pp.ev[0], pp.ev[1]);
                    (void)hipEventElapsedTime(&a, pp.ev[2], pp.ev[3]);
                    (void)hipEventElapsedTime(&b, pp.ev[3], pp.ev[4]);
                    (void)hipEventElapsedTime(&d, pp.ev[4], pp.ev[5]);
                    auto & zn = pp.z[p_phase][p_zone];
                    uint64_t dh = hm1[0] - hm0[0], dm = hm1[1] - hm0[1];
                    zn.calls++; zn.tokens += n_tokens; zn.hits += dh; zn.misses += dm;
                    zn.cold_bytes += dm * c.total_exp_bytes();
                    zn.xcast_ms += xc; zn.resolve_ms += a; zn.dma_ms += b; zn.kern_ms += d;
                }
                return true;
            }
            const bool bt16 = (n_tokens >= 16);
            const int BT = bt16 ? 16 : 8;
            const int max_tiles = (P + BT - 1) / BT + n_experts;
            ggml_cuda_pool_alloc<uint32_t> d_pairs(ctx.pool(), (size_t)P);
            ggml_cuda_pool_alloc<uint2>    d_all_t(ctx.pool(), (size_t)max_tiles), d_wav_t(ctx.pool(), (size_t)max_tiles);
            ggml_cuda_pool_alloc<int32_t>  d_tot_t(ctx.pool(), 1), d_wav_nt(ctx.pool(), 1);

            if (bt16) em_moe_build_tiles_kernel<16><<<1, 256, 0, stream>>>(ids_ptr, d_pairs.get(), d_all_t.get(), d_tot_t.get(), n_tokens, n_used, n_experts, eff_nb1);
            else      em_moe_build_tiles_kernel<8> <<<1, 256, 0, stream>>>(ids_ptr, d_pairs.get(), d_all_t.get(), d_tot_t.get(), n_tokens, n_used, n_experts, eff_nb1);

            // Guarded wave planner (fixes I-P1: never evicts pinned slots!)
            const EmWavePlan wp = em_compute_wave_plan(P, n_experts, c.cache_slots, c.n_pinned);
            const int wave_size = std::max(1, wp.wave_size);
            const int grid_tiles = wp.single_wave ? P : max_tiles;
            uint64_t hm0[2] = {0, 0};
            if (do_prof) (void)hipMemcpyAsync(hm0, c.d_stats, 16, hipMemcpyDeviceToHost, stream);
            double wr = 0, wd = 0, wk = 0;

            for (int e0 = 0; e0 < n_experts; e0 += wave_size) {
                const int e1 = std::min(n_experts, e0 + wave_size);
                const int wex = wp.single_wave ? P : (e1 - e0);
                if (do_prof) (void)hipEventRecord(pp.ev[2], stream);
                if (bt16) em_lru_resolve_wave_kernel<5><<<1, 32, 0, stream>>>(d_all_t.get(), d_tot_t.get(), c.d_exp_to_slot, c.d_slot_to_exp, c.d_slot_tick, c.d_tick, c.d_miss_exp, c.d_miss_slot, c.d_n_misses, d_wav_t.get(), d_wav_nt.get(), c.d_stats, e0, e1, c.cache_slots, c.n_pinned);
                else      em_lru_resolve_wave_kernel<4><<<1, 32, 0, stream>>>(d_all_t.get(), d_tot_t.get(), c.d_exp_to_slot, c.d_slot_to_exp, c.d_slot_tick, c.d_tick, c.d_miss_exp, c.d_miss_slot, c.d_n_misses, d_wav_t.get(), d_wav_nt.get(), c.d_stats, e0, e1, c.cache_slots, c.n_pinned);
                if (do_prof) (void)hipEventRecord(pp.ev[3], stream);
                em_lru_fill_misses_kernel<<<dim3(64, wex), 256, 0, stream>>>(
                    c.d_cache, c.d_miss_exp, c.d_miss_slot, c.d_n_misses, h_pk,
                    c.d_plane_off[0], c.d_plane_off[1], c.d_plane_off[2], c.d_plane_off[3],
                    c.exp_bytes[0], c.exp_bytes[1], c.exp_bytes[2], c.exp_bytes[3]);
                if (do_prof) (void)hipEventRecord(pp.ev[4], stream);
                em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                    if (bt16) em_gemm_lds_moe_kernel<ft.value, 16><<<dim3(gx, grid_tiles), 256, 0, stream>>>(d_pk, d_pairs.get(), d_wav_t.get(), d_wav_nt.get(), x_h2, (float *)dst->data, N, K, ne11, is_w13, y_nb1, y_nb2, nullptr, EmPlanePack{});
                    else      em_gemm_lds_moe_kernel<ft.value, 8> <<<dim3(gx, grid_tiles), 256, 0, stream>>>(d_pk, d_pairs.get(), d_wav_t.get(), d_wav_nt.get(), x_h2, (float *)dst->data, N, K, ne11, is_w13, y_nb1, y_nb2, nullptr, EmPlanePack{});
                });
                if (do_prof) {
                    (void)hipEventRecord(pp.ev[5], stream); (void)hipEventSynchronize(pp.ev[5]);
                    float a = 0, b = 0, d = 0;
                    (void)hipEventElapsedTime(&a, pp.ev[2], pp.ev[3]); (void)hipEventElapsedTime(&b, pp.ev[3], pp.ev[4]); (void)hipEventElapsedTime(&d, pp.ev[4], pp.ev[5]);
                    wr += a; wd += b; wk += d;
                }
            }
            if (do_prof) {
                uint64_t hm1[2] = {0, 0}; (void)hipMemcpy(hm1, c.d_stats, 16, hipMemcpyDeviceToHost);
                float xc = 0; (void)hipEventElapsedTime(&xc, pp.ev[0], pp.ev[1]);
                auto & zn = pp.z[p_phase][p_zone];
                uint64_t dh = hm1[0] - hm0[0], dm = hm1[1] - hm0[1];
                zn.calls++; zn.tokens += n_tokens; zn.hits += dh; zn.misses += dm;
                zn.cold_bytes += dm * c.total_exp_bytes();
                zn.xcast_ms += xc; zn.resolve_ms += wr; zn.dma_ms += wd; zn.kern_ms += wk;
            }
            return true;
        }

        uint64_t hm0_1[2] = {0, 0};
        if (do_prof) (void)hipMemcpyAsync(hm0_1, c.d_stats, 16, hipMemcpyDeviceToHost, stream);
        for (int t = 0; t < n_tokens; ++t) {
            const int32_t * d_tids = (const int32_t *)ids->data + (size_t)t * ids_nb1;
            if (do_prof) (void)hipEventRecord(pp.ev[2], stream);
            em_lru_resolve_kernel<<<1, 32, 0, stream>>>(
                d_tids, c.d_remap, c.d_exp_to_slot, c.d_slot_to_exp, c.d_slot_tick, c.d_tick,
                c.d_slot_ids, c.d_miss_exp, c.d_miss_slot, c.d_n_misses, c.d_stats,
                n_used, c.n_orig_experts, c.n_experts, c.cache_slots, c.n_pinned);
            if (do_prof) (void)hipEventRecord(pp.ev[3], stream);
            em_lru_fill_misses_kernel<<<dim3(64, n_used), 256, 0, stream>>>(
                c.d_cache, c.d_miss_exp, c.d_miss_slot, c.d_n_misses, h_pk,
                c.d_plane_off[0], c.d_plane_off[1], c.d_plane_off[2], c.d_plane_off[3],
                c.exp_bytes[0], c.exp_bytes[1], c.exp_bytes[2], c.exp_bytes[3]);
            if (do_prof) (void)hipEventRecord(pp.ev[4], stream);
            const uint32_t * x_tok = x_h2 + (size_t)t * ne11 * (K >> 1);
            float * y_tok = (float *)dst->data + (size_t)t * y_nb2;
            em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                em_gemv_moe_kernel<ft.value><<<dim3(gx, n_used, 1), 256, 0, stream>>>(
                    d_pk, c.d_slot_ids, nullptr, x_tok, y_tok, N, K, ne11, is_w13,
                    c.cache_slots, c.cache_slots, n_used, y_nb1, y_nb2, nullptr, h_pk);
            });
            if (do_prof) {
                (void)hipEventRecord(pp.ev[5], stream); (void)hipEventSynchronize(pp.ev[5]);
                float xc = 0, a = 0, b = 0, d = 0;
                (void)hipEventElapsedTime(&xc, pp.ev[0], pp.ev[1]);
                (void)hipEventElapsedTime(&a, pp.ev[2], pp.ev[3]);
                (void)hipEventElapsedTime(&b, pp.ev[3], pp.ev[4]);
                (void)hipEventElapsedTime(&d, pp.ev[4], pp.ev[5]);
                uint64_t hm1_1[2] = {0, 0}; (void)hipMemcpy(hm1_1, c.d_stats, 16, hipMemcpyDeviceToHost);
                auto & zn = pp.z[p_phase][p_zone];
                uint64_t dh = hm1_1[0] - hm0_1[0], dm = hm1_1[1] - hm0_1[1];
                zn.calls++; zn.tokens += 1; zn.hits += dh; zn.misses += dm;
                zn.cold_bytes += dm * c.total_exp_bytes();
                zn.xcast_ms += xc; zn.resolve_ms += a; zn.dma_ms += b; zn.kern_ms += d;
                hm0_1[0] = hm1_1[0]; hm0_1[1] = hm1_1[1];
            }
        }
        return true;
    }

    // ========================================================================
    // Full-VRAM MoE Path (100% resident on GPU)
    // ========================================================================
    const EmPlanePack pk = em->pack();
    const int is_w13 = em->is_w13 ? 1 : 0;
    const int gx_full = em_moe_grid_x(N, K);
    if (n_tokens < 4 || n_experts > 256) {
        const int32_t * rmp = has_remap ? em->ptr<int32_t>("remap") : nullptr;
        em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
            em_gemv_moe_kernel<ft.value><<<dim3(gx_full, n_used, n_tokens), 256, 0, stream>>>(
                pk, (const int32_t *)ids->data, rmp, x_h2, (float *)dst->data,
                N, K, ne11, is_w13, n_orig, n_experts, ids_nb1, y_nb1, y_nb2, nullptr, EmPlanePack{});
        });
        return true;
    }

    const int32_t * ids_ptr = (const int32_t *)ids->data;
    ggml_cuda_pool_alloc<int32_t> d_remapped(ctx.pool(), has_remap ? (size_t)n_tokens * n_used : 0);
    if (has_remap) {
        em_remap_ids_kernel<<<(n_tokens * n_used + 255) / 256, 256, 0, stream>>>(
            ids_ptr, em->ptr<int32_t>("remap"), d_remapped.get(), n_tokens, n_used, ids_nb1, n_orig, n_experts);
        ids_ptr = d_remapped.get(); ids_nb1 = n_used;
    }
    const int P = n_tokens * n_used;
    const bool bt16 = (n_tokens >= 16);
    const int BT = bt16 ? 16 : 8, max_tiles = (P + BT - 1) / BT + n_experts;
    ggml_cuda_pool_alloc<uint32_t> d_pairs(ctx.pool(), (size_t)P);
    ggml_cuda_pool_alloc<uint2>    d_tiles(ctx.pool(), (size_t)max_tiles);
    ggml_cuda_pool_alloc<int32_t>  d_nt(ctx.pool(), 1);
    if (bt16) {
        em_moe_build_tiles_kernel<16><<<1, 256, 0, stream>>>(ids_ptr, d_pairs.get(), d_tiles.get(), d_nt.get(), n_tokens, n_used, n_experts, ids_nb1);
        em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
            em_gemm_lds_moe_kernel<ft.value, 16><<<dim3(gx_full, max_tiles), 256, 0, stream>>>(
                pk, d_pairs.get(), d_tiles.get(), d_nt.get(), x_h2, (float *)dst->data,
                N, K, ne11, is_w13, y_nb1, y_nb2, nullptr, EmPlanePack{});
        });
    } else {
        em_moe_build_tiles_kernel<8><<<1, 256, 0, stream>>>(ids_ptr, d_pairs.get(), d_tiles.get(), d_nt.get(), n_tokens, n_used, n_experts, ids_nb1);
        em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
            em_gemm_lds_moe_kernel<ft.value, 8><<<dim3(gx_full, max_tiles), 256, 0, stream>>>(
                pk, d_pairs.get(), d_tiles.get(), d_nt.get(), x_h2, (float *)dst->data,
                N, K, ne11, is_w13, y_nb1, y_nb2, nullptr, EmPlanePack{});
        });
    }
    return true;
}

bool ggml_cuda_emeans_try_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0], * src1 = dst->src[1];
    const EmTensor * em = emns_lookup(src0);
    if (!em) return false;
    const EmFmtDesc * d = em_fmt_desc(em->fmt);
    if (!d || !d->dense_ok) return false;
    GGML_ASSERT(src1->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);

    const int K = (int)src0->ne[0], n_tok = (int)ggml_nelements(src1);
    const int64_t dst_nb1 = dst->nb[1] / 4;
    const EmPlanePack pk = em->pack();
    hipStream_t stream = ctx.stream();
    auto run = [&](auto ft) {
        constexpr EmFormat F = ft.value;
        const int u32_r = K / ((F == EM_FMT_EM1D_Q8_G128) ? 4 : 8);
        em_dequant_or_getrows_kernel<F, false><<<dim3((u32_r + 255) / 256, n_tok), 256, 0, stream>>>(
            pk, (const int32_t *)src1->data, dst->data, 0, n_tok, K, dst_nb1);
    };
    if      (em->fmt == EM_FMT_EM1D_Q4_G64)  run(std::integral_constant<EmFormat, EM_FMT_EM1D_Q4_G64>{});
    else if (em->fmt == EM_FMT_EM1D_Q5_G64)  run(std::integral_constant<EmFormat, EM_FMT_EM1D_Q5_G64>{});
    else if (em->fmt == EM_FMT_EM1D_Q6_G64)  run(std::integral_constant<EmFormat, EM_FMT_EM1D_Q6_G64>{});
    else if (em->fmt == EM_FMT_EM1D_Q8_G128) run(std::integral_constant<EmFormat, EM_FMT_EM1D_Q8_G128>{});
    return true;
}

// ============================================================================
// 6. Universal Zero-Copy GPU-LRU Cache for Standard GGUF MoE Tensors
// ============================================================================
__global__ void std_lru_resolve_kernel(
    const int32_t * __restrict__ ids_in, int32_t * __restrict__ e2s, int32_t * __restrict__ s2e,
    uint64_t * __restrict__ stk, uint64_t * __restrict__ g_tick, int32_t * __restrict__ out_slots,
    int32_t * __restrict__ miss_exp, int32_t * __restrict__ miss_slot, int32_t * __restrict__ nm_out,
    int k_top, int n_tok, int ids_nb1, int n_exp, int cache_slots)
{
    if (threadIdx.x != 0) return;
    const int n_ids = k_top * n_tok;
    int32_t res[256]; uint64_t pmask[8] = {0,0,0,0,0,0,0,0}; uint64_t tick = g_tick[0];
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < k_top; ++k) {
            int idx = t * k_top + k, e = ids_in[t * ids_nb1 + k];
            if (e < 0 || e >= n_exp) e = 0;
            res[idx] = e;
            int s = e2s[e];
            if (s >= 0) { stk[s] = ++tick; if (s < 512) pmask[s >> 6] |= (1ULL << (s & 63)); out_slots[idx] = s; }
            else out_slots[idx] = -1;
        }
    }
    int nm = 0;
    for (int idx = 0; idx < n_ids; ++idx) {
        if (out_slots[idx] >= 0) continue;
        int e = res[idx]; if (e2s[e] >= 0) { out_slots[idx] = e2s[e]; continue; }
        int v = em_lru_pick_victim_strict(stk, pmask, cache_slots, 0); if (v < 0) v = 0;
        int old_e = s2e[v]; if (old_e >= 0) e2s[old_e] = -1;
        s2e[v] = e; e2s[e] = v; stk[v] = ++tick;
        if (v < 512) pmask[v >> 6] |= (1ULL << (v & 63));
        out_slots[idx] = v; miss_exp[nm] = e; miss_slot[nm] = v; nm++;
    }
    g_tick[0] = tick; nm_out[0] = nm;
}

__global__ void std_lru_fill_misses_kernel(
    uint8_t * __restrict__ d_cache, const uint8_t * __restrict__ h_src,
    const int32_t * __restrict__ miss_exp, const int32_t * __restrict__ miss_slot,
    const int32_t * __restrict__ nm_ptr, uint64_t eb)
{
    const int m = blockIdx.y; if (m >= nm_ptr[0]) return;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, st = (uint64_t)gridDim.x * blockDim.x;
    const uint8_t * sb = h_src + (uint64_t)miss_exp[m] * eb;
    uint8_t       * db = d_cache + (uint64_t)miss_slot[m] * eb;
    if ((((uintptr_t)sb | (uintptr_t)db) & 15ULL) == 0ULL) {
        const uint64_t n4 = eb >> 4;
        for (uint64_t i = tid; i < n4; i += st) reinterpret_cast<uint4 *>(db)[i] = reinterpret_cast<const uint4 *>(sb)[i];
        if (tid < (eb - (n4 << 4))) db[(n4 << 4) + tid] = sb[(n4 << 4) + tid];
    } else {
        for (uint64_t i = tid; i < eb; i += st) db[i] = sb[i];
    }
}

struct StdMoeCacheEntry {
    uint8_t  * h_dptr = nullptr, * d_cache = nullptr;
    int32_t  * d_e2s = nullptr, * d_s2e = nullptr, * d_out = nullptr, * d_me = nullptr, * d_ms = nullptr, * d_nm = nullptr;
    uint64_t * d_stk = nullptr, * d_gt = nullptr;
    int n_experts = 0, cache_slots = 0; uint64_t expert_bytes = 0; bool failed = false;
};
static std::mutex g_std_moe_mu;
static std::unordered_map<const void *, StdMoeCacheEntry> g_std_moe_caches;

bool ggml_cuda_std_moe_lru_prepare(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * ids,
    ggml_tensor * src0_out, ggml_tensor * ids_out)
{
    if (!src0 || !ids || !src0->data || !src0->buffer || ggml_is_emeans_type(src0->type) || src0->ne[2] < 16) return false;
    if (!ggml_backend_buft_is_host(ggml_backend_buffer_get_type(src0->buffer))) return false;
    const char * r = getenv("EMEANS_EXPERT_CACHE_RATIO_RESOLVED");
    const char * env = (r && r[0]) ? r : getenv("EMEANS_EXPERT_CACHE_RATIO");
    if (!env || !env[0]) return false;
    double ratio = atof(env);
    if (!(ratio > 0.0 && ratio < 1.0)) return false;
    ratio = std::max(0.10, std::min(0.95, ratio));

    StdMoeCacheEntry * entry = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_std_moe_mu);
        auto it = g_std_moe_caches.find(src0->data);
        if (it == g_std_moe_caches.end()) {
            StdMoeCacheEntry e; e.n_experts = (int)src0->ne[2]; e.expert_bytes = (uint64_t)src0->nb[2];
            void * mapped = nullptr;
            if (e.expert_bytes == 0 || e.expert_bytes * (uint64_t)e.n_experts > ggml_nbytes(src0) ||
                hipHostGetDevicePointer(&mapped, src0->data, 0) != hipSuccess || !mapped) {
                (void)hipGetLastError(); e.failed = true;
            } else {
                e.h_dptr = (uint8_t *)mapped;
                int min_s = std::min(e.n_experts, std::max(16, (int)ids->ne[0]));
                e.cache_slots = std::min(512, std::min(e.n_experts, std::max(min_s, (int)std::lround(e.n_experts * ratio))));
                bool ok = hipMalloc(&e.d_cache, (uint64_t)e.cache_slots * e.expert_bytes) == hipSuccess &&
                          hipMalloc(&e.d_e2s, e.n_experts * 4) == hipSuccess && hipMalloc(&e.d_s2e, e.cache_slots * 4) == hipSuccess &&
                          hipMalloc(&e.d_stk, e.cache_slots * 8) == hipSuccess && hipMalloc(&e.d_gt, 8) == hipSuccess &&
                          hipMalloc(&e.d_out, 256 * 4) == hipSuccess && hipMalloc(&e.d_me, 256 * 4) == hipSuccess &&
                          hipMalloc(&e.d_ms, 256 * 4) == hipSuccess && hipMalloc(&e.d_nm, 4) == hipSuccess;
                if (!ok) {
                    (void)hipGetLastError();
                    if (e.d_cache) (void)hipFree(e.d_cache); if (e.d_e2s) (void)hipFree(e.d_e2s); if (e.d_s2e) (void)hipFree(e.d_s2e);
                    if (e.d_stk) (void)hipFree(e.d_stk); if (e.d_gt) (void)hipFree(e.d_gt); if (e.d_out) (void)hipFree(e.d_out);
                    if (e.d_me) (void)hipFree(e.d_me); if (e.d_ms) (void)hipFree(e.d_ms); if (e.d_nm) (void)hipFree(e.d_nm);
                    e = StdMoeCacheEntry{}; e.failed = true;
                } else {
                    std::vector<int32_t> ne(e.n_experts, -1), ns(e.cache_slots, -1);
                    (void)hipMemcpy(e.d_e2s, ne.data(), ne.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(e.d_s2e, ns.data(), ns.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemset(e.d_stk, 0, e.cache_slots * 8); (void)hipMemset(e.d_gt, 0, 8);
                }
            }
            it = g_std_moe_caches.emplace(src0->data, e).first;
        }
        entry = &it->second;
    }
    if (!entry || entry->failed) return false;
    const int k_top = (int)ids->ne[0], n_tok = (int)ids->ne[1], n_ids = k_top * n_tok;
    if (n_tok <= 4 && n_ids <= 256 && n_ids <= entry->cache_slots && ids->nb[0] == 4) {
        hipStream_t st = ctx.stream();
        std_lru_resolve_kernel<<<1, 1, 0, st>>>((const int32_t *)ids->data, entry->d_e2s, entry->d_s2e, entry->d_stk, entry->d_gt,
            entry->d_out, entry->d_me, entry->d_ms, entry->d_nm, k_top, n_tok, (int)(ids->nb[1] / 4), entry->n_experts, entry->cache_slots);
        std_lru_fill_misses_kernel<<<dim3(64, n_ids), 256, 0, st>>>(entry->d_cache, entry->h_dptr, entry->d_me, entry->d_ms, entry->d_nm, entry->expert_bytes);
        *src0_out = *src0; src0_out->data = entry->d_cache; src0_out->ne[2] = entry->cache_slots;
        *ids_out  = *ids;  ids_out->data  = entry->d_out;   ids_out->nb[0] = 4; ids_out->nb[1] = (size_t)k_top * 4;
        return true;
    }
    *src0_out = *src0; src0_out->data = entry->h_dptr; *ids_out = *ids;
    return true;
}

#else
extern "C" {
bool ggml_cuda_emeans_init(const char *) { return false; }
bool ggml_cuda_emeans_init_extra(const char *) { return false; }
ggml_backend_buffer_t ggml_cuda_emeans_get_stub_buffer(ggml_backend_buffer_type_t) { return nullptr; }
void * ggml_cuda_emeans_bind_tensor(const char *, int64_t, int64_t, int64_t) { return nullptr; }
bool ggml_cuda_emeans_is_stub(const void *) { return false; }
size_t ggml_cuda_emeans_copy_raw_tensor(const char *, float *, size_t, int) { return 0; }
}
bool ggml_cuda_emeans_has(const ggml_tensor *) { return false; }
bool ggml_cuda_emeans_is_cached(const ggml_tensor *) { return false; }
bool ggml_cuda_emeans_try_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
bool ggml_cuda_emeans_try_mul_mat_id(ggml_backend_cuda_context &, ggml_tensor *) { return false; }
bool ggml_cuda_emeans_try_get_rows(ggml_backend_cuda_context &, ggml_tensor *) { return false; }
bool ggml_cuda_emeans_disable_graph() { return false; }
bool ggml_cuda_std_moe_lru_prepare(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, ggml_tensor *) { return false; }
#endif
