#pragma once

#include "emeans.cuh"

#if defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(GGML_USE_CUDA)

#ifdef GGML_USE_HIP
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define EM_LAUNCH_BOUNDS      __attribute__((amdgpu_flat_work_group_size(256, 256)))
#define EM_LAUNCH_BOUNDS_GEMV __attribute__((amdgpu_flat_work_group_size(256, 256)))
#define EM_SHFL(v, lane, w)  __shfl((v), (lane), (w))
#define EM_SHFL_UP(v, d)     __shfl_up((v), (d), 32)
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
#define EM_SHFL_UP(v, d)        __shfl_up_sync(0xFFFFFFFFu, (v), (d), 32)
#define EM_SHFL_XOR(v, off)     __shfl_xor_sync(0xFFFFFFFFu, (v), (off), 32)
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

// ============================================================================
// 1. Format Descriptors
// ============================================================================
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
            constexpr float inv127 = 1.0f / 127.0f;
            const uint32_t wa = qw[w*2], wb = qw[w*2+1];
            wh2[0] = em_f2_to_h2_u32((float)em_i8_at(wa, 0) * inv127, (float)em_i8_at(wa, 1) * inv127);
            wh2[1] = em_f2_to_h2_u32((float)em_i8_at(wa, 2) * inv127, (float)em_i8_at(wa, 3) * inv127);
            wh2[2] = em_f2_to_h2_u32((float)em_i8_at(wb, 0) * inv127, (float)em_i8_at(wb, 1) * inv127);
            wh2[3] = em_f2_to_h2_u32((float)em_i8_at(wb, 2) * inv127, (float)em_i8_at(wb, 3) * inv127);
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
    __shared__ float smem[2][128];
    const int tid = threadIdx.x, k = blockIdx.x * 128 + tid, s = blockIdx.y, t = blockIdx.z;
    if (s >= ne11 || t >= n_tok || k >= K) return;
    float v = src[(size_t)t * nb2 + (size_t)s * nb1 + k];
    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        const float o = EM_SHFL_XOR(v, step);
        v = (tid & step) ? (o - v) : (v + o);
    }
    smem[0][tid] = v;
    __syncthreads();
    const float o32 = smem[0][tid ^ 32];
    const float v32 = (tid & 32) ? (o32 - v) : (v + o32);
    smem[1][tid] = v32;
    __syncthreads();
    const float o64 = smem[1][tid ^ 64];
    const float v64 = (tid & 64) ? (o64 - v32) : (v32 + o64);
    dst[((size_t)t * ne11 + s) * K + k] = __float2half(v64 * 0.08838834764831845f);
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

// --- Templated Unified MoE GEMV (ALL 8 formats, K=512 2-row/wave32, VRAM hot + Direct-Cold PCIe) ---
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
            else return;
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
    __shared__ int s_cnt[512], s_off[512], s_toff[512];
    __shared__ int s_wp[8], s_wt[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, P = n_tok * n_used;
    for (int e = tid; e < n_exp; e += 256) s_cnt[e] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += 256) {
        const int tok = p / n_used, slot = p - tok * n_used;
        int e = ids[(size_t)tok * ids_nb1 + slot];
        if (e < 0 || e >= n_exp) e = 0; // I-C6: matches em_resolve_expert clamp!
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    // Warp-parallel exclusive prefix scan for n_exp <= 512 (2 experts/thread, 8 warps).
    const int e0 = tid * 2, e1 = e0 + 1;
    const int c0 = (e0 < n_exp) ? s_cnt[e0] : 0;
    const int c1 = (e1 < n_exp) ? s_cnt[e1] : 0;
    const int t0 = (c0 + BT - 1) >> DIV_S;
    const int t1 = (c1 + BT - 1) >> DIV_S;
    int p_sum = c0 + c1, t_sum = t0 + t1;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up_p = EM_SHFL_UP(p_sum, d);
        const int up_t = EM_SHFL_UP(t_sum, d);
        if (lane >= d) { p_sum += up_p; t_sum += up_t; }
    }
    if (lane == 31) { s_wp[warp] = p_sum; s_wt[warp] = t_sum; }
    __syncthreads();
    if (warp == 0) {
        int wp = (lane < 8) ? s_wp[lane] : 0;
        int wt = (lane < 8) ? s_wt[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int up_p = EM_SHFL_UP(wp, d);
            const int up_t = EM_SHFL_UP(wt, d);
            if (lane >= d) { wp += up_p; wt += up_t; }
        }
        if (lane < 8) { s_wp[lane] = wp; s_wt[lane] = wt; }
    }
    __syncthreads();
    const int base_p = (warp > 0) ? s_wp[warp - 1] : 0;
    const int base_t = (warp > 0) ? s_wt[warp - 1] : 0;
    const int off0   = base_p + p_sum - (c0 + c1);
    const int toff0  = base_t + t_sum - (t0 + t1);
    if (e0 < n_exp) { s_off[e0] = off0;      s_toff[e0] = toff0;      s_cnt[e0] = off0;      }
    if (e1 < n_exp) { s_off[e1] = off0 + c0; s_toff[e1] = toff0 + t0; s_cnt[e1] = off0 + c0; }
    if (tid == 0) *d_num_tiles = s_wt[7];
    __syncthreads();
    for (int p = tid; p < P; p += 256) {
        const int tok = p / n_used, slot = p - tok * n_used;
        int e = ids[(size_t)tok * ids_nb1 + slot];
        if (e < 0 || e >= n_exp) e = 0;
        sorted_pairs[atomicAdd(&s_cnt[e], 1)] = ((uint32_t)tok << 8) | (uint32_t)slot;
    }
    __syncthreads();
    for (int e = tid; e < n_exp; e += 256) {
        const int st = s_off[e], cnt = s_cnt[e] - st, tb = s_toff[e];
        for (int j = 0; j < cnt; j += BT) {
            const int c = (cnt - j < BT) ? (cnt - j) : BT;
            tiles[tb + (j >> DIV_S)] = make_uint2(((uint32_t)e << SHIFT) | (uint32_t)c, (uint32_t)(st + j));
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
    const int32_t * __restrict__ d_e2s, EmPlanePack h_pack,
    EmPlanePack stage_pk = EmPlanePack{})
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
        else if (cs <= -2 && stage_pk.p[0] != nullptr) { w_pack = stage_pk; e = -(cs + 2); }
        else if (cs == -1 && h_pack.p[0] != nullptr) w_pack = h_pack;
        else return;
    }

    constexpr int SMEM_BT = (BT >= 16) ? BT : 1;
    __shared__ uint32_t s_pairs[BT];
    __shared__ size_t   s_xbase[BT];
    __shared__ uint32_t s_x0[SMEM_BT][32], s_x1[SMEM_BT][32], s_x2[SMEM_BT][32], s_x3[SMEM_BT][32];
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
                for (int b = 0; b < BT; ++b) {
                    if (b >= cnt) break;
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
        for (int b = 0; b < BT; ++b) {
            if (b >= cnt) break;
            acc[b] = fmaf(em_gacc_to_f32(gv[b]), dec.sc_row, acc[b]);
        }
    }
    if (row < N) {
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        const bool is_leader = half_w ? ((lane & 15) == 0) : (lane == 0);
        #pragma unroll
        for (int b = 0; b < BT; ++b) {
            if (b >= cnt) break;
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

#endif // defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(GGML_USE_CUDA)
