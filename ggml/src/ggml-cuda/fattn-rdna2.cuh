#pragma once

#include "common.cuh"
#include "fattn-common.cuh"

#ifndef GGML_RDNA2_FA_DOT8
#define GGML_RDNA2_FA_DOT8 1
#endif

template <ggml_type type>
static constexpr __device__ __host__ int ggml_cuda_fattn_rdna2_row_bytes(const int D) {
    if constexpr (type == GGML_TYPE_F16) {
        return D * int(sizeof(half));
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        return (D / QK8_0) * int(sizeof(block_q8_0));
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        return (D / QK4_0) * int(sizeof(block_q4_0));
    } else if constexpr (type == GGML_TYPE_Q4_1) {
        return (D / QK4_1) * int(sizeof(block_q4_1));
    } else {
        return 0;
    }
}

template <ggml_type type>
static constexpr __device__ __host__ int ggml_cuda_fattn_rdna2_row_stride_bytes(const int D) {
    const int row_bytes = ggml_cuda_fattn_rdna2_row_bytes<type>(D);
    // Reserve >= 8B trailing margin so aligned8 5x/3x uint2 reads never overrun a row,
    // and ensure (stride_words % 4) == 2 to avoid 4-way RDNA2 LDS bank conflicts.
    const int padded = (row_bytes + 15) & ~7;
    return ((padded / 4) % 4 == 0) ? (padded + 8) : padded;
}

template <int row_bytes, int stride_smem, int nthreads>
static __device__ __forceinline__ void ggml_cuda_fattn_rdna2_load_rows_to_smem(
        const char * GGML_CUDA_RESTRICT src,
        const int64_t s_row,
        char * GGML_CUDA_RESTRICT dst_smem,
        const int k_sup,
        const int tid,
        const int align_mode) {
    static_assert(row_bytes % 4 == 0, "row_bytes must be a multiple of 4");
    static_assert(stride_smem % 8 == 0, "stride_smem must be 8-byte aligned");

    if (align_mode == 16 && (row_bytes % 16) == 0) {
        constexpr int chunks16 = row_bytes / 16;
        const int total16 = k_sup * chunks16;
        for (int idx = tid; idx < total16; idx += nthreads) {
            const int r   = idx / chunks16;
            const int c16 = idx % chunks16;
            ((int4 *) (dst_smem + r * stride_smem))[c16] =
                ((const int4 *) (src + int64_t(r) * s_row))[c16];
        }
    } else if (align_mode >= 8 && (row_bytes % 8) == 0) {
        constexpr int chunks8 = row_bytes / 8;
        const int total8 = k_sup * chunks8;
        for (int idx = tid; idx < total8; idx += nthreads) {
            const int r  = idx / chunks8;
            const int c8 = idx % chunks8;
            ((int2 *) (dst_smem + r * stride_smem))[c8] =
                ((const int2 *) (src + int64_t(r) * s_row))[c8];
        }
    } else if (align_mode >= 4) {
        constexpr int chunks4 = row_bytes / 4;
        const int total4 = k_sup * chunks4;
        for (int idx = tid; idx < total4; idx += nthreads) {
            const int r  = idx / chunks4;
            const int c4 = idx % chunks4;
            ((int *) (dst_smem + r * stride_smem))[c4] =
                ((const int *) (src + int64_t(r) * s_row))[c4];
        }
    } else {
        constexpr int chunks2 = row_bytes / 2;
        const int total2 = k_sup * chunks2;
        for (int idx = tid; idx < total2; idx += nthreads) {
            const int r  = idx / chunks2;
            const int c2 = idx % chunks2;
            ((uint16_t *) (dst_smem + r * stride_smem))[c2] =
                ((const uint16_t *) (src + int64_t(r) * s_row))[c2];
        }
    }
}

template <ggml_type type_V, int D, int V_stride_h2, int nthreads>
static __device__ __forceinline__ void ggml_cuda_fattn_rdna2_load_v_deq_h2(
        const char * GGML_CUDA_RESTRICT src,
        const int64_t s_row,
        half2 * GGML_CUDA_RESTRICT dst_h2_smem,
        const int k_sup,
        const int tid) {
#if defined(FAST_FP16_AVAILABLE)
    constexpr dequantize_V_t dequantize_V = get_dequantize_V<type_V, half, 4>();
    constexpr int chunks_per_row = D / 4;
    const int total = k_sup * chunks_per_row;
    for (int idx = tid; idx < total; idx += nthreads) {
        const int r = idx / chunks_per_row;
        const int c = idx % chunks_per_row;
        __align__(8) half2 tmp[2];
        dequantize_V(src + int64_t(r) * s_row, tmp, c * 4);
        ((int2 *) (dst_h2_smem + r * V_stride_h2))[c] = *((const int2 *) tmp);
    }
#else
    GGML_UNUSED_VARS(src, s_row, dst_h2_smem, k_sup, tid);
#endif // defined(FAST_FP16_AVAILABLE)
}

static __device__ __forceinline__ int ggml_cuda_fattn_rdna2_align_mode(const char * ptr, const int64_t stride) {
    const uintptr_t bits = (uintptr_t) ptr | (uintptr_t) stride;
    if ((bits & 15ULL) == 0) {
        return 16;
    }
    if ((bits & 7ULL) == 0) {
        return 8;
    }
    if ((bits & 3ULL) == 0) {
        return 4;
    }
    return 2;
}

template <ggml_type type_K, int W, int cpw, int q_i32_c, int q_i32_k, int q_ds_c, int q_h2_c, int q_h2_k>
static __device__ __forceinline__ float ggml_cuda_fattn_rdna2_block_qkt(
        const char * GGML_CUDA_RESTRICT K_row,
        const int sub_lane,
        const int (&Q_i32)[q_i32_c][q_i32_k],
        const float2 (&Q_ds)[q_ds_c],
        const half2 (&Q_h2)[q_h2_c][q_h2_k],
        float (&out_terms)[cpw]) {
    if constexpr (type_K == GGML_TYPE_F16) {
        const uint2 * blk_u2 = (const uint2 *) (K_row + sub_lane * 64);
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            out_terms[jc0] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint2 v2 = blk_u2[i];
            const half2 kh0 = *((const half2 *) &v2.x);
            const half2 kh1 = *((const half2 *) &v2.y);
#pragma unroll
            for (int jc0 = 0; jc0 < cpw; ++jc0) {
                ggml_cuda_mad(out_terms[jc0], kh0, Q_h2[jc0][2 * i + 0]);
                ggml_cuda_mad(out_terms[jc0], kh1, Q_h2[jc0][2 * i + 1]);
            }
        }
    } else if constexpr (type_K == GGML_TYPE_Q8_0) {
        const int byte_start = sub_lane * int(sizeof(block_q8_0));
        const int aligned8   = byte_start & ~7;
        const int off2       = (byte_start - aligned8) >> 1;
        const int w_idx      = off2 >> 1;
        const int is_hi16    = off2 & 1;

        const uint2 * blk_u2 = (const uint2 *) (K_row + aligned8);
        uint32_t w[10];
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            const uint2 v2 = blk_u2[i];
            w[2 * i + 0] = v2.x;
            w[2 * i + 1] = v2.y;
        }

        const uint16_t d_u16 = uint16_t((w[w_idx] >> (is_hi16 * 16)) & 0xFFFFu);
        const float kd = __half2float(__ushort_as_half(d_u16));

        uint32_t k_q[8];
        if (is_hi16 == 0) {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                k_q[q] = (w[w_idx + q] >> 16) | (w[w_idx + q + 1] << 16);
            }
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                k_q[q] = w[w_idx + 1 + q];
            }
        }

#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            int sumi = 0;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                sumi = ggml_cuda_dp4a(int(k_q[q]), Q_i32[jc0][q], sumi);
            }
            out_terms[jc0] = (kd * Q_ds[jc0].x) * float(sumi);
        }
    } else if constexpr (type_K == GGML_TYPE_Q4_0) {
        const int byte_start = sub_lane * int(sizeof(block_q4_0));
        const int aligned8   = byte_start & ~7;
        const int off2       = (byte_start - aligned8) >> 1;
        const int w_idx      = off2 >> 1;
        const int is_hi16    = off2 & 1;

        const uint2 * blk_u2 = (const uint2 *) (K_row + aligned8);
        uint32_t w[6];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const uint2 v2 = blk_u2[i];
            w[2 * i + 0] = v2.x;
            w[2 * i + 1] = v2.y;
        }

        const uint16_t d_u16 = uint16_t((w[w_idx] >> (is_hi16 * 16)) & 0xFFFFu);
        const float kd = __half2float(__ushort_as_half(d_u16));

        uint32_t q_packed[4];
        if (is_hi16 == 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                q_packed[q] = (w[w_idx + q] >> 16) | (w[w_idx + q + 1] << 16);
            }
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                q_packed[q] = w[w_idx + 1 + q];
            }
        }

#if GGML_HIP_DOT8_AVAILABLE && GGML_RDNA2_FA_DOT8
        uint32_t sw = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            sw = ggml_cuda_udot8(q_packed[q], 0x11111111u, sw);
        }
        const int sw128 = int(sw << 7);

#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            uint32_t uhi = 0;
            uint32_t ulo = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uhi = ggml_cuda_udot8(q_packed[q], uint32_t(Q_i32[jc0][q + 0]), uhi);
                ulo = ggml_cuda_udot8(q_packed[q], uint32_t(Q_i32[jc0][q + 4]), ulo);
            }
            const int sumi = int((uhi << 4) + ulo) - sw128;
            out_terms[jc0] = kd * (Q_ds[jc0].x * float(sumi) - 8.0f * Q_ds[jc0].y);
        }
#else
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            int sumi = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int v_lo = int(q_packed[q] & 0x0F0F0F0Fu);
                const int v_hi = int((q_packed[q] >> 4) & 0x0F0F0F0Fu);
                sumi = ggml_cuda_dp4a(v_lo, Q_i32[jc0][q + 0], sumi);
                sumi = ggml_cuda_dp4a(v_hi, Q_i32[jc0][q + 4], sumi);
            }
            out_terms[jc0] = kd * (Q_ds[jc0].x * float(sumi) - 8.0f * Q_ds[jc0].y);
        }
#endif
    } else if constexpr (type_K == GGML_TYPE_Q4_1) {
        const int byte_start = sub_lane * int(sizeof(block_q4_1));
        const int aligned8   = byte_start & ~7;
        const int w_idx      = (byte_start - aligned8) >> 2;

        const uint2 * blk_u2 = (const uint2 *) (K_row + aligned8);
        uint32_t w[6];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const uint2 v2 = blk_u2[i];
            w[2 * i + 0] = v2.x;
            w[2 * i + 1] = v2.y;
        }

        const uint32_t dm_u32 = w[w_idx];
        const half2 dm_h2 = *((const half2 *) &dm_u32);
        const float2 kdm = __half22float2(dm_h2);

#if GGML_HIP_DOT8_AVAILABLE && GGML_RDNA2_FA_DOT8
        uint32_t sw = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            sw = ggml_cuda_udot8(w[w_idx + 1 + q], 0x11111111u, sw);
        }
        const int sw128 = int(sw << 7);

#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            uint32_t uhi = 0;
            uint32_t ulo = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t pq = w[w_idx + 1 + q];
                uhi = ggml_cuda_udot8(pq, uint32_t(Q_i32[jc0][q + 0]), uhi);
                ulo = ggml_cuda_udot8(pq, uint32_t(Q_i32[jc0][q + 4]), ulo);
            }
            const int sumi = int((uhi << 4) + ulo) - sw128;
            out_terms[jc0] = kdm.x * (Q_ds[jc0].x * float(sumi)) + kdm.y * Q_ds[jc0].y;
        }
#else
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            int sumi = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t pq = w[w_idx + 1 + q];
                const int v_lo = int(pq & 0x0F0F0F0Fu);
                const int v_hi = int((pq >> 4) & 0x0F0F0F0Fu);
                sumi = ggml_cuda_dp4a(v_lo, Q_i32[jc0][q + 0], sumi);
                sumi = ggml_cuda_dp4a(v_hi, Q_i32[jc0][q + 4], sumi);
            }
            out_terms[jc0] = kdm.x * (Q_ds[jc0].x * float(sumi)) + kdm.y * Q_ds[jc0].y;
        }
#endif
    }
    GGML_UNUSED_VARS(W, Q_i32, Q_ds, Q_h2);
    return 0.0f;
}

template <int D, int ncols1, int ncols2, int nwarps, ggml_type type_K, ggml_type type_V,
    bool use_logit_softcap, bool use_half2_vkq = true, bool pre_deq_v_smem = false, bool split_kv_smem = false>
__launch_bounds__(nwarps * WARP_SIZE, (ncols1 * ncols2) / nwarps >= 3 ? 2 : 4)
static __global__ void flash_attn_ext_rdna2(
        const float2 * Q_ptr,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_ptr,
        const float  * sinks_ptr,
        const int    * KV_max_ptr,
        const int    * KV_rows_ptr,
        float        * dst_ptr,
        float2       * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t s11,  const int32_t s12,  const int64_t s13,
                            const int32_t s21,  const int32_t s22,  const int64_t s23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias) {
#if defined(FLASH_ATTN_AVAILABLE) && defined(GGML_USE_HIP) && defined(RDNA2)
    GGML_UNUSED_VARS(KV_rows_ptr, ne00, ne03, ne10, ne13, ne31, bias);

    static_assert(D == 64 || D == 128 || D == 256, "fattn-rdna2 requires D in {64, 128, 256}");
    static_assert(type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0 || type_K == GGML_TYPE_Q4_0 || type_K == GGML_TYPE_Q4_1, "unsupported type_K");
    static_assert(type_V == GGML_TYPE_F16 || type_V == GGML_TYPE_Q8_0 || type_V == GGML_TYPE_Q4_0 || type_V == GGML_TYPE_Q4_1, "unsupported type_V");
    static_assert(ncols1 >= 1 && ncols1 <= 4, "bad ncols1");
    static_assert(ncols2 == 1 || ncols2 == 2 || ncols2 == 4 || ncols2 == 6, "bad ncols2");

    constexpr int ncols = ncols1 * ncols2;
    static_assert(ncols >= nwarps && ncols % nwarps == 0, "ncols must be divisible by nwarps");
    constexpr int cpw       = ncols / nwarps;
    constexpr int nthreads  = nwarps * WARP_SIZE;
    constexpr int nbatch_fa = WARP_SIZE; // 32
    constexpr int W         = D / QK8_0; // {2, 4, 8}

    constexpr int K_row_bytes   = ggml_cuda_fattn_rdna2_row_bytes<type_K>(D);
    constexpr int V_row_bytes   = ggml_cuda_fattn_rdna2_row_bytes<type_V>(D);
    constexpr int K_stride_smem = ggml_cuda_fattn_rdna2_row_stride_bytes<type_K>(D);
    constexpr int V_stride_smem = ggml_cuda_fattn_rdna2_row_stride_bytes<type_V>(D);
    constexpr int V_deq_stride  = D / 2 + 2; // +2 half2 padding for conflict-free LDS row access

    constexpr int q_q8_words     = D / int(sizeof(int));
    constexpr int q_q8_words_pad = q_q8_words < WARP_SIZE ? WARP_SIZE : q_q8_words;
    constexpr int q_q8_blocks    = D / QK8_1;
    constexpr int q_smem_stride  = ((q_q8_words_pad * int(sizeof(int)) + q_q8_blocks * int(sizeof(float2))) + 15) & ~15;

    constexpr int k_bytes_raw  = (nbatch_fa * K_stride_smem + 15) & ~15;
    constexpr int v_bytes_need = pre_deq_v_smem ? (nbatch_fa * V_deq_stride * int(sizeof(half2))) : (nbatch_fa * V_stride_smem);
    constexpr int kv_smem_req  = split_kv_smem ? (k_bytes_raw + v_bytes_need) : (k_bytes_raw > v_bytes_need ? k_bytes_raw : v_bytes_need);
    constexpr int kv_smem_bytes = kv_smem_req > (nwarps * q_smem_stride) ? kv_smem_req : (nwarps * q_smem_stride);

    const int tid      = WARP_SIZE * int(threadIdx.y) + int(threadIdx.x);
    const int sub_id   = int(threadIdx.x) / W;
    const int sub_lane = int(threadIdx.x) % W;
    __builtin_assume(tid < nthreads);

    const int col_Q_0   = int(blockIdx.x) * ncols1;
    const int ntiles_z  = (ne02 + ncols2 - 1) / ncols2;
    const int sequence  = int(blockIdx.z) / ntiles_z;
    const int head0     = int(blockIdx.z) * ncols2 - sequence * ne02;
    const int gqa_ratio = ne02 / ne12;

    const float2 * GGML_CUDA_RESTRICT Q_f2   = Q_ptr + int64_t(s03) * sequence + int64_t(s02) * head0;
    const char   * GGML_CUDA_RESTRICT K_c    = K_ptr + int64_t(s13) * sequence + int64_t(s12) * (head0 / gqa_ratio);
    const char   * GGML_CUDA_RESTRICT V_c    = V_ptr + int64_t(s23) * sequence + int64_t(s22) * (head0 / gqa_ratio);
    const half   * GGML_CUDA_RESTRICT maskh  = mask_ptr ? mask_ptr + s33 * (sequence % ne33) + s32 * (head0 % ne32) : nullptr;
    const float  * GGML_CUDA_RESTRICT sinks  = sinks_ptr;
    const int    * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;
    float        * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2       * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, head0, n_head_log2, m0, m1) : 1.0f;

    __shared__ __align__(16) char KV_smem[kv_smem_bytes];

    constexpr bool k_is_f16 = type_K == GGML_TYPE_F16;
    int    Q_i32[k_is_f16 ? 1 : cpw][k_is_f16 ? 1 : 8];
    float2 Q_ds [k_is_f16 ? 1 : cpw];
    half2  Q_h2 [k_is_f16 ? cpw : 1][k_is_f16 ? 16 : 1];

    constexpr int v_chunks      = D == 256 ? 2 : 1;
    constexpr int elems_chunk   = D == 64 ? 2 : 4;
    constexpr int vkq_h2_elems  = D / (2 * WARP_SIZE); // {1, 2, 4} for D={64, 128, 256}
#if defined(FAST_FP16_AVAILABLE)
    half2  VKQ_h2 [use_half2_vkq ? cpw : 1][use_half2_vkq ? vkq_h2_elems : 1] = {};
    float2 VKQ_f32[use_half2_vkq ? 1 : cpw][use_half2_vkq ? 1 : vkq_h2_elems] = {};
#else
    half2  VKQ_h2 [1][1] = {};
    float2 VKQ_f32[cpw][vkq_h2_elems] = {};
#endif

    float KQ_max[cpw];
    float KQ_sum[cpw];
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        KQ_max[jc0] = -FLT_MAX / 2.0f;
        KQ_sum[jc0] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    // Quantize warp's Q columns into Q8_1 registers (or scaled half2 registers for F16 K).
    if constexpr (k_is_f16) {
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc      = int(threadIdx.y) * cpw + jc0;
            const int j_jc    = jc / ncols2;
            const int c_jc    = jc % ncols2;
            const bool q_valid = (ncols1 == 1) || (col_Q_0 + j_jc < int(ne01.z));

            if (!q_valid) {
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    Q_h2[jc0][q] = make_half2(0.0f, 0.0f);
                }
            } else {
                const float2 * Q_col = Q_f2 + int64_t(c_jc) * s02 + int64_t(col_Q_0 + j_jc) * s01 + sub_lane * 16;
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const float2 qf = Q_col[q];
                    Q_h2[jc0][q] = make_half2(qf.x * scale, qf.y * scale);
                }
            }
        }
    } else {
        int    * tmp_q_i32 = (int    *) (KV_smem + int(threadIdx.y) * q_smem_stride);
        float2 * tmp_q_ds  = (float2 *) (tmp_q_i32 + q_q8_words_pad);

#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc      = int(threadIdx.y) * cpw + jc0;
            const int j_jc    = jc / ncols2;
            const int c_jc    = jc % ncols2;
            const bool q_valid = (ncols1 == 1) || (col_Q_0 + j_jc < int(ne01.z));

            if (!q_valid) {
                Q_ds[jc0] = make_float2(0.0f, 0.0f);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    Q_i32[jc0][q] = 0;
                }
            } else {
                const float * Q_f = (const float *) (Q_f2 + int64_t(c_jc) * s02 + int64_t(col_Q_0 + j_jc) * s01);
                constexpr int quant_ni = q_q8_words < WARP_SIZE ? q_q8_words : WARP_SIZE;
#pragma unroll
                for (int i0 = 0; i0 < q_q8_words; i0 += WARP_SIZE) {
                    quantize_q8_1_to_shared<float2, quant_ni>(
                        Q_f + i0 * int(sizeof(int)), scale, tmp_q_i32 + i0, tmp_q_ds + i0 / QI8_1);
                }
                ggml_cuda_syncwarp();
                Q_ds[jc0] = tmp_q_ds[sub_lane];
#if GGML_HIP_DOT8_AVAILABLE && GGML_RDNA2_FA_DOT8
                if constexpr (type_K == GGML_TYPE_Q4_0 || type_K == GGML_TYPE_Q4_1) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t u0 = uint32_t(tmp_q_i32[sub_lane * 8 + q + 0]);
                        const uint32_t u1 = uint32_t(tmp_q_i32[sub_lane * 8 + q + 4]);
                        uint32_t yh, yl;
                        ggml_hip_pack_u8_pair_to_u4(u0, u1, yh, yl);
                        Q_i32[jc0][q + 0] = int(yh);
                        Q_i32[jc0][q + 4] = int(yl);
                    }
                } else
#endif
                {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        Q_i32[jc0][q] = tmp_q_i32[sub_lane * 8 + q];
                    }
                }
                ggml_cuda_syncwarp();
            }
        }
        __syncthreads();
    }

    const int k_VKQ_max  = KV_max ? KV_max[sequence * int(gridDim.x) + int(blockIdx.x)] : ne11;
    const int k_align    = ggml_cuda_fattn_rdna2_align_mode(K_c, s11);
    const int v_align    = ggml_cuda_fattn_rdna2_align_mode(V_c, s21);
    const bool same_kv   = (type_K == type_V) && (K_c == V_c) && (s11 == s21);

    const char * K_tile = K_c + int64_t(blockIdx.y) * nbatch_fa * s11;
    const char * V_tile = V_c + int64_t(blockIdx.y) * nbatch_fa * s21;
    const int64_t k_step_bytes = int64_t(gridDim.y) * nbatch_fa * s11;
    const int64_t v_step_bytes = int64_t(gridDim.y) * nbatch_fa * s21;

    char * const K_smem_ptr = KV_smem;
    char * const V_smem_raw = split_kv_smem ? (KV_smem + k_bytes_raw) : KV_smem;
    half2 * const V_smem_h2 = (half2 *) (split_kv_smem ? (KV_smem + k_bytes_raw) : KV_smem);

    auto process_tile = [&](const int k_VKQ_0, const int k_sup, const bool full_tile) {
        if constexpr (split_kv_smem) {
            ggml_cuda_fattn_rdna2_load_rows_to_smem<K_row_bytes, K_stride_smem, nthreads>(
                K_tile, s11, K_smem_ptr, k_sup, tid, k_align);
            if constexpr (pre_deq_v_smem) {
                ggml_cuda_fattn_rdna2_load_v_deq_h2<type_V, D, V_deq_stride, nthreads>(
                    V_tile, s21, V_smem_h2, k_sup, tid);
            } else {
                if (!same_kv) {
                    ggml_cuda_fattn_rdna2_load_rows_to_smem<V_row_bytes, V_stride_smem, nthreads>(
                        V_tile, s21, V_smem_raw, k_sup, tid, v_align);
                }
            }
            __syncthreads();
        } else {
            ggml_cuda_fattn_rdna2_load_rows_to_smem<K_row_bytes, K_stride_smem, nthreads>(
                K_tile, s11, K_smem_ptr, k_sup, tid, k_align);
            __syncthreads();
        }

        float kq_lane[cpw];
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            kq_lane[jc0] = -FLT_MAX / 2.0f;
        }

#pragma unroll
        for (int s = 0; s < W; ++s) {
            const int r       = W * sub_id + s;
            const bool r_valid = full_tile || (r < k_sup);
            const int r_safe  = r_valid ? r : 0;
            const char * K_row = K_smem_ptr + r_safe * K_stride_smem;

            float terms[cpw];
            ggml_cuda_fattn_rdna2_block_qkt<type_K, W, cpw>(K_row, sub_lane, Q_i32, Q_ds, Q_h2, terms);

#pragma unroll
            for (int jc0 = 0; jc0 < cpw; ++jc0) {
                const float term = r_valid ? terms[jc0] : 0.0f;
                float sum = warp_reduce_sum<W>(term);
                if (sub_lane == s && r_valid) {
                    if constexpr (use_logit_softcap) {
                        sum = logit_softcap * tanhf(sum);
                    }
                    kq_lane[jc0] = sum;
                }
            }
        }

        float p_lane[cpw];
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc      = int(threadIdx.y) * cpw + jc0;
            const int j_jc    = jc / ncols2;
            const bool q_valid = (ncols1 == 1) || (col_Q_0 + j_jc < int(ne01.z));
            const bool kv_valid = full_tile || (int(threadIdx.x) < k_sup);

            float kq_max_new = KQ_max[jc0];
            if (kv_valid) {
                const float mask_lane = (maskh && q_valid)
                    ? slope * __half2float(maskh[int64_t(col_Q_0 + j_jc) * s31 + k_VKQ_0 + int(threadIdx.x)])
                    : 0.0f;
                kq_lane[jc0] += mask_lane;
                kq_max_new = fmaxf(kq_max_new, kq_lane[jc0] + FATTN_KQ_MAX_OFFSET);
            }
            kq_max_new = warp_reduce_max<WARP_SIZE>(kq_max_new);

            const float kq_max_scale = expf(KQ_max[jc0] - kq_max_new);
            KQ_max[jc0] = kq_max_new;

            const float p_val = kv_valid ? expf(kq_lane[jc0] - KQ_max[jc0]) : 0.0f;
            p_lane[jc0] = p_val;
            KQ_sum[jc0] = KQ_sum[jc0] * kq_max_scale + warp_reduce_sum<WARP_SIZE>(p_val);

#if defined(FAST_FP16_AVAILABLE)
            if constexpr (use_half2_vkq) {
                const half2 kq_max_scale_h2 = make_half2(kq_max_scale, kq_max_scale);
#pragma unroll
                for (int i = 0; i < vkq_h2_elems; ++i) {
                    VKQ_h2[jc0][i] *= kq_max_scale_h2;
                }
            } else
#endif
            {
#pragma unroll
                for (int i = 0; i < vkq_h2_elems; ++i) {
                    VKQ_f32[jc0][i].x *= kq_max_scale;
                    VKQ_f32[jc0][i].y *= kq_max_scale;
                }
            }
        }

        if constexpr (!split_kv_smem) {
            if constexpr (pre_deq_v_smem) {
                __syncthreads();
                ggml_cuda_fattn_rdna2_load_v_deq_h2<type_V, D, V_deq_stride, nthreads>(
                    V_tile, s21, V_smem_h2, k_sup, tid);
                __syncthreads();
            } else if (!same_kv) {
                __syncthreads();
                ggml_cuda_fattn_rdna2_load_rows_to_smem<V_row_bytes, V_stride_smem, nthreads>(
                    V_tile, s21, V_smem_raw, k_sup, tid, v_align);
                __syncthreads();
            }
        }

        const char * const V_src_base = (same_kv && !pre_deq_v_smem) ? K_smem_ptr : V_smem_raw;

        auto accum_v_row = [&](const int r) {
#if defined(FAST_FP16_AVAILABLE)
            if constexpr (use_half2_vkq) {
                constexpr dequantize_V_t dequantize_V_h = get_dequantize_V<type_V, half, elems_chunk>();
                __align__(8) half2 v_reg[vkq_h2_elems];
                if constexpr (pre_deq_v_smem) {
                    const half2 * V_row_h2 = V_smem_h2 + r * V_deq_stride;
#pragma unroll
                    for (int vc = 0; vc < v_chunks; ++vc) {
                        const int h2_off = vc * 64 + int(threadIdx.x) * (elems_chunk / 2);
#pragma unroll
                        for (int e = 0; e < elems_chunk / 2; ++e) {
                            v_reg[vc * (elems_chunk / 2) + e] = V_row_h2[h2_off + e];
                        }
                    }
                } else {
                    const char * V_row = V_src_base + r * V_stride_smem;
#pragma unroll
                    for (int vc = 0; vc < v_chunks; ++vc) {
                        dequantize_V_h(V_row, &v_reg[vc * (elems_chunk / 2)], vc * 128 + int(threadIdx.x) * elems_chunk);
                    }
                }
#pragma unroll
                for (int jc0 = 0; jc0 < cpw; ++jc0) {
                    const half2 p_h2 = __half2half2(__float2half(ggml_cuda_shfl(p_lane[jc0], r, WARP_SIZE)));
#pragma unroll
                    for (int i = 0; i < vkq_h2_elems; ++i) {
                        VKQ_h2[jc0][i] += v_reg[i] * p_h2;
                    }
                }
            } else
#endif
            {
                constexpr dequantize_V_t dequantize_V_f = get_dequantize_V<type_V, float, elems_chunk>();
                float2 v_reg[vkq_h2_elems];
#if defined(FAST_FP16_AVAILABLE)
                if constexpr (pre_deq_v_smem) {
                    const half2 * V_row_h2 = V_smem_h2 + r * V_deq_stride;
#pragma unroll
                    for (int vc = 0; vc < v_chunks; ++vc) {
                        const int h2_off = vc * 64 + int(threadIdx.x) * (elems_chunk / 2);
#pragma unroll
                        for (int e = 0; e < elems_chunk / 2; ++e) {
                            v_reg[vc * (elems_chunk / 2) + e] = __half22float2(V_row_h2[h2_off + e]);
                        }
                    }
                } else
#endif
                {
                    const char * V_row = V_src_base + r * V_stride_smem;
#pragma unroll
                    for (int vc = 0; vc < v_chunks; ++vc) {
                        dequantize_V_f(V_row, &v_reg[vc * (elems_chunk / 2)], vc * 128 + int(threadIdx.x) * elems_chunk);
                    }
                }
#pragma unroll
                for (int jc0 = 0; jc0 < cpw; ++jc0) {
                    const float p = ggml_cuda_shfl(p_lane[jc0], r, WARP_SIZE);
#pragma unroll
                    for (int i = 0; i < vkq_h2_elems; ++i) {
                        VKQ_f32[jc0][i].x += v_reg[i].x * p;
                        VKQ_f32[jc0][i].y += v_reg[i].y * p;
                    }
                }
            }
        };

        if (full_tile) {
#pragma unroll 4
            for (int r = 0; r < nbatch_fa; ++r) {
                accum_v_row(r);
            }
        } else {
            for (int r = 0; r < k_sup; ++r) {
                accum_v_row(r);
            }
        }
        __syncthreads();
    };

    for (int k_VKQ_0 = int(blockIdx.y) * nbatch_fa; k_VKQ_0 < k_VKQ_max;
            k_VKQ_0 += int(gridDim.y) * nbatch_fa, K_tile += k_step_bytes, V_tile += v_step_bytes) {
        const int rem = k_VKQ_max - k_VKQ_0;
        if (rem >= nbatch_fa) {
            process_tile(k_VKQ_0, nbatch_fa, true);
        } else {
            process_tile(k_VKQ_0, rem, false);
        }
    }

    if (sinks && blockIdx.y == 0) {
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc   = int(threadIdx.y) * cpw + jc0;
            const int c_jc = jc % ncols2;
            const float sink = sinks[head0 + c_jc];

            const float kq_max_new   = fmaxf(KQ_max[jc0], sink);
            const float kq_max_scale = expf(KQ_max[jc0] - kq_max_new);
            KQ_max[jc0] = kq_max_new;
            KQ_sum[jc0] = KQ_sum[jc0] * kq_max_scale + expf(sink - KQ_max[jc0]);

#if defined(FAST_FP16_AVAILABLE)
            if constexpr (use_half2_vkq) {
                const half2 kq_max_scale_h2 = make_half2(kq_max_scale, kq_max_scale);
#pragma unroll
                for (int i = 0; i < vkq_h2_elems; ++i) {
                    VKQ_h2[jc0][i] *= kq_max_scale_h2;
                }
            } else
#endif
            {
#pragma unroll
                for (int i = 0; i < vkq_h2_elems; ++i) {
                    VKQ_f32[jc0][i].x *= kq_max_scale;
                    VKQ_f32[jc0][i].y *= kq_max_scale;
                }
            }
        }
    }

#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int jc   = int(threadIdx.y) * cpw + jc0;
        const int j_jc = jc / ncols2;
        const int c_jc = jc % ncols2;
        if (ncols1 > 1 && col_Q_0 + j_jc >= int(ne01.z)) {
            continue;
        }

        const float rowsum = gridDim.y == 1 ? KQ_sum[jc0] : 1.0f;
        const int64_t j_dst_unrolled =
            ((int64_t(sequence) * int64_t(ne01.z) + col_Q_0 + j_jc) * ne02 + head0 + c_jc) * int64_t(gridDim.y) + int64_t(blockIdx.y);

#pragma unroll
        for (int vc = 0; vc < v_chunks; ++vc) {
            float2 out_f2[elems_chunk / 2];
#pragma unroll
            for (int e = 0; e < elems_chunk / 2; ++e) {
                float2 val;
#if defined(FAST_FP16_AVAILABLE)
                if constexpr (use_half2_vkq) {
                    val = __half22float2(VKQ_h2[jc0][vc * (elems_chunk / 2) + e]);
                } else
#endif
                {
                    val = VKQ_f32[jc0][vc * (elems_chunk / 2) + e];
                }
                val.x = fattn_normalize(val.x, rowsum);
                val.y = fattn_normalize(val.y, rowsum);
                out_f2[e] = val;
            }
            float * dst_chunk = &dst[j_dst_unrolled * D + vc * 128 + int(threadIdx.x) * elems_chunk];
            if constexpr (elems_chunk == 2) {
                *((float2 *) dst_chunk) = out_f2[0];
            } else {
                *((float4 *) dst_chunk) = make_float4(out_f2[0].x, out_f2[0].y, out_f2[1].x, out_f2[1].y);
            }
        }

        if (gridDim.y != 1 && threadIdx.x == 0) {
            dst_meta[j_dst_unrolled] = make_float2(KQ_max[jc0], KQ_sum[jc0]);
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              s01,  s02,  s03,
        ne10, ne11, ne12, ne13,
              s11,  s12,  s13,
              s21,  s22,  s23,
              ne31, ne32, ne33,
              s31,  s32,  s33, bias);
#if defined(GGML_USE_HIP)
    __builtin_trap();
#else
    NO_DEVICE_CODE;
#endif
#endif // defined(FLASH_ATTN_AVAILABLE) && defined(GGML_USE_HIP) && defined(RDNA2)
}

template <int D, int ncols1, int ncols2, int nwarps, ggml_type type_K, ggml_type type_V,
    bool use_half2_vkq = true, bool pre_deq_v_smem = false, bool split_kv_smem = false>
static void ggml_cuda_flash_attn_ext_rdna2_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const float logit_softcap) {
    constexpr size_t nbytes_shared = 0;
    constexpr bool need_f16_K = type_K == GGML_TYPE_F16;
    constexpr bool need_f16_V = type_V == GGML_TYPE_F16;
    fattn_kernel_t fattn_kernel = logit_softcap == 0.0f
        ? flash_attn_ext_rdna2<D, ncols1, ncols2, nwarps, type_K, type_V, false, use_half2_vkq, pre_deq_v_smem, split_kv_smem>
        : flash_attn_ext_rdna2<D, ncols1, ncols2, nwarps, type_K, type_V, true,  use_half2_vkq, pre_deq_v_smem, split_kv_smem>;
    launch_fattn<D, ncols1, ncols2, char, char>(ctx, dst, fattn_kernel, nwarps, nbytes_shared, WARP_SIZE, need_f16_K, need_f16_V, false, false);
}
