#pragma once

#include "emeans-lru.cuh"

#if defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(GGML_USE_CUDA)

// ============================================================================
// 4. Track B: BT=64 Tile Builder, Single-Pass Cold Staging Planner &
//            2D Register-Tiled Wave32 MoE Prefill GEMM
// ============================================================================

// Unified expert-sorted tile builder for BT=64 (SHIFT=7, MASK=0x7F, n_exp <= 512).
// Clamps OOB expert ids to 0 (Invariant I-C6) and optionally reports per-expert counts.
__global__ void em_moe_build_tiles64_kernel(
    const int32_t * __restrict__ ids, uint32_t * __restrict__ sorted_pairs,
    uint2 * __restrict__ tiles, int32_t * __restrict__ d_num_tiles,
    int32_t * __restrict__ d_exp_cnt,
    int n_tok, int n_used, int n_exp, int64_t ids_nb1)
{
    constexpr int BT = 64;
    constexpr int SHIFT = 7;
    constexpr int DIV_S = 6;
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
    if (e0 < n_exp) {
        s_off[e0] = off0; s_toff[e0] = toff0; s_cnt[e0] = off0;
        if (d_exp_cnt) d_exp_cnt[e0] = c0;
    }
    if (e1 < n_exp) {
        s_off[e1] = off0 + c0; s_toff[e1] = toff0 + t0; s_cnt[e1] = off0 + c0;
        if (d_exp_cnt) d_exp_cnt[e1] = c1;
    }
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

// Single-pass cold-expert staging planner (1 block x 256 threads, zero CPU sync).
// Priority pass 1: cold experts with >128 tokens (3+ tiles).
// Priority pass 2: remaining cold experts with >64 tokens (2 tiles).
// Sentinel convention: cs >= 0 VRAM cache; cs == -1 Direct-Cold PCIe;
// cs <= -2 staged VRAM buffer at slot -(cs + 2).
__global__ void em_prefill_plan_stage_kernel(
    const int32_t * __restrict__ d_e2s, const int32_t * __restrict__ d_exp_cnt,
    int n_exp, int stage_cap,
    int32_t * __restrict__ d_prefill_e2s,
    int32_t * __restrict__ d_stage_exp, int32_t * __restrict__ d_stage_slot,
    int32_t * __restrict__ d_n_stage)
{
    __shared__ int s_claimed;
    const int tid = threadIdx.x;
    if (tid == 0) s_claimed = 0;
    __syncthreads();

    for (int e = tid; e < n_exp; e += 256) {
        const int32_t e2s = d_e2s[e];
        d_prefill_e2s[e] = e2s;
        const int cnt = d_exp_cnt ? d_exp_cnt[e] : 0;
        if (e2s == -1 && cnt > 128) {
            const int s = atomicAdd(&s_claimed, 1);
            if (s < stage_cap) {
                d_stage_exp[s] = e;
                d_stage_slot[s] = s;
                d_prefill_e2s[e] = -(s + 2);
            }
        }
    }
    __syncthreads();

    for (int e = tid; e < n_exp; e += 256) {
        if (d_prefill_e2s[e] == -1) {
            const int cnt = d_exp_cnt ? d_exp_cnt[e] : 0;
            if (cnt > 64) {
                const int s = atomicAdd(&s_claimed, 1);
                if (s < stage_cap) {
                    d_stage_exp[s] = e;
                    d_stage_slot[s] = s;
                    d_prefill_e2s[e] = -(s + 2);
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int claimed = s_claimed;
        *d_n_stage = (claimed < stage_cap) ? claimed : stage_cap;
    }
}

// Loads the per-expert LUT plane (if any) into shared memory s_lut[64].
template <EmFormat Fmt>
static __device__ __forceinline__ void em_load_lut_shared(
    const EmPlanePack & pk, int e, int tid, uint32_t * __restrict__ s_lut)
{
    if constexpr (Fmt == EM_FMT_EM1D_Q3_G64) {
        if (tid < 8) s_lut[tid] = (uint32_t)reinterpret_cast<const uint16_t *>(pk.p[3])[(size_t)e * 8 + tid];
    } else if constexpr (Fmt == EM_FMT_EM1D_Q4_G64) {
        if (tid < 16) s_lut[tid] = (uint32_t)reinterpret_cast<const uint16_t *>(pk.p[3])[(size_t)e * 16 + tid];
    } else if constexpr (Fmt == EM_FMT_EM1D_Q5_G64) {
        if (tid < 32) s_lut[tid] = (uint32_t)reinterpret_cast<const uint16_t *>(pk.p[3])[(size_t)e * 32 + tid];
    } else if constexpr (Fmt == EM_FMT_EM1D_Q6_G64) {
        if (tid < 64) s_lut[tid] = (uint32_t)reinterpret_cast<const uint16_t *>(pk.p[3])[(size_t)e * 64 + tid];
    } else if constexpr (Fmt == EM_FMT_EM2D_K8_G128) {
        if (tid < 8) s_lut[tid] = reinterpret_cast<const uint32_t *>(pk.p[3])[(size_t)e * 8 + tid];
    } else if constexpr (Fmt == EM_FMT_EM2D_K16_G128) {
        if (tid < 16) s_lut[tid] = reinterpret_cast<const uint32_t *>(pk.p[3])[(size_t)e * 16 + tid];
    } else if constexpr (Fmt == EM_FMT_EM2D_K32_G128) {
        if (tid < 32) s_lut[tid] = reinterpret_cast<const uint32_t *>(pk.p[3])[(size_t)e * 32 + tid];
    }
}

// Decodes 16 weights (8 packed half2 words wh2[0..7]) from the 16-weight chunk g16.
// Bit-for-bit identical to taking the lower/upper 16 weights of the 32-weight
// EmCodec<Fmt>::load_chunk + decode_w formulas.
template <EmFormat Fmt>
static __device__ __forceinline__ void em_decode_g16(
    const EmPlanePack & pk, size_t g16, const uint32_t * __restrict__ s_lut,
    uint32_t wh2[8])
{
    if constexpr (Fmt == EM_FMT_EM1D_Q3_G64) {
        const uint32_t lo = reinterpret_cast<const uint32_t *>(pk.p[0])[g16];
        const uint32_t hi = (uint32_t)reinterpret_cast<const uint16_t *>(pk.p[1])[g16];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t i0 = ((lo >> (p * 4)) & 3u) | (((hi >> (p * 2)) & 1u) << 2);
            const uint32_t i1 = ((lo >> (p * 4 + 2)) & 3u) | (((hi >> (p * 2 + 1)) & 1u) << 2);
            wh2[p] = em_pack_h16(s_lut[i0], s_lut[i1]);
        }
    } else if constexpr (Fmt == EM_FMT_EM1D_Q4_G64) {
        const uint2 lo = reinterpret_cast<const uint2 *>(pk.p[0])[g16];
        const uint32_t words[2] = { lo.x, lo.y };
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t byte = (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
            wh2[p] = em_pack_h16(s_lut[byte & 0xFu], s_lut[byte >> 4]);
        }
    } else if constexpr (Fmt == EM_FMT_EM1D_Q5_G64) {
        const uint2 lo = reinterpret_cast<const uint2 *>(pk.p[0])[g16];
        const uint32_t hi = (uint32_t)reinterpret_cast<const uint16_t *>(pk.p[1])[g16];
        const uint32_t words[2] = { lo.x, lo.y };
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t byte = (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
            const uint32_t i0 = (byte & 0xFu) | (((hi >> (p * 2)) & 1u) << 4);
            const uint32_t i1 = (byte >> 4)   | (((hi >> (p * 2 + 1)) & 1u) << 4);
            wh2[p] = em_pack_h16(s_lut[i0], s_lut[i1]);
        }
    } else if constexpr (Fmt == EM_FMT_EM1D_Q6_G64) {
        const uint2 lo = reinterpret_cast<const uint2 *>(pk.p[0])[g16];
        const uint32_t hi = reinterpret_cast<const uint32_t *>(pk.p[1])[g16];
        const uint32_t words[2] = { lo.x, lo.y };
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t byte = (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
            const uint32_t i0 = (byte & 0xFu) | (((hi >> (p * 4)) & 3u) << 4);
            const uint32_t i1 = (byte >> 4)   | (((hi >> (p * 4 + 2)) & 3u) << 4);
            wh2[p] = em_pack_h16(s_lut[i0], s_lut[i1]);
        }
    } else if constexpr (Fmt == EM_FMT_EM1D_Q8_G128) {
        const uint4 q = reinterpret_cast<const uint4 *>(pk.p[0])[g16];
        const uint32_t words[4] = { q.x, q.y, q.z, q.w };
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t w = words[p >> 1];
            const int b0 = (p & 1) * 2;
            constexpr float inv127 = 1.0f / 127.0f;
            wh2[p] = em_f2_to_h2_u32((float)em_i8_at(w, b0) * inv127, (float)em_i8_at(w, b0 + 1) * inv127);
        }
    } else if constexpr (Fmt == EM_FMT_EM2D_K32_G128) {
        const uint32_t lo = reinterpret_cast<const uint32_t *>(pk.p[0])[g16];
        const uint32_t hi = (uint32_t)reinterpret_cast<const uint8_t *>(pk.p[1])[g16];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t idx = ((lo >> (p * 4)) & 0xFu) | (((hi >> p) & 1u) << 4);
            wh2[p] = s_lut[idx];
        }
    } else if constexpr (Fmt == EM_FMT_EM2D_K16_G128) {
        const uint32_t lo = reinterpret_cast<const uint32_t *>(pk.p[0])[g16];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            wh2[p] = s_lut[(lo >> (p * 4)) & 0xFu];
        }
    } else if constexpr (Fmt == EM_FMT_EM2D_K8_G128) {
        const uint32_t lo = (uint32_t)reinterpret_cast<const uint16_t *>(pk.p[0])[g16];
        const uint32_t hi = (uint32_t)reinterpret_cast<const uint8_t *>(pk.p[1])[g16];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t idx = ((lo >> (p * 2)) & 3u) | (((hi >> p) & 1u) << 2);
            wh2[p] = s_lut[idx];
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
static __device__ __forceinline__ void em_ldmatrix_x4(
    uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3,
    const void * smem_ptr)
{
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

static __device__ __forceinline__ void em_mma_m16n8k16_f32_f16(
    float & d0, float & d1, float & d2, float & d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}
#endif

// 2D register-tiled Wave32 MoE prefill GEMM: BM=64, BN=64, BK=64, 256 threads (8 waves).
template <EmFormat Fmt>
__global__ EM_LAUNCH_BOUNDS
void em_gemm_2d_moe_kernel(
    EmPlanePack w_pack,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2 * __restrict__ tiles,
    const int32_t * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2,
    float * __restrict__ y_all,
    int N, int K, int ne11, int is_w13,
    int64_t y_nb1, int64_t y_nb2,
    const int32_t * __restrict__ d_e2s,
    EmPlanePack h_pack,
    EmPlanePack stage_pk)
{
    const int tile_id = blockIdx.y;
    if (d_num_tiles != nullptr && tile_id >= d_num_tiles[0]) return;

    const int tid = threadIdx.x;
    const int m0 = blockIdx.x * 64;
    const uint2 ti = tiles[tile_id];
    int e = (int)((ti.x & 0x7FFFFFFFu) >> 7);
    const int cnt = (int)(ti.x & 0x7Fu);
    const int pstart = (int)ti.y;

    if (d_e2s != nullptr) {
        const int cs = d_e2s[e];
        if (cs >= 0) {
            e = cs;
        } else if (cs <= -2 && stage_pk.p[0] != nullptr) {
            w_pack = stage_pk;
            e = -(cs + 2);
        } else if (cs == -1 && h_pack.p[0] != nullptr) {
            w_pack = h_pack;
        } else {
            return;
        }
    }

    __shared__ __align__(16) uint32_t s_lut[64];
    __shared__ uint32_t s_pairs[64];
    __shared__ size_t   s_xbase[64];
    __shared__ float    s_sc[64];

    // Preamble: LUT, sorted pair metadata and x row base offsets.
    em_load_lut_shared<Fmt>(w_pack, e, tid, s_lut);
    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok = (int)(pr >> 8), slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave >> 1;
    const int wave_n = wave & 1;
    const int load_m = tid >> 2;
    const int load_q = tid & 3;
    const int load_n = load_m;
    const uint4 * x_u4 = reinterpret_cast<const uint4 *>(x_h2);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // CUDA Tensor Core path (sm_80+ m16n8k16 / sm_75 2x m16n8k8, XOR-swizzled 0-conflict SMEM).
    __shared__ __align__(16) uint4 Ws_u4[64][8];
    __shared__ __align__(16) uint4 Xs_u4[64][8];

    const int groupID = lane >> 2;
    const int t_in_g  = lane & 3;
    const int m_w     = wave_m * 16;
    const int n_w     = wave_n * 32;
    const int lane_r  = lane & 15;
    const int lane_k  = lane >> 4;
    const int sw_l    = lane & 7;
    const int c4_0    = load_q * 2;
    const int c4_1    = c4_0 + 1;
    const int sw_m    = load_m & 7;

    const bool do_w  = (n_w < cnt);
    const bool do_n1 = (n_w + 8  < cnt);
    const bool do_n2 = (n_w + 16 < cnt);
    const bool do_n3 = (n_w + 24 < cnt);

    float acc[4][4] = {};

    for (int k_blk = 0; k_blk < (K >> 6); ++k_blk) {
        {
            const int row = m0 + load_m;
            if (load_q == 0) {
                float sc = 0.0f;
                if (row < N) {
                    const int sc_s = EmCodec<Fmt>::stride_sc(K);
                    const int g = (sc_s == (K >> 6)) ? k_blk : (k_blk >> 1);
                    const __half * scales = reinterpret_cast<const __half *>(w_pack.p[2]);
                    sc = __half2float(scales[((size_t)e * N + row) * sc_s + g]);
                }
                s_sc[load_m] = sc;
            }
            uint32_t wh2[8];
            if (row < N) {
                const size_t g16 = ((size_t)e * N + row) * (size_t)(K >> 4) + (size_t)(k_blk * 4 + load_q);
                em_decode_g16<Fmt>(w_pack, g16, s_lut, wh2);
            } else {
                #pragma unroll
                for (int p = 0; p < 8; ++p) wh2[p] = 0u;
            }
            Ws_u4[load_m][c4_0 ^ sw_m] = make_uint4(wh2[0], wh2[1], wh2[2], wh2[3]);
            Ws_u4[load_m][c4_1 ^ sw_m] = make_uint4(wh2[4], wh2[5], wh2[6], wh2[7]);
        }
        {
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
            if (load_n < cnt) {
                const size_t xb = s_xbase[load_n] + (size_t)k_blk * 8 + (size_t)load_q * 2;
                xv0 = x_u4[xb];
                xv1 = x_u4[xb + 1];
            }
            Xs_u4[load_n][c4_0 ^ sw_m] = xv0;
            Xs_u4[load_n][c4_1 ^ sw_m] = xv1;
        }
        __syncthreads();

        if (do_w) {
            float sub[4][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c4_sw = (ks * 2 + lane_k) ^ sw_l;
                uint32_t a0, a1, a2, a3;
                em_ldmatrix_x4(a0, a1, a2, a3, &Ws_u4[m_w + lane_r][c4_sw]);

                uint32_t b0, b1, b2, b3;
                em_ldmatrix_x4(b0, b1, b2, b3, &Xs_u4[n_w + lane_r][c4_sw]);
                em_mma_m16n8k16_f32_f16(sub[0][0], sub[0][1], sub[0][2], sub[0][3], a0, a1, a2, a3, b0, b2);
                if (do_n1) {
                    em_mma_m16n8k16_f32_f16(sub[1][0], sub[1][1], sub[1][2], sub[1][3], a0, a1, a2, a3, b1, b3);
                }
                if (do_n2) {
                    em_ldmatrix_x4(b0, b1, b2, b3, &Xs_u4[n_w + 16 + lane_r][c4_sw]);
                    em_mma_m16n8k16_f32_f16(sub[2][0], sub[2][1], sub[2][2], sub[2][3], a0, a1, a2, a3, b0, b2);
                    if (do_n3) {
                        em_mma_m16n8k16_f32_f16(sub[3][0], sub[3][1], sub[3][2], sub[3][3], a0, a1, a2, a3, b1, b3);
                    }
                }
            }
            const float sc0 = s_sc[m_w + groupID];
            const float sc1 = s_sc[m_w + groupID + 8];
            acc[0][0] = fmaf(sub[0][0], sc0, acc[0][0]);
            acc[0][1] = fmaf(sub[0][1], sc0, acc[0][1]);
            acc[0][2] = fmaf(sub[0][2], sc1, acc[0][2]);
            acc[0][3] = fmaf(sub[0][3], sc1, acc[0][3]);
            if (do_n1) {
                acc[1][0] = fmaf(sub[1][0], sc0, acc[1][0]);
                acc[1][1] = fmaf(sub[1][1], sc0, acc[1][1]);
                acc[1][2] = fmaf(sub[1][2], sc1, acc[1][2]);
                acc[1][3] = fmaf(sub[1][3], sc1, acc[1][3]);
            }
            if (do_n2) {
                acc[2][0] = fmaf(sub[2][0], sc0, acc[2][0]);
                acc[2][1] = fmaf(sub[2][1], sc0, acc[2][1]);
                acc[2][2] = fmaf(sub[2][2], sc1, acc[2][2]);
                acc[2][3] = fmaf(sub[2][3], sc1, acc[2][3]);
                if (do_n3) {
                    acc[3][0] = fmaf(sub[3][0], sc0, acc[3][0]);
                    acc[3][1] = fmaf(sub[3][1], sc0, acc[3][1]);
                    acc[3][2] = fmaf(sub[3][2], sc1, acc[3][2]);
                    acc[3][3] = fmaf(sub[3][3], sc1, acc[3][3]);
                }
            }
        }
        __syncthreads();
    }

    if (do_w) {
        const int row0 = m0 + m_w + groupID;
        const int row1 = row0 + 8;
        const bool v_r0 = (row0 < N);
        const bool v_r1 = (row1 < N);
        const int out_row0 = is_w13 ? ((row0 & 1) ? ((N >> 1) + (row0 >> 1)) : (row0 >> 1)) : row0;
        const int out_row1 = is_w13 ? ((row1 & 1) ? ((N >> 1) + (row1 >> 1)) : (row1 >> 1)) : row1;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            const int col0 = n_w + nb * 8 + t_in_g * 2;
            const int col1 = col0 + 1;
            if (col0 < cnt) {
                const uint32_t pr0 = s_pairs[col0];
                const size_t y0 = (size_t)(pr0 >> 8) * y_nb2 + (size_t)(pr0 & 0xFFu) * y_nb1;
                if (v_r0) y_all[y0 + out_row0] = acc[nb][0];
                if (v_r1) y_all[y0 + out_row1] = acc[nb][2];
            }
            if (col1 < cnt) {
                const uint32_t pr1 = s_pairs[col1];
                const size_t y1 = (size_t)(pr1 >> 8) * y_nb2 + (size_t)(pr1 & 0xFFu) * y_nb1;
                if (v_r0) y_all[y1 + out_row0] = acc[nb][1];
                if (v_r1) y_all[y1 + out_row1] = acc[nb][3];
            }
        }
    }
#else
    __shared__ __align__(16) uint32_t Ws[32][68];
    __shared__ __align__(16) uint32_t Xs[32][68];

    const int lm = lane >> 3;
    const int ln = lane & 7;
    const int m_base = wave_m * 16 + lm * 4;

    float acc[4][4] = {};

    for (int k_blk = 0; k_blk < (K >> 6); ++k_blk) {
        // Cooperative Ws + s_sc load/decode: row = m0 + load_m, 16 weights per load_q.
        {
            const int row = m0 + load_m;
            if (load_q == 0) {
                float sc = 0.0f;
                if (row < N) {
                    const int sc_s = EmCodec<Fmt>::stride_sc(K);
                    const int g = (sc_s == (K >> 6)) ? k_blk : (k_blk >> 1);
                    const __half * scales = reinterpret_cast<const __half *>(w_pack.p[2]);
                    sc = __half2float(scales[((size_t)e * N + row) * sc_s + g]);
                }
                s_sc[load_m] = sc;
            }
            uint32_t wh2[8];
            if (row < N) {
                const size_t g16 = ((size_t)e * N + row) * (size_t)(K >> 4) + (size_t)(k_blk * 4 + load_q);
                em_decode_g16<Fmt>(w_pack, g16, s_lut, wh2);
            } else {
                #pragma unroll
                for (int p = 0; p < 8; ++p) wh2[p] = 0u;
            }
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                Ws[(p >> 1) * 8 + load_q * 2 + (p & 1)][load_m] = wh2[p];
            }
        }
        // Cooperative Xs load: 16 K elements (two uint4) per (load_n, load_q).
        {
            uint32_t xw[8];
            if (load_n < cnt) {
                const size_t xb = s_xbase[load_n] + (size_t)k_blk * 8 + (size_t)load_q * 2;
                const uint4 xv0 = x_u4[xb];
                const uint4 xv1 = x_u4[xb + 1];
                xw[0] = xv0.x; xw[1] = xv0.y; xw[2] = xv0.z; xw[3] = xv0.w;
                xw[4] = xv1.x; xw[5] = xv1.y; xw[6] = xv1.z; xw[7] = xv1.w;
            } else {
                #pragma unroll
                for (int p = 0; p < 8; ++p) xw[p] = 0u;
            }
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                Xs[(p >> 1) * 8 + load_q * 2 + (p & 1)][load_n] = xw[p];
            }
        }
        __syncthreads();

        if (!(wave_n == 1 && cnt <= 32)) {
            em_gacc_t sub[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) sub[i][j] = em_gacc_zero();
            }
            const int wm_off = wave_m * 16 + lm * 4;
            const int xn_off = wave_n * 32 + ln * 4;
            #pragma unroll 4
            for (int kp = 0; kp < 32; ++kp) {
                const uint4 wv = reinterpret_cast<const uint4 *>(&Ws[kp][wm_off])[0];
                const uint4 xv = reinterpret_cast<const uint4 *>(&Xs[kp][xn_off])[0];
                const uint32_t w_arr[4] = { wv.x, wv.y, wv.z, wv.w };
                const uint32_t x_arr[4] = { xv.x, xv.y, xv.z, xv.w };
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sub[i][j] = em_gacc_fdot2(w_arr[i], x_arr[j], sub[i][j]);
                    }
                }
            }
            const float sc[4] = { s_sc[m_base + 0], s_sc[m_base + 1], s_sc[m_base + 2], s_sc[m_base + 3] };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(em_gacc_to_f32(sub[i][j]), sc[i], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: scatter results to [token, slot, out_row].
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = m0 + m_base + i;
        if (row < N) {
            const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = wave_n * 32 + ln * 4 + j;
                if (col < cnt) {
                    const uint32_t pr = s_pairs[col];
                    y_all[(size_t)(pr >> 8) * y_nb2 + (size_t)(pr & 0xFFu) * y_nb1 + out_row] = acc[i][j];
                }
            }
        }
    }
#endif
}

#endif // defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(GGML_USE_CUDA)
