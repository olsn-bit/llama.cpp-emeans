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
    const int tid = threadIdx.x, P = n_tok * n_used;
    for (int e = tid; e < n_exp; e += 256) s_cnt[e] = 0;
    __syncthreads();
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
            const int c = s_cnt[e];
            s_off[e] = ap; s_toff[e] = at;
            ap += c; at += (c + BT - 1) >> DIV_S;
            s_cnt[e] = s_off[e];
            if (d_exp_cnt) d_exp_cnt[e] = c;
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
            wh2[p] = em_f2_to_h2_u32((float)em_i8_at(w, b0), (float)em_i8_at(w, b0 + 1));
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
    __shared__ __align__(16) uint32_t Ws[32][68];
    __shared__ __align__(16) uint32_t Xs[32][68];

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
    const int lm = lane >> 3;
    const int ln = lane & 7;
    const int m_base = wave_m * 16 + lm * 4;

    float acc[4][4] = {};
    const int load_m = tid >> 2;
    const int load_q = tid & 3;
    const int load_n = load_m;
    const uint4 * x_u4 = reinterpret_cast<const uint4 *>(x_h2);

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
                    if constexpr (Fmt == EM_FMT_EM1D_Q8_G128) sc *= (1.0f / 127.0f);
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
}

#endif // defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(GGML_USE_CUDA)
