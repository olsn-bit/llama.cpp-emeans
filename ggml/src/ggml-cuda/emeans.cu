#include "emeans.cuh"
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
#define hipStream_t            cudaStream_t
#define hipError_t             cudaError_t
#define hipSuccess             cudaSuccess
#define hipMalloc              cudaMalloc
#define hipFree                cudaFree
#define hipMemcpy              cudaMemcpy
#define hipMemcpyAsync         cudaMemcpyAsync
#define hipMemcpyHostToDevice  cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost  cudaMemcpyDeviceToHost
#define hipMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define hipMemcpyDefault       cudaMemcpyDefault
#define hipMemset              cudaMemset
#define hipHostMalloc(p, s, f) cudaHostAlloc((p), (s), (f))
#define hipHostFree            cudaFreeHost
#define hipHostMallocDefault   0
#define hipHostMallocMapped    cudaHostAllocMapped
#define hipHostGetDevicePointer cudaHostGetDevicePointer
#define hipStreamSynchronize   cudaStreamSynchronize
#define hipGetErrorString      cudaGetErrorString
#define hipGetLastError        cudaGetLastError
#define hipMemGetInfo          cudaMemGetInfo
#define EM_LAUNCH_BOUNDS       __launch_bounds__(256)
#define EM_LAUNCH_BOUNDS_GEMV  __launch_bounds__(256)
#define EM_SHFL(v, lane, w)    __shfl_sync(0xFFFFFFFFu, (v), (lane), (w))
#define EM_SHFL_XOR(v, off)    __shfl_xor_sync(0xFFFFFFFFu, (v), (off), 32)
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// Minimal embedded .emns format & streaming VRAM loader (matches emeans_format.h)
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

// Required K alignment for a given format (1D packs 64 weights/group, 2D & Q8 use 128)
static inline int64_t em_k_align(uint32_t fmt) {
    switch (fmt) {
        case EM_FMT_EM1D_Q4_G64:
        case EM_FMT_EM1D_Q3_G64:
        case EM_FMT_EM1D_Q5_G64:
        case EM_FMT_EM1D_Q6_G64:
            return 64;
        default:
            return 128;
    }
}

struct EmPlane {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    void *   d_ptr  = nullptr;
};

struct EmCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t dma_bytes = 0;
    uint64_t saved_vram_bytes = 0;
    int n_cached_tensors = 0;
    ~EmCacheStats() {
        const uint64_t tot = hits + misses;
        if (tot > 0) {
            fprintf(stderr,
                "[emeans-cache] SUMMARY: tensors=%d | saved_vram=%.1f MiB | lookups=%llu | hits=%llu (%.2f%%) | misses=%llu | dma=%.1f MiB\n",
                n_cached_tensors, (double)saved_vram_bytes / (1024.0 * 1024.0),
                (unsigned long long)tot, (unsigned long long)hits,
                100.0 * (double)hits / (double)tot,
                (unsigned long long)misses, (double)dma_bytes / (1024.0 * 1024.0));
            fflush(stderr);
        }
    }
};

static EmCacheStats & em_cache_stats() {
    static EmCacheStats s;
    return s;
}

struct EmExpertCache {
    int n_experts = 0;
    int cache_slots = 0;
    int n_orig_experts = 0;
    int n_planes = 0; // 3 or 4 (lo, [hi], scales, lut)
    uint8_t * h_backing = nullptr;      // optional owned pinned mapped host RAM (null if zero-copy ROCm_Host!)
    uint8_t * d_host_backing = nullptr; // optional GPU device pointer to h_backing
    const uint8_t * h_plane_dptr[4] = {}; // GPU-accessible mapped pointer for each plane (zero-copy PCIe!)
    uint8_t * d_cache = nullptr;        // VRAM cache: cache_slots for all planes + lut
    uint64_t  h_plane_off[4] = {};      // byte offset of each plane in h_backing (fallback mode)
    uint64_t  d_plane_off[4] = {};      // byte offset of each plane in d_cache
    uint64_t  exp_bytes[4]   = {};      // bytes per single expert in each plane (always 16B-aligned)
    const int32_t * d_remap  = nullptr; // optional GPU remap table (owned by ggml tensor)
    // GPU-resident LRU state (zero CPU sync, 100% HIP-Graph compatible!)
    int32_t  * d_exp_to_slot = nullptr; // [n_experts]
    int32_t  * d_slot_to_exp = nullptr; // [cache_slots]
    uint64_t * d_slot_tick   = nullptr; // [cache_slots]
    uint64_t * d_tick        = nullptr; // [1]
    int32_t  * d_slot_ids    = nullptr; // [MAX_USED]
    int32_t  * d_miss_exp    = nullptr; // [MAX_USED]
    int32_t  * d_miss_slot   = nullptr; // [MAX_USED]
    int32_t  * d_n_misses    = nullptr; // [1]
    uint64_t * d_stats       = nullptr; // [2] = {hits, misses}
    static constexpr int MAX_USED = 64;

    ~EmExpertCache() {
        if (d_stats) {
            uint64_t hm[2] = {0, 0};
            (void)hipMemcpy(hm, d_stats, sizeof(hm), hipMemcpyDeviceToHost);
            auto & st = em_cache_stats();
            st.hits   += hm[0];
            st.misses += hm[1];
            uint64_t per_exp = 0;
            for (int p = 0; p < n_planes; ++p) per_exp += exp_bytes[p];
            st.dma_bytes += hm[1] * per_exp;
            (void)hipFree(d_stats);
        }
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
    }

    const void * d_plane(int idx) const { return d_cache + d_plane_off[idx]; }
};

struct EmTensor {
    std::string name;
    uint32_t fmt = 0;
    bool is_w13 = false;
    bool hadamard = false;
    int64_t n_orig_experts = 0;
    std::vector<int64_t> shape;
    std::unordered_map<std::string, EmPlane> planes;
    std::unique_ptr<EmExpertCache> cache;

    const EmPlane * plane(const char * key) const {
        auto it = planes.find(key);
        return (it == planes.end()) ? nullptr : &it->second;
    }
    template <typename T>
    const T * ptr(const char * key) const {
        const EmPlane * p = plane(key);
        return p ? reinterpret_cast<const T *>(p->d_ptr) : nullptr;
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

    // Tiny GPU stub buffer (64 bytes per bound tensor) so llama.cpp assigns
    // overridden weights to HIP without allocating GGUF weight VRAM.
    static constexpr size_t STUB_STRIDE = 64;
    static constexpr size_t MAX_STUBS   = 2048;
    ggml_backend_buffer_t stub_buf = nullptr;
    uint8_t * stub_base = nullptr;
    size_t stub_used = 0;
    std::unordered_map<const void *, const EmTensor *> ptr_map;
    std::unordered_map<const void *, std::unique_ptr<EmTensor>> native_tensors;
    std::unordered_map<const void *, const EmTensor *> native_ptr_map;
};

static EmnsState & emns_state() {
    static EmnsState s;
    return s;
}

// --- Minimal JSON manifest parser for EmnsWriter ---
static void em_skip_ws(const char * s, size_t n, size_t & i) {
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}
static bool em_parse_str(const char * s, size_t n, size_t & i, std::string & out) {
    em_skip_ws(s, n, i);
    if (i >= n || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < n && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < n) { ++i; out.push_back(s[i++]); }
        else { out.push_back(s[i++]); }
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
static bool em_skip_value(const char * s, size_t n, size_t & i) {
    em_skip_ws(s, n, i);
    if (i >= n) return false;
    if (s[i] == '"') { std::string tmp; return em_parse_str(s, n, i, tmp); }
    if (s[i] == '{' || s[i] == '[') {
        char open = s[i], close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (i < n) {
            if (s[i] == '"') { std::string tmp; if (!em_parse_str(s, n, i, tmp)) return false; continue; }
            if (s[i] == open) ++depth;
            else if (s[i] == close && --depth == 0) { ++i; return true; }
            ++i;
        }
        return false;
    }
    while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    return true;
}

static bool em_parse_manifest(const std::string & json, std::unordered_map<std::string, EmTensor> & out) {
    const char * s = json.c_str();
    const size_t n = json.size();
    const size_t pos = json.find("\"tensors\"");
    if (pos == std::string::npos) return false;
    size_t i = pos + 9;
    em_skip_ws(s, n, i);
    if (i >= n || s[i] != ':') return false;
    ++i;
    em_skip_ws(s, n, i);
    if (i >= n || s[i] != '[') return false;
    ++i;

    while (i < n) {
        em_skip_ws(s, n, i);
        if (i < n && s[i] == ']') { ++i; return true; }
        if (i >= n || s[i] != '{') return false;
        ++i;
        EmTensor t;
        while (i < n) {
            em_skip_ws(s, n, i);
            if (i < n && s[i] == '}') { ++i; break; }
            std::string key;
            if (!em_parse_str(s, n, i, key)) return false;
            em_skip_ws(s, n, i);
            if (i >= n || s[i] != ':') return false;
            ++i;
            if (key == "name") {
                if (!em_parse_str(s, n, i, t.name)) return false;
            } else if (key == "fmt") {
                uint64_t v = 0;
                if (!em_parse_u64(s, n, i, v)) return false;
                t.fmt = (uint32_t)v;
            } else if (key == "hadamard") {
                uint64_t v = 0;
                if (!em_parse_u64(s, n, i, v)) return false;
                t.hadamard = (v != 0);
            } else if (key == "shape") {
                em_skip_ws(s, n, i);
                if (i >= n || s[i] != '[') return false;
                ++i;
                while (i < n) {
                    em_skip_ws(s, n, i);
                    if (s[i] == ']') { ++i; break; }
                    uint64_t d = 0;
                    if (!em_parse_u64(s, n, i, d)) return false;
                    t.shape.push_back((int64_t)d);
                    em_skip_ws(s, n, i);
                    if (i < n && s[i] == ',') ++i;
                }
            } else if (key == "planes") {
                em_skip_ws(s, n, i);
                if (i >= n || s[i] != '{') return false;
                ++i;
                while (i < n) {
                    em_skip_ws(s, n, i);
                    if (s[i] == '}') { ++i; break; }
                    std::string pkey;
                    if (!em_parse_str(s, n, i, pkey)) return false;
                    em_skip_ws(s, n, i);
                    if (i >= n || s[i] != ':') return false;
                    ++i;
                    em_skip_ws(s, n, i);
                    if (i >= n || s[i] != '[') return false;
                    ++i;
                    EmPlane pl;
                    if (!em_parse_u64(s, n, i, pl.offset)) return false;
                    em_skip_ws(s, n, i);
                    if (i >= n || s[i] != ',') return false;
                    ++i;
                    if (!em_parse_u64(s, n, i, pl.nbytes)) return false;
                    em_skip_ws(s, n, i);
                    if (i >= n || s[i] != ']') return false;
                    ++i;
                    t.planes[pkey] = pl;
                    em_skip_ws(s, n, i);
                    if (i < n && s[i] == ',') ++i;
                }
            } else {
                if (!em_skip_value(s, n, i)) return false;
            }
            em_skip_ws(s, n, i);
            if (i < n && s[i] == ',') ++i;
        }
        t.is_w13 = false;
        out[t.name] = std::move(t);
        em_skip_ws(s, n, i);
        if (i < n && s[i] == ',') ++i;
    }
    return false;
}

// --- Map llama.cpp GGUF tensor name -> .emns tensor name ---
static std::string map_gguf_to_emns(const char * gguf_name) {
    if (!gguf_name) return "";
    std::string g(gguf_name);
    if (g == "token_embd.weight") return "model.llm.embed.weight";
    if (g == "output.weight")     return "model.llm.unembed.weight";
    if (g.rfind("blk.", 0) != 0)  return "";

    size_t dot2 = g.find('.', 4);
    if (dot2 == std::string::npos) return "";
    std::string idx = g.substr(4, dot2 - 4);
    std::string suf = g.substr(dot2 + 1);
    std::string pfx = "model.llm.layers." + idx + ".";

    if (suf == "attn_q.weight")            return pfx + "attn.wq_du.weight";
    if (suf == "attn_k.weight")            return pfx + "attn.wk_dv.weight";
    if (suf == "attn_v.weight")            return pfx + "attn.wv_dv.weight";
    if (suf == "attn_output.weight")       return pfx + "attn.wo_ud.weight";
    if (suf == "attn_gate.weight")         return pfx + "attn.gate_attn.weight";
    if (suf == "attn_rel.weight")          return pfx + "attn.wr_du.weight";
    if (suf == "ffn_gate_up_exps.weight")  return pfx + "mlp.experts.w13_weight";
    if (suf == "ffn_down_exps.weight")     return pfx + "mlp.experts.w2_weight";

    // Loop controllers
    auto map_ctrl = [&](const char * g_ctrl, const char * e_ctrl) -> std::string {
        std::string base = std::string("loop_") + g_ctrl + "_ctrl_";
        if (suf == base + "down.weight")   return pfx + "controllers." + e_ctrl + ".down_weight";
        if (suf == base + "gain.weight")   return pfx + "controllers." + e_ctrl + ".gain_weight";
        if (suf == base + "forget.weight") return pfx + "controllers." + e_ctrl + ".forget_weight";
        return "";
    };
    if (auto r = map_ctrl("q",   "attn"); !r.empty()) return r;
    if (auto r = map_ctrl("k",   "k");    !r.empty()) return r;
    if (auto r = map_ctrl("v",   "v");    !r.empty()) return r;
    if (auto r = map_ctrl("ffn", "mlp");  !r.empty()) return r;
    return "";
}

// ============================================================================
// Public C API (called from llama-model.cpp / llama-model-loader.cpp)
// ============================================================================
extern "C" {

bool ggml_cuda_emeans_init(const char * emns_path) {
    if (!emns_path || !emns_path[0]) return false;
    try {
    auto & st = emns_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    if (st.loaded && st.loaded_path == emns_path) {
        return true;
    }

    FILE * f = fopen(emns_path, "rb");
    if (!f) {
        fprintf(stderr, "[emeans] ERROR: cannot open '%s'\n", emns_path);
        return false;
    }
    char magic[8];
    uint64_t manifest_len = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, EMNS_MAGIC, 8) != 0 ||
        fread(&manifest_len, 8, 1, f) != 1 || manifest_len == 0 || manifest_len > (64ULL << 20)) {
        fprintf(stderr, "[emeans] ERROR: invalid .emns header in '%s'\n", emns_path);
        fclose(f);
        return false;
    }
    std::string mjson(manifest_len, '\0');
    if (fread(&mjson[0], 1, manifest_len, f) != manifest_len) {
        fclose(f);
        return false;
    }
    uint64_t hdr_end = 16 + manifest_len;
    uint64_t data_base = (hdr_end + 63ULL) & ~63ULL;
#if defined(_WIN32)
    _fseeki64(f, 0, SEEK_END);
    int64_t raw_size = _ftelli64(f);
    _fseeki64(f, (long long)data_base, SEEK_SET);
#else
    fseeko(f, 0, SEEK_END);
    int64_t raw_size = (int64_t)ftello(f);
    fseeko(f, (off_t)data_base, SEEK_SET);
#endif
    if (raw_size <= 0 || (uint64_t)raw_size <= data_base) {
        fprintf(stderr, "[emeans] ERROR: truncated .emns file '%s'\n", emns_path);
        fclose(f);
        return false;
    }
    uint64_t data_bytes = (uint64_t)raw_size - data_base;

    std::unordered_map<std::string, EmTensor> parsed_tensors;
    if (!em_parse_manifest(mjson, parsed_tensors)) {
        fprintf(stderr, "[emeans] ERROR: failed to parse manifest\n");
        fclose(f);
        return false;
    }
    for (const auto & kv : parsed_tensors) {
        for (const auto & pk : kv.second.planes) {
            if (pk.second.offset > data_bytes || pk.second.nbytes > data_bytes - pk.second.offset) {
                fprintf(stderr, "[emeans] ERROR: plane '%s.%s' out of bounds (off=%llu, nbytes=%llu, data=%llu)\n",
                        kv.first.c_str(), pk.first.c_str(),
                        (unsigned long long)pk.second.offset,
                        (unsigned long long)pk.second.nbytes,
                        (unsigned long long)data_bytes);
                fclose(f);
                return false;
            }
        }
    }

    st.tensors = std::move(parsed_tensors);

    if (st.d_blob) { hipFree(st.d_blob); st.d_blob = nullptr; }
    hipError_t err = hipMalloc(&st.d_blob, data_bytes);
    if (err != hipSuccess) {
        fprintf(stderr, "[emeans] ERROR: hipMalloc(%.3f GiB) failed: %s\n",
                data_bytes / 1073741824.0, hipGetErrorString(err));
        fclose(f);
        return false;
    }
    st.data_bytes = data_bytes;

    const size_t CHUNK = 64ULL << 20;
    std::vector<uint8_t> h_buf(CHUNK);
    uint64_t done = 0;
    while (done < data_bytes) {
        size_t want = (size_t)((data_bytes - done < CHUNK) ? (data_bytes - done) : CHUNK);
        size_t got = fread(h_buf.data(), 1, want, f);
        if (got != want) {
            fprintf(stderr, "[emeans] ERROR: short read at %llu / %llu\n",
                    (unsigned long long)done, (unsigned long long)data_bytes);
            hipFree(st.d_blob); st.d_blob = nullptr;
            fclose(f);
            return false;
        }
        err = hipMemcpy(st.d_blob + done, h_buf.data(), got, hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            fprintf(stderr, "[emeans] ERROR: hipMemcpy failed: %s\n", hipGetErrorString(err));
            hipFree(st.d_blob); st.d_blob = nullptr;
            fclose(f);
            return false;
        }
        done += got;
    }
    fclose(f);

    for (auto & kv : st.tensors) {
        for (auto & pk : kv.second.planes) {
            pk.second.d_ptr = st.d_blob + pk.second.offset;
        }
    }

    st.loaded = true;
    st.loaded_path = emns_path;
    st.ptr_map.clear();
    st.stub_used = 0;
    fprintf(stderr, "[emeans] Loaded '%s': %.4f GiB (%zu tensors) into contiguous HIP VRAM\n",
            emns_path, data_bytes / 1073741824.0, st.tensors.size());
    return true;
    } catch (...) {
        fprintf(stderr, "[emeans] ERROR: unexpected exception in ggml_cuda_emeans_init\n");
        return false;
    }
}

#ifdef _WIN32
__declspec(dllexport)
#endif
bool ggml_cuda_emeans_init_extra(const char * emns_path) {
    if (!emns_path || !emns_path[0]) return false;
    try {
    auto & st = emns_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    for (const auto & p : st.extra_paths) {
        if (p == emns_path) return true;
    }

    FILE * f = fopen(emns_path, "rb");
    if (!f) {
        fprintf(stderr, "[emeans] ERROR: cannot open extra '%s'\n", emns_path);
        return false;
    }
    char magic[8];
    uint64_t manifest_len = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, EMNS_MAGIC, 8) != 0 ||
        fread(&manifest_len, 8, 1, f) != 1 || manifest_len == 0 || manifest_len > (64ULL << 20)) {
        fprintf(stderr, "[emeans] ERROR: invalid .emns header in '%s'\n", emns_path);
        fclose(f);
        return false;
    }
    std::string mjson(manifest_len, '\0');
    if (fread(&mjson[0], 1, manifest_len, f) != manifest_len) {
        fclose(f);
        return false;
    }
    uint64_t hdr_end = 16 + manifest_len;
    uint64_t data_base = (hdr_end + 63ULL) & ~63ULL;
#if defined(_WIN32)
    _fseeki64(f, 0, SEEK_END);
    int64_t raw_size = _ftelli64(f);
    _fseeki64(f, (long long)data_base, SEEK_SET);
#else
    fseeko(f, 0, SEEK_END);
    int64_t raw_size = (int64_t)ftello(f);
    fseeko(f, (off_t)data_base, SEEK_SET);
#endif
    if (raw_size <= 0 || (uint64_t)raw_size <= data_base) {
        fprintf(stderr, "[emeans] ERROR: truncated extra .emns file '%s'\n", emns_path);
        fclose(f);
        return false;
    }
    uint64_t data_bytes = (uint64_t)raw_size - data_base;

    std::unordered_map<std::string, EmTensor> extra_tensors;
    if (!em_parse_manifest(mjson, extra_tensors)) {
        fprintf(stderr, "[emeans] ERROR: failed to parse extra manifest\n");
        fclose(f);
        return false;
    }
    for (const auto & kv : extra_tensors) {
        for (const auto & pk : kv.second.planes) {
            if (pk.second.offset > data_bytes || pk.second.nbytes > data_bytes - pk.second.offset) {
                fprintf(stderr, "[emeans] ERROR: extra plane '%s.%s' out of bounds\n",
                        kv.first.c_str(), pk.first.c_str());
                fclose(f);
                return false;
            }
        }
    }

    uint8_t * d_extra = nullptr;
    hipError_t err = hipMalloc(&d_extra, data_bytes);
    if (err != hipSuccess) {
        fprintf(stderr, "[emeans] ERROR: hipMalloc(%.3f MiB) failed for extra: %s\n",
                data_bytes / 1048576.0, hipGetErrorString(err));
        fclose(f);
        return false;
    }

    const size_t CHUNK = 64ULL << 20;
    std::vector<uint8_t> h_buf(CHUNK);
    uint64_t done = 0;
    while (done < data_bytes) {
        size_t want = (size_t)((data_bytes - done < CHUNK) ? (data_bytes - done) : CHUNK);
        size_t got = fread(h_buf.data(), 1, want, f);
        if (got != want) {
            hipFree(d_extra);
            fclose(f);
            return false;
        }
        err = hipMemcpy(d_extra + done, h_buf.data(), got, hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            hipFree(d_extra);
            fclose(f);
            return false;
        }
        done += got;
    }
    fclose(f);

    size_t n_added = 0;
    for (auto & kv : extra_tensors) {
        if (kv.second.fmt != EM_FMT_EM1D_Q4_G64 && kv.second.fmt != EM_FMT_EM1D_Q3_G64 &&
            kv.second.fmt != EM_FMT_EM2D_K32_G128 && kv.second.fmt != EM_FMT_EM2D_K16_G128 &&
            kv.second.fmt != EM_FMT_EM1D_Q5_G64 && kv.second.fmt != EM_FMT_EM1D_Q6_G64 &&
            kv.second.fmt != EM_FMT_EM1D_Q8_G128) {
            continue;
        }
        for (auto & pk : kv.second.planes) {
            pk.second.d_ptr = d_extra + pk.second.offset;
        }
        st.tensors[kv.first] = std::move(kv.second);
        ++n_added;
    }

    st.extra_blobs.push_back(d_extra);
    st.extra_paths.push_back(emns_path);
    st.loaded = true;
    fprintf(stderr, "[emeans] Loaded extra '%s': %.2f MiB (%zu quantized tensors) into HIP VRAM\n",
            emns_path, data_bytes / 1048576.0, n_added);
    return true;
    } catch (...) {
        fprintf(stderr, "[emeans] ERROR: unexpected exception in ggml_cuda_emeans_init_extra\n");
        return false;
    }
}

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
    if (it == st.tensors.end() && gguf_name) {
        it = st.tensors.find(std::string(gguf_name));
    }
    if (it == st.tensors.end()) return nullptr;
    const EmTensor & em = it->second;

    // Only bind quantized formats (EM1D_Q4/Q3/Q5/Q6/Q8_G*, EM2D_K32/K16/K8_G128)
    if (em.fmt != EM_FMT_EM1D_Q4_G64 && em.fmt != EM_FMT_EM1D_Q3_G64 &&
        em.fmt != EM_FMT_EM2D_K32_G128 && em.fmt != EM_FMT_EM2D_K16_G128 &&
        em.fmt != EM_FMT_EM2D_K8_G128 && em.fmt != EM_FMT_EM1D_Q5_G64 &&
        em.fmt != EM_FMT_EM1D_Q6_G64 && em.fmt != EM_FMT_EM1D_Q8_G128) {
        return nullptr;
    }
    // 2D matmul path implements the planar 1D families (Q4/Q5/Q6/Q8)
    if (em.shape.size() == 2 && !(em.fmt == EM_FMT_EM1D_Q4_G64 || em.fmt == EM_FMT_EM1D_Q5_G64 ||
                                  em.fmt == EM_FMT_EM1D_Q6_G64 || em.fmt == EM_FMT_EM1D_Q8_G128)) {
        fprintf(stderr, "[emeans] WARN: unsupported 2D fmt=%u for %s\n", em.fmt, gguf_name);
        return nullptr;
    }
    // Verify K divisibility required by kernels (64 for 1D Q3/Q4/Q5/Q6, 128 for 2D & Q8)
    const int64_t k_align = em_k_align(em.fmt);
    if (ne0 <= 0 || (ne0 % k_align) != 0) {
        fprintf(stderr, "[emeans] WARN: K=%lld not divisible by %lld for %s\n",
                (long long)ne0, (long long)k_align, gguf_name);
        return nullptr;
    }
    // Verify required planes exist and are non-null
    auto has_plane = [&](const char * pname, uint64_t min_bytes) -> bool {
        auto pit = em.planes.find(pname);
        return pit != em.planes.end() && pit->second.d_ptr != nullptr && pit->second.nbytes >= min_bytes;
    };
    const bool has_remap = (em.shape.size() == 3 && em.plane("remap") != nullptr);
    const int64_t eff_ne2 = has_remap ? em.shape[0] : ne2;
    if (has_remap && (eff_ne2 <= 0 || eff_ne2 > ne2 || !has_plane("remap", (uint64_t)ne2 * sizeof(int32_t)))) {
        fprintf(stderr, "[emeans] WARN: invalid remap plane for %s (eff_ne2=%lld, ne2=%lld)\n",
                gguf_name, (long long)eff_ne2, (long long)ne2);
        return nullptr;
    }
    const uint64_t n_rows_total = (uint64_t)ne1 * (uint64_t)eff_ne2;
    const uint64_t k_u64 = (uint64_t)ne0;
    bool planes_ok = false;
    if (em.fmt == EM_FMT_EM1D_Q4_G64) {
        planes_ok = has_plane("lo4", n_rows_total * (k_u64 / 2)) &&
                    has_plane("scales", n_rows_total * (k_u64 / 64) * 2) &&
                    has_plane("lut", (uint64_t)eff_ne2 * 16 * 2);
    } else if (em.fmt == EM_FMT_EM1D_Q3_G64) {
        planes_ok = has_plane("lo2", n_rows_total * (k_u64 / 4)) &&
                    has_plane("hi1", n_rows_total * (k_u64 / 8)) &&
                    has_plane("scales", n_rows_total * (k_u64 / 64) * 2) &&
                    has_plane("lut", (uint64_t)eff_ne2 * 8 * 2);
    } else if (em.fmt == EM_FMT_EM2D_K32_G128) {
        planes_ok = has_plane("lo4", n_rows_total * (k_u64 / 4)) &&
                    has_plane("hi1", n_rows_total * (k_u64 / 16)) &&
                    has_plane("scales", n_rows_total * (k_u64 / 128) * 2) &&
                    has_plane("lut", (uint64_t)eff_ne2 * 32 * 4);
    } else if (em.fmt == EM_FMT_EM2D_K16_G128) {
        planes_ok = has_plane("lo4", n_rows_total * (k_u64 / 4)) &&
                    has_plane("scales", n_rows_total * (k_u64 / 128) * 2) &&
                    has_plane("lut", (uint64_t)eff_ne2 * 16 * 4);
    } else if (em.fmt == EM_FMT_EM2D_K8_G128) {
        planes_ok = has_plane("lo2", n_rows_total * (k_u64 / 8)) &&
                    has_plane("hi1", n_rows_total * (k_u64 / 16)) &&
                    has_plane("scales", n_rows_total * (k_u64 / 128) * 2) &&
                    has_plane("lut", (uint64_t)eff_ne2 * 8 * 4);
    } else if (em.fmt == EM_FMT_EM1D_Q5_G64) {
        planes_ok = has_plane("lo4", n_rows_total * (k_u64 / 2)) &&
                    has_plane("hi1", n_rows_total * (k_u64 / 8)) &&
                    has_plane("scales", n_rows_total * (k_u64 / 64) * 2) &&
                    has_plane("lut", (uint64_t)eff_ne2 * 32 * 2);
    } else if (em.fmt == EM_FMT_EM1D_Q6_G64) {
        planes_ok = has_plane("lo4", n_rows_total * (k_u64 / 2)) &&
                    has_plane("hi2", n_rows_total * (k_u64 / 4)) &&
                    has_plane("scales", n_rows_total * (k_u64 / 64) * 2) &&
                    has_plane("lut", (uint64_t)eff_ne2 * 64 * 2);
    } else if (em.fmt == EM_FMT_EM1D_Q8_G128) {
        planes_ok = has_plane("q8", n_rows_total * k_u64) &&
                    has_plane("scales", n_rows_total * (k_u64 / 128) * 2);
    }
    if (!planes_ok) {
        fprintf(stderr, "[emeans] WARN: missing/truncated planes for %s (fmt=%u)\n", gguf_name, em.fmt);
        return nullptr;
    }
    // Verify shape match (GGML [K, N, E] vs EMNS [N, K] or [E, N, K])
    if (em.shape.size() == 2) {
        if (em.shape[0] != ne1 || em.shape[1] != ne0 || ne2 != 1) {
            fprintf(stderr, "[emeans] WARN: shape mismatch for %s: ggml=[%lld,%lld,%lld] vs emns=[%lld,%lld]\n",
                    gguf_name, (long long)ne0, (long long)ne1, (long long)ne2,
                    (long long)em.shape[0], (long long)em.shape[1]);
            return nullptr;
        }
    } else if (em.shape.size() == 3) {
        if ((!has_remap && em.shape[0] != ne2) || em.shape[1] != ne1 || em.shape[2] != ne0) {
            fprintf(stderr, "[emeans] WARN: shape mismatch for %s: ggml=[%lld,%lld,%lld] vs emns=[%lld,%lld,%lld]\n",
                    gguf_name, (long long)ne0, (long long)ne1, (long long)ne2,
                    (long long)em.shape[0], (long long)em.shape[1], (long long)em.shape[2]);
            return nullptr;
        }
    } else {
        return nullptr;
    }

    if (st.stub_used >= EmnsState::MAX_STUBS) return nullptr;
    void * stub_ptr = st.stub_base + st.stub_used * EmnsState::STUB_STRIDE;
    st.stub_used++;
    st.ptr_map[stub_ptr] = &em;
    return stub_ptr;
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

    auto get_raw_plane = [&](const std::string & ename, const EmTensor ** out_em, const EmPlane ** out_plane) -> bool {
        auto it = st.tensors.find(ename);
        if (it == st.tensors.end()) return false;
        const EmTensor & em = it->second;
        if (em.fmt != EM_FMT_FP32) return false;
        auto pit = em.planes.find("data");
        if (pit == em.planes.end() || !pit->second.d_ptr || pit->second.nbytes == 0 || (pit->second.nbytes % sizeof(float)) != 0) {
            return false;
        }
        *out_em = &em;
        *out_plane = &pit->second;
        return true;
    };

    auto copy_direct = [&](const std::string & ename) -> size_t {
        const EmTensor * em = nullptr;
        const EmPlane * pl = nullptr;
        if (!get_raw_plane(ename, &em, &pl)) return 0;
        const size_t n_elems = (size_t)(pl->nbytes / sizeof(float));
        if (n_elems > max_elems) return 0;
        if (hipMemcpy(dst_f32, pl->d_ptr, pl->nbytes, hipMemcpyDeviceToHost) != hipSuccess) return 0;
        return n_elems;
    };

    std::string g(gguf_name);
    if (g == "output_norm.weight")      return copy_direct("model.llm.norm.weight");
    if (g == "output_res_query.weight") return copy_direct("model.llm.attn_res.output_query");
    if (g == "token_embd_norm.weight")  return copy_direct("model.llm.embed_norm.weight");

    if (g.rfind("blk.", 0) == 0) {
        size_t dot2 = g.find('.', 4);
        if (dot2 != std::string::npos) {
            std::string idx_str = g.substr(4, dot2 - 4);
            std::string suf = g.substr(dot2 + 1);
            int bid = -1;
            try { bid = std::stoi(idx_str); } catch (...) { bid = -1; }
            std::string pfx = "model.llm.layers." + idx_str + ".";

            if (suf == "loop_msg_query.weight") {
                if (bid < 0 || loop_start < 0 || bid < loop_start) return 0;
                const EmTensor * em_q = nullptr, * em_kv = nullptr;
                const EmPlane * pl_q = nullptr, * pl_kv = nullptr;
                if (!get_raw_plane("model.llm.middle_cycle_cross_pass_queries", &em_q, &pl_q) ||
                    !get_raw_plane("model.llm.middle_cycle_cross_pass_kv_queries", &em_kv, &pl_kv)) {
                    return 0;
                }
                if (em_q->shape.size() != 2 || em_kv->shape.size() != 2 ||
                    em_q->shape[0] != em_kv->shape[0] || em_q->shape[1] != em_kv->shape[1]) {
                    return 0;
                }
                const int64_t i = (int64_t)(bid - loop_start);
                if (2 * i + 1 >= em_q->shape[0]) return 0;
                const size_t D = (size_t)em_q->shape[1];
                if (4 * D > max_elems || (size_t)(2 * i + 2) * D * sizeof(float) > pl_q->nbytes ||
                    (size_t)(2 * i + 2) * D * sizeof(float) > pl_kv->nbytes) {
                    return 0;
                }
                const size_t row_bytes = D * sizeof(float);
                const uint8_t * q_base  = (const uint8_t *)pl_q->d_ptr;
                const uint8_t * kv_base = (const uint8_t *)pl_kv->d_ptr;
                if (hipMemcpy(dst_f32 + 0 * D, q_base  + (2 * i)     * row_bytes, row_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(dst_f32 + 1 * D, kv_base + (2 * i)     * row_bytes, row_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(dst_f32 + 2 * D, kv_base + (2 * i + 1) * row_bytes, row_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(dst_f32 + 3 * D, q_base  + (2 * i + 1) * row_bytes, row_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                    return 0;
                }
                return 4 * D;
            }

            if (suf == "attn_k_conv.weight" || suf == "attn_v_conv.weight") {
                const char * kv_c = (suf == "attn_k_conv.weight") ? "k" : "v";
                size_t got = copy_direct(pfx + "attn." + kv_c + "_sconv.weight");
                if (got > 0) return got;
                const EmTensor * em = nullptr;
                const EmPlane * pl = nullptr;
                if (!get_raw_plane(pfx + "attn." + kv_c + "_sconv.static_w", &em, &pl)) return 0;
                if (em->shape.size() != 2) return 0;
                const size_t K = (size_t)em->shape[0];
                const size_t C = (size_t)em->shape[1];
                const size_t n_elems = K * C;
                if (n_elems == 0 || n_elems > max_elems || n_elems * sizeof(float) != pl->nbytes) return 0;
                std::vector<float> tmp(n_elems);
                if (hipMemcpy(tmp.data(), pl->d_ptr, pl->nbytes, hipMemcpyDeviceToHost) != hipSuccess) return 0;
                // flip(0).T.contiguous(): dst[c, k] = tmp[K - 1 - k, c]
                for (size_t c = 0; c < C; ++c) {
                    for (size_t k = 0; k < K; ++k) {
                        dst_f32[c * K + k] = tmp[(K - 1 - k) * C + c];
                    }
                }
                return n_elems;
            }

            if (suf == "attn_rel_bias.weight") {
                const EmTensor * em = nullptr;
                const EmPlane * pl = nullptr;
                if (!get_raw_plane(pfx + "attn.rel_logits_proj.proj", &em, &pl)) return 0;
                if (em->shape.size() != 2) return 0;
                const size_t R = (size_t)em->shape[0];
                const size_t C = (size_t)em->shape[1];
                const size_t n_elems = R * C;
                if (n_elems == 0 || n_elems > max_elems || n_elems * sizeof(float) != pl->nbytes) return 0;
                std::vector<float> tmp(n_elems);
                if (hipMemcpy(tmp.data(), pl->d_ptr, pl->nbytes, hipMemcpyDeviceToHost) != hipSuccess) return 0;
                // .T.contiguous(): dst[c, r] = tmp[r, c]
                for (size_t c = 0; c < C; ++c) {
                    for (size_t r = 0; r < R; ++r) {
                        dst_f32[c * R + r] = tmp[r * C + c];
                    }
                }
                return n_elems;
            }

            if (suf == "attn_res_query.weight") {
                if (bid < 1) return 0;
                return copy_direct("model.llm.attn_res.attn_queries." + std::to_string(bid - 1));
            }
            if (suf == "ffn_res_query.weight")    return copy_direct("model.llm.attn_res.mlp_queries." + idx_str);
            if (suf == "attn_norm.weight")        return copy_direct(pfx + "attn_norm.weight");
            if (suf == "attn_q_inp_norm.weight")  return copy_direct(pfx + "q_input_norm.weight");
            if (suf == "attn_k_inp_norm.weight")  return copy_direct(pfx + "k_input_norm.weight");
            if (suf == "attn_v_inp_norm.weight")  return copy_direct(pfx + "v_input_norm.weight");
            if (suf == "ffn_norm.weight")         return copy_direct(pfx + "mlp_norm.weight");
            if (suf == "exp_probs_b.bias")        return copy_direct(pfx + "mlp.gate.bias");
            if (suf == "ffn_gate_inp.weight")     return copy_direct(pfx + "mlp.gate.weight");
            if (suf == "attn_post_conv.weight")   return copy_direct(pfx + "attn_sconv.weight");
            if (suf == "ffn_post_conv.weight")    return copy_direct(pfx + "mlp_sconv.weight");
            if (suf == "attn_q_clip.weight")      return copy_direct(pfx + "attn.q_l2_clip.scale");
            if (suf == "attn_rel_clip.weight")    return copy_direct(pfx + "attn.rel_l2_clip.scale");
            if (suf == "attn_sink_proj.weight")   return copy_direct(pfx + "attn.attn_sink_proj.weight");
            if (suf == "attn_k_conv_proj.weight") return copy_direct(pfx + "attn.k_sconv.weight_proj");
            if (suf == "attn_v_conv_proj.weight") return copy_direct(pfx + "attn.v_sconv.weight_proj");
        }
    }

    // Fallback: direct GGUF tensor name lookup in .emns
    return copy_direct(g);
}

bool ggml_cuda_emeans_register_native(
        const char * name, int ggml_type_id, const void * data_ptr,
        int64_t ne0, int64_t ne1, int64_t ne2,
        const void * lut_ptr, const void * remap_ptr, int64_t n_orig_experts,
        bool hadamard) {
    if (!name || !data_ptr || ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
        return false;
    }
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
    // EM1D_Q8 is LUT-free; every other E-Means format requires a per-expert codebook.
    const bool needs_lut = (fmt != EM_FMT_EM1D_Q8_G128);
    if (needs_lut && lut_ptr == nullptr) {
        fprintf(stderr, "[emeans] ERROR: native tensor '%s' (fmt=%u) requires a LUT\n", name, fmt);
        return false;
    }
    const int64_t k_align = em_k_align(fmt);
    if ((ne0 % k_align) != 0) {
        fprintf(stderr, "[emeans] ERROR: native tensor '%s' K=%lld not divisible by %lld\n",
                name, (long long)ne0, (long long)k_align);
        return false;
    }

    if (n_orig_experts <= 0) {
        fprintf(stderr, "[emeans] ERROR: invalid tensor metadata for '%s' (ne=[%lld,%lld,%lld], orig=%lld)\n",
                name, (long long)ne0, (long long)ne1, (long long)ne2, (long long)n_orig_experts);
        return false;
    }

    auto em = std::make_unique<EmTensor>();
    em->name = name;
    em->fmt = fmt;
    em->is_w13 = false;
    em->hadamard = hadamard;
    em->n_orig_experts = (n_orig_experts > 0) ? n_orig_experts : ne2;
    if (ne2 > 1 || remap_ptr != nullptr) {
        em->shape = { ne2, ne1, ne0 };
    } else {
        em->shape = { ne1, ne0 };
    }

    const uint8_t * base = reinterpret_cast<const uint8_t *>(data_ptr);
    const uint64_t n_rows_total = (uint64_t)ne1 * (uint64_t)ne2;
    const uint64_t k_u64 = (uint64_t)ne0;
    uint64_t off = 0;
    auto add_plane = [&](const char * key, uint64_t nbytes) {
        EmPlane pl;
        pl.offset = off;
        pl.nbytes = nbytes;
        pl.d_ptr  = const_cast<uint8_t *>(base + off);
        em->planes[key] = pl;
        off += nbytes;
    };

    if (fmt == EM_FMT_EM1D_Q4_G64) {
        add_plane("lo4",    n_rows_total * (k_u64 / 2));
        add_plane("scales", n_rows_total * (k_u64 / 64) * 2);
        em->planes["lut"] = { 0, (uint64_t)ne2 * 16 * 2, const_cast<void *>(lut_ptr) };
    } else if (fmt == EM_FMT_EM1D_Q3_G64) {
        add_plane("lo2",    n_rows_total * (k_u64 / 4));
        add_plane("hi1",    n_rows_total * (k_u64 / 8));
        add_plane("scales", n_rows_total * (k_u64 / 64) * 2);
        em->planes["lut"] = { 0, (uint64_t)ne2 * 8 * 2, const_cast<void *>(lut_ptr) };
    } else if (fmt == EM_FMT_EM2D_K32_G128) {
        add_plane("lo4",    n_rows_total * (k_u64 / 4));
        add_plane("hi1",    n_rows_total * (k_u64 / 16));
        add_plane("scales", n_rows_total * (k_u64 / 128) * 2);
        em->planes["lut"] = { 0, (uint64_t)ne2 * 32 * 4, const_cast<void *>(lut_ptr) };
    } else if (fmt == EM_FMT_EM2D_K16_G128) {
        add_plane("lo4",    n_rows_total * (k_u64 / 4));
        add_plane("scales", n_rows_total * (k_u64 / 128) * 2);
        em->planes["lut"] = { 0, (uint64_t)ne2 * 16 * 4, const_cast<void *>(lut_ptr) };
    } else if (fmt == EM_FMT_EM2D_K8_G128) {
        add_plane("lo2",    n_rows_total * (k_u64 / 8));
        add_plane("hi1",    n_rows_total * (k_u64 / 16));
        add_plane("scales", n_rows_total * (k_u64 / 128) * 2);
        em->planes["lut"] = { 0, (uint64_t)ne2 * 8 * 4, const_cast<void *>(lut_ptr) };
    } else if (fmt == EM_FMT_EM1D_Q5_G64) {
        add_plane("lo4",    n_rows_total * (k_u64 / 2));
        add_plane("hi1",    n_rows_total * (k_u64 / 8));
        add_plane("scales", n_rows_total * (k_u64 / 64) * 2);
        em->planes["lut"] = { 0, (uint64_t)ne2 * 32 * 2, const_cast<void *>(lut_ptr) };
    } else if (fmt == EM_FMT_EM1D_Q6_G64) {
        add_plane("lo4",    n_rows_total * (k_u64 / 2));
        add_plane("hi2",    n_rows_total * (k_u64 / 4));
        add_plane("scales", n_rows_total * (k_u64 / 64) * 2);
        em->planes["lut"] = { 0, (uint64_t)ne2 * 64 * 2, const_cast<void *>(lut_ptr) };
    } else if (fmt == EM_FMT_EM1D_Q8_G128) {
        add_plane("q8",     n_rows_total * k_u64);
        add_plane("scales", n_rows_total * (k_u64 / 128) * 2);
    }

    if (remap_ptr != nullptr) {
        em->planes["remap"] = { 0, (uint64_t)em->n_orig_experts * sizeof(int32_t), const_cast<void *>(remap_ptr) };
    }

    // Optional dynamic VRAM/RAM LRU expert cache (env: EMEANS_EXPERT_CACHE_RATIO=0.50 or auto)
    const double cache_ratio = []() {
        const char * resolved = getenv("EMEANS_EXPERT_CACHE_RATIO_RESOLVED");
        const char * env = (resolved && resolved[0]) ? resolved : getenv("EMEANS_EXPERT_CACHE_RATIO");
        if (!env || !env[0]) return 0.0;
        if (strcmp(env, "auto") == 0 || strcmp(env, "AUTO") == 0) return 0.0; // resolved by loader if needed
        double v = atof(env);
        if (v <= 0.0 || v >= 1.0) return 0.0;
        if (v < 0.10) v = 0.10; // safe floor to avoid thrashing
        if (v > 0.95) v = 0.95;
        return v;
    }();
    if (cache_ratio > 0.0 && ne2 >= 16 && ne2 <= 512) {
        int c_slots = (int)((double)ne2 * cache_ratio + 0.5);
        if (c_slots < 16) c_slots = 16;
        if (c_slots > 512) c_slots = 512;
        if (c_slots < (int)ne2) {
            auto c = std::make_unique<EmExpertCache>();
            c->n_experts = (int)ne2;
            c->cache_slots = c_slots;
            c->n_orig_experts = (int)em->n_orig_experts;

            const char * pkeys[4] = {};
            if (fmt == EM_FMT_EM1D_Q4_G64) {
                pkeys[0] = "lo4"; pkeys[1] = "scales"; pkeys[2] = "lut";
                c->n_planes = 3;
            } else if (fmt == EM_FMT_EM1D_Q5_G64) {
                pkeys[0] = "lo4"; pkeys[1] = "hi1"; pkeys[2] = "scales"; pkeys[3] = "lut";
                c->n_planes = 4;
            } else if (fmt == EM_FMT_EM1D_Q6_G64) {
                pkeys[0] = "lo4"; pkeys[1] = "hi2"; pkeys[2] = "scales"; pkeys[3] = "lut";
                c->n_planes = 4;
            } else if (fmt == EM_FMT_EM1D_Q8_G128) {
                pkeys[0] = "q8"; pkeys[1] = "scales";
                c->n_planes = 2;
            } else if (fmt == EM_FMT_EM2D_K16_G128) {
                pkeys[0] = "lo4"; pkeys[1] = "scales"; pkeys[2] = "lut";
                c->n_planes = 3;
            } else if (fmt == EM_FMT_EM2D_K32_G128) {
                pkeys[0] = "lo4"; pkeys[1] = "hi1"; pkeys[2] = "scales"; pkeys[3] = "lut";
                c->n_planes = 4;
            } else { // EM2D_K8 or EM1D_Q3
                pkeys[0] = "lo2"; pkeys[1] = "hi1"; pkeys[2] = "scales"; pkeys[3] = "lut";
                c->n_planes = 4;
            }
            for (int p = c->n_planes; p < 4; ++p) {
                c->h_plane_dptr[p] = nullptr;
                c->exp_bytes[p]   = 0;
            }

            uint64_t h_total = 0, d_total = 0;
            bool planes_valid = true;
            for (int p = 0; p < c->n_planes; ++p) {
                const EmPlane * pl = em->plane(pkeys[p]);
                if (!pl || pl->nbytes == 0 || (pl->nbytes % (uint64_t)ne2) != 0) {
                    planes_valid = false;
                    break;
                }
                c->exp_bytes[p]   = pl->nbytes / (uint64_t)ne2;
                if ((c->exp_bytes[p] & 15ULL) != 0) {
                    planes_valid = false; // uint4 DMA requires 16-byte alignment
                    break;
                }
                c->h_plane_off[p] = h_total;
                c->d_plane_off[p] = d_total;
                h_total += pl->nbytes;
                d_total += c->exp_bytes[p] * (uint64_t)c_slots;
            }

            if (!planes_valid) {
                fprintf(stderr, "[emeans] WARN: skipping GPU-LRU cache for '%s' (plane alignment/size check failed)\n", name);
            } else {
            // Check if llama-model-loader already placed data_ptr & lut_ptr directly in GPU-mapped pinned host RAM (ROCm_Host)!
            void * d_mapped_data  = nullptr;
            void * d_mapped_lut   = nullptr;
            void * d_mapped_remap = nullptr;
            bool zero_copy_host =
                (hipHostGetDevicePointer(&d_mapped_data, const_cast<void *>(data_ptr), 0) == hipSuccess) &&
                (lut_ptr == nullptr || hipHostGetDevicePointer(&d_mapped_lut,  const_cast<void *>(lut_ptr),  0) == hipSuccess) &&
                (remap_ptr == nullptr || hipHostGetDevicePointer(&d_mapped_remap, const_cast<void *>(remap_ptr), 0) == hipSuccess) &&
                (((uintptr_t)d_mapped_data & 15ULL) == 0) &&
                (lut_ptr == nullptr || ((uintptr_t)d_mapped_lut  & 15ULL) == 0);
            if (!zero_copy_host) {
                (void)hipGetLastError(); // clear sticky CUDA/HIP error from failed pointer probe
            }

            hipError_t e1 = hipSuccess;
            hipError_t e2 = hipSuccess;
            if (!zero_copy_host) {
                e1 = hipHostMalloc((void **)&c->h_backing, (size_t)h_total, hipHostMallocMapped);
                e2 = (e1 == hipSuccess) ? hipHostGetDevicePointer((void **)&c->d_host_backing, c->h_backing, 0) : e1;
            }
            hipError_t e3 = hipMalloc((void **)&c->d_cache, (size_t)d_total);
            hipError_t e4 = hipMalloc((void **)&c->d_exp_to_slot, (size_t)ne2 * sizeof(int32_t));
            hipError_t e5 = hipMalloc((void **)&c->d_slot_to_exp, (size_t)c_slots * sizeof(int32_t));
            hipError_t e6 = hipMalloc((void **)&c->d_slot_tick,   (size_t)c_slots * sizeof(uint64_t));
            hipError_t e7 = hipMalloc((void **)&c->d_tick,        sizeof(uint64_t));
            const int miss_cap = std::max(EmExpertCache::MAX_USED, c_slots);
            hipError_t e8 = hipMalloc((void **)&c->d_slot_ids,    EmExpertCache::MAX_USED * sizeof(int32_t));
            hipError_t e9 = hipMalloc((void **)&c->d_miss_exp,    (size_t)miss_cap * sizeof(int32_t));
            hipError_t eA = hipMalloc((void **)&c->d_miss_slot,   (size_t)miss_cap * sizeof(int32_t));
            hipError_t eB = hipMalloc((void **)&c->d_n_misses,    sizeof(int32_t));
            hipError_t eC = hipMalloc((void **)&c->d_stats,       2 * sizeof(uint64_t));
            if (e1 == hipSuccess && e2 == hipSuccess && e3 == hipSuccess && e4 == hipSuccess &&
                e5 == hipSuccess && e6 == hipSuccess && e7 == hipSuccess && e8 == hipSuccess &&
                e9 == hipSuccess && eA == hipSuccess && eB == hipSuccess && eC == hipSuccess) {
                if (zero_copy_host) {
                    for (int p = 0; p < c->n_planes; ++p) {
                        const EmPlane * pl = em->plane(pkeys[p]);
                        if (strcmp(pkeys[p], "lut") == 0) {
                            c->h_plane_dptr[p] = reinterpret_cast<const uint8_t *>(d_mapped_lut);
                        } else {
                            c->h_plane_dptr[p] = reinterpret_cast<const uint8_t *>(d_mapped_data) + pl->offset;
                        }
                        (void)hipMemcpy(c->d_cache + c->d_plane_off[p], pl->d_ptr,
                                        (size_t)(c->exp_bytes[p] * (uint64_t)c_slots), hipMemcpyHostToDevice);
                    }
                    c->d_remap = reinterpret_cast<const int32_t *>(d_mapped_remap);
                } else {
                    for (int p = 0; p < c->n_planes; ++p) {
                        const EmPlane * pl = em->plane(pkeys[p]);
                        c->h_plane_dptr[p] = c->d_host_backing + c->h_plane_off[p];
                        (void)hipMemcpy(c->h_backing + c->h_plane_off[p], pl->d_ptr, (size_t)pl->nbytes, hipMemcpyDefault);
                        (void)hipMemcpy(c->d_cache + c->d_plane_off[p], c->h_backing + c->h_plane_off[p],
                                        (size_t)(c->exp_bytes[p] * (uint64_t)c_slots), hipMemcpyHostToDevice);
                    }
                    c->d_remap = reinterpret_cast<const int32_t *>(remap_ptr);
                }
                std::vector<int32_t>  h_e2s((size_t)ne2, -1);
                std::vector<int32_t>  h_s2e((size_t)c_slots, -1);
                std::vector<uint64_t> h_stk((size_t)c_slots, 0);
                uint64_t init_tick = 0;
                for (int s = 0; s < c_slots; ++s) {
                    h_e2s[s] = s;
                    h_s2e[s] = s;
                    h_stk[s] = ++init_tick;
                }
                uint64_t zero2[2] = {0, 0};
                (void)hipMemcpy(c->d_exp_to_slot, h_e2s.data(), h_e2s.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(c->d_slot_to_exp, h_s2e.data(), h_s2e.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(c->d_slot_tick,   h_stk.data(), h_stk.size() * sizeof(uint64_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(c->d_tick,        &init_tick,   sizeof(uint64_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(c->d_stats,       zero2,        sizeof(zero2), hipMemcpyHostToDevice);
                em_cache_stats().saved_vram_bytes += (h_total - d_total);
                em_cache_stats().n_cached_tensors++;
                em->cache = std::move(c);
            } else {
                (void)hipGetLastError();
                fprintf(stderr, "[emeans] WARN: GPU-LRU cache alloc failed for '%s' (falling back safely)\n", name);
            }
            } // end planes_valid
        }
    }

    auto & st = emns_state();
    std::lock_guard<std::mutex> lock(st.mtx);
    const EmTensor * raw_ptr = em.get();
    st.native_tensors[data_ptr] = std::move(em);
    st.native_ptr_map[data_ptr] = raw_ptr;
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
    if (p < st.stub_base || p >= st.stub_base + EmnsState::MAX_STUBS * EmnsState::STUB_STRIDE) {
        return nullptr;
    }
    auto it = st.ptr_map.find(src0->data);
    return (it == st.ptr_map.end()) ? nullptr : it->second;
}

// ============================================================================
// Wave32 / Warp32 Packed-LUT HIP + CUDA Kernels (VGPR<=59, 0 spills)
// ============================================================================
#ifdef GGML_USE_HIP
typedef _Float16 em_f16x2_t __attribute__((ext_vector_type(2)));
#endif

#ifdef GGML_USE_HIP
typedef float em_gacc_t;
static __device__ __forceinline__ em_gacc_t em_gacc_zero() { return 0.0f; }
static __device__ __forceinline__ em_gacc_t em_gacc_fdot2(uint32_t a_bits, uint32_t b_bits, em_gacc_t acc) {
    union { uint32_t u; em_f16x2_t v; } ua{a_bits}, ub{b_bits};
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
static __device__ __forceinline__ em_gacc_t em_gacc_fdot2(uint32_t a_bits, uint32_t b_bits, em_gacc_t acc) {
    __half2 ha, hb;
    memcpy(&ha, &a_bits, sizeof(ha));
    memcpy(&hb, &b_bits, sizeof(hb));
    return __hfma2(ha, hb, acc);
}
static __device__ __forceinline__ float em_gacc_to_f32(em_gacc_t acc) {
    float2 f2 = __half22float2(acc);
    return f2.x + f2.y;
}
#else
typedef float em_gacc_t;
static __device__ __forceinline__ em_gacc_t em_gacc_zero() { return 0.0f; }
static __device__ __forceinline__ em_gacc_t em_gacc_fdot2(uint32_t a_bits, uint32_t b_bits, em_gacc_t acc) {
    __half2 ha, hb;
    memcpy(&ha, &a_bits, sizeof(ha));
    memcpy(&hb, &b_bits, sizeof(hb));
    float2 fa = __half22float2(ha);
    float2 fb = __half22float2(hb);
    return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
}
static __device__ __forceinline__ float em_gacc_to_f32(em_gacc_t acc) { return acc; }
#endif

static __device__ __forceinline__ uint32_t em_pack_h16(uint32_t lo16, uint32_t hi16) {
    return (lo16 & 0xFFFFu) | (hi16 << 16);
}

// Sign-extend byte `i` of a packed word (signed int8 weight unpacking for Q8)
static __device__ __forceinline__ int em_i8_at(uint32_t w, int i) {
    return (int)(int8_t)((w >> (i * 8)) & 0xFFu);
}

static __device__ __forceinline__ float em_wave32_sum(float v) {
    v += EM_SHFL_XOR(v, 16);
    v += EM_SHFL_XOR(v, 8);
    v += EM_SHFL_XOR(v, 4);
    v += EM_SHFL_XOR(v, 2);
    v += EM_SHFL_XOR(v, 1);
    return v;
}

static __device__ __forceinline__ uint32_t em_f2_to_h2_u32(float a, float b) {
    __half2 h2 = __halves2half2(__float2half(a), __float2half(b));
    uint32_t u;
    memcpy(&u, &h2, sizeof(u));
    return u;
}

static __device__ __forceinline__ void em_load_x8_f32(const float * __restrict__ x_row, int xb, uint32_t xv[4]) {
    const float4 * x_f4 = reinterpret_cast<const float4 *>(x_row);
    const float4 a = x_f4[xb << 1];
    const float4 b = x_f4[(xb << 1) + 1];
    xv[0] = em_f2_to_h2_u32(a.x, a.y);
    xv[1] = em_f2_to_h2_u32(a.z, a.w);
    xv[2] = em_f2_to_h2_u32(b.x, b.y);
    xv[3] = em_f2_to_h2_u32(b.z, b.w);
}

static __device__ __forceinline__ int em_resolve_expert(int e, const int32_t * __restrict__ remap, int n_orig_experts, int n_experts) {
    if (remap) {
        e = (e >= 0 && e < n_orig_experts) ? remap[e] : 0;
        if (e < 0 || e >= n_experts) e = 0;
    }
    return e;
}

// --- Convert strided F32 rows [B, K] -> contiguous __half [B, K] ---
__global__ void em_f32_to_f16_rows_kernel(
    const float * __restrict__ src,
    __half * __restrict__ dst,
    int K, int B, int64_t nb1_f32)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (k < K && b < B) {
        dst[(size_t)b * K + k] = __float2half(src[(size_t)b * nb1_f32 + k]);
    }
}

// --- Convert strided MoE F32 [K, ne11, n_tokens] -> contiguous __half [n_tokens, ne11, K] ---
__global__ void em_f32_to_f16_moe_kernel(
    const float * __restrict__ src,
    __half * __restrict__ dst,
    int K, int ne11, int n_tokens, int64_t nb1_f32, int64_t nb2_f32)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y;
    const int t = blockIdx.z;
    if (k < K && s < ne11 && t < n_tokens) {
        dst[((size_t)t * ne11 + s) * K + k] = __float2half(src[(size_t)t * nb2_f32 + (size_t)s * nb1_f32 + k]);
    }
}

// --- Fused Group-128 normalized Walsh-Hadamard Transform + F32 -> FP16 ---
__global__ void em_f32_wht128_to_f16_moe_kernel(
    const float * __restrict__ src,
    __half * __restrict__ dst,
    int K, int ne11, int n_tokens, int64_t nb1_f32, int64_t nb2_f32)
{
    __shared__ float smem[128];
    const int tid = threadIdx.x;
    const int g   = blockIdx.x;
    const int s   = blockIdx.y;
    const int t   = blockIdx.z;
    const int k   = g * 128 + tid;
    if (s >= ne11 || t >= n_tokens || k >= K) return;

    float v = src[(size_t)t * nb2_f32 + (size_t)s * nb1_f32 + k];
    smem[tid] = v;
    __syncthreads();

    #pragma unroll
    for (int step = 1; step < 128; step <<= 1) {
        const float other = smem[tid ^ step];
        __syncthreads();
        v = (tid & step) ? (other - v) : (v + other);
        smem[tid] = v;
        __syncthreads();
    }

    dst[((size_t)t * ne11 + s) * K + k] = __float2half(v * 0.08838834764831845f);
}

// --- 1. EM1D_Q4_G64 GEMV (batched B >= 1, R_PER_WAVE=1, 346.1 GB/s @ B=1, 0 spills) ---
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_q4_g64_kernel(
    const uint32_t * __restrict__ lo4,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int64_t y_nb1_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;
    const int row = blockIdx.x * 8 + wave_id;

    const uint32_t my_lut = (lane < 16) ? (uint32_t)lut_u16[lane] : 0u;

    const int stride_u4 = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_u4 + 31) >> 5;
    const uint4 * lo4_u4 = reinterpret_cast<const uint4 *>(lo4);
    const uint4 * x_u4   = reinterpret_cast<const uint4 *>(x_h2_all + (size_t)b * (K >> 1));

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_u4);
        const int g = c >> 1;
        const int xb = c << 2;

        uint4 w_row = make_uint4(0, 0, 0, 0);
        float sc_row = 0.0f;
        if (valid && row < N) {
            w_row  = lo4_u4[(size_t)row * stride_u4 + c];
            sc_row = __half2float(scales[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 xw = valid ? x_u4[xb + w] : make_uint4(0, 0, 0, 0);
            const uint32_t xv[4] = {xw.x, xw.y, xw.z, xw.w};
            const uint32_t v = (w == 0) ? w_row.x : (w == 1) ? w_row.y : (w == 2) ? w_row.z : w_row.w;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t l0 = EM_SHFL(my_lut, (v >> (p * 8))     & 0xFu, 32);
                const uint32_t l1 = EM_SHFL(my_lut, (v >> (p * 8 + 4)) & 0xFu, 32);
                gacc = em_gacc_fdot2(em_pack_h16(l0, l1), xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        float s = em_wave32_sum(acc);
        if (lane == 0) y_all[(size_t)b * y_nb1_f32 + row] = s;
    }
}

// --- 1s. EM1D_Q4_G64 Small-N GEMV (1 block = 8 waves per row, saturates all CUs for N <= 128) ---
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_q4_g64_small_n_kernel(
    const uint32_t * __restrict__ lo4,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int64_t y_nb1_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x;
    const int b = blockIdx.y;
    if (row >= N) return;

    const uint32_t my_lut = (lane < 16) ? (uint32_t)lut_u16[lane] : 0u;
    const int stride_u4 = K >> 5;
    const int stride_sc = K >> 6;
    const uint4 * lo4_u4 = reinterpret_cast<const uint4 *>(lo4) + (size_t)row * stride_u4;
    const __half * sc_row_ptr = scales + (size_t)row * stride_sc;
    const uint4 * x_u4 = reinterpret_cast<const uint4 *>(x_h2_all + (size_t)b * (K >> 1));

    float acc = 0.0f;
    for (int c = tid; c < stride_u4; c += 256) {
        const uint4 w_row = lo4_u4[c];
        const float sc_row = __half2float(sc_row_ptr[c >> 1]);
        const int xb = c << 2;
        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 xw = x_u4[xb + w];
            const uint32_t xv[4] = {xw.x, xw.y, xw.z, xw.w};
            const uint32_t v = (w == 0) ? w_row.x : (w == 1) ? w_row.y : (w == 2) ? w_row.z : w_row.w;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t l0 = EM_SHFL(my_lut, (v >> (p * 8))     & 0xFu, 32);
                const uint32_t l1 = EM_SHFL(my_lut, (v >> (p * 8 + 4)) & 0xFu, 32);
                gacc = em_gacc_fdot2(em_pack_h16(l0, l1), xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    acc = em_wave32_sum(acc);
    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave_id] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]
                  + s_wave[4] + s_wave[5] + s_wave[6] + s_wave[7];
        y_all[(size_t)b * y_nb1_f32 + row] = tot;
    }
}

// --- 1k. EM1D_Q4_G64 Small-K GEMV (K == 64: 2 lanes/row = 128 rows/block, 100% lane utilization) ---
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_q4_g64_k64_kernel(
    const uint32_t * __restrict__ lo4,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int64_t y_nb1_f32)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int b = blockIdx.y;
    const int row = blockIdx.x * 128 + (tid >> 1);
    const int c = tid & 1; // 0 or 1 (64 weights = 2 uint4s)

    const uint32_t my_lut = (lane < 16) ? (uint32_t)lut_u16[lane] : 0u;
    const uint4 * lo4_u4 = reinterpret_cast<const uint4 *>(lo4);
    const uint4 * x_u4   = reinterpret_cast<const uint4 *>(x_h2_all + (size_t)b * 32);

    uint4 w_row = make_uint4(0, 0, 0, 0);
    float sc_row = 0.0f;
    if (row < N) {
        w_row  = lo4_u4[(size_t)row * 2 + c];
        sc_row = __half2float(scales[(size_t)row]);
    }
    const int xb = c << 2;
    em_gacc_t gacc = em_gacc_zero();
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint4 xw = x_u4[xb + w];
        const uint32_t xv[4] = {xw.x, xw.y, xw.z, xw.w};
        const uint32_t v = (w == 0) ? w_row.x : (w == 1) ? w_row.y : (w == 2) ? w_row.z : w_row.w;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t l0 = EM_SHFL(my_lut, (v >> (p * 8))     & 0xFu, 32);
            const uint32_t l1 = EM_SHFL(my_lut, (v >> (p * 8 + 4)) & 0xFu, 32);
            gacc = em_gacc_fdot2(em_pack_h16(l0, l1), xv[p], gacc);
        }
    }
    float acc = em_gacc_to_f32(gacc) * sc_row;
    acc += EM_SHFL_XOR(acc, 1);
    if (c == 0 && row < N) {
        y_all[(size_t)b * y_nb1_f32 + row] = acc;
    }
}

// --- 1a. EM1D_Q4_G64 BT=4 GEMM (for B=4..16: 4x fewer dense weight reads, 0 extra VRAM) ---
__global__ EM_LAUNCH_BOUNDS
void em_gemm4_q4_g64_kernel(
    const uint32_t * __restrict__ lo4,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int B, int64_t y_nb1_f32)
{
    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int b0      = blockIdx.y * 4;
    const int cnt     = (B - b0 < 4) ? (B - b0) : 4;
    const int row     = blockIdx.x * 8 + wave_id;

    const uint32_t my_lut = (lane < 16) ? (uint32_t)lut_u16[lane] : 0u;

    const int stride_u4 = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_u4 + 31) >> 5;
    const uint4 * lo4_u4 = reinterpret_cast<const uint4 *>(lo4);
    const size_t kh2 = (size_t)(K >> 1);
    const uint4 * x0 = reinterpret_cast<const uint4 *>(x_h2_all + (size_t)b0 * kh2);
    const uint4 * x1 = reinterpret_cast<const uint4 *>(x_h2_all + (size_t)(b0 + (cnt > 1 ? 1 : 0)) * kh2);
    const uint4 * x2 = reinterpret_cast<const uint4 *>(x_h2_all + (size_t)(b0 + (cnt > 2 ? 2 : 0)) * kh2);
    const uint4 * x3 = reinterpret_cast<const uint4 *>(x_h2_all + (size_t)(b0 + (cnt > 3 ? 3 : 0)) * kh2);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool vld = (c < stride_u4);
        const int g  = c >> 1;
        const int xb = c << 2;

        uint4 w_row = make_uint4(0, 0, 0, 0);
        float sc_row = 0.0f;
        if (vld && row < N) {
            w_row  = lo4_u4[(size_t)row * stride_u4 + c];
            sc_row = __half2float(scales[(size_t)row * stride_sc + g]);
        }

        em_gacc_t g0 = em_gacc_zero(), g1 = em_gacc_zero(), g2 = em_gacc_zero(), g3 = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 xw0 = vld ? x0[xb + w] : make_uint4(0, 0, 0, 0);
            const uint4 xw1 = (vld && cnt > 1) ? x1[xb + w] : make_uint4(0, 0, 0, 0);
            const uint4 xw2 = (vld && cnt > 2) ? x2[xb + w] : make_uint4(0, 0, 0, 0);
            const uint4 xw3 = (vld && cnt > 3) ? x3[xb + w] : make_uint4(0, 0, 0, 0);
            const uint32_t xv0[4] = {xw0.x, xw0.y, xw0.z, xw0.w};
            const uint32_t xv1[4] = {xw1.x, xw1.y, xw1.z, xw1.w};
            const uint32_t xv2[4] = {xw2.x, xw2.y, xw2.z, xw2.w};
            const uint32_t xv3[4] = {xw3.x, xw3.y, xw3.z, xw3.w};
            const uint32_t v = (w == 0) ? w_row.x : (w == 1) ? w_row.y : (w == 2) ? w_row.z : w_row.w;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t wh2 = em_pack_h16(EM_SHFL(my_lut, (v >> (p * 8)) & 0xFu, 32), EM_SHFL(my_lut, (v >> (p * 8 + 4)) & 0xFu, 32));
                g0 = em_gacc_fdot2(wh2, xv0[p], g0);
                if (cnt > 1) g1 = em_gacc_fdot2(wh2, xv1[p], g1);
                if (cnt > 2) g2 = em_gacc_fdot2(wh2, xv2[p], g2);
                if (cnt > 3) g3 = em_gacc_fdot2(wh2, xv3[p], g3);
            }
        }
        acc0 = fmaf(em_gacc_to_f32(g0), sc_row, acc0);
        if (cnt > 1) acc1 = fmaf(em_gacc_to_f32(g1), sc_row, acc1);
        if (cnt > 2) acc2 = fmaf(em_gacc_to_f32(g2), sc_row, acc2);
        if (cnt > 3) acc3 = fmaf(em_gacc_to_f32(g3), sc_row, acc3);
    }

    if (row < N) {
        float s0 = em_wave32_sum(acc0);
        if (lane == 0) y_all[(size_t)b0 * y_nb1_f32 + row] = s0;
        if (cnt > 1) { float s1 = em_wave32_sum(acc1); if (lane == 0) y_all[(size_t)(b0 + 1) * y_nb1_f32 + row] = s1; }
        if (cnt > 2) { float s2 = em_wave32_sum(acc2); if (lane == 0) y_all[(size_t)(b0 + 2) * y_nb1_f32 + row] = s2; }
        if (cnt > 3) { float s3 = em_wave32_sum(acc3); if (lane == 0) y_all[(size_t)(b0 + 3) * y_nb1_f32 + row] = s3; }
    }
}

// --- 1b. EM1D_Q4_G64 tile dequant to FP16 [tile_N, K] for fast rocBLAS prefill ---
__global__ void em_dequant_q4_g64_f16_kernel(
    const uint32_t * __restrict__ lo4,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    __half         * __restrict__ dst_f16,
    int row_start, int tile_N, int K)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_u32 = tile_N * (K >> 3);
    if (idx >= total_u32) return;

    const int u32_per_row = K >> 3;
    const int local_r = idx / u32_per_row;
    const int c_u32   = idx - local_r * u32_per_row;
    const int row     = row_start + local_r;
    const int g       = c_u32 >> 3; // 8 u32s = 64 weights = 1 scale group

    const uint32_t v = lo4[(size_t)row * u32_per_row + c_u32];
    const float sc   = __half2float(scales[(size_t)row * (K >> 6) + g]);
    __half * out     = dst_f16 + (size_t)local_r * K + (c_u32 << 3);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint16_t bits = lut_u16[(v >> (i * 4)) & 0xFu];
        __half h;
        memcpy(&h, &bits, sizeof(__half));
        out[i] = __float2half(__half2float(h) * sc);
    }
}

// --- 1c. EM1D_Q4_G64 GET_ROWS (token_embd.weight -> F32 [K, n_tokens]) ---
__global__ void em_get_rows_q4_g64_kernel(
    const uint32_t * __restrict__ lo4,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    const int32_t  * __restrict__ ids,
    float          * __restrict__ dst,
    int K, int n_tokens, int64_t dst_nb1_f32)
{
    const int c_u32 = blockIdx.x * blockDim.x + threadIdx.x;
    const int t     = blockIdx.y;
    const int u32_per_row = K >> 3;
    if (c_u32 >= u32_per_row || t >= n_tokens) return;

    const int row = ids[t];
    const int g   = c_u32 >> 3;
    const uint32_t v = lo4[(size_t)row * u32_per_row + c_u32];
    const float sc   = __half2float(scales[(size_t)row * (K >> 6) + g]);
    float * out      = dst + (size_t)t * dst_nb1_f32 + (c_u32 << 3);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint16_t bits = lut_u16[(v >> (i * 4)) & 0xFu];
        __half h;
        memcpy(&h, &bits, sizeof(__half));
        out[i] = __half2float(h) * sc;
    }
}

// --- 1q5a. EM1D_Q5_G64 dense GEMV (32-entry codebook, one entry per lane) ---
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_q5_g64_kernel(
    const uint32_t * __restrict__ lo4,
    const uint32_t * __restrict__ hi1,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int64_t y_nb1_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;
    const int row = blockIdx.x * 8 + wave_id;

    const uint32_t my_lut = (uint32_t)lut_u16[lane];

    const int stride_c  = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_c + 31) >> 5;
    const uint4 * lo4_u4 = reinterpret_cast<const uint4 *>(lo4);
    const uint4 * x_u4   = reinterpret_cast<const uint4 *>(x_h2_all + (size_t)b * (K >> 1));

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 1;
        const int xb = c << 2;

        uint4    lo_row = make_uint4(0, 0, 0, 0);
        uint32_t hi_row = 0u;
        float    sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo4_u4[idx_c];
            hi_row = hi1[idx_c];
            sc_row = __half2float(scales[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 xw = valid ? x_u4[xb + w] : make_uint4(0, 0, 0, 0);
            const uint32_t xv[4] = {xw.x, xw.y, xw.z, xw.w};
            const uint32_t v = (w == 0) ? lo_row.x : (w == 1) ? lo_row.y : (w == 2) ? lo_row.z : lo_row.w;
            const int hi_base = w * 8;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t i0 = ((v >> (p * 8))     & 0xFu) | (((hi_row >> (hi_base + p * 2))     & 0x1u) << 4);
                const uint32_t i1 = ((v >> (p * 8 + 4)) & 0xFu) | (((hi_row >> (hi_base + p * 2 + 1)) & 0x1u) << 4);
                gacc = em_gacc_fdot2(em_pack_h16(EM_SHFL(my_lut, i0, 32), EM_SHFL(my_lut, i1, 32)), xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        const float s = em_wave32_sum(acc);
        if (lane == 0) y_all[(size_t)b * y_nb1_f32 + row] = s;
    }
}

// --- 1q6a. EM1D_Q6_G64 dense GEMV (64-entry codebook, warp-uniform dual shuffle) ---
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_q6_g64_kernel(
    const uint32_t * __restrict__ lo4,
    const uint32_t * __restrict__ hi2,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int64_t y_nb1_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;
    const int row = blockIdx.x * 8 + wave_id;

    const uint32_t my_lut0 = (uint32_t)lut_u16[lane];
    const uint32_t my_lut1 = (uint32_t)lut_u16[lane + 32];

    const int stride_c  = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_c + 31) >> 5;
    const uint4 * lo4_u4 = reinterpret_cast<const uint4 *>(lo4);
    const uint2 * hi2_u2 = reinterpret_cast<const uint2 *>(hi2);
    const uint4 * x_u4   = reinterpret_cast<const uint4 *>(x_h2_all + (size_t)b * (K >> 1));

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 1;
        const int xb = c << 2;

        uint4 lo_row = make_uint4(0, 0, 0, 0);
        uint2 hi_row = make_uint2(0, 0);
        float sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo4_u4[idx_c];
            hi_row = hi2_u2[idx_c];
            sc_row = __half2float(scales[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 xw = valid ? x_u4[xb + w] : make_uint4(0, 0, 0, 0);
            const uint32_t xv[4] = {xw.x, xw.y, xw.z, xw.w};
            const uint32_t v     = (w == 0) ? lo_row.x : (w == 1) ? lo_row.y : (w == 2) ? lo_row.z : lo_row.w;
            const uint32_t hi_w  = (w < 2) ? hi_row.x : hi_row.y;
            const int hi_base    = (w & 1) * 16;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t i0 = ((v >> (p * 8))     & 0xFu) | (((hi_w >> (hi_base + p * 4))     & 0x3u) << 4);
                const uint32_t i1 = ((v >> (p * 8 + 4)) & 0xFu) | (((hi_w >> (hi_base + p * 4 + 2)) & 0x3u) << 4);
                const uint32_t a0 = EM_SHFL(my_lut0, i0 & 31u, 32);
                const uint32_t b0 = EM_SHFL(my_lut1, i0 & 31u, 32);
                const uint32_t a1 = EM_SHFL(my_lut0, i1 & 31u, 32);
                const uint32_t b1 = EM_SHFL(my_lut1, i1 & 31u, 32);
                gacc = em_gacc_fdot2(em_pack_h16((i0 & 32u) ? b0 : a0, (i1 & 32u) ? b1 : a1), xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        const float s = em_wave32_sum(acc);
        if (lane == 0) y_all[(size_t)b * y_nb1_f32 + row] = s;
    }
}

// --- 1q8a. EM1D_Q8_G128 dense GEMV (signed int8 x fp16 group scale, LUT-free) ---
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_q8_g128_kernel(
    const int8_t   * __restrict__ q8,
    const __half   * __restrict__ scales,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int64_t y_nb1_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;
    const int row = blockIdx.x * 8 + wave_id;

    const int stride_c  = K >> 5;
    const int stride_sc = K >> 7;
    const int n_iters   = (stride_c + 31) >> 5;
    const int q_stride_u4 = K >> 4;
    const uint4 * q8_u4 = reinterpret_cast<const uint4 *>(q8);
    const uint4 * x_u4  = reinterpret_cast<const uint4 *>(x_h2_all + (size_t)b * (K >> 1));

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 2;
        const int xb = c << 2;

        uint32_t qw[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) qw[i] = 0u;
        float sc_row = 0.0f;
        if (valid && row < N) {
            const size_t qidx = (size_t)row * q_stride_u4 + (c << 1);
            const uint4 qa = q8_u4[qidx];
            const uint4 qb = q8_u4[qidx + 1];
            qw[0] = qa.x; qw[1] = qa.y; qw[2] = qa.z; qw[3] = qa.w;
            qw[4] = qb.x; qw[5] = qb.y; qw[6] = qb.z; qw[7] = qb.w;
            sc_row = __half2float(scales[(size_t)row * stride_sc + g]) * (1.0f / 127.0f);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 xw = valid ? x_u4[xb + w] : make_uint4(0, 0, 0, 0);
            const uint32_t xv[4] = {xw.x, xw.y, xw.z, xw.w};
            const uint32_t wa = qw[w * 2];
            const uint32_t wb = qw[w * 2 + 1];
            const uint32_t wh2[4] = {
                em_f2_to_h2_u32((float)em_i8_at(wa, 0), (float)em_i8_at(wa, 1)),
                em_f2_to_h2_u32((float)em_i8_at(wa, 2), (float)em_i8_at(wa, 3)),
                em_f2_to_h2_u32((float)em_i8_at(wb, 0), (float)em_i8_at(wb, 1)),
                em_f2_to_h2_u32((float)em_i8_at(wb, 2), (float)em_i8_at(wb, 3)),
            };
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                gacc = em_gacc_fdot2(wh2[p], xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        const float s = em_wave32_sum(acc);
        if (lane == 0) y_all[(size_t)b * y_nb1_f32 + row] = s;
    }
}

// --- 1q5b. EM1D_Q5_G64 tile dequant to FP16 [tile_N, K] for fast rocBLAS/cuBLAS prefill ---
__global__ void em_dequant_q5_g64_f16_kernel(
    const uint32_t * __restrict__ lo4,
    const uint32_t * __restrict__ hi1,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    __half         * __restrict__ dst_f16,
    int row_start, int tile_N, int K)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int u32_per_row = K >> 3;
    const int total_u32 = tile_N * u32_per_row;
    if (idx >= total_u32) return;

    const int local_r = idx / u32_per_row;
    const int c_u32   = idx - local_r * u32_per_row;
    const int row     = row_start + local_r;
    const int g       = c_u32 >> 3;

    const uint32_t v  = lo4[(size_t)row * u32_per_row + c_u32];
    const uint32_t h  = hi1[(size_t)row * (K >> 5) + (c_u32 >> 2)];
    const int      hb = (c_u32 & 3) * 8;
    const float    sc = __half2float(scales[(size_t)row * (K >> 6) + g]);
    __half * out      = dst_f16 + (size_t)local_r * K + (c_u32 << 3);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t id5 = ((v >> (i * 4)) & 0xFu) | (((h >> (hb + i)) & 0x1u) << 4);
        uint16_t bits = lut_u16[id5];
        __half hh;
        memcpy(&hh, &bits, sizeof(__half));
        out[i] = __float2half(__half2float(hh) * sc);
    }
}

// --- 1q6b. EM1D_Q6_G64 tile dequant to FP16 [tile_N, K] ---
__global__ void em_dequant_q6_g64_f16_kernel(
    const uint32_t * __restrict__ lo4,
    const uint32_t * __restrict__ hi2,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    __half         * __restrict__ dst_f16,
    int row_start, int tile_N, int K)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int u32_per_row = K >> 3;
    const int total_u32 = tile_N * u32_per_row;
    if (idx >= total_u32) return;

    const int local_r = idx / u32_per_row;
    const int c_u32   = idx - local_r * u32_per_row;
    const int row     = row_start + local_r;
    const int g       = c_u32 >> 3;

    const uint32_t v  = lo4[(size_t)row * u32_per_row + c_u32];
    const uint16_t h  = reinterpret_cast<const uint16_t *>(hi2)[(size_t)row * (K >> 3) + c_u32];
    const float    sc = __half2float(scales[(size_t)row * (K >> 6) + g]);
    __half * out      = dst_f16 + (size_t)local_r * K + (c_u32 << 3);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t id6 = ((v >> (i * 4)) & 0xFu) | (((uint32_t)(h >> (i * 2)) & 0x3u) << 4);
        uint16_t bits = lut_u16[id6];
        __half hh;
        memcpy(&hh, &bits, sizeof(__half));
        out[i] = __float2half(__half2float(hh) * sc);
    }
}

// --- 1q8b. EM1D_Q8_G128 tile dequant to FP16 [tile_N, K] (LUT-free) ---
__global__ void em_dequant_q8_g128_f16_kernel(
    const uint32_t * __restrict__ q8,
    const __half   * __restrict__ scales,
    __half         * __restrict__ dst_f16,
    int row_start, int tile_N, int K)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int u32_per_row = K >> 2;
    const int total_u32 = tile_N * u32_per_row;
    if (idx >= total_u32) return;

    const int local_r = idx / u32_per_row;
    const int c_u32   = idx - local_r * u32_per_row;
    const int row     = row_start + local_r;
    const int g       = c_u32 >> 5; // 32 u32 == 128 weights == 1 scale group

    const uint32_t v  = q8[(size_t)row * u32_per_row + c_u32];
    const float    sc = __half2float(scales[(size_t)row * (K >> 7) + g]) * (1.0f / 127.0f);
    __half * out      = dst_f16 + (size_t)local_r * K + (c_u32 << 2);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = __float2half((float)em_i8_at(v, i) * sc);
    }
}

// --- 1q5c. EM1D_Q5_G64 GET_ROWS ---
__global__ void em_get_rows_q5_g64_kernel(
    const uint32_t * __restrict__ lo4,
    const uint32_t * __restrict__ hi1,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    const int32_t  * __restrict__ ids,
    float          * __restrict__ dst,
    int K, int n_tokens, int64_t dst_nb1_f32)
{
    const int c_u32 = blockIdx.x * blockDim.x + threadIdx.x;
    const int t     = blockIdx.y;
    const int u32_per_row = K >> 3;
    if (c_u32 >= u32_per_row || t >= n_tokens) return;

    const int row = ids[t];
    const int g   = c_u32 >> 3;
    const uint32_t v  = lo4[(size_t)row * u32_per_row + c_u32];
    const uint32_t h  = hi1[(size_t)row * (K >> 5) + (c_u32 >> 2)];
    const int      hb = (c_u32 & 3) * 8;
    const float    sc = __half2float(scales[(size_t)row * (K >> 6) + g]);
    float * out       = dst + (size_t)t * dst_nb1_f32 + (c_u32 << 3);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t id5 = ((v >> (i * 4)) & 0xFu) | (((h >> (hb + i)) & 0x1u) << 4);
        uint16_t bits = lut_u16[id5];
        __half hh;
        memcpy(&hh, &bits, sizeof(__half));
        out[i] = __half2float(hh) * sc;
    }
}

// --- 1q6c. EM1D_Q6_G64 GET_ROWS ---
__global__ void em_get_rows_q6_g64_kernel(
    const uint32_t * __restrict__ lo4,
    const uint32_t * __restrict__ hi2,
    const __half   * __restrict__ scales,
    const uint16_t * __restrict__ lut_u16,
    const int32_t  * __restrict__ ids,
    float          * __restrict__ dst,
    int K, int n_tokens, int64_t dst_nb1_f32)
{
    const int c_u32 = blockIdx.x * blockDim.x + threadIdx.x;
    const int t     = blockIdx.y;
    const int u32_per_row = K >> 3;
    if (c_u32 >= u32_per_row || t >= n_tokens) return;

    const int row = ids[t];
    const int g   = c_u32 >> 3;
    const uint32_t v = lo4[(size_t)row * u32_per_row + c_u32];
    const uint16_t h = reinterpret_cast<const uint16_t *>(hi2)[(size_t)row * (K >> 3) + c_u32];
    const float    sc = __half2float(scales[(size_t)row * (K >> 6) + g]);
    float * out       = dst + (size_t)t * dst_nb1_f32 + (c_u32 << 3);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t id6 = ((v >> (i * 4)) & 0xFu) | (((uint32_t)(h >> (i * 2)) & 0x3u) << 4);
        uint16_t bits = lut_u16[id6];
        __half hh;
        memcpy(&hh, &bits, sizeof(__half));
        out[i] = __half2float(hh) * sc;
    }
}

// --- 1q8c. EM1D_Q8_G128 GET_ROWS (LUT-free) ---
__global__ void em_get_rows_q8_g128_kernel(
    const uint32_t * __restrict__ q8,
    const __half   * __restrict__ scales,
    const int32_t  * __restrict__ ids,
    float          * __restrict__ dst,
    int K, int n_tokens, int64_t dst_nb1_f32)
{
    const int c_u32 = blockIdx.x * blockDim.x + threadIdx.x;
    const int t     = blockIdx.y;
    const int u32_per_row = K >> 2;
    if (c_u32 >= u32_per_row || t >= n_tokens) return;

    const int row = ids[t];
    const int g   = c_u32 >> 5;
    const uint32_t v = q8[(size_t)row * u32_per_row + c_u32];
    const float    sc = __half2float(scales[(size_t)row * (K >> 7) + g]) * (1.0f / 127.0f);
    float * out       = dst + (size_t)t * dst_nb1_f32 + (c_u32 << 2);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = (float)em_i8_at(v, i) * sc;
    }
}

// --- 2. EM1D_Q3_G64 MoE GEMV (R_PER_WAVE=1, inline remap + optional direct F32->F16) ---
template <bool X_IS_F32>
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_q3_g64_moe_kernel(
    const uint32_t * __restrict__ lo2_all,
    const uint32_t * __restrict__ hi1_all,
    const __half   * __restrict__ scales_all,
    const uint16_t * __restrict__ lut_all,
    const int32_t  * __restrict__ ids,
    const int32_t  * __restrict__ remap,
    const void     * __restrict__ x_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int n_orig_experts, int n_experts,
    int64_t ids_nb1_i32, int64_t x_nb1_f32, int64_t x_nb2_f32, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int e    = em_resolve_expert(ids[(size_t)tok * ids_nb1_i32 + slot], remap, n_orig_experts, n_experts);

    const uint32_t my_lut = (lane < 8) ? (uint32_t)lut_all[(size_t)e * 8 + lane] : 0u;

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint2    * lo2_u2 = reinterpret_cast<const uint2 *>(lo2_all) + exp_c_off;
    const uint32_t * hi1_u1 = hi1_all + exp_c_off;
    const __half   * sc_ptr = scales_all + exp_sc_off;

    const int x_slot = (ne11 == 1) ? 0 : slot;
    const float * x_f32_row = X_IS_F32 ? (reinterpret_cast<const float *>(x_all) + (size_t)tok * x_nb2_f32 + (size_t)x_slot * x_nb1_f32) : nullptr;
    const uint4 * x_u4      = X_IS_F32 ? nullptr : reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(x_all) + ((size_t)tok * ne11 + x_slot) * (K >> 1));

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 1;
        const int xb = c << 2;

        uint2    lo_row = make_uint2(0, 0);
        uint32_t hi_row = 0u;
        float    sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo2_u2[idx_c];
            hi_row = hi1_u1[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t xv[4] = {0u, 0u, 0u, 0u};
            if (valid) {
                if constexpr (X_IS_F32) {
                    em_load_x8_f32(x_f32_row, xb + w, xv);
                } else {
                    const uint4 xw = x_u4[xb + w];
                    xv[0] = xw.x; xv[1] = xw.y; xv[2] = xw.z; xv[3] = xw.w;
                }
            }
            const int lo_shift_base = (w & 1) * 16;
            const int hi_shift_base = w * 8;
            const uint32_t lo_w = (w < 2) ? lo_row.x : lo_row.y;
            const uint32_t hi_w = hi_row;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t i0 = ((lo_w >> (lo_shift_base + p * 4))     & 0x3u) | (((hi_w >> (hi_shift_base + p * 2))     & 0x1u) << 2);
                const uint32_t i1 = ((lo_w >> (lo_shift_base + p * 4 + 2)) & 0x3u) | (((hi_w >> (hi_shift_base + p * 2 + 1)) & 0x1u) << 2);
                const uint32_t l0 = EM_SHFL(my_lut, i0, 32);
                const uint32_t l1 = EM_SHFL(my_lut, i1, 32);
                gacc = em_gacc_fdot2(em_pack_h16(l0, l1), xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        float s = em_wave32_sum(acc);
        if (lane == 0) {
            const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
            y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = s;
        }
    }
}


// --- 3. EM2D_K32_G128 MoE GEMV (R_PER_WAVE=1, 288.1 GB/s @ B=1, 0 spills, inline remap) ---
template <bool X_IS_F32>
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_2d_k32_g128_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const uint16_t * __restrict__ hi1_all,
    const __half   * __restrict__ scales_all,
    const uint32_t * __restrict__ lut_h2_all,
    const int32_t  * __restrict__ ids,
    const int32_t  * __restrict__ remap,
    const void     * __restrict__ x_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int n_orig_experts, int n_experts,
    int64_t ids_nb1_i32, int64_t x_nb1_f32, int64_t x_nb2_f32, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int e    = em_resolve_expert(ids[(size_t)tok * ids_nb1_i32 + slot], remap, n_orig_experts, n_experts);

    const uint32_t my_lut = lut_h2_all[(size_t)e * 32 + lane];

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 7;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint2    * lo4_u2  = reinterpret_cast<const uint2 *>(lo4_all) + exp_c_off;
    const uint16_t * hi1_u16 = hi1_all + exp_c_off;
    const __half   * sc_ptr  = scales_all + exp_sc_off;

    const int x_slot = (ne11 == 1) ? 0 : slot;
    const uint4 * x_u4 = reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(x_all) + ((size_t)tok * ne11 + x_slot) * (K >> 1));
    (void)x_nb1_f32; (void)x_nb2_f32;

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 2;
        const int xb = c << 2;

        uint2    lo_row = make_uint2(0, 0);
        uint32_t hi_row = 0u;
        float    sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo4_u2[idx_c];
            hi_row = (uint32_t)hi1_u16[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 xw = valid ? x_u4[xb + w] : make_uint4(0, 0, 0, 0);
            const uint32_t xv[4] = {xw.x, xw.y, xw.z, xw.w};
            const int lo_shift_base = (w & 1) * 16;
            const int hi_shift_base = w * 4;
            const uint32_t lo_w = (w < 2) ? lo_row.x : lo_row.y;
            const uint32_t hi_w = hi_row;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t idx = ((lo_w >> (lo_shift_base + p * 4)) & 0xFu) | (((hi_w >> (hi_shift_base + p)) & 0x1u) << 4);
                gacc = em_gacc_fdot2(EM_SHFL(my_lut, idx, 32), xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        float s = em_wave32_sum(acc);
        if (lane == 0) {
            const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
            y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = s;
        }
    }
}


// --- 3b. EM2D_K16_G128 MoE GEMV (R_PER_WAVE=1, 0 spills, inline remap) ---
template <bool X_IS_F32>
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_2d_k16_g128_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const __half   * __restrict__ scales_all,
    const uint32_t * __restrict__ lut_h2_all,
    const int32_t  * __restrict__ ids,
    const int32_t  * __restrict__ remap,
    const void     * __restrict__ x_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int n_orig_experts, int n_experts,
    int64_t ids_nb1_i32, int64_t x_nb1_f32, int64_t x_nb2_f32, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int e    = em_resolve_expert(ids[(size_t)tok * ids_nb1_i32 + slot], remap, n_orig_experts, n_experts);

    const uint32_t my_lut = lut_h2_all[(size_t)e * 16 + (lane & 15)];

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 7;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint2  * lo4_u2  = reinterpret_cast<const uint2 *>(lo4_all) + exp_c_off;
    const __half * sc_ptr  = scales_all + exp_sc_off;

    const int x_slot = (ne11 == 1) ? 0 : slot;
    const uint4 * x_u4 = reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(x_all) + ((size_t)tok * ne11 + x_slot) * (K >> 1));
    (void)x_nb1_f32; (void)x_nb2_f32;

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 2;
        const int xb = c << 2;

        uint2 lo_row = make_uint2(0, 0);
        float sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo4_u2[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 xw = valid ? x_u4[xb + w] : make_uint4(0, 0, 0, 0);
            const uint32_t xv[4] = {xw.x, xw.y, xw.z, xw.w};
            const int lo_shift_base = (w & 1) * 16;
            const uint32_t lo_w = (w < 2) ? lo_row.x : lo_row.y;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t idx = (lo_w >> (lo_shift_base + p * 4)) & 0xFu;
                gacc = em_gacc_fdot2(EM_SHFL(my_lut, idx, 32), xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        float s = em_wave32_sum(acc);
        if (lane == 0) {
            const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
            y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = s;
        }
    }
}

// --- 3c. EM2D_K8_G128 MoE GEMV (R_PER_WAVE=1, 0 spills, inline remap) ---
template <bool X_IS_F32>
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_2d_k8_g128_moe_kernel(
    const uint32_t * __restrict__ lo2_all,
    const uint16_t * __restrict__ hi1_all,
    const __half   * __restrict__ scales_all,
    const uint32_t * __restrict__ lut_h2_all,
    const int32_t  * __restrict__ ids,
    const int32_t  * __restrict__ remap,
    const void     * __restrict__ x_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int n_orig_experts, int n_experts,
    int64_t ids_nb1_i32, int64_t x_nb1_f32, int64_t x_nb2_f32, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int e    = em_resolve_expert(ids[(size_t)tok * ids_nb1_i32 + slot], remap, n_orig_experts, n_experts);

    const uint32_t my_lut = lut_h2_all[(size_t)e * 8 + (lane & 7)];

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 7;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint32_t * lo2_u1  = lo2_all + exp_c_off;
    const uint16_t * hi1_u16 = hi1_all + exp_c_off;
    const __half   * sc_ptr  = scales_all + exp_sc_off;

    const int x_slot = (ne11 == 1) ? 0 : slot;
    const uint4 * x_u4 = reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(x_all) + ((size_t)tok * ne11 + x_slot) * (K >> 1));
    (void)x_nb1_f32; (void)x_nb2_f32;

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 2;
        const int xb = c << 2;

        uint32_t lo_row = 0u;
        uint32_t hi_row = 0u;
        float    sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo2_u1[idx_c];
            hi_row = (uint32_t)hi1_u16[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 xw = valid ? x_u4[xb + w] : make_uint4(0, 0, 0, 0);
            const uint32_t xv[4] = {xw.x, xw.y, xw.z, xw.w};
            const int lo_shift_base = w * 8;
            const int hi_shift_base = w * 4;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t idx = ((lo_row >> (lo_shift_base + p * 2)) & 0x3u) | (((hi_row >> (hi_shift_base + p)) & 0x1u) << 2);
                gacc = em_gacc_fdot2(EM_SHFL(my_lut, idx, 32), xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        float s = em_wave32_sum(acc);
        if (lane == 0) {
            const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
            y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = s;
        }
    }
}

// --- 3d. EM1D_Q4_G64 MoE GEMV (R_PER_WAVE=1, inline remap + optional direct F32->F16) ---
template <bool X_IS_F32>
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_q4_g64_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const __half   * __restrict__ scales_all,
    const uint16_t * __restrict__ lut_all,
    const int32_t  * __restrict__ ids,
    const int32_t  * __restrict__ remap,
    const void     * __restrict__ x_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int n_orig_experts, int n_experts,
    int64_t ids_nb1_i32, int64_t x_nb1_f32, int64_t x_nb2_f32, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int e    = em_resolve_expert(ids[(size_t)tok * ids_nb1_i32 + slot], remap, n_orig_experts, n_experts);

    const uint32_t my_lut = (lane < 16) ? (uint32_t)lut_all[(size_t)e * 16 + lane] : 0u;

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint4    * lo4_u4 = reinterpret_cast<const uint4 *>(lo4_all) + exp_c_off;
    const __half   * sc_ptr = scales_all + exp_sc_off;

    const int x_slot = (ne11 == 1) ? 0 : slot;
    const float * x_f32_row = X_IS_F32 ? (reinterpret_cast<const float *>(x_all) + (size_t)tok * x_nb2_f32 + (size_t)x_slot * x_nb1_f32) : nullptr;
    const uint4 * x_u4      = X_IS_F32 ? nullptr : reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(x_all) + ((size_t)tok * ne11 + x_slot) * (K >> 1));

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 1;
        const int xb = c << 2;

        uint4 lo_row = make_uint4(0, 0, 0, 0);
        float sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo4_u4[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t xv[4] = {0u, 0u, 0u, 0u};
            if (valid) {
                if constexpr (X_IS_F32) {
                    em_load_x8_f32(x_f32_row, xb + w, xv);
                } else {
                    const uint4 xw = x_u4[xb + w];
                    xv[0] = xw.x; xv[1] = xw.y; xv[2] = xw.z; xv[3] = xw.w;
                }
            }
            const uint32_t v = (w == 0) ? lo_row.x : (w == 1) ? lo_row.y : (w == 2) ? lo_row.z : lo_row.w;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t l0 = EM_SHFL(my_lut, (v >> (p * 8))     & 0xFu, 32);
                const uint32_t l1 = EM_SHFL(my_lut, (v >> (p * 8 + 4)) & 0xFu, 32);
                gacc = em_gacc_fdot2(em_pack_h16(l0, l1), xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        float s = em_wave32_sum(acc);
        if (lane == 0) {
            const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
            y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = s;
        }
    }
}

// --- 3e. EM1D_Q5_G64 MoE GEMV (lo4 nibble | hi1 bit -> 32-entry per-expert LUT, 0..31) ---
template <bool X_IS_F32>
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_q5_g64_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const uint32_t * __restrict__ hi1_all,
    const __half   * __restrict__ scales_all,
    const uint16_t * __restrict__ lut_all,
    const int32_t  * __restrict__ ids,
    const int32_t  * __restrict__ remap,
    const void     * __restrict__ x_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int n_orig_experts, int n_experts,
    int64_t ids_nb1_i32, int64_t x_nb1_f32, int64_t x_nb2_f32, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int e    = em_resolve_expert(ids[(size_t)tok * ids_nb1_i32 + slot], remap, n_orig_experts, n_experts);

    // Exactly 32 codebook entries -> one per lane, so every lookup is a plain 32-bit shuffle.
    const uint32_t my_lut = (uint32_t)lut_all[(size_t)e * 32 + lane];

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint4    * lo4_u4 = reinterpret_cast<const uint4 *>(lo4_all) + exp_c_off;
    const uint32_t * hi1_u1 = hi1_all + exp_c_off;
    const __half   * sc_ptr = scales_all + exp_sc_off;

    const int x_slot = (ne11 == 1) ? 0 : slot;
    const float * x_f32_row = X_IS_F32 ? (reinterpret_cast<const float *>(x_all) + (size_t)tok * x_nb2_f32 + (size_t)x_slot * x_nb1_f32) : nullptr;
    const uint4 * x_u4      = X_IS_F32 ? nullptr : reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(x_all) + ((size_t)tok * ne11 + x_slot) * (K >> 1));

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 1;
        const int xb = c << 2;

        uint4    lo_row = make_uint4(0, 0, 0, 0);
        uint32_t hi_row = 0u;
        float    sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo4_u4[idx_c];
            hi_row = hi1_u1[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t xv[4] = {0u, 0u, 0u, 0u};
            if (valid) {
                if constexpr (X_IS_F32) {
                    em_load_x8_f32(x_f32_row, xb + w, xv);
                } else {
                    const uint4 xw = x_u4[xb + w];
                    xv[0] = xw.x; xv[1] = xw.y; xv[2] = xw.z; xv[3] = xw.w;
                }
            }
            const uint32_t v          = (w == 0) ? lo_row.x : (w == 1) ? lo_row.y : (w == 2) ? lo_row.z : lo_row.w;
            const int      hi_base    = w * 8;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t i0 = ((v >> (p * 8))     & 0xFu) | (((hi_row >> (hi_base + p * 2))     & 0x1u) << 4);
                const uint32_t i1 = ((v >> (p * 8 + 4)) & 0xFu) | (((hi_row >> (hi_base + p * 2 + 1)) & 0x1u) << 4);
                const uint32_t l0 = EM_SHFL(my_lut, i0, 32);
                const uint32_t l1 = EM_SHFL(my_lut, i1, 32);
                gacc = em_gacc_fdot2(em_pack_h16(l0, l1), xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        float s = em_wave32_sum(acc);
        if (lane == 0) {
            const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
            y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = s;
        }
    }
}

// --- 3f. EM1D_Q6_G64 MoE GEMV (lo4 nibble | hi2 2-bit -> 64-entry LUT, warp-uniform dual shuffle) ---
template <bool X_IS_F32>
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_q6_g64_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const uint32_t * __restrict__ hi2_all,
    const __half   * __restrict__ scales_all,
    const uint16_t * __restrict__ lut_all,
    const int32_t  * __restrict__ ids,
    const int32_t  * __restrict__ remap,
    const void     * __restrict__ x_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int n_orig_experts, int n_experts,
    int64_t ids_nb1_i32, int64_t x_nb1_f32, int64_t x_nb2_f32, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int e    = em_resolve_expert(ids[(size_t)tok * ids_nb1_i32 + slot], remap, n_orig_experts, n_experts);

    // 64 codebook entries -> both halves live in registers; index bit 5 selects the half.
    const uint32_t my_lut0 = (uint32_t)lut_all[(size_t)e * 64 + lane];
    const uint32_t my_lut1 = (uint32_t)lut_all[(size_t)e * 64 + lane + 32];

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint4    * lo4_u4 = reinterpret_cast<const uint4 *>(lo4_all) + exp_c_off;
    const uint2    * hi2_u2 = reinterpret_cast<const uint2 *>(hi2_all) + exp_c_off;
    const __half   * sc_ptr = scales_all + exp_sc_off;

    const int x_slot = (ne11 == 1) ? 0 : slot;
    const float * x_f32_row = X_IS_F32 ? (reinterpret_cast<const float *>(x_all) + (size_t)tok * x_nb2_f32 + (size_t)x_slot * x_nb1_f32) : nullptr;
    const uint4 * x_u4      = X_IS_F32 ? nullptr : reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(x_all) + ((size_t)tok * ne11 + x_slot) * (K >> 1));

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 1;
        const int xb = c << 2;

        uint4    lo_row = make_uint4(0, 0, 0, 0);
        uint2    hi_row = make_uint2(0, 0);
        float    sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo4_u4[idx_c];
            hi_row = hi2_u2[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t xv[4] = {0u, 0u, 0u, 0u};
            if (valid) {
                if constexpr (X_IS_F32) {
                    em_load_x8_f32(x_f32_row, xb + w, xv);
                } else {
                    const uint4 xw = x_u4[xb + w];
                    xv[0] = xw.x; xv[1] = xw.y; xv[2] = xw.z; xv[3] = xw.w;
                }
            }
            const uint32_t v      = (w == 0) ? lo_row.x : (w == 1) ? lo_row.y : (w == 2) ? lo_row.z : lo_row.w;
            const uint32_t hi_w   = (w < 2) ? hi_row.x : hi_row.y;
            const int      hi_base = (w & 1) * 16;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t n0 = (v >> (p * 8))     & 0xFu;
                const uint32_t n1 = (v >> (p * 8 + 4)) & 0xFu;
                const uint32_t i0 = n0 | (((hi_w >> (hi_base + p * 4))     & 0x3u) << 4);
                const uint32_t i1 = n1 | (((hi_w >> (hi_base + p * 4 + 2)) & 0x3u) << 4);
                // Both halves are shuffled unconditionally (warp-uniform) then selected: no divergent shfl.
                const uint32_t a0 = EM_SHFL(my_lut0, i0 & 31u, 32);
                const uint32_t b0 = EM_SHFL(my_lut1, i0 & 31u, 32);
                const uint32_t a1 = EM_SHFL(my_lut0, i1 & 31u, 32);
                const uint32_t b1 = EM_SHFL(my_lut1, i1 & 31u, 32);
                const uint32_t l0 = (i0 & 32u) ? b0 : a0;
                const uint32_t l1 = (i1 & 32u) ? b1 : a1;
                gacc = em_gacc_fdot2(em_pack_h16(l0, l1), xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        float s = em_wave32_sum(acc);
        if (lane == 0) {
            const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
            y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = s;
        }
    }
}

// --- 3g. EM1D_Q8_G128 MoE GEMV (signed int8 x fp16 group scale, LUT-free) ---
template <bool X_IS_F32>
__global__ EM_LAUNCH_BOUNDS_GEMV
void em_gemv_q8_g128_moe_kernel(
    const int8_t   * __restrict__ q8_all,
    const __half   * __restrict__ scales_all,
    const int32_t  * __restrict__ ids,
    const int32_t  * __restrict__ remap,
    const void     * __restrict__ x_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int n_orig_experts, int n_experts,
    int64_t ids_nb1_i32, int64_t x_nb1_f32, int64_t x_nb2_f32, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.y;
    const int tok  = blockIdx.z;
    const int e    = em_resolve_expert(ids[(size_t)tok * ids_nb1_i32 + slot], remap, n_orig_experts, n_experts);

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;      // one 32-weight chunk == 2 uint4
    const int stride_sc = K >> 7;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_q_off  = (size_t)e * N * (K >> 4); // uint4 units (16 bytes)
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint4    * q8_u4  = reinterpret_cast<const uint4 *>(q8_all) + exp_q_off;
    const __half   * sc_ptr = scales_all + exp_sc_off;
    const int        q_stride_u4 = K >> 4;

    const int x_slot = (ne11 == 1) ? 0 : slot;
    const float * x_f32_row = X_IS_F32 ? (reinterpret_cast<const float *>(x_all) + (size_t)tok * x_nb2_f32 + (size_t)x_slot * x_nb1_f32) : nullptr;
    const uint4 * x_u4      = X_IS_F32 ? nullptr : reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(x_all) + ((size_t)tok * ne11 + x_slot) * (K >> 1));

    float acc = 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 2;
        const int xb = c << 2;

        uint32_t qw[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) qw[i] = 0u;
        float sc_row = 0.0f;
        if (valid && row < N) {
            const size_t qidx = (size_t)row * q_stride_u4 + (c << 1);
            const uint4 qa = q8_u4[qidx];
            const uint4 qb = q8_u4[qidx + 1];
            qw[0] = qa.x; qw[1] = qa.y; qw[2] = qa.z; qw[3] = qa.w;
            qw[4] = qb.x; qw[5] = qb.y; qw[6] = qb.z; qw[7] = qb.w;
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]) * (1.0f / 127.0f);
        }

        em_gacc_t gacc = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t xv[4] = {0u, 0u, 0u, 0u};
            if (valid) {
                if constexpr (X_IS_F32) {
                    em_load_x8_f32(x_f32_row, xb + w, xv);
                } else {
                    const uint4 xw = x_u4[xb + w];
                    xv[0] = xw.x; xv[1] = xw.y; xv[2] = xw.z; xv[3] = xw.w;
                }
            }
            const uint32_t wa = qw[w * 2];
            const uint32_t wb = qw[w * 2 + 1];
            uint32_t wh2[4];
            wh2[0] = em_f2_to_h2_u32((float)em_i8_at(wa, 0), (float)em_i8_at(wa, 1));
            wh2[1] = em_f2_to_h2_u32((float)em_i8_at(wa, 2), (float)em_i8_at(wa, 3));
            wh2[2] = em_f2_to_h2_u32((float)em_i8_at(wb, 0), (float)em_i8_at(wb, 1));
            wh2[3] = em_f2_to_h2_u32((float)em_i8_at(wb, 2), (float)em_i8_at(wb, 3));
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                gacc = em_gacc_fdot2(wh2[p], xv[p], gacc);
            }
        }
        acc = fmaf(em_gacc_to_f32(gacc), sc_row, acc);
    }

    if (row < N) {
        float s = em_wave32_sum(acc);
        if (lane == 0) {
            const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
            y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = s;
        }
    }
}

// --- 4. Single-Launch Zero-Sync GPU-Grouped BT=8 MoE Prefill/Verify Kernels ---
__global__ void em_moe_build_tiles_kernel(
    const int32_t  * __restrict__ ids,
    uint32_t       * __restrict__ sorted_pairs,
    uint2          * __restrict__ tiles,
    int32_t        * __restrict__ d_num_tiles,
    int n_tokens, int n_used, int n_experts, int64_t ids_nb1_i32)
{
    __shared__ int s_counts[256];
    __shared__ int s_offsets[256];
    __shared__ int s_tile_off[256];

    const int tid = threadIdx.x;
    const int P   = n_tokens * n_used;

    s_counts[tid] = 0;
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        const int tok  = p / n_used;
        const int slot = p - tok * n_used;
        const int e    = ids[(size_t)tok * ids_nb1_i32 + slot];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc_p = 0;
        int acc_t = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int c   = s_counts[e];
            s_offsets[e]  = acc_p;
            s_tile_off[e] = acc_t;
            acc_p += c;
            acc_t += (c + 7) >> 3;
            s_counts[e]   = s_offsets[e];
        }
        *d_num_tiles = acc_t;
    }
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        const int tok  = p / n_used;
        const int slot = p - tok * n_used;
        const int e    = ids[(size_t)tok * ids_nb1_i32 + slot];
        if (e >= 0 && e < n_experts) {
            const int dst_i = atomicAdd(&s_counts[e], 1);
            sorted_pairs[dst_i] = ((uint32_t)tok << 8) | (uint32_t)slot;
        }
    }
    __syncthreads();

    if (tid < n_experts) {
        const int start = s_offsets[tid];
        const int cnt   = s_counts[tid] - start;
        const int tbase = s_tile_off[tid];
        for (int j = 0; j < cnt; j += 8) {
            const int c = (cnt - j < 8) ? (cnt - j) : 8;
            tiles[tbase + (j >> 3)] = make_uint2(((uint32_t)tid << 4) | (uint32_t)c, (uint32_t)(start + j));
        }
    }
}

__global__ EM_LAUNCH_BOUNDS
void em_gemm8_q3_g64_moe_kernel(
    const uint32_t * __restrict__ lo2_all,
    const uint32_t * __restrict__ hi1_all,
    const __half   * __restrict__ scales_all,
    const uint16_t * __restrict__ lut_all,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2    * __restrict__ tiles,
    const int32_t  * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;

    const uint2 ti    = tiles[tile_id];
    const int e       = (int)(ti.x >> 4);
    const int cnt     = (int)(ti.x & 0xFu);
    const int pstart  = (int)ti.y;

    __shared__ uint32_t s_pairs[8];
    __shared__ size_t   s_xbase[8];
    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok  = (int)(pr >> 8);
        const int slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const uint32_t my_lut = (lane < 8) ? (uint32_t)lut_all[(size_t)e * 8 + lane] : 0u;

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint2    * lo2_u2 = reinterpret_cast<const uint2 *>(lo2_all) + exp_c_off;
    const uint32_t * hi1_u1 = hi1_all + exp_c_off;
    const __half   * sc_ptr = scales_all + exp_sc_off;
    const uint4    * x_u4   = reinterpret_cast<const uint4 *>(x_h2_all);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 1;
        const int xb = c << 2;

        uint2    lo_row = make_uint2(0, 0);
        uint32_t hi_row = 0u;
        float    sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo2_u2[idx_c];
            hi_row = hi1_u1[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gv[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) gv[b] = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int lo_shift_base = (w & 1) * 16;
            const int hi_shift_base = w * 8;
            const uint32_t lo_w = (w < 2) ? lo_row.x : lo_row.y;
            const uint32_t hi_w = hi_row;
            uint32_t wh2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t i0 = ((lo_w >> (lo_shift_base + p * 4))     & 0x3u) | (((hi_w >> (hi_shift_base + p * 2))     & 0x1u) << 2);
                const uint32_t i1 = ((lo_w >> (lo_shift_base + p * 4 + 2)) & 0x3u) | (((hi_w >> (hi_shift_base + p * 2 + 1)) & 0x1u) << 2);
                wh2[p] = em_pack_h16(EM_SHFL(my_lut, i0, 32), EM_SHFL(my_lut, i1, 32));
            }
            if (valid) {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < cnt) {
                        const uint4 xw = x_u4[s_xbase[b] + xb + w];
                        em_gacc_t gb = gv[b];
                        gb = em_gacc_fdot2(wh2[0], xw.x, gb);
                        gb = em_gacc_fdot2(wh2[1], xw.y, gb);
                        gb = em_gacc_fdot2(wh2[2], xw.z, gb);
                        gb = em_gacc_fdot2(wh2[3], xw.w, gb);
                        gv[b] = gb;
                    }
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < cnt) acc[b] = fmaf(em_gacc_to_f32(gv[b]), sc_row, acc[b]);
        }
    }

    if (row < N) {
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        for (int b = 0; b < cnt; ++b) {
            const float sb = em_wave32_sum(acc[b]);
            if (lane == 0) {
                const uint32_t pr = s_pairs[b];
                const int tok  = (int)(pr >> 8);
                const int slot = (int)(pr & 0xFFu);
                y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = sb;
            }
        }
    }
}

__global__ EM_LAUNCH_BOUNDS
void em_gemm8_2d_k32_g128_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const uint16_t * __restrict__ hi1_all,
    const __half   * __restrict__ scales_all,
    const uint32_t * __restrict__ lut_h2_all,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2    * __restrict__ tiles,
    const int32_t  * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;

    const uint2 ti    = tiles[tile_id];
    const int e       = (int)(ti.x >> 4);
    const int cnt     = (int)(ti.x & 0xFu);
    const int pstart  = (int)ti.y;

    __shared__ uint32_t s_pairs[8];
    __shared__ size_t   s_xbase[8];
    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok  = (int)(pr >> 8);
        const int slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const uint32_t my_lut = lut_h2_all[(size_t)e * 32 + lane];

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 7;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint2    * lo4_u2  = reinterpret_cast<const uint2 *>(lo4_all) + exp_c_off;
    const uint16_t * hi1_u16 = hi1_all + exp_c_off;
    const __half   * sc_ptr  = scales_all + exp_sc_off;
    const uint4    * x_u4    = reinterpret_cast<const uint4 *>(x_h2_all);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 2;
        const int xb = c << 2;

        uint2    lo_row = make_uint2(0, 0);
        uint32_t hi_row = 0u;
        float    sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo4_u2[idx_c];
            hi_row = (uint32_t)hi1_u16[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gv[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) gv[b] = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int lo_shift_base = (w & 1) * 16;
            const int hi_shift_base = w * 4;
            const uint32_t lo_w = (w < 2) ? lo_row.x : lo_row.y;
            const uint32_t hi_w = hi_row;
            uint32_t wh2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t idx = ((lo_w >> (lo_shift_base + p * 4)) & 0xFu) | (((hi_w >> (hi_shift_base + p)) & 0x1u) << 4);
                wh2[p] = EM_SHFL(my_lut, idx, 32);
            }
            if (valid) {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < cnt) {
                        const uint4 xw = x_u4[s_xbase[b] + xb + w];
                        em_gacc_t gb = gv[b];
                        gb = em_gacc_fdot2(wh2[0], xw.x, gb);
                        gb = em_gacc_fdot2(wh2[1], xw.y, gb);
                        gb = em_gacc_fdot2(wh2[2], xw.z, gb);
                        gb = em_gacc_fdot2(wh2[3], xw.w, gb);
                        gv[b] = gb;
                    }
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < cnt) acc[b] = fmaf(em_gacc_to_f32(gv[b]), sc_row, acc[b]);
        }
    }

    if (row < N) {
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        for (int b = 0; b < cnt; ++b) {
            const float sb = em_wave32_sum(acc[b]);
            if (lane == 0) {
                const uint32_t pr = s_pairs[b];
                const int tok  = (int)(pr >> 8);
                const int slot = (int)(pr & 0xFFu);
                y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = sb;
            }
        }
    }
}

__global__ EM_LAUNCH_BOUNDS
void em_gemm8_2d_k16_g128_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const __half   * __restrict__ scales_all,
    const uint32_t * __restrict__ lut_h2_all,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2    * __restrict__ tiles,
    const int32_t  * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;

    const uint2 ti    = tiles[tile_id];
    const int e       = (int)(ti.x >> 4);
    const int cnt     = (int)(ti.x & 0xFu);
    const int pstart  = (int)ti.y;

    __shared__ uint32_t s_pairs[8];
    __shared__ size_t   s_xbase[8];
    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok  = (int)(pr >> 8);
        const int slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const uint32_t my_lut = lut_h2_all[(size_t)e * 16 + (lane & 15)];

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 7;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint2  * lo4_u2  = reinterpret_cast<const uint2 *>(lo4_all) + exp_c_off;
    const __half * sc_ptr  = scales_all + exp_sc_off;
    const uint4  * x_u4    = reinterpret_cast<const uint4 *>(x_h2_all);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 2;
        const int xb = c << 2;

        uint2 lo_row = make_uint2(0, 0);
        float sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo4_u2[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gv[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) gv[b] = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int lo_shift_base = (w & 1) * 16;
            const uint32_t lo_w = (w < 2) ? lo_row.x : lo_row.y;
            uint32_t wh2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t idx = (lo_w >> (lo_shift_base + p * 4)) & 0xFu;
                wh2[p] = EM_SHFL(my_lut, idx, 32);
            }
            if (valid) {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < cnt) {
                        const uint4 xw = x_u4[s_xbase[b] + xb + w];
                        em_gacc_t gb = gv[b];
                        gb = em_gacc_fdot2(wh2[0], xw.x, gb);
                        gb = em_gacc_fdot2(wh2[1], xw.y, gb);
                        gb = em_gacc_fdot2(wh2[2], xw.z, gb);
                        gb = em_gacc_fdot2(wh2[3], xw.w, gb);
                        gv[b] = gb;
                    }
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < cnt) acc[b] = fmaf(em_gacc_to_f32(gv[b]), sc_row, acc[b]);
        }
    }

    if (row < N) {
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        for (int b = 0; b < cnt; ++b) {
            const float sb = em_wave32_sum(acc[b]);
            if (lane == 0) {
                const uint32_t pr = s_pairs[b];
                const int tok  = (int)(pr >> 8);
                const int slot = (int)(pr & 0xFFu);
                y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = sb;
            }
        }
    }
}

// --- 4a. EM1D_Q4_G64 BT=8 MoE GEMM (grouped tiles, 8 tokens per block) ---
__global__ EM_LAUNCH_BOUNDS
void em_gemm8_q4_g64_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const __half   * __restrict__ scales_all,
    const uint16_t * __restrict__ lut_all,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2    * __restrict__ tiles,
    const int32_t  * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;

    const uint2 ti    = tiles[tile_id];
    const int e       = (int)(ti.x >> 4);
    const int cnt     = (int)(ti.x & 0xFu);
    const int pstart  = (int)ti.y;

    __shared__ uint32_t s_pairs[8];
    __shared__ size_t   s_xbase[8];
    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok  = (int)(pr >> 8);
        const int slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const uint32_t my_lut = (lane < 16) ? (uint32_t)lut_all[(size_t)e * 16 + lane] : 0u;

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint4    * lo4_u4 = reinterpret_cast<const uint4 *>(lo4_all) + exp_c_off;
    const __half   * sc_ptr = scales_all + exp_sc_off;
    const uint4    * x_u4   = reinterpret_cast<const uint4 *>(x_h2_all);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 1;
        const int xb = c << 2;

        uint4 lo_row = make_uint4(0, 0, 0, 0);
        float sc_row = 0.0f;
        if (valid && row < N) {
            lo_row = lo4_u4[(size_t)row * stride_c + c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gv[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) gv[b] = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = (w == 0) ? lo_row.x : (w == 1) ? lo_row.y : (w == 2) ? lo_row.z : lo_row.w;
            uint32_t wh2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t l0 = EM_SHFL(my_lut, (v >> (p * 8))     & 0xFu, 32);
                const uint32_t l1 = EM_SHFL(my_lut, (v >> (p * 8 + 4)) & 0xFu, 32);
                wh2[p] = em_pack_h16(l0, l1);
            }
            if (valid) {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < cnt) {
                        const uint4 xw = x_u4[s_xbase[b] + xb + w];
                        em_gacc_t gb = gv[b];
                        gb = em_gacc_fdot2(wh2[0], xw.x, gb);
                        gb = em_gacc_fdot2(wh2[1], xw.y, gb);
                        gb = em_gacc_fdot2(wh2[2], xw.z, gb);
                        gb = em_gacc_fdot2(wh2[3], xw.w, gb);
                        gv[b] = gb;
                    }
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < cnt) acc[b] = fmaf(em_gacc_to_f32(gv[b]), sc_row, acc[b]);
        }
    }

    if (row < N) {
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        for (int b = 0; b < cnt; ++b) {
            const float sb = em_wave32_sum(acc[b]);
            if (lane == 0) {
                const uint32_t pr = s_pairs[b];
                const int tok  = (int)(pr >> 8);
                const int slot = (int)(pr & 0xFFu);
                y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = sb;
            }
        }
    }
}

// --- 4b. EM1D_Q5_G64 BT=8 MoE GEMM (32-entry per-expert LUT) ---
__global__ EM_LAUNCH_BOUNDS
void em_gemm8_q5_g64_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const uint32_t * __restrict__ hi1_all,
    const __half   * __restrict__ scales_all,
    const uint16_t * __restrict__ lut_all,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2    * __restrict__ tiles,
    const int32_t  * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;

    const uint2 ti    = tiles[tile_id];
    const int e       = (int)(ti.x >> 4);
    const int cnt     = (int)(ti.x & 0xFu);
    const int pstart  = (int)ti.y;

    __shared__ uint32_t s_pairs[8];
    __shared__ size_t   s_xbase[8];
    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok  = (int)(pr >> 8);
        const int slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const uint32_t my_lut = (uint32_t)lut_all[(size_t)e * 32 + lane];

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint4    * lo4_u4 = reinterpret_cast<const uint4 *>(lo4_all) + exp_c_off;
    const uint32_t * hi1_u1 = hi1_all + exp_c_off;
    const __half   * sc_ptr = scales_all + exp_sc_off;
    const uint4    * x_u4   = reinterpret_cast<const uint4 *>(x_h2_all);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 1;
        const int xb = c << 2;

        uint4    lo_row = make_uint4(0, 0, 0, 0);
        uint32_t hi_row = 0u;
        float    sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo4_u4[idx_c];
            hi_row = hi1_u1[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gv[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) gv[b] = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v       = (w == 0) ? lo_row.x : (w == 1) ? lo_row.y : (w == 2) ? lo_row.z : lo_row.w;
            const int      hi_base = w * 8;
            uint32_t wh2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t i0 = ((v >> (p * 8))     & 0xFu) | (((hi_row >> (hi_base + p * 2))     & 0x1u) << 4);
                const uint32_t i1 = ((v >> (p * 8 + 4)) & 0xFu) | (((hi_row >> (hi_base + p * 2 + 1)) & 0x1u) << 4);
                wh2[p] = em_pack_h16(EM_SHFL(my_lut, i0, 32), EM_SHFL(my_lut, i1, 32));
            }
            if (valid) {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < cnt) {
                        const uint4 xw = x_u4[s_xbase[b] + xb + w];
                        em_gacc_t gb = gv[b];
                        gb = em_gacc_fdot2(wh2[0], xw.x, gb);
                        gb = em_gacc_fdot2(wh2[1], xw.y, gb);
                        gb = em_gacc_fdot2(wh2[2], xw.z, gb);
                        gb = em_gacc_fdot2(wh2[3], xw.w, gb);
                        gv[b] = gb;
                    }
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < cnt) acc[b] = fmaf(em_gacc_to_f32(gv[b]), sc_row, acc[b]);
        }
    }

    if (row < N) {
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        for (int b = 0; b < cnt; ++b) {
            const float sb = em_wave32_sum(acc[b]);
            if (lane == 0) {
                const uint32_t pr = s_pairs[b];
                const int tok  = (int)(pr >> 8);
                const int slot = (int)(pr & 0xFFu);
                y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = sb;
            }
        }
    }
}

// --- 4c. EM1D_Q6_G64 BT=8 MoE GEMM (64-entry LUT, warp-uniform dual shuffle) ---
__global__ EM_LAUNCH_BOUNDS
void em_gemm8_q6_g64_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const uint32_t * __restrict__ hi2_all,
    const __half   * __restrict__ scales_all,
    const uint16_t * __restrict__ lut_all,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2    * __restrict__ tiles,
    const int32_t  * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;

    const uint2 ti    = tiles[tile_id];
    const int e       = (int)(ti.x >> 4);
    const int cnt     = (int)(ti.x & 0xFu);
    const int pstart  = (int)ti.y;

    __shared__ uint32_t s_pairs[8];
    __shared__ size_t   s_xbase[8];
    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok  = (int)(pr >> 8);
        const int slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const uint32_t my_lut0 = (uint32_t)lut_all[(size_t)e * 64 + lane];
    const uint32_t my_lut1 = (uint32_t)lut_all[(size_t)e * 64 + lane + 32];

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 6;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint4    * lo4_u4 = reinterpret_cast<const uint4 *>(lo4_all) + exp_c_off;
    const uint2    * hi2_u2 = reinterpret_cast<const uint2 *>(hi2_all) + exp_c_off;
    const __half   * sc_ptr = scales_all + exp_sc_off;
    const uint4    * x_u4   = reinterpret_cast<const uint4 *>(x_h2_all);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 1;
        const int xb = c << 2;

        uint4    lo_row = make_uint4(0, 0, 0, 0);
        uint2    hi_row = make_uint2(0, 0);
        float    sc_row = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            lo_row = lo4_u4[idx_c];
            hi_row = hi2_u2[idx_c];
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gv[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) gv[b] = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v       = (w == 0) ? lo_row.x : (w == 1) ? lo_row.y : (w == 2) ? lo_row.z : lo_row.w;
            const uint32_t hi_w    = (w < 2) ? hi_row.x : hi_row.y;
            const int      hi_base = (w & 1) * 16;
            uint32_t wh2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t i0 = ((v >> (p * 8))     & 0xFu) | (((hi_w >> (hi_base + p * 4))     & 0x3u) << 4);
                const uint32_t i1 = ((v >> (p * 8 + 4)) & 0xFu) | (((hi_w >> (hi_base + p * 4 + 2)) & 0x3u) << 4);
                const uint32_t a0 = EM_SHFL(my_lut0, i0 & 31u, 32);
                const uint32_t b0 = EM_SHFL(my_lut1, i0 & 31u, 32);
                const uint32_t a1 = EM_SHFL(my_lut0, i1 & 31u, 32);
                const uint32_t b1 = EM_SHFL(my_lut1, i1 & 31u, 32);
                wh2[p] = em_pack_h16((i0 & 32u) ? b0 : a0, (i1 & 32u) ? b1 : a1);
            }
            if (valid) {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < cnt) {
                        const uint4 xw = x_u4[s_xbase[b] + xb + w];
                        em_gacc_t gb = gv[b];
                        gb = em_gacc_fdot2(wh2[0], xw.x, gb);
                        gb = em_gacc_fdot2(wh2[1], xw.y, gb);
                        gb = em_gacc_fdot2(wh2[2], xw.z, gb);
                        gb = em_gacc_fdot2(wh2[3], xw.w, gb);
                        gv[b] = gb;
                    }
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < cnt) acc[b] = fmaf(em_gacc_to_f32(gv[b]), sc_row, acc[b]);
        }
    }

    if (row < N) {
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        for (int b = 0; b < cnt; ++b) {
            const float sb = em_wave32_sum(acc[b]);
            if (lane == 0) {
                const uint32_t pr = s_pairs[b];
                const int tok  = (int)(pr >> 8);
                const int slot = (int)(pr & 0xFFu);
                y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = sb;
            }
        }
    }
}

// --- 4d. EM1D_Q8_G128 BT=8 MoE GEMM (signed int8 x fp16 group scale, LUT-free) ---
__global__ EM_LAUNCH_BOUNDS
void em_gemm8_q8_g128_moe_kernel(
    const int8_t   * __restrict__ q8_all,
    const __half   * __restrict__ scales_all,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2    * __restrict__ tiles,
    const int32_t  * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;

    const uint2 ti    = tiles[tile_id];
    const int e       = (int)(ti.x >> 4);
    const int cnt     = (int)(ti.x & 0xFu);
    const int pstart  = (int)ti.y;

    __shared__ uint32_t s_pairs[8];
    __shared__ size_t   s_xbase[8];
    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok  = (int)(pr >> 8);
        const int slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 7;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_q_off  = (size_t)e * N * (K >> 4); // uint4 units
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint4    * q8_u4  = reinterpret_cast<const uint4 *>(q8_all) + exp_q_off;
    const __half   * sc_ptr = scales_all + exp_sc_off;
    const uint4    * x_u4   = reinterpret_cast<const uint4 *>(x_h2_all);
    const int        q_stride_u4 = K >> 4;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 2;
        const int xb = c << 2;

        uint32_t qw[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) qw[i] = 0u;
        float sc_row = 0.0f;
        if (valid && row < N) {
            const size_t qidx = (size_t)row * q_stride_u4 + (c << 1);
            const uint4 qa = q8_u4[qidx];
            const uint4 qb = q8_u4[qidx + 1];
            qw[0] = qa.x; qw[1] = qa.y; qw[2] = qa.z; qw[3] = qa.w;
            qw[4] = qb.x; qw[5] = qb.y; qw[6] = qb.z; qw[7] = qb.w;
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]) * (1.0f / 127.0f);
        }

        em_gacc_t gv[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) gv[b] = em_gacc_zero();
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t wa = qw[w * 2];
            const uint32_t wb = qw[w * 2 + 1];
            uint32_t wh2[4];
            wh2[0] = em_f2_to_h2_u32((float)em_i8_at(wa, 0), (float)em_i8_at(wa, 1));
            wh2[1] = em_f2_to_h2_u32((float)em_i8_at(wa, 2), (float)em_i8_at(wa, 3));
            wh2[2] = em_f2_to_h2_u32((float)em_i8_at(wb, 0), (float)em_i8_at(wb, 1));
            wh2[3] = em_f2_to_h2_u32((float)em_i8_at(wb, 2), (float)em_i8_at(wb, 3));
            if (valid) {
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < cnt) {
                        const uint4 xw = x_u4[s_xbase[b] + xb + w];
                        em_gacc_t gb = gv[b];
                        gb = em_gacc_fdot2(wh2[0], xw.x, gb);
                        gb = em_gacc_fdot2(wh2[1], xw.y, gb);
                        gb = em_gacc_fdot2(wh2[2], xw.z, gb);
                        gb = em_gacc_fdot2(wh2[3], xw.w, gb);
                        gv[b] = gb;
                    }
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < cnt) acc[b] = fmaf(em_gacc_to_f32(gv[b]), sc_row, acc[b]);
        }
    }

    if (row < N) {
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        for (int b = 0; b < cnt; ++b) {
            const float sb = em_wave32_sum(acc[b]);
            if (lane == 0) {
                const uint32_t pr = s_pairs[b];
                const int tok  = (int)(pr >> 8);
                const int slot = (int)(pr & 0xFFu);
                y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = sb;
            }
        }
    }
}

// --- 4e. Single-Launch Zero-Sync GPU-Grouped BT=16 Tile Builder + LDS-Cached Wave32 MoE Prefill ---
__global__ void em_moe_build_tiles16_kernel(
    const int32_t  * __restrict__ ids,
    uint32_t       * __restrict__ sorted_pairs,
    uint2          * __restrict__ tiles,
    int32_t        * __restrict__ d_num_tiles,
    int n_tokens, int n_used, int n_experts, int64_t ids_nb1_i32)
{
    __shared__ int s_counts[256];
    __shared__ int s_offsets[256];
    __shared__ int s_tile_off[256];

    const int tid = threadIdx.x;
    const int P   = n_tokens * n_used;

    s_counts[tid] = 0;
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        const int tok  = p / n_used;
        const int slot = p - tok * n_used;
        const int e    = ids[(size_t)tok * ids_nb1_i32 + slot];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc_p = 0;
        int acc_t = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int c   = s_counts[e];
            s_offsets[e]  = acc_p;
            s_tile_off[e] = acc_t;
            acc_p += c;
            acc_t += (c + 15) >> 4;
            s_counts[e]   = s_offsets[e];
        }
        *d_num_tiles = acc_t;
    }
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        const int tok  = p / n_used;
        const int slot = p - tok * n_used;
        const int e    = ids[(size_t)tok * ids_nb1_i32 + slot];
        if (e >= 0 && e < n_experts) {
            const int dst_i = atomicAdd(&s_counts[e], 1);
            sorted_pairs[dst_i] = ((uint32_t)tok << 8) | (uint32_t)slot;
        }
    }
    __syncthreads();

    if (tid < n_experts) {
        const int start = s_offsets[tid];
        const int cnt   = s_counts[tid] - start;
        const int tbase = s_tile_off[tid];
        for (int j = 0; j < cnt; j += 16) {
            const int c = (cnt - j < 16) ? (cnt - j) : 16;
            tiles[tbase + (j >> 4)] = make_uint2(((uint32_t)tid << 5) | (uint32_t)c, (uint32_t)(start + j));
        }
    }
}

template <int K_CODEWORDS>
__global__ EM_LAUNCH_BOUNDS
void em_gemm16_lds_2d_moe_kernel(
    const uint32_t * __restrict__ lo_all,
    const uint16_t * __restrict__ hi1_all,
    const __half   * __restrict__ scales_all,
    const uint32_t * __restrict__ lut_h2_all,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2    * __restrict__ tiles,
    const int32_t  * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;

    const uint2 ti    = tiles[tile_id];
    const int e       = (int)(ti.x >> 5);
    const int cnt     = (int)(ti.x & 0x1Fu);
    const int pstart  = (int)ti.y;

    __shared__ uint32_t s_pairs[16];
    __shared__ size_t   s_xbase[16];
    __shared__ uint32_t s_x0[16][32];
    __shared__ uint32_t s_x1[16][32];
    __shared__ uint32_t s_x2[16][32];
    __shared__ uint32_t s_x3[16][32];

    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok  = (int)(pr >> 8);
        const int slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const uint32_t my_lut = lut_h2_all[(size_t)e * K_CODEWORDS + (lane & (K_CODEWORDS - 1))];

    const int row       = blockIdx.x * 8 + wave_id;
    const int stride_c  = K >> 5;
    const int stride_sc = K >> 7;
    const int n_iters   = (stride_c + 31) >> 5;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint2    * lo4_u2  = reinterpret_cast<const uint2 *>(lo_all) + exp_c_off;
    const uint32_t * lo2_u1  = lo_all + exp_c_off;
    const uint16_t * hi1_u16 = (hi1_all != nullptr) ? (hi1_all + exp_c_off) : nullptr;
    const __half   * sc_ptr  = scales_all + exp_sc_off;
    const uint4    * x_u4    = reinterpret_cast<const uint4 *>(x_h2_all);

    float acc[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) acc[b] = 0.0f;

    for (int it = 0; it < n_iters; ++it) {
        const int c = (it << 5) + lane;
        const bool valid = (c < stride_c);
        const int g  = c >> 2;

        uint2    lo4_row = make_uint2(0, 0);
        uint32_t lo2_row = 0u;
        uint32_t hi_row  = 0u;
        float    sc_row  = 0.0f;
        if (valid && row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            if constexpr (K_CODEWORDS == 8) {
                lo2_row = lo2_u1[idx_c];
                hi_row  = (uint32_t)hi1_u16[idx_c];
            } else {
                lo4_row = lo4_u2[idx_c];
                if constexpr (K_CODEWORDS == 32) {
                    hi_row = (uint32_t)hi1_u16[idx_c];
                }
            }
            sc_row = __half2float(sc_ptr[(size_t)row * stride_sc + g]);
        }

        em_gacc_t gv[16];
        #pragma unroll
        for (int b = 0; b < 16; ++b) gv[b] = em_gacc_zero();

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            for (int idx = tid; idx < cnt * 32; idx += 256) {
                const int lb = idx >> 5;
                const int ll = idx & 31;
                const int lc = (it << 5) + ll;
                const uint4 xv = (lc < stride_c) ? x_u4[s_xbase[lb] + (lc << 2) + w] : make_uint4(0, 0, 0, 0);
                s_x0[lb][ll] = xv.x;
                s_x1[lb][ll] = xv.y;
                s_x2[lb][ll] = xv.z;
                s_x3[lb][ll] = xv.w;
            }
            __syncthreads();

            uint32_t wh2[4];
            if constexpr (K_CODEWORDS == 8) {
                const int lo_shift_base = w * 8;
                const int hi_shift_base = w * 4;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t idx = ((lo2_row >> (lo_shift_base + p * 2)) & 0x3u) |
                                         (((hi_row >> (hi_shift_base + p)) & 0x1u) << 2);
                    wh2[p] = EM_SHFL(my_lut, idx, 32);
                }
            } else if constexpr (K_CODEWORDS == 16) {
                const int lo_shift_base = (w & 1) * 16;
                const uint32_t lo_w = (w < 2) ? lo4_row.x : lo4_row.y;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t idx = (lo_w >> (lo_shift_base + p * 4)) & 0xFu;
                    wh2[p] = EM_SHFL(my_lut, idx, 32);
                }
            } else {
                const int lo_shift_base = (w & 1) * 16;
                const int hi_shift_base = w * 4;
                const uint32_t lo_w = (w < 2) ? lo4_row.x : lo4_row.y;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t idx = ((lo_w >> (lo_shift_base + p * 4)) & 0xFu) |
                                         (((hi_row >> (hi_shift_base + p)) & 0x1u) << 4);
                    wh2[p] = EM_SHFL(my_lut, idx, 32);
                }
            }

            if (valid) {
                #pragma unroll
                for (int b = 0; b < 16; ++b) {
                    if (b < cnt) {
                        em_gacc_t gb = gv[b];
                        gb = em_gacc_fdot2(wh2[0], s_x0[b][lane], gb);
                        gb = em_gacc_fdot2(wh2[1], s_x1[b][lane], gb);
                        gb = em_gacc_fdot2(wh2[2], s_x2[b][lane], gb);
                        gb = em_gacc_fdot2(wh2[3], s_x3[b][lane], gb);
                        gv[b] = gb;
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            if (b < cnt) acc[b] = fmaf(em_gacc_to_f32(gv[b]), sc_row, acc[b]);
        }
    }

    if (row < N) {
        const int out_row = is_w13 ? ((row & 1) ? ((N >> 1) + (row >> 1)) : (row >> 1)) : row;
        for (int b = 0; b < cnt; ++b) {
            const float sb = em_wave32_sum(acc[b]);
            if (lane == 0) {
                const uint32_t pr = s_pairs[b];
                const int tok  = (int)(pr >> 8);
                const int slot = (int)(pr & 0xFFu);
                y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = sb;
            }
        }
    }
}

#ifndef GGML_USE_HIP
// --- 5. CUDA Tensor Core (WMMA 16x16x16 FP16->FP32) BT=16 MoE Prefill Kernels (sm_75+) ---

__global__ __launch_bounds__(256)
void em_gemm16_wmma_q3_g64_moe_kernel(
    const uint32_t * __restrict__ lo2_all,
    const uint32_t * __restrict__ hi1_all,
    const __half   * __restrict__ scales_all,
    const uint16_t * __restrict__ lut_all,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2    * __restrict__ tiles,
    const int32_t  * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const uint2 ti    = tiles[tile_id];
    const int e       = (int)(ti.x >> 5);
    const int cnt     = (int)(ti.x & 0x1Fu);
    const int pstart  = (int)ti.y;

    __shared__ uint32_t s_pairs[16];
    __shared__ size_t   s_xbase[16];
    alignas(32) __shared__ union {
        uint16_t w[128][40];
        float    c[8][256];
    } s_mem;
    alignas(32) __shared__ uint16_t s_X[16][40];

    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok  = (int)(pr >> 8);
        const int slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const uint32_t my_lut = (lane < 8) ? (uint32_t)lut_all[(size_t)e * 8 + lane] : 0u;

    const int warp_row_base = blockIdx.x * 128 + warp_id * 16;
    const int r_in_warp     = lane >> 1;
    const int half_sel      = lane & 1;
    const int row           = warp_row_base + r_in_warp;

    const int stride_c  = K >> 5;
    const int stride_sc = K >> 6;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint2    * lo2_u2 = reinterpret_cast<const uint2 *>(lo2_all) + exp_c_off;
    const uint32_t * hi1_u1 = hi1_all + exp_c_off;
    const __half   * sc_ptr = scales_all + exp_sc_off;
    const uint4    * x_u4   = reinterpret_cast<const uint4 *>(x_h2_all);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);

    for (int c = 0; c < stride_c; ++c) {
        if (tid < 64) {
            const int b = tid >> 2;
            const int v = tid & 3;
            const uint4 xw = (b < cnt) ? x_u4[s_xbase[b] + (c << 2) + v] : zero_u4;
            *reinterpret_cast<uint4 *>(&s_X[b][v << 3]) = xw;
        }

        uint32_t lo_w = 0u;
        uint32_t hi_w = 0u;
        __half2 sc_h2 = __float2half2_rn(0.0f);
        if (row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            const uint2 lo_row = lo2_u2[idx_c];
            lo_w = half_sel ? lo_row.y : lo_row.x;
            hi_w = hi1_u1[idx_c];
            sc_h2 = __half2half2(sc_ptr[(size_t)row * stride_sc + (c >> 1)]);
        }

        __half2 * w_dst = reinterpret_cast<__half2 *>(&s_mem.w[warp_id * 16 + r_in_warp][half_sel * 16]);
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            const int lo_shift_base = w * 16;
            const int hi_shift_base = (half_sel * 2 + w) * 8;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t i0 = ((lo_w >> (lo_shift_base + p * 4))     & 0x3u) | (((hi_w >> (hi_shift_base + p * 2))     & 0x1u) << 2);
                const uint32_t i1 = ((lo_w >> (lo_shift_base + p * 4 + 2)) & 0x3u) | (((hi_w >> (hi_shift_base + p * 2 + 1)) & 0x1u) << 2);
                const uint32_t wh2_u = em_pack_h16(EM_SHFL(my_lut, i0, 32), EM_SHFL(my_lut, i1, 32));
                __half2 wh2;
                memcpy(&wh2, &wh2_u, sizeof(wh2));
                w_dst[w * 4 + p] = __hmul2(wh2, sc_h2);
            }
        }

        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;

        const __half * w_ptr = reinterpret_cast<const __half *>(&s_mem.w[warp_id * 16][0]);
        const __half * x_ptr = reinterpret_cast<const __half *>(&s_X[0][0]);

        wmma::load_matrix_sync(a_frag, w_ptr, 40);
        wmma::load_matrix_sync(b_frag, x_ptr, 40);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        wmma::load_matrix_sync(a_frag, w_ptr + 16, 40);
        wmma::load_matrix_sync(b_frag, x_ptr + 16, 40);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(s_mem.c[warp_id], c_frag, 16, wmma::mem_row_major);
    __syncwarp();

    #pragma unroll
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int b = idx & 15;
        const int cur_row = warp_row_base + r;
        if (b < cnt && cur_row < N) {
            const int out_row = is_w13 ? ((cur_row & 1) ? ((N >> 1) + (cur_row >> 1)) : (cur_row >> 1)) : cur_row;
            const uint32_t pr = s_pairs[b];
            const int tok  = (int)(pr >> 8);
            const int slot = (int)(pr & 0xFFu);
            y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = s_mem.c[warp_id][idx];
        }
    }
#endif
}

__global__ __launch_bounds__(256)
void em_gemm16_wmma_2d_k32_g128_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const uint16_t * __restrict__ hi1_all,
    const __half   * __restrict__ scales_all,
    const uint32_t * __restrict__ lut_h2_all,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2    * __restrict__ tiles,
    const int32_t  * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const uint2 ti    = tiles[tile_id];
    const int e       = (int)(ti.x >> 5);
    const int cnt     = (int)(ti.x & 0x1Fu);
    const int pstart  = (int)ti.y;

    __shared__ uint32_t s_pairs[16];
    __shared__ size_t   s_xbase[16];
    alignas(32) __shared__ union {
        uint16_t w[128][40];
        float    c[8][256];
    } s_mem;
    alignas(32) __shared__ uint16_t s_X[16][40];

    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok  = (int)(pr >> 8);
        const int slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const uint32_t my_lut = lut_h2_all[(size_t)e * 32 + lane];

    const int warp_row_base = blockIdx.x * 128 + warp_id * 16;
    const int r_in_warp     = lane >> 1;
    const int half_sel      = lane & 1;
    const int row           = warp_row_base + r_in_warp;

    const int stride_c  = K >> 5;
    const int stride_sc = K >> 7;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint2    * lo4_u2  = reinterpret_cast<const uint2 *>(lo4_all) + exp_c_off;
    const uint16_t * hi1_u16 = hi1_all + exp_c_off;
    const __half   * sc_ptr  = scales_all + exp_sc_off;
    const uint4    * x_u4    = reinterpret_cast<const uint4 *>(x_h2_all);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);

    for (int c = 0; c < stride_c; ++c) {
        if (tid < 64) {
            const int b = tid >> 2;
            const int v = tid & 3;
            const uint4 xw = (b < cnt) ? x_u4[s_xbase[b] + (c << 2) + v] : zero_u4;
            *reinterpret_cast<uint4 *>(&s_X[b][v << 3]) = xw;
        }

        uint32_t lo_w = 0u;
        uint32_t hi_w = 0u;
        __half2 sc_h2 = __float2half2_rn(0.0f);
        if (row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            const uint2 lo_row = lo4_u2[idx_c];
            lo_w = half_sel ? lo_row.y : lo_row.x;
            hi_w = (uint32_t)hi1_u16[idx_c];
            sc_h2 = __half2half2(sc_ptr[(size_t)row * stride_sc + (c >> 2)]);
        }

        __half2 * w_dst = reinterpret_cast<__half2 *>(&s_mem.w[warp_id * 16 + r_in_warp][half_sel * 16]);
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            const int lo_shift_base = w * 16;
            const int hi_shift_base = (half_sel * 2 + w) * 4;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t idx = ((lo_w >> (lo_shift_base + p * 4)) & 0xFu) | (((hi_w >> (hi_shift_base + p)) & 0x1u) << 4);
                const uint32_t wh2_u = EM_SHFL(my_lut, idx, 32);
                __half2 wh2;
                memcpy(&wh2, &wh2_u, sizeof(wh2));
                w_dst[w * 4 + p] = __hmul2(wh2, sc_h2);
            }
        }

        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;

        const __half * w_ptr = reinterpret_cast<const __half *>(&s_mem.w[warp_id * 16][0]);
        const __half * x_ptr = reinterpret_cast<const __half *>(&s_X[0][0]);

        wmma::load_matrix_sync(a_frag, w_ptr, 40);
        wmma::load_matrix_sync(b_frag, x_ptr, 40);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        wmma::load_matrix_sync(a_frag, w_ptr + 16, 40);
        wmma::load_matrix_sync(b_frag, x_ptr + 16, 40);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(s_mem.c[warp_id], c_frag, 16, wmma::mem_row_major);
    __syncwarp();

    #pragma unroll
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int b = idx & 15;
        const int cur_row = warp_row_base + r;
        if (b < cnt && cur_row < N) {
            const int out_row = is_w13 ? ((cur_row & 1) ? ((N >> 1) + (cur_row >> 1)) : (cur_row >> 1)) : cur_row;
            const uint32_t pr = s_pairs[b];
            const int tok  = (int)(pr >> 8);
            const int slot = (int)(pr & 0xFFu);
            y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = s_mem.c[warp_id][idx];
        }
    }
#endif
}

__global__ __launch_bounds__(256, 2)
void em_gemm16_wmma_2d_k16_g128_moe_kernel(
    const uint32_t * __restrict__ lo4_all,
    const __half   * __restrict__ scales_all,
    const uint32_t * __restrict__ lut_h2_all,
    const uint32_t * __restrict__ sorted_pairs,
    const uint2    * __restrict__ tiles,
    const int32_t  * __restrict__ d_num_tiles,
    const uint32_t * __restrict__ x_h2_all,
    float          * __restrict__ y_all,
    int N, int K, int ne11, int is_w13, int64_t y_nb1_f32, int64_t y_nb2_f32)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    const int tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const uint2 ti    = tiles[tile_id];
    const int e       = (int)(ti.x >> 5);
    const int cnt     = (int)(ti.x & 0x1Fu);
    const int pstart  = (int)ti.y;

    __shared__ uint32_t s_pairs[16];
    __shared__ size_t   s_xbase[16];
    alignas(32) __shared__ union {
        uint16_t w[128][40];
        float    c[8][256];
    } s_mem;
    alignas(32) __shared__ uint16_t s_X[16][40];

    if (tid < cnt) {
        const uint32_t pr = sorted_pairs[pstart + tid];
        s_pairs[tid] = pr;
        const int tok  = (int)(pr >> 8);
        const int slot = (int)(pr & 0xFFu);
        s_xbase[tid] = ((size_t)tok * ne11 + ((ne11 == 1) ? 0 : slot)) * (size_t)(K >> 3);
    }
    __syncthreads();

    const uint32_t my_lut = lut_h2_all[(size_t)e * 16 + (lane & 15)];

    const int warp_row_base = blockIdx.x * 128 + warp_id * 16;
    const int r_in_warp     = lane >> 1;
    const int half_sel      = lane & 1;
    const int row           = warp_row_base + r_in_warp;

    const int stride_c  = K >> 5;
    const int stride_sc = K >> 7;

    const size_t exp_c_off  = (size_t)e * N * stride_c;
    const size_t exp_sc_off = (size_t)e * N * stride_sc;
    const uint2  * lo4_u2  = reinterpret_cast<const uint2 *>(lo4_all) + exp_c_off;
    const __half * sc_ptr  = scales_all + exp_sc_off;
    const uint4  * x_u4    = reinterpret_cast<const uint4 *>(x_h2_all);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);

    for (int c = 0; c < stride_c; ++c) {
        if (tid < 64) {
            const int b = tid >> 2;
            const int v = tid & 3;
            const uint4 xw = (b < cnt) ? x_u4[s_xbase[b] + (c << 2) + v] : zero_u4;
            *reinterpret_cast<uint4 *>(&s_X[b][v << 3]) = xw;
        }

        uint32_t lo_w = 0u;
        __half2 sc_h2 = __float2half2_rn(0.0f);
        if (row < N) {
            const size_t idx_c = (size_t)row * stride_c + c;
            const uint2 lo_row = lo4_u2[idx_c];
            lo_w = half_sel ? lo_row.y : lo_row.x;
            sc_h2 = __half2half2(sc_ptr[(size_t)row * stride_sc + (c >> 2)]);
        }

        __half2 * w_dst = reinterpret_cast<__half2 *>(&s_mem.w[warp_id * 16 + r_in_warp][half_sel * 16]);
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            const int lo_shift_base = w * 16;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t idx = (lo_w >> (lo_shift_base + p * 4)) & 0xFu;
                const uint32_t wh2_u = EM_SHFL(my_lut, idx, 32);
                __half2 wh2;
                memcpy(&wh2, &wh2_u, sizeof(wh2));
                w_dst[w * 4 + p] = __hmul2(wh2, sc_h2);
            }
        }

        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;

        const __half * w_ptr = reinterpret_cast<const __half *>(&s_mem.w[warp_id * 16][0]);
        const __half * x_ptr = reinterpret_cast<const __half *>(&s_X[0][0]);

        wmma::load_matrix_sync(a_frag, w_ptr, 40);
        wmma::load_matrix_sync(b_frag, x_ptr, 40);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        wmma::load_matrix_sync(a_frag, w_ptr + 16, 40);
        wmma::load_matrix_sync(b_frag, x_ptr + 16, 40);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(s_mem.c[warp_id], c_frag, 16, wmma::mem_row_major);
    __syncwarp();

    #pragma unroll
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int b = idx & 15;
        const int cur_row = warp_row_base + r;
        if (b < cnt && cur_row < N) {
            const int out_row = is_w13 ? ((cur_row & 1) ? ((N >> 1) + (cur_row >> 1)) : (cur_row >> 1)) : cur_row;
            const uint32_t pr = s_pairs[b];
            const int tok  = (int)(pr >> 8);
            const int slot = (int)(pr & 0xFFu);
            y_all[(size_t)tok * y_nb2_f32 + (size_t)slot * y_nb1_f32 + out_row] = s_mem.c[warp_id][idx];
        }
    }
#endif
}
#endif // !GGML_USE_HIP

// ============================================================================
// ggml-cuda Dispatch Hooks
// ============================================================================
// --- GPU-resident zero-sync LRU expert cache manager (100% HIP-Graph compatible!) ---
__global__ void em_lru_resolve_kernel(
    const int32_t * __restrict__ ids,
    const int32_t * __restrict__ remap,
    int32_t       * __restrict__ exp_to_slot,
    int32_t       * __restrict__ slot_to_exp,
    uint64_t      * __restrict__ slot_tick,
    uint64_t      * __restrict__ g_tick,
    int32_t       * __restrict__ out_slots,
    int32_t       * __restrict__ miss_exp,
    int32_t       * __restrict__ miss_slot,
    int32_t       * __restrict__ n_misses_out,
    uint64_t      * __restrict__ stats_hm,
    int n_used, int n_orig_experts, int n_experts, int cache_slots)
{
    if (threadIdx.x != 0) return;

    uint64_t pinned_mask[8] = {0, 0, 0, 0, 0, 0, 0, 0}; // supports up to 512 cache slots
    int32_t resolved[64];
    uint64_t tick = g_tick[0];
    uint64_t hits = 0, misses = 0;

    // Pass 1: remap & pin all hits so they cannot be evicted in this token
    for (int u = 0; u < n_used; ++u) {
        int e = ids[u];
        if (remap) {
            e = (e >= 0 && e < n_orig_experts) ? remap[e] : 0;
            if (e < 0 || e >= n_experts) e = 0;
        } else if (e < 0 || e >= n_experts) {
            e = 0;
        }
        resolved[u] = e;
        int slot = exp_to_slot[e];
        if (slot >= 0) {
            slot_tick[slot] = ++tick;
            if (slot < 512) pinned_mask[slot >> 6] |= (1ULL << (slot & 63));
            out_slots[u] = slot;
            hits++;
        } else {
            out_slots[u] = -1;
        }
    }

    // Pass 2: evict oldest non-pinned slot for each miss
    int nm = 0;
    for (int u = 0; u < n_used; ++u) {
        if (out_slots[u] >= 0) continue;
        int e = resolved[u];
        if (exp_to_slot[e] >= 0) {
            out_slots[u] = exp_to_slot[e];
            hits++;
            continue;
        }
        int victim = 0;
        uint64_t best_t = ~0ULL;
        for (int s = 0; s < cache_slots; ++s) {
            if (s < 512 && (pinned_mask[s >> 6] & (1ULL << (s & 63)))) continue;
            uint64_t st = slot_tick[s];
            if (st < best_t) {
                best_t = st;
                victim = s;
            }
        }
        int old_e = slot_to_exp[victim];
        if (old_e >= 0) exp_to_slot[old_e] = -1;
        slot_to_exp[victim] = e;
        exp_to_slot[e] = victim;
        slot_tick[victim] = ++tick;
        if (victim < 512) pinned_mask[victim >> 6] |= (1ULL << (victim & 63));
        out_slots[u] = victim;
        miss_exp[nm] = e;
        miss_slot[nm] = victim;
        nm++;
        misses++;
    }

    g_tick[0] = tick;
    n_misses_out[0] = nm;
    stats_hm[0] += hits;
    stats_hm[1] += misses;
}

__global__ void em_lru_fill_misses_kernel(
    uint8_t       * __restrict__ d_cache,
    const int32_t * __restrict__ miss_exp,
    const int32_t * __restrict__ miss_slot,
    const int32_t * __restrict__ n_misses_ptr,
    const uint8_t * h_src0, uint64_t d_off0, uint64_t eb0,
    const uint8_t * h_src1, uint64_t d_off1, uint64_t eb1,
    const uint8_t * h_src2, uint64_t d_off2, uint64_t eb2,
    const uint8_t * h_src3, uint64_t d_off3, uint64_t eb3,
    int n_planes)
{
    const int m = blockIdx.y;
    if (m >= n_misses_ptr[0]) return; // instant early-exit on cache hit!

    const uint64_t e    = (uint64_t)miss_exp[m];
    const uint64_t slot = (uint64_t)miss_slot[m];
    const uint64_t tid  = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    const uint8_t * h_srcs[4] = { h_src0, h_src1, h_src2, h_src3 };
    const uint64_t  d_offs[4] = { d_off0, d_off1, d_off2, d_off3 };
    const uint64_t  ebs[4]    = { eb0,    eb1,    eb2,    eb3    };

    for (int p = 0; p < n_planes; ++p) {
        const uint64_t n_u4 = ebs[p] >> 4;
        const uint4 * src = reinterpret_cast<const uint4 *>(h_srcs[p] + e * ebs[p]);
        uint4       * dst = reinterpret_cast<uint4 *>(d_cache + d_offs[p] + slot * ebs[p]);
        for (uint64_t i = tid; i < n_u4; i += stride) {
            dst[i] = src[i];
        }
    }
}

template <int SHIFT>
__global__ void em_lru_resolve_wave_kernel(
    const uint2   * __restrict__ all_tiles,
    const int32_t * __restrict__ total_tiles_ptr,
    int32_t       * __restrict__ exp_to_slot,
    int32_t       * __restrict__ slot_to_exp,
    uint64_t      * __restrict__ slot_tick,
    uint64_t      * __restrict__ g_tick,
    int32_t       * __restrict__ miss_exp,
    int32_t       * __restrict__ miss_slot,
    int32_t       * __restrict__ n_misses_out,
    uint2         * __restrict__ wave_tiles,
    int32_t       * __restrict__ wave_num_tiles_out,
    uint64_t      * __restrict__ stats_hm,
    int e_start, int e_end, int cache_slots)
{
    if (threadIdx.x != 0) return;

    constexpr uint32_t CNT_MASK = (1u << SHIFT) - 1u;
    const int total_tiles = total_tiles_ptr[0];

    // Identify unique active experts in [e_start, e_end) (at most cache_slots <= 512)
    uint64_t active_mask[4] = {0, 0, 0, 0}; // supports up to 256 experts in wave
    int32_t  active_exps[256];
    int n_active = 0;

    for (int i = 0; i < total_tiles; ++i) {
        const int e = (int)(all_tiles[i].x >> SHIFT);
        if (e >= e_start && e < e_end) {
            const int rel = e - e_start;
            if (rel >= 0 && rel < 256) {
                const uint64_t bit = 1ULL << (rel & 63);
                if ((active_mask[rel >> 6] & bit) == 0 && n_active < 256) {
                    active_mask[rel >> 6] |= bit;
                    active_exps[n_active++] = e;
                }
            }
        }
    }

    if (n_active == 0) {
        n_misses_out[0] = 0;
        wave_num_tiles_out[0] = 0;
        return;
    }

    uint64_t pinned_mask[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t tick = g_tick[0];
    uint64_t hits = 0, misses = 0;

    // Pass 1: pin all active experts in this wave that are already resident in VRAM
    for (int i = 0; i < n_active; ++i) {
        const int e = active_exps[i];
        const int slot = exp_to_slot[e];
        if (slot >= 0) {
            slot_tick[slot] = ++tick;
            if (slot < 512) pinned_mask[slot >> 6] |= (1ULL << (slot & 63));
            hits++;
        }
    }

    // Pass 2: evict oldest non-pinned slot for each missed active expert
    int nm = 0;
    for (int i = 0; i < n_active; ++i) {
        const int e = active_exps[i];
        if (exp_to_slot[e] >= 0) continue;

        int victim = 0;
        uint64_t best_t = ~0ULL;
        for (int s = 0; s < cache_slots; ++s) {
            if (s < 512 && (pinned_mask[s >> 6] & (1ULL << (s & 63)))) continue;
            uint64_t st = slot_tick[s];
            if (st < best_t) {
                best_t = st;
                victim = s;
            }
        }
        const int old_e = slot_to_exp[victim];
        if (old_e >= 0) exp_to_slot[old_e] = -1;
        slot_to_exp[victim] = e;
        exp_to_slot[e] = victim;
        slot_tick[victim] = ++tick;
        if (victim < 512) pinned_mask[victim >> 6] |= (1ULL << (victim & 63));
        miss_exp[nm] = e;
        miss_slot[nm] = victim;
        nm++;
        misses++;
    }

    // Pass 3: emit wave_tiles with expert ID rewritten to VRAM cache slot
    int wt = 0;
    for (int i = 0; i < total_tiles; ++i) {
        const uint2 ti = all_tiles[i];
        const int e = (int)(ti.x >> SHIFT);
        if (e >= e_start && e < e_end) {
            const uint32_t slot = (uint32_t)exp_to_slot[e];
            const uint32_t cnt  = ti.x & CNT_MASK;
            wave_tiles[wt++] = make_uint2((slot << SHIFT) | cnt, ti.y);
        }
    }

    g_tick[0] = tick;
    n_misses_out[0] = nm;
    wave_num_tiles_out[0] = wt;
    stats_hm[0] += hits;
    stats_hm[1] += misses;
}

bool ggml_cuda_emeans_has(const ggml_tensor * src0) {
    if (!src0) return false;
    if (ggml_is_emeans_type(src0->type)) return true;
    return emns_lookup(src0) != nullptr;
}

bool ggml_cuda_emeans_is_cached(const ggml_tensor * src0) {
    const EmTensor * em = emns_lookup(src0);
    return em != nullptr && em->cache != nullptr;
}

bool ggml_cuda_emeans_try_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const EmTensor * em = emns_lookup(src0);
    if (!em) return false;

    const uint32_t fmt = em->fmt;
    if (fmt != EM_FMT_EM1D_Q4_G64 && fmt != EM_FMT_EM1D_Q5_G64 &&
        fmt != EM_FMT_EM1D_Q6_G64 && fmt != EM_FMT_EM1D_Q8_G128) {
        return false;
    }
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);

    const int K = (int)src0->ne[0];
    const int N = (int)src0->ne[1];
    const int B = (int)(src1->ne[1] * src1->ne[2] * src1->ne[3]);
    const int64_t x_nb1_f32 = src1->nb[1] / sizeof(float);
    const int64_t y_nb1_f32 = dst->nb[1]  / sizeof(float);
    hipStream_t stream = ctx.stream();

    // Cast src1 (F32) -> contiguous FP16 scratch
    ggml_cuda_pool_alloc<__half> x_f16(ctx.pool(), (size_t)B * K);
    {
        dim3 block(256);
        dim3 grid((K + 255) / 256, B);
        em_f32_to_f16_rows_kernel<<<grid, block, 0, stream>>>(
            (const float *)src1->data, x_f16.get(), K, B, x_nb1_f32);
    }

    const uint32_t * lo4 = em->ptr<uint32_t>("lo4");
    const __half   * sc  = em->ptr<__half>("scales");
    const uint16_t * lut = em->ptr<uint16_t>("lut");

    if (fmt != EM_FMT_EM1D_Q4_G64) {
        // Q5 / Q6 / Q8 dense GEMV (batched over blockIdx.y) and tile-dequant prefill
        if (B <= 16) {
            dim3 block(256);
            dim3 grid((N + 7) / 8, B);
            const uint32_t * x_h2 = reinterpret_cast<const uint32_t *>(x_f16.get());
            if (fmt == EM_FMT_EM1D_Q5_G64) {
                em_gemv_q5_g64_kernel<<<grid, block, 0, stream>>>(
                    em->ptr<uint32_t>("lo4"), em->ptr<uint32_t>("hi1"), sc, lut,
                    x_h2, (float *)dst->data, N, K, y_nb1_f32);
            } else if (fmt == EM_FMT_EM1D_Q6_G64) {
                em_gemv_q6_g64_kernel<<<grid, block, 0, stream>>>(
                    em->ptr<uint32_t>("lo4"), em->ptr<uint32_t>("hi2"), sc, lut,
                    x_h2, (float *)dst->data, N, K, y_nb1_f32);
            } else {
                em_gemv_q8_g128_kernel<<<grid, block, 0, stream>>>(
                    em->ptr<int8_t>("q8"), sc,
                    x_h2, (float *)dst->data, N, K, y_nb1_f32);
            }
            return true;
        }

        // Fast prefill: chunked tile dequant to FP16 + rocBLAS/cuBLAS GEMM
        const int TILE_N = (N < 4096) ? N : 4096;
        ggml_cuda_pool_alloc<__half> w_f16(ctx.pool(), (size_t)TILE_N * K);
        cublasHandle_t handle = ctx.cublas_handle();
        CUBLAS_CHECK(cublasSetStream(handle, stream));
        const float alpha = 1.0f;
        const float beta  = 0.0f;

        for (int r0 = 0; r0 < N; r0 += TILE_N) {
            const int tn = (r0 + TILE_N <= N) ? TILE_N : (N - r0);
            if (fmt == EM_FMT_EM1D_Q5_G64) {
                const int total_u32 = tn * (K >> 3);
                em_dequant_q5_g64_f16_kernel<<<(total_u32 + 255) / 256, 256, 0, stream>>>(
                    em->ptr<uint32_t>("lo4"), em->ptr<uint32_t>("hi1"), sc, lut,
                    w_f16.get(), r0, tn, K);
            } else if (fmt == EM_FMT_EM1D_Q6_G64) {
                const int total_u32 = tn * (K >> 3);
                em_dequant_q6_g64_f16_kernel<<<(total_u32 + 255) / 256, 256, 0, stream>>>(
                    em->ptr<uint32_t>("lo4"), em->ptr<uint32_t>("hi2"), sc, lut,
                    w_f16.get(), r0, tn, K);
            } else {
                const int total_u32 = tn * (K >> 2);
                em_dequant_q8_g128_f16_kernel<<<(total_u32 + 255) / 256, 256, 0, stream>>>(
                    em->ptr<uint32_t>("q8"), sc, w_f16.get(), r0, tn, K);
            }

            CUBLAS_CHECK(cublasGemmEx(
                handle,
                CUBLAS_OP_T, CUBLAS_OP_N,
                tn, B, K,
                &alpha,
                w_f16.get(), CUDA_R_16F, K,
                x_f16.get(), CUDA_R_16F, K,
                &beta,
                (float *)dst->data + r0, CUDA_R_32F, (int)y_nb1_f32,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        return true;
    }

    if (B <= 3) {
        dim3 block(256);
        if (K == 64) {
            dim3 grid((N + 127) / 128, B);
            em_gemv_q4_g64_k64_kernel<<<grid, block, 0, stream>>>(
                lo4, sc, lut,
                reinterpret_cast<const uint32_t *>(x_f16.get()),
                (float *)dst->data,
                N, y_nb1_f32);
        } else if (N <= 128 && K >= 512) {
            dim3 grid(N, B);
            em_gemv_q4_g64_small_n_kernel<<<grid, block, 0, stream>>>(
                lo4, sc, lut,
                reinterpret_cast<const uint32_t *>(x_f16.get()),
                (float *)dst->data,
                N, K, y_nb1_f32);
        } else {
            // Direct Wave32 packed-LUT R=1 GEMV (0 spills, max RDNA2 occupancy)
            dim3 grid((N + 7) / 8, B);
            em_gemv_q4_g64_kernel<<<grid, block, 0, stream>>>(
                lo4, sc, lut,
                reinterpret_cast<const uint32_t *>(x_f16.get()),
                (float *)dst->data,
                N, K, y_nb1_f32);
        }
    } else if (B <= 16) {
        // Batched BT=4 Wave32 GEMM (4x fewer dense weight reads for speculative verification, 0 extra VRAM)
        dim3 block(256);
        dim3 grid((N + 7) / 8, (B + 3) / 4);
        em_gemm4_q4_g64_kernel<<<grid, block, 0, stream>>>(
            lo4, sc, lut,
            reinterpret_cast<const uint32_t *>(x_f16.get()),
            (float *)dst->data,
            N, K, B, y_nb1_f32);
    } else {
        // Fast prefill: chunked tile dequant to FP16 + rocBLAS GEMM (<= 18 MiB scratch)
        const int TILE_N = (N < 4096) ? N : 4096;
        ggml_cuda_pool_alloc<__half> w_f16(ctx.pool(), (size_t)TILE_N * K);
        cublasHandle_t handle = ctx.cublas_handle();
        CUBLAS_CHECK(cublasSetStream(handle, stream));
        const float alpha = 1.0f;
        const float beta  = 0.0f;

        for (int r0 = 0; r0 < N; r0 += TILE_N) {
            const int tn = (r0 + TILE_N <= N) ? TILE_N : (N - r0);
            const int total_u32 = tn * (K >> 3);
            em_dequant_q4_g64_f16_kernel<<<(total_u32 + 255) / 256, 256, 0, stream>>>(
                lo4, sc, lut, w_f16.get(), r0, tn, K);

            CUBLAS_CHECK(cublasGemmEx(
                handle,
                CUBLAS_OP_T, CUBLAS_OP_N,
                tn, B, K,
                &alpha,
                w_f16.get(), CUDA_R_16F, K,
                x_f16.get(), CUDA_R_16F, K,
                &beta,
                (float *)dst->data + r0, CUDA_R_32F, (int)y_nb1_f32,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }
    return true;
}

__global__ void em_remap_ids_kernel(
    const int32_t * __restrict__ ids_in,
    const int32_t * __restrict__ remap,
    int32_t * __restrict__ ids_out,
    int n_tokens, int n_used, int64_t ids_nb1_i32, int n_orig_experts, int n_eff_experts)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * n_used;
    if (idx >= total) return;
    const int tok = idx / n_used;
    const int s   = idx % n_used;
    int e = ids_in[(size_t)tok * ids_nb1_i32 + s];
    if (e < 0 || e >= n_orig_experts) e = 0;
    int r = remap[e];
    if (r < 0 || r >= n_eff_experts) r = 0;
    ids_out[idx] = r;
}

struct EmExpertProfiler {
    std::mutex mtx;
    bool initialized = false;
    std::string out_path;
    uint64_t total_calls = 0;
    struct Bucket {
        uint64_t tokens = 0;
        uint64_t counts[256] = {0};
        uint64_t top1[256] = {0};
        uint64_t rank_score[256] = {0};
    };
    std::unordered_map<std::string, Bucket> buckets;
    std::unordered_map<int, uint64_t> layer_calls;

    void flush_locked() {
        if (out_path.empty()) return;
        std::string tmp = out_path + ".tmp";
        FILE * fp = fopen(tmp.c_str(), "wb");
        if (!fp) return;
        fprintf(fp, "{\n  \"total_w13_calls\": %llu,\n  \"buckets\": {\n", (unsigned long long)total_calls);
        size_t bi = 0;
        for (const auto & kv : buckets) {
            const auto & b = kv.second;
            fprintf(fp, "    \"%s\": {\"tokens\": %llu, \"counts\": [", kv.first.c_str(), (unsigned long long)b.tokens);
            for (int e = 0; e < 128; ++e) fprintf(fp, "%s%llu", e ? "," : "", (unsigned long long)b.counts[e]);
            fprintf(fp, "], \"top1\": [");
            for (int e = 0; e < 128; ++e) fprintf(fp, "%s%llu", e ? "," : "", (unsigned long long)b.top1[e]);
            fprintf(fp, "], \"rank_score\": [");
            for (int e = 0; e < 128; ++e) fprintf(fp, "%s%llu", e ? "," : "", (unsigned long long)b.rank_score[e]);
            fprintf(fp, "]}%s\n", (++bi < buckets.size()) ? "," : "");
        }
        fprintf(fp, "  }\n}\n");
        fclose(fp);
        remove(out_path.c_str());
        rename(tmp.c_str(), out_path.c_str());
    }

    void record(const EmTensor * em, const int32_t * d_ids, int n_tokens, int n_used, int64_t ids_nb1_i32, hipStream_t stream) {
        if (!em || em->name.find("w13_weight") == std::string::npos) return;
        std::lock_guard<std::mutex> lock(mtx);
        if (!initialized) {
            initialized = true;
            const char * env = getenv("EMEANS_PROFILE_EXPERTS");
            if (env && env[0]) out_path = env;
        }
        if (out_path.empty()) return;
        // Parse layer number from model.llm.layers.<L>.mlp.experts.w13_weight
        int layer = -1;
        size_t pos = em->name.find("layers.");
        if (pos != std::string::npos) layer = atoi(em->name.c_str() + pos + 7);
        if (layer < 0 || layer > 63) return;
        uint64_t cidx = layer_calls[layer]++;
        int pass = (layer >= 6 && layer <= 17) ? (int)(cidx % 3) : 0;
        char key[64];
        snprintf(key, sizeof(key), "L%02d_p%d", layer, pass);

        const size_t total_elems = (size_t)(n_tokens - 1) * (size_t)ids_nb1_i32 + (size_t)n_used;
        std::vector<int32_t> h_ids(total_elems);
        hipStreamSynchronize(stream);
        hipMemcpy(h_ids.data(), d_ids, total_elems * sizeof(int32_t), hipMemcpyDeviceToHost);

        auto & b = buckets[key];
        b.tokens += (uint64_t)n_tokens;
        for (int t = 0; t < n_tokens; ++t) {
            const int32_t * row = h_ids.data() + (size_t)t * (size_t)ids_nb1_i32;
            for (int s = 0; s < n_used; ++s) {
                int e = row[s];
                if (e >= 0 && e < 256) {
                    b.counts[e]++;
                    if (s == 0) b.top1[e]++;
                    b.rank_score[e] += (uint64_t)(n_used - s);
                }
            }
        }
        total_calls++;
        if ((total_calls % 48) == 0) {
            flush_locked();
        }
    }
};

struct EmHessianProfiler {
    std::mutex mtx;
    bool initialized = false;
    std::string out_path;
    uint64_t total_calls = 0;
    struct Entry {
        uint64_t n = 0;
        std::vector<double> h_raw;
        std::vector<double> h_wht;
    };
    std::unordered_map<std::string, Entry> tensors;

    static void wht128_cpu(float * v) {
        for (int step = 1; step < 128; step <<= 1) {
            for (int i = 0; i < 128; i += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    float a = v[i + j];
                    float b = v[i + j + step];
                    v[i + j]        = a + b;
                    v[i + j + step] = a - b;
                }
            }
        }
        const float inv = 0.08838834764831845f;
        for (int i = 0; i < 128; ++i) v[i] *= inv;
    }

    void flush_locked() {
        if (out_path.empty() || tensors.empty()) return;
        std::string tmp = out_path + ".tmp";
        FILE * fp = fopen(tmp.c_str(), "wb");
        if (!fp) return;
        fprintf(fp, "{\n  \"total_calls\": %llu,\n  \"tensors\": {\n", (unsigned long long)total_calls);
        size_t ti = 0;
        for (const auto & kv : tensors) {
            const auto & e = kv.second;
            const double inv_n = (e.n > 0) ? (1.0 / (double)e.n) : 1.0;
            fprintf(fp, "    \"%s\": {\"n\": %llu, \"h_raw\": [", kv.first.c_str(), (unsigned long long)e.n);
            for (size_t k = 0; k < e.h_raw.size(); ++k) fprintf(fp, "%s%.6g", k ? "," : "", e.h_raw[k] * inv_n);
            fprintf(fp, "], \"h_wht\": [");
            for (size_t k = 0; k < e.h_wht.size(); ++k) fprintf(fp, "%s%.6g", k ? "," : "", e.h_wht[k] * inv_n);
            fprintf(fp, "]}%s\n", (++ti < tensors.size()) ? "," : "");
        }
        fprintf(fp, "  }\n}\n");
        fclose(fp);
        remove(out_path.c_str());
        rename(tmp.c_str(), out_path.c_str());
    }

    ~EmHessianProfiler() {
        std::lock_guard<std::mutex> lock(mtx);
        flush_locked();
    }

    void record(const EmTensor * em, const float * d_src, int K, int ne11, int n_tokens,
                int64_t x_nb1_f32, int64_t x_nb2_f32, hipStream_t stream) {
        if (!em || (K % 128) != 0) return;
        std::lock_guard<std::mutex> lock(mtx);
        if (!initialized) {
            initialized = true;
            const char * env = getenv("EMEANS_PROFILE_HESSIAN");
            if (env && env[0]) out_path = env;
        }
        if (out_path.empty()) return;

        const size_t total_elems = (size_t)(n_tokens - 1) * (size_t)x_nb2_f32 +
                                   (size_t)(ne11 - 1) * (size_t)x_nb1_f32 + (size_t)K;
        std::vector<float> h_x(total_elems);
        hipStreamSynchronize(stream);
        hipMemcpy(h_x.data(), d_src, total_elems * sizeof(float), hipMemcpyDeviceToHost);

        auto & ent = tensors[em->name];
        if (ent.h_raw.size() != (size_t)K) {
            ent.h_raw.assign((size_t)K, 0.0);
            ent.h_wht.assign((size_t)K, 0.0);
        }
        float buf[128];
        for (int t = 0; t < n_tokens; ++t) {
            for (int s = 0; s < ne11; ++s) {
                const float * row = h_x.data() + (size_t)t * (size_t)x_nb2_f32 + (size_t)s * (size_t)x_nb1_f32;
                for (int g = 0; g < K; g += 128) {
                    for (int j = 0; j < 128; ++j) {
                        float v = row[g + j];
                        ent.h_raw[g + j] += (double)v * (double)v;
                        buf[j] = v;
                    }
                    wht128_cpu(buf);
                    for (int j = 0; j < 128; ++j) {
                        ent.h_wht[g + j] += (double)buf[j] * (double)buf[j];
                    }
                }
                ent.n++;
            }
        }
        total_calls++;
        if ((total_calls % 96) == 0) {
            flush_locked();
        }
    }
};

static EmHessianProfiler & em_hessian_profiler() {
    static EmHessianProfiler p;
    return p;
}

static EmExpertProfiler & em_profiler() {
    static EmExpertProfiler p;
    return p;
}

bool ggml_cuda_emeans_try_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const EmTensor * em = emns_lookup(src0);
    if (!em) return false;

    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);

    const int K         = (int)src0->ne[0];
    const int N         = (int)src0->ne[1];
    const bool has_remap = (em->plane("remap") != nullptr);
    const int n_experts = has_remap ? (int)em->shape[0] : (int)src0->ne[2];
    const int n_orig_experts = (has_remap && em->n_orig_experts > 0) ? (int)em->n_orig_experts : (int)src0->ne[2];
    const int ne11      = (int)src1->ne[1];
    const int n_used    = (int)ids->ne[0];
    const int n_tokens  = (int)ids->ne[1];
    const int64_t x_nb1_f32   = src1->nb[1] / sizeof(float);
    const int64_t x_nb2_f32   = src1->nb[2] / sizeof(float);
    int64_t ids_nb1_i32       = ids->nb[1]  / sizeof(int32_t);
    const int64_t y_nb1_f32   = dst->nb[1]  / sizeof(float);
    const int64_t y_nb2_f32   = dst->nb[2]  / sizeof(float);
    hipStream_t stream = ctx.stream();

    // Optional live expert utilization & Hessian imatrix profiling (zero overhead when env unset)
    em_profiler().record(em, (const int32_t *)ids->data, n_tokens, n_used, ids_nb1_i32, stream);
    em_hessian_profiler().record(em, (const float *)src1->data, K, ne11, n_tokens, x_nb1_f32, x_nb2_f32, stream);

    // Dynamic zero-sync GPU-side LRU expert cache path (100% HIP-Graph compatible!)
    if (em->cache != nullptr) {
        EmExpertCache & c = *em->cache;
        GGML_ASSERT(n_used <= EmExpertCache::MAX_USED);

        // Pre-cast x to FP16 (with optional Hadamard) once for all n_tokens
        ggml_cuda_pool_alloc<__half> x_f16(ctx.pool(), (size_t)n_tokens * ne11 * K);
        if (em->hadamard && (K % 128 == 0)) {
            dim3 b_wht(128);
            dim3 g_wht(K / 128, ne11, n_tokens);
            em_f32_wht128_to_f16_moe_kernel<<<g_wht, b_wht, 0, stream>>>(
                (const float *)src1->data, x_f16.get(), K, ne11, n_tokens, x_nb1_f32, x_nb2_f32);
        } else {
            dim3 b_c(256);
            dim3 g_c((K + 255) / 256, ne11, n_tokens);
            em_f32_to_f16_moe_kernel<<<g_c, b_c, 0, stream>>>(
                (const float *)src1->data, x_f16.get(), K, ne11, n_tokens, x_nb1_f32, x_nb2_f32);
        }

        // Wave-batched zero-sync GPU-LRU prefill (each active expert copied at most ONCE per chunk!)
        if (n_tokens >= 4 && n_experts <= 256) {
            const int32_t * ids_ptr = (const int32_t *)ids->data;
            ggml_cuda_pool_alloc<int32_t> d_remapped_ids;
            if (has_remap) {
                d_remapped_ids.alloc(ctx.pool(), (size_t)n_tokens * n_used);
                const int total = n_tokens * n_used;
                em_remap_ids_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                    (const int32_t *)ids->data,
                    c.d_remap,
                    d_remapped_ids.get(),
                    n_tokens, n_used, ids_nb1_i32, n_orig_experts, n_experts);
                ids_ptr = d_remapped_ids.get();
                ids_nb1_i32 = n_used;
            }

            const bool is_2d = (em->fmt == EM_FMT_EM2D_K32_G128 || em->fmt == EM_FMT_EM2D_K16_G128 || em->fmt == EM_FMT_EM2D_K8_G128);
            const int P = n_tokens * n_used;
            const int max_tiles = is_2d ? ((P + 15) / 16 + n_experts) : ((P + 7) / 8 + n_experts);

            ggml_cuda_pool_alloc<uint32_t> d_sorted_pairs(ctx.pool(), (size_t)P);
            ggml_cuda_pool_alloc<uint2>    d_all_tiles(ctx.pool(), (size_t)max_tiles);
            ggml_cuda_pool_alloc<int32_t>  d_total_tiles(ctx.pool(), 1);
            ggml_cuda_pool_alloc<uint2>    d_wave_tiles(ctx.pool(), (size_t)max_tiles);
            ggml_cuda_pool_alloc<int32_t>  d_wave_num_tiles(ctx.pool(), 1);

            if (is_2d) {
                em_moe_build_tiles16_kernel<<<1, 256, 0, stream>>>(
                    ids_ptr, d_sorted_pairs.get(), d_all_tiles.get(), d_total_tiles.get(),
                    n_tokens, n_used, n_experts, ids_nb1_i32);
            } else {
                em_moe_build_tiles_kernel<<<1, 256, 0, stream>>>(
                    ids_ptr, d_sorted_pairs.get(), d_all_tiles.get(), d_total_tiles.get(),
                    n_tokens, n_used, n_experts, ids_nb1_i32);
            }

            const int wave_size = std::min(c.cache_slots, 256);
            const int fill_blocks = 32;
            dim3 block(256);

            for (int e_start = 0; e_start < n_experts; e_start += wave_size) {
                const int e_end = std::min(n_experts, e_start + wave_size);
                const int wave_exps = e_end - e_start;

                if (is_2d) {
                    em_lru_resolve_wave_kernel<5><<<1, 32, 0, stream>>>(
                        d_all_tiles.get(), d_total_tiles.get(),
                        c.d_exp_to_slot, c.d_slot_to_exp, c.d_slot_tick, c.d_tick,
                        c.d_miss_exp, c.d_miss_slot, c.d_n_misses,
                        d_wave_tiles.get(), d_wave_num_tiles.get(), c.d_stats,
                        e_start, e_end, c.cache_slots);
                } else {
                    em_lru_resolve_wave_kernel<4><<<1, 32, 0, stream>>>(
                        d_all_tiles.get(), d_total_tiles.get(),
                        c.d_exp_to_slot, c.d_slot_to_exp, c.d_slot_tick, c.d_tick,
                        c.d_miss_exp, c.d_miss_slot, c.d_n_misses,
                        d_wave_tiles.get(), d_wave_num_tiles.get(), c.d_stats,
                        e_start, e_end, c.cache_slots);
                }

                em_lru_fill_misses_kernel<<<dim3(fill_blocks, wave_exps), 256, 0, stream>>>(
                    c.d_cache,
                    c.d_miss_exp, c.d_miss_slot, c.d_n_misses,
                    c.h_plane_dptr[0], c.d_plane_off[0], c.exp_bytes[0],
                    c.h_plane_dptr[1], c.d_plane_off[1], c.exp_bytes[1],
                    c.h_plane_dptr[2], c.d_plane_off[2], c.exp_bytes[2],
                    c.h_plane_dptr[3], c.d_plane_off[3], c.exp_bytes[3],
                    c.n_planes);

                dim3 grid((N + 7) / 8, max_tiles);
                if (em->fmt == EM_FMT_EM2D_K32_G128) {
                    em_gemm16_lds_2d_moe_kernel<32><<<grid, block, 0, stream>>>(
                        (const uint32_t *)c.d_plane(0), (const uint16_t *)c.d_plane(1),
                        (const __half *)c.d_plane(2), (const uint32_t *)c.d_plane(3),
                        d_sorted_pairs.get(), d_wave_tiles.get(), d_wave_num_tiles.get(),
                        reinterpret_cast<const uint32_t *>(x_f16.get()), (float *)dst->data,
                        N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
                } else if (em->fmt == EM_FMT_EM2D_K16_G128) {
                    em_gemm16_lds_2d_moe_kernel<16><<<grid, block, 0, stream>>>(
                        (const uint32_t *)c.d_plane(0), nullptr,
                        (const __half *)c.d_plane(1), (const uint32_t *)c.d_plane(2),
                        d_sorted_pairs.get(), d_wave_tiles.get(), d_wave_num_tiles.get(),
                        reinterpret_cast<const uint32_t *>(x_f16.get()), (float *)dst->data,
                        N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
                } else if (em->fmt == EM_FMT_EM2D_K8_G128) {
                    em_gemm16_lds_2d_moe_kernel<8><<<grid, block, 0, stream>>>(
                        (const uint32_t *)c.d_plane(0), (const uint16_t *)c.d_plane(1),
                        (const __half *)c.d_plane(2), (const uint32_t *)c.d_plane(3),
                        d_sorted_pairs.get(), d_wave_tiles.get(), d_wave_num_tiles.get(),
                        reinterpret_cast<const uint32_t *>(x_f16.get()), (float *)dst->data,
                        N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
                } else if (em->fmt == EM_FMT_EM1D_Q3_G64) {
                    em_gemm8_q3_g64_moe_kernel<<<grid, block, 0, stream>>>(
                        (const uint32_t *)c.d_plane(0), (const uint32_t *)c.d_plane(1),
                        (const __half *)c.d_plane(2), (const uint16_t *)c.d_plane(3),
                        d_sorted_pairs.get(), d_wave_tiles.get(), d_wave_num_tiles.get(),
                        reinterpret_cast<const uint32_t *>(x_f16.get()), (float *)dst->data,
                        N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
                } else if (em->fmt == EM_FMT_EM1D_Q4_G64) {
                    em_gemm8_q4_g64_moe_kernel<<<grid, block, 0, stream>>>(
                        (const uint32_t *)c.d_plane(0),
                        (const __half *)c.d_plane(1), (const uint16_t *)c.d_plane(2),
                        d_sorted_pairs.get(), d_wave_tiles.get(), d_wave_num_tiles.get(),
                        reinterpret_cast<const uint32_t *>(x_f16.get()), (float *)dst->data,
                        N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
                } else if (em->fmt == EM_FMT_EM1D_Q5_G64) {
                    em_gemm8_q5_g64_moe_kernel<<<grid, block, 0, stream>>>(
                        (const uint32_t *)c.d_plane(0), (const uint32_t *)c.d_plane(1),
                        (const __half *)c.d_plane(2), (const uint16_t *)c.d_plane(3),
                        d_sorted_pairs.get(), d_wave_tiles.get(), d_wave_num_tiles.get(),
                        reinterpret_cast<const uint32_t *>(x_f16.get()), (float *)dst->data,
                        N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
                } else if (em->fmt == EM_FMT_EM1D_Q6_G64) {
                    em_gemm8_q6_g64_moe_kernel<<<grid, block, 0, stream>>>(
                        (const uint32_t *)c.d_plane(0), (const uint32_t *)c.d_plane(1),
                        (const __half *)c.d_plane(2), (const uint16_t *)c.d_plane(3),
                        d_sorted_pairs.get(), d_wave_tiles.get(), d_wave_num_tiles.get(),
                        reinterpret_cast<const uint32_t *>(x_f16.get()), (float *)dst->data,
                        N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
                } else if (em->fmt == EM_FMT_EM1D_Q8_G128) {
                    em_gemm8_q8_g128_moe_kernel<<<grid, block, 0, stream>>>(
                        (const int8_t *)c.d_plane(0), (const __half *)c.d_plane(1),
                        d_sorted_pairs.get(), d_wave_tiles.get(), d_wave_num_tiles.get(),
                        reinterpret_cast<const uint32_t *>(x_f16.get()), (float *)dst->data,
                        N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
                } else {
                    GGML_ABORT("[emeans] unsupported cached MoE format %u", em->fmt);
                }
            }
            return true;
        }

        const int fill_blocks = 64;
        for (int t = 0; t < n_tokens; ++t) {
            const int32_t * d_tok_ids = (const int32_t *)ids->data + (size_t)t * ids_nb1_i32;

            // 1. Resolve LRU hits/misses entirely on GPU (0 CPU sync!)
            em_lru_resolve_kernel<<<1, 32, 0, stream>>>(
                d_tok_ids, c.d_remap,
                c.d_exp_to_slot, c.d_slot_to_exp, c.d_slot_tick, c.d_tick,
                c.d_slot_ids, c.d_miss_exp, c.d_miss_slot, c.d_n_misses, c.d_stats,
                n_used, c.n_orig_experts, c.n_experts, c.cache_slots);

            // 2. Fill any missed experts directly from mapped pinned host RAM -> VRAM cache (early-exits if 0 misses!)
            em_lru_fill_misses_kernel<<<dim3(fill_blocks, n_used), 256, 0, stream>>>(
                c.d_cache,
                c.d_miss_exp, c.d_miss_slot, c.d_n_misses,
                c.h_plane_dptr[0], c.d_plane_off[0], c.exp_bytes[0],
                c.h_plane_dptr[1], c.d_plane_off[1], c.exp_bytes[1],
                c.h_plane_dptr[2], c.d_plane_off[2], c.exp_bytes[2],
                c.h_plane_dptr[3], c.d_plane_off[3], c.exp_bytes[3],
                c.n_planes);

            // 3. Run unchanged GPU GEMV kernel on VRAM cache slots
            dim3 block(256);
            dim3 grid((N + 7) / 8, n_used, 1);
            const void * x_tok = (const void *)(x_f16.get() + (size_t)t * ne11 * K);
            float * y_tok = (float *)dst->data + (size_t)t * y_nb2_f32;

            if (em->fmt == EM_FMT_EM1D_Q3_G64) {
                em_gemv_q3_g64_moe_kernel<false><<<grid, block, 0, stream>>>(
                    (const uint32_t *)c.d_plane(0), (const uint32_t *)c.d_plane(1),
                    (const __half *)c.d_plane(2), (const uint16_t *)c.d_plane(3),
                    c.d_slot_ids, nullptr, x_tok, y_tok,
                    N, K, ne11, em->is_w13 ? 1 : 0, c.cache_slots, c.cache_slots,
                    n_used, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
            } else if (em->fmt == EM_FMT_EM1D_Q4_G64) {
                em_gemv_q4_g64_moe_kernel<false><<<grid, block, 0, stream>>>(
                    (const uint32_t *)c.d_plane(0),
                    (const __half *)c.d_plane(1), (const uint16_t *)c.d_plane(2),
                    c.d_slot_ids, nullptr, x_tok, y_tok,
                    N, K, ne11, em->is_w13 ? 1 : 0, c.cache_slots, c.cache_slots,
                    n_used, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
            } else if (em->fmt == EM_FMT_EM1D_Q5_G64) {
                em_gemv_q5_g64_moe_kernel<false><<<grid, block, 0, stream>>>(
                    (const uint32_t *)c.d_plane(0), (const uint32_t *)c.d_plane(1),
                    (const __half *)c.d_plane(2), (const uint16_t *)c.d_plane(3),
                    c.d_slot_ids, nullptr, x_tok, y_tok,
                    N, K, ne11, em->is_w13 ? 1 : 0, c.cache_slots, c.cache_slots,
                    n_used, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
            } else if (em->fmt == EM_FMT_EM1D_Q6_G64) {
                em_gemv_q6_g64_moe_kernel<false><<<grid, block, 0, stream>>>(
                    (const uint32_t *)c.d_plane(0), (const uint32_t *)c.d_plane(1),
                    (const __half *)c.d_plane(2), (const uint16_t *)c.d_plane(3),
                    c.d_slot_ids, nullptr, x_tok, y_tok,
                    N, K, ne11, em->is_w13 ? 1 : 0, c.cache_slots, c.cache_slots,
                    n_used, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
            } else if (em->fmt == EM_FMT_EM1D_Q8_G128) {
                em_gemv_q8_g128_moe_kernel<false><<<grid, block, 0, stream>>>(
                    (const int8_t *)c.d_plane(0), (const __half *)c.d_plane(1),
                    c.d_slot_ids, nullptr, x_tok, y_tok,
                    N, K, ne11, em->is_w13 ? 1 : 0, c.cache_slots, c.cache_slots,
                    n_used, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
            } else if (em->fmt == EM_FMT_EM2D_K32_G128) {
                em_gemv_2d_k32_g128_moe_kernel<false><<<grid, block, 0, stream>>>(
                    (const uint32_t *)c.d_plane(0), (const uint16_t *)c.d_plane(1),
                    (const __half *)c.d_plane(2), (const uint32_t *)c.d_plane(3),
                    c.d_slot_ids, nullptr, x_tok, y_tok,
                    N, K, ne11, em->is_w13 ? 1 : 0, c.cache_slots, c.cache_slots,
                    n_used, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
            } else if (em->fmt == EM_FMT_EM2D_K16_G128) {
                em_gemv_2d_k16_g128_moe_kernel<false><<<grid, block, 0, stream>>>(
                    (const uint32_t *)c.d_plane(0),
                    (const __half *)c.d_plane(1), (const uint32_t *)c.d_plane(2),
                    c.d_slot_ids, nullptr, x_tok, y_tok,
                    N, K, ne11, em->is_w13 ? 1 : 0, c.cache_slots, c.cache_slots,
                    n_used, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
            } else if (em->fmt == EM_FMT_EM2D_K8_G128) {
                em_gemv_2d_k8_g128_moe_kernel<false><<<grid, block, 0, stream>>>(
                    (const uint32_t *)c.d_plane(0), (const uint16_t *)c.d_plane(1),
                    (const __half *)c.d_plane(2), (const uint32_t *)c.d_plane(3),
                    c.d_slot_ids, nullptr, x_tok, y_tok,
                    N, K, ne11, em->is_w13 ? 1 : 0, c.cache_slots, c.cache_slots,
                    n_used, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
            } else {
                GGML_ABORT("[emeans] unsupported cached MoE format %u", em->fmt);
            }
        }
        return true;
    }

    if (n_tokens < 4 || n_experts > 256) {
        // Direct Wave32 0-spill MoE GEMV: inline expert remap (0 remap launch) + pre-cast FP16 x
        const int32_t * remap_ptr = has_remap ? em->ptr<int32_t>("remap") : nullptr;
        ggml_cuda_pool_alloc<__half> x_f16(ctx.pool(), (size_t)n_tokens * ne11 * K);
        if (em->hadamard && (K % 128 == 0)) {
            dim3 b_wht(128);
            dim3 g_wht(K / 128, ne11, n_tokens);
            em_f32_wht128_to_f16_moe_kernel<<<g_wht, b_wht, 0, stream>>>(
                (const float *)src1->data, x_f16.get(), K, ne11, n_tokens, x_nb1_f32, x_nb2_f32);
        } else {
            dim3 b_c(256);
            dim3 g_c((K + 255) / 256, ne11, n_tokens);
            em_f32_to_f16_moe_kernel<<<g_c, b_c, 0, stream>>>(
                (const float *)src1->data, x_f16.get(), K, ne11, n_tokens, x_nb1_f32, x_nb2_f32);
        }

        dim3 block(256);
        dim3 grid((N + 7) / 8, n_used, n_tokens);
        const int32_t * raw_ids = (const int32_t *)ids->data;
        const void * x_ptr = (const void *)x_f16.get();

        if (em->fmt == EM_FMT_EM1D_Q3_G64) {
            em_gemv_q3_g64_moe_kernel<false><<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo2"), em->ptr<uint32_t>("hi1"),
                em->ptr<__half>("scales"), em->ptr<uint16_t>("lut"),
                raw_ids, remap_ptr, x_ptr, (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, n_orig_experts, n_experts,
                ids_nb1_i32, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
        } else if (em->fmt == EM_FMT_EM1D_Q4_G64) {
            em_gemv_q4_g64_moe_kernel<false><<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo4"),
                em->ptr<__half>("scales"), em->ptr<uint16_t>("lut"),
                raw_ids, remap_ptr, x_ptr, (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, n_orig_experts, n_experts,
                ids_nb1_i32, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
        } else if (em->fmt == EM_FMT_EM1D_Q5_G64) {
            em_gemv_q5_g64_moe_kernel<false><<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo4"), em->ptr<uint32_t>("hi1"),
                em->ptr<__half>("scales"), em->ptr<uint16_t>("lut"),
                raw_ids, remap_ptr, x_ptr, (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, n_orig_experts, n_experts,
                ids_nb1_i32, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
        } else if (em->fmt == EM_FMT_EM1D_Q6_G64) {
            em_gemv_q6_g64_moe_kernel<false><<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo4"), em->ptr<uint32_t>("hi2"),
                em->ptr<__half>("scales"), em->ptr<uint16_t>("lut"),
                raw_ids, remap_ptr, x_ptr, (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, n_orig_experts, n_experts,
                ids_nb1_i32, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
        } else if (em->fmt == EM_FMT_EM1D_Q8_G128) {
            em_gemv_q8_g128_moe_kernel<false><<<grid, block, 0, stream>>>(
                em->ptr<int8_t>("q8"), em->ptr<__half>("scales"),
                raw_ids, remap_ptr, x_ptr, (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, n_orig_experts, n_experts,
                ids_nb1_i32, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
        } else if (em->fmt == EM_FMT_EM2D_K32_G128) {
            em_gemv_2d_k32_g128_moe_kernel<false><<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo4"), em->ptr<uint16_t>("hi1"),
                em->ptr<__half>("scales"), em->ptr<uint32_t>("lut"),
                raw_ids, remap_ptr, x_ptr, (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, n_orig_experts, n_experts,
                ids_nb1_i32, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
        } else if (em->fmt == EM_FMT_EM2D_K16_G128) {
            em_gemv_2d_k16_g128_moe_kernel<false><<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo4"),
                em->ptr<__half>("scales"), em->ptr<uint32_t>("lut"),
                raw_ids, remap_ptr, x_ptr, (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, n_orig_experts, n_experts,
                ids_nb1_i32, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
        } else if (em->fmt == EM_FMT_EM2D_K8_G128) {
            em_gemv_2d_k8_g128_moe_kernel<false><<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo2"), em->ptr<uint16_t>("hi1"),
                em->ptr<__half>("scales"), em->ptr<uint32_t>("lut"),
                raw_ids, remap_ptr, x_ptr, (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, n_orig_experts, n_experts,
                ids_nb1_i32, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
        } else {
            GGML_ABORT("[emeans] unsupported MoE format %u", em->fmt);
        }
        return true;
    }

    const int32_t * ids_ptr = (const int32_t *)ids->data;
    ggml_cuda_pool_alloc<int32_t> d_remapped_ids(ctx.pool(), has_remap ? (size_t)n_tokens * n_used : 0);
    if (has_remap) {
        const int total = n_tokens * n_used;
        em_remap_ids_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            (const int32_t *)ids->data,
            em->ptr<int32_t>("remap"),
            d_remapped_ids.get(),
            n_tokens, n_used, ids_nb1_i32, n_orig_experts, n_experts);
        ids_ptr = d_remapped_ids.get();
        ids_nb1_i32 = n_used;
    }

    // Cast src1 (F32) -> contiguous FP16 once (with optional Group-128 Hadamard rotation)
    ggml_cuda_pool_alloc<__half> x_f16(ctx.pool(), (size_t)n_tokens * ne11 * K);
    if (em->hadamard && (K % 128 == 0)) {
        dim3 block(128);
        dim3 grid(K / 128, ne11, n_tokens);
        em_f32_wht128_to_f16_moe_kernel<<<grid, block, 0, stream>>>(
            (const float *)src1->data, x_f16.get(), K, ne11, n_tokens, x_nb1_f32, x_nb2_f32);
    } else {
        dim3 block(256);
        dim3 grid((K + 255) / 256, ne11, n_tokens);
        em_f32_to_f16_moe_kernel<<<grid, block, 0, stream>>>(
            (const float *)src1->data, x_f16.get(), K, ne11, n_tokens, x_nb1_f32, x_nb2_f32);
    }

    // Single-launch zero-sync GPU-grouped MoE kernel (prefill & speculative verification)
#ifndef GGML_USE_HIP
    // WMMA BT=16 kernel only implements EM1D_Q3 / EM2D_K32 / EM2D_K16
    if (n_tokens >= 16 && n_experts <= 256 &&
        (em->fmt == EM_FMT_EM1D_Q3_G64 || em->fmt == EM_FMT_EM2D_K32_G128 || em->fmt == EM_FMT_EM2D_K16_G128) &&
        ggml_cuda_info().devices[ctx.device].cc >= GGML_CUDA_CC_TURING) {
        const int P         = n_tokens * n_used;
        const int max_tiles = (P + 15) / 16 + n_experts;
        ggml_cuda_pool_alloc<uint32_t> d_sorted_pairs(ctx.pool(), (size_t)P);
        ggml_cuda_pool_alloc<uint2>    d_tiles(ctx.pool(), (size_t)max_tiles);
        ggml_cuda_pool_alloc<int32_t>  d_num_tiles(ctx.pool(), 1);

        em_moe_build_tiles16_kernel<<<1, 256, 0, stream>>>(
            ids_ptr,
            d_sorted_pairs.get(),
            d_tiles.get(),
            d_num_tiles.get(),
            n_tokens, n_used, n_experts, ids_nb1_i32);

        dim3 block(256);
        dim3 grid((N + 127) / 128, max_tiles);

        if (em->fmt == EM_FMT_EM1D_Q3_G64) {
            em_gemm16_wmma_q3_g64_moe_kernel<<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo2"),
                em->ptr<uint32_t>("hi1"),
                em->ptr<__half>("scales"),
                em->ptr<uint16_t>("lut"),
                d_sorted_pairs.get(),
                d_tiles.get(),
                d_num_tiles.get(),
                reinterpret_cast<const uint32_t *>(x_f16.get()),
                (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
        } else if (em->fmt == EM_FMT_EM2D_K32_G128) {
            em_gemm16_wmma_2d_k32_g128_moe_kernel<<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo4"),
                em->ptr<uint16_t>("hi1"),
                em->ptr<__half>("scales"),
                em->ptr<uint32_t>("lut"),
                d_sorted_pairs.get(),
                d_tiles.get(),
                d_num_tiles.get(),
                reinterpret_cast<const uint32_t *>(x_f16.get()),
                (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
        } else if (em->fmt == EM_FMT_EM2D_K16_G128) {
            em_gemm16_wmma_2d_k16_g128_moe_kernel<<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo4"),
                em->ptr<__half>("scales"),
                em->ptr<uint32_t>("lut"),
                d_sorted_pairs.get(),
                d_tiles.get(),
                d_num_tiles.get(),
                reinterpret_cast<const uint32_t *>(x_f16.get()),
                (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
        } else {
            GGML_ABORT("[emeans] unsupported MoE format %u", em->fmt);
        }
        return true;
    }
#endif

    // Single-launch zero-sync GPU-grouped BT=16 LDS-cached MoE prefill for 2D formats (HIP & non-WMMA CUDA)
    if (n_tokens >= 16 && n_experts <= 256 &&
        (em->fmt == EM_FMT_EM2D_K32_G128 || em->fmt == EM_FMT_EM2D_K16_G128 || em->fmt == EM_FMT_EM2D_K8_G128)) {
        const int P         = n_tokens * n_used;
        const int max_tiles = (P + 15) / 16 + n_experts;
        ggml_cuda_pool_alloc<uint32_t> d_sorted_pairs(ctx.pool(), (size_t)P);
        ggml_cuda_pool_alloc<uint2>    d_tiles(ctx.pool(), (size_t)max_tiles);
        ggml_cuda_pool_alloc<int32_t>  d_num_tiles(ctx.pool(), 1);

        em_moe_build_tiles16_kernel<<<1, 256, 0, stream>>>(
            ids_ptr,
            d_sorted_pairs.get(),
            d_tiles.get(),
            d_num_tiles.get(),
            n_tokens, n_used, n_experts, ids_nb1_i32);

        dim3 block(256);
        dim3 grid((N + 7) / 8, max_tiles);

        if (em->fmt == EM_FMT_EM2D_K32_G128) {
            em_gemm16_lds_2d_moe_kernel<32><<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo4"), em->ptr<uint16_t>("hi1"),
                em->ptr<__half>("scales"), em->ptr<uint32_t>("lut"),
                d_sorted_pairs.get(), d_tiles.get(), d_num_tiles.get(),
                reinterpret_cast<const uint32_t *>(x_f16.get()), (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
        } else if (em->fmt == EM_FMT_EM2D_K16_G128) {
            em_gemm16_lds_2d_moe_kernel<16><<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo4"), nullptr,
                em->ptr<__half>("scales"), em->ptr<uint32_t>("lut"),
                d_sorted_pairs.get(), d_tiles.get(), d_num_tiles.get(),
                reinterpret_cast<const uint32_t *>(x_f16.get()), (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
        } else {
            em_gemm16_lds_2d_moe_kernel<8><<<grid, block, 0, stream>>>(
                em->ptr<uint32_t>("lo2"), em->ptr<uint16_t>("hi1"),
                em->ptr<__half>("scales"), em->ptr<uint32_t>("lut"),
                d_sorted_pairs.get(), d_tiles.get(), d_num_tiles.get(),
                reinterpret_cast<const uint32_t *>(x_f16.get()), (float *)dst->data,
                N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
        }
        return true;
    }

    // Single-launch zero-sync GPU-grouped BT=8 MoE kernel (prefill & speculative verification)
    const int P         = n_tokens * n_used;
    const int max_tiles = (P + 7) / 8 + n_experts;
    ggml_cuda_pool_alloc<uint32_t> d_sorted_pairs(ctx.pool(), (size_t)P);
    ggml_cuda_pool_alloc<uint2>    d_tiles(ctx.pool(), (size_t)max_tiles);
    ggml_cuda_pool_alloc<int32_t>  d_num_tiles(ctx.pool(), 1);

    em_moe_build_tiles_kernel<<<1, 256, 0, stream>>>(
        ids_ptr,
        d_sorted_pairs.get(),
        d_tiles.get(),
        d_num_tiles.get(),
        n_tokens, n_used, n_experts, ids_nb1_i32);

    dim3 block(256);
    dim3 grid((N + 7) / 8, max_tiles);

    if (em->fmt == EM_FMT_EM1D_Q3_G64) {
        em_gemm8_q3_g64_moe_kernel<<<grid, block, 0, stream>>>(
            em->ptr<uint32_t>("lo2"),
            em->ptr<uint32_t>("hi1"),
            em->ptr<__half>("scales"),
            em->ptr<uint16_t>("lut"),
            d_sorted_pairs.get(),
            d_tiles.get(),
            d_num_tiles.get(),
            reinterpret_cast<const uint32_t *>(x_f16.get()),
            (float *)dst->data,
            N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
    } else if (em->fmt == EM_FMT_EM1D_Q4_G64) {
        em_gemm8_q4_g64_moe_kernel<<<grid, block, 0, stream>>>(
            em->ptr<uint32_t>("lo4"),
            em->ptr<__half>("scales"),
            em->ptr<uint16_t>("lut"),
            d_sorted_pairs.get(),
            d_tiles.get(),
            d_num_tiles.get(),
            reinterpret_cast<const uint32_t *>(x_f16.get()),
            (float *)dst->data,
            N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
    } else if (em->fmt == EM_FMT_EM1D_Q5_G64) {
        em_gemm8_q5_g64_moe_kernel<<<grid, block, 0, stream>>>(
            em->ptr<uint32_t>("lo4"),
            em->ptr<uint32_t>("hi1"),
            em->ptr<__half>("scales"),
            em->ptr<uint16_t>("lut"),
            d_sorted_pairs.get(),
            d_tiles.get(),
            d_num_tiles.get(),
            reinterpret_cast<const uint32_t *>(x_f16.get()),
            (float *)dst->data,
            N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
    } else if (em->fmt == EM_FMT_EM1D_Q6_G64) {
        em_gemm8_q6_g64_moe_kernel<<<grid, block, 0, stream>>>(
            em->ptr<uint32_t>("lo4"),
            em->ptr<uint32_t>("hi2"),
            em->ptr<__half>("scales"),
            em->ptr<uint16_t>("lut"),
            d_sorted_pairs.get(),
            d_tiles.get(),
            d_num_tiles.get(),
            reinterpret_cast<const uint32_t *>(x_f16.get()),
            (float *)dst->data,
            N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
    } else if (em->fmt == EM_FMT_EM1D_Q8_G128) {
        em_gemm8_q8_g128_moe_kernel<<<grid, block, 0, stream>>>(
            em->ptr<int8_t>("q8"),
            em->ptr<__half>("scales"),
            d_sorted_pairs.get(),
            d_tiles.get(),
            d_num_tiles.get(),
            reinterpret_cast<const uint32_t *>(x_f16.get()),
            (float *)dst->data,
            N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
    } else if (em->fmt == EM_FMT_EM2D_K32_G128) {
        em_gemm8_2d_k32_g128_moe_kernel<<<grid, block, 0, stream>>>(
            em->ptr<uint32_t>("lo4"),
            em->ptr<uint16_t>("hi1"),
            em->ptr<__half>("scales"),
            em->ptr<uint32_t>("lut"),
            d_sorted_pairs.get(),
            d_tiles.get(),
            d_num_tiles.get(),
            reinterpret_cast<const uint32_t *>(x_f16.get()),
            (float *)dst->data,
            N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
    } else if (em->fmt == EM_FMT_EM2D_K16_G128) {
        em_gemm8_2d_k16_g128_moe_kernel<<<grid, block, 0, stream>>>(
            em->ptr<uint32_t>("lo4"),
            em->ptr<__half>("scales"),
            em->ptr<uint32_t>("lut"),
            d_sorted_pairs.get(),
            d_tiles.get(),
            d_num_tiles.get(),
            reinterpret_cast<const uint32_t *>(x_f16.get()),
            (float *)dst->data,
            N, K, ne11, em->is_w13 ? 1 : 0, y_nb1_f32, y_nb2_f32);
    } else if (em->fmt == EM_FMT_EM2D_K8_G128) {
        dim3 g_k8((N + 7) / 8, n_used, n_tokens);
        em_gemv_2d_k8_g128_moe_kernel<false><<<g_k8, block, 0, stream>>>(
            em->ptr<uint32_t>("lo2"),
            em->ptr<uint16_t>("hi1"),
            em->ptr<__half>("scales"),
            em->ptr<uint32_t>("lut"),
            ids_ptr, nullptr,
            (const void *)x_f16.get(),
            (float *)dst->data,
            N, K, ne11, em->is_w13 ? 1 : 0, n_orig_experts, n_experts,
            ids_nb1_i32, x_nb1_f32, x_nb2_f32, y_nb1_f32, y_nb2_f32);
    } else {
        GGML_ABORT("[emeans] unsupported MoE format %u", em->fmt);
    }
    return true;
}

bool ggml_cuda_emeans_try_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const EmTensor * em = emns_lookup(src0);
    if (!em) return false;

    const ggml_tensor * src1 = dst->src[1];
    const uint32_t fmt = em->fmt;
    if (fmt != EM_FMT_EM1D_Q4_G64 && fmt != EM_FMT_EM1D_Q5_G64 &&
        fmt != EM_FMT_EM1D_Q6_G64 && fmt != EM_FMT_EM1D_Q8_G128) {
        return false;
    }
    GGML_ASSERT(src1->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);

    const int K        = (int)src0->ne[0];
    const int n_tokens = (int)ggml_nelements(src1);
    const int64_t dst_nb1_f32 = dst->nb[1] / sizeof(float);
    hipStream_t stream = ctx.stream();

    dim3 block(256);
    if (fmt == EM_FMT_EM1D_Q4_G64) {
        dim3 grid(((K >> 3) + 255) / 256, n_tokens);
        em_get_rows_q4_g64_kernel<<<grid, block, 0, stream>>>(
            em->ptr<uint32_t>("lo4"),
            em->ptr<__half>("scales"),
            em->ptr<uint16_t>("lut"),
            (const int32_t *)src1->data,
            (float *)dst->data,
            K, n_tokens, dst_nb1_f32);
    } else if (fmt == EM_FMT_EM1D_Q5_G64) {
        dim3 grid(((K >> 3) + 255) / 256, n_tokens);
        em_get_rows_q5_g64_kernel<<<grid, block, 0, stream>>>(
            em->ptr<uint32_t>("lo4"),
            em->ptr<uint32_t>("hi1"),
            em->ptr<__half>("scales"),
            em->ptr<uint16_t>("lut"),
            (const int32_t *)src1->data,
            (float *)dst->data,
            K, n_tokens, dst_nb1_f32);
    } else if (fmt == EM_FMT_EM1D_Q6_G64) {
        dim3 grid(((K >> 3) + 255) / 256, n_tokens);
        em_get_rows_q6_g64_kernel<<<grid, block, 0, stream>>>(
            em->ptr<uint32_t>("lo4"),
            em->ptr<uint32_t>("hi2"),
            em->ptr<__half>("scales"),
            em->ptr<uint16_t>("lut"),
            (const int32_t *)src1->data,
            (float *)dst->data,
            K, n_tokens, dst_nb1_f32);
    } else {
        dim3 grid(((K >> 2) + 255) / 256, n_tokens);
        em_get_rows_q8_g128_kernel<<<grid, block, 0, stream>>>(
            em->ptr<uint32_t>("q8"),
            em->ptr<__half>("scales"),
            (const int32_t *)src1->data,
            (float *)dst->data,
            K, n_tokens, dst_nb1_f32);
    }
    return true;
}

// ============================================================================
// Universal Zero-Copy GPU-LRU Expert Cache for Standard GGUF MoE Tensors
// (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ2_*, IQ3_*, IQ4_*, F16, BF16, etc.)
// ============================================================================

__global__ void std_lru_resolve_kernel(
    const int32_t * __restrict__ ids_in,
    int32_t       * __restrict__ exp_to_slot,
    int32_t       * __restrict__ slot_to_exp,
    uint64_t      * __restrict__ slot_tick,
    uint64_t      * __restrict__ g_tick,
    int32_t       * __restrict__ out_slots,
    int32_t       * __restrict__ miss_exp,
    int32_t       * __restrict__ miss_slot,
    int32_t       * __restrict__ n_misses_out,
    int k_top, int n_tokens, int ids_nb1_i32, int n_experts, int cache_slots)
{
    if (threadIdx.x != 0) return;

    const int n_ids = k_top * n_tokens;
    int32_t resolved[256];
    uint64_t pinned_mask[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t tick = g_tick[0];

    // Pass 1: sanitize IDs and pin all hits in this batch
    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < k_top; ++k) {
            const int idx = t * k_top + k;
            int e = ids_in[t * ids_nb1_i32 + k];
            if (e < 0 || e >= n_experts) e = 0;
            resolved[idx] = e;
            const int s = exp_to_slot[e];
            if (s >= 0) {
                slot_tick[s] = ++tick;
                if (s < 512) pinned_mask[s >> 6] |= (1ULL << (s & 63));
                out_slots[idx] = s;
            } else {
                out_slots[idx] = -1;
            }
        }
    }

    // Pass 2: evict oldest non-pinned slot for each miss
    int nm = 0;
    for (int idx = 0; idx < n_ids; ++idx) {
        if (out_slots[idx] >= 0) continue;
        const int e = resolved[idx];
        if (exp_to_slot[e] >= 0) {
            out_slots[idx] = exp_to_slot[e];
            continue;
        }
        int victim = 0;
        uint64_t best_t = ~0ULL;
        for (int s = 0; s < cache_slots; ++s) {
            if (s < 512 && (pinned_mask[s >> 6] & (1ULL << (s & 63)))) continue;
            const uint64_t st = slot_tick[s];
            if (st < best_t) {
                best_t = st;
                victim = s;
            }
        }
        const int old_e = slot_to_exp[victim];
        if (old_e >= 0) exp_to_slot[old_e] = -1;
        slot_to_exp[victim] = e;
        exp_to_slot[e] = victim;
        slot_tick[victim] = ++tick;
        if (victim < 512) pinned_mask[victim >> 6] |= (1ULL << (victim & 63));
        out_slots[idx] = victim;
        miss_exp[nm] = e;
        miss_slot[nm] = victim;
        nm++;
    }

    g_tick[0] = tick;
    n_misses_out[0] = nm;
}

__global__ void std_lru_fill_misses_kernel(
    uint8_t       * __restrict__ d_cache,
    const uint8_t * __restrict__ h_src,
    const int32_t * __restrict__ miss_exp,
    const int32_t * __restrict__ miss_slot,
    const int32_t * __restrict__ n_misses_ptr,
    uint64_t expert_bytes)
{
    const int m = blockIdx.y;
    if (m >= n_misses_ptr[0]) return;

    const uint64_t e      = (uint64_t)miss_exp[m];
    const uint64_t slot   = (uint64_t)miss_slot[m];
    const uint64_t tid    = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    const uint8_t * src_b = h_src   + e    * expert_bytes;
    uint8_t       * dst_b = d_cache + slot * expert_bytes;

    if ((((uintptr_t)src_b | (uintptr_t)dst_b) & 15ULL) == 0ULL) {
        const uint64_t n_u4 = expert_bytes >> 4;
        const uint4 * src4 = reinterpret_cast<const uint4 *>(src_b);
        uint4       * dst4 = reinterpret_cast<uint4 *>(dst_b);
        for (uint64_t i = tid; i < n_u4; i += stride) {
            dst4[i] = src4[i];
        }
        const uint64_t tail_off = n_u4 << 4;
        if (tid < (expert_bytes - tail_off)) {
            dst_b[tail_off + tid] = src_b[tail_off + tid];
        }
    } else {
        for (uint64_t i = tid; i < expert_bytes; i += stride) {
            dst_b[i] = src_b[i];
        }
    }
}

struct StdMoeCacheEntry {
    uint8_t  * h_dptr         = nullptr;
    uint8_t  * d_cache        = nullptr;
    int32_t  * d_exp_to_slot  = nullptr;
    int32_t  * d_slot_to_exp  = nullptr;
    uint64_t * d_slot_tick    = nullptr;
    uint64_t * d_g_tick       = nullptr;
    int32_t  * d_out_slots    = nullptr;
    int32_t  * d_miss_exp     = nullptr;
    int32_t  * d_miss_slot    = nullptr;
    int32_t  * d_n_misses     = nullptr;
    int        n_experts      = 0;
    int        cache_slots    = 0;
    uint64_t   expert_bytes   = 0;
    bool       failed         = false;
};

static std::mutex g_std_moe_mu;
static std::unordered_map<const void *, StdMoeCacheEntry> g_std_moe_caches;

bool ggml_cuda_std_moe_lru_prepare(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * ids,
    ggml_tensor * src0_out,
    ggml_tensor * ids_out)
{
    if (!src0 || !ids || !src0->data || !src0->buffer) return false;
    if (ggml_is_emeans_type(src0->type)) return false;
    if (src0->ne[2] < 16) return false;
    if (!ggml_backend_buft_is_host(ggml_backend_buffer_get_type(src0->buffer))) return false;

    const char * resolved = getenv("EMEANS_EXPERT_CACHE_RATIO_RESOLVED");
    const char * env = (resolved && resolved[0]) ? resolved : getenv("EMEANS_EXPERT_CACHE_RATIO");
    if (!env || !env[0]) return false;
    double ratio = atof(env);
    if (!(ratio > 0.0 && ratio < 1.0)) return false;
    if (ratio < 0.10) ratio = 0.10;
    if (ratio > 0.95) ratio = 0.95;

    StdMoeCacheEntry * entry = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_std_moe_mu);
        auto it = g_std_moe_caches.find(src0->data);
        if (it == g_std_moe_caches.end()) {
            StdMoeCacheEntry e;
            e.n_experts    = (int)src0->ne[2];
            e.expert_bytes = (uint64_t)src0->nb[2];
            const size_t total_nb = ggml_nbytes(src0);
            if (e.expert_bytes == 0 || e.expert_bytes * (uint64_t)e.n_experts > total_nb) {
                e.failed = true;
            } else {
                void * mapped = nullptr;
                if (hipHostGetDevicePointer(&mapped, src0->data, 0) != hipSuccess || !mapped) {
                    (void)hipGetLastError();
                    e.failed = true;
                } else {
                    e.h_dptr = reinterpret_cast<uint8_t *>(mapped);
                    int slots = (int)std::lround(e.n_experts * ratio);
                    int min_slots = std::min(e.n_experts, std::max(16, (int)ids->ne[0]));
                    if (slots < min_slots) slots = min_slots;
                    if (slots > e.n_experts) slots = e.n_experts;
                    if (slots > 512) slots = 512;
                    e.cache_slots = slots;

                    const uint64_t cache_bytes = (uint64_t)slots * e.expert_bytes;
                    bool ok = true;
                    if (hipMalloc(&e.d_cache,       cache_bytes) != hipSuccess) ok = false;
                    if (ok && hipMalloc(&e.d_exp_to_slot, e.n_experts * sizeof(int32_t)) != hipSuccess) ok = false;
                    if (ok && hipMalloc(&e.d_slot_to_exp, slots * sizeof(int32_t)) != hipSuccess) ok = false;
                    if (ok && hipMalloc(&e.d_slot_tick,   slots * sizeof(uint64_t)) != hipSuccess) ok = false;
                    if (ok && hipMalloc(&e.d_g_tick,      sizeof(uint64_t)) != hipSuccess) ok = false;
                    if (ok && hipMalloc(&e.d_out_slots,   256 * sizeof(int32_t)) != hipSuccess) ok = false;
                    if (ok && hipMalloc(&e.d_miss_exp,    256 * sizeof(int32_t)) != hipSuccess) ok = false;
                    if (ok && hipMalloc(&e.d_miss_slot,   256 * sizeof(int32_t)) != hipSuccess) ok = false;
                    if (ok && hipMalloc(&e.d_n_misses,    sizeof(int32_t)) != hipSuccess) ok = false;

                    if (!ok) {
                        (void)hipGetLastError();
                        if (e.d_cache)       hipFree(e.d_cache);
                        if (e.d_exp_to_slot) hipFree(e.d_exp_to_slot);
                        if (e.d_slot_to_exp) hipFree(e.d_slot_to_exp);
                        if (e.d_slot_tick)   hipFree(e.d_slot_tick);
                        if (e.d_g_tick)      hipFree(e.d_g_tick);
                        if (e.d_out_slots)   hipFree(e.d_out_slots);
                        if (e.d_miss_exp)    hipFree(e.d_miss_exp);
                        if (e.d_miss_slot)   hipFree(e.d_miss_slot);
                        if (e.d_n_misses)    hipFree(e.d_n_misses);
                        e = StdMoeCacheEntry{};
                        e.failed = true;
                    } else {
                        std::vector<int32_t> neg_e(e.n_experts, -1);
                        std::vector<int32_t> neg_s(slots, -1);
                        hipMemcpy(e.d_exp_to_slot, neg_e.data(), neg_e.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                        hipMemcpy(e.d_slot_to_exp, neg_s.data(), neg_s.size() * sizeof(int32_t), hipMemcpyHostToDevice);
                        hipMemset(e.d_slot_tick, 0, slots * sizeof(uint64_t));
                        hipMemset(e.d_g_tick,    0, sizeof(uint64_t));
                        if (g_std_moe_caches.empty()) {
                            fprintf(stderr, "[std-moe-cache] zero-copy GPU-LRU active: ratio=%.3f, slots=%d/%d (%.1f MiB/tensor)\n",
                                ratio, slots, e.n_experts, (double)cache_bytes / (1024.0 * 1024.0));
                        }
                    }
                }
            }
            it = g_std_moe_caches.emplace(src0->data, e).first;
        }
        entry = &it->second;
    }

    if (!entry || entry->failed) return false;

    const int k_top    = (int)ids->ne[0];
    const int n_tokens = (int)ids->ne[1];
    const int n_ids    = k_top * n_tokens;

    // Decode / small batch: zero-sync GPU-LRU cache in VRAM (100% HIP/CUDA-Graph compatible)
    if (n_tokens <= 4 && n_ids <= 256 && n_ids <= entry->cache_slots && ids->nb[0] == sizeof(int32_t)) {
        const int ids_nb1_i32 = (int)(ids->nb[1] / sizeof(int32_t));
        hipStream_t stream = ctx.stream();
        std_lru_resolve_kernel<<<1, 1, 0, stream>>>(
            (const int32_t *)ids->data,
            entry->d_exp_to_slot,
            entry->d_slot_to_exp,
            entry->d_slot_tick,
            entry->d_g_tick,
            entry->d_out_slots,
            entry->d_miss_exp,
            entry->d_miss_slot,
            entry->d_n_misses,
            k_top, n_tokens, ids_nb1_i32, entry->n_experts, entry->cache_slots);

        std_lru_fill_misses_kernel<<<dim3(64, n_ids), 256, 0, stream>>>(
            entry->d_cache,
            entry->h_dptr,
            entry->d_miss_exp,
            entry->d_miss_slot,
            entry->d_n_misses,
            entry->expert_bytes);

        *src0_out = *src0;
        src0_out->data  = entry->d_cache;
        src0_out->ne[2] = entry->cache_slots;

        *ids_out = *ids;
        ids_out->data  = entry->d_out_slots;
        ids_out->nb[0] = sizeof(int32_t);
        ids_out->nb[1] = (size_t)k_top * sizeof(int32_t);
        return true;
    }

    // Large prefill: direct zero-copy GPU-mapped pointer for native batched MMQ over PCIe
    *src0_out = *src0;
    src0_out->data = entry->h_dptr;
    *ids_out = *ids;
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
bool ggml_cuda_std_moe_lru_prepare(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, ggml_tensor *) { return false; }

#endif
