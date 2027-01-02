#include "emeans.cuh"
#include "emeans-codec.cuh"
#include "emeans-lru.cuh"
#include "emeans-gemm.cuh"
#include "emeans-prefill.cuh"
#include "emeans-invariants.h"
#include "emeans_default_qwen4_profile.h"
#include "ggml-cuda.h"

#if defined(GGML_USE_HIP) || defined(__CUDACC__) || defined(GGML_USE_CUDA)

static inline int em_gemm_2d_min_tok() {
    static const int val = []() {
        const char * e = getenv("EMEANS_GEMM_2D_MIN_TOK");
        return (!e || !e[0]) ? 128 : atoi(e);
    }();
    return val;
}

static inline int em_gemv_max_tok() {
    static const int val = []() {
        const char * e = getenv("EMEANS_GEMV_MAX_TOK");
        return (!e || !e[0]) ? 1 : atoi(e);
    }();
    return val;
}

// ============================================================================
// 1. Profiler, Lean Native Registry & Public Dispatch Hooks
// ============================================================================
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

bool ggml_cuda_emeans_disable_graph() {
    return em_perf_prof().enabled;
}

struct EmnsState {
    std::unordered_map<const void *, std::unique_ptr<EmTensor>> native_tensors;
    std::unordered_map<const void *, const EmTensor *> native_ptr_map;
    std::unordered_map<int, EmLayerTriple> layer_triples;

    // .emns (EMNS0001) metadata-stub VRAM loader state
    std::mutex emns_mtx;
    bool emns_loaded = false;
    std::string emns_loaded_path;
    uint8_t * emns_d_blob = nullptr;
    uint64_t emns_data_bytes = 0;
    std::unordered_map<std::string, EmTensor> emns_tensors;
    static constexpr size_t STUB_STRIDE = 64;
    static constexpr size_t MAX_STUBS   = 2048;
    ggml_backend_buffer_t stub_buf = nullptr;
    uint8_t * stub_base = nullptr;
    size_t stub_used = 0;
};
static EmnsState & emns_state() { static EmnsState s; return s; }

#include "emeans-emns.cuh"

extern "C" {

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
        return std::max(0.05, std::min(0.95, v));
    }();

    if (cache_ratio > 0.0 && ne2 >= 16 && ne2 <= 512) {
        const int c_slots = std::max(16, std::min(512, (int)((double)ne2 * cache_ratio + 0.5)));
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

                hipError_t e = hipSuccess;
                if (!zc_host) {
                    e = hipHostMalloc((void **)&c->h_backing, (size_t)h_total, hipHostMallocMapped);
                    if (e == hipSuccess) e = hipHostGetDevicePointer((void **)&c->d_host_backing, c->h_backing, 0);
                }
                const int miss_cap = std::max(EmExpertCache::MAX_USED, c_slots);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_cache,       (size_t)d_total);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_exp_to_slot, (size_t)ne2 * 4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_slot_to_exp, (size_t)c_slots * 4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_slot_tick,   (size_t)c_slots * 8);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_tick,        8);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_slot_ids,    EmExpertCache::MAX_USED * 4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_miss_exp,    (size_t)miss_cap * 4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_miss_slot,   (size_t)miss_cap * 4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_n_misses,    4);
                if (e == hipSuccess) e = hipMalloc((void **)&c->d_stats,       16);
                if (e == hipSuccess && !zc_host && remap_ptr) e = hipMalloc((void **)&c->d_remap_buf, (size_t)n_orig_experts * 4);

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
                        }
                    });

                    auto it_p = prof_by_layer.find(em->blk_id);
                    const bool builtin_match = !prof_from_builtin || (n_orig_experts == EMEANS_DEFAULT_QWEN4_PROFILE_EXPERTS);
                    if (prof_from_builtin && builtin_match) {
                        static std::once_flag builtin_log_once;
                        std::call_once(builtin_log_once, []() {
                            fprintf(stderr, "[emeans] using built-in Qwen4 expert profile (%d layers; override via EMEANS_EXPERT_PROFILE)\n",
                                    EMEANS_DEFAULT_QWEN4_PROFILE_LAYERS);
                        });
                    }
                    const std::vector<int> * prof_ptr = (builtin_match && it_p != prof_by_layer.end() && !it_p->second.empty()) ? &it_p->second : nullptr;
                    auto init_exps = em_build_init_exps(prof_ptr, reinterpret_cast<const int32_t *>(remap_ptr),
                                                        (int)n_orig_experts, (int)ne2, c_slots);

                    int n_pinned = 0;
                    {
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
                    if (zc_host) {
                        c->d_remap = reinterpret_cast<const int32_t *>(d_mr);
                    } else if (remap_ptr && c->d_remap_buf) {
                        (void)hipMemcpy(c->d_remap_buf, remap_ptr, (size_t)n_orig_experts * 4, hipMemcpyHostToDevice);
                        c->d_remap = c->d_remap_buf;
                    } else {
                        c->d_remap = nullptr;
                    }
                    c->h_remap = reinterpret_cast<const int32_t *>(remap_ptr);

                    // Initialize slot tables: VRAM slots >= 0; all remaining experts are GPU Direct-Cold (-1)
                    std::vector<int32_t> h_e2s((size_t)ne2, -1);
                    std::vector<int32_t> h_s2e((size_t)c_slots, -1);
                    std::vector<uint64_t> h_stk((size_t)c_slots, 0);
                    uint64_t tick = 0;
                    for (int s = 0; s < c_slots; ++s) {
                        int e_id = init_exps[(size_t)s];
                        h_e2s[(size_t)e_id] = s;
                        h_s2e[(size_t)s]    = e_id;
                        h_stk[(size_t)s]    = ++tick;
                    }

                    uint64_t z2[2] = {0, 0};
                    (void)hipMemcpy(c->d_exp_to_slot, h_e2s.data(), h_e2s.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(c->d_slot_to_exp, h_s2e.data(), h_s2e.size() * 4, hipMemcpyHostToDevice);
                    (void)hipMemcpy(c->d_slot_tick,   h_stk.data(), h_stk.size() * 8, hipMemcpyHostToDevice);
                    (void)hipMemcpy(c->d_tick,        &tick,        8,                hipMemcpyHostToDevice);
                    (void)hipMemcpy(c->d_stats,       z2,           16,               hipMemcpyHostToDevice);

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
    EmTensor * raw = em.get();
    st.native_tensors[data_ptr] = std::move(em);
    st.native_ptr_map[data_ptr] = raw;

    // Link sibling up/gate/down MoE tensors for SMART triple (3-matrix) or SMART pair (2-matrix up+down) decode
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
                          (cu.n_orig_experts == cg.n_orig_experts && cu.n_orig_experts == cd.n_orig_experts);
        } else if (tr.up && !tr.gate && tr.down && tr.up->cache && tr.down->cache) {
            const auto & cu = *tr.up->cache, & cd = *tr.down->cache;
            tr.smart_ok = (cu.n_experts == cd.n_experts) &&
                          (cu.cache_slots == cd.cache_slots) &&
                          (cu.n_pinned == cd.n_pinned) &&
                          (cu.n_orig_experts == cd.n_orig_experts);
        } else {
            tr.smart_ok = false;
        }
    }
    return true;
}


} // extern "C"

static inline const EmTensor * emns_lookup(const ggml_tensor * src0) {
    if (!src0 || !src0->data) return nullptr;
    auto & st = emns_state();
    auto it = st.native_ptr_map.find(src0->data);
    return (it == st.native_ptr_map.end()) ? nullptr : it->second;
}

// ============================================================================
// 2. Public ggml-cuda Dispatch Hooks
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
    if (em->hadamard && (K % 128 == 0)) {
        em_f32_wht128_to_f16_moe_kernel<<<dim3(K / 128, 1, B), 128, 0, stream>>>(
            (const float *)src1->data, x_f16.get(), K, 1, B, x_nb1, x_nb1);
    } else {
        em_f32_to_f16_rows_kernel<<<dim3((K + 255) / 256, B), 256, 0, stream>>>(
            (const float *)src1->data, x_f16.get(), K, B, x_nb1);
    }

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
    const int p_phase = (n_tokens <= 16) ? 0 : 1;
    const int p_zone  = EmPerfProf::zone_of(em->name);
    if (do_prof) { pp.ensure_events(); (void)hipEventRecord(pp.ev[0], stream); }

    // Pre-cast x to FP16 (with optional Group-128 Hadamard rotation).
    // In SMART decode, gate & up of the same EmLayerTriple receive the exact same src1->data (x_f32).
    // PHASE 1 writes a dedicated per-triple FP16 buffer; PHASE 2 (the other of gate/up) reuses it and
    // skips the cast launch entirely. 100% HIP-Graph safe: static buffer + static grid.
    const bool   x_wht   = em->hadamard && (K % 128 == 0);
    const size_t x_elems = (size_t)n_tokens * (size_t)ne11 * (size_t)K;
    const int    P_x     = n_tokens * n_used;
    EmLayerTriple * tr_x = nullptr;
    if (em->cache && n_tokens <= 16 && P_x <= 256 && n_experts <= 512 &&
        (em->role == 1 || em->role == 2) && em->blk_id >= 0) {
        auto & stx = emns_state();
        auto itx = stx.layer_triples.find(em->blk_id);
        if (itx != stx.layer_triples.end() && itx->second.smart_ok) tr_x = &itx->second;
    }
    const bool x_phase2 = tr_x && tr_x->smart_active && tr_x->smart_ids == ids->data &&
                          (em->role == 1 || em->role == 2) && em->role != tr_x->smart_first_role;
    ggml_cuda_pool_alloc<__half> x_f16(ctx.pool(), x_elems);
    __half * x_f16_ptr = x_f16.get();
    if (x_phase2 && tr_x->x_f16_ready(x_elems, src1->data, n_tokens, ne11, K, x_nb1, x_nb2, x_wht)) {
        x_f16_ptr = tr_x->d_x_f16; // reuse PHASE 1's WHT128 FP16 rows: zero kernel launches here
    } else {
        if (tr_x && tr_x->ensure_x_f16(x_elems, (size_t)16 * (size_t)ne11 * (size_t)K)) x_f16_ptr = tr_x->d_x_f16;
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
    // Cached MoE Path (SMART GPU-LRU + Direct-Cold PCIe overflow)
    // ========================================================================
    if (em->cache != nullptr) {
        EmExpertCache & c = *em->cache;
        GGML_ASSERT(n_used <= EmExpertCache::MAX_USED);
        const EmPlanePack d_pk = c.d_pack(), h_pk = c.h_pack();
        const int is_w13 = em->is_w13 ? 1 : 0;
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
            const int pf_mode = (n_tokens >= em_prefill_min_tok() && n_experts <= 512 &&
                                 d_e2s_ptr != nullptr && cold_h_pk.p[0] != nullptr)
                                ? em_prefill_stage_mode() : 0;
            const int pf_gemm_pref = em_prefill_gemm_mode(); // 0=auto, 1=gemm2d, 2=lds16
            const int min_tok = em_gemm_2d_min_tok();
            const bool use_gemm2d = (K % 64 == 0) && n_experts <= 512 &&
                ((pf_gemm_pref == 1) || (pf_gemm_pref == 0 && min_tok > 0 && n_tokens >= min_tok));

            // --- v0.6.3 Bulk-DMA Chunked / Async Double-Buffered Prefill Path ---
            if (pf_mode > 0) {
                const int W = em_prefill_stage_w();
                const int fill_blocks = em_prefill_fill_blocks();
                const bool do_async = (pf_mode == 2);
                const int max_tiles = use_gemm2d
                    ? std::min(P, (P + 63) / 64 + n_experts)
                    : std::min(P, (P + 15) / 16 + n_experts);

                auto & pfx = em_prefill_ctx(ctx.device);
                int eff_W = W;
                if (pfx.init_done && pfx.active_W > 0 && pfx.active_W < eff_W) {
                    eff_W = pfx.active_W;
                }
                {
                    uint64_t per_exp_bytes = 0;
                    for (int p = 0; p < 4; ++p) per_exp_bytes += (uint64_t)c.exp_bytes[p];
                    const bool need_new_buf = !pfx.init_done ||
                        (uint64_t)eff_W * per_exp_bytes > (uint64_t)pfx.d_buf_cap;
                    size_t free_b = 0;
                    if (need_new_buf && per_exp_bytes > 0) {
                        size_t total_b = 0;
                        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b > 0) {
                            while (eff_W > 8 &&
                                   ((uint64_t)eff_W * per_exp_bytes * 2 + EM_PF_HEADROOM_BYTES) > (uint64_t)free_b) {
                                const int next_W = eff_W / 2;
                                if (next_W < 8) break;
                                eff_W = next_W;
                            }
                        }
                    }
                    if (eff_W < W && !pfx.shrink_logged) {
                        pfx.shrink_logged = true;
                        const uint64_t chunk = (uint64_t)eff_W * per_exp_bytes;
                        fprintf(stderr, "[emeans-prefill] INFO: shrunk staging chunk W %d -> %d (free=%.0f MiB, chunk=%.0f MiB x2)\n",
                                W, eff_W, (double)free_b / (1024.0 * 1024.0), (double)chunk / (1024.0 * 1024.0));
                    }
                }

                uint64_t plane_off[4] = {};
                uint64_t chunk_bytes = 0;
                for (int p = 0; p < 4; ++p) {
                    plane_off[p] = chunk_bytes;
                    chunk_bytes += (uint64_t)c.exp_bytes[p] * (uint64_t)eff_W;
                }
                if (pfx.ensure((size_t)chunk_bytes, (size_t)max_tiles)) {
                    if (pfx.active_W == 0 || eff_W < pfx.active_W) pfx.active_W = eff_W;
                    ggml_cuda_pool_alloc<uint32_t> d_pairs(ctx.pool(), (size_t)P);
                    ggml_cuda_pool_alloc<uint2>    d_tiles(ctx.pool(), (size_t)max_tiles);
                    ggml_cuda_pool_alloc<int32_t>  d_nt(ctx.pool(), 1);

                    if (use_gemm2d) {
                        em_moe_build_tiles64_kernel<<<1, 256, 0, stream>>>(
                            ids_ptr, d_pairs.get(), d_tiles.get(), d_nt.get(), nullptr,
                            n_tokens, n_used, n_experts, eff_ids_nb1);
                        em_prefill_partition_tiles_kernel<7><<<1, 256, 0, stream>>>(
                            d_e2s_ptr, d_tiles.get(), d_nt.get(), n_experts, eff_W,
                            pfx.d_prefill_e2s, pfx.d_exp_seen, pfx.d_cold_exp, pfx.d_exp_chunk,
                            pfx.d_hot_tiles, pfx.d_cold_tiles, pfx.d_meta);
                    } else {
                        em_moe_build_tiles_kernel<16><<<1, 256, 0, stream>>>(
                            ids_ptr, d_pairs.get(), d_tiles.get(), d_nt.get(),
                            n_tokens, n_used, n_experts, eff_ids_nb1);
                        em_prefill_partition_tiles_kernel<5><<<1, 256, 0, stream>>>(
                            d_e2s_ptr, d_tiles.get(), d_nt.get(), n_experts, eff_W,
                            pfx.d_prefill_e2s, pfx.d_exp_seen, pfx.d_cold_exp, pfx.d_exp_chunk,
                            pfx.d_hot_tiles, pfx.d_cold_tiles, pfx.d_meta);
                    }
                    (void)hipEventRecord(pfx.ev_part_done, stream);
                    (void)hipEventSynchronize(pfx.ev_part_done);

                    const EmPrefillMeta & meta = *pfx.h_meta;
                    const int nc = meta.n_chunks;

                    EmFillTarget tgt_base{};
                    const EmPlanePack hp = c.h_pack();
                    for (int p = 0; p < 4; ++p) {
                        tgt_base.h_src[p] = reinterpret_cast<const uint8_t *>(hp.p[p]);
                        tgt_base.d_off[p] = plane_off[p];
                        tgt_base.eb[p]    = c.exp_bytes[p];
                    }
                    auto make_stage_pk = [&](uint8_t * buf) {
                        EmPlanePack spk;
                        for (int p = 0; p < 4; ++p) spk.p[p] = c.exp_bytes[p] ? (buf + plane_off[p]) : nullptr;
                        return spk;
                    };
                    auto launch_gemm_tiles = [&](const uint2 * tiles_ptr, int tile_cnt, const EmPlanePack & stage_pk) {
                        if (tile_cnt <= 0) return;
                        if (use_gemm2d) {
                            em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                                em_gemm_2d_moe_kernel<ft.value><<<dim3((N + 63) / 64, tile_cnt), 256, 0, stream>>>(
                                    d_pk, d_pairs.get(), tiles_ptr, nullptr, x_h2, (float *)dst->data,
                                    N, K, ne11, is_w13, y_nb1, y_nb2, pfx.d_prefill_e2s, cold_h_pk, stage_pk);
                            });
                        } else {
                            em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                                em_gemm_lds_moe_kernel<ft.value, 16><<<dim3(gx, tile_cnt), 256, 0, stream>>>(
                                    d_pk, d_pairs.get(), tiles_ptr, nullptr, x_h2, (float *)dst->data,
                                    N, K, ne11, is_w13, y_nb1, y_nb2, pfx.d_prefill_e2s, cold_h_pk, stage_pk);
                            });
                        }
                    };

                    if (do_async && nc > 0) {
                        (void)hipStreamWaitEvent(pfx.s_dma, pfx.ev_part_done, 0);
                        em_prefill_copy_chunk(fill_blocks, meta, 0, pfx.d_buf[0], tgt_base, pfx, pfx.s_dma);
                        (void)hipEventRecord(pfx.ev_dma_done[0], pfx.s_dma);

                        launch_gemm_tiles(pfx.d_hot_tiles, meta.hot_nt, EmPlanePack{});

                        for (int ch = 0; ch < nc; ++ch) {
                            const int bi = ch & 1;
                            (void)hipStreamWaitEvent(stream, pfx.ev_dma_done[bi], 0);
                            if (ch + 1 < nc) {
                                const int nbi = (ch + 1) & 1;
                                if (ch + 1 >= 2) (void)hipStreamWaitEvent(pfx.s_dma, pfx.ev_comp_done[nbi], 0);
                                em_prefill_copy_chunk(fill_blocks, meta, ch + 1, pfx.d_buf[nbi], tgt_base, pfx, pfx.s_dma);
                                (void)hipEventRecord(pfx.ev_dma_done[nbi], pfx.s_dma);
                            }
                            launch_gemm_tiles(pfx.d_cold_tiles + meta.chunk_tile_off[ch], meta.chunk_tile_cnt[ch], make_stage_pk(pfx.d_buf[bi]));
                            (void)hipEventRecord(pfx.ev_comp_done[bi], stream);
                        }
                        (void)hipStreamWaitEvent(stream, pfx.ev_dma_done[(nc - 1) & 1], 0);
                    } else {
                        launch_gemm_tiles(pfx.d_hot_tiles, meta.hot_nt, EmPlanePack{});
                        for (int ch = 0; ch < nc; ++ch) {
                            em_prefill_copy_chunk(fill_blocks, meta, ch, pfx.d_buf[0], tgt_base, pfx, stream);
                            launch_gemm_tiles(pfx.d_cold_tiles + meta.chunk_tile_off[ch], meta.chunk_tile_cnt[ch], make_stage_pk(pfx.d_buf[0]));
                        }
                    }
                    return;
                }
            }

            if (use_gemm2d) {
                const bool try_stage = (n_tokens >= 256 && c.total_exp_bytes() > 0 &&
                                        d_e2s_ptr != nullptr && cold_h_pk.p[0] != nullptr);
                int stage_cap = 0;
                if (try_stage) {
                    const int max_over64 = P / 65;
                    const int budget_cap = (int)(24ULL * 1024 * 1024 / c.total_exp_bytes());
                    stage_cap = std::min(n_experts, std::min(max_over64, budget_cap));
                }
                const int max_tiles = std::min(P, (P + 63) / 64 + n_experts);
                const int grid_tiles = max_tiles;
                ggml_cuda_pool_alloc<uint32_t> d_pairs(ctx.pool(), (size_t)P);
                ggml_cuda_pool_alloc<uint2>    d_tiles(ctx.pool(), (size_t)max_tiles);
                ggml_cuda_pool_alloc<int32_t>  d_nt(ctx.pool(), 1);
                ggml_cuda_pool_alloc<int32_t>  d_exp_cnt;
                if (stage_cap > 0) d_exp_cnt.alloc(ctx.pool(), (size_t)n_experts);
                em_moe_build_tiles64_kernel<<<1, 256, 0, stream>>>(
                    ids_ptr, d_pairs.get(), d_tiles.get(), d_nt.get(),
                    stage_cap > 0 ? d_exp_cnt.get() : nullptr,
                    n_tokens, n_used, n_experts, eff_ids_nb1);
                if (stage_cap > 0) {
                    uint64_t stage_plane_off[4] = {};
                    uint64_t stage_total_bytes = 0;
                    for (int p = 0; p < 4; ++p) {
                        stage_plane_off[p] = stage_total_bytes;
                        stage_total_bytes += (uint64_t)c.exp_bytes[p] * (uint64_t)stage_cap;
                    }
                    ggml_cuda_pool_alloc<uint8_t> d_stage_buf(ctx.pool(), (size_t)stage_total_bytes);
                    ggml_cuda_pool_alloc<int32_t> d_prefill_e2s(ctx.pool(), (size_t)n_experts);
                    ggml_cuda_pool_alloc<int32_t> d_stage_exp(ctx.pool(), (size_t)stage_cap);
                    ggml_cuda_pool_alloc<int32_t> d_stage_slot(ctx.pool(), (size_t)stage_cap);
                    ggml_cuda_pool_alloc<int32_t> d_n_stage(ctx.pool(), 1);
                    em_prefill_plan_stage_kernel<<<1, 256, 0, stream>>>(
                        d_e2s_ptr, d_exp_cnt.get(), n_experts, stage_cap,
                        d_prefill_e2s.get(), d_stage_exp.get(), d_stage_slot.get(), d_n_stage.get());
                    EmFillTarget stage_tgt{};
                    stage_tgt.d_cache = d_stage_buf.get();
                    const EmPlanePack hp = c.h_pack();
                    EmPlanePack stage_pk;
                    for (int p = 0; p < 4; ++p) {
                        stage_tgt.h_src[p] = reinterpret_cast<const uint8_t *>(hp.p[p]);
                        stage_tgt.d_off[p] = stage_plane_off[p];
                        stage_tgt.eb[p] = c.exp_bytes[p];
                        stage_pk.p[p] = c.exp_bytes[p] ? (d_stage_buf.get() + stage_plane_off[p]) : nullptr;
                    }
                    em_lru_fill_misses_single_kernel<<<dim3(EM_FILL_BLOCKS, 1), 256, 0, stream>>>(
                        d_stage_exp.get(), d_stage_slot.get(), d_n_stage.get(), stage_tgt);
                    em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                        em_gemm_2d_moe_kernel<ft.value><<<dim3((N + 63) / 64, grid_tiles), 256, 0, stream>>>(
                            d_pk, d_pairs.get(), d_tiles.get(), d_nt.get(), x_h2, (float *)dst->data,
                            N, K, ne11, is_w13, y_nb1, y_nb2, d_prefill_e2s.get(), cold_h_pk, stage_pk);
                    });
                } else {
                    em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
                        em_gemm_2d_moe_kernel<ft.value><<<dim3((N + 63) / 64, grid_tiles), 256, 0, stream>>>(
                            d_pk, d_pairs.get(), d_tiles.get(), d_nt.get(), x_h2, (float *)dst->data,
                            N, K, ne11, is_w13, y_nb1, y_nb2, d_e2s_ptr, cold_h_pk, EmPlanePack{});
                    });
                }
                return;
            }
            const bool use_bt16 = (n_tokens >= 16);
            const int BT = use_bt16 ? 16 : 8;
            const int max_tiles = std::min(P, (P + BT - 1) / BT + n_experts);
            const int grid_tiles = max_tiles;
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

        auto & st = emns_state();
        auto it_tr = (em->blk_id >= 0) ? st.layer_triples.find(em->blk_id) : st.layer_triples.end();
        EmLayerTriple * tr = (it_tr != st.layer_triples.end() && it_tr->second.smart_ok) ? &it_tr->second : nullptr;

        // --- SMART Prefill (n_tokens > 16): Direct-Cold PCIe, never pollutes decode LRU ---
        if (n_tokens > 16) {
            if (tr) tr->smart_active = false;
            const int32_t * prefill_e2s = (tr && tr->canon_t && tr->canon_t->cache)
                ? tr->canon_t->cache->d_exp_to_slot
                : c.d_exp_to_slot;
            launch_gpu_hybrid(prefill_e2s, h_pk);
            if (do_prof) {
                (void)hipEventRecord(pp.ev[2], stream); (void)hipEventSynchronize(pp.ev[2]);
                float xc = 0, kr = 0;
                (void)hipEventElapsedTime(&xc, pp.ev[0], pp.ev[1]); (void)hipEventElapsedTime(&kr, pp.ev[1], pp.ev[2]);
                auto & zn = pp.z[p_phase][p_zone]; zn.calls++; zn.tokens += n_tokens; zn.xcast_ms += xc; zn.kern_ms += kr;
            }
            return true;
        }

        // --- SMART Triple/Pair Decode (n_tokens <= 16, ONE batched cold-fill + shared resolve) ---
        const int P = n_tokens * n_used;
        if (tr && P <= 256 && n_experts <= 512 && em->role >= 1 && em->role <= 3) {
            auto launch_fill_triple = [&](const EmExpertCache & ref_c) {
                if (!tr->up || !tr->down || !tr->up->cache || !tr->down->cache) return;
                if (tr->gate && tr->gate->cache) {
                    em_lru_fill_misses_triple_kernel<<<dim3(EM_FILL_BLOCKS, 1), 256, 0, stream>>>(
                        ref_c.d_miss_exp, ref_c.d_miss_slot, ref_c.d_n_misses,
                        em_fill_target(*tr->up->cache), em_fill_target(*tr->gate->cache), em_fill_target(*tr->down->cache));
                } else {
                    em_lru_fill_misses_pair_kernel<<<dim3(EM_FILL_BLOCKS, 1), 256, 0, stream>>>(
                        ref_c.d_miss_exp, ref_c.d_miss_slot, ref_c.d_n_misses,
                        em_fill_target(*tr->up->cache), em_fill_target(*tr->down->cache));
                }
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

        // --- Single-tensor cached fallback for non-triple tensors (n_tokens 2..16) ---
        if (n_tokens >= 2 && n_experts <= 512) {
            const int32_t * ids_ptr = (const int32_t *)ids->data;
            int64_t eff_nb1 = ids_nb1;
            ggml_cuda_pool_alloc<int32_t> d_remapped;
            if (has_remap) {
                d_remapped.alloc(ctx.pool(), (size_t)P);
                em_remap_ids_kernel<<<(P + 255) / 256, 256, 0, stream>>>(
                    ids_ptr, c.d_remap, d_remapped.get(), n_tokens, n_used, ids_nb1, n_orig, n_experts);
                ids_ptr = d_remapped.get(); eff_nb1 = n_used;
            }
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
            em_lru_fill_misses_single_kernel<<<dim3(EM_FILL_BLOCKS, 1), 256, 0, stream>>>(
                c.d_miss_exp, c.d_miss_slot, c.d_n_misses, em_fill_target(c));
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

        // --- Generic per-token fallback (n_tokens == 1 non-triple, or n_experts > 256) ---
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
            em_lru_fill_misses_single_kernel<<<dim3(EM_FILL_BLOCKS, 1), 256, 0, stream>>>(
                c.d_miss_exp, c.d_miss_slot, c.d_n_misses, em_fill_target(c));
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
                (void)hipEventElapsedTime(&a,  pp.ev[2], pp.ev[3]);
                (void)hipEventElapsedTime(&b,  pp.ev[3], pp.ev[4]);
                (void)hipEventElapsedTime(&d,  pp.ev[4], pp.ev[5]);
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
    const int min_tok = em_gemm_2d_min_tok();
    if (min_tok > 0 && n_tokens >= min_tok && n_experts <= 512 && (K % 64 == 0)) {
        const int32_t * ids_ptr = (const int32_t *)ids->data;
        int64_t eff_nb1 = ids_nb1;
        ggml_cuda_pool_alloc<int32_t> d_remapped;
        if (has_remap) {
            d_remapped.alloc(ctx.pool(), (size_t)n_tokens * n_used);
            em_remap_ids_kernel<<<(n_tokens * n_used + 255) / 256, 256, 0, stream>>>(
                ids_ptr, em->ptr<int32_t>("remap"), d_remapped.get(), n_tokens, n_used, ids_nb1, n_orig, n_experts);
            ids_ptr = d_remapped.get(); eff_nb1 = n_used;
        }
        const int P = n_tokens * n_used;
        const int max_tiles = std::min(P, (P + 63) / 64 + n_experts);
        const int grid_tiles = max_tiles;
        ggml_cuda_pool_alloc<uint32_t> d_pairs(ctx.pool(), (size_t)P);
        ggml_cuda_pool_alloc<uint2>    d_tiles(ctx.pool(), (size_t)max_tiles);
        ggml_cuda_pool_alloc<int32_t>  d_nt(ctx.pool(), 1);
        em_moe_build_tiles64_kernel<<<1, 256, 0, stream>>>(
            ids_ptr, d_pairs.get(), d_tiles.get(), d_nt.get(), nullptr,
            n_tokens, n_used, n_experts, eff_nb1);
        em_dispatch_moe_fmt(em->fmt, [&](auto ft) {
            em_gemm_2d_moe_kernel<ft.value><<<dim3((N + 63) / 64, grid_tiles), 256, 0, stream>>>(
                pk, d_pairs.get(), d_tiles.get(), d_nt.get(), x_h2, (float *)dst->data,
                N, K, ne11, is_w13, y_nb1, y_nb2, nullptr, EmPlanePack{}, EmPlanePack{});
        });
        return true;
    }
    if (n_tokens <= em_gemv_max_tok() || n_experts > 512) {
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
    const int BT = bt16 ? 16 : 8, max_tiles = std::min(P, (P + BT - 1) / BT + n_experts);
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
    if (n_tok <= 0) return true;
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

#else
extern "C" {
bool ggml_cuda_emeans_register_native(
        const char *, int, const void *, int64_t, int64_t, int64_t,
        const void *, const void *, int64_t, bool) { return false; }
bool ggml_cuda_emeans_init(const char *) { return false; }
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
#endif
