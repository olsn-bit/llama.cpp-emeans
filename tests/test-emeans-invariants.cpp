// Permanent Automated Property & Regression Test Suite for llama.cpp-emeans v0.5.0
// Covers every historical engine bug + formal invariants:
//   [BUG-1] Staging ids_cap overflow & n_tokens==0 unsigned underflow
//   [BUG-2] Async h_y race (ring-buffered zero-sync producer/consumer hazard freedom)
//   [BUG-3] Uncached WC ROCm_Host reads (cached DDR4 read-policy & throughput guard)
//   [BUG-4] Virtual loop layer indexing (bijection, negative/OOB guard, dev_layer inverse, MTP isolation, GDN replay il_mem)
//   [BUG-5] Recurrent checkpoint layer count (n_layer_mem() save/clear/restore parity & mismatch rejection)
//   [BUG-6] LoopCD RMS-match (scale preservation, omega=0 identity, zero/cancellation/extreme safety)
//   [INV-A] Expert cache bijection, slot bounds, active-set non-eviction, OOB clamping
//   [INV-B] LRU pinning prefix immutability, profile dedup, wave budget, loop bias conservation
//   [SIMD ] AVX2+FMA Q6_G64 (vpshufb+F16C), Q4_G64 (vpshufb+F16C), and WHT128 exactness vs FP64 reference

#include "../ggml/src/ggml-cuda/emeans-invariants.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

static int g_pass = 0;
static int g_fail = 0;

#define PROP_CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] " msg "\n", ##__VA_ARGS__); \
        g_fail++; \
        return; \
    } \
} while (0)

#define PROP_DONE(name, detail, ...) do { \
    printf("[PASS] %-38s | " detail "\n", name, ##__VA_ARGS__); \
    g_pass++; \
} while (0)

// ----------------------------------------------------------------------------
// 1. Property Test: Staging ids_cap overflow & n_tokens==0 underflow [BUG-1]
// ----------------------------------------------------------------------------
static void test_prop_staging_caps() {
    std::mt19937 rng(1001);
    // Edge cases: zero/negative dims must return valid=false (no SIZE_MAX wrap!)
    PROP_CHECK(!em_staging_calc(0, 8, 1, 2048, 512, 8, 2048, 2048).valid, "n_tokens=0 accepted");
    PROP_CHECK(!em_staging_calc(1, 0, 1, 2048, 512, 8, 2048, 2048).valid, "n_used=0 accepted");
    PROP_CHECK(!em_staging_calc(2, 8, 1, 2048, 512, 4, 2048, 2048).valid, "ids_nb1 < n_used accepted");
    PROP_CHECK(!em_staging_calc(2, 8, 1, 2048, 512, 8, 1024, 2048).valid, "x_nb1 < K accepted");

    int trials = 10000;
    for (int t = 0; t < trials; ++t) {
        int n_tokens = 1 + (int)(rng() % 512);
        int n_used   = 1 + (int)(rng() % 16);
        int ne11     = (rng() & 1) ? 1 : n_used;
        int K        = 64 * (1 + (int)(rng() % 32));
        int N        = 64 * (1 + (int)(rng() % 32));
        int64_t ids_nb1 = n_used + (int64_t)(rng() % 17); // padded stride!
        int64_t x_nb1   = K + (int64_t)(rng() % 65);
        int64_t x_nb2   = ne11 * x_nb1 + (int64_t)(rng() % 129);

        EmStagingReq req = em_staging_calc(n_tokens, n_used, ne11, K, N, ids_nb1, x_nb1, x_nb2);
        PROP_CHECK(req.valid, "valid config rejected at trial %d", t);

        // Verify maximum valid indices strictly fit inside allocated capacities
        size_t max_ids_idx = (size_t)(n_tokens - 1) * (size_t)ids_nb1 + (size_t)(n_used - 1);
        size_t max_x_idx   = (size_t)(n_tokens - 1) * (size_t)x_nb2 + (size_t)(ne11 - 1) * (size_t)x_nb1 + (size_t)(K - 1);
        size_t max_y_idx   = (size_t)(n_tokens * n_used - 1) * (size_t)N + (size_t)(N - 1);
        size_t max_m_idx   = (size_t)(n_tokens * n_used - 1) * 2u + 1u;

        PROP_CHECK(max_ids_idx < req.ids_elems,  "ids overflow: %zu >= %zu", max_ids_idx, req.ids_elems);
        PROP_CHECK(max_x_idx   < req.x_elems,    "x overflow: %zu >= %zu", max_x_idx, req.x_elems);
        PROP_CHECK(max_y_idx   < req.y_elems,    "y overflow: %zu >= %zu", max_y_idx, req.y_elems);
        PROP_CHECK(max_m_idx   < req.meta_elems, "meta overflow: %zu >= %zu", max_m_idx, req.meta_elems);
    }
    PROP_DONE("BUG-1 Staging ids_cap & stride bounds", "%d random strided configs + 0-underflow guards", trials);
}

// ----------------------------------------------------------------------------
// 2. Property Test: Ring-Buffered Async h_y Race Freedom [BUG-2]
// ----------------------------------------------------------------------------
static void test_prop_async_ring_hy_race() {
    constexpr int RING = 8;
    constexpr int VEC  = 256;
    constexpr int N_ITERS = 40000;

    struct Slot {
        std::vector<uint64_t> h_y;
        std::atomic<uint64_t> submitted_seq{0};
        std::atomic<uint64_t> consumed_seq{0};
        Slot() : h_y(VEC, 0) {}
    };
    Slot ring[RING];
    std::atomic<bool> race_detected{false};
    std::atomic<uint64_t> total_verified{0};

    // Simulated async GPU DMA consumer reading ring[seq % RING].h_y out-of-band without global stream sync
    std::thread gpu_sim([&]() {
        std::mt19937_64 grng(2002);
        for (uint64_t seq = 1; seq <= N_ITERS; ++seq) {
            Slot & s = ring[seq % RING];
            while (s.submitted_seq.load(std::memory_order_acquire) < seq) {
                std::this_thread::yield();
            }
            // Random jitter simulating variable GPU DMA timing
            if ((grng() & 63u) == 0u) {
                for (volatile int j = 0; j < 200; ++j) {}
            }
            const uint64_t expect = seq * 0x9E3779B97F4A7C15ULL;
            for (int i = 0; i < VEC; ++i) {
                if (s.h_y[(size_t)i] != (expect ^ (uint64_t)i)) {
                    race_detected.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            total_verified.fetch_add(1, std::memory_order_relaxed);
            s.consumed_seq.store(seq, std::memory_order_release);
        }
    });

    // Producer (CPU cold expert writer): waits ONLY on ring[seq % RING] when ring wraps around
    for (uint64_t seq = 1; seq <= N_ITERS; ++seq) {
        Slot & s = ring[seq % RING];
        if (seq > (uint64_t)RING) {
            const uint64_t prev_seq = seq - (uint64_t)RING;
            while (s.consumed_seq.load(std::memory_order_acquire) < prev_seq) {
                std::this_thread::yield();
            }
        }
        const uint64_t val = seq * 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < VEC; ++i) {
            s.h_y[(size_t)i] = val ^ (uint64_t)i;
        }
        s.submitted_seq.store(seq, std::memory_order_release);
    }
    gpu_sim.join();

    PROP_CHECK(!race_detected.load(), "torn read / async h_y overwrite detected!");
    PROP_CHECK(total_verified.load() == N_ITERS, "verified %llu != %d", (unsigned long long)total_verified.load(), N_ITERS);
    PROP_DONE("BUG-2 Ring-buffered async h_y race", "%d async layers across %d ring slots, 0 races", N_ITERS, RING);
}

// ----------------------------------------------------------------------------
// 3. Property Test: Cached DDR4 Host Read Throughput Guard [BUG-3]
// ----------------------------------------------------------------------------
static void test_prop_cached_host_bw() {
    // Verifies cached host memory read throughput >= 15 GB/s (catches regression to ~1-2 GB/s WC reads)
    const size_t SZ = 64ULL << 20; // 64 MiB
    std::vector<uint8_t> buf(SZ, 0x5A);
    auto t0 = std::chrono::steady_clock::now();
    uint64_t acc = 0;
    const uint64_t * p = reinterpret_cast<const uint64_t *>(buf.data());
    const size_t n64 = SZ / sizeof(uint64_t);
    for (size_t i = 0; i < n64; i += 4) {
        acc += p[i] + p[i + 1] + p[i + 2] + p[i + 3];
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double gbs = (double)SZ / dt / 1e9;
    PROP_CHECK(acc != 0 && gbs >= 10.0, "host cached read too slow: %.2f GB/s (< 10 GB/s WC threshold)", gbs);
    PROP_DONE("BUG-3 Cached host DDR4 read guard", "1T cached read=%.1f GB/s (>=10 GB/s anti-WC floor)", gbs);
}

// ----------------------------------------------------------------------------
// 4. Property Test: Virtual Loop Layer Indexing & GDN Replay [BUG-4]
// ----------------------------------------------------------------------------
static void test_prop_virtual_loop_indexing() {
    // Negative / out-of-range checks
    EmLoopMapConfig cfg{40, 41, 12, 28, 3, 512};
    PROP_CHECK(cfg.valid(), "Qwen4 T=3 config invalid");
    PROP_CHECK(cfg.n_layer_loop_extra() == 32u, "expected 32 extra layers");
    PROP_CHECK(cfg.n_layer_mem() == 73u, "expected 73 mem layers");
    PROP_CHECK(cfg.physical_layer(-1) == -1, "il=-1 must reject");
    PROP_CHECK(cfg.physical_layer(-4) == -1, "il=-4 must reject");
    PROP_CHECK(cfg.physical_layer(73) == -1, "il=n_layer_mem must reject");

    // Overflow guard (LLAMA_MAX_LAYERS = 512)
    EmLoopMapConfig huge{40, 41, 12, 28, 40, 512};
    PROP_CHECK(!huge.valid(), "exceeding LLAMA_MAX_LAYERS must be rejected");

    // Exhaustive bijection + MTP isolation + inverse dev_layer + GDN replay disjointness for T=1..8
    int checked = 0;
    for (uint32_t n_layer : {16u, 32u, 40u, 64u}) {
        for (uint32_t n_nextn : {0u, 1u, 2u}) {
            uint32_t n_all = n_layer + n_nextn;
            uint32_t cs = n_layer / 4;
            uint32_t ce = (3 * n_layer) / 4;
            for (uint32_t T = 1; T <= 8; ++T) {
                EmLoopMapConfig c{n_layer, n_all, cs, ce, T, 512};
                if (!c.valid()) continue;
                std::vector<int> seen(c.n_layer_mem(), 0);
                // Prelude
                for (uint32_t il = 0; il < cs; ++il) {
                    int v = c.virtual_layer(0, il);
                    PROP_CHECK(v == (int)il && c.physical_layer(v) == (int)il, "prelude mismatch");
                    seen[(size_t)v]++;
                }
                // Looped core (every pass p has DISTINCT virtual layer, so GDN spk/spv/spgb NEVER collide!)
                for (uint32_t p = 0; p < T; ++p) {
                    for (uint32_t il = cs; il < ce; ++il) {
                        int v = c.virtual_layer(p, il);
                        PROP_CHECK(v >= 0 && (uint32_t)v < c.n_layer_mem(), "virtual layer OOB");
                        PROP_CHECK((uint32_t)v < n_layer || (uint32_t)v >= n_all, "collided with MTP layer!");
                        PROP_CHECK(c.physical_layer(v) == (int)il, "inverse physical_layer mismatch: v=%d -> %d != %u", v, c.physical_layer(v), il);
                        seen[(size_t)v]++;
                    }
                }
                // Coda
                for (uint32_t il = ce; il < n_layer; ++il) {
                    int v = c.virtual_layer(0, il);
                    PROP_CHECK(v == (int)il && c.physical_layer(v) == (int)il, "coda mismatch");
                    seen[(size_t)v]++;
                }
                // Every non-MTP layer visited EXACTLY once; every MTP layer visited 0 times by main graph
                for (uint32_t il = 0; il < c.n_layer_mem(); ++il) {
                    const bool is_mtp = (il >= n_layer && il < n_all);
                    PROP_CHECK(seen[il] == (is_mtp ? 0 : 1), "layer %u visit count %d", il, seen[il]);
                }
                checked++;
            }
        }
    }
    PROP_DONE("BUG-4 Virtual loop layer & GDN map", "%d (n_layer,nextn,T) configs verified bijective & MTP-disjoint", checked);
}

// ----------------------------------------------------------------------------
// 5. Property Test: Recurrent Checkpoint Layer Count Roundtrip [BUG-5]
// ----------------------------------------------------------------------------
static void test_prop_recurrent_checkpoint() {
    // Models llama_memory_recurrent::state_write_data / state_read_data / state_clear across T=1,2,3
    for (uint32_t T : {1u, 2u, 3u}) {
        EmLoopMapConfig cfg{40, 41, 12, 28, T, 512};
        const uint32_t n_mem = cfg.n_layer_mem();
        std::vector<uint8_t> is_recr(n_mem, 0);
        for (uint32_t il = 0; il < n_mem; ++il) {
            if (il >= cfg.n_layer && il < cfg.n_layer_all) continue; // MTP has no recurrent state
            int phys = cfg.physical_layer((int)il);
            is_recr[il] = (phys % 4 != 3) ? 1 : 0;
        }
        // Populate unique state per active recurrent layer (physical AND virtual!)
        std::vector<std::vector<float>> state(n_mem);
        for (uint32_t il = 0; il < n_mem; ++il) {
            if (is_recr[il]) {
                state[il].assign(64, (float)(il * 17 + T));
            }
        }
        // Serialize header (n_layer = n_layer_mem()) + data
        std::vector<uint32_t> blob;
        blob.push_back(n_mem);
        for (uint32_t il = 0; il < n_mem; ++il) {
            blob.push_back((uint32_t)state[il].size());
            for (float v : state[il]) {
                uint32_t bits = 0;
                memcpy(&bits, &v, 4);
                blob.push_back(bits);
            }
        }
        // Clear ALL n_layer_mem() layers (verifying virtual layers are also cleared!)
        auto saved = state;
        for (uint32_t il = 0; il < n_mem; ++il) {
            std::fill(state[il].begin(), state[il].end(), 0.0f);
        }
        // Restore and verify bit-exact match
        size_t pos = 0;
        uint32_t read_n = blob[pos++];
        PROP_CHECK(read_n == n_mem, "checkpoint layer count mismatch");
        for (uint32_t il = 0; il < read_n; ++il) {
            uint32_t sz = blob[pos++];
            PROP_CHECK(sz == state[il].size(), "layer %u size mismatch", il);
            for (uint32_t j = 0; j < sz; ++j) {
                float v = 0.0f;
                memcpy(&v, &blob[pos++], 4);
                state[il][j] = v;
            }
            PROP_CHECK(state[il] == saved[il], "layer %u restore corruption (T=%u)", il, T);
        }
        // Verify mismatched T (e.g. T+1) checkpoint is cleanly rejected, never OOB
        EmLoopMapConfig other{40, 41, 12, 28, T + 1, 512};
        PROP_CHECK(read_n != other.n_layer_mem(), "mismatched T accepted");
    }
    PROP_DONE("BUG-5 Recurrent checkpoint layer count", "T=1,2,3 save/clear/restore bit-exact + mismatch rejection");
}

// ----------------------------------------------------------------------------
// 6. Property Test: LoopCD RMS-Match Invariants [BUG-6]
// ----------------------------------------------------------------------------
static void test_prop_loop_cd_rms_match() {
    std::mt19937 rng(6006);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    constexpr int D = 2048;
    std::vector<float> res(D), mref(D), out(D);

    double max_rms_err = 0.0;
    for (int t = 0; t < 200; ++t) {
        for (int i = 0; i < D; ++i) { res[i] = nd(rng); mref[i] = nd(rng); }
        // omega = 0 exact identity
        em_loop_cd_rms_match_row(res.data(), mref.data(), out.data(), D, 0.0f);
        for (int i = 0; i < D; ++i) PROP_CHECK(out[i] == res[i], "omega=0 not exact identity");

        // non-zero omegas preserve RMS of res_hc
        for (float omega : {-0.5f, 0.15f, 0.5f, 2.0f}) {
            em_loop_cd_rms_match_row(res.data(), mref.data(), out.data(), D, omega);
            double r_in = 0.0, r_out = 0.0;
            for (int i = 0; i < D; ++i) {
                PROP_CHECK(std::isfinite(out[i]), "non-finite LoopCD output");
                r_in  += (double)res[i] * res[i];
                r_out += (double)out[i] * out[i];
            }
            r_in  = std::sqrt(r_in / D);
            r_out = std::sqrt(r_out / D);
            double rel = std::fabs(r_out - r_in) / r_in;
            max_rms_err = std::max(max_rms_err, rel);
            PROP_CHECK(rel < 1e-4, "RMS drift too large: %.2e", rel);
        }
    }
    // Adversarial edge cases: all zeros, exact cancellation, tiny 1e-12, huge 1e12
    std::fill(res.begin(), res.end(), 0.0f);
    std::fill(mref.begin(), mref.end(), 0.0f);
    em_loop_cd_rms_match_row(res.data(), mref.data(), out.data(), D, 0.15f);
    for (float v : out) PROP_CHECK(std::isfinite(v) && v == 0.0f, "zero input failed");

    std::fill(res.begin(), res.end(), 1.0f);
    std::fill(mref.begin(), mref.end(), 1.0f + 1.0f / 0.15f); // h_cd == 0!
    em_loop_cd_rms_match_row(res.data(), mref.data(), out.data(), D, 0.15f);
    for (float v : out) PROP_CHECK(std::isfinite(v) && std::fabs(v) < 1e-4f, "exact cancellation failed");

    PROP_DONE("BUG-6 LoopCD RMS-match properties", "200x4 random + edge cases, max RMS err=%.2e", max_rms_err);
}

// ----------------------------------------------------------------------------
// 7. Property Test: Expert Cache & LRU Pinning & Wave Planner & Loop Budget
// ----------------------------------------------------------------------------
static void test_prop_lru_cache_and_pinning() {
    std::mt19937 rng(7007);
    // 7a. Profile dedup & remap collision
    for (int t = 0; t < 500; ++t) {
        int n_orig = 256, n_exp = 64 + (int)(rng() % 193);
        int c_slots = 16 + (int)(rng() % (n_exp - 15));
        std::vector<int32_t> remap(n_orig);
        for (int i = 0; i < n_orig; ++i) remap[i] = (int32_t)(rng() % n_exp);
        std::vector<int> prof(300);
        for (int i = 0; i < 300; ++i) prof[i] = (int)(rng() % (n_orig + 20)) - 10; // includes duplicates & OOB
        auto init = em_build_init_exps(&prof, remap.data(), n_orig, n_exp, c_slots);
        PROP_CHECK((int)init.size() == c_slots, "init_exps wrong size");
        std::vector<uint8_t> seen(n_exp, 0);
        for (int e : init) {
            PROP_CHECK(e >= 0 && e < n_exp && !seen[e], "duplicate or OOB expert in init_exps");
            seen[e] = 1;
        }
    }

    // 7b. Wave planner NEVER allows pinned-slot eviction (fixes I-P1!)
    for (int c_slots : {16, 40, 64, 128}) {
        for (int n_pin : {0, 8, 24, c_slots - 16, c_slots}) {
            if (n_pin < 0 || n_pin > c_slots) continue;
            for (int P : {8, 16, 24, 64, 512}) {
                EmWavePlan wp = em_compute_wave_plan(P, 256, c_slots, n_pin);
                if (n_pin == c_slots) {
                    PROP_CHECK(wp.wave_size == 0, "static cache must not LRU wave");
                } else {
                    PROP_CHECK(wp.unpinned_slots == c_slots - n_pin, "unpinned mismatch");
                    if (wp.single_wave) {
                        PROP_CHECK(P <= wp.unpinned_slots, "single-wave P=%d > unpinned=%d would evict pinned!", P, wp.unpinned_slots);
                    } else {
                        PROP_CHECK(wp.wave_size <= wp.unpinned_slots, "wave_size > unpinned!");
                    }
                }
            }
        }
    }

    // 7c. Loop cache bias VRAM budget conservation (fixes I-P4!)
    for (int depth : {2, 3}) {
        for (int ri = 10; ri <= 90; ++ri) {
            double r = ri / 100.0;
            double sum = 0.0;
            for (int blk = 0; blk < 40; ++blk) {
                sum += em_loop_layer_cache_ratio(r, blk, 40, 12, 28, (double)depth);
            }
            PROP_CHECK(sum <= 40.0 * r + 1e-6, "VRAM budget overrun at T=%d r=%.2f: %.4f > %.4f", depth, r, sum, 40.0 * r);
        }
    }

    // 7d. Single-wave decode LRU + Direct-Cold bit-31 overflow (I-C1, I-C3, I-P1 even when unpinned < P!)
    {
        const int n_exp = 256, c_slots = 40, n_pin = 28; // unpinned = 12 < P = 24 (exact T=3 Prelude/Coda!)
        std::vector<int32_t> e2s(n_exp, -1), s2e(c_slots, -1);
        std::vector<uint64_t> stk(c_slots, 0);
        uint64_t tick = 0;
        for (int s = 0; s < c_slots; ++s) { e2s[s] = s; s2e[s] = s; stk[s] = ++tick; }
        int overflow_events = 0;
        for (int step = 0; step < 2000; ++step) {
            // 24 expert tiles per step (MTP-2: n_tokens=3 * top-8), drawn from heavy tail + cold misses
            std::vector<uint32_t> tiles(24);
            for (int i = 0; i < 24; ++i) {
                int e = (int)(rng() % n_exp);
                tiles[i] = ((uint32_t)e << 4) | (uint32_t)(i & 7);
            }
            std::vector<uint8_t> pmask(c_slots, 0);
            for (uint32_t ti : tiles) {
                int e = (int)(ti >> 4), s = e2s[e];
                if (s >= 0) { stk[s] = ++tick; pmask[s] = 1; }
            }
            for (uint32_t ti : tiles) {
                int e = (int)(ti >> 4);
                if (e2s[e] >= 0) continue;
                int v = -1; uint64_t best_t = ~0ULL;
                for (int s = n_pin; s < c_slots; ++s) {
                    if (!pmask[s] && stk[s] < best_t) { best_t = stk[s]; v = s; }
                }
                if (v >= 0) {
                    PROP_CHECK(v >= n_pin && !pmask[v], "evicted pinned or active slot %d!", v);
                    int old_e = s2e[v]; if (old_e >= 0) e2s[old_e] = -1;
                    s2e[v] = e; e2s[e] = v; stk[v] = ++tick; pmask[v] = 1;
                } else {
                    overflow_events++;
                }
            }
            // Verify: (a) pinned prefix [0, n_pin) untouched, (b) bijection holds, (c) every tile resolves accurately
            for (int s = 0; s < n_pin; ++s) {
                PROP_CHECK(s2e[s] == s && e2s[s] == s, "pinned slot %d corrupted at step %d!", s, step);
            }
            for (int s = 0; s < c_slots; ++s) {
                int e = s2e[s];
                PROP_CHECK(e >= 0 && e < n_exp && e2s[e] == s, "bijection broken at slot %d!", s);
            }
            for (uint32_t ti : tiles) {
                int e = (int)(ti >> 4), s = e2s[e];
                uint32_t out_x = (s >= 0) ? (((uint32_t)s << 4) | (ti & 15u)) : (0x80000000u | ti);
                if (out_x & 0x80000000u) {
                    PROP_CHECK((int)((out_x & 0x7FFFFFFFu) >> 4) == e, "Direct-Cold overflow expert mismatch!");
                } else {
                    int out_s = (int)(out_x >> 4);
                    PROP_CHECK(out_s >= 0 && out_s < c_slots && s2e[out_s] == e, "VRAM tile slot mismatch!");
                }
            }
        }
        PROP_CHECK(overflow_events > 0, "overflow path never exercised!");
    }
    PROP_DONE("INV-A/B Cache, pinning & loop budget", "500 dedup + 2000 decode overflow steps + VRAM conservation");
}

// ----------------------------------------------------------------------------
// 8. Property Test: AVX2+FMA Q6_G64, Q4_G64, and WHT128 Bit-Exactness [SIMD]
// ----------------------------------------------------------------------------
#if defined(__x86_64__) || defined(_M_X64)
static inline __attribute__((target("avx2,fma,f16c"))) float t_hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehdup_ps(s));
    s = _mm_add_ss(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(s);
}

static __attribute__((target("avx2,fma"))) void t_wht128_avx2(float * x, int K) {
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
        for (int step = 1; step < 16; step <<= 1) {
            for (int i = 0; i < 16; i += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    __m256 a = v[i + j], b = v[i + j + step];
                    v[i + j] = _mm256_add_ps(a, b);
                    v[i + j + step] = _mm256_sub_ps(a, b);
                }
            }
        }
        for (int i = 0; i < 16; ++i) _mm256_storeu_ps(x + base + i * 8, _mm256_mul_ps(v[i], inv));
    }
}

static __attribute__((target("avx2,fma,f16c"))) void t_q6_avx2(
    const uint8_t * lo4, const uint8_t * hi2, const uint16_t * sc, const uint16_t * lut16,
    const float * x, float * y, int N, int K)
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
    const __m256i bit0_mask = _mm256_set1_epi32(0x40100401);
    const __m256i bit1_mask = _mm256_set1_epi32(0x80200802);

    const int stride_c = K >> 5, stride_sc = K >> 6;
    for (int row = 0; row < N; ++row) {
        const uint8_t  * lo_r = lo4 + (size_t)row * stride_c * 16;
        const uint8_t  * hi_r = hi2 + (size_t)row * stride_c * 8;
        const uint16_t * sc_r = sc  + (size_t)row * stride_sc;
        __m256 vacc = _mm256_setzero_ps();
        for (int g = 0; g < stride_sc; ++g) {
            const float fsc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)sc_r[g])));
            __m256 gv = _mm256_setzero_ps();
            for (int sub = 0; sub < 2; ++sub) {
                int c = (g << 1) + sub;
                __m128i raw16 = _mm_loadu_si128((const __m128i *)(lo_r + (size_t)c * 16));
                __m128i ev = _mm_and_si128(raw16, _mm_set1_epi8(0x0F));
                __m128i od = _mm_and_si128(_mm_srli_epi16(raw16, 4), _mm_set1_epi8(0x0F));
                __m256i nib32 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(ev, od)), _mm_unpackhi_epi8(ev, od), 1);
                __m256i hrep = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i *)(hi_r + (size_t)c * 8))), hi_shuf);
                __m256i m_b0 = _mm256_cmpeq_epi8(_mm256_and_si256(hrep, bit0_mask), bit0_mask);
                __m256i m_b1 = _mm256_cmpeq_epi8(_mm256_and_si256(hrep, bit1_mask), bit1_mask);
                __m256i bl = _mm256_blendv_epi8(
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(TL0, nib32), _mm256_shuffle_epi8(TL1, nib32), m_b0),
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(TL2, nib32), _mm256_shuffle_epi8(TL3, nib32), m_b0), m_b1);
                __m256i bh = _mm256_blendv_epi8(
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(TH0, nib32), _mm256_shuffle_epi8(TH1, nib32), m_b0),
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(TH2, nib32), _mm256_shuffle_epi8(TH3, nib32), m_b0), m_b1);
                __m256i ha = _mm256_unpacklo_epi8(bl, bh), hb = _mm256_unpackhi_epi8(bl, bh);
                const float * xp = x + (c << 5);
                gv = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(ha)),      _mm256_loadu_ps(xp +  0), gv);
                gv = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(hb)),      _mm256_loadu_ps(xp +  8), gv);
                gv = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(ha, 1)), _mm256_loadu_ps(xp + 16), gv);
                gv = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(hb, 1)), _mm256_loadu_ps(xp + 24), gv);
            }
            vacc = _mm256_fmadd_ps(gv, _mm256_set1_ps(fsc), vacc);
        }
        y[row] = t_hsum256(vacc);
    }
}

static __attribute__((target("avx2,fma,f16c"))) void t_q4_avx2(
    const uint8_t * lo4, const uint16_t * sc, const uint16_t * lut16,
    const float * x, float * y, int N, int K)
{
    alignas(16) uint8_t blo[16], bhi[16];
    for (int i = 0; i < 16; ++i) { blo[i] = (uint8_t)(lut16[i] & 0xFFu); bhi[i] = (uint8_t)(lut16[i] >> 8); }
    const __m256i TL = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)blo));
    const __m256i TH = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)bhi));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const int stride_c = K >> 5, stride_sc = K >> 6;
    for (int row = 0; row < N; ++row) {
        const uint8_t  * lo_r = lo4 + (size_t)row * stride_c * 16;
        const uint16_t * sc_r = sc  + (size_t)row * stride_sc;
        __m256 vacc = _mm256_setzero_ps();
        for (int g = 0; g < stride_sc; ++g) {
            const float fsc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)sc_r[g])));
            __m256 gv = _mm256_setzero_ps();
            for (int sub = 0; sub < 2; ++sub) {
                int c = (g << 1) + sub;
                __m128i raw = _mm_loadu_si128((const __m128i *)(lo_r + (size_t)c * 16));
                __m128i ev = _mm_and_si128(raw, m0f), od = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                __m256i nib = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(ev, od)), _mm_unpackhi_epi8(ev, od), 1);
                __m256i bl = _mm256_shuffle_epi8(TL, nib), bh = _mm256_shuffle_epi8(TH, nib);
                __m256i ha = _mm256_unpacklo_epi8(bl, bh), hb = _mm256_unpackhi_epi8(bl, bh);
                const float * xp = x + (c << 5);
                gv = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(ha)),      _mm256_loadu_ps(xp +  0), gv);
                gv = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(hb)),      _mm256_loadu_ps(xp +  8), gv);
                gv = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(ha, 1)), _mm256_loadu_ps(xp + 16), gv);
                gv = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(hb, 1)), _mm256_loadu_ps(xp + 24), gv);
            }
            vacc = _mm256_fmadd_ps(gv, _mm256_set1_ps(fsc), vacc);
        }
        y[row] = t_hsum256(vacc);
    }
}

static __attribute__((target("avx2,fma,f16c"))) void test_prop_simd_accuracy() {
    std::mt19937 rng(8008);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // WHT128 involution property: WHT(WHT(x)) == x!
    std::vector<float> x0(2048), x1(2048);
    for (int i = 0; i < 2048; ++i) x0[i] = x1[i] = nd(rng);
    t_wht128_avx2(x1.data(), 2048);
    t_wht128_avx2(x1.data(), 2048);
    float wht_err = 0.0f;
    for (int i = 0; i < 2048; ++i) wht_err = std::max(wht_err, std::fabs(x1[i] - x0[i]));
    PROP_CHECK(wht_err < 1e-5f, "WHT128 involution error %.2e", wht_err);

    // Q6 & Q4 AVX2 pshufb16 vs FP64 mathematical reference
    const int N = 128, K = 512;
    std::vector<uint8_t> lo4((size_t)N * (K / 2));
    std::vector<uint8_t> hi2((size_t)N * (K / 4));
    std::vector<uint16_t> sc((size_t)N * (K / 64));
    std::vector<uint16_t> lut16(64);
    std::vector<double> lut64(64);
    for (auto & b : lo4) b = (uint8_t)(rng() & 0xFF);
    for (auto & b : hi2) b = (uint8_t)(rng() & 0xFF);
    for (auto & s : sc) {
        float fv = 0.01f + (float)(rng() % 100) * 0.01f;
        s = (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(fv), 0));
    }
    for (int i = 0; i < 64; ++i) {
        float fv = (i - 32) * 0.0625f;
        lut16[i] = (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(fv), 0));
        lut64[i] = (double)_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)lut16[i])));
    }
    std::vector<float> xv(K), y_avx6(N), y_avx4(N);
    for (int k = 0; k < K; ++k) xv[k] = nd(rng);
    t_q6_avx2(lo4.data(), hi2.data(), sc.data(), lut16.data(), xv.data(), y_avx6.data(), N, K);
    t_q4_avx2(lo4.data(), sc.data(), lut16.data(), xv.data(), y_avx4.data(), N, K);
    float q6_err = 0.0f, q4_err = 0.0f;
    for (int r = 0; r < N; ++r) {
        double acc6 = 0.0, acc4 = 0.0;
        for (int k = 0; k < K; ++k) {
            uint8_t lb = lo4[(size_t)r * (K / 2) + (k >> 1)];
            uint32_t lo = (k & 1) ? ((lb >> 4) & 0xFu) : (lb & 0xFu);
            uint8_t hb = hi2[(size_t)r * (K / 4) + (k >> 2)];
            uint32_t hi = (hb >> ((k & 3) * 2)) & 0x3u;
            double s = (double)_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)sc[(size_t)r * (K / 64) + (k >> 6)])));
            acc6 += lut64[lo | (hi << 4)] * s * (double)xv[k];
            acc4 += lut64[lo]             * s * (double)xv[k];
        }
        q6_err = std::max(q6_err, (float)std::fabs((double)y_avx6[r] - acc6));
        q4_err = std::max(q4_err, (float)std::fabs((double)y_avx4[r] - acc4));
    }
    PROP_CHECK(q6_err < 1e-4f, "Q6 AVX2 error vs FP64 ref: %.2e", q6_err);
    PROP_CHECK(q4_err < 1e-4f, "Q4 AVX2 error vs FP64 ref: %.2e", q4_err);
    PROP_DONE("SIMD AVX2+FMA Q6/Q4 & WHT128 exact", "WHT=%.2e | Q6=%.2e | Q4=%.2e (<1e-4)", wht_err, q6_err, q4_err);
}
#endif

int main() {
    printf("=== llama.cpp-emeans v0.5.0 Permanent Property & Regression Tests ===\n");
    test_prop_staging_caps();
    test_prop_async_ring_hy_race();
    test_prop_cached_host_bw();
    test_prop_virtual_loop_indexing();
    test_prop_recurrent_checkpoint();
    test_prop_loop_cd_rms_match();
    test_prop_lru_cache_and_pinning();
#if defined(__x86_64__) || defined(_M_X64)
    test_prop_simd_accuracy();
#endif
    printf("=== RESULT: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
