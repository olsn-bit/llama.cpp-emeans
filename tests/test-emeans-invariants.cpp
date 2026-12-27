// Automated Property & Regression Tests for the active E-Means invariants:
//   - Profile-ordered, deduplicated expert preload (em_build_init_exps)
//   - Guarded wave planning (em_compute_wave_plan)
//   - LRU pinning prefix immutability & Direct-Cold overflow simulation
//   - WHT128 involution + warp-shuffle 2-stage butterfly exactness vs reference

#include "../ggml/src/ggml-cuda/emeans-invariants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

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
    printf("[PASS] %-40s | " detail "\n", name, ##__VA_ARGS__); \
    g_pass++; \
} while (0)

// ----------------------------------------------------------------------------
// 1. Profile dedup + remap-ordered preload
// ----------------------------------------------------------------------------
static std::vector<int32_t> build_expected_init_exps(
    const std::vector<int> & prof, const std::vector<int32_t> & remap_data, bool has_remap,
    int n_orig, int n_experts, int c_slots)
{
    std::vector<int32_t> out;
    if (c_slots <= 0 || n_experts <= 0) return out;
    const int limit = std::min(c_slots, n_experts);
    std::vector<uint8_t> seen((size_t)n_experts, 0);
    for (int orig_e : prof) {
        if ((int)out.size() >= limit) break;
        int e = orig_e;
        if (has_remap && e >= 0 && e < n_orig) e = remap_data[(size_t)e];
        if (e >= 0 && e < n_experts && !seen[(size_t)e]) {
            seen[(size_t)e] = 1;
            out.push_back(e);
        }
    }
    for (int e = 0; e < n_experts && (int)out.size() < limit; ++e) {
        if (!seen[(size_t)e]) {
            seen[(size_t)e] = 1;
            out.push_back(e);
        }
    }
    return out;
}

static void test_profile_dedup() {
    PROP_CHECK(em_build_init_exps(nullptr, nullptr, 0, 0, 8).empty(), "n_experts=0 accepted");
    PROP_CHECK(em_build_init_exps(nullptr, nullptr, 0, 8, 0).empty(), "c_slots=0 accepted");

    // Duplicates / invalid profile entries filtered, remaining experts filled ascending.
    const std::vector<int> prof = {5, 5, 1, 99, -2, 3};
    const auto init = em_build_init_exps(&prof, nullptr, 8, 8, 6);
    const std::vector<int32_t> expect = {5, 1, 3, 0, 2, 4};
    PROP_CHECK(init == expect, "dedup/fill order mismatch (size=%zu)", init.size());

    // c_slots > n_experts clamps to a full permutation.
    const auto full = em_build_init_exps(nullptr, nullptr, 0, 5, 20);
    PROP_CHECK(full == (std::vector<int32_t>{0, 1, 2, 3, 4}), "c_slots clamp mismatch");

    std::mt19937 rng(1001);
    const int trials = 5000;
    for (int t = 0; t < trials; ++t) {
        const int n_experts = 1 + (int)(rng() % 192);
        const int n_orig    = 1 + (int)(rng() % 96);
        const int c_slots   = (int)(rng() % (unsigned)(n_experts + 8)) - 1;
        const int prof_len  = (int)(rng() % 40);
        std::vector<int32_t> remap_data((size_t)n_orig);
        for (int i = 0; i < n_orig; ++i) remap_data[(size_t)i] = (int32_t)(rng() % (unsigned)n_experts);
        const bool has_remap = (rng() & 1) != 0;

        std::vector<int> prof_ids;
        prof_ids.reserve((size_t)prof_len);
        for (int i = 0; i < prof_len; ++i) {
            const int pick = (int)(rng() % 5);
            if (pick == 0) prof_ids.push_back(-1 - (int)(rng() % 8));
            else if (pick == 1) prof_ids.push_back(n_orig + (int)(rng() % 16));
            else if (pick == 2) prof_ids.push_back((int)(rng() % (unsigned)n_orig));
            else prof_ids.push_back((int)(rng() % (unsigned)std::max(n_orig, n_experts)));
        }
        const std::vector<int> * prof_ptr = (prof_len == 0) ? nullptr : &prof_ids;
        const int32_t * remap_ptr = has_remap ? remap_data.data() : nullptr;

        const auto got = em_build_init_exps(prof_ptr, remap_ptr, n_orig, n_experts, c_slots);
        const auto exp = build_expected_init_exps(prof_ids, remap_data, has_remap, n_orig, n_experts, c_slots);
        PROP_CHECK(got == exp, "random preload mismatch at trial %d", t);

        std::vector<uint8_t> seen((size_t)n_experts, 0);
        for (int32_t e : got) {
            PROP_CHECK(e >= 0 && e < n_experts, "expert %d out of range", (int)e);
            PROP_CHECK(!seen[(size_t)e], "duplicate expert %d", (int)e);
            seen[(size_t)e] = 1;
        }
        const size_t want = (c_slots <= 0) ? 0u : (size_t)std::min(c_slots, n_experts);
        PROP_CHECK(got.size() == want, "size %zu != %zu", got.size(), want);
    }
    PROP_DONE("Profile dedup & remap preload", "%d random trials + edge cases exact", trials);
}

// ----------------------------------------------------------------------------
// 2. Guarded wave planner
// ----------------------------------------------------------------------------
static void test_wave_plan() {
    EmWavePlan wp = em_compute_wave_plan(1024, 256, 64, 64);
    PROP_CHECK(wp.unpinned_slots == 0 && wp.wave_size == 0 && !wp.single_wave, "all-pinned accepted");

    wp = em_compute_wave_plan(1024, 0, 64, 0);
    PROP_CHECK(wp.wave_size == 0 && !wp.single_wave, "n_experts=0 accepted");

    wp = em_compute_wave_plan(32, 256, 128, 0);
    PROP_CHECK(wp.unpinned_slots == 128 && wp.wave_size == 256 && wp.single_wave, "P<=unp must be single wave");

    wp = em_compute_wave_plan(256, 256, 128, 32);
    PROP_CHECK(wp.unpinned_slots == 96 && wp.wave_size == 96 && !wp.single_wave, "wave_size must be min(unp,256)");

    wp = em_compute_wave_plan(600, 512, 512, 0);
    PROP_CHECK(wp.unpinned_slots == 512 && wp.wave_size == 256 && !wp.single_wave, "wave_size must clamp to 256");

    std::mt19937 rng(2002);
    const int trials = 10000;
    for (int t = 0; t < trials; ++t) {
        const int cache_slots = (int)(rng() % 512);
        const int n_pinned    = (int)(rng() % (unsigned)(cache_slots + 5));
        const int n_experts   = (int)(rng() % 600);
        const int P           = (int)(rng() % 1024);
        const EmWavePlan w = em_compute_wave_plan(P, n_experts, cache_slots, n_pinned);
        const int unp = std::max(0, cache_slots - n_pinned);
        PROP_CHECK(w.unpinned_slots == unp, "unpinned mismatch");
        if (unp <= 0 || n_experts <= 0) {
            PROP_CHECK(w.wave_size == 0 && !w.single_wave, "invalid plan not static-only");
        } else if (P <= unp) {
            PROP_CHECK(w.single_wave && w.wave_size == n_experts, "single-wave plan mismatch");
        } else {
            PROP_CHECK(!w.single_wave && w.wave_size == std::min(unp, 256), "multi-wave plan mismatch");
        }
    }
    PROP_DONE("Guarded wave planner", "%d random plans satisfy invariants", trials);
}

// ----------------------------------------------------------------------------
// 3. LRU pinning prefix immutability & Direct-Cold overflow simulation
// ----------------------------------------------------------------------------
struct SimCache {
    int n_experts = 0;
    int cache_slots = 0;
    int n_pinned = 0;
    std::vector<int32_t> e2s;
    std::vector<int32_t> s2e;
    std::vector<uint64_t> stk;
    uint64_t tick = 0;

    SimCache(int ne, int slots, int pinned, const std::vector<int32_t> & initial)
        : n_experts(ne), cache_slots(slots), n_pinned(pinned),
          e2s((size_t)ne, -1), s2e((size_t)slots, -1), stk((size_t)slots, 0)
    {
        const int n = std::min<int>(slots, (int)initial.size());
        for (int s = 0; s < n; ++s) {
            const int32_t e = initial[(size_t)s];
            if (e < 0 || e >= ne || e2s[(size_t)e] >= 0) continue;
            e2s[(size_t)e] = s;
            s2e[(size_t)s] = e;
            stk[(size_t)s] = ++tick;
        }
    }

    // Mirrors em_lru_resolve_kernel / em_lru_resolve_decode_wave_kernel:
    // hit pass marks active slots, miss pass evicts only unpinned inactive slots,
    // otherwise encodes Direct-Cold overflow as -(expert + 1).
    std::vector<int32_t> resolve(const std::vector<int32_t> & req) {
        std::vector<int32_t> out(req.size(), -1);
        uint64_t active[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        auto mark = [&](int s) { if (s >= 0 && s < 512) active[s >> 6] |= (1ULL << (s & 63)); };
        auto is_active = [&](int s) { return s < 512 && ((active[s >> 6] >> (s & 63)) & 1ULL) != 0; };

        for (size_t u = 0; u < req.size(); ++u) {
            const int32_t e = req[u];
            const int32_t s = e2s[(size_t)e];
            if (s >= 0) {
                ++tick;
                stk[(size_t)s] = tick;
                out[u] = s;
                mark(s);
            }
        }
        for (size_t u = 0; u < req.size(); ++u) {
            if (out[u] >= 0) continue;
            const int32_t e = req[u];
            if (e2s[(size_t)e] >= 0) {
                out[u] = e2s[(size_t)e];
                mark(out[u]);
                continue;
            }
            int v = -1;
            uint64_t best_t = ~0ULL;
            for (int s = n_pinned; s < cache_slots; ++s) {
                if (is_active(s)) continue;
                const uint64_t t = stk[(size_t)s];
                if (v < 0 || t < best_t) { best_t = t; v = s; }
            }
            if (v < 0) {
                out[u] = -(e + 1); // Direct-Cold overflow, never evicts pinned/active
                continue;
            }
            ++tick;
            const int32_t old_e = s2e[(size_t)v];
            if (old_e >= 0) e2s[(size_t)old_e] = -1;
            s2e[(size_t)v] = e;
            e2s[(size_t)e] = v;
            stk[(size_t)v] = tick;
            out[u] = v;
            mark(v);
        }
        return out;
    }

    bool check_bijection() const {
        for (int e = 0; e < n_experts; ++e) {
            const int32_t s = e2s[(size_t)e];
            if (s != -1) {
                if (s < 0 || s >= cache_slots) return false;
                if (s2e[(size_t)s] != e) return false;
            }
        }
        for (int s = 0; s < cache_slots; ++s) {
            const int32_t e = s2e[(size_t)s];
            if (e != -1) {
                if (e < 0 || e >= n_experts) return false;
                if (e2s[(size_t)e] != s) return false;
            }
        }
        return true;
    }
};

static void test_lru_pinning_and_direct_cold() {
    // --- Pinned prefix immutability + active-set protection under random batches ---
    {
        const int ne = 64, slots = 32, pinned = 12;
        std::vector<int32_t> init(slots);
        for (int s = 0; s < slots; ++s) init[(size_t)s] = s;
        SimCache cache(ne, slots, pinned, init);
        const std::vector<int32_t> pinned_experts = cache.s2e;

        std::mt19937 rng(3003);
        for (int iter = 0; iter < 2000; ++iter) {
            const int P = 1 + (int)(rng() % 48);
            std::vector<int32_t> req((size_t)P);
            for (int i = 0; i < P; ++i) req[(size_t)i] = (int32_t)(rng() % (unsigned)ne);

            const auto out = cache.resolve(req);
            PROP_CHECK(cache.check_bijection(), "bijection broken at iter %d", iter);
            PROP_CHECK((int)out.size() == P, "output size mismatch");

            // Pinned prefix slots must never change.
            for (int s = 0; s < pinned; ++s) {
                PROP_CHECK(cache.s2e[(size_t)s] == pinned_experts[(size_t)s],
                    "pinned slot %d evicted at iter %d", s, iter);
            }
            // Every request resolved; positive slots map to the requested expert and were not evicted
            // later in the same call (active-set guard).
            for (int i = 0; i < P; ++i) {
                const int32_t e = req[(size_t)i];
                const int32_t s = out[(size_t)i];
                if (s >= 0) {
                    PROP_CHECK(s < slots, "slot OOB");
                    PROP_CHECK(cache.s2e[(size_t)s] == e, "active slot %d evicted in-call at iter %d", s, iter);
                    PROP_CHECK(cache.e2s[(size_t)e] == s, "e2s mismatch");
                } else {
                    PROP_CHECK(s == -(e + 1), "bad direct-cold encoding %d for e=%d", s, (int)e);
                    PROP_CHECK(cache.e2s[(size_t)e] == -1, "direct-cold expert still resident");
                }
            }
        }
    }

    // --- Direct-Cold overflow: more active cold experts than unpinned slots ---
    {
        const int ne = 20, slots = 8, pinned = 2;
        std::vector<int32_t> init = {0, 1, 2, 3, 4, 5, 6, 7};
        SimCache cache(ne, slots, pinned, init);
        std::vector<int32_t> req = {8, 9, 10, 11, 12, 13, 14, 15, 16, 17}; // 10 fresh experts, unp=6
        const auto out = cache.resolve(req);
        int pos = 0, neg = 0;
        for (size_t i = 0; i < req.size(); ++i) {
            if (out[i] >= 0) {
                ++pos;
                PROP_CHECK(out[i] >= pinned, "overflow evicted pinned slot");
                PROP_CHECK(cache.s2e[(size_t)out[i]] == req[i], "slot/expert mismatch");
            } else {
                ++neg;
                PROP_CHECK(out[i] == -(req[i] + 1), "bad overflow encoding");
            }
        }
        PROP_CHECK(pos == 6 && neg == 4, "expected 6 slots + 4 Direct-Cold, got %d + %d", pos, neg);
        PROP_CHECK(cache.s2e[0] == 0 && cache.s2e[1] == 1, "pinned prefix changed");
        PROP_CHECK(cache.check_bijection(), "overflow broke bijection");

        const EmWavePlan wp = em_compute_wave_plan((int)req.size(), ne, slots, pinned);
        PROP_CHECK(!wp.single_wave && wp.wave_size == 6, "wave planner mismatch for overflow case");
    }

    // --- Single-wave plan => zero Direct-Cold overflow for any request set of size <= unp ---
    {
        std::mt19937 rng(4004);
        for (int trial = 0; trial < 500; ++trial) {
            const int ne = 8 + (int)(rng() % 48);
            const int slots = 4 + (int)(rng() % 48);
            const int pinned = (int)(rng() % (unsigned)(slots + 1));
            const int unp = slots - pinned;
            if (unp <= 0) continue;
            std::vector<int32_t> init((size_t)slots, -1);
            for (int s = 0; s < slots; ++s) {
                if (s < ne && (rng() & 1)) init[(size_t)s] = s;
            }
            SimCache cache(ne, slots, pinned, init);
            const int P = 1 + (int)(rng() % (unsigned)unp);
            std::vector<int32_t> req((size_t)P);
            for (int i = 0; i < P; ++i) req[(size_t)i] = (int32_t)(rng() % (unsigned)ne);
            const EmWavePlan wp = em_compute_wave_plan(P, ne, slots, pinned);
            PROP_CHECK(wp.single_wave, "expected single wave");
            const auto out = cache.resolve(req);
            for (int32_t s : out) PROP_CHECK(s >= 0, "unexpected Direct-Cold under single-wave plan");
            PROP_CHECK(cache.check_bijection(), "single-wave bijection broken");
        }
    }

    // --- All slots pinned => every cold request Direct-Cold, no slot mutation ---
    {
        SimCache cache(16, 4, 4, {0, 1, 2, 3});
        const auto out = cache.resolve({0, 1, 4, 5, 2, 6});
        PROP_CHECK(out[0] == 0 && out[1] == 1 && out[4] == 2, "pinned hits wrong");
        PROP_CHECK(out[2] == -5 && out[3] == -6 && out[5] == -7, "pinned-only overflow encoding wrong");
        PROP_CHECK(cache.s2e == (std::vector<int32_t>{0, 1, 2, 3}), "pinned-only cache mutated");
    }
    PROP_DONE("LRU pinning & Direct-Cold overflow", "2000 random batches + overflow + single-wave no-overflow");
}

// ----------------------------------------------------------------------------
// 4. WHT128: reference, warp-shuffle + 2-LDS-stage simulation, involution
// ----------------------------------------------------------------------------
static constexpr float WHT128_SCALE = 0.08838834764831845f;

// Reference 7-stage LDS butterfly (mathematically identical to the old 14-barrier kernel).
static void wht128_ref(float * x, bool scale) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int i = 0; i < 128; i += 2 * step) {
            for (int j = 0; j < step; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + step];
                x[i + j]        = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    if (scale) {
        for (int i = 0; i < 128; ++i) x[i] *= WHT128_SCALE;
    }
}

// Simulates the fixed kernel: 5 warp-shuffle stages (1,2,4,8,16) + 2 LDS stages (32,64)
// using exactly the sign convention `(tid & step) ? (o - v) : (v + o)`.
static void wht128_shuffle_2stage(float * x, bool scale) {
    float v[128];
    memcpy(v, x, sizeof(v));
    for (int step = 1; step <= 16; step <<= 1) {
        float next[128];
        for (int tid = 0; tid < 128; ++tid) {
            const float o = v[tid ^ step];
            next[tid] = (tid & step) ? (o - v[tid]) : (v[tid] + o);
        }
        memcpy(v, next, sizeof(v));
    }
    float smem0[128], smem1[128];
    for (int tid = 0; tid < 128; ++tid) smem0[tid] = v[tid];
    float v32[128];
    for (int tid = 0; tid < 128; ++tid) {
        const float o = smem0[tid ^ 32];
        v32[tid] = (tid & 32) ? (o - v[tid]) : (v[tid] + o);
    }
    for (int tid = 0; tid < 128; ++tid) smem1[tid] = v32[tid];
    for (int tid = 0; tid < 128; ++tid) {
        const float o = smem1[tid ^ 64];
        const float v64 = (tid & 64) ? (o - v32[tid]) : (v32[tid] + o);
        x[tid] = scale ? (v64 * WHT128_SCALE) : v64;
    }
}

static int popcount7(int v) {
    int c = 0;
    while (v) { c += v & 1; v >>= 1; }
    return c;
}

static void test_wht128() {
    // Scale constant must be 1/sqrt(128).
    PROP_CHECK(std::fabs((double)WHT128_SCALE - 1.0 / std::sqrt(128.0)) < 1e-7, "bad WHT128 scale");

    std::mt19937 rng(6006);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float max_ref_diff = 0.0f;
    float max_naive_diff = 0.0f;
    float max_inv_diff = 0.0f;
    float max_raw_inv_diff = 0.0f;

    for (int trial = 0; trial < 64; ++trial) {
        float x0[128];
        for (int i = 0; i < 128; ++i) x0[i] = nd(rng);

        // 2-stage shuffle butterfly vs 7-stage reference (normalized output)
        float a[128], b[128];
        memcpy(a, x0, sizeof(a));
        memcpy(b, x0, sizeof(b));
        wht128_ref(a, true);
        wht128_shuffle_2stage(b, true);
        for (int i = 0; i < 128; ++i) {
            max_ref_diff = std::max(max_ref_diff, std::fabs(a[i] - b[i]));
        }

        // Exactness vs naive O(128^2) sign matrix H[i,j] = (-1)^popcount(i & j)
        double naive[128];
        for (int i = 0; i < 128; ++i) {
            double sum = 0.0;
            for (int j = 0; j < 128; ++j) {
                const double xj = (double)x0[j];
                sum += (popcount7(i & j) & 1) ? -xj : xj;
            }
            naive[i] = sum * (double)WHT128_SCALE;
        }
        for (int i = 0; i < 128; ++i) {
            max_naive_diff = std::max(max_naive_diff, (float)std::fabs((double)b[i] - naive[i]));
        }

        // Normalized involution: WHT(WHT(x)) == x
        float c[128];
        memcpy(c, x0, sizeof(c));
        wht128_ref(c, true);
        wht128_ref(c, true);
        for (int i = 0; i < 128; ++i) {
            max_inv_diff = std::max(max_inv_diff, std::fabs(c[i] - x0[i]));
        }

        // Raw (unscaled) involution: WHT(WHT(x)) == 128 * x
        float d[128];
        memcpy(d, x0, sizeof(d));
        wht128_ref(d, false);
        wht128_ref(d, false);
        for (int i = 0; i < 128; ++i) {
            max_raw_inv_diff = std::max(max_raw_inv_diff, std::fabs(d[i] - 128.0f * x0[i]) / 128.0f);
        }
    }

    // Multi-block independence: K=512, each 128-block transformed independently.
    {
        float blocks[512], ref[512];
        for (int i = 0; i < 512; ++i) blocks[i] = ref[i] = nd(rng);
        for (int base = 0; base < 512; base += 128) {
            wht128_shuffle_2stage(blocks + base, true);
            wht128_ref(ref + base, true);
        }
        for (int i = 0; i < 512; ++i) {
            max_ref_diff = std::max(max_ref_diff, std::fabs(blocks[i] - ref[i]));
        }
    }

    PROP_CHECK(max_ref_diff < 1e-5f, "shuffle 2-stage vs 7-stage reference diff %.3e", max_ref_diff);
    PROP_CHECK(max_naive_diff < 1e-4f, "shuffle 2-stage vs naive sign matrix diff %.3e", max_naive_diff);
    PROP_CHECK(max_inv_diff < 1e-5f, "normalized WHT128 involution diff %.3e", max_inv_diff);
    PROP_CHECK(max_raw_inv_diff < 1e-5f, "raw WHT128 involution/128 diff %.3e", max_raw_inv_diff);
    PROP_DONE("WHT128 involution & 2-stage butterfly", "ref=%.2e naive=%.2e inv=%.2e raw_inv=%.2e",
        max_ref_diff, max_naive_diff, max_inv_diff, max_raw_inv_diff);
}


// ----------------------------------------------------------------------------
// 5. Track B: BT=64 tiles, kp_idx bijection & 2-pass staging planner
// ----------------------------------------------------------------------------
struct HostTileSim {
    std::vector<uint32_t> pairs;
    std::vector<uint32_t> tile_x;
    std::vector<uint32_t> tile_y;
    std::vector<int32_t>  exp_cnt;
    int num_tiles = 0;
};

static HostTileSim sim_build_tiles64(
    const std::vector<int32_t> & ids, int n_tok, int n_used, int n_exp, int64_t ids_nb1)
{
    HostTileSim out;
    out.exp_cnt.assign((size_t)n_exp, 0);
    const int P = n_tok * n_used;
    std::vector<int32_t> clamped((size_t)P);
    for (int tok = 0; tok < n_tok; ++tok) {
        for (int slot = 0; slot < n_used; ++slot) {
            int e = ids[(size_t)tok * (size_t)ids_nb1 + (size_t)slot];
            if (e < 0 || e >= n_exp) e = 0;
            clamped[(size_t)tok * (size_t)n_used + (size_t)slot] = e;
            out.exp_cnt[(size_t)e]++;
        }
    }
    std::vector<int> off((size_t)n_exp, 0), toff((size_t)n_exp, 0);
    int ap = 0, at = 0;
    for (int e = 0; e < n_exp; ++e) {
        const int c = out.exp_cnt[(size_t)e];
        off[(size_t)e] = ap;
        toff[(size_t)e] = at;
        ap += c;
        at += (c + 63) >> 6;
    }
    out.num_tiles = at;
    out.pairs.assign((size_t)P, 0);
    out.tile_x.assign((size_t)at, 0);
    out.tile_y.assign((size_t)at, 0);
    std::vector<int> cursor = off;
    for (int tok = 0; tok < n_tok; ++tok) {
        for (int slot = 0; slot < n_used; ++slot) {
            const int e = clamped[(size_t)tok * (size_t)n_used + (size_t)slot];
            out.pairs[(size_t)cursor[(size_t)e]++] = ((uint32_t)tok << 8) | (uint32_t)slot;
        }
    }
    for (int e = 0; e < n_exp; ++e) {
        const int st = off[(size_t)e], cnt = out.exp_cnt[(size_t)e], tb = toff[(size_t)e];
        for (int j = 0; j < cnt; j += 64) {
            const int c = (cnt - j < 64) ? (cnt - j) : 64;
            const int idx = tb + (j >> 6);
            out.tile_x[(size_t)idx] = ((uint32_t)e << 7) | (uint32_t)c;
            out.tile_y[(size_t)idx] = (uint32_t)(st + j);
        }
    }
    return out;
}

static bool check_tiles64(
    const std::vector<int32_t> & ids, int n_tok, int n_used, int n_exp, int64_t ids_nb1,
    const HostTileSim & t)
{
    if (t.exp_cnt.size() != (size_t)n_exp) return false;
    const int P = n_tok * n_used;
    std::vector<int32_t> clamped((size_t)P);
    std::vector<int> want_cnt((size_t)n_exp, 0);
    for (int tok = 0; tok < n_tok; ++tok) {
        for (int slot = 0; slot < n_used; ++slot) {
            int e = ids[(size_t)tok * (size_t)ids_nb1 + (size_t)slot];
            if (e < 0 || e >= n_exp) e = 0;
            clamped[(size_t)tok * (size_t)n_used + (size_t)slot] = e;
            want_cnt[(size_t)e]++;
        }
    }
    int want_tiles = 0;
    for (int e = 0; e < n_exp; ++e) {
        if (t.exp_cnt[(size_t)e] != want_cnt[(size_t)e]) return false;
        want_tiles += (want_cnt[(size_t)e] + 63) >> 6;
    }
    if (t.num_tiles != want_tiles || (int)t.tile_x.size() != want_tiles ||
        (int)t.tile_y.size() != want_tiles || (int)t.pairs.size() != P) return false;
    std::vector<int> tile_cursor((size_t)n_exp, 0);
    std::vector<uint8_t> seen((size_t)P, 0);
    std::vector<int> exp_off((size_t)n_exp, 0);
    {
        int ap = 0;
        for (int e = 0; e < n_exp; ++e) { exp_off[(size_t)e] = ap; ap += want_cnt[(size_t)e]; }
    }
    for (int idx = 0; idx < want_tiles; ++idx) {
        const uint32_t x = t.tile_x[(size_t)idx], y = t.tile_y[(size_t)idx];
        if (x & 0x80000000u) return false;
        const int e = (int)((x & 0x7FFFFFFFu) >> 7);
        const int c = (int)(x & 0x7Fu);
        if (e < 0 || e >= n_exp || c < 1 || c > 64) return false;
        if (y != (uint32_t)(exp_off[(size_t)e] + (tile_cursor[(size_t)e] << 6))) return false;
        if (c != std::min(64, want_cnt[(size_t)e] - (tile_cursor[(size_t)e] << 6))) return false;
        tile_cursor[(size_t)e]++;
        for (int j = 0; j < c; ++j) {
            const uint32_t pr = t.pairs[(size_t)y + (size_t)j];
            const int tok = (int)(pr >> 8), slot = (int)(pr & 0xFFu);
            if (tok < 0 || tok >= n_tok || slot < 0 || slot >= n_used) return false;
            if (clamped[(size_t)tok * (size_t)n_used + (size_t)slot] != e) return false;
            const size_t key = (size_t)tok * (size_t)n_used + (size_t)slot;
            if (seen[key]) return false;
            seen[key] = 1;
        }
    }
    for (int e = 0; e < n_exp; ++e) {
        if (tile_cursor[(size_t)e] != ((want_cnt[(size_t)e] + 63) >> 6)) return false;
    }
    for (int p = 0; p < P; ++p) if (!seen[(size_t)p]) return false;
    return true;
}

struct HostStageSim {
    std::vector<int32_t> pref;
    std::vector<int32_t> stage_exp;
    std::vector<int32_t> stage_slot;
    int n_stage = 0;
};

static HostStageSim sim_stage_plan(
    const std::vector<int32_t> & e2s, const std::vector<int32_t> & exp_cnt,
    int n_exp, int stage_cap, std::mt19937 & rng)
{
    HostStageSim out;
    out.pref = e2s;
    if (stage_cap > 0) {
        out.stage_exp.assign((size_t)stage_cap, -1);
        out.stage_slot.assign((size_t)stage_cap, -1);
    }
    int claimed = 0;
    auto try_claim = [&](int e) {
        const int s = claimed++;
        if (s < stage_cap) {
            out.stage_exp[(size_t)s] = e;
            out.stage_slot[(size_t)s] = s;
            out.pref[(size_t)e] = -(s + 2);
        }
    };
    std::vector<int> pass1, pass2;
    for (int e = 0; e < n_exp; ++e) {
        if (e2s[(size_t)e] == -1 && exp_cnt[(size_t)e] > 128) pass1.push_back(e);
    }
    std::shuffle(pass1.begin(), pass1.end(), rng);
    for (int e : pass1) try_claim(e);
    for (int e = 0; e < n_exp; ++e) {
        if (out.pref[(size_t)e] == -1 && exp_cnt[(size_t)e] > 64) pass2.push_back(e);
    }
    std::shuffle(pass2.begin(), pass2.end(), rng);
    for (int e : pass2) try_claim(e);
    out.n_stage = std::min(claimed, stage_cap);
    return out;
}

static bool check_stage_sim(
    const std::vector<int32_t> & e2s, const std::vector<int32_t> & exp_cnt,
    int n_exp, int stage_cap, const HostStageSim & s)
{
    if ((int)s.pref.size() != n_exp) return false;
    if (s.n_stage < 0 || s.n_stage > stage_cap) return false;
    if (stage_cap > 0 && ((int)s.stage_exp.size() != stage_cap || (int)s.stage_slot.size() != stage_cap)) return false;
    int high = 0, low = 0;
    for (int e = 0; e < n_exp; ++e) {
        if (e2s[(size_t)e] != -1) continue;
        if (exp_cnt[(size_t)e] > 128) high++;
        else if (exp_cnt[(size_t)e] > 64) low++;
    }
    const int expect_staged = std::min(stage_cap, high + low);
    if (s.n_stage != expect_staged) return false;

    std::vector<uint8_t> exp_seen((size_t)n_exp, 0);
    int staged_count = 0;
    for (int e = 0; e < n_exp; ++e) {
        const int32_t pe = s.pref[(size_t)e];
        if (e2s[(size_t)e] >= 0) {
            if (pe != e2s[(size_t)e]) return false;
            continue;
        }
        if (exp_cnt[(size_t)e] <= 64) {
            if (pe != -1) return false;
            continue;
        }
        if (pe == -1) continue;
        if (pe > -1) return false;
        const int slot = -(pe + 2);
        if (slot < 0 || slot >= s.n_stage || slot >= stage_cap) return false;
        if (s.stage_exp[(size_t)slot] != e || s.stage_slot[(size_t)slot] != slot) return false;
        if (exp_seen[(size_t)e]) return false;
        exp_seen[(size_t)e] = 1;
        staged_count++;
        if (stage_cap <= high && exp_cnt[(size_t)e] <= 128) return false;
    }
    if (staged_count != s.n_stage) return false;
    for (int slot = 0; slot < s.n_stage; ++slot) {
        const int e = s.stage_exp[(size_t)slot];
        if (e < 0 || e >= n_exp || s.stage_slot[(size_t)slot] != slot) return false;
        if (s.pref[(size_t)e] != -(slot + 2)) return false;
        if (e2s[(size_t)e] != -1 || exp_cnt[(size_t)e] <= 64) return false;
        if (stage_cap > high && high > 0) {
            if (exp_cnt[(size_t)e] <= 128) {
                for (int ee = 0; ee < n_exp; ++ee) {
                    if (e2s[(size_t)ee] == -1 && exp_cnt[(size_t)ee] > 128 && s.pref[(size_t)ee] >= -1) return false;
                }
            }
        }
    }
    return true;
}

static void test_gemm_2d_tile_and_stage_plan() {
    // kp_idx = (p>>1)*8 + q*2 + (p&1) must be a bijection on 0..31.
    {
        bool seen[32] = {};
        int count = 0;
        for (int q = 0; q < 4; ++q) {
            for (int p = 0; p < 8; ++p) {
                const int kp = (p >> 1) * 8 + q * 2 + (p & 1);
                PROP_CHECK(kp >= 0 && kp < 32 && !seen[kp], "kp_idx not bijective: kp=%d", kp);
                seen[kp] = true;
                count++;
            }
        }
        PROP_CHECK(count == 32, "kp_idx count %d != 32", count);
        for (int kp = 0; kp < 32; ++kp) PROP_CHECK(seen[kp], "kp_idx missing %d", kp);
    }

    // Explicit cnt = 1..64 for every expert (BT=64 single-tile boundary).
    {
        const int n_exp = 64;
        std::vector<int32_t> ids;
        int tok = 0;
        for (int e = 0; e < n_exp; ++e) {
            for (int k = 0; k <= e; ++k) ids.push_back(e);
            tok += e + 1;
        }
        const HostTileSim sim = sim_build_tiles64(ids, tok, 1, n_exp, 1);
        PROP_CHECK(check_tiles64(ids, tok, 1, n_exp, 1, sim), "BT64 cnt=1..64 tile packing mismatch");
        PROP_CHECK(sim.num_tiles == n_exp, "BT64 cnt=1..64 num_tiles %d", sim.num_tiles);
        for (int e = 0; e < n_exp; ++e) {
            PROP_CHECK(sim.exp_cnt[(size_t)e] == e + 1, "exp_cnt mismatch e=%d", e);
            const uint32_t x = sim.tile_x[(size_t)e];
            PROP_CHECK((int)(x & 0x7Fu) == e + 1 && (int)((x & 0x7FFFFFFFu) >> 7) == e,
                "single tile packing mismatch e=%d x=%u", e, x);
        }
    }

    // n_exp = 512 with cnt=64 on every expert (worst-case mask/field packing).
    {
        const int n_exp = 512;
        std::vector<int32_t> ids;
        ids.reserve((size_t)n_exp * 64);
        for (int e = 0; e < n_exp; ++e) {
            for (int k = 0; k < 64; ++k) ids.push_back(e);
        }
        const int tok = (int)ids.size();
        const HostTileSim sim = sim_build_tiles64(ids, tok, 1, n_exp, 1);
        PROP_CHECK(check_tiles64(ids, tok, 1, n_exp, 1, sim), "BT64 n_exp=512 tile packing mismatch");
        PROP_CHECK(sim.num_tiles == n_exp, "BT64 n_exp=512 num_tiles %d", sim.num_tiles);
        const uint32_t x511 = sim.tile_x[511];
        PROP_CHECK((int)((x511 & 0x7FFFFFFFu) >> 7) == 511 && (int)(x511 & 0x7Fu) == 64,
            "BT64 e=511 cnt=64 packing failed: %u", x511);
    }

    // Random distributions, OOB clamping, multiple slots & multi-tile experts.
    {
        std::mt19937 rng(7007);
        for (int trial = 0; trial < 40; ++trial) {
            const int n_exp = 1 + (int)(rng() % 512);
            const int n_used = 1 + (int)(rng() % 8);
            const int n_tok = (int)(rng() % 600);
            const int64_t nb1 = n_used + (int64_t)(rng() % 4);
            std::vector<int32_t> ids((size_t)n_tok * (size_t)nb1, 123456);
            for (int tok = 0; tok < n_tok; ++tok) {
                for (int slot = 0; slot < n_used; ++slot) {
                    const int pick = (int)(rng() % 10);
                    int e;
                    if (pick == 0) e = -1 - (int)(rng() % 7);
                    else if (pick == 1) e = n_exp + (int)(rng() % 11);
                    else if (pick == 2) e = 0;
                    else e = (int)(rng() % (unsigned)n_exp);
                    ids[(size_t)tok * (size_t)nb1 + (size_t)slot] = e;
                }
            }
            const HostTileSim sim = sim_build_tiles64(ids, n_tok, n_used, n_exp, nb1);
            PROP_CHECK(check_tiles64(ids, n_tok, n_used, n_exp, nb1, sim),
                "BT64 random tile invariants failed trial %d", trial);
        }
    }

    // Priority staging: cnt > 128 first, then > 64, <= 64 stays Direct-Cold (-1), hot stays >= 0.
    {
        std::mt19937 rng(8008);
        const std::vector<int32_t> e2s = {0, 1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        const std::vector<int32_t> cnt = {200, 10, 70, 200, 129, 128, 65, 64, 1, 0, 100, 126};
        const int n_exp = (int)e2s.size();
        for (int cap : {0, 1, 2, 3, 4, 5, 6, 7, 8, 20}) {
            for (int rep = 0; rep < 20; ++rep) {
                const HostStageSim sim = sim_stage_plan(e2s, cnt, n_exp, cap, rng);
                PROP_CHECK(check_stage_sim(e2s, cnt, n_exp, cap, sim),
                    "staging invariants failed cap=%d rep=%d", cap, rep);
                for (int e = 0; e < 3; ++e) PROP_CHECK(sim.pref[(size_t)e] == e2s[(size_t)e], "hot expert modified");
                for (int e : {7, 8, 9}) PROP_CHECK(sim.pref[(size_t)e] == -1, "cnt<=64 staged");
                if (cap <= 2) {
                    for (int e = 0; e < n_exp; ++e) {
                        if (sim.pref[(size_t)e] <= -2) PROP_CHECK(cnt[(size_t)e] > 128, "low priority staged before high");
                    }
                } else {
                    for (int e : {3, 4}) PROP_CHECK(sim.pref[(size_t)e] <= -2, "high priority not staged");
                }
                PROP_CHECK(sim.n_stage == std::min(cap, 6), "expected min(cap, 6) staged, got %d cap=%d", sim.n_stage, cap);
            }
        }
    }

    // Random staging distributions: sentinel bijection, cap honored, priority preserved.
    {
        std::mt19937 rng(9009);
        for (int trial = 0; trial < 300; ++trial) {
            const int n_exp = 1 + (int)(rng() % 512);
            std::vector<int32_t> e2s((size_t)n_exp), cnt((size_t)n_exp);
            for (int e = 0; e < n_exp; ++e) {
                e2s[(size_t)e] = (rng() % 5 == 0) ? (int32_t)(rng() % 1000) : -1;
                cnt[(size_t)e] = (int32_t)(rng() % 260);
            }
            const int cap = (int)(rng() % (unsigned)(n_exp + 8));
            const HostStageSim sim = sim_stage_plan(e2s, cnt, n_exp, cap, rng);
            PROP_CHECK(check_stage_sim(e2s, cnt, n_exp, cap, sim),
                "random staging invariants failed trial %d cap=%d n_exp=%d", trial, cap, n_exp);
            for (int slot = 0; slot < sim.n_stage; ++slot) {
                const int e = sim.stage_exp[(size_t)slot];
                PROP_CHECK(sim.pref[(size_t)e] == -(slot + 2), "sentinel not bijective");
            }
        }
    }
    PROP_DONE("BT=64 tiles, kp bijection & staging", "explicit n_exp=512/cnt=1..64 + randomized priority/cap");
}

// ----------------------------------------------------------------------------
// 6. Track B: 16-weight g16 decode parity vs 32-weight EmCodec chunk formulas
// ----------------------------------------------------------------------------
static uint16_t h_f2h_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t man = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        uint32_t m = (man | 0x800000u) >> (14 - exp);
        return (uint16_t)(sign | (m >> 1) | (m & 1));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t h = (uint32_t)exp << 10 | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

static uint32_t h_pack_h16(uint32_t lo, uint32_t hi) {
    return (lo & 0xFFFFu) | (hi << 16);
}

static uint32_t h_f2_h2_u32(int a, int b) {
    return (uint32_t)h_f2h_bits((float)a) | ((uint32_t)h_f2h_bits((float)b) << 16);
}

static uint32_t h_rd(const std::vector<uint8_t> & b, size_t off, int bytes) {
    uint32_t v = 0;
    for (int i = 0; i < bytes; ++i) v |= (uint32_t)b[off + (size_t)i] << (8 * i);
    return v;
}

struct HFmt {
    uint32_t id;
    int lo_div, hi_div, sc_div;
    int lut_n, lut_elem;
};

struct HFmtBuf {
    HFmt d;
    int E = 0, N = 0, K = 0;
    std::vector<uint8_t> lo, hi, lut;
};

static HFmtBuf make_hfmt_buf(const HFmt & d, int E, int N, int K, std::mt19937 & rng) {
    HFmtBuf b;
    b.d = d; b.E = E; b.N = N; b.K = K;
    const size_t rows = (size_t)E * (size_t)N;
    b.lo.resize(rows * (size_t)(K / d.lo_div));
    if (d.hi_div) b.hi.resize(rows * (size_t)(K / d.hi_div));
    if (d.lut_n) b.lut.resize((size_t)E * (size_t)d.lut_n * (size_t)d.lut_elem);
    for (auto & v : b.lo) v = (uint8_t)(rng() & 0xFFu);
    for (auto & v : b.hi) v = (uint8_t)(rng() & 0xFFu);
    for (auto & v : b.lut) v = (uint8_t)(rng() & 0xFFu);
    return b;
}

static uint32_t h_lut16(const HFmtBuf & b, int e, int idx) {
    const int n = b.d.lut_n;
    return h_rd(b.lut, ((size_t)e * (size_t)n + (size_t)idx) * 2u, 2);
}

static uint32_t h_lut32(const HFmtBuf & b, int e, int idx) {
    const int n = b.d.lut_n;
    return h_rd(b.lut, ((size_t)e * (size_t)n + (size_t)idx) * 4u, 4);
}

static void h_build_s_lut(const HFmtBuf & b, int e, uint32_t s_lut[64]) {
    for (int i = 0; i < 64; ++i) s_lut[i] = 0;
    if (!b.d.lut_n) return;
    for (int i = 0; i < b.d.lut_n && i < 64; ++i) {
        s_lut[i] = (b.d.lut_elem == 2) ? h_lut16(b, e, i) : h_lut32(b, e, i);
    }
}

static void h_decode_ref32(const HFmtBuf & b, int e, int row, int c32, uint32_t out[16]) {
    const int N = b.N, K = b.K;
    const size_t row_idx = (size_t)e * (size_t)N + (size_t)row;
    const HFmt & d = b.d;
    auto rdlo = [&](size_t off, int bytes) { return h_rd(b.lo, off, bytes); };
    auto rdhi = [&](size_t off, int bytes) { return h_rd(b.hi, off, bytes); };
    if (d.id == 3) { // Q4
        const size_t base = row_idx * (size_t)(K / d.lo_div) + (size_t)c32 * 16u;
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = rdlo(base + (size_t)w * 4u, 4);
            for (int p = 0; p < 4; ++p) {
                out[w * 4 + p] = h_pack_h16(h_lut16(b, e, (int)((v >> (p * 8)) & 0xFu)),
                                            h_lut16(b, e, (int)((v >> (p * 8 + 4)) & 0xFu)));
            }
        }
    } else if (d.id == 4) { // Q3
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c32 * 8u;
        const size_t hb = row_idx * (size_t)(K / d.hi_div) + (size_t)c32 * 4u;
        const uint32_t lx = rdlo(lb, 4), ly = rdlo(lb + 4u, 4), hi = rdhi(hb, 4);
        for (int w = 0; w < 4; ++w) {
            const uint32_t lw = (w < 2) ? lx : ly;
            const int lsb = (w & 1) * 16, hsb = w * 8;
            for (int p = 0; p < 4; ++p) {
                const uint32_t i0 = ((lw >> (lsb + p * 4)) & 3u) | (((hi >> (hsb + p * 2)) & 1u) << 2);
                const uint32_t i1 = ((lw >> (lsb + p * 4 + 2)) & 3u) | (((hi >> (hsb + p * 2 + 1)) & 1u) << 2);
                out[w * 4 + p] = h_pack_h16(h_lut16(b, e, (int)i0), h_lut16(b, e, (int)i1));
            }
        }
    } else if (d.id == 8) { // Q5
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c32 * 16u;
        const size_t hb = row_idx * (size_t)(K / d.hi_div) + (size_t)c32 * 4u;
        const uint32_t hi = rdhi(hb, 4);
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = rdlo(lb + (size_t)w * 4u, 4);
            const int hbits = w * 8;
            for (int p = 0; p < 4; ++p) {
                const uint32_t i0 = ((v >> (p * 8)) & 0xFu) | (((hi >> (hbits + p * 2)) & 1u) << 4);
                const uint32_t i1 = ((v >> (p * 8 + 4)) & 0xFu) | (((hi >> (hbits + p * 2 + 1)) & 1u) << 4);
                out[w * 4 + p] = h_pack_h16(h_lut16(b, e, (int)i0), h_lut16(b, e, (int)i1));
            }
        }
    } else if (d.id == 9) { // Q6
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c32 * 16u;
        const size_t hb = row_idx * (size_t)(K / d.hi_div) + (size_t)c32 * 8u;
        const uint32_t hx = rdhi(hb, 4), hy = rdhi(hb + 4u, 4);
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = rdlo(lb + (size_t)w * 4u, 4);
            const uint32_t hw = (w < 2) ? hx : hy;
            const int hbits = (w & 1) * 16;
            for (int p = 0; p < 4; ++p) {
                const uint32_t i0 = ((v >> (p * 8)) & 0xFu) | (((hw >> (hbits + p * 4)) & 3u) << 4);
                const uint32_t i1 = ((v >> (p * 8 + 4)) & 0xFu) | (((hw >> (hbits + p * 4 + 2)) & 3u) << 4);
                out[w * 4 + p] = h_pack_h16(h_lut16(b, e, (int)i0), h_lut16(b, e, (int)i1));
            }
        }
    } else if (d.id == 10) { // Q8
        const size_t base = row_idx * (size_t)K + (size_t)c32 * 32u;
        uint32_t qw[8];
        for (int w = 0; w < 8; ++w) qw[w] = rdlo(base + (size_t)w * 4u, 4);
        auto i8 = [](uint32_t x, int i) { return (int)(int8_t)((x >> (i * 8)) & 0xFFu); };
        for (int w = 0; w < 4; ++w) {
            const uint32_t wa = qw[w * 2], wb = qw[w * 2 + 1];
            out[w * 4 + 0] = h_f2_h2_u32(i8(wa, 0), i8(wa, 1));
            out[w * 4 + 1] = h_f2_h2_u32(i8(wa, 2), i8(wa, 3));
            out[w * 4 + 2] = h_f2_h2_u32(i8(wb, 0), i8(wb, 1));
            out[w * 4 + 3] = h_f2_h2_u32(i8(wb, 2), i8(wb, 3));
        }
    } else if (d.id == 5) { // 2D-K32
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c32 * 8u;
        const size_t hb = row_idx * (size_t)(K / d.hi_div) + (size_t)c32 * 2u;
        const uint32_t lx = rdlo(lb, 4), ly = rdlo(lb + 4u, 4), hi = rdhi(hb, 2);
        for (int w = 0; w < 4; ++w) {
            const uint32_t lw = (w < 2) ? lx : ly;
            const int lsb = (w & 1) * 16, hsb = w * 4;
            for (int p = 0; p < 4; ++p) {
                const uint32_t idx = ((lw >> (lsb + p * 4)) & 0xFu) | (((hi >> (hsb + p)) & 1u) << 4);
                out[w * 4 + p] = h_lut32(b, e, (int)idx);
            }
        }
    } else if (d.id == 6) { // 2D-K16
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c32 * 8u;
        const uint32_t lx = rdlo(lb, 4), ly = rdlo(lb + 4u, 4);
        for (int w = 0; w < 4; ++w) {
            const uint32_t lw = (w < 2) ? lx : ly;
            const int lsb = (w & 1) * 16;
            for (int p = 0; p < 4; ++p) {
                out[w * 4 + p] = h_lut32(b, e, (int)((lw >> (lsb + p * 4)) & 0xFu));
            }
        }
    } else { // 2D-K8 (id 7)
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c32 * 4u;
        const size_t hb = row_idx * (size_t)(K / d.hi_div) + (size_t)c32 * 2u;
        const uint32_t lo = rdlo(lb, 4), hi = rdhi(hb, 2);
        for (int w = 0; w < 4; ++w) {
            const int lsb = w * 8, hsb = w * 4;
            for (int p = 0; p < 4; ++p) {
                const uint32_t idx = ((lo >> (lsb + p * 2)) & 3u) | (((hi >> (hsb + p)) & 1u) << 2);
                out[w * 4 + p] = h_lut32(b, e, (int)idx);
            }
        }
    }
}

static void h_decode_g16(const HFmtBuf & b, int e, int row, int c16,
                         const uint32_t s_lut[64], uint32_t out[8]) {
    const int N = b.N, K = b.K;
    const size_t row_idx = (size_t)e * (size_t)N + (size_t)row;
    const HFmt & d = b.d;
    auto rdlo = [&](size_t off, int bytes) { return h_rd(b.lo, off, bytes); };
    auto rdhi = [&](size_t off, int bytes) { return h_rd(b.hi, off, bytes); };
    if (d.id == 3) { // Q4
        const size_t off = row_idx * (size_t)(K / d.lo_div) + (size_t)c16 * 8u;
        const uint32_t w0 = rdlo(off, 4), w1 = rdlo(off + 4u, 4);
        const uint32_t words[2] = { w0, w1 };
        for (int p = 0; p < 8; ++p) {
            const uint32_t byte = (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
            out[p] = h_pack_h16(s_lut[byte & 0xFu], s_lut[byte >> 4]);
        }
    } else if (d.id == 4) { // Q3
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c16 * 4u;
        const size_t hb = row_idx * (size_t)(K / d.hi_div) + (size_t)c16 * 2u;
        const uint32_t lo = rdlo(lb, 4), hi = rdhi(hb, 2);
        for (int p = 0; p < 8; ++p) {
            const uint32_t i0 = ((lo >> (p * 4)) & 3u) | (((hi >> (p * 2)) & 1u) << 2);
            const uint32_t i1 = ((lo >> (p * 4 + 2)) & 3u) | (((hi >> (p * 2 + 1)) & 1u) << 2);
            out[p] = h_pack_h16(s_lut[i0], s_lut[i1]);
        }
    } else if (d.id == 8) { // Q5
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c16 * 8u;
        const size_t hb = row_idx * (size_t)(K / d.hi_div) + (size_t)c16 * 2u;
        const uint32_t w0 = rdlo(lb, 4), w1 = rdlo(lb + 4u, 4), hi = rdhi(hb, 2);
        const uint32_t words[2] = { w0, w1 };
        for (int p = 0; p < 8; ++p) {
            const uint32_t byte = (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
            const uint32_t i0 = (byte & 0xFu) | (((hi >> (p * 2)) & 1u) << 4);
            const uint32_t i1 = (byte >> 4)   | (((hi >> (p * 2 + 1)) & 1u) << 4);
            out[p] = h_pack_h16(s_lut[i0], s_lut[i1]);
        }
    } else if (d.id == 9) { // Q6
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c16 * 8u;
        const size_t hb = row_idx * (size_t)(K / d.hi_div) + (size_t)c16 * 4u;
        const uint32_t w0 = rdlo(lb, 4), w1 = rdlo(lb + 4u, 4), hi = rdhi(hb, 4);
        const uint32_t words[2] = { w0, w1 };
        for (int p = 0; p < 8; ++p) {
            const uint32_t byte = (words[p >> 2] >> ((p & 3) * 8)) & 0xFFu;
            const uint32_t i0 = (byte & 0xFu) | (((hi >> (p * 4)) & 3u) << 4);
            const uint32_t i1 = (byte >> 4)   | (((hi >> (p * 4 + 2)) & 3u) << 4);
            out[p] = h_pack_h16(s_lut[i0], s_lut[i1]);
        }
    } else if (d.id == 10) { // Q8
        const size_t off = row_idx * (size_t)K + (size_t)c16 * 16u;
        uint32_t words[4];
        for (int w = 0; w < 4; ++w) words[w] = rdlo(off + (size_t)w * 4u, 4);
        auto i8 = [](uint32_t x, int i) { return (int)(int8_t)((x >> (i * 8)) & 0xFFu); };
        for (int p = 0; p < 8; ++p) {
            const uint32_t w = words[p >> 1];
            const int b0 = (p & 1) * 2;
            out[p] = h_f2_h2_u32(i8(w, b0), i8(w, b0 + 1));
        }
    } else if (d.id == 5) { // 2D-K32
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c16 * 4u;
        const size_t hb = row_idx * (size_t)(K / d.hi_div) + (size_t)c16;
        const uint32_t lo = rdlo(lb, 4), hi = rdhi(hb, 1);
        for (int p = 0; p < 8; ++p) {
            out[p] = s_lut[((lo >> (p * 4)) & 0xFu) | (((hi >> p) & 1u) << 4)];
        }
    } else if (d.id == 6) { // 2D-K16
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c16 * 4u;
        const uint32_t lo = rdlo(lb, 4);
        for (int p = 0; p < 8; ++p) out[p] = s_lut[(lo >> (p * 4)) & 0xFu];
    } else { // 2D-K8 (id 7)
        const size_t lb = row_idx * (size_t)(K / d.lo_div) + (size_t)c16 * 2u;
        const size_t hb = row_idx * (size_t)(K / d.hi_div) + (size_t)c16;
        const uint32_t lo = rdlo(lb, 2), hi = rdhi(hb, 1);
        for (int p = 0; p < 8; ++p) {
            out[p] = s_lut[((lo >> (p * 2)) & 3u) | (((hi >> p) & 1u) << 2)];
        }
    }
}

static void test_gemm_2d_format_decode_parity() {
    const HFmt fmts[8] = {
        { 3, 2, 0,  64, 16, 2 }, // Q4
        { 4, 4, 8,  64,  8, 2 }, // Q3
        { 8, 2, 8,  64, 32, 2 }, // Q5
        { 9, 2, 4,  64, 64, 2 }, // Q6
        {10, 1, 0, 128,  0, 0 }, // Q8
        { 7, 8, 16,128,  8, 4 }, // 2D-K8
        { 6, 4, 0, 128, 16, 4 }, // 2D-K16
        { 5, 4, 16,128, 32, 4 }, // 2D-K32
    };
    std::mt19937 rng(11011);
    const int E = 2, N = 3, K = 512;
    int total_chunks = 0;
    for (const HFmt & d : fmts) {
        HFmtBuf b = make_hfmt_buf(d, E, N, K, rng);
        const int sc_s = K / d.sc_div;
        for (int e = 0; e < E; ++e) {
            uint32_t s_lut[64];
            h_build_s_lut(b, e, s_lut);
            for (int row = 0; row < N; ++row) {
                for (int c16 = 0; c16 < K / 16; ++c16) {
                    uint32_t g[8], ref32[16];
                    h_decode_g16(b, e, row, c16, s_lut, g);
                    const int c32 = c16 >> 1;
                    h_decode_ref32(b, e, row, c32, ref32);
                    const int half = c16 & 1;
                    for (int p = 0; p < 8; ++p) {
                        PROP_CHECK(g[p] == ref32[half * 8 + p],
                            "g16 mismatch fmt=%u e=%d row=%d c16=%d p=%d got=%08x ref=%08x",
                            d.id, e, row, c16, p, g[p], ref32[half * 8 + p]);
                    }
                    const int k_blk = c16 >> 2;
                    const int g_new = (sc_s == (K >> 6)) ? k_blk : (k_blk >> 1);
                    const int g_ref = (sc_s == (K >> 6)) ? (c32 >> 1) : (c32 >> 2);
                    PROP_CHECK(g_new == g_ref, "scale index mismatch fmt=%u c16=%d", d.id, c16);
                    total_chunks++;
                }
            }
        }
    }
    PROP_DONE("g16 decode parity (all 8 formats)", "%d random 16-weight chunks vs EmCodec-32 bit-exact", total_chunks);
}

int main() {
    printf("=== E-Means Active Invariant Tests ===\n");
    test_profile_dedup();
    test_wave_plan();
    test_lru_pinning_and_direct_cold();
    test_wht128();
    test_gemm_2d_tile_and_stage_plan();
    test_gemm_2d_format_decode_parity();
    printf("=== RESULT: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
