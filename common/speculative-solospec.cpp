#include "speculative-solospec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>

solospec_tree solospec_litetree_build(
        const float       * scores,
        const llama_token * ids,
        int32_t             rows,
        int32_t             k,
        llama_token         seed,
        int32_t             budget) {
    solospec_tree tree;
    if (rows <= 0 || k <= 0 || budget <= 0 || !scores || !ids) {
        return tree;
    }

    const int32_t nslot = k + 1;
    const size_t  total = (size_t) rows * nslot * k;
    std::vector<int32_t> srank(total);
    std::vector<float>   sscore(total);
    std::vector<int32_t> order(k);

    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t s = 0; s < nslot; ++s) {
            const size_t base = ((size_t) r * nslot + s) * k;
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                return scores[base + a] > scores[base + b];
            });
            for (int32_t c = 0; c < k; ++c) {
                srank[base + c]  = order[c];
                sscore[base + c] = scores[base + order[c]];
            }
        }
    }

    tree.tokens.reserve(budget);
    tree.parents.reserve(budget);
    tree.depths.reserve(budget);
    tree.tokens.push_back(seed);
    tree.parents.push_back(-1);
    tree.depths.push_back(0);

    const double neg_inf = -std::numeric_limits<double>::infinity();
    std::vector<double>  sc(budget, neg_inf);
    std::vector<double>  cum(budget, 0.0);
    std::vector<int32_t> row(budget, 0);
    std::vector<int32_t> slot(budget, 0);
    std::vector<int32_t> ptr(budget, 0);
    std::vector<int32_t> rk(budget, 0);

    const size_t root_base = (size_t) (nslot - 1) * k;
    sc[0]   = (double) sscore[root_base];
    slot[0] = nslot - 1;
    rk[0]   = srank[root_base];

    for (int32_t node = 1; node < budget; ++node) {
        double  mx   = neg_inf;
        int32_t w    = -1;
        int64_t best = std::numeric_limits<int64_t>::max();
        for (int32_t e = 0; e < node; ++e) {
            if (sc[e] > mx) {
                mx   = sc[e];
                w    = e;
                best = (int64_t) e * k + rk[e];
            } else if (sc[e] == mx && mx > neg_inf) {
                const int64_t off = (int64_t) e * k + rk[e];
                if (off < best) {
                    w    = e;
                    best = off;
                }
            }
        }
        if (w < 0 || mx == neg_inf) {
            break;
        }

        const int32_t rank  = rk[w];
        const int32_t r_w   = row[w];
        const int32_t s_w   = slot[w];
        const int32_t p_w   = ptr[w];
        const double  c_w   = cum[w];
        const int32_t depth = r_w + 1;

        tree.tokens.push_back(ids[(size_t) r_w * k + rank]);
        tree.parents.push_back(w);
        tree.depths.push_back(depth);

        const int32_t nxt = p_w + 1;
        if (nxt < k) {
            const size_t base = ((size_t) r_w * nslot + s_w) * k;
            sc[w]  = c_w + (double) sscore[base + nxt];
            rk[w]  = srank[base + nxt];
            ptr[w] = nxt;
        } else {
            sc[w] = neg_inf;
        }

        if (depth < rows) {
            const size_t cbase = ((size_t) depth * nslot + rank) * k;
            sc[node]   = mx + (double) sscore[cbase];
            cum[node]  = mx;
            row[node]  = depth;
            slot[node] = rank;
            ptr[node]  = 0;
            rk[node]   = srank[cbase];
        }
    }

    return tree;
}

std::vector<uint8_t> solospec_build_tree_causal_mask(const std::vector<int32_t> & parents) {
    const size_t n = parents.size();
    std::vector<uint8_t> mask(n * n, 0);
    for (size_t i = 0; i < n; ++i) {
        int32_t cur = (int32_t) i;
        while (cur >= 0 && (size_t) cur < n) {
            mask[i * n + (size_t) cur] = 1;
            cur = parents[(size_t) cur];
        }
    }
    return mask;
}

solospec_walk_result solospec_walk_accepted_tree(
        const std::vector<llama_token> & tokens,
        const std::vector<int32_t>     & parents,
        const std::vector<llama_token> & target_next) {
    solospec_walk_result res;
    if (tokens.empty() || tokens.size() != parents.size() || tokens.size() != target_next.size()) {
        return res;
    }

    res.accepted_nodes.push_back(0);
    int32_t cur = 0;
    while (true) {
        const llama_token want = target_next[(size_t) cur];
        int32_t next_node = -1;
        for (size_t node = 1; node < tokens.size(); ++node) {
            if (parents[node] == cur && tokens[node] == want) {
                next_node = (int32_t) node;
                break;
            }
        }
        if (next_node < 0) {
            res.bonus = want;
            break;
        }
        res.accepted_nodes.push_back(next_node);
        cur = next_node;
    }
    return res;
}

std::vector<std::pair<llama_token, float>> solospec_soft_carry(
        const float * logits,
        int32_t       n_vocab,
        llama_token   mask_id,
        int32_t       topk) {
    std::vector<std::pair<llama_token, float>> out;
    if (!logits || n_vocab <= 0 || topk <= 0) {
        return out;
    }

    const int32_t k = std::min(topk, n_vocab);
    std::vector<int32_t> idx;
    idx.reserve(n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (i != mask_id) {
            idx.push_back(i);
        }
    }
    if (idx.empty()) {
        return out;
    }

    const int32_t take = std::min(k, (int32_t) idx.size());
    std::partial_sort(idx.begin(), idx.begin() + take, idx.end(), [&](int32_t a, int32_t b) {
        return logits[a] > logits[b];
    });

    const float mx = logits[idx[0]];
    double sum = 0.0;
    out.reserve(take);
    for (int32_t i = 0; i < take; ++i) {
        const double e = std::exp((double) (logits[idx[i]] - mx));
        out.emplace_back((llama_token) idx[i], (float) e);
        sum += e;
    }
    if (sum > 0.0) {
        for (auto & kv : out) {
            kv.second = (float) ((double) kv.second / sum);
        }
    }
    return out;
}

bool solospec_draft_block(
        llama_context      * ctx,
        llama_adapter_lora * lora,
        float                lora_scale,
        llama_seq_id         seq_id,
        llama_seq_id         scratch_seq,
        llama_pos            pos0,
        llama_token          pending_root,
        llama_token          mask_id,
        int32_t              width,
        std::vector<llama_token> & out_proposal) {
    out_proposal.clear();
    if (!ctx || width < 2 || seq_id == scratch_seq) {
        return false;
    }

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t      mem = llama_get_memory(ctx);
    if (!mem || n_vocab <= 0) {
        return false;
    }

    // 1. Snapshot verified prefix state onto scratch_seq (isolates KV + recurrent state)
    llama_memory_seq_rm(mem, scratch_seq, -1, -1);
    llama_memory_seq_cp(mem, seq_id, scratch_seq, -1, -1);

    // 2. Pass 1: enable draft LoRA (if provided) + bidirectional attention over draft block
    if (lora != nullptr) {
        llama_set_adapters_lora(ctx, &lora, 1, &lora_scale);
    }
    llama_set_causal_attn(ctx, false);

    llama_batch batch = llama_batch_init(width, 0, 1);
    batch.n_tokens = width;
    for (int32_t i = 0; i < width; ++i) {
        batch.token[i]     = (i == 0) ? pending_root : mask_id;
        batch.pos[i]       = pos0 + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = scratch_seq;
        batch.logits[i]    = (i > 0) ? 1 : 0;
    }

    const int rc = llama_decode(ctx, batch);
    if (rc == 0) {
        out_proposal.reserve((size_t) (width - 1));
        for (int32_t i = 1; i < width; ++i) {
            const float * logits = llama_get_logits_ith(ctx, i);
            if (!logits) {
                out_proposal.clear();
                break;
            }
            llama_token best_tok = 0;
            float       best_val = -std::numeric_limits<float>::infinity();
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (v == mask_id) {
                    continue;
                }
                if (logits[v] > best_val) {
                    best_val = logits[v];
                    best_tok = (llama_token) v;
                }
            }
            out_proposal.push_back(best_tok);
        }
    }

    // 3. Always restore verified causal state & drop scratch_seq before returning
    llama_batch_free(batch);
    llama_memory_seq_rm(mem, scratch_seq, -1, -1);
    llama_set_causal_attn(ctx, true);
    if (lora != nullptr) {
        llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
    }

    return rc == 0 && (int32_t) out_proposal.size() == width - 1;
}

bool solospec_draft_branches(
        llama_context      * ctx,
        llama_adapter_lora * lora,
        float                lora_scale,
        llama_seq_id         seq_id,
        llama_seq_id         scratch_seq,
        llama_pos            pos0,
        llama_token          pending_root,
        llama_token          mask_id,
        int32_t              width,
        int32_t              n_branches,
        std::vector<std::vector<llama_token>> & out_branches) {
    out_branches.clear();
    if (!ctx || width < 2 || n_branches < 1 || seq_id == scratch_seq) {
        return false;
    }

    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);
    llama_memory_t      mem = llama_get_memory(ctx);
    if (!mem || n_vocab <= 0) {
        return false;
    }

    llama_memory_seq_rm(mem, scratch_seq, -1, -1);
    llama_memory_seq_cp(mem, seq_id, scratch_seq, -1, -1);

    if (lora != nullptr) {
        llama_set_adapters_lora(ctx, &lora, 1, &lora_scale);
    }
    llama_set_causal_attn(ctx, false);

    llama_batch batch = llama_batch_init(width, 0, 1);
    batch.n_tokens = width;
    for (int32_t i = 0; i < width; ++i) {
        batch.token[i]     = (i == 0) ? pending_root : mask_id;
        batch.pos[i]       = pos0 + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = scratch_seq;
        batch.logits[i]    = (i > 0) ? 1 : 0;
    }

    const int rc = llama_decode(ctx, batch);
    const int32_t n_draft = width - 1;
    std::vector<llama_token> top1((size_t) n_draft, 0);
    std::vector<llama_token> top2((size_t) n_draft, 0);
    std::vector<std::pair<float, int32_t>> uncertainty;
    uncertainty.reserve((size_t) n_draft);

    bool ok = (rc == 0);
    if (ok) {
        for (int32_t i = 1; i < width; ++i) {
            const float * logits = llama_get_logits_ith(ctx, i);
            if (!logits) {
                ok = false;
                break;
            }
            llama_token t1 = 0, t2 = 0;
            float v1 = -std::numeric_limits<float>::infinity();
            float v2 = -std::numeric_limits<float>::infinity();
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (v == mask_id) {
                    continue;
                }
                const float x = logits[v];
                if (x > v1) {
                    v2 = v1; t2 = t1;
                    v1 = x;  t1 = (llama_token) v;
                } else if (x > v2) {
                    v2 = x;  t2 = (llama_token) v;
                }
            }
            const int32_t p = i - 1;
            top1[(size_t) p] = t1;
            top2[(size_t) p] = t2;
            // Higher ratio exp(v2 - v1) => more likely top-1 is wrong; slight early-position bias
            // because fixing an earlier mismatch unlocks all downstream tokens.
            const float ratio = std::exp(v2 - v1) * (1.0f / (1.0f + 0.08f * (float) p));
            uncertainty.emplace_back(ratio, p);
        }
    }

    llama_batch_free(batch);
    llama_memory_seq_rm(mem, scratch_seq, -1, -1);
    llama_set_causal_attn(ctx, true);
    if (lora != nullptr) {
        llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
    }

    if (!ok) {
        return false;
    }

    // Branch 0: greedy top-1 chain
    out_branches.push_back(top1);

    // Branches 1..n_branches-1: fork top-2 at highest-uncertainty positions
    if (n_branches > 1 && !uncertainty.empty()) {
        std::sort(uncertainty.begin(), uncertainty.end(), [](const auto & a, const auto & b) {
            return a.first > b.first;
        });
        for (int32_t k = 0; k < (int32_t) uncertainty.size() && (int32_t) out_branches.size() < n_branches; ++k) {
            const int32_t pos_idx = uncertainty[(size_t) k].second;
            if (top2[(size_t) pos_idx] == top1[(size_t) pos_idx]) {
                continue;
            }
            std::vector<llama_token> alt = top1;
            alt[(size_t) pos_idx] = top2[(size_t) pos_idx];
            out_branches.push_back(std::move(alt));
        }
    }

    return !out_branches.empty();
}

solospec_auto_decision solospec_auto_evaluate(
        bool   has_lora,
        bool   has_mtp_head,
        bool   has_scratch_seq,
        double t1_ms,
        double tw_ms,
        double max_ratio) {
    solospec_auto_decision d;
    d.max_ratio = max_ratio;
    d.t1_ms     = t1_ms;
    d.tw_ms     = tw_ms;

    // Rule 1: Model & setup eligibility (hardware-agnostic)
    if (!has_lora) {
        d.reason = "Rule 1: no SoloSpec LoRA loaded (staying on AR/MTP)";
        return d;
    }
    if (has_mtp_head) {
        d.reason = "Rule 1: model has native MTP/NextN head (preferring MTP/LAD over 2-pass SoloSpec)";
        return d;
    }
    if (!has_scratch_seq) {
        d.reason = "Rule 1: context lacks scratch sequence (need n_seq_max >= 2)";
        return d;
    }
    d.eligible = true;

    // Rule 2: Live GPU compute-ratio roofline check (tw / t1 <= max_ratio)
    if (t1_ms <= 0.0 || tw_ms <= 0.0) {
        d.reason = "Rule 2: invalid probe timing measurement";
        return d;
    }
    d.probe_ran = true;
    d.ratio     = tw_ms / t1_ms;

    char buf[160];
    if (d.ratio <= max_ratio) {
        d.enabled = true;
        std::snprintf(buf, sizeof(buf),
                "Rule 2 PASS: tw/t1=%.2fx <= %.2fx (t1=%.2fms, tw=%.2fms) -> SoloSpec auto-enabled",
                d.ratio, max_ratio, t1_ms, tw_ms);
    } else {
        d.enabled = false;
        std::snprintf(buf, sizeof(buf),
                "Rule 2 SKIP: tw/t1=%.2fx > %.2fx (t1=%.2fms, tw=%.2fms) -> compute-bound GPU, staying on AR",
                d.ratio, max_ratio, t1_ms, tw_ms);
    }
    d.reason = buf;
    return d;
}

solospec_auto_decision solospec_auto_probe(
        llama_context      * ctx,
        llama_adapter_lora * lora,
        llama_seq_id         seq_id,
        llama_seq_id         scratch_seq,
        llama_pos            pos0,
        llama_token          probe_tok,
        int32_t              width,
        double               max_ratio) {
    if (!ctx) {
        return solospec_auto_evaluate(false, false, false, 0.0, 0.0, max_ratio);
    }
    const llama_model * model = llama_get_model(ctx);
    const bool has_lora        = (lora != nullptr);
    const bool has_mtp_head    = (model != nullptr && llama_model_n_layer_nextn(model) > 0);
    const bool has_scratch_seq = (llama_n_seq_max(ctx) >= 2 && seq_id != scratch_seq);

    // Fast-exit on Rule 1 before touching the GPU
    if (!has_lora || has_mtp_head || !has_scratch_seq) {
        return solospec_auto_evaluate(has_lora, has_mtp_head, has_scratch_seq, 0.0, 0.0, max_ratio);
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem || width < 2) {
        return solospec_auto_evaluate(has_lora, has_mtp_head, false, 0.0, 0.0, max_ratio);
    }

    // Copy seq_id -> scratch_seq ONCE before timing, then advance scratch_seq sequentially so
    // seq_cp DMA traffic never inflates t1_ms or tw_ms on async GPU streams.
    llama_memory_seq_rm(mem, scratch_seq, -1, -1);
    if (pos0 > 0) {
        llama_memory_seq_cp(mem, seq_id, scratch_seq, -1, -1);
    }

    llama_pos cur_pos = pos0;
    auto time_batch = [&](int32_t n) -> double {
        llama_batch b = llama_batch_init(n, 0, 1);
        b.n_tokens = n;
        for (int32_t i = 0; i < n; ++i) {
            b.token[i]     = probe_tok;
            b.pos[i]       = cur_pos + i;
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = scratch_seq;
            b.logits[i]    = (i == n - 1) ? 1 : 0;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int rc = llama_decode(ctx, b);
        volatile float sink = 0.0f;
        if (rc == 0) {
            const float * lg = llama_get_logits_ith(ctx, n - 1);
            if (lg) {
                sink = lg[0];
            }
        }
        (void) sink;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        llama_batch_free(b);
        cur_pos += n;
        return rc == 0 ? ms : -1.0;
    };

    // 1 warmup step (flushes seq_cp + avoids first-call kernel/graph alloc skew)
    (void) time_batch(1);

    // Measure t1 (average of 2 single-token steps) and tw (width-token batch)
    const double t1_a = time_batch(1);
    const double t1_b = time_batch(1);
    const double tw   = time_batch(width);

    // Always clean up scratch_seq so seq_id KV + recurrent state remain 100% untouched
    llama_memory_seq_rm(mem, scratch_seq, -1, -1);

    if (t1_a <= 0.0 || t1_b <= 0.0 || tw <= 0.0) {
        return solospec_auto_evaluate(has_lora, has_mtp_head, has_scratch_seq, 0.0, 0.0, max_ratio);
    }
    const double t1 = 0.5 * (t1_a + t1_b);
    return solospec_auto_evaluate(has_lora, has_mtp_head, has_scratch_seq, t1, tw, max_ratio);
}
