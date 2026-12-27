#pragma once

// Hardware-agnostic SoloSpec primitives (MIT)
// Two-pass LoRA-toggled bidirectional diffusion drafter + LiteTree best-first builder
// + soft top-k embedding carry. Uses pure llama.cpp C API (HIP / CUDA / Vulkan / Metal / CPU).

#include "llama.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct solospec_tree {
    std::vector<llama_token> tokens;
    std::vector<int32_t>     parents;
    std::vector<int32_t>     depths;
};

struct solospec_walk_result {
    std::vector<int32_t> accepted_nodes; // indices into tree.tokens (starts with 0 = root)
    llama_token          bonus = LLAMA_TOKEN_NULL;
};

// Exact C++ port of NVlabs/SoloSpec `_lattice_sort_kernel` + `_lattice_tree_lazy_kernel`.
// scores: flattened [rows][k + 1][k] conditional log-probs (slot `k` is root slot for row 0).
// ids:    flattened [rows][k] top-k candidate token IDs per draft position.
solospec_tree solospec_litetree_build(
        const float       * scores,
        const llama_token * ids,
        int32_t             rows,
        int32_t             k,
        llama_token         seed,
        int32_t             budget = 32);

// Build [B * B] ancestor visibility mask (1 = visible, 0 = masked) for 1-pass tree verify.
std::vector<uint8_t> solospec_build_tree_causal_mask(const std::vector<int32_t> & parents);

// Walk longest accepted branch from root (0) using target verifier next-token predictions.
solospec_walk_result solospec_walk_accepted_tree(
        const std::vector<llama_token> & tokens,
        const std::vector<int32_t>     & parents,
        const std::vector<llama_token> & target_next);

// Extract top-k softmax weights from a verifier logit row, excluding `mask_id` (soft carry).
std::vector<std::pair<llama_token, float>> solospec_soft_carry(
        const float * logits,
        int32_t       n_vocab,
        llama_token   mask_id,
        int32_t       topk = 8);

// Execute Pass 1 (bidirectional draft with optional LoRA enabled) on `scratch_seq`,
// leaving `seq_id`'s KV + recurrent state 100% untouched and restoring causal attention + LoRA off.
// Returns true on success and fills `out_proposal` with `width - 1` drafted tokens (after `pending_root`).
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
        std::vector<llama_token> & out_proposal);

// Multi-branch LiteTree draft: runs Pass 1 ONCE on `scratch_seq` and produces up to `n_branches`
// distinct candidate chains of length `width - 1` by forking top-2 alternatives at the highest-
// uncertainty draft positions (ranked by exp(logit_2 - logit_1)).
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
        std::vector<std::vector<llama_token>> & out_branches);

// Result of the hardware-agnostic Auto Rules 1 & 2 check for SoloSpec.
struct solospec_auto_decision {
    bool        enabled   = false; // final decision: run SoloSpec or stay on AR/MTP
    bool        eligible  = false; // Rule 1 passed (LoRA present, no MTP conflict, scratch seq available)
    bool        probe_ran = false; // Rule 2 live timing probe executed
    double      t1_ms     = 0.0;   // measured 1-token causal decode latency (ms)
    double      tw_ms     = 0.0;   // measured width-token batch decode latency (ms)
    double      ratio     = 0.0;   // tw_ms / t1_ms
    double      max_ratio = 2.5;   // compute-ratio cutoff for auto-enable
    std::string reason;
};

// Pure deterministic evaluator for Rule 1 + Rule 2 threshold (used by both live probe and unit tests).
solospec_auto_decision solospec_auto_evaluate(
        bool   has_lora,
        bool   has_mtp_head,
        bool   has_scratch_seq,
        double t1_ms,
        double tw_ms,
        double max_ratio = 2.5);

// Live Auto Rules 1 & 2 self-probe on the active context and GPU.
// Runs purely on `scratch_seq` and removes `scratch_seq` before returning, leaving `seq_id` untouched.
solospec_auto_decision solospec_auto_probe(
        llama_context      * ctx,
        llama_adapter_lora * lora,
        llama_seq_id         seq_id,
        llama_seq_id         scratch_seq,
        llama_pos            pos0,
        llama_token          probe_tok,
        int32_t              width = 16,
        double               max_ratio = 2.5);
