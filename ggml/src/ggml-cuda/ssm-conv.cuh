#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

void ggml_cuda_op_ssm_conv_silu_l2(ggml_backend_cuda_context & ctx, ggml_tensor * conv_dst, ggml_tensor * silu_dst,
                                   ggml_tensor * q_dst, ggml_tensor * k_dst, int64_t n_k_heads, float eps, float scale);
