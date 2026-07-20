/*
 * 学习目标: 正确处理 FlashAttention 风格 Q/K 的尾部 tile
 * 参数: T=33, D=32, TILE=16
 * 预期输出: 完成 TODO 前 partial tile CPU/GPU allclose FAIL
 * 对应 HTML 锚点: docs/ch12-flashattn/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_80+, 1 GPU
 */
#include "../../common/check.h"
#include "../../common/cuda_utils.h"

#include <vector>

__global__ void qk_partial_starter(const float* q, const float* k, float* scores,
                                   int t, int d) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= t || col >= t) return;
    // TODO: remove this full-tile-only shortcut and calculate every in-bounds cell.
    if (row >= 32 || col >= 32) return;
    float sum = 0.0f;
    for (int i = 0; i < d; ++i) sum += q[row * d + i] * k[col * d + i];
    scores[row * t + col] = sum;
}

static void qk_cpu(const std::vector<float>& q, const std::vector<float>& k,
                   std::vector<float>& scores, int t, int d) {
    for (int row = 0; row < t; ++row) {
        for (int col = 0; col < t; ++col) {
            float sum = 0.0f;
            for (int i = 0; i < d; ++i) sum += q[row * d + i] * k[col * d + i];
            scores[row * t + col] = sum;
        }
    }
}

int main() {
    constexpr int t = 33;
    constexpr int d = 32;
    auto h_q = make_random(t * d, 14);
    auto h_k = make_random(t * d, 15);
    std::vector<float> h_scores(t * t), h_ref(t * t);
    DeviceBuffer<float> d_q(t * d), d_k(t * d), d_scores(t * t);
    d_q.copy_from_host(h_q.data());
    d_k.copy_from_host(h_k.data());
    CUDA_CHECK(cudaMemset(d_scores.ptr, 0, t * t * sizeof(float)));

    dim3 block(16, 16);
    dim3 grid((t + 15) / 16, (t + 15) / 16);
    qk_partial_starter<<<grid, block>>>(d_q.ptr, d_k.ptr, d_scores.ptr, t, d);
    KERNEL_CHECK();
    d_scores.copy_to_host(h_scores.data());
    qk_cpu(h_q, h_k, h_ref, t, d);
    CheckResult result = allclose(h_scores, h_ref, 1e-4f, 1e-4f);
    report("partial_tile_starter", result);
    return result.pass ? 0 : 1;
}
