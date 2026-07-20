/*
 * 学习目标: 在 attention score 中应用 causal mask
 * 参数: T=17, D=31
 * 预期输出: 完成 TODO 前 causal attention CPU/GPU allclose FAIL
 * 对应 HTML 锚点: docs/ch11-attention/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/check.h"
#include "../../common/cpu_ref.h"
#include "../../common/cuda_utils.h"

#include <cfloat>
#include <cmath>
#include <vector>

__global__ void attention_starter(const float* q, const float* k, const float* v,
                                  float* out, int t, int d) {
    int row = blockIdx.x;
    if (row >= t || threadIdx.x != 0) return;
    float scale = rsqrtf(float(d));

    // TODO: replace t with row + 1 in all key-position loops.
    float max_score = -FLT_MAX;
    for (int col = 0; col < t; ++col) {
        float score = 0.0f;
        for (int i = 0; i < d; ++i) score += q[row * d + i] * k[col * d + i];
        max_score = fmaxf(max_score, score * scale);
    }
    float sum = 0.0f;
    for (int col = 0; col < t; ++col) {
        float score = 0.0f;
        for (int i = 0; i < d; ++i) score += q[row * d + i] * k[col * d + i];
        sum += expf(score * scale - max_score);
    }
    for (int i = 0; i < d; ++i) {
        float value = 0.0f;
        for (int col = 0; col < t; ++col) {
            float score = 0.0f;
            for (int j = 0; j < d; ++j) score += q[row * d + j] * k[col * d + j];
            value += expf(score * scale - max_score) * v[col * d + i] / sum;
        }
        out[row * d + i] = value;
    }
}

int main() {
    constexpr int t = 17;
    constexpr int d = 31;
    auto h_q = make_random(t * d, 11);
    auto h_k = make_random(t * d, 12);
    auto h_v = make_random(t * d, 13);
    std::vector<float> h_out(t * d), h_ref(t * d);
    DeviceBuffer<float> d_q(t * d), d_k(t * d), d_v(t * d), d_out(t * d);
    d_q.copy_from_host(h_q.data());
    d_k.copy_from_host(h_k.data());
    d_v.copy_from_host(h_v.data());

    attention_starter<<<t, 32>>>(d_q.ptr, d_k.ptr, d_v.ptr, d_out.ptr, t, d);
    KERNEL_CHECK();
    d_out.copy_to_host(h_out.data());
    cpu_ref::attention(h_q.data(), h_k.data(), h_v.data(), h_ref.data(), t, d, true);
    CheckResult result = allclose(h_out, h_ref, 1e-4f, 1e-4f);
    report("causal_mask_starter", result);
    return result.pass ? 0 : 1;
}
