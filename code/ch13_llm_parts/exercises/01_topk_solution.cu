/*
 * 学习目标: 实现 deterministic top-k，并用较小下标打破相同 logit
 * 参数: V=17, K=4
 * 预期输出: stable top-k CPU/GPU allclose PASS，索引为 1,2,3,5
 * 对应 HTML 锚点: docs/ch13-llm-parts/index.html#sampling
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/check.h"
#include "../../common/cuda_utils.h"

#include <cfloat>
#include <vector>

__global__ void stable_topk(const float* logits, int* indices, int vocab, int k) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    bool used[32] = {};
    for (int rank = 0; rank < k; ++rank) {
        int best = -1;
        float best_value = -FLT_MAX;
        for (int i = 0; i < vocab; ++i) {
            if (!used[i] && logits[i] > best_value) {
                best = i;
                best_value = logits[i];
            }
        }
        indices[rank] = best;
        used[best] = true;
    }
}

static std::vector<float> stable_topk_cpu(const std::vector<float>& logits, int k) {
    std::vector<bool> used(logits.size(), false);
    std::vector<float> result(k);
    for (int rank = 0; rank < k; ++rank) {
        int best = -1;
        for (int i = 0; i < static_cast<int>(logits.size()); ++i) {
            if (!used[i] && (best < 0 || logits[i] > logits[best])) best = i;
        }
        used[best] = true;
        result[rank] = float(best);
    }
    return result;
}

int main() {
    constexpr int vocab = 17;
    constexpr int k = 4;
    std::vector<float> h_logits = {
        0.1f, 3.0f, 3.0f, 2.5f, -1.0f, 2.5f, 0.0f, 1.0f, 0.2f,
        0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.1f};
    std::vector<int> h_indices(k);
    DeviceBuffer<float> d_logits(vocab);
    DeviceBuffer<int> d_indices(k);
    d_logits.copy_from_host(h_logits.data());

    stable_topk<<<1, 1>>>(d_logits.ptr, d_indices.ptr, vocab, k);
    KERNEL_CHECK();
    d_indices.copy_to_host(h_indices.data());

    std::vector<float> h_result(k);
    for (int i = 0; i < k; ++i) h_result[i] = float(h_indices[i]);
    std::vector<float> h_ref = stable_topk_cpu(h_logits, k);
    CheckResult result = allclose(h_result, h_ref, 0.0f, 0.0f);
    report("topk_solution", result);
    return result.pass ? 0 : 1;
}
