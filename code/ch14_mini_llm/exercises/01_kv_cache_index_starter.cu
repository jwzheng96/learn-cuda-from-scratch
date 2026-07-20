/*
 * 学习目标: 推导 layer/head/token/dim 到连续 KV cache 的无冲突偏移
 * 参数: layers=2, heads=3, tokens=5, head_dim=7
 * 预期输出: 完成 TODO 前 KV offset collision check FAIL
 * 对应 HTML 锚点: docs/ch14-mini-llm/index.html#code
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/check.h"

#include <cstdio>
#include <unordered_set>
#include <vector>

static size_t kv_offset(int layer, int head, int token, int dim,
                        int heads, int tokens, int head_dim) {
    // TODO: include the layer stride before the head/token/dim terms.
    (void)layer;
    return ((size_t(head) * tokens + token) * head_dim + dim);
}

int main() {
    constexpr int layers = 2;
    constexpr int heads = 3;
    constexpr int tokens = 5;
    constexpr int head_dim = 7;
    std::unordered_set<size_t> offsets;
    std::vector<float> actual, expected;
    for (int layer = 0; layer < layers; ++layer) {
        for (int head = 0; head < heads; ++head) {
            for (int token = 0; token < tokens; ++token) {
                for (int dim = 0; dim < head_dim; ++dim) {
                    size_t offset = kv_offset(layer, head, token, dim, heads, tokens, head_dim);
                    offsets.insert(offset);
                    actual.push_back(float(offset));
                    expected.push_back(float(actual.size() - 1));
                }
            }
        }
    }
    CheckResult result = allclose(actual, expected, 0.0f, 0.0f);
    result.pass = result.pass && offsets.size() == actual.size();
    report("kv_cache_index_starter", result);
    return result.pass ? 0 : 1;
}
