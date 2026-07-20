/*
 * 学习目标: 实现 causal masked softmax 并验证每行概率和
 * 参数: rows=7, cols=33
 * 预期输出: 完成 TODO 前 masked softmax CPU/GPU allclose FAIL
 * 对应 HTML 锚点: docs/ch10-softmax/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/check.h"
#include "../../common/cuda_utils.h"

#include <cfloat>
#include <cmath>
#include <vector>

__global__ void masked_softmax_starter(const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows || threadIdx.x != 0) return;

    // TODO: limit the max, sum, and output loops to columns c <= row.
    float max_value = -FLT_MAX;
    for (int c = 0; c < cols; ++c) max_value = fmaxf(max_value, x[row * cols + c]);
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) sum += expf(x[row * cols + c] - max_value);
    for (int c = 0; c < cols; ++c) {
        y[row * cols + c] = expf(x[row * cols + c] - max_value) / sum;
    }
}

static void causal_softmax_cpu(const std::vector<float>& x, std::vector<float>& y,
                               int rows, int cols) {
    for (int row = 0; row < rows; ++row) {
        float max_value = x[row * cols];
        for (int c = 1; c <= row; ++c) max_value = std::max(max_value, x[row * cols + c]);
        float sum = 0.0f;
        for (int c = 0; c <= row; ++c) sum += std::exp(x[row * cols + c] - max_value);
        for (int c = 0; c < cols; ++c) {
            y[row * cols + c] =
                c <= row ? std::exp(x[row * cols + c] - max_value) / sum : 0.0f;
        }
    }
}

int main() {
    constexpr int rows = 7;
    constexpr int cols = 33;
    auto h_x = make_random(rows * cols, 10);
    std::vector<float> h_y(rows * cols), h_ref(rows * cols);
    DeviceBuffer<float> d_x(rows * cols), d_y(rows * cols);
    d_x.copy_from_host(h_x.data());

    masked_softmax_starter<<<rows, 32>>>(d_x.ptr, d_y.ptr, rows, cols);
    KERNEL_CHECK();
    d_y.copy_to_host(h_y.data());
    causal_softmax_cpu(h_x, h_ref, rows, cols);

    CheckResult result = allclose(h_y, h_ref, 1e-6f, 1e-6f);
    report("masked_softmax_starter", result);
    return result.pass ? 0 : 1;
}
