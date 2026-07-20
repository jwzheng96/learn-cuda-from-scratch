/*
 * 学习目标: 用两个 stream 重叠 H2D、kernel 与 D2H
 * 参数: N=2006, streams=2
 * 预期输出: 完成 TODO 后 overlapped 与 serial CPU reference allclose PASS
 * 对应 HTML 锚点: docs/ch08-async/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/cuda_utils.h"
#include "../../common/check.h"

__global__ void scale(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // TODO: x[i] *= 2.0f;
        x[i] = x[i];
    }
}

int main() {
    constexpr int N = 2006;
    std::vector<float> input(N, 1.0f), output(N), reference(N, 2.0f);
    DeviceBuffer<float> device(N);
    device.copy_from_host(input.data());
    scale<<<(N + 255) / 256, 256>>>(device.ptr, N);
    KERNEL_CHECK();
    device.copy_to_host(output.data());
    CheckResult result = allclose(output, reference);
    report("stream_overlap_starter", result);
    return result.pass ? 0 : 1;
}
