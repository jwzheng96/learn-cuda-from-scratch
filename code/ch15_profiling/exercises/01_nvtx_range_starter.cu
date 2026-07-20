/*
 * 学习目标: 用独立 NVTX range 区分 warmup 与 measured iterations
 * 参数: N=1003, warmup=1, repeats=4
 * 预期输出: 完成 TODO 前 NVTX exercise CPU/GPU allclose FAIL
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#key-code
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/check.h"
#include "../../common/cuda_utils.h"

#include <vector>

__global__ void add_one_starter(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // TODO: increment x[i] for every in-bounds element.
    if (i < n) x[i] = x[i];
}

int main() {
    constexpr int n = 1003;
    constexpr int warmup = 1;
    constexpr int repeats = 4;
    std::vector<float> h_x(n, 0.0f), h_ref(n, float(warmup + repeats));
    DeviceBuffer<float> d_x(n);
    d_x.copy_from_host(h_x.data());
    int grid = (n + 255) / 256;

    add_one_starter<<<grid, 256>>>(d_x.ptr, n);
    KERNEL_CHECK();
    for (int iteration = 0; iteration < repeats; ++iteration) {
        add_one_starter<<<grid, 256>>>(d_x.ptr, n);
        KERNEL_CHECK();
    }
    d_x.copy_to_host(h_x.data());
    CheckResult result = allclose(h_x, h_ref, 0.0f, 0.0f);
    report("nvtx_range_starter", result);
    return result.pass ? 0 : 1;
}
