/*
 * 学习目标: 补全 shared-memory block reduction 并处理 partial block
 * 参数: N=1003
 * 预期输出: 完成 TODO 后 block_reduce CPU/GPU allclose PASS
 * 对应 HTML 锚点: docs/ch07-reduce/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/cuda_utils.h"
#include "../../common/cpu_ref.h"
#include "../../common/check.h"

__global__ void block_reduce(const float* x, float* partial, int n) {
    // TODO: load with a bounds guard, reduce in shared memory, and write one sum/block.
    if (threadIdx.x == 0) partial[blockIdx.x] = 0.0f;
}

int main() {
    constexpr int N = 1003;
    constexpr int BLOCK = 256;
    auto input = make_random(N, 7);
    int grid = (N + BLOCK - 1) / BLOCK;
    DeviceBuffer<float> d_in(N), d_partial(grid);
    d_in.copy_from_host(input.data());
    block_reduce<<<grid, BLOCK>>>(d_in.ptr, d_partial.ptr, N);
    KERNEL_CHECK();
    std::vector<float> partial(grid);
    d_partial.copy_to_host(partial.data());
    float gpu = cpu_ref::sum(partial.data(), partial.size());
    float cpu = cpu_ref::sum(input.data(), input.size());
    CheckResult result = allclose(&gpu, &cpu, 1);
    report("block_reduce_starter", result);
    return result.pass ? 0 : 1;
}
