/*
 * 学习目标: 补全 shared-memory block reduction 并处理 partial block
 * 参数: N=1003
 * 预期输出: block_reduce CPU/GPU allclose PASS
 * 对应 HTML 锚点: docs/ch07-reduce/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/cuda_utils.h"
#include "../../common/cpu_ref.h"
#include "../../common/check.h"

constexpr int BLOCK = 256;

__global__ void block_reduce(const float* x, float* partial, int n) {
    __shared__ float tile[BLOCK];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    tile[tid] = i < n ? x[i] : 0.0f;
    __syncthreads();
    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) tile[tid] += tile[tid + stride];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = tile[0];
}

int main() {
    constexpr int N = 1003;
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
    CheckResult result = allclose(&gpu, &cpu, 1, 1e-3f, 1e-3f);
    report("block_reduce", result);
    return result.pass ? 0 : 1;
}
