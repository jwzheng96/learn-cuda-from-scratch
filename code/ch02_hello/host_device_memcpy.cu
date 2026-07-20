/*
 * 学习目标: 完成 H2D、kernel、D2H 往返并验证缩放结果
 * 参数: --N=1003
 * 预期输出: scale CPU/GPU allclose PASS
 * 对应 HTML 锚点: docs/ch02-hello/index.html#memcpy
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// host_device_memcpy.cu — minimal H2D / kernel / D2H roundtrip.
//
// 学习目标:
//   1. cudaMalloc / cudaMemcpy / cudaFree 三件套
//   2. 在 kernel 内用 threadIdx.x 算每个线程负责的元素
//   3. 用 RAII DeviceBuffer<T> 替代裸 malloc，少出 bug
//
// 对应 HTML: docs/ch02-hello/index.html#memcpy
// =============================================================================
#include "../common/cuda_utils.h"
#include "../common/check.h"
#include <cstdio>
#include <vector>

__global__ void scale_kernel(float* x, float k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= k;
}

int main(int argc, char** argv) {
    const int N = arg_int(argc, argv, "N", 1003);
    std::vector<float> h(N);
    std::vector<float> ref(N);
    for (int i = 0; i < N; ++i) h[i] = float(i);
    for (int i = 0; i < N; ++i) ref[i] = h[i] * 3.14f;

    // RAII device buffer: 自动 free，不会泄漏
    DeviceBuffer<float> d(N);
    d.copy_from_host(h.data());

    const int block = 256;
    const int grid = (N + block - 1) / block;
    scale_kernel<<<grid, block>>>(d.ptr, 3.14f, N);
    KERNEL_CHECK();

    d.copy_to_host(h.data());
    report("scale", allclose(h, ref));
    return 0;
}
