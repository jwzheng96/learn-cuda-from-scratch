/*
 * 学习目标: 用 NVTX 与 profiler API 标记 memory/compute-bound ranges
 * 参数: --N=1048576 --iters=4096 --repeats=20
 * 预期输出: SAXPY/FMA chain 与 CPU reference 一致并生成可采集 ranges
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#key-code
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// profiling_ranges.cu — mark useful profiling ranges for LLM inference kernels.
//
// 学习目标:
//   1. 用 NVTX range 把 timeline 标注成 prefill / decode / sampler 风格
//   2. 用 cudaProfilerStart / cudaProfilerStop 控制 nsys/ncu 只采集热区
//   3. 对比 memory-bound SAXPY 与 compute-bound FMA chain 的 profiler 指标
//
// 参数:
//   --N=1048576      元素数量
//   --iters=1024     compute kernel 中每个元素的 FMA 次数
//   --repeats=10     memory kernel 重复次数
//
// 预期输出:
//   [saxpy] PASS ...
//   memory-bound saxpy: ...
//   compute-bound fma : ...
//
// 对应 HTML: docs/ch15-profiling/index.html#key-code
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <cuda_profiler_api.h>

#if defined(USE_NVTX)
  #if __has_include(<nvtx3/nvToolsExt.h>)
    #include <nvtx3/nvToolsExt.h>
    #define CH15_HAS_NVTX 1
  #elif __has_include(<nvToolsExt.h>)
    #include <nvToolsExt.h>
    #define CH15_HAS_NVTX 1
  #endif
#endif

#ifndef CH15_HAS_NVTX
  #define CH15_HAS_NVTX 0
#endif

struct NvtxRange {
    explicit NvtxRange(const char* name) {
#if CH15_HAS_NVTX
        nvtxRangePushA(name);
#else
        (void)name;
#endif
    }
    ~NvtxRange() {
#if CH15_HAS_NVTX
        nvtxRangePop();
#endif
    }
};

__global__ void saxpy_kernel(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

__global__ void fma_chain_kernel(const float* x, float* y, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    #pragma unroll 4
    for (int it = 0; it < iters; ++it) {
        v = fmaf(v, 1.000001f, 1.0e-7f);
    }
    y[i] = v;
}

static void saxpy_cpu(float a, const std::vector<float>& x, std::vector<float>& y,
                      int repeats) {
    for (int r = 0; r < repeats; ++r) {
        for (size_t i = 0; i < x.size(); ++i) y[i] = a * x[i] + y[i];
    }
}

static void fma_chain_cpu(const std::vector<float>& x, std::vector<float>& y,
                          int iters) {
    for (size_t i = 0; i < x.size(); ++i) {
        float v = x[i];
        for (int it = 0; it < iters; ++it) v = std::fma(v, 1.000001f, 1.0e-7f);
        y[i] = v;
    }
}

int main(int argc, char** argv) {
    const int n = arg_int(argc, argv, "N", 1 << 20);
    const int iters = arg_int(argc, argv, "iters", 1024);
    const int repeats = arg_int(argc, argv, "repeats", 10);
    const float a = 0.25f;

    std::vector<float> h_x = make_random(n, 123, 0.5f);
    std::vector<float> h_y0 = make_random(n, 456, 0.5f);
    std::vector<float> h_y(n), h_ref(n);

    DeviceBuffer<float> d_x(n), d_y(n);
    d_x.copy_from_host(h_x.data());

    const int block = 256;
    const int grid = (n + block - 1) / block;

    {
        NvtxRange setup("warmup");
        d_y.copy_from_host(h_y0.data());
        saxpy_kernel<<<grid, block>>>(a, d_x.ptr, d_y.ptr, n);
        KERNEL_CHECK();
        fma_chain_kernel<<<grid, block>>>(d_x.ptr, d_y.ptr, n, 16);
        KERNEL_CHECK();
    }

    CUDA_CHECK(cudaProfilerStart());

    float ms_mem = 0.0f;
    {
        NvtxRange range("decode/memory_bound_saxpy");
        d_y.copy_from_host(h_y0.data());
        GpuTimer timer;
        timer.start();
        for (int r = 0; r < repeats; ++r) {
            saxpy_kernel<<<grid, block>>>(a, d_x.ptr, d_y.ptr, n);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        timer.stop();
        ms_mem = timer.ms();
        KERNEL_CHECK();
    }

    d_y.copy_to_host(h_y.data());
    h_ref = h_y0;
    saxpy_cpu(a, h_x, h_ref, repeats);
    report("saxpy", allclose(h_y, h_ref, 1e-5f, 1e-5f));

    float ms_compute = 0.0f;
    {
        NvtxRange range("decode/compute_bound_fma");
        GpuTimer timer;
        timer.start();
        fma_chain_kernel<<<grid, block>>>(d_x.ptr, d_y.ptr, n, iters);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());
        timer.stop();
        ms_compute = timer.ms();
        KERNEL_CHECK();
    }

    CUDA_CHECK(cudaProfilerStop());

    d_y.copy_to_host(h_y.data());
    fma_chain_cpu(h_x, h_ref, iters);
    report("fma_chain", allclose(h_y, h_ref, 5e-3f, 5e-3f));

    const double mem_bytes = double(repeats) * double(n) * 3.0 * sizeof(float);
    const double mem_gbs = mem_bytes / (double(ms_mem) * 1.0e6);
    const double compute_ops = double(n) * double(iters) * 2.0;
    const double compute_gflops = gflops(compute_ops, ms_compute);

    std::printf("memory-bound saxpy: %.3f ms, %.2f GB/s, repeats=%d\n",
                ms_mem, mem_gbs, repeats);
    std::printf("compute-bound fma : %.3f ms, %.2f GFLOP/s, iters=%d\n",
                ms_compute, compute_gflops, iters);
    std::printf("profile with: nsys profile --capture-range=cudaProfilerApi "
                "--capture-range-end=stop ./profiling_ranges ...\n");
    return 0;
}
