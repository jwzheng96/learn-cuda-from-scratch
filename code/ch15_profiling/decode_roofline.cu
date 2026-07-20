/*
 * 学习目标: 为 decode GEMV 建立静态与实测 roofline 基线
 * 参数: --N=4096 --K=4096 --repeats=20
 * 预期输出: row/split-K GEMV 结果等价并打印 FLOP/Byte
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#decode-roofline
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// decode_roofline.cu — GEMV roofline model for LLM decode.
//
// 学习目标:
//   1. 理解 decode 阶段 M=1 GEMM 为什么退化成 memory-bound GEMV
//   2. 用 row-per-block 与 split-K 两种 kernel 对比并行度和 profiler 指标
//   3. 输出算术强度, 帮 Nsight Compute roofline 图建立直觉
//
// 参数:
//   --N=4096       输出维度, 对应 hidden 或 4*hidden
//   --K=4096       输入维度
//   --splits=8     split-K 分片数量
//
// 预期输出:
//   [gemv_row] PASS ...
//   [gemv_splitk] PASS ...
//   roofline static model: ...
//
// 对应 HTML: docs/ch15-profiling/index.html#decode-roofline
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <cstdio>
#include <vector>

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

__global__ void gemv_row_kernel(const float* W, const float* x, float* y,
                                int N, int K) {
    extern __shared__ float smem[];
    int n = blockIdx.x;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        acc += W[n * K + k] * x[k];
    }
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[n] = smem[0];
}

__global__ void gemv_splitk_stage1(const float* W, const float* x, float* partial,
                                   int N, int K, int splits) {
    extern __shared__ float smem[];
    int n = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int k0 = (K * s) / splits;
    int k1 = (K * (s + 1)) / splits;
    float acc = 0.0f;
    for (int k = k0 + tid; k < k1; k += blockDim.x) {
        acc += W[n * K + k] * x[k];
    }
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) partial[n * splits + s] = smem[0];
}

__global__ void gemv_splitk_stage2(const float* partial, float* y,
                                   int N, int splits) {
    extern __shared__ float smem[];
    int n = blockIdx.x;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int s = tid; s < splits; s += blockDim.x) {
        acc += partial[n * splits + s];
    }
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[n] = smem[0];
}

static void gemv_cpu(const std::vector<float>& W, const std::vector<float>& x,
                     std::vector<float>& y, int N, int K) {
    for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += double(W[n * K + k]) * double(x[k]);
        y[n] = float(acc);
    }
}

int main(int argc, char** argv) {
    const int N = arg_int(argc, argv, "N", 4096);
    const int K = arg_int(argc, argv, "K", 4096);
    const int splits = std::max(1, arg_int(argc, argv, "splits", 8));
    const int block = 256;
    const size_t w_elems = size_t(N) * size_t(K);

    std::vector<float> h_W = make_random(w_elems, 1234, 0.02f);
    std::vector<float> h_x = make_random(K, 5678, 0.5f);
    std::vector<float> h_y(N, 0.0f), h_ref(N, 0.0f);

    DeviceBuffer<float> d_W(w_elems), d_x(K), d_y(N), d_partial(size_t(N) * splits);
    d_W.copy_from_host(h_W.data());
    d_x.copy_from_host(h_x.data());

    gemv_cpu(h_W, h_x, h_ref, N, K);

    float ms_row = 0.0f;
    {
        NvtxRange range("decode/gemv_row_per_output");
        GpuTimer timer;
        timer.start();
        gemv_row_kernel<<<N, block, block * sizeof(float)>>>(d_W.ptr, d_x.ptr, d_y.ptr, N, K);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());
        timer.stop();
        KERNEL_CHECK();
        ms_row = timer.ms();
    }
    d_y.copy_to_host(h_y.data());
    report("gemv_row", allclose(h_y, h_ref, 2e-3f, 2e-3f));

    float ms_split = 0.0f;
    {
        NvtxRange range("decode/gemv_splitk_two_pass");
        GpuTimer timer;
        timer.start();
        dim3 grid1(N, splits);
        gemv_splitk_stage1<<<grid1, block, block * sizeof(float)>>>(
            d_W.ptr, d_x.ptr, d_partial.ptr, N, K, splits);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());
        gemv_splitk_stage2<<<N, block, block * sizeof(float)>>>(
            d_partial.ptr, d_y.ptr, N, splits);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());
        timer.stop();
        KERNEL_CHECK();
        ms_split = timer.ms();
    }
    d_y.copy_to_host(h_y.data());
    report("gemv_splitk", allclose(h_y, h_ref, 3e-3f, 3e-3f));

    const double ops = 2.0 * double(N) * double(K);
    const double bytes = (double(N) * double(K) + double(K) + double(N)) * sizeof(float);
    const double intensity = ops / bytes;
    const double row_gflops = gflops(ops, ms_row);
    const double split_gflops = gflops(ops, ms_split);
    const double row_gbs = bytes / (double(ms_row) * 1.0e6);
    const double split_gbs = bytes / (double(ms_split) * 1.0e6);

    std::printf("roofline static model: %.3f FLOP/Byte, %.3f MB streamed\n",
                intensity, bytes / 1.0e6);
    std::printf("row-per-output : %.3f ms, %.2f GFLOP/s, %.2f GB/s\n",
                ms_row, row_gflops, row_gbs);
    std::printf("split-K two-pass: %.3f ms, %.2f GFLOP/s, %.2f GB/s, splits=%d\n",
                ms_split, split_gflops, split_gbs, splits);
    std::printf("profile with: ncu --set full --kernel-name 'regex:gemv_.*' ./decode_roofline ...\n");
    return 0;
}
