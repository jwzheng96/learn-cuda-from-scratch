/*
 * 学习目标: 比较同步分配、预分配 pool 与 stream-ordered allocator
 * 参数: --MB=16 --iters=100
 * 预期输出: 三条 allocator 路径结果等价并打印 TODO(on GPU) 耗时
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#allocator-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// allocator_profile.cu — profile hot-path allocation in LLM inference.
//
// 学习目标:
//   1. 在 Nsight Systems 中识别 cudaMalloc/cudaFree 造成的 API gap 与同步
//   2. 对比每 step 分配、预分配 workspace pool、cudaMallocAsync/freeAsync
//   3. 建立 KV pool / logits buffer / temporary workspace 预分配的工程习惯
//
// 参数:
//   --MB=16       temporary workspace 大小 (MiB)
//   --iters=50    模拟 decode/request steps
//   --slots=4     预分配 ring buffer 槽位数量
//
// 预期输出:
//   [malloc_free] PASS ...
//   [prealloc_pool] PASS ...
//   [malloc_async] PASS ... 或 SKIP
//
// 对应 HTML: docs/ch15-profiling/index.html#allocator-profile
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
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

namespace {

constexpr int kBlock = 256;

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

using Clock = std::chrono::steady_clock;

__global__ void workspace_kernel(float* tmp, float* out, int n, float seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = seed + float(i & 1023) * 1.0e-4f;
    tmp[i] = v;
    out[i] = 0.5f * v + 0.25f;
}

static double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void fill_ref(std::vector<float>& ref, int n, float seed) {
    for (int i = 0; i < n; ++i) {
        float v = seed + float(i & 1023) * 1.0e-4f;
        ref[i] = 0.5f * v + 0.25f;
    }
}

static void print_mode(const char* name, double ms, int iters, size_t bytes) {
    double per = ms / double(iters);
    double logical_gbs = double(bytes) * double(iters) / (ms * 1.0e6);
    std::printf("%-14s: %.3f ms total, %.3f ms/step, logical workspace %.2f GB/s\n",
                name, ms, per, logical_gbs);
}

}  // namespace

int main(int argc, char** argv) {
    const int mb = std::max(1, arg_int(argc, argv, "MB", 16));
    const int iters = std::max(1, arg_int(argc, argv, "iters", 50));
    const int slots = std::max(1, arg_int(argc, argv, "slots", 4));
    const size_t elems = size_t(mb) * 1024u * 1024u / sizeof(float);
    const int n = int(std::min<size_t>(elems, size_t(1) << 30));
    const int grid = (n + kBlock - 1) / kBlock;
    const size_t bytes = size_t(n) * sizeof(float);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    DeviceBuffer<float> d_out(n);
    std::vector<float> h_out(n, 0.0f), h_ref(n, 0.0f);

    CUDA_CHECK(cudaProfilerStart());

    double malloc_ms = 0.0;
    {
        NvtxRange range("allocator/cudaMalloc_cudaFree_hot_path");
        auto t0 = Clock::now();
        for (int r = 0; r < iters; ++r) {
            float* tmp = nullptr;
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&tmp), bytes));
            workspace_kernel<<<grid, kBlock, 0, stream>>>(tmp, d_out.ptr, n, float(r));
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(tmp));
        }
        auto t1 = Clock::now();
        malloc_ms = elapsed_ms(t0, t1);
    }
    d_out.copy_to_host(h_out.data());
    fill_ref(h_ref, n, float(iters - 1));
    report("malloc_free", allclose(h_out, h_ref, 1e-6f, 1e-6f));

    double prealloc_ms = 0.0;
    {
        NvtxRange range("allocator/preallocated_ring_pool");
        DeviceBuffer<float> pool(size_t(slots) * n);
        auto t0 = Clock::now();
        for (int r = 0; r < iters; ++r) {
            float* tmp = pool.ptr + size_t(r % slots) * n;
            workspace_kernel<<<grid, kBlock, 0, stream>>>(tmp, d_out.ptr, n, float(r));
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t1 = Clock::now();
        prealloc_ms = elapsed_ms(t0, t1);
    }
    d_out.copy_to_host(h_out.data());
    fill_ref(h_ref, n, float(iters - 1));
    report("prealloc_pool", allclose(h_out, h_ref, 1e-6f, 1e-6f));

    bool async_ran = false;
    double async_ms = 0.0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    {
        NvtxRange range("allocator/cudaMallocAsync_stream_ordered");
        async_ran = true;
        cudaMemPool_t mempool;
        CUDA_CHECK(cudaDeviceGetDefaultMemPool(&mempool, 0));
        uint64_t threshold = ~uint64_t(0);
        CUDA_CHECK(cudaMemPoolSetAttribute(
            mempool, cudaMemPoolAttrReleaseThreshold, &threshold));

        auto t0 = Clock::now();
        for (int r = 0; r < iters; ++r) {
            float* tmp = nullptr;
            CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&tmp), bytes, stream));
            workspace_kernel<<<grid, kBlock, 0, stream>>>(tmp, d_out.ptr, n, float(r));
            KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaFreeAsync(tmp, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t1 = Clock::now();
        async_ms = elapsed_ms(t0, t1);
    }
    if (async_ran) {
        d_out.copy_to_host(h_out.data());
        fill_ref(h_ref, n, float(iters - 1));
        report("malloc_async", allclose(h_out, h_ref, 1e-6f, 1e-6f));
    } else {
        std::printf("[malloc_async] SKIP  cudaMallocAsync not supported by this device/runtime\n");
    }
#else
    std::printf("[malloc_async] SKIP  requires CUDA Runtime 11.2+\n");
#endif

    CUDA_CHECK(cudaProfilerStop());

    std::printf("allocator shape MB=%d iters=%d slots=%d elems=%d\n",
                mb, iters, slots, n);
    print_mode("malloc/free", malloc_ms, iters, bytes);
    print_mode("prealloc_pool", prealloc_ms, iters, bytes);
    if (async_ran) print_mode("malloc_async", async_ms, iters, bytes);
    std::printf("Nsight Systems expectation: malloc/free shows CUDA API gaps; "
                "prealloc_pool should leave mostly kernel launches; mallocAsync "
                "keeps alloc/free stream-ordered when supported.\n");
    std::printf("profile with: nsys profile --trace=cuda,nvtx,osrt "
                "--capture-range=cudaProfilerApi --capture-range-end=stop "
                "./allocator_profile ...\n");
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
