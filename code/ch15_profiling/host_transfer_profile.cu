/*
 * 学习目标: 比较 pageable、pinned async 与 copy/compute pipeline
 * 参数: --MB=8 --chunks=4 --iters=20
 * 预期输出: 三种 roundtrip 输出等价并打印 copy/compute overlap
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#host-transfer-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// host_transfer_profile.cu — profile host/device staging for inference service.
//
// 学习目标:
//   1. 对比 pageable host buffer 与 pinned host buffer 的 H2D/D2H roundtrip
//   2. 用多 stream chunk pipeline 观察 copy engine 与 compute kernel overlap
//   3. 建立 logits readback、request staging、KV offload 必须使用 pinned ring buffer 的工程习惯
//
// 参数:
//   --MB=8         每个 chunk 的 MiB
//   --chunks=4     pipeline chunk 数
//   --iters=10     重复次数
//   --compute=64   每元素 FMA 次数；设为 0 可近似测纯 copy
//
// 预期输出:
//   [pageable_roundtrip] PASS ...
//   [pinned_async_roundtrip] PASS ...
//   [pinned_overlap_pipeline] PASS ...
//   host transfer shape ...
//
// 对应 HTML: docs/ch15-profiling/index.html#host-transfer-profile
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <chrono>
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

namespace {

constexpr int kBlock = 256;
constexpr float kAlpha = 1.000001f;
constexpr float kBeta = 1.0e-6f;

using Clock = std::chrono::steady_clock;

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

struct PinnedBuffer {
    float* ptr = nullptr;
    size_t elems = 0;

    PinnedBuffer() = default;
    explicit PinnedBuffer(size_t n) { allocate(n); }
    ~PinnedBuffer() { free_(); }

    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    void allocate(size_t n) {
        free_();
        elems = n;
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr),
                                 elems * sizeof(float),
                                 cudaHostAllocDefault));
    }

    void free_() {
        if (ptr) {
            CUDA_CHECK(cudaFreeHost(ptr));
            ptr = nullptr;
            elems = 0;
        }
    }

    size_t bytes() const { return elems * sizeof(float); }
};

struct Affine {
    float scale = 1.0f;
    float bias = 0.0f;
};

__global__ void transfer_compute_kernel(const float* in, float* out,
                                        int n, int compute_iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = in[i];
    for (int it = 0; it < compute_iters; ++it) {
        v = fmaf(v, kAlpha, kBeta);
    }
    out[i] = v;
}

static double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static float input_value(size_t i) {
    int centered = int(i & 4095u) - 2048;
    return float(centered) * 1.0e-4f;
}

static void fill_input(float* dst, size_t n, size_t base = 0) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = input_value(base + i);
    }
}

static Affine make_affine(int compute_iters) {
    Affine a;
    for (int it = 0; it < compute_iters; ++it) {
        a.bias = std::fma(a.bias, kAlpha, kBeta);
        a.scale *= kAlpha;
    }
    return a;
}

static CheckResult allclose_transform(const float* got, size_t n,
                                      size_t base, int compute_iters,
                                      float atol, float rtol) {
    CheckResult r;
    Affine a = make_affine(compute_iters);
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float ref = std::fma(input_value(base + i), a.scale, a.bias);
        float da = std::fabs(got[i] - ref);
        float dr = da / (std::fabs(ref) + 1.0e-9f);
        if (da > r.max_abs) {
            r.max_abs = da;
            r.bad_idx = i;
        }
        if (dr > r.max_rel) r.max_rel = dr;
        if (da > atol && dr > rtol) r.pass = false;
        acc += double(da) * double(da);
    }
    r.l2_err = std::sqrt(float(acc / std::max<size_t>(n, 1)));
    return r;
}

static double logical_gbs(size_t bytes, int iters, double ms) {
    return double(bytes) * double(iters) / (ms * 1.0e6);
}

static void print_roundtrip(const char* name, float gpu_ms, double wall_ms,
                            size_t chunk_bytes, int iters) {
    size_t logical_bytes = 2 * chunk_bytes;
    std::printf("%-24s: gpu %.3f ms, wall %.3f ms, logical %.2f GB/s\n",
                name, gpu_ms, wall_ms, logical_gbs(logical_bytes, iters, wall_ms));
}

static void print_pipeline(const char* name, double wall_ms,
                           size_t chunk_bytes, int chunks, int iters) {
    size_t logical_bytes = 2 * chunk_bytes * size_t(chunks);
    std::printf("%-24s: wall %.3f ms, logical %.2f GB/s\n",
                name, wall_ms, logical_gbs(logical_bytes, iters, wall_ms));
}

}  // namespace

int main(int argc, char** argv) {
    const int mb = std::max(1, arg_int(argc, argv, "MB", 8));
    const int chunks = std::max(1, arg_int(argc, argv, "chunks", 4));
    const int iters = std::max(1, arg_int(argc, argv, "iters", 10));
    const int compute_iters = std::max(0, arg_int(argc, argv, "compute", 64));
    const size_t chunk_elems = size_t(mb) * 1024u * 1024u / sizeof(float);
    const int chunk_n = int(std::min<size_t>(chunk_elems, size_t(1) << 30));
    const size_t elems_per_chunk = size_t(chunk_n);
    const size_t chunk_bytes = elems_per_chunk * sizeof(float);
    const size_t total_elems = elems_per_chunk * size_t(chunks);
    const size_t total_bytes = total_elems * sizeof(float);
    const int grid = (chunk_n + kBlock - 1) / kBlock;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU %s asyncEngineCount=%d deviceOverlap=%s canMapHostMemory=%s\n",
                prop.name, prop.asyncEngineCount,
                prop.deviceOverlap ? "yes" : "no",
                prop.canMapHostMemory ? "yes" : "no");

    std::vector<float> pageable_in(elems_per_chunk);
    std::vector<float> pageable_out(elems_per_chunk, 0.0f);
    fill_input(pageable_in.data(), pageable_in.size());

    PinnedBuffer pinned_in(elems_per_chunk);
    PinnedBuffer pinned_out(elems_per_chunk);
    fill_input(pinned_in.ptr, pinned_in.elems);

    PinnedBuffer pipe_in(total_elems);
    PinnedBuffer pipe_out(total_elems);
    fill_input(pipe_in.ptr, pipe_in.elems);

    DeviceBuffer<float> d_in(total_elems);
    DeviceBuffer<float> d_out(total_elems);

    cudaStream_t stream;
    cudaStream_t stream0;
    cudaStream_t stream1;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaStreamCreate(&stream0));
    CUDA_CHECK(cudaStreamCreate(&stream1));

    CUDA_CHECK(cudaProfilerStart());

    float pageable_gpu_ms = 0.0f;
    double pageable_wall_ms = 0.0;
    {
        NvtxRange range("host_transfer/pageable_sync_roundtrip");
        GpuTimer timer;
        auto t0 = Clock::now();
        timer.start();
        for (int r = 0; r < iters; ++r) {
            CUDA_CHECK(cudaMemcpy(d_in.ptr, pageable_in.data(), chunk_bytes,
                                  cudaMemcpyHostToDevice));
            transfer_compute_kernel<<<grid, kBlock>>>(d_in.ptr, d_out.ptr,
                                                      chunk_n, compute_iters);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
            CUDA_CHECK(cudaMemcpy(pageable_out.data(), d_out.ptr, chunk_bytes,
                                  cudaMemcpyDeviceToHost));
        }
        timer.stop();
        auto t1 = Clock::now();
        pageable_gpu_ms = timer.ms();
        pageable_wall_ms = elapsed_ms(t0, t1);
    }
    report("pageable_roundtrip",
           allclose_transform(pageable_out.data(), pageable_out.size(), 0,
                              compute_iters, 2e-4f, 2e-4f));

    float pinned_gpu_ms = 0.0f;
    double pinned_wall_ms = 0.0;
    {
        NvtxRange range("host_transfer/pinned_async_roundtrip");
        GpuTimer timer;
        auto t0 = Clock::now();
        timer.start(stream);
        for (int r = 0; r < iters; ++r) {
            CUDA_CHECK(cudaMemcpyAsync(d_in.ptr, pinned_in.ptr, chunk_bytes,
                                       cudaMemcpyHostToDevice, stream));
            transfer_compute_kernel<<<grid, kBlock, 0, stream>>>(d_in.ptr, d_out.ptr,
                                                                 chunk_n, compute_iters);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
            CUDA_CHECK(cudaMemcpyAsync(pinned_out.ptr, d_out.ptr, chunk_bytes,
                                       cudaMemcpyDeviceToHost, stream));
        }
        timer.stop(stream);
        auto t1 = Clock::now();
        pinned_gpu_ms = timer.ms();
        pinned_wall_ms = elapsed_ms(t0, t1);
    }
    report("pinned_async_roundtrip",
           allclose_transform(pinned_out.ptr, pinned_out.elems, 0,
                              compute_iters, 2e-4f, 2e-4f));

    double pipeline_wall_ms = 0.0;
    {
        NvtxRange range("host_transfer/pinned_overlap_pipeline");
        auto t0 = Clock::now();
        for (int r = 0; r < iters; ++r) {
            for (int c = 0; c < chunks; ++c) {
                cudaStream_t s = (c & 1) ? stream1 : stream0;
                size_t offset = size_t(c) * elems_per_chunk;
                CUDA_CHECK(cudaMemcpyAsync(d_in.ptr + offset, pipe_in.ptr + offset,
                                           chunk_bytes, cudaMemcpyHostToDevice, s));
                transfer_compute_kernel<<<grid, kBlock, 0, s>>>(
                    d_in.ptr + offset, d_out.ptr + offset, chunk_n, compute_iters);
    KERNEL_CHECK_ASYNC();
                CUDA_CHECK(cudaPeekAtLastError());
                CUDA_CHECK(cudaMemcpyAsync(pipe_out.ptr + offset, d_out.ptr + offset,
                                           chunk_bytes, cudaMemcpyDeviceToHost, s));
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream0));
        CUDA_CHECK(cudaStreamSynchronize(stream1));
        auto t1 = Clock::now();
        pipeline_wall_ms = elapsed_ms(t0, t1);
    }
    report("pinned_overlap_pipeline",
           allclose_transform(pipe_out.ptr, pipe_out.elems, 0,
                              compute_iters, 2e-4f, 2e-4f));

    CUDA_CHECK(cudaProfilerStop());

    std::printf("host transfer shape MB=%d chunks=%d iters=%d compute=%d "
                "chunk_bytes=%zu total_bytes=%zu\n",
                mb, chunks, iters, compute_iters, chunk_bytes, total_bytes);
    print_roundtrip("pageable_sync", pageable_gpu_ms, pageable_wall_ms,
                    chunk_bytes, iters);
    print_roundtrip("pinned_async", pinned_gpu_ms, pinned_wall_ms,
                    chunk_bytes, iters);
    print_pipeline("pinned_pipeline", pipeline_wall_ms,
                   chunk_bytes, chunks, iters);
    std::printf("Nsight Systems expectation: pageable_sync shows blocking CUDA API calls; "
                "pinned_async uses async H2D/D2H in one stream; pinned_pipeline can overlap "
                "H2D, kernel, and D2H across streams when copy engines are available.\n");
    std::printf("profile with: nsys profile --trace=cuda,nvtx,osrt "
                "--capture-range=cudaProfilerApi --capture-range-end=stop "
                "./host_transfer_profile ...\n");

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaStreamDestroy(stream0));
    CUDA_CHECK(cudaStreamDestroy(stream1));
    return 0;
}
