/*
 * 学习目标: 测量双 GPU P2P copy 与 copy/compute overlap
 * 参数: --src=0 --dst=1 --MB=64
 * 预期输出: P2P/overlap 数据校验 PASS 或明确 SKIP
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#multi-gpu-p2p
 * 硬件要求: CUDA 12.4+, sm_75+, 2 GPU with P2P access
 */
// =============================================================================
// multi_gpu_p2p_profile.cu — profile peer-to-peer copies and overlap.
//
// 学习目标:
//   1. 用 CUDA runtime 检查多 GPU P2P / NVLink / PCIe peer access 能力
//   2. 测量 activation/KV shard 风格的 cudaMemcpyPeerAsync 传输带宽
//   3. 用 Nsight Systems 观察 copy engine、compute stream 与通信 overlap
//
// 参数:
//   --src=0        source GPU id
//   --dst=1        destination GPU id
//   --MB=256       每次传输 MiB
//   --iters=20     重复次数
//   --compute=256  overlap demo 中每元素 FMA 次数
//
// 预期输出:
//   [p2p_copy] PASS ...
//   [overlap_copy] PASS ...
//   P2P direct access ...
//
// 对应 HTML: docs/ch15-profiling/index.html#multi-gpu-p2p
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

struct DeviceAllocation {
    int device = -1;
    float* ptr = nullptr;
    size_t elems = 0;

    DeviceAllocation() = default;
    DeviceAllocation(int dev, size_t n) { allocate(dev, n); }
    ~DeviceAllocation() { free_(); }

    DeviceAllocation(const DeviceAllocation&) = delete;
    DeviceAllocation& operator=(const DeviceAllocation&) = delete;

    void allocate(int dev, size_t n) {
        free_();
        device = dev;
        elems = n;
        CUDA_CHECK(cudaSetDevice(device));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), elems * sizeof(float)));
    }

    void free_() {
        if (ptr) {
            CUDA_CHECK(cudaSetDevice(device));
            CUDA_CHECK(cudaFree(ptr));
            ptr = nullptr;
            elems = 0;
            device = -1;
        }
    }

    size_t bytes() const { return elems * sizeof(float); }
};

__global__ void fma_stress_kernel(float* x, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    #pragma unroll 4
    for (int it = 0; it < iters; ++it) {
        v = fmaf(v, 1.000001f, 1.0e-6f);
    }
    x[i] = v;
}

static void enable_peer_if_possible(int src, int dst, bool* direct) {
    int can = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can, src, dst));
    *direct = (can != 0);
    if (!can) return;
    CUDA_CHECK(cudaSetDevice(src));
    CUDA_CHECK(cudaDeviceEnablePeerAccess(dst, 0));
}

static double bandwidth_gbs(size_t bytes, int iters, float ms) {
    return double(bytes) * double(iters) / (double(ms) * 1.0e6);
}

static void fill_expected(std::vector<float>& out, const std::vector<float>& src,
                          bool compute, int compute_iters) {
    out = src;
    if (!compute) return;
    for (float& x : out) {
        for (int it = 0; it < compute_iters; ++it) {
            x = std::fma(x, 1.000001f, 1.0e-6f);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count < 2) {
        std::printf("[p2p] SKIP  need at least 2 CUDA devices, found %d\n", device_count);
        return 0;
    }

    const int src_dev = arg_int(argc, argv, "src", 0);
    const int dst_dev = arg_int(argc, argv, "dst", 1);
    const int mb = std::max(1, arg_int(argc, argv, "MB", 256));
    const int iters = std::max(1, arg_int(argc, argv, "iters", 20));
    const int compute_iters = std::max(1, arg_int(argc, argv, "compute", 256));

    if (src_dev < 0 || dst_dev < 0 || src_dev >= device_count ||
        dst_dev >= device_count || src_dev == dst_dev) {
        std::printf("[p2p] SKIP  invalid src/dst, device_count=%d src=%d dst=%d\n",
                    device_count, src_dev, dst_dev);
        return 0;
    }

    bool direct_src_to_dst = false;
    bool direct_dst_to_src = false;
    enable_peer_if_possible(src_dev, dst_dev, &direct_src_to_dst);
    enable_peer_if_possible(dst_dev, src_dev, &direct_dst_to_src);
    std::printf("P2P direct access src->dst=%s dst->src=%s (src=%d dst=%d)\n",
                direct_src_to_dst ? "yes" : "no",
                direct_dst_to_src ? "yes" : "no",
                src_dev, dst_dev);

    if (!direct_src_to_dst) {
        std::printf("[p2p] SKIP  no direct peer access from %d to %d; check topology with nvidia-smi topo -m\n",
                    src_dev, dst_dev);
        return 0;
    }

    const size_t elems = size_t(mb) * 1024u * 1024u / sizeof(float);
    std::vector<float> h_src = make_random(elems, 2028, 1.0f);
    std::vector<float> h_out(elems, 0.0f);
    std::vector<float> h_ref(elems, 0.0f);

    DeviceAllocation d_src(src_dev, elems);
    DeviceAllocation d_dst(dst_dev, elems);
    DeviceAllocation d_work(dst_dev, elems);

    CUDA_CHECK(cudaSetDevice(src_dev));
    CUDA_CHECK(cudaMemcpy(d_src.ptr, h_src.data(), d_src.bytes(), cudaMemcpyHostToDevice));

    cudaStream_t copy_stream = nullptr;
    cudaStream_t compute_stream = nullptr;
    cudaEvent_t overlap_start = nullptr;
    cudaEvent_t copy_done = nullptr;
    cudaEvent_t compute_done = nullptr;
    CUDA_CHECK(cudaSetDevice(dst_dev));
    CUDA_CHECK(cudaStreamCreate(&copy_stream));
    CUDA_CHECK(cudaStreamCreate(&compute_stream));
    CUDA_CHECK(cudaEventCreate(&overlap_start));
    CUDA_CHECK(cudaEventCreate(&copy_done));
    CUDA_CHECK(cudaEventCreate(&compute_done));

    CUDA_CHECK(cudaMemset(d_dst.ptr, 0, d_dst.bytes()));
    CUDA_CHECK(cudaMemcpyPeerAsync(d_dst.ptr, dst_dev, d_src.ptr, src_dev,
                                   d_dst.bytes(), copy_stream));
    CUDA_CHECK(cudaStreamSynchronize(copy_stream));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_dst.ptr, d_dst.bytes(), cudaMemcpyDeviceToHost));
    fill_expected(h_ref, h_src, false, compute_iters);
    report("p2p_copy", allclose(h_out, h_ref, 0.0f, 0.0f));

    CUDA_CHECK(cudaProfilerStart());

    float p2p_ms = 0.0f;
    {
        NvtxRange range("multi_gpu/p2p_copy_only");
        GpuTimer timer;
        timer.start(copy_stream);
        for (int i = 0; i < iters; ++i) {
            CUDA_CHECK(cudaMemcpyPeerAsync(d_dst.ptr, dst_dev, d_src.ptr, src_dev,
                                           d_dst.bytes(), copy_stream));
        }
        timer.stop(copy_stream);
        CUDA_CHECK(cudaStreamSynchronize(copy_stream));
        p2p_ms = timer.ms();
    }

    CUDA_CHECK(cudaMemcpy(d_work.ptr, h_src.data(), d_work.bytes(), cudaMemcpyHostToDevice));
    const int n = int(std::min<size_t>(elems, size_t(1) << 30));
    const int grid = (n + kBlock - 1) / kBlock;
    float overlap_ms = 0.0f;
    {
        NvtxRange range("multi_gpu/p2p_copy_overlap_compute");
        CUDA_CHECK(cudaEventRecord(overlap_start, copy_stream));
        CUDA_CHECK(cudaStreamWaitEvent(compute_stream, overlap_start, 0));
        for (int i = 0; i < iters; ++i) {
            CUDA_CHECK(cudaMemcpyPeerAsync(d_dst.ptr, dst_dev, d_src.ptr, src_dev,
                                           d_dst.bytes(), copy_stream));
            fma_stress_kernel<<<grid, kBlock, 0, compute_stream>>>(
                d_work.ptr, n, compute_iters);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        CUDA_CHECK(cudaEventRecord(copy_done, copy_stream));
        CUDA_CHECK(cudaEventRecord(compute_done, compute_stream));
        CUDA_CHECK(cudaEventSynchronize(copy_done));
        CUDA_CHECK(cudaEventSynchronize(compute_done));
        float copy_ms = 0.0f;
        float compute_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&copy_ms, overlap_start, copy_done));
        CUDA_CHECK(cudaEventElapsedTime(&compute_ms, overlap_start, compute_done));
        CUDA_CHECK(cudaStreamSynchronize(copy_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        KERNEL_CHECK();
        overlap_ms = std::max(copy_ms, compute_ms);
    }

    CUDA_CHECK(cudaProfilerStop());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_dst.ptr, d_dst.bytes(), cudaMemcpyDeviceToHost));
    fill_expected(h_ref, h_src, false, compute_iters);
    report("overlap_copy", allclose(h_out, h_ref, 0.0f, 0.0f));

    double p2p_gbs = bandwidth_gbs(d_dst.bytes(), iters, p2p_ms);
    double overlap_copy_gbs = bandwidth_gbs(d_dst.bytes(), iters, overlap_ms);
    double compute_ops = double(n) * double(compute_iters) * 2.0 * double(iters);
    double overlap_gflops = gflops(compute_ops, overlap_ms);
    std::printf("P2P copy only : %.3f ms total, %.2f GB/s, %.1f MiB x %d\n",
                p2p_ms, p2p_gbs, double(mb), iters);
    std::printf("P2P + compute : %.3f ms total, copy-equivalent %.2f GB/s, %.2f GFLOP/s compute stream\n",
                overlap_ms, overlap_copy_gbs, overlap_gflops);
    std::printf("profile with: nsys profile --trace=cuda,nvtx,osrt "
                "--capture-range=cudaProfilerApi --capture-range-end=stop "
                "./multi_gpu_p2p_profile ...\n");

    CUDA_CHECK(cudaSetDevice(dst_dev));
    CUDA_CHECK(cudaEventDestroy(overlap_start));
    CUDA_CHECK(cudaEventDestroy(copy_done));
    CUDA_CHECK(cudaEventDestroy(compute_done));
    CUDA_CHECK(cudaStreamDestroy(copy_stream));
    CUDA_CHECK(cudaStreamDestroy(compute_stream));
    return 0;
}
