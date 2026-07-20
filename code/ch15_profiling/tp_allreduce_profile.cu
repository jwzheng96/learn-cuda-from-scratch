/*
 * 学习目标: 比较双 GPU sequential、bidirectional 与 overlapped all-reduce
 * 参数: --src=0 --dst=1 --MB=64
 * 预期输出: 三条 all-reduce 路径结果等价或明确 SKIP
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#tp-allreduce-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 2 GPU with P2P access
 */
// =============================================================================
// tp_allreduce_profile.cu — profile tensor-parallel all-reduce shape without NCCL.
//
// 学习目标:
//   1. 用纯 CUDA Runtime 模拟 2-GPU tensor parallel all-reduce 的通信形态
//   2. 对比串行 peer copy + reduce、双向 P2P 并发、通信与 compute stream overlap
//   3. 在 Nsight Systems 中观察 Memcpy P2P、reduce kernel、compute kernel 是否在 critical path
//
// 参数:
//   --src=0        GPU 0 / rank 0
//   --dst=1        GPU 1 / rank 1
//   --MB=64        每个 rank 的 activation shard MiB
//   --iters=20     重复次数
//   --compute=128  overlap demo 中每元素 FMA 次数
//
// 预期输出:
//   [sequential_allreduce_gpu0] PASS ...
//   [bidirectional_allreduce_gpu0] PASS ...
//   [overlap_allreduce_gpu0] PASS ...
//   或 [tp_allreduce] SKIP ...
//
// 对应 HTML: docs/ch15-profiling/index.html#tp-allreduce-profile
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

__global__ void vector_sum_kernel(const float* local, const float* peer,
                                  float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = local[i] + peer[i];
}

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

static float elapsed_ms(std::chrono::steady_clock::time_point start,
                        std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<float, std::milli>(end - start).count();
}

static void sync_device(int dev) {
    CUDA_CHECK(cudaSetDevice(dev));
    CUDA_CHECK(cudaDeviceSynchronize());
}

static void copy_to_host(const DeviceAllocation& d, std::vector<float>& h) {
    CUDA_CHECK(cudaSetDevice(d.device));
    CUDA_CHECK(cudaMemcpy(h.data(), d.ptr, d.bytes(), cudaMemcpyDeviceToHost));
}

static float run_sequential(int dev0, int dev1, int n, int iters,
                            cudaStream_t s0, cudaStream_t s1,
                            const DeviceAllocation& d0_local,
                            const DeviceAllocation& d1_local,
                            DeviceAllocation& d0_peer,
                            DeviceAllocation& d1_peer,
                            DeviceAllocation& d0_out,
                            DeviceAllocation& d1_out) {
    const int grid = (n + kBlock - 1) / kBlock;
    NvtxRange range("tp_allreduce/sequential_copy_reduce");
    auto start = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaSetDevice(dev0));
        CUDA_CHECK(cudaMemcpyPeerAsync(d0_peer.ptr, dev0, d1_local.ptr, dev1,
                                       d0_peer.bytes(), s0));
        vector_sum_kernel<<<grid, kBlock, 0, s0>>>(d0_local.ptr, d0_peer.ptr, d0_out.ptr, n);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());
        CUDA_CHECK(cudaStreamSynchronize(s0));

        CUDA_CHECK(cudaSetDevice(dev1));
        CUDA_CHECK(cudaMemcpyPeerAsync(d1_peer.ptr, dev1, d0_local.ptr, dev0,
                                       d1_peer.bytes(), s1));
        vector_sum_kernel<<<grid, kBlock, 0, s1>>>(d1_local.ptr, d1_peer.ptr, d1_out.ptr, n);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());
        CUDA_CHECK(cudaStreamSynchronize(s1));
    }
    sync_device(dev0);
    sync_device(dev1);
    return elapsed_ms(start, std::chrono::steady_clock::now());
}

static float run_bidirectional(int dev0, int dev1, int n, int iters,
                               cudaStream_t s0, cudaStream_t s1,
                               const DeviceAllocation& d0_local,
                               const DeviceAllocation& d1_local,
                               DeviceAllocation& d0_peer,
                               DeviceAllocation& d1_peer,
                               DeviceAllocation& d0_out,
                               DeviceAllocation& d1_out) {
    const int grid = (n + kBlock - 1) / kBlock;
    NvtxRange range("tp_allreduce/bidirectional_p2p_reduce");
    auto start = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaSetDevice(dev0));
        CUDA_CHECK(cudaMemcpyPeerAsync(d0_peer.ptr, dev0, d1_local.ptr, dev1,
                                       d0_peer.bytes(), s0));
        vector_sum_kernel<<<grid, kBlock, 0, s0>>>(d0_local.ptr, d0_peer.ptr, d0_out.ptr, n);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());

        CUDA_CHECK(cudaSetDevice(dev1));
        CUDA_CHECK(cudaMemcpyPeerAsync(d1_peer.ptr, dev1, d0_local.ptr, dev0,
                                       d1_peer.bytes(), s1));
        vector_sum_kernel<<<grid, kBlock, 0, s1>>>(d1_local.ptr, d1_peer.ptr, d1_out.ptr, n);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());
    }
    sync_device(dev0);
    sync_device(dev1);
    return elapsed_ms(start, std::chrono::steady_clock::now());
}

static float run_overlap(int dev0, int dev1, int n, int iters, int compute_iters,
                         cudaStream_t comm0, cudaStream_t comm1,
                         cudaStream_t compute0, cudaStream_t compute1,
                         const DeviceAllocation& d0_local,
                         const DeviceAllocation& d1_local,
                         DeviceAllocation& d0_peer,
                         DeviceAllocation& d1_peer,
                         DeviceAllocation& d0_out,
                         DeviceAllocation& d1_out,
                         DeviceAllocation& d0_work,
                         DeviceAllocation& d1_work) {
    const int grid = (n + kBlock - 1) / kBlock;
    NvtxRange range("tp_allreduce/p2p_reduce_overlap_compute");
    auto start = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        CUDA_CHECK(cudaSetDevice(dev0));
        CUDA_CHECK(cudaMemcpyPeerAsync(d0_peer.ptr, dev0, d1_local.ptr, dev1,
                                       d0_peer.bytes(), comm0));
        vector_sum_kernel<<<grid, kBlock, 0, comm0>>>(d0_local.ptr, d0_peer.ptr, d0_out.ptr, n);
    KERNEL_CHECK_ASYNC();
        fma_stress_kernel<<<grid, kBlock, 0, compute0>>>(d0_work.ptr, n, compute_iters);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());

        CUDA_CHECK(cudaSetDevice(dev1));
        CUDA_CHECK(cudaMemcpyPeerAsync(d1_peer.ptr, dev1, d0_local.ptr, dev0,
                                       d1_peer.bytes(), comm1));
        vector_sum_kernel<<<grid, kBlock, 0, comm1>>>(d1_local.ptr, d1_peer.ptr, d1_out.ptr, n);
    KERNEL_CHECK_ASYNC();
        fma_stress_kernel<<<grid, kBlock, 0, compute1>>>(d1_work.ptr, n, compute_iters);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());
    }
    sync_device(dev0);
    sync_device(dev1);
    return elapsed_ms(start, std::chrono::steady_clock::now());
}

static void print_mode(const char* name, float ms, size_t bytes, int iters) {
    double copied = double(bytes) * 2.0 * double(iters);
    std::printf("%-18s: %.3f ms total, P2P payload %.2f GB/s, %.1f MiB x 2 x %d\n",
                name, ms, copied / (double(ms) * 1.0e6),
                double(bytes) / (1024.0 * 1024.0), iters);
}

}  // namespace

int main(int argc, char** argv) {
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count < 2) {
        std::printf("[tp_allreduce] SKIP  need at least 2 CUDA devices, found %d\n",
                    device_count);
        return 0;
    }

    const int dev0 = arg_int(argc, argv, "src", 0);
    const int dev1 = arg_int(argc, argv, "dst", 1);
    const int mb = std::max(1, arg_int(argc, argv, "MB", 64));
    const int iters = std::max(1, arg_int(argc, argv, "iters", 20));
    const int compute_iters = std::max(1, arg_int(argc, argv, "compute", 128));

    if (dev0 < 0 || dev1 < 0 || dev0 >= device_count || dev1 >= device_count || dev0 == dev1) {
        std::printf("[tp_allreduce] SKIP  invalid devices, device_count=%d src=%d dst=%d\n",
                    device_count, dev0, dev1);
        return 0;
    }

    bool direct_0_to_1 = false;
    bool direct_1_to_0 = false;
    enable_peer_if_possible(dev0, dev1, &direct_0_to_1);
    enable_peer_if_possible(dev1, dev0, &direct_1_to_0);
    std::printf("TP all-reduce P2P direct src->dst=%s dst->src=%s (src=%d dst=%d)\n",
                direct_0_to_1 ? "yes" : "no",
                direct_1_to_0 ? "yes" : "no", dev0, dev1);
    if (!direct_0_to_1 || !direct_1_to_0) {
        std::printf("[tp_allreduce] SKIP  need bidirectional P2P for this toy all-reduce; check nvidia-smi topo -m\n");
        return 0;
    }

    const size_t elems = size_t(mb) * 1024u * 1024u / sizeof(float);
    const int n = int(std::min<size_t>(elems, size_t(1) << 30));
    std::vector<float> h0 = make_random(elems, 3001, 0.5f);
    std::vector<float> h1 = make_random(elems, 3002, 0.5f);
    std::vector<float> h_ref(elems);
    for (size_t i = 0; i < elems; ++i) h_ref[i] = h0[i] + h1[i];

    DeviceAllocation d0_local(dev0, elems), d0_peer(dev0, elems), d0_work(dev0, elems);
    DeviceAllocation d1_local(dev1, elems), d1_peer(dev1, elems), d1_work(dev1, elems);
    DeviceAllocation d0_seq_out(dev0, elems), d0_bidi_out(dev0, elems), d0_overlap_out(dev0, elems);
    DeviceAllocation d1_seq_out(dev1, elems), d1_bidi_out(dev1, elems), d1_overlap_out(dev1, elems);

    CUDA_CHECK(cudaSetDevice(dev0));
    CUDA_CHECK(cudaMemcpy(d0_local.ptr, h0.data(), d0_local.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d0_work.ptr, h0.data(), d0_work.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaSetDevice(dev1));
    CUDA_CHECK(cudaMemcpy(d1_local.ptr, h1.data(), d1_local.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d1_work.ptr, h1.data(), d1_work.bytes(), cudaMemcpyHostToDevice));

    cudaStream_t comm0 = nullptr, comm1 = nullptr, compute0 = nullptr, compute1 = nullptr;
    CUDA_CHECK(cudaSetDevice(dev0));
    CUDA_CHECK(cudaStreamCreate(&comm0));
    CUDA_CHECK(cudaStreamCreate(&compute0));
    CUDA_CHECK(cudaSetDevice(dev1));
    CUDA_CHECK(cudaStreamCreate(&comm1));
    CUDA_CHECK(cudaStreamCreate(&compute1));

    std::vector<float> h_out0(elems), h_out1(elems);

    CUDA_CHECK(cudaProfilerStart());
    float seq_ms = run_sequential(dev0, dev1, n, iters, comm0, comm1,
                                  d0_local, d1_local, d0_peer, d1_peer,
                                  d0_seq_out, d1_seq_out);

    float bidi_ms = run_bidirectional(dev0, dev1, n, iters, comm0, comm1,
                                      d0_local, d1_local, d0_peer, d1_peer,
                                      d0_bidi_out, d1_bidi_out);

    float overlap_ms = run_overlap(dev0, dev1, n, iters, compute_iters,
                                   comm0, comm1, compute0, compute1,
                                   d0_local, d1_local, d0_peer, d1_peer,
                                   d0_overlap_out, d1_overlap_out, d0_work, d1_work);
    CUDA_CHECK(cudaProfilerStop());

    copy_to_host(d0_seq_out, h_out0);
    copy_to_host(d1_seq_out, h_out1);
    report("sequential_allreduce_gpu0", allclose(h_out0, h_ref, 0.0f, 0.0f));
    report("sequential_allreduce_gpu1", allclose(h_out1, h_ref, 0.0f, 0.0f));

    copy_to_host(d0_bidi_out, h_out0);
    copy_to_host(d1_bidi_out, h_out1);
    report("bidirectional_allreduce_gpu0", allclose(h_out0, h_ref, 0.0f, 0.0f));
    report("bidirectional_allreduce_gpu1", allclose(h_out1, h_ref, 0.0f, 0.0f));

    copy_to_host(d0_overlap_out, h_out0);
    copy_to_host(d1_overlap_out, h_out1);
    report("overlap_allreduce_gpu0", allclose(h_out0, h_ref, 0.0f, 0.0f));
    report("overlap_allreduce_gpu1", allclose(h_out1, h_ref, 0.0f, 0.0f));

    print_mode("sequential", seq_ms, d0_local.bytes(), iters);
    print_mode("bidirectional", bidi_ms, d0_local.bytes(), iters);
    print_mode("overlap_compute", overlap_ms, d0_local.bytes(), iters);
    double compute_ops = double(n) * double(compute_iters) * 2.0 * double(iters) * 2.0;
    std::printf("overlap compute stream: %.2f GFLOP/s aggregate toy work\n",
                gflops(compute_ops, overlap_ms));
    std::printf("profile with: nsys profile --trace=cuda,nvtx,osrt "
                "--capture-range=cudaProfilerApi --capture-range-end=stop "
                "./tp_allreduce_profile --src=%d --dst=%d --MB=%d --iters=%d --compute=%d\n",
                dev0, dev1, mb, iters, compute_iters);

    CUDA_CHECK(cudaSetDevice(dev0));
    CUDA_CHECK(cudaStreamDestroy(comm0));
    CUDA_CHECK(cudaStreamDestroy(compute0));
    CUDA_CHECK(cudaSetDevice(dev1));
    CUDA_CHECK(cudaStreamDestroy(comm1));
    CUDA_CHECK(cudaStreamDestroy(compute1));
    CUDA_CHECK(cudaSetDevice(dev0));
    return 0;
}
