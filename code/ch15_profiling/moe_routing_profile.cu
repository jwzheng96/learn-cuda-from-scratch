/*
 * 学习目标: 比较 padded 与 compact MoE expert routing
 * 参数: --T=4096 --H=1024 --E=8
 * 预期输出: padded/compact 聚合结果等价并报告 padding waste
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#moe-routing-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// moe_routing_profile.cu — profile MoE expert routing and padding waste.
//
// 学习目标:
//   1. 观察 MoE token dispatch / expert padding / gather 的 timeline 和带宽
//   2. 对比 per-expert fixed capacity 与 compact token routing 的无效工作
//   3. 建立 expert load balance、capacity factor、token compaction 的优化动机
//
// 参数:
//   --T=4096        token 数
//   --H=1024        hidden size
//   --E=8           expert 数
//   --capacity=0    每 expert padded capacity；0 表示按最大 expert load 自动设置
//   --repeats=20    重复次数, 用于放大 profiler 信号
//
// 预期输出:
//   [padded_moe] PASS ...
//   [compact_moe] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#moe-routing-profile
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <cmath>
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

__global__ void padded_dispatch_kernel(const float* x, const int* expert_ids,
                                       const int* token_ranks, float* routed,
                                       int T, int H, int capacity) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = T * H;
    if (idx >= n) return;
    int t = idx / H;
    int h = idx - t * H;
    int e = expert_ids[t];
    int r = token_ranks[t];
    routed[(size_t(e) * capacity + r) * H + h] = x[idx];
}

__global__ void padded_expert_affine_kernel(const float* routed,
                                            const float* expert_scale,
                                            const float* expert_bias,
                                            float* expert_out,
                                            int E, int capacity, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = E * capacity * H;
    if (idx >= total) return;
    int slot = idx / H;
    int e = slot / capacity;
    expert_out[idx] = fmaf(routed[idx], expert_scale[e], expert_bias[e]);
}

__global__ void padded_gather_kernel(const float* expert_out,
                                     const int* expert_ids,
                                     const int* token_ranks,
                                     float* y, int T, int H, int capacity) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = T * H;
    if (idx >= n) return;
    int t = idx / H;
    int h = idx - t * H;
    int e = expert_ids[t];
    int r = token_ranks[t];
    y[idx] = expert_out[(size_t(e) * capacity + r) * H + h];
}

__global__ void compact_dispatch_kernel(const float* x, const int* compact_pos,
                                        float* routed, int T, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = T * H;
    if (idx >= n) return;
    int t = idx / H;
    int h = idx - t * H;
    int dst = compact_pos[t];
    routed[size_t(dst) * H + h] = x[idx];
}

__global__ void compact_expert_affine_kernel(const float* routed,
                                             const int* compact_expert_ids,
                                             const float* expert_scale,
                                             const float* expert_bias,
                                             float* expert_out,
                                             int T, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = T * H;
    if (idx >= n) return;
    int slot = idx / H;
    int e = compact_expert_ids[slot];
    expert_out[idx] = fmaf(routed[idx], expert_scale[e], expert_bias[e]);
}

__global__ void compact_gather_kernel(const float* expert_out,
                                      const int* compact_pos,
                                      float* y, int T, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = T * H;
    if (idx >= n) return;
    int t = idx / H;
    int h = idx - t * H;
    int src = compact_pos[t];
    y[idx] = expert_out[size_t(src) * H + h];
}

static void make_expert_ids(std::vector<int>& expert_ids, int T, int E) {
    for (int t = 0; t < T; ++t) {
        int bucket = t % 16;
        if (bucket < 7) {
            expert_ids[size_t(t)] = 0;
        } else if (bucket < 10 && E > 1) {
            expert_ids[size_t(t)] = 1;
        } else {
            expert_ids[size_t(t)] = (t * 7 + 3) % E;
        }
    }
}

static void build_routing_metadata(const std::vector<int>& expert_ids,
                                   std::vector<int>& token_ranks,
                                   std::vector<int>& counts,
                                   std::vector<int>& offsets,
                                   std::vector<int>& compact_pos,
                                   std::vector<int>& compact_expert_ids,
                                   int E) {
    int T = int(expert_ids.size());
    counts.assign(size_t(E), 0);
    token_ranks.assign(size_t(T), 0);
    for (int t = 0; t < T; ++t) {
        int e = expert_ids[size_t(t)];
        token_ranks[size_t(t)] = counts[size_t(e)]++;
    }

    offsets.assign(size_t(E + 1), 0);
    for (int e = 0; e < E; ++e) {
        offsets[size_t(e + 1)] = offsets[size_t(e)] + counts[size_t(e)];
    }

    compact_pos.assign(size_t(T), 0);
    compact_expert_ids.assign(size_t(T), 0);
    for (int t = 0; t < T; ++t) {
        int e = expert_ids[size_t(t)];
        int pos = offsets[size_t(e)] + token_ranks[size_t(t)];
        compact_pos[size_t(t)] = pos;
        compact_expert_ids[size_t(pos)] = e;
    }
}

static void expert_affine_cpu(const std::vector<float>& x,
                              const std::vector<int>& expert_ids,
                              const std::vector<float>& expert_scale,
                              const std::vector<float>& expert_bias,
                              std::vector<float>& y,
                              int T, int H) {
    for (int t = 0; t < T; ++t) {
        int e = expert_ids[size_t(t)];
        for (int h = 0; h < H; ++h) {
            size_t idx = size_t(t) * H + h;
            y[idx] = std::fma(x[idx], expert_scale[size_t(e)],
                              expert_bias[size_t(e)]);
        }
    }
}

static void launch_padded(const DeviceBuffer<float>& x,
                          const DeviceBuffer<int>& expert_ids,
                          const DeviceBuffer<int>& token_ranks,
                          const DeviceBuffer<float>& expert_scale,
                          const DeviceBuffer<float>& expert_bias,
                          DeviceBuffer<float>& routed,
                          DeviceBuffer<float>& expert_out,
                          DeviceBuffer<float>& y,
                          int T, int H, int E, int capacity,
                          cudaStream_t stream, bool check_launch) {
    int token_elems = T * H;
    int padded_elems = E * capacity * H;
    int token_grid = (token_elems + kBlock - 1) / kBlock;
    int padded_grid = (padded_elems + kBlock - 1) / kBlock;
    padded_dispatch_kernel<<<token_grid, kBlock, 0, stream>>>(
        x.ptr, expert_ids.ptr, token_ranks.ptr, routed.ptr, T, H, capacity);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
    padded_expert_affine_kernel<<<padded_grid, kBlock, 0, stream>>>(
        routed.ptr, expert_scale.ptr, expert_bias.ptr, expert_out.ptr, E, capacity, H);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
    padded_gather_kernel<<<token_grid, kBlock, 0, stream>>>(
        expert_out.ptr, expert_ids.ptr, token_ranks.ptr, y.ptr, T, H, capacity);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
}

static void launch_compact(const DeviceBuffer<float>& x,
                           const DeviceBuffer<int>& compact_pos,
                           const DeviceBuffer<int>& compact_expert_ids,
                           const DeviceBuffer<float>& expert_scale,
                           const DeviceBuffer<float>& expert_bias,
                           DeviceBuffer<float>& routed,
                           DeviceBuffer<float>& expert_out,
                           DeviceBuffer<float>& y,
                           int T, int H, cudaStream_t stream,
                           bool check_launch) {
    int elems = T * H;
    int grid = (elems + kBlock - 1) / kBlock;
    compact_dispatch_kernel<<<grid, kBlock, 0, stream>>>(
        x.ptr, compact_pos.ptr, routed.ptr, T, H);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
    compact_expert_affine_kernel<<<grid, kBlock, 0, stream>>>(
        routed.ptr, compact_expert_ids.ptr, expert_scale.ptr, expert_bias.ptr,
        expert_out.ptr, T, H);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
    compact_gather_kernel<<<grid, kBlock, 0, stream>>>(
        expert_out.ptr, compact_pos.ptr, y.ptr, T, H);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
}

static double effective_gbs(double bytes_per_repeat, int repeats, float ms) {
    return (bytes_per_repeat * double(repeats)) / (double(ms) * 1.0e6);
}

}  // namespace

int main(int argc, char** argv) {
    const int T = std::max(1, arg_int(argc, argv, "T", 4096));
    const int H = std::max(1, arg_int(argc, argv, "H", 1024));
    const int E = std::max(1, arg_int(argc, argv, "E", 8));
    const int repeats = std::max(1, arg_int(argc, argv, "repeats", 20));
    int requested_capacity = arg_int(argc, argv, "capacity", 0);

    std::vector<int> h_expert_ids(size_t(T));
    make_expert_ids(h_expert_ids, T, E);

    std::vector<int> h_token_ranks;
    std::vector<int> h_counts;
    std::vector<int> h_offsets;
    std::vector<int> h_compact_pos;
    std::vector<int> h_compact_expert_ids;
    build_routing_metadata(h_expert_ids, h_token_ranks, h_counts, h_offsets,
                           h_compact_pos, h_compact_expert_ids, E);

    int max_count = *std::max_element(h_counts.begin(), h_counts.end());
    int capacity = requested_capacity > 0 ? requested_capacity : max_count;
    if (capacity < max_count) {
        std::printf("requested capacity=%d is smaller than max expert load=%d; "
                    "using %d to keep this tutorial example drop-free.\n",
                    requested_capacity, max_count, max_count);
        capacity = max_count;
    }

    std::vector<float> h_x = make_random(size_t(T) * H, 2601, 0.2f);
    std::vector<float> h_scale(size_t(E));
    std::vector<float> h_bias(size_t(E));
    for (int e = 0; e < E; ++e) {
        h_scale[size_t(e)] = 0.8f + 0.03f * float(e);
        h_bias[size_t(e)] = 0.001f * float(e - E / 2);
    }

    std::vector<float> h_ref(size_t(T) * H);
    expert_affine_cpu(h_x, h_expert_ids, h_scale, h_bias, h_ref, T, H);

    DeviceBuffer<float> d_x(size_t(T) * H);
    DeviceBuffer<int> d_expert_ids(size_t(T));
    DeviceBuffer<int> d_token_ranks(size_t(T));
    DeviceBuffer<int> d_compact_pos(size_t(T));
    DeviceBuffer<int> d_compact_expert_ids(size_t(T));
    DeviceBuffer<float> d_scale(size_t(E));
    DeviceBuffer<float> d_bias(size_t(E));
    DeviceBuffer<float> d_padded_routed(size_t(E) * capacity * H);
    DeviceBuffer<float> d_padded_expert_out(size_t(E) * capacity * H);
    DeviceBuffer<float> d_compact_routed(size_t(T) * H);
    DeviceBuffer<float> d_compact_expert_out(size_t(T) * H);
    DeviceBuffer<float> d_padded_y(size_t(T) * H);
    DeviceBuffer<float> d_compact_y(size_t(T) * H);

    d_x.copy_from_host(h_x.data());
    d_expert_ids.copy_from_host(h_expert_ids.data());
    d_token_ranks.copy_from_host(h_token_ranks.data());
    d_compact_pos.copy_from_host(h_compact_pos.data());
    d_compact_expert_ids.copy_from_host(h_compact_expert_ids.data());
    d_scale.copy_from_host(h_scale.data());
    d_bias.copy_from_host(h_bias.data());
    CUDA_CHECK(cudaMemset(d_padded_routed.ptr, 0, d_padded_routed.bytes()));
    CUDA_CHECK(cudaMemset(d_padded_expert_out.ptr, 0, d_padded_expert_out.bytes()));
    CUDA_CHECK(cudaMemset(d_compact_routed.ptr, 0, d_compact_routed.bytes()));
    CUDA_CHECK(cudaMemset(d_compact_expert_out.ptr, 0, d_compact_expert_out.bytes()));

    launch_padded(d_x, d_expert_ids, d_token_ranks, d_scale, d_bias,
                  d_padded_routed, d_padded_expert_out, d_padded_y,
                  T, H, E, capacity, 0, true);
    KERNEL_CHECK();
    launch_compact(d_x, d_compact_pos, d_compact_expert_ids, d_scale, d_bias,
                   d_compact_routed, d_compact_expert_out, d_compact_y,
                   T, H, 0, true);
    KERNEL_CHECK();

    CUDA_CHECK(cudaProfilerStart());

    GpuTimer padded_timer;
    {
        NvtxRange range("moe/padded_capacity_dispatch_compute_gather");
        padded_timer.start();
        for (int r = 0; r < repeats; ++r) {
            launch_padded(d_x, d_expert_ids, d_token_ranks, d_scale, d_bias,
                          d_padded_routed, d_padded_expert_out, d_padded_y,
                          T, H, E, capacity, 0, false);
        }
        CUDA_CHECK(cudaPeekAtLastError());
        padded_timer.stop();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    float padded_ms = padded_timer.ms();

    GpuTimer compact_timer;
    {
        NvtxRange range("moe/compact_token_dispatch_compute_gather");
        compact_timer.start();
        for (int r = 0; r < repeats; ++r) {
            launch_compact(d_x, d_compact_pos, d_compact_expert_ids, d_scale, d_bias,
                           d_compact_routed, d_compact_expert_out, d_compact_y,
                           T, H, 0, false);
        }
        CUDA_CHECK(cudaPeekAtLastError());
        compact_timer.stop();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    float compact_ms = compact_timer.ms();

    CUDA_CHECK(cudaProfilerStop());

    std::vector<float> h_padded(size_t(T) * H);
    std::vector<float> h_compact(size_t(T) * H);
    d_padded_y.copy_to_host(h_padded.data());
    d_compact_y.copy_to_host(h_compact.data());
    report("padded_moe", allclose(h_padded, h_ref, 1e-5f, 1e-5f));
    report("compact_moe", allclose(h_compact, h_ref, 1e-5f, 1e-5f));

    int padded_slots = E * capacity;
    double padding_waste = 1.0 - double(T) / double(std::max(1, padded_slots));
    double token_bytes = double(T) * double(H) * sizeof(float);
    double padded_bytes = 4.0 * token_bytes + 2.0 * double(padded_slots) * double(H) * sizeof(float);
    double compact_bytes = 6.0 * token_bytes;

    std::printf("moe routing shape T=%d H=%d E=%d capacity=%d repeats=%d\n",
                T, H, E, capacity, repeats);
    std::printf("expert counts:");
    for (int e = 0; e < E; ++e) std::printf(" e%d=%d", e, h_counts[size_t(e)]);
    std::printf("\n");
    std::printf("padded_slots=%d live_tokens=%d padding_waste=%.1f%% max_expert_load=%d\n",
                padded_slots, T, 100.0 * padding_waste, max_count);
    std::printf("padded routing : %.3f ms total, %.3f us/repeat, launches=%d, approx %.2f GB/s\n",
                padded_ms, 1000.0f * padded_ms / float(repeats), repeats * 3,
                effective_gbs(padded_bytes, repeats, padded_ms));
    std::printf("compact routing: %.3f ms total, %.3f us/repeat, launches=%d, approx %.2f GB/s\n",
                compact_ms, 1000.0f * compact_ms / float(repeats), repeats * 3,
                effective_gbs(compact_bytes, repeats, compact_ms));
    std::printf("Nsight Systems expectation: padded path spends longer in expert compute "
                "when capacity factor or expert imbalance is high.\n");
    std::printf("Nsight Compute expectation: dispatch/gather are memory-bound scatter/gather; "
                "expert affine here stands in for per-expert GEMM/MLP work.\n");
    std::printf("profile with: nsys profile --trace=cuda,nvtx,osrt "
                "--capture-range=cudaProfilerApi --capture-range-end=stop "
                "./moe_routing_profile ...\n");

    return 0;
}
