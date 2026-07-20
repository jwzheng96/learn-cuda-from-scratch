/*
 * 学习目标: 比较 padded、masked-ragged 与 active compaction
 * 参数: --Bmax=64 --active=32 --Tmax=2048 --D=128
 * 预期输出: 三种 batch 路径有效 token 结果等价
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#ragged-batch-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// ragged_batch_profile.cu — profile continuous batching and ragged decode.
//
// 学习目标:
//   1. 观察 padded Bmax*Tmax decode KV scan 的无效内存读取
//   2. 对比 masked ragged scan 与 active request compaction 的 profiler 特征
//   3. 建立 continuous batching 中 slot compaction / length bucketing 的优化动机
//
// 参数:
//   --Bmax=64       scheduler 最大 batch slot 数
//   --active=37     当前仍在 decode 的活跃请求数
//   --Tmax=2048     KV cache 最大 token 长度
//   --D=128         单 head 维度
//   --repeats=20    重复次数, 用于放大 profiler 信号
//
// 预期输出:
//   [padded_full] PASS ...
//   [masked_ragged] PASS ...
//   [compact_active] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#ragged-batch-profile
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

__global__ void decode_kv_padded_full_kernel(const float* q,
                                             const float* k_cache,
                                             float* scores,
                                             int Bmax, int Tmax, int D) {
    extern __shared__ float smem[];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float acc = 0.0f;
    int work = Tmax * D;

    for (int idx = tid; idx < work; idx += blockDim.x) {
        int d = idx % D;
        acc = fmaf(q[size_t(b) * D + d],
                   k_cache[(size_t(b) * Tmax * D) + idx], acc);
    }
    smem[tid] = acc;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }

    if (tid == 0) scores[b] = smem[0];
}

__global__ void decode_kv_masked_ragged_kernel(const float* q,
                                               const float* k_cache,
                                               const int* seq_lens,
                                               float* scores,
                                               int Bmax, int Tmax, int D) {
    extern __shared__ float smem[];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int len = seq_lens[b];
    float acc = 0.0f;
    int work = len * D;

    for (int idx = tid; idx < work; idx += blockDim.x) {
        int d = idx % D;
        acc = fmaf(q[size_t(b) * D + d],
                   k_cache[(size_t(b) * Tmax * D) + idx], acc);
    }
    smem[tid] = acc;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }

    if (tid == 0) scores[b] = smem[0];
}

__global__ void decode_kv_compact_active_kernel(const float* q,
                                                const float* k_cache,
                                                const int* seq_lens,
                                                const int* active_ids,
                                                float* scores,
                                                int active_count,
                                                int Tmax, int D) {
    extern __shared__ float smem[];
    int pos = blockIdx.x;
    int tid = threadIdx.x;
    if (pos >= active_count) return;
    int b = active_ids[pos];
    int len = seq_lens[b];
    float acc = 0.0f;
    int work = len * D;

    for (int idx = tid; idx < work; idx += blockDim.x) {
        int d = idx % D;
        acc = fmaf(q[size_t(b) * D + d],
                   k_cache[(size_t(b) * Tmax * D) + idx], acc);
    }
    smem[tid] = acc;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }

    if (tid == 0) scores[b] = smem[0];
}

static std::vector<int> shuffled_slots(int n) {
    std::vector<int> order(size_t(n));
    for (int i = 0; i < n; ++i) order[size_t(i)] = i;
    uint32_t state = 20260715u;
    for (int i = n - 1; i > 0; --i) {
        state = state * 1664525u + 1013904223u;
        int j = int(state % uint32_t(i + 1));
        std::swap(order[size_t(i)], order[size_t(j)]);
    }
    return order;
}

static void make_shape(int Bmax, int active_count, int Tmax,
                       std::vector<int>& seq_lens,
                       std::vector<int>& active_ids) {
    seq_lens.assign(size_t(Bmax), 0);
    active_ids.clear();
    std::vector<int> order = shuffled_slots(Bmax);
    for (int i = 0; i < active_count; ++i) {
        int b = order[size_t(i)];
        int base = 1 + ((i * 97 + 17) % std::max(1, Tmax));
        int len = std::max(1, std::min(Tmax, base));
        seq_lens[size_t(b)] = len;
        active_ids.push_back(b);
    }
}

static void zero_padding(std::vector<float>& q,
                         std::vector<float>& k_cache,
                         const std::vector<int>& seq_lens,
                         int Bmax, int Tmax, int D) {
    for (int b = 0; b < Bmax; ++b) {
        if (seq_lens[size_t(b)] == 0) {
            std::fill(q.begin() + size_t(b) * D,
                      q.begin() + size_t(b + 1) * D, 0.0f);
        }
        for (int t = seq_lens[size_t(b)]; t < Tmax; ++t) {
            float* row = k_cache.data() + (size_t(b) * Tmax + t) * D;
            std::fill(row, row + D, 0.0f);
        }
    }
}

static void reference_scan(const std::vector<float>& q,
                           const std::vector<float>& k_cache,
                           const std::vector<int>& seq_lens,
                           std::vector<float>& scores,
                           int Bmax, int Tmax, int D) {
    std::fill(scores.begin(), scores.end(), 0.0f);
    for (int b = 0; b < Bmax; ++b) {
        double acc = 0.0;
        for (int t = 0; t < seq_lens[size_t(b)]; ++t) {
            const float* k_row = k_cache.data() + (size_t(b) * Tmax + t) * D;
            const float* q_row = q.data() + size_t(b) * D;
            for (int d = 0; d < D; ++d) {
                acc += double(q_row[d]) * double(k_row[d]);
            }
        }
        scores[size_t(b)] = float(acc);
    }
}

static int64_t active_tokens(const std::vector<int>& seq_lens) {
    int64_t total = 0;
    for (int len : seq_lens) total += int64_t(len);
    return total;
}

static void print_mode(const char* name, float ms, int launches, int repeats,
                       double bytes_per_repeat) {
    std::printf("%-20s: %.3f ms total, %.3f us/repeat, launches=%d, approx %.2f GB/s\n",
                name, ms, 1000.0f * ms / float(repeats), launches,
                (bytes_per_repeat * double(repeats)) / (double(ms) * 1.0e6));
}

}  // namespace

int main(int argc, char** argv) {
    const int Bmax = std::max(1, arg_int(argc, argv, "Bmax", 64));
    const int active_count = std::max(1, std::min(Bmax, arg_int(argc, argv, "active", 37)));
    const int Tmax = std::max(1, arg_int(argc, argv, "Tmax", 2048));
    const int D = std::max(1, arg_int(argc, argv, "D", 128));
    const int repeats = std::max(1, arg_int(argc, argv, "repeats", 20));

    const size_t q_elems = size_t(Bmax) * D;
    const size_t kv_elems = size_t(Bmax) * Tmax * D;
    std::vector<int> h_seq_lens;
    std::vector<int> h_active_ids;
    make_shape(Bmax, active_count, Tmax, h_seq_lens, h_active_ids);

    std::vector<float> h_q = make_random(q_elems, 1515, 0.03f);
    std::vector<float> h_k = make_random(kv_elems, 1616, 0.03f);
    zero_padding(h_q, h_k, h_seq_lens, Bmax, Tmax, D);

    std::vector<float> h_ref(size_t(Bmax));
    reference_scan(h_q, h_k, h_seq_lens, h_ref, Bmax, Tmax, D);

    DeviceBuffer<float> d_q(q_elems);
    DeviceBuffer<float> d_k(kv_elems);
    DeviceBuffer<int> d_seq_lens(size_t(Bmax));
    DeviceBuffer<int> d_active_ids(size_t(active_count));
    DeviceBuffer<float> d_padded(size_t(Bmax));
    DeviceBuffer<float> d_masked(size_t(Bmax));
    DeviceBuffer<float> d_compact(size_t(Bmax));

    d_q.copy_from_host(h_q.data());
    d_k.copy_from_host(h_k.data());
    d_seq_lens.copy_from_host(h_seq_lens.data());
    d_active_ids.copy_from_host(h_active_ids.data());
    CUDA_CHECK(cudaMemset(d_padded.ptr, 0, d_padded.bytes()));
    CUDA_CHECK(cudaMemset(d_masked.ptr, 0, d_masked.bytes()));
    CUDA_CHECK(cudaMemset(d_compact.ptr, 0, d_compact.bytes()));

    const size_t smem = size_t(kBlock) * sizeof(float);

    decode_kv_padded_full_kernel<<<Bmax, kBlock, smem>>>(
        d_q.ptr, d_k.ptr, d_padded.ptr, Bmax, Tmax, D);
    KERNEL_CHECK();
    decode_kv_masked_ragged_kernel<<<Bmax, kBlock, smem>>>(
        d_q.ptr, d_k.ptr, d_seq_lens.ptr, d_masked.ptr, Bmax, Tmax, D);
    KERNEL_CHECK();
    decode_kv_compact_active_kernel<<<active_count, kBlock, smem>>>(
        d_q.ptr, d_k.ptr, d_seq_lens.ptr, d_active_ids.ptr, d_compact.ptr,
        active_count, Tmax, D);
    KERNEL_CHECK();

    CUDA_CHECK(cudaProfilerStart());

    GpuTimer padded_timer;
    {
        NvtxRange range("ragged/padded_full_bmax_tmax_scan");
        padded_timer.start();
        for (int r = 0; r < repeats; ++r) {
            decode_kv_padded_full_kernel<<<Bmax, kBlock, smem>>>(
                d_q.ptr, d_k.ptr, d_padded.ptr, Bmax, Tmax, D);
    KERNEL_CHECK_ASYNC();
        }
        CUDA_CHECK(cudaPeekAtLastError());
        padded_timer.stop();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    float padded_ms = padded_timer.ms();

    GpuTimer masked_timer;
    {
        NvtxRange range("ragged/masked_variable_length_scan");
        masked_timer.start();
        for (int r = 0; r < repeats; ++r) {
            decode_kv_masked_ragged_kernel<<<Bmax, kBlock, smem>>>(
                d_q.ptr, d_k.ptr, d_seq_lens.ptr, d_masked.ptr, Bmax, Tmax, D);
    KERNEL_CHECK_ASYNC();
        }
        CUDA_CHECK(cudaPeekAtLastError());
        masked_timer.stop();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    float masked_ms = masked_timer.ms();

    GpuTimer compact_timer;
    {
        NvtxRange range("ragged/compact_active_request_scan");
        compact_timer.start();
        for (int r = 0; r < repeats; ++r) {
            decode_kv_compact_active_kernel<<<active_count, kBlock, smem>>>(
                d_q.ptr, d_k.ptr, d_seq_lens.ptr, d_active_ids.ptr, d_compact.ptr,
                active_count, Tmax, D);
    KERNEL_CHECK_ASYNC();
        }
        CUDA_CHECK(cudaPeekAtLastError());
        compact_timer.stop();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    float compact_ms = compact_timer.ms();

    CUDA_CHECK(cudaProfilerStop());

    std::vector<float> h_padded(size_t(Bmax));
    std::vector<float> h_masked(size_t(Bmax));
    std::vector<float> h_compact(size_t(Bmax));
    d_padded.copy_to_host(h_padded.data());
    d_masked.copy_to_host(h_masked.data());
    d_compact.copy_to_host(h_compact.data());

    report("padded_full", allclose(h_padded, h_ref, 5e-3f, 5e-3f));
    report("masked_ragged", allclose(h_masked, h_ref, 5e-3f, 5e-3f));
    report("compact_active", allclose(h_compact, h_ref, 5e-3f, 5e-3f));

    int64_t live_tokens = active_tokens(h_seq_lens);
    int64_t padded_tokens = int64_t(Bmax) * int64_t(Tmax);
    double avg_len = double(live_tokens) / double(active_count);
    double waste = 1.0 - double(live_tokens) / double(std::max<int64_t>(padded_tokens, 1));
    double padded_bytes = double(padded_tokens) * double(D) * 2.0 * sizeof(float);
    double ragged_bytes = double(live_tokens) * double(D) * 2.0 * sizeof(float);

    std::printf("ragged batch shape Bmax=%d active=%d Tmax=%d D=%d repeats=%d\n",
                Bmax, active_count, Tmax, D, repeats);
    std::printf("live_tokens=%lld padded_tokens=%lld avg_len=%.1f padded_waste=%.1f%%\n",
                static_cast<long long>(live_tokens),
                static_cast<long long>(padded_tokens),
                avg_len, 100.0 * waste);
    print_mode("padded_full_scan", padded_ms, repeats, repeats, padded_bytes);
    print_mode("masked_ragged_scan", masked_ms, repeats, repeats, ragged_bytes);
    print_mode("compact_active_scan", compact_ms, repeats, repeats, ragged_bytes);
    std::printf("Nsight Systems expectation: padded mode shows more GPU work; compact mode "
                "launches only active request blocks but requires scheduler-side active_ids.\n");
    std::printf("Nsight Compute expectation: padded mode burns DRAM on zero padding; "
                "ragged modes lower requested bytes but can expose imbalance across blocks.\n");
    std::printf("profile with: nsys profile --trace=cuda,nvtx,osrt "
                "--capture-range=cudaProfilerApi --capture-range-end=stop "
                "./ragged_batch_profile ...\n");

    return 0;
}
