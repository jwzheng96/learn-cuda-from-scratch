/*
 * 学习目标: profile batched argmax、softmax sum 与 top-k sampling
 * 参数: --B=4 --V=50257 --temperature=1
 * 预期输出: sampler value/index 与 CPU reference 一致
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#sampler-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// sampler_profile.cu — profile logits and sampling-side kernels for decode.
//
// 学习目标:
//   1. 理解 decode tail 中 logits scan / softmax stats / top-k 为什么常是短 kernel
//   2. 用 Nsight Systems 观察 sampler launch gap, 用 Nsight Compute 看 vocab scan
//   3. 建立 lm_head + sampler fusion 或 batch sampler 的优化动机
//
// 参数:
//   --B=4              batch/request 数
//   --V=50257          vocabulary size
//   --temperature=1.0  sampling temperature
//   --repeats=100      每个 kernel 的重复次数, 便于 profiler 采样
//
// 预期输出:
//   [argmax_value] PASS ...
//   [argmax_index] PASS ...
//   [softmax_sum] PASS ...
//   [top4_value] PASS ...
//   [top4_index] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#sampler-profile
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
constexpr int kTopK = 4;
constexpr float kNegInf = -3.4028234663852886e38f;
constexpr int kInvalidIndex = 2147483647;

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

static float arg_float(int argc, char** argv, const char* name, float dflt) {
    std::string key = std::string("--") + name + "=";
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], key.c_str(), key.size()) == 0)
            return std::atof(argv[i] + key.size());
    }
    return dflt;
}

__host__ __device__ inline bool better_pair(float a_val, int a_idx,
                                            float b_val, int b_idx) {
    return (a_val > b_val) || (a_val == b_val && a_idx < b_idx);
}

__host__ __device__ inline void insert_top4(float value, int index,
                                            float values[kTopK], int indices[kTopK]) {
    for (int k = 0; k < kTopK; ++k) {
        if (better_pair(value, index, values[k], indices[k])) {
            for (int j = kTopK - 1; j > k; --j) {
                values[j] = values[j - 1];
                indices[j] = indices[j - 1];
            }
            values[k] = value;
            indices[k] = index;
            break;
        }
    }
}

__global__ void sampler_argmax_kernel(const float* logits, float* max_values,
                                      int* max_indices, int B, int V) {
    __shared__ float s_values[kBlock];
    __shared__ int s_indices[kBlock];

    int b = blockIdx.x;
    int tid = threadIdx.x;
    float best = kNegInf;
    int best_idx = kInvalidIndex;

    for (int v = tid; v < V; v += blockDim.x) {
        float x = logits[size_t(b) * V + v];
        if (better_pair(x, v, best, best_idx)) {
            best = x;
            best_idx = v;
        }
    }

    s_values[tid] = best;
    s_indices[tid] = best_idx;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float other = s_values[tid + stride];
            int other_idx = s_indices[tid + stride];
            if (better_pair(other, other_idx, s_values[tid], s_indices[tid])) {
                s_values[tid] = other;
                s_indices[tid] = other_idx;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        max_values[b] = s_values[0];
        max_indices[b] = s_indices[0];
    }
}

__global__ void sampler_softmax_sum_kernel(const float* logits, const float* max_values,
                                           float* sum_exp, int B, int V,
                                           float inv_temperature) {
    __shared__ float s_sum[kBlock];

    int b = blockIdx.x;
    int tid = threadIdx.x;
    float max_v = max_values[b];
    float local = 0.0f;

    for (int v = tid; v < V; v += blockDim.x) {
        float z = (logits[size_t(b) * V + v] - max_v) * inv_temperature;
        local += expf(z);
    }

    s_sum[tid] = local;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }

    if (tid == 0) sum_exp[b] = s_sum[0];
}

__global__ void sampler_top4_kernel(const float* logits, float* top_values,
                                    int* top_indices, int B, int V) {
    __shared__ float s_values[kBlock * kTopK];
    __shared__ int s_indices[kBlock * kTopK];

    int b = blockIdx.x;
    int tid = threadIdx.x;
    float local_values[kTopK];
    int local_indices[kTopK];

    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        local_values[k] = kNegInf;
        local_indices[k] = kInvalidIndex;
    }

    for (int v = tid; v < V; v += blockDim.x) {
        float x = logits[size_t(b) * V + v];
        insert_top4(x, v, local_values, local_indices);
    }

    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        s_values[tid * kTopK + k] = local_values[k];
        s_indices[tid * kTopK + k] = local_indices[k];
    }
    __syncthreads();

    if (tid == 0) {
        float best_values[kTopK];
        int best_indices[kTopK];
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            best_values[k] = kNegInf;
            best_indices[k] = kInvalidIndex;
        }
        for (int i = 0; i < blockDim.x * kTopK; ++i) {
            insert_top4(s_values[i], s_indices[i], best_values, best_indices);
        }
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            top_values[b * kTopK + k] = best_values[k];
            top_indices[b * kTopK + k] = best_indices[k];
        }
    }
}

static void argmax_cpu(const std::vector<float>& logits, std::vector<float>& values,
                       std::vector<int>& indices, int B, int V) {
    for (int b = 0; b < B; ++b) {
        float best = kNegInf;
        int best_idx = kInvalidIndex;
        for (int v = 0; v < V; ++v) {
            float x = logits[size_t(b) * V + v];
            if (better_pair(x, v, best, best_idx)) {
                best = x;
                best_idx = v;
            }
        }
        values[b] = best;
        indices[b] = best_idx;
    }
}

static void softmax_sum_cpu(const std::vector<float>& logits,
                            const std::vector<float>& max_values,
                            std::vector<float>& sum_exp,
                            int B, int V, float inv_temperature) {
    for (int b = 0; b < B; ++b) {
        double acc = 0.0;
        for (int v = 0; v < V; ++v) {
            float z = (logits[size_t(b) * V + v] - max_values[b]) * inv_temperature;
            acc += std::exp(double(z));
        }
        sum_exp[b] = float(acc);
    }
}

static void top4_cpu(const std::vector<float>& logits, std::vector<float>& values,
                     std::vector<int>& indices, int B, int V) {
    for (int b = 0; b < B; ++b) {
        float best_values[kTopK];
        int best_indices[kTopK];
        for (int k = 0; k < kTopK; ++k) {
            best_values[k] = kNegInf;
            best_indices[k] = kInvalidIndex;
        }
        for (int v = 0; v < V; ++v) {
            float x = logits[size_t(b) * V + v];
            insert_top4(x, v, best_values, best_indices);
        }
        for (int k = 0; k < kTopK; ++k) {
            values[b * kTopK + k] = best_values[k];
            indices[b * kTopK + k] = best_indices[k];
        }
    }
}

static bool same_ints(const std::vector<int>& a, const std::vector<int>& b,
                      size_t* bad_idx) {
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            *bad_idx = i;
            return false;
        }
    }
    return a.size() == b.size();
}

static void report_ints(const char* name, const std::vector<int>& got,
                        const std::vector<int>& ref) {
    size_t bad = 0;
    bool pass = same_ints(got, ref, &bad);
    std::printf("[%s] %s", name, pass ? "PASS" : "FAIL");
    if (!pass) {
        if (bad < got.size() && bad < ref.size()) {
            std::printf("  first_bad=%zu got=%d ref=%d", bad, got[bad], ref[bad]);
        } else {
            std::printf("  size_mismatch got=%zu ref=%zu", got.size(), ref.size());
        }
    }
    std::printf("\n");
}

static double bandwidth_gbs(size_t bytes, float ms) {
    return double(bytes) / (double(ms) * 1.0e6);
}

}  // namespace

int main(int argc, char** argv) {
    const int B = std::max(1, arg_int(argc, argv, "B", 4));
    const int V = std::max(kTopK, arg_int(argc, argv, "V", 50257));
    const int repeats = std::max(1, arg_int(argc, argv, "repeats", 100));
    float temperature = arg_float(argc, argv, "temperature", 1.0f);
    if (temperature <= 0.0f) temperature = 1.0f;
    const float inv_temperature = 1.0f / temperature;

    const size_t logits_elems = size_t(B) * V;
    std::vector<float> h_logits = make_random(logits_elems, 2027, 6.0f);
    std::vector<float> h_max(B), h_max_ref(B);
    std::vector<int> h_argmax(B), h_argmax_ref(B);
    std::vector<float> h_sum(B), h_sum_ref(B);
    std::vector<float> h_top(kTopK * B), h_top_ref(kTopK * B);
    std::vector<int> h_top_idx(kTopK * B), h_top_idx_ref(kTopK * B);

    argmax_cpu(h_logits, h_max_ref, h_argmax_ref, B, V);
    softmax_sum_cpu(h_logits, h_max_ref, h_sum_ref, B, V, inv_temperature);
    top4_cpu(h_logits, h_top_ref, h_top_idx_ref, B, V);

    DeviceBuffer<float> d_logits(logits_elems), d_max(B), d_sum(B), d_top(kTopK * B);
    DeviceBuffer<int> d_argmax(B), d_top_idx(kTopK * B);
    d_logits.copy_from_host(h_logits.data());

    sampler_argmax_kernel<<<B, kBlock>>>(d_logits.ptr, d_max.ptr, d_argmax.ptr, B, V);
    KERNEL_CHECK();
    sampler_softmax_sum_kernel<<<B, kBlock>>>(d_logits.ptr, d_max.ptr, d_sum.ptr,
                                              B, V, inv_temperature);
    KERNEL_CHECK();
    sampler_top4_kernel<<<B, kBlock>>>(d_logits.ptr, d_top.ptr, d_top_idx.ptr, B, V);
    KERNEL_CHECK();

    CUDA_CHECK(cudaProfilerStart());

    float ms_argmax = 0.0f;
    {
        NvtxRange range("sampler/argmax_vocab_scan");
        GpuTimer timer;
        timer.start();
        for (int r = 0; r < repeats; ++r) {
            sampler_argmax_kernel<<<B, kBlock>>>(d_logits.ptr, d_max.ptr, d_argmax.ptr, B, V);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        timer.stop();
        KERNEL_CHECK();
        ms_argmax = timer.ms();
    }

    float ms_sum = 0.0f;
    {
        NvtxRange range("sampler/softmax_sum_vocab_scan");
        GpuTimer timer;
        timer.start();
        for (int r = 0; r < repeats; ++r) {
            sampler_softmax_sum_kernel<<<B, kBlock>>>(d_logits.ptr, d_max.ptr, d_sum.ptr,
                                                      B, V, inv_temperature);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        timer.stop();
        KERNEL_CHECK();
        ms_sum = timer.ms();
    }

    float ms_top4 = 0.0f;
    {
        NvtxRange range("sampler/top4_vocab_scan");
        GpuTimer timer;
        timer.start();
        for (int r = 0; r < repeats; ++r) {
            sampler_top4_kernel<<<B, kBlock>>>(d_logits.ptr, d_top.ptr, d_top_idx.ptr, B, V);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        timer.stop();
        KERNEL_CHECK();
        ms_top4 = timer.ms();
    }

    CUDA_CHECK(cudaProfilerStop());

    d_max.copy_to_host(h_max.data());
    d_argmax.copy_to_host(h_argmax.data());
    d_sum.copy_to_host(h_sum.data());
    d_top.copy_to_host(h_top.data());
    d_top_idx.copy_to_host(h_top_idx.data());

    report("argmax_value", allclose(h_max, h_max_ref, 0.0f, 0.0f));
    report_ints("argmax_index", h_argmax, h_argmax_ref);
    report("softmax_sum", allclose(h_sum, h_sum_ref, 2e-3f, 2e-3f));
    report("top4_value", allclose(h_top, h_top_ref, 0.0f, 0.0f));
    report_ints("top4_index", h_top_idx, h_top_idx_ref);

    const size_t scan_bytes = logits_elems * sizeof(float);
    const size_t top_write_bytes = size_t(B) * kTopK * (sizeof(float) + sizeof(int));
    const size_t scalar_write_bytes = size_t(B) * (sizeof(float) + sizeof(int));
    const double argmax_gbs = bandwidth_gbs((scan_bytes + scalar_write_bytes) * repeats,
                                            ms_argmax);
    const double sum_gbs = bandwidth_gbs((scan_bytes + size_t(B) * sizeof(float) * 2) * repeats,
                                         ms_sum);
    const double top4_gbs = bandwidth_gbs((scan_bytes + top_write_bytes) * repeats,
                                          ms_top4);

    std::printf("sampler shape B=%d V=%d temperature=%.3f repeats=%d\n",
                B, V, temperature, repeats);
    std::printf("argmax      : %.3f us/launch, %.2f GB/s, one block per request\n",
                ms_argmax * 1000.0f / repeats, argmax_gbs);
    std::printf("softmax sum : %.3f us/launch, %.2f GB/s, exp + reduction over vocab\n",
                ms_sum * 1000.0f / repeats, sum_gbs);
    std::printf("top4 scan   : %.3f us/launch, %.2f GB/s, simple top-k microbenchmark\n",
                ms_top4 * 1000.0f / repeats, top4_gbs);
    std::printf("decode tail launches here: 3 kernels/token; production often fuses "
                "lm_head, top-k/top-p, RNG, and token selection.\n");
    std::printf("profile with: ncu --section SpeedOfLight --section MemoryWorkloadAnalysis "
                "--kernel-name 'regex:sampler_.*' ./sampler_profile ...\n");
    return 0;
}
