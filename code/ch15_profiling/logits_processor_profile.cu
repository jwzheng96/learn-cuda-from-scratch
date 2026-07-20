/*
 * 学习目标: 比较 separate 与 fused logits processor
 * 参数: --B=4 --V=50257 --recent=32 --bad=32
 * 预期输出: processor 与 top-p cutoff 结果等价
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#logits-processor-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// logits_processor_profile.cu — profile logits processors and top-p cutoff.
//
// 学习目标:
//   1. 对比 temperature / repetition penalty / bad-word mask 拆分小 kernel 与 fused kernel
//   2. 理解 logits processor、top-p cutoff 为什么会在低 batch decode tail 中制造 launch gap
//   3. 用 Nsight Compute 观察全 vocab 读写、processor 列表扫描和 top-p prefix work
//
// 参数:
//   --B=4              batch/request 数
//   --V=50257          vocabulary size
//   --recent=16        每个请求需要 repetition penalty 的 token 数
//   --bad=32           bad-word / forbidden token 数
//   --temperature=0.8  sampling temperature
//   --penalty=1.1      repetition penalty
//   --top_p=0.9        nucleus sampling cutoff probability
//   --repeats=50       重复次数, 用于放大 profiler 信号
//
// 预期输出:
//   [separate_processor] PASS ...
//   [fused_processor] PASS ...
//   [top_p_cutoff] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#logits-processor-profile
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
constexpr float kMaskValue = -1.0e20f;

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

__host__ __device__ inline float base_logit(int b, int v) {
    float descending = 8.0f - 0.00008f * float(v);
    float ripple = 0.001f * float(((b * 131 + v * 17) & 31) - 16);
    return descending + ripple;
}

__host__ __device__ inline float apply_penalty(float x, float penalty) {
    return x > 0.0f ? x / penalty : x * penalty;
}

__global__ void temperature_kernel(const float* logits, float* processed,
                                   int B, int V, float inv_temperature) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B) * V;
    if (idx < total) processed[idx] = logits[idx] * inv_temperature;
}

__global__ void repetition_penalty_scatter_kernel(float* processed,
                                                  const int* recent_ids,
                                                  int B, int V, int recent_count,
                                                  float penalty) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * recent_count;
    if (idx >= total) return;
    int b = idx / recent_count;
    int j = idx - b * recent_count;
    int v = recent_ids[size_t(b) * recent_count + j];
    if (v >= 0 && v < V) {
        size_t off = size_t(b) * V + v;
        processed[off] = apply_penalty(processed[off], penalty);
    }
}

__global__ void bad_words_mask_scatter_kernel(float* processed,
                                              const int* bad_ids,
                                              int B, int V, int bad_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * bad_count;
    if (idx >= total) return;
    int b = idx / bad_count;
    int j = idx - b * bad_count;
    int v = bad_ids[size_t(b) * bad_count + j];
    if (v >= 0 && v < V) processed[size_t(b) * V + v] = kMaskValue;
}

__global__ void fused_logits_processor_kernel(const float* logits,
                                              float* processed,
                                              const int* recent_ids,
                                              const int* bad_ids,
                                              int B, int V,
                                              int recent_count, int bad_count,
                                              float inv_temperature,
                                              float penalty) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B) * V;
    if (idx >= total) return;

    int v = int(idx % V);
    int b = int(idx / V);
    float x = logits[idx] * inv_temperature;
    for (int j = 0; j < recent_count; ++j) {
        if (recent_ids[size_t(b) * recent_count + j] == v) {
            x = apply_penalty(x, penalty);
            break;
        }
    }
    for (int j = 0; j < bad_count; ++j) {
        if (bad_ids[size_t(b) * bad_count + j] == v) {
            x = kMaskValue;
            break;
        }
    }
    processed[idx] = x;
}

__global__ void top_p_cutoff_sorted_kernel(const float* processed,
                                           int* cutoff_indices,
                                           float* mass_prefix,
                                           int B, int V, float top_p) {
    __shared__ float smem[kBlock];
    int b = blockIdx.x;
    int tid = threadIdx.x;

    float local_max = kMaskValue;
    for (int v = tid; v < V; v += blockDim.x) {
        local_max = fmaxf(local_max, processed[size_t(b) * V + v]);
    }
    smem[tid] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        __syncthreads();
    }
    float row_max = smem[0];

    float local_sum = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) {
        local_sum += expf(processed[size_t(b) * V + v] - row_max);
    }
    smem[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float row_sum = smem[0];

    if (tid == 0) {
        float prefix = 0.0f;
        int cutoff = V - 1;
        for (int v = 0; v < V; ++v) {
            prefix += expf(processed[size_t(b) * V + v] - row_max) / row_sum;
            if (prefix >= top_p) {
                cutoff = v;
                break;
            }
        }
        cutoff_indices[b] = cutoff;
        mass_prefix[b] = prefix;
    }
}

static void make_ids(std::vector<int>& recent_ids,
                     std::vector<int>& bad_ids,
                     int B, int V, int recent_count, int bad_count) {
    recent_ids.resize(size_t(B) * recent_count);
    bad_ids.resize(size_t(B) * bad_count);
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < recent_count; ++j) {
            recent_ids[size_t(b) * recent_count + j] =
                (b * 997 + j * 113 + 19) % V;
        }
        for (int j = 0; j < bad_count; ++j) {
            bad_ids[size_t(b) * bad_count + j] =
                (b * 577 + j * 503 + 17) % V;
        }
    }
}

static void processor_cpu(const std::vector<float>& logits,
                          std::vector<float>& processed,
                          const std::vector<int>& recent_ids,
                          const std::vector<int>& bad_ids,
                          int B, int V, int recent_count, int bad_count,
                          float inv_temperature, float penalty) {
    processed.resize(size_t(B) * V);
    for (int b = 0; b < B; ++b) {
        for (int v = 0; v < V; ++v) {
            float x = logits[size_t(b) * V + v] * inv_temperature;
            for (int j = 0; j < recent_count; ++j) {
                if (recent_ids[size_t(b) * recent_count + j] == v) {
                    x = apply_penalty(x, penalty);
                    break;
                }
            }
            for (int j = 0; j < bad_count; ++j) {
                if (bad_ids[size_t(b) * bad_count + j] == v) {
                    x = kMaskValue;
                    break;
                }
            }
            processed[size_t(b) * V + v] = x;
        }
    }
}

static void top_p_cpu(const std::vector<float>& processed,
                      std::vector<int>& cutoff_indices,
                      std::vector<float>& mass_prefix,
                      int B, int V, float top_p) {
    cutoff_indices.resize(size_t(B));
    mass_prefix.resize(size_t(B));
    for (int b = 0; b < B; ++b) {
        float row_max = kMaskValue;
        for (int v = 0; v < V; ++v) row_max = std::max(row_max, processed[size_t(b) * V + v]);
        float sum = 0.0f;
        for (int v = 0; v < V; ++v) sum += std::exp(processed[size_t(b) * V + v] - row_max);
        float prefix = 0.0f;
        int cutoff = V - 1;
        for (int v = 0; v < V; ++v) {
            prefix += std::exp(processed[size_t(b) * V + v] - row_max) / sum;
            if (prefix >= top_p) {
                cutoff = v;
                break;
            }
        }
        cutoff_indices[size_t(b)] = cutoff;
        mass_prefix[size_t(b)] = float(prefix);
    }
}

static std::vector<float> int_as_float(const std::vector<int>& values) {
    std::vector<float> out(values.size());
    for (size_t i = 0; i < values.size(); ++i) out[i] = float(values[i]);
    return out;
}

static float run_separate(const DeviceBuffer<float>& logits,
                          DeviceBuffer<float>& processed,
                          const DeviceBuffer<int>& recent_ids,
                          const DeviceBuffer<int>& bad_ids,
                          int B, int V, int recent_count, int bad_count,
                          float inv_temperature, float penalty,
                          int repeats) {
    int grid_logits = int((size_t(B) * V + kBlock - 1) / kBlock);
    int grid_recent = (B * recent_count + kBlock - 1) / kBlock;
    int grid_bad = (B * bad_count + kBlock - 1) / kBlock;
    GpuTimer timer;
    NvtxRange range("logits_processor/separate_temperature_penalty_mask");
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        temperature_kernel<<<grid_logits, kBlock>>>(
            logits.ptr, processed.ptr, B, V, inv_temperature);
    KERNEL_CHECK_ASYNC();
        if (recent_count > 0) {
            repetition_penalty_scatter_kernel<<<grid_recent, kBlock>>>(
                processed.ptr, recent_ids.ptr, B, V, recent_count, penalty);
    KERNEL_CHECK_ASYNC();
        }
        if (bad_count > 0) {
            bad_words_mask_scatter_kernel<<<grid_bad, kBlock>>>(
                processed.ptr, bad_ids.ptr, B, V, bad_count);
    KERNEL_CHECK_ASYNC();
        }
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static float run_fused(const DeviceBuffer<float>& logits,
                       DeviceBuffer<float>& processed,
                       const DeviceBuffer<int>& recent_ids,
                       const DeviceBuffer<int>& bad_ids,
                       int B, int V, int recent_count, int bad_count,
                       float inv_temperature, float penalty,
                       int repeats) {
    int grid = int((size_t(B) * V + kBlock - 1) / kBlock);
    GpuTimer timer;
    NvtxRange range("logits_processor/fused_full_vocab_processor");
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        fused_logits_processor_kernel<<<grid, kBlock>>>(
            logits.ptr, processed.ptr, recent_ids.ptr, bad_ids.ptr,
            B, V, recent_count, bad_count, inv_temperature, penalty);
    KERNEL_CHECK_ASYNC();
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static float run_top_p(const DeviceBuffer<float>& processed,
                       DeviceBuffer<int>& cutoff_indices,
                       DeviceBuffer<float>& mass_prefix,
                       int B, int V, float top_p, int repeats) {
    GpuTimer timer;
    NvtxRange range("logits_processor/top_p_cutoff_sorted_vocab");
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        top_p_cutoff_sorted_kernel<<<B, kBlock>>>(
            processed.ptr, cutoff_indices.ptr, mass_prefix.ptr, B, V, top_p);
    KERNEL_CHECK_ASYNC();
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static void print_mode(const char* name, float ms, int repeats, double bytes) {
    std::printf("%-20s: %.3f ms total, %.3f us/repeat, approx %.2f GB/s\n",
                name, ms, 1000.0f * ms / float(repeats),
                (bytes * double(repeats)) / (double(ms) * 1.0e6));
}

}  // namespace

int main(int argc, char** argv) {
    const int B = std::max(1, arg_int(argc, argv, "B", 4));
    const int V = std::max(128, arg_int(argc, argv, "V", 50257));
    const int recent_count = std::max(0, arg_int(argc, argv, "recent", 16));
    const int bad_count = std::max(0, arg_int(argc, argv, "bad", 32));
    const float temperature = std::max(0.01f, arg_float(argc, argv, "temperature", 0.8f));
    const float penalty = std::max(1.0f, arg_float(argc, argv, "penalty", 1.1f));
    const float top_p = std::min(0.999f, std::max(0.01f, arg_float(argc, argv, "top_p", 0.9f)));
    const int repeats = std::max(1, arg_int(argc, argv, "repeats", 50));
    const float inv_temperature = 1.0f / temperature;

    std::vector<float> h_logits(size_t(B) * V);
    for (int b = 0; b < B; ++b) {
        for (int v = 0; v < V; ++v) h_logits[size_t(b) * V + v] = base_logit(b, v);
    }
    std::vector<int> h_recent_ids, h_bad_ids;
    make_ids(h_recent_ids, h_bad_ids, B, V, recent_count, bad_count);

    std::vector<float> h_ref_processed;
    std::vector<int> h_ref_cutoff;
    std::vector<float> h_ref_mass;
    processor_cpu(h_logits, h_ref_processed, h_recent_ids, h_bad_ids,
                  B, V, recent_count, bad_count, inv_temperature, penalty);
    top_p_cpu(h_ref_processed, h_ref_cutoff, h_ref_mass, B, V, top_p);

    DeviceBuffer<float> d_logits(size_t(B) * V);
    DeviceBuffer<float> d_separate(size_t(B) * V);
    DeviceBuffer<float> d_fused(size_t(B) * V);
    DeviceBuffer<int> d_recent(h_recent_ids.size() == 0 ? 1 : h_recent_ids.size());
    DeviceBuffer<int> d_bad(h_bad_ids.size() == 0 ? 1 : h_bad_ids.size());
    DeviceBuffer<int> d_cutoff(size_t(B));
    DeviceBuffer<float> d_mass(size_t(B));
    d_logits.copy_from_host(h_logits.data());
    if (!h_recent_ids.empty()) d_recent.copy_from_host(h_recent_ids.data());
    if (!h_bad_ids.empty()) d_bad.copy_from_host(h_bad_ids.data());

    CUDA_CHECK(cudaProfilerStart());
    float separate_ms = run_separate(d_logits, d_separate, d_recent, d_bad,
                                     B, V, recent_count, bad_count,
                                     inv_temperature, penalty, repeats);
    float fused_ms = run_fused(d_logits, d_fused, d_recent, d_bad,
                               B, V, recent_count, bad_count,
                               inv_temperature, penalty, repeats);
    float top_p_ms = run_top_p(d_fused, d_cutoff, d_mass, B, V, top_p, repeats);
    CUDA_CHECK(cudaProfilerStop());

    std::vector<float> h_separate(size_t(B) * V), h_fused(size_t(B) * V);
    std::vector<int> h_cutoff(size_t(B));
    std::vector<float> h_mass(size_t(B));
    d_separate.copy_to_host(h_separate.data());
    d_fused.copy_to_host(h_fused.data());
    d_cutoff.copy_to_host(h_cutoff.data());
    d_mass.copy_to_host(h_mass.data());

    report("separate_processor", allclose(h_separate, h_ref_processed, 1e-6f, 1e-6f));
    report("fused_processor", allclose(h_fused, h_ref_processed, 1e-6f, 1e-6f));
    report("top_p_cutoff",
           allclose(int_as_float(h_cutoff), int_as_float(h_ref_cutoff), 0.0f, 0.0f));
    report("top_p_mass", allclose(h_mass, h_ref_mass, 1e-4f, 1e-4f));

    double logits_bytes = double(B) * V * sizeof(float);
    double scatter_bytes = double(B) * (recent_count + bad_count) * (sizeof(int) + sizeof(float));
    double separate_bytes = logits_bytes * 2.0 + scatter_bytes;
    double fused_bytes = logits_bytes * 2.0 +
        double(B) * V * double(recent_count + bad_count) * sizeof(int);
    double top_p_bytes = logits_bytes * 3.0 + double(B) * (sizeof(int) + sizeof(float));

    std::printf("logits processor shape B=%d V=%d recent=%d bad=%d "
                "temperature=%.3f penalty=%.3f top_p=%.3f repeats=%d\n",
                B, V, recent_count, bad_count, temperature, penalty, top_p, repeats);
    print_mode("separate", separate_ms, repeats, separate_bytes);
    print_mode("fused", fused_ms, repeats, fused_bytes);
    print_mode("top_p_cutoff", top_p_ms, repeats, top_p_bytes);
    std::printf("top_p cutoff[0]=%d, mass[0]=%.6f\n", h_cutoff[0], h_mass[0]);
    std::printf("profile with: ncu --section MemoryWorkloadAnalysis "
                "--kernel-name 'regex:(temperature|repetition|bad_words|fused_logits|top_p).*' "
                "./logits_processor_profile ...\n");
    return 0;
}
