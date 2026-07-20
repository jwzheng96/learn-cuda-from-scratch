/*
 * 学习目标: 比较 residual/RMSNorm/quant 的 separate 与 fused 路径
 * 参数: --B=8 --H=4096 --repeats=20
 * 预期输出: separate/fused 张量在声明容差内 PASS
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#fusion-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// fusion_profile.cu — profile small-op fusion for LLM decode tails.
//
// 学习目标:
//   1. 用 Nsight Systems 观察 residual + RMSNorm + quant 小 kernel 串的 launch gap
//   2. 用 Nsight Compute 对比拆分 kernel 与 fused kernel 的 memory traffic
//   3. 建立 residual/norm/quant epilogue fusion 的工业推理优化动机
//
// 参数:
//   --B=8          batch/request 数
//   --H=4096       hidden size
//   --repeats=50   重复次数, 用于放大 profiler 信号
//
// 预期输出:
//   [separate_norm] PASS ...
//   [fused_norm] PASS ...
//   [separate_scale] PASS ...
//   [fused_scale] PASS ...
//   [separate_quant] PASS ...
//   [fused_quant] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#fusion-profile
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
constexpr float kEps = 1.0e-5f;
constexpr float kMinScale = 1.0e-8f;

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

__host__ __device__ inline int8_t quantize_i8(float x, float scale) {
    int q = int(roundf(x / scale));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

__global__ void residual_add_kernel(const float* x, const float* residual,
                                    float* added, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        added[i] = x[i] + residual[i];
    }
}

__global__ void rmsnorm_kernel(const float* added, const float* gamma,
                               float* norm, int B, int H) {
    extern __shared__ float smem[];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float ss = 0.0f;

    for (int h = tid; h < H; h += blockDim.x) {
        float v = added[size_t(b) * H + h];
        ss += v * v;
    }
    smem[tid] = ss;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }

    float inv_rms = rsqrtf(smem[0] / float(H) + kEps);
    for (int h = tid; h < H; h += blockDim.x) {
        size_t idx = size_t(b) * H + h;
        norm[idx] = added[idx] * inv_rms * gamma[h];
    }
}

__global__ void row_absmax_scale_kernel(const float* norm, float* scales,
                                        int B, int H) {
    extern __shared__ float smem[];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float max_abs = 0.0f;

    for (int h = tid; h < H; h += blockDim.x) {
        float v = fabsf(norm[size_t(b) * H + h]);
        max_abs = fmaxf(max_abs, v);
    }
    smem[tid] = max_abs;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        __syncthreads();
    }

    if (tid == 0) {
        scales[b] = fmaxf(smem[0] / 127.0f, kMinScale);
    }
}

__global__ void quantize_kernel(const float* norm, const float* scales,
                                int8_t* quant, int B, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = B * H;
    if (i >= n) return;
    int b = i / H;
    quant[i] = quantize_i8(norm[i], scales[b]);
}

__global__ void fused_residual_rmsnorm_quant_kernel(const float* x,
                                                    const float* residual,
                                                    const float* gamma,
                                                    float* norm,
                                                    float* scales,
                                                    int8_t* quant,
                                                    int B, int H) {
    extern __shared__ float smem[];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float ss = 0.0f;

    for (int h = tid; h < H; h += blockDim.x) {
        size_t idx = size_t(b) * H + h;
        float v = x[idx] + residual[idx];
        ss += v * v;
    }
    smem[tid] = ss;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }

    float inv_rms = rsqrtf(smem[0] / float(H) + kEps);
    float max_abs = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        size_t idx = size_t(b) * H + h;
        float y = (x[idx] + residual[idx]) * inv_rms * gamma[h];
        norm[idx] = y;
        max_abs = fmaxf(max_abs, fabsf(y));
    }
    smem[tid] = max_abs;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        __syncthreads();
    }

    if (tid == 0) {
        smem[0] = fmaxf(smem[0] / 127.0f, kMinScale);
        scales[b] = smem[0];
    }
    __syncthreads();

    float q_scale = smem[0];
    for (int h = tid; h < H; h += blockDim.x) {
        size_t idx = size_t(b) * H + h;
        quant[idx] = quantize_i8(norm[idx], q_scale);
    }
}

static void residual_rmsnorm_quant_cpu(const std::vector<float>& x,
                                       const std::vector<float>& residual,
                                       const std::vector<float>& gamma,
                                       std::vector<float>& norm,
                                       std::vector<float>& scales,
                                       std::vector<int8_t>& quant,
                                       int B, int H) {
    std::vector<float> added(size_t(H));
    for (int b = 0; b < B; ++b) {
        double ss = 0.0;
        for (int h = 0; h < H; ++h) {
            float v = x[size_t(b) * H + h] + residual[size_t(b) * H + h];
            added[size_t(h)] = v;
            ss += double(v) * double(v);
        }

        float inv_rms = 1.0f / std::sqrt(float(ss / double(H)) + kEps);
        float max_abs = 0.0f;
        for (int h = 0; h < H; ++h) {
            float y = added[size_t(h)] * inv_rms * gamma[h];
            norm[size_t(b) * H + h] = y;
            max_abs = std::max(max_abs, std::fabs(y));
        }

        float q_scale = std::max(max_abs / 127.0f, kMinScale);
        scales[b] = q_scale;
        for (int h = 0; h < H; ++h) {
            size_t idx = size_t(b) * H + h;
            quant[idx] = quantize_i8(norm[idx], q_scale);
        }
    }
}

static void launch_separate(const DeviceBuffer<float>& x,
                            const DeviceBuffer<float>& residual,
                            const DeviceBuffer<float>& gamma,
                            DeviceBuffer<float>& added,
                            DeviceBuffer<float>& norm,
                            DeviceBuffer<float>& scales,
                            DeviceBuffer<int8_t>& quant,
                            int B, int H, cudaStream_t stream,
                            bool check_launch) {
    int n = B * H;
    int grid = (n + kBlock - 1) / kBlock;
    residual_add_kernel<<<grid, kBlock, 0, stream>>>(
        x.ptr, residual.ptr, added.ptr, n);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
    rmsnorm_kernel<<<B, kBlock, kBlock * sizeof(float), stream>>>(
        added.ptr, gamma.ptr, norm.ptr, B, H);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
    row_absmax_scale_kernel<<<B, kBlock, kBlock * sizeof(float), stream>>>(
        norm.ptr, scales.ptr, B, H);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
    quantize_kernel<<<grid, kBlock, 0, stream>>>(
        norm.ptr, scales.ptr, quant.ptr, B, H);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
}

static void launch_fused(const DeviceBuffer<float>& x,
                         const DeviceBuffer<float>& residual,
                         const DeviceBuffer<float>& gamma,
                         DeviceBuffer<float>& norm,
                         DeviceBuffer<float>& scales,
                         DeviceBuffer<int8_t>& quant,
                         int B, int H, cudaStream_t stream,
                         bool check_launch) {
    fused_residual_rmsnorm_quant_kernel<<<B, kBlock, kBlock * sizeof(float), stream>>>(
        x.ptr, residual.ptr, gamma.ptr, norm.ptr, scales.ptr, quant.ptr, B, H);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
}

static bool compare_i8(const std::vector<int8_t>& got,
                       const std::vector<int8_t>& ref,
                       int tolerance,
                       int* max_abs_diff,
                       size_t* bad_idx) {
    *max_abs_diff = 0;
    *bad_idx = 0;
    if (got.size() != ref.size()) return false;
    bool pass = true;
    for (size_t i = 0; i < got.size(); ++i) {
        int diff = std::abs(int(got[i]) - int(ref[i]));
        if (diff > *max_abs_diff) {
            *max_abs_diff = diff;
            *bad_idx = i;
        }
        if (diff > tolerance) pass = false;
    }
    return pass;
}

static void report_i8(const char* name, const std::vector<int8_t>& got,
                      const std::vector<int8_t>& ref, int tolerance = 1) {
    int max_abs_diff = 0;
    size_t bad_idx = 0;
    bool pass = compare_i8(got, ref, tolerance, &max_abs_diff, &bad_idx);
    std::printf("[%s] %s  max_abs_diff=%d", name, pass ? "PASS" : "FAIL",
                max_abs_diff);
    if (!pass) {
        std::printf("  first_bad=%zu got=%d ref=%d", bad_idx, int(got[bad_idx]),
                    int(ref[bad_idx]));
    }
    std::printf("\n");
}

static double effective_gbs(double bytes, int repeats, float ms) {
    return (bytes * double(repeats)) / (double(ms) * 1.0e6);
}

}  // namespace

int main(int argc, char** argv) {
    const int B = std::max(1, arg_int(argc, argv, "B", 8));
    const int H = std::max(1, arg_int(argc, argv, "H", 4096));
    const int repeats = std::max(1, arg_int(argc, argv, "repeats", 50));
    const int n = B * H;

    std::vector<float> h_x = make_random(size_t(n), 202601, 0.6f);
    std::vector<float> h_residual = make_random(size_t(n), 202602, 0.4f);
    std::vector<float> h_gamma(size_t(H));
    for (int h = 0; h < H; ++h) {
        h_gamma[size_t(h)] = 1.0f + 0.02f * std::sin(float(h) * 0.013f);
    }

    std::vector<float> h_ref_norm(size_t(n));
    std::vector<float> h_ref_scale(size_t(B));
    std::vector<int8_t> h_ref_quant(size_t(n));
    residual_rmsnorm_quant_cpu(h_x, h_residual, h_gamma, h_ref_norm, h_ref_scale,
                               h_ref_quant, B, H);

    DeviceBuffer<float> d_x(size_t(n));
    DeviceBuffer<float> d_residual(size_t(n));
    DeviceBuffer<float> d_gamma(size_t(H));
    DeviceBuffer<float> d_added(size_t(n));
    DeviceBuffer<float> d_sep_norm(size_t(n));
    DeviceBuffer<float> d_fused_norm(size_t(n));
    DeviceBuffer<float> d_sep_scale(size_t(B));
    DeviceBuffer<float> d_fused_scale(size_t(B));
    DeviceBuffer<int8_t> d_sep_quant(size_t(n));
    DeviceBuffer<int8_t> d_fused_quant(size_t(n));

    d_x.copy_from_host(h_x.data());
    d_residual.copy_from_host(h_residual.data());
    d_gamma.copy_from_host(h_gamma.data());

    launch_separate(d_x, d_residual, d_gamma, d_added, d_sep_norm, d_sep_scale,
                    d_sep_quant, B, H, 0, true);
    KERNEL_CHECK();
    launch_fused(d_x, d_residual, d_gamma, d_fused_norm, d_fused_scale,
                 d_fused_quant, B, H, 0, true);
    KERNEL_CHECK();

    CUDA_CHECK(cudaProfilerStart());

    GpuTimer separate_timer;
    {
        NvtxRange range("fusion/separate_residual_rmsnorm_absmax_quant");
        separate_timer.start();
        for (int r = 0; r < repeats; ++r) {
            launch_separate(d_x, d_residual, d_gamma, d_added, d_sep_norm,
                            d_sep_scale, d_sep_quant, B, H, 0, false);
        }
        CUDA_CHECK(cudaPeekAtLastError());
        separate_timer.stop();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    float separate_ms = separate_timer.ms();

    GpuTimer fused_timer;
    {
        NvtxRange range("fusion/fused_residual_rmsnorm_quant");
        fused_timer.start();
        for (int r = 0; r < repeats; ++r) {
            launch_fused(d_x, d_residual, d_gamma, d_fused_norm, d_fused_scale,
                         d_fused_quant, B, H, 0, false);
        }
        CUDA_CHECK(cudaPeekAtLastError());
        fused_timer.stop();
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    float fused_ms = fused_timer.ms();

    CUDA_CHECK(cudaProfilerStop());

    std::vector<float> h_sep_norm(size_t(n));
    std::vector<float> h_fused_norm(size_t(n));
    std::vector<float> h_sep_scale(size_t(B));
    std::vector<float> h_fused_scale(size_t(B));
    std::vector<int8_t> h_sep_quant(size_t(n));
    std::vector<int8_t> h_fused_quant(size_t(n));

    d_sep_norm.copy_to_host(h_sep_norm.data());
    d_fused_norm.copy_to_host(h_fused_norm.data());
    d_sep_scale.copy_to_host(h_sep_scale.data());
    d_fused_scale.copy_to_host(h_fused_scale.data());
    d_sep_quant.copy_to_host(h_sep_quant.data());
    d_fused_quant.copy_to_host(h_fused_quant.data());

    report("separate_norm", allclose(h_sep_norm, h_ref_norm, 4e-4f, 4e-4f));
    report("fused_norm", allclose(h_fused_norm, h_ref_norm, 4e-4f, 4e-4f));
    report("separate_scale", allclose(h_sep_scale, h_ref_scale, 1e-5f, 1e-5f));
    report("fused_scale", allclose(h_fused_scale, h_ref_scale, 1e-5f, 1e-5f));
    report_i8("separate_quant", h_sep_quant, h_ref_quant);
    report_i8("fused_quant", h_fused_quant, h_ref_quant);

    const double separate_bytes = double(n) * 37.0 + double(B) * sizeof(float);
    const double fused_bytes = double(n) * 29.0 + double(B) * sizeof(float);

    std::printf("fusion profile shape B=%d H=%d repeats=%d elements=%d\n",
                B, H, repeats, n);
    std::printf("separate kernels: %.3f ms total, %.3f us/repeat, launches=%d, approx %.2f GB/s\n",
                separate_ms, 1000.0f * separate_ms / float(repeats), repeats * 4,
                effective_gbs(separate_bytes, repeats, separate_ms));
    std::printf("fused kernel   : %.3f ms total, %.3f us/repeat, launches=%d, approx %.2f GB/s\n",
                fused_ms, 1000.0f * fused_ms / float(repeats), repeats,
                effective_gbs(fused_bytes, repeats, fused_ms));
    std::printf("approx bytes/repeat: separate=%.2f MiB fused=%.2f MiB "
                "(ignores cache effects and profiler replay)\n",
                separate_bytes / (1024.0 * 1024.0),
                fused_bytes / (1024.0 * 1024.0));
    std::printf("profile with: nsys profile --trace=cuda,nvtx,osrt "
                "--capture-range=cudaProfilerApi --capture-range-end=stop "
                "./fusion_profile ...\n");
    std::printf("ncu hint: --kernel-name 'regex:(residual_add|rmsnorm|row_absmax|quantize|fused_residual).*'\n");

    return 0;
}
