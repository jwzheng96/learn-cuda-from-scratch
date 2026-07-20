/*
 * 学习目标: 比较 separate、fused sincos 与 LUT RoPE layout
 * 参数: --B=2 --T=1024 --H=32 --D=128
 * 预期输出: 三条 RoPE 路径在声明容差内 PASS
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#rope-layout-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// rope_layout_profile.cu — profile RoPE and Q/K layout transform choices.
//
// 学习目标:
//   1. 对比 RoPE 后再 layout transpose 与 fused RoPE+layout 的内存流量
//   2. 对比 kernel 内计算 sin/cos 与读取预计算 LUT 的 profiler 特征
//   3. 理解 RoPE 在 decode / short prefill 中为什么可能成为小 kernel 热点
//
// 参数:
//   --B=2          batch/request 数
//   --T=128        token 数
//   --H=16         heads
//   --D=128        head_dim, 必须为偶数
//   --repeats=20   重复次数, 用于放大 profiler 信号
//
// 预期输出:
//   [separate_sincos] PASS ...
//   [fused_sincos] PASS ...
//   [fused_lut] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#rope-layout-profile
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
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

__host__ __device__ inline float rope_angle(int t, int pair) {
    return float(t) * (0.001f + 0.0001f * float(pair & 63));
}

__host__ __device__ inline void rotate_pair(float x0, float x1, float c, float s,
                                            float& y0, float& y1) {
    y0 = fmaf(-x1, s, x0 * c);
    y1 = fmaf( x0, s, x1 * c);
}

__global__ void rope_sincos_bshd_kernel(const float* x, float* tmp,
                                        int B, int T, int H, int D) {
    size_t pair_idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t pairs = size_t(B) * T * H * (D / 2);
    if (pair_idx >= pairs) return;

    int p = int(pair_idx % (D / 2));
    int h = int((pair_idx / (D / 2)) % H);
    int t = int((pair_idx / (size_t(D / 2) * H)) % T);
    int b = int(pair_idx / (size_t(D / 2) * H * T));
    size_t base = ((size_t(b) * T + t) * H + h) * D + 2 * p;

    float angle = rope_angle(t, p);
    float s = sinf(angle);
    float c = cosf(angle);
    float y0, y1;
    rotate_pair(x[base], x[base + 1], c, s, y0, y1);
    tmp[base] = y0;
    tmp[base + 1] = y1;
}

__global__ void bshd_to_bhsd_kernel(const float* tmp, float* out,
                                    int B, int T, int H, int D) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B) * T * H * D;
    if (idx >= total) return;

    int d = int(idx % D);
    int h = int((idx / D) % H);
    int t = int((idx / (size_t(D) * H)) % T);
    int b = int(idx / (size_t(D) * H * T));
    size_t dst = ((size_t(b) * H + h) * T + t) * D + d;
    out[dst] = tmp[idx];
}

__global__ void fused_rope_sincos_bhsd_kernel(const float* x, float* out,
                                              int B, int T, int H, int D) {
    size_t pair_idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t pairs = size_t(B) * T * H * (D / 2);
    if (pair_idx >= pairs) return;

    int p = int(pair_idx % (D / 2));
    int h = int((pair_idx / (D / 2)) % H);
    int t = int((pair_idx / (size_t(D / 2) * H)) % T);
    int b = int(pair_idx / (size_t(D / 2) * H * T));
    size_t src = ((size_t(b) * T + t) * H + h) * D + 2 * p;
    size_t dst = ((size_t(b) * H + h) * T + t) * D + 2 * p;

    float angle = rope_angle(t, p);
    float s = sinf(angle);
    float c = cosf(angle);
    float y0, y1;
    rotate_pair(x[src], x[src + 1], c, s, y0, y1);
    out[dst] = y0;
    out[dst + 1] = y1;
}

__global__ void fused_rope_lut_bhsd_kernel(const float* x, float* out,
                                           const float* cos_lut,
                                           const float* sin_lut,
                                           int B, int T, int H, int D) {
    size_t pair_idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t pairs = size_t(B) * T * H * (D / 2);
    if (pair_idx >= pairs) return;

    int p = int(pair_idx % (D / 2));
    int h = int((pair_idx / (D / 2)) % H);
    int t = int((pair_idx / (size_t(D / 2) * H)) % T);
    int b = int(pair_idx / (size_t(D / 2) * H * T));
    size_t src = ((size_t(b) * T + t) * H + h) * D + 2 * p;
    size_t dst = ((size_t(b) * H + h) * T + t) * D + 2 * p;
    size_t lut_idx = size_t(t) * (D / 2) + p;

    float y0, y1;
    rotate_pair(x[src], x[src + 1], cos_lut[lut_idx], sin_lut[lut_idx], y0, y1);
    out[dst] = y0;
    out[dst + 1] = y1;
}

static void make_lut(std::vector<float>& cos_lut,
                     std::vector<float>& sin_lut,
                     int T, int D) {
    for (int t = 0; t < T; ++t) {
        for (int p = 0; p < D / 2; ++p) {
            float angle = rope_angle(t, p);
            cos_lut[size_t(t) * (D / 2) + p] = float(std::cos(double(angle)));
            sin_lut[size_t(t) * (D / 2) + p] = float(std::sin(double(angle)));
        }
    }
}

static void reference_rope_bhsd(const std::vector<float>& x,
                                std::vector<float>& out,
                                int B, int T, int H, int D) {
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                for (int p = 0; p < D / 2; ++p) {
                    size_t src = ((size_t(b) * T + t) * H + h) * D + 2 * p;
                    size_t dst = ((size_t(b) * H + h) * T + t) * D + 2 * p;
                    float angle = rope_angle(t, p);
                    float c = float(std::cos(double(angle)));
                    float s = float(std::sin(double(angle)));
                    rotate_pair(x[src], x[src + 1], c, s, out[dst], out[dst + 1]);
                }
            }
        }
    }
}

static int div_up(size_t n) {
    return int((n + kBlock - 1) / kBlock);
}

static float run_separate(const DeviceBuffer<float>& x,
                          DeviceBuffer<float>& tmp,
                          DeviceBuffer<float>& out,
                          int B, int T, int H, int D, int repeats) {
    size_t total = size_t(B) * T * H * D;
    size_t pairs = total / 2;
    int pair_grid = div_up(pairs);
    int elem_grid = div_up(total);
    GpuTimer timer;
    NvtxRange range("rope_layout/separate_sincos_then_transpose");
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        rope_sincos_bshd_kernel<<<pair_grid, kBlock>>>(x.ptr, tmp.ptr, B, T, H, D);
    KERNEL_CHECK_ASYNC();
        bshd_to_bhsd_kernel<<<elem_grid, kBlock>>>(tmp.ptr, out.ptr, B, T, H, D);
    KERNEL_CHECK_ASYNC();
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static float run_fused_sincos(const DeviceBuffer<float>& x,
                              DeviceBuffer<float>& out,
                              int B, int T, int H, int D, int repeats) {
    size_t pairs = size_t(B) * T * H * (D / 2);
    int grid = div_up(pairs);
    GpuTimer timer;
    NvtxRange range("rope_layout/fused_sincos_layout");
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        fused_rope_sincos_bhsd_kernel<<<grid, kBlock>>>(x.ptr, out.ptr, B, T, H, D);
    KERNEL_CHECK_ASYNC();
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static float run_fused_lut(const DeviceBuffer<float>& x,
                           DeviceBuffer<float>& out,
                           const DeviceBuffer<float>& cos_lut,
                           const DeviceBuffer<float>& sin_lut,
                           int B, int T, int H, int D, int repeats) {
    size_t pairs = size_t(B) * T * H * (D / 2);
    int grid = div_up(pairs);
    GpuTimer timer;
    NvtxRange range("rope_layout/fused_lut_layout");
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        fused_rope_lut_bhsd_kernel<<<grid, kBlock>>>(
            x.ptr, out.ptr, cos_lut.ptr, sin_lut.ptr, B, T, H, D);
    KERNEL_CHECK_ASYNC();
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static double gbs(double bytes, float ms) {
    return bytes / (double(ms) * 1.0e6);
}

static void print_mode(const char* name, float ms, int repeats, double bytes) {
    std::printf("%-18s: %.3f ms total, %.3f us/iter, approx %.2f GB/s\n",
                name, ms, 1000.0f * ms / float(repeats), gbs(bytes, ms));
}

}  // namespace

int main(int argc, char** argv) {
    const int B = std::max(1, arg_int(argc, argv, "B", 2));
    const int T = std::max(1, arg_int(argc, argv, "T", 128));
    const int H = std::max(1, arg_int(argc, argv, "H", 16));
    int D = std::max(2, arg_int(argc, argv, "D", 128));
    const int repeats = std::max(1, arg_int(argc, argv, "repeats", 20));
    if (D % 2 != 0) ++D;

    const size_t total = size_t(B) * T * H * D;
    const size_t lut_elems = size_t(T) * (D / 2);
    std::vector<float> h_x = make_random(total, 1234, 0.5f);
    std::vector<float> h_ref(total);
    std::vector<float> h_cos(lut_elems), h_sin(lut_elems);
    make_lut(h_cos, h_sin, T, D);
    reference_rope_bhsd(h_x, h_ref, B, T, H, D);

    DeviceBuffer<float> d_x(total), d_tmp(total), d_separate(total);
    DeviceBuffer<float> d_fused_sincos(total), d_fused_lut(total);
    DeviceBuffer<float> d_cos(lut_elems), d_sin(lut_elems);
    d_x.copy_from_host(h_x.data());
    d_cos.copy_from_host(h_cos.data());
    d_sin.copy_from_host(h_sin.data());

    CUDA_CHECK(cudaProfilerStart());
    float separate_ms = run_separate(d_x, d_tmp, d_separate, B, T, H, D, repeats);
    float fused_sincos_ms = run_fused_sincos(d_x, d_fused_sincos, B, T, H, D, repeats);
    float fused_lut_ms = run_fused_lut(d_x, d_fused_lut, d_cos, d_sin, B, T, H, D, repeats);
    CUDA_CHECK(cudaProfilerStop());

    std::vector<float> h_separate(total), h_fused_sincos(total), h_fused_lut(total);
    d_separate.copy_to_host(h_separate.data());
    d_fused_sincos.copy_to_host(h_fused_sincos.data());
    d_fused_lut.copy_to_host(h_fused_lut.data());

    report("separate_sincos", allclose(h_separate, h_ref, 2e-6f, 2e-6f));
    report("fused_sincos", allclose(h_fused_sincos, h_ref, 2e-6f, 2e-6f));
    report("fused_lut", allclose(h_fused_lut, h_ref, 2e-6f, 2e-6f));

    double elem_bytes = double(total) * sizeof(float);
    double pair_lut_bytes = double(total / 2) * 2.0 * sizeof(float);
    double separate_bytes = double(repeats) * elem_bytes * 4.0;
    double fused_sincos_bytes = double(repeats) * elem_bytes * 2.0;
    double fused_lut_bytes = double(repeats) * (elem_bytes * 2.0 + pair_lut_bytes);

    std::printf("rope layout shape B=%d T=%d H=%d D=%d repeats=%d, lut=%.1f KiB\n",
                B, T, H, D, repeats, double(lut_elems * sizeof(float) * 2) / 1024.0);
    print_mode("separate_sincos", separate_ms, repeats, separate_bytes);
    print_mode("fused_sincos", fused_sincos_ms, repeats, fused_sincos_bytes);
    print_mode("fused_lut", fused_lut_ms, repeats, fused_lut_bytes);
    std::printf("profile with: ncu --section SpeedOfLight --section MemoryWorkloadAnalysis "
                "--kernel-name 'regex:(rope_sincos|bshd_to_bhsd|fused_rope).*' "
                "./rope_layout_profile ...\n");
    return 0;
}
