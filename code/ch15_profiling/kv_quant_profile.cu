/*
 * 学习目标: 比较 fp32 与 q8 KV scan 的带宽和量化漂移
 * 参数: --B=2 --T=2048 --H=32 --D=128
 * 预期输出: q8 结果满足显式量化容差并报告 drift
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#kv-quant-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// kv_quant_profile.cu — profile quantized KV cache decode scans.
//
// 学习目标:
//   1. 对比 fp32 KV cache 与 int8 KV cache 在 decode scan 中的 HBM 读取
//   2. 理解 per-token scale 读取、dequant 指令和量化误差如何进入 profile
//   3. 建立评估 FP8/INT8 KV cache 是否改善长上下文 TPOT 的微基准
//
// 参数:
//   --B=2          batch/request 数
//   --T=1024       当前 decode 需要扫描的历史 token 数
//   --H=8          KV heads
//   --D=128        head_dim
//   --repeats=20   重复次数, 用于放大 profiler 信号
//
// 预期输出:
//   [fp32_kv_scan] PASS ...
//   [q8_kv_scan] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#kv-quant-profile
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

__global__ void kv_scan_fp32_kernel(const float* q,
                                    const float* k_cache,
                                    const float* v_cache,
                                    float* out,
                                    int B, int T, int H, int D) {
    extern __shared__ float smem[];
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh - b * H;
    int tid = threadIdx.x;
    float acc = 0.0f;
    int work = T * D;

    for (int idx = tid; idx < work; idx += blockDim.x) {
        int d = idx % D;
        size_t kv_idx = ((size_t(b) * H + h) * T * D) + idx;
        float qv = q[(size_t(b) * H + h) * D + d];
        acc = fmaf(qv, k_cache[kv_idx], acc);
        acc += 0.001f * v_cache[kv_idx];
    }

    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[bh] = smem[0];
}

__global__ void kv_scan_q8_kernel(const float* q,
                                  const int8_t* k_q8,
                                  const int8_t* v_q8,
                                  const float* k_scale,
                                  const float* v_scale,
                                  float* out,
                                  int B, int T, int H, int D) {
    extern __shared__ float smem[];
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh - b * H;
    int tid = threadIdx.x;
    float acc = 0.0f;
    int work = T * D;

    for (int idx = tid; idx < work; idx += blockDim.x) {
        int t = idx / D;
        int d = idx - t * D;
        size_t kv_idx = ((size_t(b) * H + h) * T * D) + idx;
        size_t scale_idx = (size_t(b) * H + h) * T + t;
        float k = float(k_q8[kv_idx]) * k_scale[scale_idx];
        float v = float(v_q8[kv_idx]) * v_scale[scale_idx];
        float qv = q[(size_t(b) * H + h) * D + d];
        acc = fmaf(qv, k, acc);
        acc += 0.001f * v;
    }

    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[bh] = smem[0];
}

static void quantize_rows_q8(const std::vector<float>& src,
                             std::vector<int8_t>& q8,
                             std::vector<float>& scales,
                             int rows, int D) {
    q8.resize(src.size());
    scales.resize(size_t(rows));
    for (int row = 0; row < rows; ++row) {
        const float* in = src.data() + size_t(row) * D;
        int8_t* out = q8.data() + size_t(row) * D;
        float max_abs = 1.0e-8f;
        for (int d = 0; d < D; ++d) max_abs = std::max(max_abs, std::fabs(in[d]));
        float scale = max_abs / 127.0f;
        scales[size_t(row)] = scale;
        for (int d = 0; d < D; ++d) {
            int v = int(std::lrint(in[d] / scale));
            v = std::max(-127, std::min(127, v));
            out[d] = int8_t(v);
        }
    }
}

static void reference_fp32(const std::vector<float>& q,
                           const std::vector<float>& k,
                           const std::vector<float>& v,
                           std::vector<float>& out,
                           int B, int T, int H, int D) {
    std::fill(out.begin(), out.end(), 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            double acc = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int d = 0; d < D; ++d) {
                    size_t kv_idx = ((size_t(b) * H + h) * T + t) * D + d;
                    float qv = q[(size_t(b) * H + h) * D + d];
                    acc += double(qv) * double(k[kv_idx]);
                    acc += 0.001 * double(v[kv_idx]);
                }
            }
            out[size_t(b) * H + h] = float(acc);
        }
    }
}

static void reference_q8(const std::vector<float>& q,
                         const std::vector<int8_t>& k,
                         const std::vector<int8_t>& v,
                         const std::vector<float>& k_scale,
                         const std::vector<float>& v_scale,
                         std::vector<float>& out,
                         int B, int T, int H, int D) {
    std::fill(out.begin(), out.end(), 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            double acc = 0.0;
            for (int t = 0; t < T; ++t) {
                size_t scale_idx = (size_t(b) * H + h) * T + t;
                for (int d = 0; d < D; ++d) {
                    size_t kv_idx = scale_idx * D + d;
                    float qv = q[(size_t(b) * H + h) * D + d];
                    float kdq = float(k[kv_idx]) * k_scale[scale_idx];
                    float vdq = float(v[kv_idx]) * v_scale[scale_idx];
                    acc += double(qv) * double(kdq);
                    acc += 0.001 * double(vdq);
                }
            }
            out[size_t(b) * H + h] = float(acc);
        }
    }
}

static float run_fp32(const DeviceBuffer<float>& q,
                      const DeviceBuffer<float>& k,
                      const DeviceBuffer<float>& v,
                      DeviceBuffer<float>& out,
                      int B, int T, int H, int D, int repeats) {
    GpuTimer timer;
    NvtxRange range("kv_quant/fp32_kv_scan");
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        kv_scan_fp32_kernel<<<B * H, kBlock, kBlock * sizeof(float)>>>(
            q.ptr, k.ptr, v.ptr, out.ptr, B, T, H, D);
    KERNEL_CHECK_ASYNC();
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static float run_q8(const DeviceBuffer<float>& q,
                    const DeviceBuffer<int8_t>& k,
                    const DeviceBuffer<int8_t>& v,
                    const DeviceBuffer<float>& k_scale,
                    const DeviceBuffer<float>& v_scale,
                    DeviceBuffer<float>& out,
                    int B, int T, int H, int D, int repeats) {
    GpuTimer timer;
    NvtxRange range("kv_quant/q8_kv_scan_dequant");
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        kv_scan_q8_kernel<<<B * H, kBlock, kBlock * sizeof(float)>>>(
            q.ptr, k.ptr, v.ptr, k_scale.ptr, v_scale.ptr, out.ptr, B, T, H, D);
    KERNEL_CHECK_ASYNC();
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static double fp32_scan_bytes(int B, int T, int H, int D) {
    double q = double(B) * H * T * D * sizeof(float);
    double kv = double(B) * H * T * D * 2.0 * sizeof(float);
    double out = double(B) * H * sizeof(float);
    return q + kv + out;
}

static double q8_scan_bytes(int B, int T, int H, int D) {
    double q = double(B) * H * T * D * sizeof(float);
    double kv = double(B) * H * T * D * 2.0 * sizeof(int8_t);
    double scales = double(B) * H * T * 2.0 * sizeof(float);
    double out = double(B) * H * sizeof(float);
    return q + kv + scales + out;
}

static void print_mode(const char* name, float ms, int repeats, double bytes) {
    std::printf("%-14s: %.3f ms total, %.3f us/repeat, approx %.2f GB/s\n",
                name, ms, 1000.0f * ms / float(repeats),
                (bytes * double(repeats)) / (double(ms) * 1.0e6));
}

}  // namespace

int main(int argc, char** argv) {
    const int B = std::max(1, arg_int(argc, argv, "B", 2));
    const int T = std::max(1, arg_int(argc, argv, "T", 1024));
    const int H = std::max(1, arg_int(argc, argv, "H", 8));
    const int D = std::max(1, arg_int(argc, argv, "D", 128));
    const int repeats = std::max(1, arg_int(argc, argv, "repeats", 20));

    const size_t q_elems = size_t(B) * H * D;
    const size_t kv_elems = size_t(B) * H * T * D;
    const int rows = B * H * T;
    std::vector<float> h_q = make_random(q_elems, 9191, 0.02f);
    std::vector<float> h_k = make_random(kv_elems, 9192, 0.02f);
    std::vector<float> h_v = make_random(kv_elems, 9193, 0.02f);
    std::vector<int8_t> h_k_q8, h_v_q8;
    std::vector<float> h_k_scale, h_v_scale;
    quantize_rows_q8(h_k, h_k_q8, h_k_scale, rows, D);
    quantize_rows_q8(h_v, h_v_q8, h_v_scale, rows, D);

    std::vector<float> ref_fp32(q_elems / D);
    std::vector<float> ref_q8(q_elems / D);
    reference_fp32(h_q, h_k, h_v, ref_fp32, B, T, H, D);
    reference_q8(h_q, h_k_q8, h_v_q8, h_k_scale, h_v_scale, ref_q8, B, T, H, D);

    DeviceBuffer<float> d_q(q_elems), d_k(kv_elems), d_v(kv_elems);
    DeviceBuffer<int8_t> d_k_q8(kv_elems), d_v_q8(kv_elems);
    DeviceBuffer<float> d_k_scale(h_k_scale.size()), d_v_scale(h_v_scale.size());
    DeviceBuffer<float> d_fp32_out(size_t(B) * H), d_q8_out(size_t(B) * H);
    d_q.copy_from_host(h_q.data());
    d_k.copy_from_host(h_k.data());
    d_v.copy_from_host(h_v.data());
    d_k_q8.copy_from_host(h_k_q8.data());
    d_v_q8.copy_from_host(h_v_q8.data());
    d_k_scale.copy_from_host(h_k_scale.data());
    d_v_scale.copy_from_host(h_v_scale.data());

    CUDA_CHECK(cudaProfilerStart());
    float fp32_ms = run_fp32(d_q, d_k, d_v, d_fp32_out, B, T, H, D, repeats);
    float q8_ms = run_q8(d_q, d_k_q8, d_v_q8, d_k_scale, d_v_scale, d_q8_out,
                         B, T, H, D, repeats);
    CUDA_CHECK(cudaProfilerStop());

    std::vector<float> h_fp32_out(size_t(B) * H);
    std::vector<float> h_q8_out(size_t(B) * H);
    d_fp32_out.copy_to_host(h_fp32_out.data());
    d_q8_out.copy_to_host(h_q8_out.data());

    report("fp32_kv_scan", allclose(h_fp32_out, ref_fp32, 1e-3f, 1e-3f));
    report("q8_kv_scan", allclose(h_q8_out, ref_q8, 1e-3f, 1e-3f));
    CheckResult drift = allclose(h_q8_out, h_fp32_out, 1e-3f, 1e-2f);

    double fp32_bytes = fp32_scan_bytes(B, T, H, D);
    double q8_bytes = q8_scan_bytes(B, T, H, D);
    std::printf("KV quant shape B=%d T=%d H=%d D=%d repeats=%d rows=%d\n",
                B, T, H, D, repeats, rows);
    print_mode("fp32_kv", fp32_ms, repeats, fp32_bytes);
    print_mode("q8_kv", q8_ms, repeats, q8_bytes);
    std::printf("static bytes ratio q8/fp32 = %.3f (includes q fp32 read and per-token scales)\n",
                q8_bytes / fp32_bytes);
    std::printf("quantization drift vs fp32: max_abs=%.3e max_rel=%.3e l2=%.3e\n",
                drift.max_abs, drift.max_rel, drift.l2_err);
    std::printf("profile with: ncu --section MemoryWorkloadAnalysis "
                "--kernel-name 'regex:kv_scan_(fp32|q8).*' ./kv_quant_profile ...\n");
    return 0;
}
