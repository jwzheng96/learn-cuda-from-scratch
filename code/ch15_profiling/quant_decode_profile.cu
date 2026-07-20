/*
 * 学习目标: 比较 fp32、W8A16 与 W4A16 decode GEMV
 * 参数: --N=4096 --K=4096 --group=128
 * 预期输出: 量化路径满足声明容差并报告 bytes/drift
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#quant-decode-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// quant_decode_profile.cu — profile W8A16 / W4A16 style decode GEMV.
//
// 学习目标:
//   1. 理解 decode GEMV 为什么常被权重 HBM 读取限制
//   2. 对比 fp32、group-wise int8、packed int4 权重读取与 dequant 成本
//   3. 用静态 bytes / FLOP/Byte 帮 Nsight Compute roofline 建立量化直觉
//
// 参数:
//   --N=4096       输出维度
//   --K=4096       输入维度
//   --group=128    group-wise quantization 的 group size
//   --repeats=20   kernel 重复次数, 便于 profiler 采样
//
// 预期输出:
//   [fp32_gemv] PASS ...
//   [q8_gemv] PASS ...
//   [q4_gemv] PASS ...
//   quantization drift vs fp32: ...
//
// 对应 HTML: docs/ch15-profiling/index.html#quant-decode-profile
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

__device__ inline int unpack_i4(uint8_t byte, int high) {
    int nibble = high ? int(byte >> 4) : int(byte & 0x0f);
    return nibble >= 8 ? nibble - 16 : nibble;
}

__global__ void gemv_fp32_kernel(const float* W, const float* x, float* y,
                                 int N, int K) {
    extern __shared__ float smem[];
    int n = blockIdx.x;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        acc += W[size_t(n) * K + k] * x[k];
    }
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[n] = smem[0];
}

__global__ void gemv_q8_kernel(const int8_t* Wq, const float* scales,
                               const float* x, float* y,
                               int N, int K, int group_size, int groups) {
    extern __shared__ float smem[];
    int n = blockIdx.x;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        int g = k / group_size;
        float s = scales[size_t(n) * groups + g];
        int q = int(Wq[size_t(n) * K + k]);
        acc += float(q) * s * x[k];
    }
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[n] = smem[0];
}

__global__ void gemv_q4_kernel(const uint8_t* Wq, const float* scales,
                               const float* x, float* y,
                               int N, int K, int group_size,
                               int groups, int packed_per_row) {
    extern __shared__ float smem[];
    int n = blockIdx.x;
    int tid = threadIdx.x;
    float acc = 0.0f;
    const uint8_t* row = Wq + size_t(n) * packed_per_row;
    for (int k = tid; k < K; k += blockDim.x) {
        int g = k / group_size;
        float s = scales[size_t(n) * groups + g];
        uint8_t byte = row[k >> 1];
        int q = unpack_i4(byte, k & 1);
        acc += float(q) * s * x[k];
    }
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[n] = smem[0];
}

static int clamp_int(int v, int lo, int hi) {
    return std::max(lo, std::min(hi, v));
}

static int8_t quant_i8(float v, float scale) {
    int q = int(std::lrint(v / scale));
    return int8_t(clamp_int(q, -127, 127));
}

static int quant_i4(float v, float scale) {
    int q = int(std::lrint(v / scale));
    return clamp_int(q, -8, 7);
}

static void set_i4(std::vector<uint8_t>& packed, int packed_per_row,
                   int n, int k, int q) {
    uint8_t nibble = uint8_t(q & 0x0f);
    size_t idx = size_t(n) * packed_per_row + size_t(k / 2);
    if ((k & 1) == 0) {
        packed[idx] = uint8_t((packed[idx] & 0xf0u) | nibble);
    } else {
        packed[idx] = uint8_t((packed[idx] & 0x0fu) | uint8_t(nibble << 4));
    }
}

static int get_i4(const std::vector<uint8_t>& packed, int packed_per_row,
                  int n, int k) {
    uint8_t byte = packed[size_t(n) * packed_per_row + size_t(k / 2)];
    int nibble = (k & 1) ? int(byte >> 4) : int(byte & 0x0f);
    return nibble >= 8 ? nibble - 16 : nibble;
}

static void quantize_q8(const std::vector<float>& W,
                        std::vector<int8_t>& Wq,
                        std::vector<float>& scales,
                        int N, int K, int group_size, int groups) {
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < groups; ++g) {
            int k0 = g * group_size;
            int k1 = std::min(K, k0 + group_size);
            float max_abs = 0.0f;
            for (int k = k0; k < k1; ++k) {
                max_abs = std::max(max_abs, std::fabs(W[size_t(n) * K + k]));
            }
            float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
            scales[size_t(n) * groups + g] = scale;
            for (int k = k0; k < k1; ++k) {
                Wq[size_t(n) * K + k] = quant_i8(W[size_t(n) * K + k], scale);
            }
        }
    }
}

static void quantize_q4(const std::vector<float>& W,
                        std::vector<uint8_t>& Wq,
                        std::vector<float>& scales,
                        int N, int K, int group_size, int groups,
                        int packed_per_row) {
    std::fill(Wq.begin(), Wq.end(), uint8_t(0));
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < groups; ++g) {
            int k0 = g * group_size;
            int k1 = std::min(K, k0 + group_size);
            float max_abs = 0.0f;
            for (int k = k0; k < k1; ++k) {
                max_abs = std::max(max_abs, std::fabs(W[size_t(n) * K + k]));
            }
            float scale = max_abs > 0.0f ? max_abs / 7.0f : 1.0f;
            scales[size_t(n) * groups + g] = scale;
            for (int k = k0; k < k1; ++k) {
                int q = quant_i4(W[size_t(n) * K + k], scale);
                set_i4(Wq, packed_per_row, n, k, q);
            }
        }
    }
}

static void gemv_fp32_cpu(const std::vector<float>& W, const std::vector<float>& x,
                          std::vector<float>& y, int N, int K) {
    for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += W[size_t(n) * K + k] * x[k];
        y[n] = acc;
    }
}

static void gemv_q8_cpu(const std::vector<int8_t>& Wq,
                        const std::vector<float>& scales,
                        const std::vector<float>& x,
                        std::vector<float>& y,
                        int N, int K, int group_size, int groups) {
    for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            int g = k / group_size;
            float s = scales[size_t(n) * groups + g];
            acc += float(Wq[size_t(n) * K + k]) * s * x[k];
        }
        y[n] = acc;
    }
}

static void gemv_q4_cpu(const std::vector<uint8_t>& Wq,
                        const std::vector<float>& scales,
                        const std::vector<float>& x,
                        std::vector<float>& y,
                        int N, int K, int group_size, int groups,
                        int packed_per_row) {
    for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            int g = k / group_size;
            float s = scales[size_t(n) * groups + g];
            int q = get_i4(Wq, packed_per_row, n, k);
            acc += float(q) * s * x[k];
        }
        y[n] = acc;
    }
}

static double bytes_to_mb(size_t bytes) {
    return double(bytes) / 1.0e6;
}

static double bandwidth_gbs(size_t bytes, float ms) {
    return double(bytes) / (double(ms) * 1.0e6);
}

static void print_static_model(const char* name, double ops, size_t bytes,
                               float ms_total, int repeats) {
    double ms_per = double(ms_total) / double(repeats);
    double intensity = ops / double(bytes);
    double gbs = bandwidth_gbs(bytes * size_t(repeats), ms_total);
    double perf = gflops(ops * double(repeats), ms_total);
    std::printf("%-8s: %.3f ms/launch, %.2f GFLOP/s, %.2f GB/s, "
                "%.3f FLOP/Byte, %.2f MB streamed/launch\n",
                name, ms_per, perf, gbs, intensity, bytes_to_mb(bytes));
}

}  // namespace

int main(int argc, char** argv) {
    const int N = std::max(1, arg_int(argc, argv, "N", 4096));
    const int K = std::max(1, arg_int(argc, argv, "K", 4096));
    const int group_size = std::max(1, arg_int(argc, argv, "group", 128));
    const int repeats = std::max(1, arg_int(argc, argv, "repeats", 20));
    const int groups = (K + group_size - 1) / group_size;
    const int packed_per_row = (K + 1) / 2;
    const size_t w_elems = size_t(N) * K;

    std::vector<float> h_W = make_random(w_elems, 8021, 0.04f);
    std::vector<float> h_x = make_random(K, 9137, 0.5f);
    std::vector<int8_t> h_Wq8(w_elems);
    std::vector<uint8_t> h_Wq4(size_t(N) * packed_per_row);
    std::vector<float> h_s8(size_t(N) * groups);
    std::vector<float> h_s4(size_t(N) * groups);

    quantize_q8(h_W, h_Wq8, h_s8, N, K, group_size, groups);
    quantize_q4(h_W, h_Wq4, h_s4, N, K, group_size, groups, packed_per_row);

    std::vector<float> h_fp32(N), h_q8(N), h_q4(N);
    std::vector<float> h_ref_fp32(N), h_ref_q8(N), h_ref_q4(N);
    gemv_fp32_cpu(h_W, h_x, h_ref_fp32, N, K);
    gemv_q8_cpu(h_Wq8, h_s8, h_x, h_ref_q8, N, K, group_size, groups);
    gemv_q4_cpu(h_Wq4, h_s4, h_x, h_ref_q4, N, K, group_size, groups, packed_per_row);

    DeviceBuffer<float> d_W(w_elems), d_x(K), d_y(N);
    DeviceBuffer<int8_t> d_Wq8(w_elems);
    DeviceBuffer<uint8_t> d_Wq4(size_t(N) * packed_per_row);
    DeviceBuffer<float> d_s8(size_t(N) * groups), d_s4(size_t(N) * groups);
    d_W.copy_from_host(h_W.data());
    d_x.copy_from_host(h_x.data());
    d_Wq8.copy_from_host(h_Wq8.data());
    d_Wq4.copy_from_host(h_Wq4.data());
    d_s8.copy_from_host(h_s8.data());
    d_s4.copy_from_host(h_s4.data());

    CUDA_CHECK(cudaProfilerStart());

    float ms_fp32 = 0.0f;
    {
        NvtxRange range("decode/gemv_fp32_weight_read");
        GpuTimer timer;
        timer.start();
        for (int r = 0; r < repeats; ++r) {
            gemv_fp32_kernel<<<N, kBlock, kBlock * sizeof(float)>>>(
                d_W.ptr, d_x.ptr, d_y.ptr, N, K);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        timer.stop();
        KERNEL_CHECK();
        ms_fp32 = timer.ms();
    }
    d_y.copy_to_host(h_fp32.data());

    float ms_q8 = 0.0f;
    {
        NvtxRange range("decode/gemv_q8_dequant_weight_read");
        GpuTimer timer;
        timer.start();
        for (int r = 0; r < repeats; ++r) {
            gemv_q8_kernel<<<N, kBlock, kBlock * sizeof(float)>>>(
                d_Wq8.ptr, d_s8.ptr, d_x.ptr, d_y.ptr, N, K, group_size, groups);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        timer.stop();
        KERNEL_CHECK();
        ms_q8 = timer.ms();
    }
    d_y.copy_to_host(h_q8.data());

    float ms_q4 = 0.0f;
    {
        NvtxRange range("decode/gemv_q4_dequant_weight_read");
        GpuTimer timer;
        timer.start();
        for (int r = 0; r < repeats; ++r) {
            gemv_q4_kernel<<<N, kBlock, kBlock * sizeof(float)>>>(
                d_Wq4.ptr, d_s4.ptr, d_x.ptr, d_y.ptr,
                N, K, group_size, groups, packed_per_row);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        timer.stop();
        KERNEL_CHECK();
        ms_q4 = timer.ms();
    }
    d_y.copy_to_host(h_q4.data());

    CUDA_CHECK(cudaProfilerStop());

    report("fp32_gemv", allclose(h_fp32, h_ref_fp32, 3e-3f, 3e-3f));
    report("q8_gemv", allclose(h_q8, h_ref_q8, 1e-2f, 1e-2f));
    report("q4_gemv", allclose(h_q4, h_ref_q4, 1e-2f, 1e-2f));

    CheckResult q8_drift = allclose(h_ref_q8, h_ref_fp32, 1.0e9f, 1.0e9f);
    CheckResult q4_drift = allclose(h_ref_q4, h_ref_fp32, 1.0e9f, 1.0e9f);
    std::printf("quantization drift vs fp32: q8 max_abs=%.3e l2=%.3e, "
                "q4 max_abs=%.3e l2=%.3e\n",
                q8_drift.max_abs, q8_drift.l2_err, q4_drift.max_abs, q4_drift.l2_err);

    const double ops = 2.0 * double(N) * double(K);
    const size_t x_bytes = size_t(K) * sizeof(float);
    const size_t y_bytes = size_t(N) * sizeof(float);
    const size_t scale_bytes = size_t(N) * groups * sizeof(float);
    const size_t fp32_bytes = w_elems * sizeof(float) + x_bytes + y_bytes;
    const size_t q8_bytes = w_elems * sizeof(int8_t) + scale_bytes + x_bytes + y_bytes;
    const size_t q4_bytes = size_t(N) * packed_per_row * sizeof(uint8_t) +
                            scale_bytes + x_bytes + y_bytes;

    std::printf("quant decode shape N=%d K=%d group=%d groups=%d repeats=%d\n",
                N, K, group_size, groups, repeats);
    print_static_model("fp32", ops, fp32_bytes, ms_fp32, repeats);
    print_static_model("w8a16", ops, q8_bytes, ms_q8, repeats);
    print_static_model("w4a16", ops, q4_bytes, ms_q4, repeats);
    std::printf("weight bytes per launch: fp32=%.2f MB, q8=%.2f MB, q4=%.2f MB, scales=%.2f MB\n",
                bytes_to_mb(w_elems * sizeof(float)),
                bytes_to_mb(w_elems * sizeof(int8_t)),
                bytes_to_mb(size_t(N) * packed_per_row * sizeof(uint8_t)),
                bytes_to_mb(scale_bytes));
    std::printf("profile with: ncu --section SpeedOfLight --section MemoryWorkloadAnalysis "
                "--kernel-name 'regex:gemv_(fp32|q8|q4).*' ./quant_decode_profile ...\n");
    return 0;
}
