/*
 * 学习目标: 比较 MHA、GQA 与 MQA decode KV scan 字节
 * 参数: --B=2 --T=2048 --QH=32 --KVH=8 --D=128
 * 预期输出: 三种 head 映射均与 CPU reference 一致
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#gqa-decode-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// gqa_decode_profile.cu — profile MHA / GQA / MQA KV-cache decode scans.
//
// 学习目标:
//   1. 对比 MHA、GQA、MQA 在 decode attention 中的 KV cache 读取字节
//   2. 理解 KV head 数如何影响长上下文 TPOT、HBM 占用和 L2 复用
//   3. 建立用 Nsight Compute 验证 KV scan memory-bound 的方法
//
// 参数:
//   --B=2          batch/request 数
//   --T=1024       当前 decode 需要扫描的历史 token 数
//   --QH=32        query head 数，示例要求 QH <= 32
//   --GQA_KVH=8    GQA 的 KV head 数，必须整除 QH
//   --D=128        head_dim
//   --repeats=20   重复次数, 用于放大 profiler 信号
//
// 预期输出:
//   [mha_scan] PASS ...
//   [gqa_scan] PASS ...
//   [mqa_scan] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#gqa-decode-profile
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
constexpr int kMaxGroup = 32;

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

__global__ void grouped_kv_decode_scan_kernel(const float* q,
                                              const float* k_cache,
                                              const float* v_cache,
                                              float* out,
                                              int B, int T, int QH, int KVH,
                                              int D) {
    extern __shared__ float smem[];
    int block = blockIdx.x;
    int b = block / KVH;
    int kvh = block - b * KVH;
    int group = QH / KVH;
    int tid = threadIdx.x;
    float acc[kMaxGroup];

    for (int g = 0; g < kMaxGroup; ++g) acc[g] = 0.0f;

    int work = T * D;
    for (int idx = tid; idx < work; idx += blockDim.x) {
        int d = idx % D;
        float k = k_cache[(size_t(b) * KVH * T * D) + (size_t(kvh) * T * D) + idx];
        float v = v_cache[(size_t(b) * KVH * T * D) + (size_t(kvh) * T * D) + idx];
        for (int g = 0; g < group; ++g) {
            int qh = kvh * group + g;
            float qv = q[(size_t(b) * QH + qh) * D + d];
            acc[g] = fmaf(qv, k, acc[g]);
            acc[g] += 0.001f * v;
        }
    }

    for (int g = 0; g < group; ++g) {
        smem[size_t(g) * blockDim.x + tid] = acc[g];
    }
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int g = 0; g < group; ++g) {
                smem[size_t(g) * blockDim.x + tid] +=
                    smem[size_t(g) * blockDim.x + tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int g = 0; g < group; ++g) {
            int qh = kvh * group + g;
            out[size_t(b) * QH + qh] = smem[size_t(g) * blockDim.x];
        }
    }
}

static void reference_scan(const std::vector<float>& q,
                           const std::vector<float>& k_cache,
                           const std::vector<float>& v_cache,
                           std::vector<float>& out,
                           int B, int T, int QH, int KVH, int D) {
    int group = QH / KVH;
    std::fill(out.begin(), out.end(), 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int kvh = 0; kvh < KVH; ++kvh) {
            for (int g = 0; g < group; ++g) {
                int qh = kvh * group + g;
                double acc = 0.0;
                for (int t = 0; t < T; ++t) {
                    for (int d = 0; d < D; ++d) {
                        size_t kv_idx = (size_t(b) * KVH * T + size_t(kvh) * T + t) * D + d;
                        float qv = q[(size_t(b) * QH + qh) * D + d];
                        acc += double(qv) * double(k_cache[kv_idx]);
                        acc += 0.001 * double(v_cache[kv_idx]);
                    }
                }
                out[size_t(b) * QH + qh] = float(acc);
            }
        }
    }
}

static float run_mode(const char* range_name,
                      const DeviceBuffer<float>& q,
                      const DeviceBuffer<float>& k,
                      const DeviceBuffer<float>& v,
                      DeviceBuffer<float>& out,
                      int B, int T, int QH, int KVH, int D,
                      int repeats) {
    int group = QH / KVH;
    size_t smem = size_t(group) * kBlock * sizeof(float);
    GpuTimer timer;
    NvtxRange range(range_name);
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        grouped_kv_decode_scan_kernel<<<B * KVH, kBlock, smem>>>(
            q.ptr, k.ptr, v.ptr, out.ptr, B, T, QH, KVH, D);
    KERNEL_CHECK_ASYNC();
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static double kv_bytes(int B, int T, int KVH, int D) {
    return double(B) * double(T) * double(KVH) * double(D) * 2.0 * sizeof(float);
}

static double scan_bytes(int B, int T, int QH, int KVH, int D) {
    double q_bytes = double(B) * double(T) * double(QH) * double(D) * sizeof(float);
    double out_bytes = double(B) * double(QH) * sizeof(float);
    return q_bytes + kv_bytes(B, T, KVH, D) + out_bytes;
}

static void print_mode(const char* name, float ms, int repeats,
                       int B, int T, int QH, int KVH, int D) {
    double bytes = scan_bytes(B, T, QH, KVH, D);
    std::printf("%-12s KVH=%d group=%d: %.3f ms total, %.3f us/repeat, approx %.2f GB/s\n",
                name, KVH, QH / KVH, ms, 1000.0f * ms / float(repeats),
                (bytes * double(repeats)) / (double(ms) * 1.0e6));
}

}  // namespace

int main(int argc, char** argv) {
    const int B = std::max(1, arg_int(argc, argv, "B", 2));
    const int T = std::max(1, arg_int(argc, argv, "T", 1024));
    const int QH = std::max(1, arg_int(argc, argv, "QH", 32));
    const int GQA_KVH = std::max(1, std::min(QH, arg_int(argc, argv, "GQA_KVH", 8)));
    const int D = std::max(1, arg_int(argc, argv, "D", 128));
    const int repeats = std::max(1, arg_int(argc, argv, "repeats", 20));

    if (QH > kMaxGroup) {
        std::fprintf(stderr, "this tutorial kernel requires QH <= %d for the MQA group\n",
                     kMaxGroup);
        return 1;
    }
    if (QH % GQA_KVH != 0) {
        std::fprintf(stderr, "GQA_KVH must divide QH: QH=%d GQA_KVH=%d\n", QH, GQA_KVH);
        return 1;
    }

    std::vector<float> h_q = make_random(size_t(B) * QH * D, 1701, 0.02f);
    std::vector<float> h_k_mha = make_random(size_t(B) * QH * T * D, 1702, 0.02f);
    std::vector<float> h_v_mha = make_random(size_t(B) * QH * T * D, 1703, 0.02f);
    std::vector<float> h_k_gqa = make_random(size_t(B) * GQA_KVH * T * D, 1704, 0.02f);
    std::vector<float> h_v_gqa = make_random(size_t(B) * GQA_KVH * T * D, 1705, 0.02f);
    std::vector<float> h_k_mqa = make_random(size_t(B) * T * D, 1706, 0.02f);
    std::vector<float> h_v_mqa = make_random(size_t(B) * T * D, 1707, 0.02f);

    std::vector<float> ref_mha(size_t(B) * QH);
    std::vector<float> ref_gqa(size_t(B) * QH);
    std::vector<float> ref_mqa(size_t(B) * QH);
    reference_scan(h_q, h_k_mha, h_v_mha, ref_mha, B, T, QH, QH, D);
    reference_scan(h_q, h_k_gqa, h_v_gqa, ref_gqa, B, T, QH, GQA_KVH, D);
    reference_scan(h_q, h_k_mqa, h_v_mqa, ref_mqa, B, T, QH, 1, D);

    DeviceBuffer<float> d_q(size_t(B) * QH * D);
    DeviceBuffer<float> d_k_mha(size_t(B) * QH * T * D);
    DeviceBuffer<float> d_v_mha(size_t(B) * QH * T * D);
    DeviceBuffer<float> d_k_gqa(size_t(B) * GQA_KVH * T * D);
    DeviceBuffer<float> d_v_gqa(size_t(B) * GQA_KVH * T * D);
    DeviceBuffer<float> d_k_mqa(size_t(B) * T * D);
    DeviceBuffer<float> d_v_mqa(size_t(B) * T * D);
    DeviceBuffer<float> d_out_mha(size_t(B) * QH);
    DeviceBuffer<float> d_out_gqa(size_t(B) * QH);
    DeviceBuffer<float> d_out_mqa(size_t(B) * QH);

    d_q.copy_from_host(h_q.data());
    d_k_mha.copy_from_host(h_k_mha.data());
    d_v_mha.copy_from_host(h_v_mha.data());
    d_k_gqa.copy_from_host(h_k_gqa.data());
    d_v_gqa.copy_from_host(h_v_gqa.data());
    d_k_mqa.copy_from_host(h_k_mqa.data());
    d_v_mqa.copy_from_host(h_v_mqa.data());

    grouped_kv_decode_scan_kernel<<<B * QH, kBlock, size_t(kBlock) * sizeof(float)>>>(
        d_q.ptr, d_k_mha.ptr, d_v_mha.ptr, d_out_mha.ptr, B, T, QH, QH, D);
    KERNEL_CHECK();
    grouped_kv_decode_scan_kernel<<<B * GQA_KVH, kBlock,
                                    size_t(QH / GQA_KVH) * kBlock * sizeof(float)>>>(
        d_q.ptr, d_k_gqa.ptr, d_v_gqa.ptr, d_out_gqa.ptr, B, T, QH, GQA_KVH, D);
    KERNEL_CHECK();
    grouped_kv_decode_scan_kernel<<<B, kBlock, size_t(QH) * kBlock * sizeof(float)>>>(
        d_q.ptr, d_k_mqa.ptr, d_v_mqa.ptr, d_out_mqa.ptr, B, T, QH, 1, D);
    KERNEL_CHECK();

    CUDA_CHECK(cudaProfilerStart());
    float mha_ms = run_mode("gqa/mha_kvh_equals_qh", d_q, d_k_mha, d_v_mha,
                            d_out_mha, B, T, QH, QH, D, repeats);
    float gqa_ms = run_mode("gqa/grouped_query_attention", d_q, d_k_gqa, d_v_gqa,
                            d_out_gqa, B, T, QH, GQA_KVH, D, repeats);
    float mqa_ms = run_mode("gqa/multi_query_attention", d_q, d_k_mqa, d_v_mqa,
                            d_out_mqa, B, T, QH, 1, D, repeats);
    CUDA_CHECK(cudaProfilerStop());

    std::vector<float> out_mha(size_t(B) * QH);
    std::vector<float> out_gqa(size_t(B) * QH);
    std::vector<float> out_mqa(size_t(B) * QH);
    d_out_mha.copy_to_host(out_mha.data());
    d_out_gqa.copy_to_host(out_gqa.data());
    d_out_mqa.copy_to_host(out_mqa.data());
    report("mha_scan", allclose(out_mha, ref_mha, 2e-3f, 2e-3f));
    report("gqa_scan", allclose(out_gqa, ref_gqa, 2e-3f, 2e-3f));
    report("mqa_scan", allclose(out_mqa, ref_mqa, 2e-3f, 2e-3f));

    double mha_kv = kv_bytes(B, T, QH, D);
    double gqa_kv = kv_bytes(B, T, GQA_KVH, D);
    double mqa_kv = kv_bytes(B, T, 1, D);
    std::printf("gqa decode shape B=%d T=%d QH=%d GQA_KVH=%d D=%d repeats=%d\n",
                B, T, QH, GQA_KVH, D, repeats);
    std::printf("KV cache bytes: MHA=%.2f MiB GQA=%.2f MiB MQA=%.2f MiB "
                "(GQA saves %.1fx vs MHA, MQA saves %.1fx)\n",
                mha_kv / (1024.0 * 1024.0),
                gqa_kv / (1024.0 * 1024.0),
                mqa_kv / (1024.0 * 1024.0),
                mha_kv / gqa_kv, mha_kv / mqa_kv);
    print_mode("MHA", mha_ms, repeats, B, T, QH, QH, D);
    print_mode("GQA", gqa_ms, repeats, B, T, QH, GQA_KVH, D);
    print_mode("MQA", mqa_ms, repeats, B, T, QH, 1, D);
    std::printf("Nsight Compute expectation: all three scans are memory-heavy; "
                "GQA/MQA reduce KV bytes but increase query heads per KV block.\n");
    std::printf("profile with: nsys profile --trace=cuda,nvtx,osrt "
                "--capture-range=cudaProfilerApi --capture-range-end=stop "
                "./gqa_decode_profile ...\n");
    return 0;
}
