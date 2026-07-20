/*
 * 学习目标: 比较 target-only 与 speculative verify/compact
 * 参数: --N=4096 --windows=256 --draft=4 --accept=3
 * 预期输出: accepted-token 序列等价并报告 verify waste
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#spec-decode-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// spec_decode_profile.cu — profile speculative decoding verify batches.
//
// 学习目标:
//   1. 对比 target-only decode 与 speculative verify batch 的 launch 结构
//   2. 理解 draft length、accept length、verify waste 如何影响 TPOT
//   3. 在 Nsight Systems 中识别 verify batch、accepted token compact 和 GPU 空洞
//
// 参数:
//   --N=4096       每个 token 模拟的 hidden/logits 元素数
//   --windows=128  speculative decode window 数
//   --draft=4      draft model 每个 window 提议的 token 数
//   --accept=3     每个 window 被 target 接受的 token 数，必须 <= draft
//
// 预期输出:
//   [target_only] PASS ...
//   [spec_verify] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#spec-decode-profile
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

__host__ __device__ inline float verify_value(float x, int proposal_id, int i) {
    float scale = 0.997f + 0.0001f * float(proposal_id & 7);
    float bias = 0.0003f * float((proposal_id % 17) - 8);
    float y = fmaf(x, scale, bias);
    y = fmaf(y, 0.25f, 0.00001f * float(i & 31));
    return y;
}

__global__ void target_only_token_kernel(const float* x, float* accepted,
                                         int n, int accepted_idx,
                                         int proposal_id) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        accepted[size_t(accepted_idx) * n + i] = verify_value(x[i], proposal_id, i);
    }
}

__global__ void spec_verify_window_kernel(const float* x, float* proposals,
                                          int n, int proposal_start,
                                          int draft) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = draft * n;
    if (idx >= total) return;
    int j = idx / n;
    int i = idx - j * n;
    int proposal_id = proposal_start + j;
    proposals[size_t(proposal_id) * n + i] = verify_value(x[i], proposal_id, i);
}

__global__ void compact_accepted_window_kernel(const float* proposals,
                                               float* accepted,
                                               int n, int proposal_start,
                                               int accepted_start,
                                               int accept) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = accept * n;
    if (idx >= total) return;
    int j = idx / n;
    int i = idx - j * n;
    accepted[size_t(accepted_start + j) * n + i] =
        proposals[size_t(proposal_start + j) * n + i];
}

static void make_reference(const std::vector<float>& x,
                           std::vector<float>& accepted,
                           int n, int windows, int draft, int accept) {
    for (int w = 0; w < windows; ++w) {
        for (int j = 0; j < accept; ++j) {
            int proposal_id = w * draft + j;
            int out_idx = w * accept + j;
            for (int i = 0; i < n; ++i) {
                accepted[size_t(out_idx) * n + i] =
                    verify_value(x[size_t(i)], proposal_id, i);
            }
        }
    }
}

static float run_target_only(const DeviceBuffer<float>& x,
                             DeviceBuffer<float>& accepted,
                             int n, int windows, int draft, int accept) {
    int grid = (n + kBlock - 1) / kBlock;
    GpuTimer timer;
    NvtxRange range("spec_decode/target_only_one_launch_per_token");
    timer.start();
    for (int w = 0; w < windows; ++w) {
        for (int j = 0; j < accept; ++j) {
            int proposal_id = w * draft + j;
            int out_idx = w * accept + j;
            target_only_token_kernel<<<grid, kBlock>>>(
                x.ptr, accepted.ptr, n, out_idx, proposal_id);
    KERNEL_CHECK_ASYNC();
        }
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static float run_spec_verify(const DeviceBuffer<float>& x,
                             DeviceBuffer<float>& proposals,
                             DeviceBuffer<float>& accepted,
                             int n, int windows, int draft, int accept) {
    int verify_grid = (draft * n + kBlock - 1) / kBlock;
    int compact_grid = (accept * n + kBlock - 1) / kBlock;
    GpuTimer timer;
    NvtxRange range("spec_decode/batched_verify_and_compact");
    timer.start();
    for (int w = 0; w < windows; ++w) {
        int proposal_start = w * draft;
        int accepted_start = w * accept;
        spec_verify_window_kernel<<<verify_grid, kBlock>>>(
            x.ptr, proposals.ptr, n, proposal_start, draft);
    KERNEL_CHECK_ASYNC();
        compact_accepted_window_kernel<<<compact_grid, kBlock>>>(
            proposals.ptr, accepted.ptr, n, proposal_start, accepted_start, accept);
    KERNEL_CHECK_ASYNC();
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static double bytes_target_only(int n, int accepted_tokens) {
    return double(accepted_tokens) * double(n) * 2.0 * sizeof(float);
}

static double bytes_spec_verify(int n, int proposal_tokens, int accepted_tokens) {
    double verify = double(proposal_tokens) * double(n) * 2.0 * sizeof(float);
    double compact = double(accepted_tokens) * double(n) * 2.0 * sizeof(float);
    return verify + compact;
}

static void print_mode(const char* name, float ms, int launches,
                       int accepted_tokens, double bytes) {
    std::printf("%-18s: %.3f ms total, %.3f us/accepted-token, launches=%d, approx %.2f GB/s\n",
                name, ms, 1000.0f * ms / float(accepted_tokens), launches,
                bytes / (double(ms) * 1.0e6));
}

}  // namespace

int main(int argc, char** argv) {
    const int n = std::max(1, arg_int(argc, argv, "N", 4096));
    const int windows = std::max(1, arg_int(argc, argv, "windows", 128));
    const int draft = std::max(1, arg_int(argc, argv, "draft", 4));
    const int accept = std::max(1, std::min(draft, arg_int(argc, argv, "accept", 3)));

    const int proposal_tokens = windows * draft;
    const int accepted_tokens = windows * accept;

    std::vector<float> h_x = make_random(size_t(n), 31415, 0.5f);
    std::vector<float> h_ref(size_t(accepted_tokens) * n);
    make_reference(h_x, h_ref, n, windows, draft, accept);

    DeviceBuffer<float> d_x(size_t(n));
    DeviceBuffer<float> d_target(size_t(accepted_tokens) * n);
    DeviceBuffer<float> d_spec(size_t(accepted_tokens) * n);
    DeviceBuffer<float> d_proposals(size_t(proposal_tokens) * n);
    d_x.copy_from_host(h_x.data());

    CUDA_CHECK(cudaProfilerStart());
    float target_ms = run_target_only(d_x, d_target, n, windows, draft, accept);
    float spec_ms = run_spec_verify(d_x, d_proposals, d_spec, n, windows, draft, accept);
    CUDA_CHECK(cudaProfilerStop());

    std::vector<float> h_target(size_t(accepted_tokens) * n);
    std::vector<float> h_spec(size_t(accepted_tokens) * n);
    d_target.copy_to_host(h_target.data());
    d_spec.copy_to_host(h_spec.data());

    report("target_only", allclose(h_target, h_ref, 1e-5f, 1e-5f));
    report("spec_verify", allclose(h_spec, h_ref, 1e-5f, 1e-5f));

    double accept_rate = double(accept) / double(draft);
    int target_launches = accepted_tokens;
    int spec_launches = windows * 2;
    int wasted_verify_tokens = proposal_tokens - accepted_tokens;

    std::printf("spec decode shape N=%d windows=%d draft=%d accept=%d accepted_tokens=%d\n",
                n, windows, draft, accept, accepted_tokens);
    std::printf("accept_rate=%.1f%% proposal_tokens=%d wasted_verify_tokens=%d "
                "launch_reduction=%.2fx\n",
                100.0 * accept_rate, proposal_tokens, wasted_verify_tokens,
                double(target_launches) / double(spec_launches));
    print_mode("target_only", target_ms, target_launches, accepted_tokens,
               bytes_target_only(n, accepted_tokens));
    print_mode("spec_verify", spec_ms, spec_launches, accepted_tokens,
               bytes_spec_verify(n, proposal_tokens, accepted_tokens));
    std::printf("Nsight Systems expectation: target-only has many short launches; "
                "spec verify has fewer launches but extra rejected-token work.\n");
    std::printf("profile with: nsys profile --trace=cuda,nvtx,osrt "
                "--capture-range=cudaProfilerApi --capture-range-end=stop "
                "./spec_decode_profile ...\n");

    return 0;
}
