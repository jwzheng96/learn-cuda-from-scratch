/*
 * 学习目标: 比较逐 step sync、blocking readback 与 batched async
 * 参数: --N=262144 --steps=128
 * 预期输出: 三条 state 路径等价并打印 CUDA API gap
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#sync-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// sync_profile.cu — profile CPU/GPU synchronization in decode loops.
//
// 学习目标:
//   1. 在 Nsight Systems 中识别 cudaDeviceSynchronize 与阻塞 D2H token 回读
//   2. 对比每 step 同步、每 step 阻塞回读、batched async 回读三种 decode loop
//   3. 建立 device-side sampling / pinned host buffer / batched readback 的优化动机
//
// 参数:
//   --N=262144     模拟 hidden/logits buffer 元素数量
//   --steps=128    decode step 数
//
// 预期输出:
//   [sync_each_step_state] PASS ...
//   [blocking_readback_state] PASS ...
//   [batched_async_state] PASS ...
//   [*_tokens] PASS
//
// 对应 HTML: docs/ch15-profiling/index.html#sync-profile
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <chrono>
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
constexpr float kDecay = 0.9999f;
constexpr int kVocab = 50257;

using Clock = std::chrono::steady_clock;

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

__host__ __device__ inline int token_for_step(int step) {
    uint32_t x = uint32_t(step) * 1103515245u + 12345u;
    return int(x % uint32_t(kVocab));
}

__global__ void decode_step_kernel(float* state, int* tokens, int n, int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float bias = 1.0e-4f * float((step & 7) + 1);
    if (i < n) {
        state[i] = fmaf(state[i], kDecay, bias);
    }
    if (i == 0) {
        tokens[step] = token_for_step(step);
    }
}

static double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static void make_reference(const std::vector<float>& initial,
                           std::vector<float>& final_state,
                           std::vector<int>& tokens,
                           int steps) {
    float scale = 1.0f;
    float offset = 0.0f;
    for (int s = 0; s < steps; ++s) {
        float bias = 1.0e-4f * float((s & 7) + 1);
        scale *= kDecay;
        offset = std::fma(offset, kDecay, bias);
        tokens[s] = token_for_step(s);
    }
    for (size_t i = 0; i < initial.size(); ++i) {
        final_state[i] = std::fma(initial[i], scale, offset);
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

static void print_mode(const char* name, double ms, int steps) {
    std::printf("%-24s: %.3f ms total, %.3f ms/token-step\n",
                name, ms, ms / double(steps));
}

}  // namespace

int main(int argc, char** argv) {
    const int n = std::max(1, arg_int(argc, argv, "N", 1 << 18));
    const int steps = std::max(1, arg_int(argc, argv, "steps", 128));
    const int grid = (n + kBlock - 1) / kBlock;

    std::vector<float> h_initial = make_random(size_t(n), 4242, 0.5f);
    std::vector<float> h_ref_state(size_t(n));
    std::vector<int> h_ref_tokens(size_t(steps));
    make_reference(h_initial, h_ref_state, h_ref_tokens, steps);

    DeviceBuffer<float> d_state(size_t(n));
    DeviceBuffer<int> d_tokens(size_t(steps));
    std::vector<float> h_state(size_t(n));
    std::vector<int> h_tokens(size_t(steps), 0);

    CUDA_CHECK(cudaProfilerStart());

    double sync_ms = 0.0;
    {
        NvtxRange range("sync/cudaDeviceSynchronize_each_step");
        d_state.copy_from_host(h_initial.data());
        CUDA_CHECK(cudaMemset(d_tokens.ptr, 0, d_tokens.bytes()));
        auto t0 = Clock::now();
        for (int s = 0; s < steps; ++s) {
            decode_step_kernel<<<grid, kBlock>>>(d_state.ptr, d_tokens.ptr, n, s);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        auto t1 = Clock::now();
        sync_ms = elapsed_ms(t0, t1);
    }
    d_state.copy_to_host(h_state.data());
    d_tokens.copy_to_host(h_tokens.data());
    report("sync_each_step_state", allclose(h_state, h_ref_state, 2e-4f, 2e-4f));
    report_ints("sync_each_step_tokens", h_tokens, h_ref_tokens);

    double blocking_ms = 0.0;
    {
        NvtxRange range("sync/blocking_token_readback_each_step");
        d_state.copy_from_host(h_initial.data());
        CUDA_CHECK(cudaMemset(d_tokens.ptr, 0, d_tokens.bytes()));
        std::fill(h_tokens.begin(), h_tokens.end(), 0);
        auto t0 = Clock::now();
        for (int s = 0; s < steps; ++s) {
            decode_step_kernel<<<grid, kBlock>>>(d_state.ptr, d_tokens.ptr, n, s);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
            CUDA_CHECK(cudaMemcpy(&h_tokens[s], d_tokens.ptr + s, sizeof(int),
                                  cudaMemcpyDeviceToHost));
        }
        auto t1 = Clock::now();
        blocking_ms = elapsed_ms(t0, t1);
    }
    d_state.copy_to_host(h_state.data());
    report("blocking_readback_state", allclose(h_state, h_ref_state, 2e-4f, 2e-4f));
    report_ints("blocking_readback_tokens", h_tokens, h_ref_tokens);

    double batched_ms = 0.0;
    int* pinned_tokens = nullptr;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&pinned_tokens),
                             size_t(steps) * sizeof(int), cudaHostAllocDefault));
    {
        NvtxRange range("sync/batched_async_token_readback");
        d_state.copy_from_host(h_initial.data());
        CUDA_CHECK(cudaMemset(d_tokens.ptr, 0, d_tokens.bytes()));
        auto t0 = Clock::now();
        for (int s = 0; s < steps; ++s) {
            decode_step_kernel<<<grid, kBlock, 0, stream>>>(d_state.ptr, d_tokens.ptr, n, s);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        CUDA_CHECK(cudaMemcpyAsync(pinned_tokens, d_tokens.ptr,
                                   size_t(steps) * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto t1 = Clock::now();
        batched_ms = elapsed_ms(t0, t1);
    }
    d_state.copy_to_host(h_state.data());
    for (int s = 0; s < steps; ++s) h_tokens[s] = pinned_tokens[s];
    report("batched_async_state", allclose(h_state, h_ref_state, 2e-4f, 2e-4f));
    report_ints("batched_async_tokens", h_tokens, h_ref_tokens);

    CUDA_CHECK(cudaProfilerStop());

    std::printf("sync profile shape N=%d steps=%d launches_per_mode=%d\n", n, steps, steps);
    print_mode("device_sync_each_step", sync_ms, steps);
    print_mode("blocking_token_readback", blocking_ms, steps);
    print_mode("batched_async_readback", batched_ms, steps);
    std::printf("Nsight Systems expectation: blocking modes show CUDA API gaps; "
                "batched async should keep kernels queued and move D2H copy to one stream tail.\n");
    std::printf("profile with: nsys profile --trace=cuda,nvtx,osrt "
                "--capture-range=cudaProfilerApi --capture-range-end=stop "
                "./sync_profile ...\n");

    CUDA_CHECK(cudaFreeHost(pinned_tokens));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
