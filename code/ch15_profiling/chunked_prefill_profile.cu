/*
 * 学习目标: 对比 monolithic、chunked 与 priority-stream prefill/decode
 * 参数: --prefillMB=32 --chunks=4
 * 预期输出: 三种调度路径输出等价并打印 timeline 指标
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#chunked-prefill-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// chunked_prefill_profile.cu — profile prefill/decode scheduling interference.
//
// 学习目标:
//   1. 观察长 prefill kernel 如何挡住短 decode token step，放大 TPOT/p99
//   2. 对比 monolithic prefill、chunked prefill interleave 与 stream priority
//   3. 建立 chunked prefill、decode-priority scheduling、TTFT/TPOT 分桶分析习惯
//
// 参数:
//   --prefillMB=32          prefill 模拟 buffer 大小 (MiB)
//   --chunks=8              chunked prefill 切分数
//   --decodeN=65536         decode 状态元素数量
//   --decode_steps=32       decode step 数
//   --prefill_compute=64    prefill 每元素 FMA 次数
//   --decode_compute=16     decode 每元素 FMA 次数
//
// 预期输出:
//   [monolithic_prefill] PASS ...
//   [monolithic_decode] PASS ...
//   [chunked_prefill] PASS ...
//   [chunked_decode] PASS ...
//   [priority_prefill] PASS ...
//   [priority_decode] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#chunked-prefill-profile
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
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
constexpr int kVocab = 50257;
constexpr float kPrefillAlpha = 1.000001f;
constexpr float kPrefillBeta = 1.0e-6f;
constexpr float kDecodeAlpha = 0.999997f;
constexpr float kDecodeBeta = 2.0e-6f;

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

struct Affine {
    float scale = 1.0f;
    float bias = 0.0f;
};

struct Timing {
    double first_decode_ms = 0.0;
    double total_ms = 0.0;
};

__host__ __device__ inline int token_for_step(int step) {
    unsigned x = unsigned(step) * 1664525u + 1013904223u;
    return int(x % unsigned(kVocab));
}

__global__ void prefill_work_kernel(const float* in, float* out,
                                    int n, int compute_iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = in[i];
    for (int it = 0; it < compute_iters; ++it) {
        v = fmaf(v, kPrefillAlpha, kPrefillBeta);
    }
    out[i] = v;
}

__global__ void decode_step_kernel(float* state, int* tokens,
                                   int n, int step, int compute_iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = state[i];
        for (int it = 0; it < compute_iters; ++it) {
            v = fmaf(v, kDecodeAlpha, kDecodeBeta);
        }
        state[i] = v;
    }
    if (i == 0) {
        tokens[step] = token_for_step(step);
    }
}

static double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static float prefill_input_value(size_t i) {
    int centered = int(i & 2047u) - 1024;
    return float(centered) * 1.0e-4f;
}

static Affine make_affine(float alpha, float beta, int iters) {
    Affine a;
    for (int i = 0; i < iters; ++i) {
        a.bias = std::fma(a.bias, alpha, beta);
        a.scale *= alpha;
    }
    return a;
}

static void fill_prefill_input(std::vector<float>& x) {
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = prefill_input_value(i);
    }
}

static CheckResult allclose_prefill(const std::vector<float>& got,
                                    int compute_iters,
                                    float atol, float rtol) {
    CheckResult r;
    Affine a = make_affine(kPrefillAlpha, kPrefillBeta, compute_iters);
    double acc = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        float ref = std::fma(prefill_input_value(i), a.scale, a.bias);
        float da = std::fabs(got[i] - ref);
        float dr = da / (std::fabs(ref) + 1.0e-9f);
        if (da > r.max_abs) {
            r.max_abs = da;
            r.bad_idx = i;
        }
        if (dr > r.max_rel) r.max_rel = dr;
        if (da > atol && dr > rtol) r.pass = false;
        acc += double(da) * double(da);
    }
    r.l2_err = std::sqrt(float(acc / std::max<size_t>(got.size(), 1)));
    return r;
}

static CheckResult allclose_decode(const std::vector<float>& got,
                                   const std::vector<float>& initial,
                                   int steps, int compute_iters,
                                   float atol, float rtol) {
    CheckResult r;
    Affine a = make_affine(kDecodeAlpha, kDecodeBeta, steps * compute_iters);
    double acc = 0.0;
    size_t n = std::min(got.size(), initial.size());
    for (size_t i = 0; i < n; ++i) {
        float ref = std::fma(initial[i], a.scale, a.bias);
        float da = std::fabs(got[i] - ref);
        float dr = da / (std::fabs(ref) + 1.0e-9f);
        if (da > r.max_abs) {
            r.max_abs = da;
            r.bad_idx = i;
        }
        if (dr > r.max_rel) r.max_rel = dr;
        if (da > atol && dr > rtol) r.pass = false;
        acc += double(da) * double(da);
    }
    r.l2_err = std::sqrt(float(acc / std::max<size_t>(n, 1)));
    return r;
}

static bool same_tokens(const std::vector<int>& got, int steps, size_t* bad_idx) {
    for (int i = 0; i < steps; ++i) {
        if (got[size_t(i)] != token_for_step(i)) {
            *bad_idx = size_t(i);
            return false;
        }
    }
    return true;
}

static void report_tokens(const char* name, const std::vector<int>& got, int steps) {
    size_t bad = 0;
    bool pass = same_tokens(got, steps, &bad);
    std::printf("[%s] %s", name, pass ? "PASS" : "FAIL");
    if (!pass) {
        std::printf(" first_bad=%zu got=%d ref=%d",
                    bad, got[bad], token_for_step(int(bad)));
    }
    std::printf("\n");
}

static void launch_prefill_chunk(const float* in, float* out, size_t offset,
                                 size_t count, int compute_iters,
                                 cudaStream_t stream) {
    if (count == 0) return;
    int n = int(count);
    int grid = (n + kBlock - 1) / kBlock;
    prefill_work_kernel<<<grid, kBlock, 0, stream>>>(
        in + offset, out + offset, n, compute_iters);
    KERNEL_CHECK_ASYNC();
    CUDA_CHECK(cudaPeekAtLastError());
}

static void launch_decode_step(float* state, int* tokens, int decode_n,
                               int step, int compute_iters, cudaStream_t stream) {
    int grid = (decode_n + kBlock - 1) / kBlock;
    decode_step_kernel<<<grid, kBlock, 0, stream>>>(
        state, tokens, decode_n, step, compute_iters);
    KERNEL_CHECK_ASYNC();
    CUDA_CHECK(cudaPeekAtLastError());
}

static void reset_buffers(DeviceBuffer<float>& d_decode,
                          DeviceBuffer<int>& d_tokens,
                          const std::vector<float>& h_decode_init,
                          cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(d_decode.ptr, h_decode_init.data(),
                               d_decode.bytes(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(d_tokens.ptr, 0, d_tokens.bytes(), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

static Timing run_monolithic(const DeviceBuffer<float>& d_prefill_in,
                             DeviceBuffer<float>& d_prefill_out,
                             DeviceBuffer<float>& d_decode,
                             DeviceBuffer<int>& d_tokens,
                             size_t prefill_elems,
                             int decode_n,
                             int decode_steps,
                             int prefill_compute,
                             int decode_compute,
                             cudaStream_t stream) {
    NvtxRange range("prefill_decode/monolithic_prefill_then_decode");
    cudaEvent_t start, first_decode, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&first_decode));
    CUDA_CHECK(cudaEventCreate(&end));

    CUDA_CHECK(cudaEventRecord(start, stream));
    launch_prefill_chunk(d_prefill_in.ptr, d_prefill_out.ptr, 0,
                         prefill_elems, prefill_compute, stream);
    launch_decode_step(d_decode.ptr, d_tokens.ptr, decode_n, 0,
                       decode_compute, stream);
    CUDA_CHECK(cudaEventRecord(first_decode, stream));
    for (int s = 1; s < decode_steps; ++s) {
        launch_decode_step(d_decode.ptr, d_tokens.ptr, decode_n, s,
                           decode_compute, stream);
    }
    CUDA_CHECK(cudaEventRecord(end, stream));
    CUDA_CHECK(cudaEventSynchronize(end));

    float first_ms = 0.0f;
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&first_ms, start, first_decode));
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, end));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(first_decode));
    CUDA_CHECK(cudaEventDestroy(end));
    return {double(first_ms), double(total_ms)};
}

static Timing run_chunked(const DeviceBuffer<float>& d_prefill_in,
                          DeviceBuffer<float>& d_prefill_out,
                          DeviceBuffer<float>& d_decode,
                          DeviceBuffer<int>& d_tokens,
                          size_t prefill_elems,
                          int chunks,
                          int decode_n,
                          int decode_steps,
                          int prefill_compute,
                          int decode_compute,
                          cudaStream_t stream) {
    NvtxRange range("prefill_decode/chunked_prefill_interleave_decode");
    cudaEvent_t start, first_decode, end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&first_decode));
    CUDA_CHECK(cudaEventCreate(&end));

    int step = 0;
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int c = 0; c < chunks; ++c) {
        size_t offset = prefill_elems * size_t(c) / size_t(chunks);
        size_t next = prefill_elems * size_t(c + 1) / size_t(chunks);
        launch_prefill_chunk(d_prefill_in.ptr, d_prefill_out.ptr, offset,
                             next - offset, prefill_compute, stream);

        int target_step = int((int64_t(c + 1) * decode_steps + chunks - 1) / chunks);
        while (step < target_step && step < decode_steps) {
            launch_decode_step(d_decode.ptr, d_tokens.ptr, decode_n, step,
                               decode_compute, stream);
            if (step == 0) {
                CUDA_CHECK(cudaEventRecord(first_decode, stream));
            }
            ++step;
        }
    }
    while (step < decode_steps) {
        launch_decode_step(d_decode.ptr, d_tokens.ptr, decode_n, step,
                           decode_compute, stream);
        if (step == 0) {
            CUDA_CHECK(cudaEventRecord(first_decode, stream));
        }
        ++step;
    }
    CUDA_CHECK(cudaEventRecord(end, stream));
    CUDA_CHECK(cudaEventSynchronize(end));

    float first_ms = 0.0f;
    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&first_ms, start, first_decode));
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, end));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(first_decode));
    CUDA_CHECK(cudaEventDestroy(end));
    return {double(first_ms), double(total_ms)};
}

static Timing run_priority(const DeviceBuffer<float>& d_prefill_in,
                           DeviceBuffer<float>& d_prefill_out,
                           DeviceBuffer<float>& d_decode,
                           DeviceBuffer<int>& d_tokens,
                           size_t prefill_elems,
                           int chunks,
                           int decode_n,
                           int decode_steps,
                           int prefill_compute,
                           int decode_compute,
                           cudaStream_t prefill_stream,
                           cudaStream_t decode_stream) {
    NvtxRange range("prefill_decode/low_priority_prefill_high_priority_decode");
    cudaEvent_t first_decode;
    CUDA_CHECK(cudaEventCreate(&first_decode));

    int step = 0;
    auto t0 = Clock::now();
    for (int c = 0; c < chunks; ++c) {
        size_t offset = prefill_elems * size_t(c) / size_t(chunks);
        size_t next = prefill_elems * size_t(c + 1) / size_t(chunks);
        launch_prefill_chunk(d_prefill_in.ptr, d_prefill_out.ptr, offset,
                             next - offset, prefill_compute, prefill_stream);

        int target_step = int((int64_t(c + 1) * decode_steps + chunks - 1) / chunks);
        while (step < target_step && step < decode_steps) {
            launch_decode_step(d_decode.ptr, d_tokens.ptr, decode_n, step,
                               decode_compute, decode_stream);
            if (step == 0) {
                CUDA_CHECK(cudaEventRecord(first_decode, decode_stream));
            }
            ++step;
        }
    }
    while (step < decode_steps) {
        launch_decode_step(d_decode.ptr, d_tokens.ptr, decode_n, step,
                           decode_compute, decode_stream);
        if (step == 0) {
            CUDA_CHECK(cudaEventRecord(first_decode, decode_stream));
        }
        ++step;
    }

    CUDA_CHECK(cudaEventSynchronize(first_decode));
    double first_ms = elapsed_ms(t0, Clock::now());
    CUDA_CHECK(cudaStreamSynchronize(prefill_stream));
    CUDA_CHECK(cudaStreamSynchronize(decode_stream));
    double total_ms = elapsed_ms(t0, Clock::now());
    CUDA_CHECK(cudaEventDestroy(first_decode));
    return {first_ms, total_ms};
}

static void copy_and_report(const char* prefix,
                            const DeviceBuffer<float>& d_prefill_out,
                            const DeviceBuffer<float>& d_decode,
                            const DeviceBuffer<int>& d_tokens,
                            std::vector<float>& h_prefill_out,
                            std::vector<float>& h_decode_out,
                            std::vector<int>& h_tokens,
                            const std::vector<float>& h_decode_init,
                            int prefill_compute,
                            int decode_steps,
                            int decode_compute) {
    d_prefill_out.copy_to_host(h_prefill_out.data());
    d_decode.copy_to_host(h_decode_out.data());
    d_tokens.copy_to_host(h_tokens.data());
    report(std::string(prefix) + "_prefill",
           allclose_prefill(h_prefill_out, prefill_compute, 2e-4f, 2e-4f));
    report(std::string(prefix) + "_decode",
           allclose_decode(h_decode_out, h_decode_init, decode_steps,
                           decode_compute, 2e-4f, 2e-4f));
    std::string token_name = std::string(prefix) + "_tokens";
    report_tokens(token_name.c_str(), h_tokens, decode_steps);
}

static void print_timing(const char* name, const Timing& t, int decode_steps) {
    std::printf("%-18s: first_decode %.3f ms, total %.3f ms, %.3f ms/decode-step\n",
                name, t.first_decode_ms, t.total_ms,
                t.total_ms / double(decode_steps));
}

}  // namespace

int main(int argc, char** argv) {
    const int prefill_mb = std::max(1, arg_int(argc, argv, "prefillMB", 32));
    const int chunks = std::max(1, arg_int(argc, argv, "chunks", 8));
    const int decode_n = std::max(1, arg_int(argc, argv, "decodeN", 1 << 16));
    const int decode_steps = std::max(1, arg_int(argc, argv, "decode_steps", 32));
    const int prefill_compute = std::max(1, arg_int(argc, argv, "prefill_compute", 64));
    const int decode_compute = std::max(1, arg_int(argc, argv, "decode_compute", 16));
    const size_t prefill_elems =
        std::min<size_t>(size_t(prefill_mb) * 1024u * 1024u / sizeof(float),
                         size_t(1) << 30);

    std::vector<float> h_prefill_in(prefill_elems);
    std::vector<float> h_prefill_out(prefill_elems, 0.0f);
    std::vector<float> h_decode_init(size_t(decode_n));
    std::vector<float> h_decode_out(size_t(decode_n), 0.0f);
    std::vector<int> h_tokens(size_t(decode_steps), 0);
    fill_prefill_input(h_prefill_in);
    fill_random(h_decode_init, 9127, 0.25f);

    DeviceBuffer<float> d_prefill_in(prefill_elems);
    DeviceBuffer<float> d_prefill_out(prefill_elems);
    DeviceBuffer<float> d_decode(size_t(decode_n));
    DeviceBuffer<int> d_tokens(size_t(decode_steps));
    d_prefill_in.copy_from_host(h_prefill_in.data());

    cudaStream_t main_stream;
    CUDA_CHECK(cudaStreamCreate(&main_stream));

    int least_priority = 0;
    int greatest_priority = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority));
    cudaStream_t low_priority_stream;
    cudaStream_t high_priority_stream;
    CUDA_CHECK(cudaStreamCreateWithPriority(&low_priority_stream,
                                            cudaStreamNonBlocking,
                                            least_priority));
    CUDA_CHECK(cudaStreamCreateWithPriority(&high_priority_stream,
                                            cudaStreamNonBlocking,
                                            greatest_priority));

    CUDA_CHECK(cudaProfilerStart());

    reset_buffers(d_decode, d_tokens, h_decode_init, main_stream);
    Timing monolithic = run_monolithic(d_prefill_in, d_prefill_out, d_decode,
                                       d_tokens, prefill_elems, decode_n,
                                       decode_steps, prefill_compute,
                                       decode_compute, main_stream);
    copy_and_report("monolithic", d_prefill_out, d_decode, d_tokens,
                    h_prefill_out, h_decode_out, h_tokens, h_decode_init,
                    prefill_compute, decode_steps, decode_compute);

    reset_buffers(d_decode, d_tokens, h_decode_init, main_stream);
    Timing chunked = run_chunked(d_prefill_in, d_prefill_out, d_decode,
                                 d_tokens, prefill_elems, chunks, decode_n,
                                 decode_steps, prefill_compute, decode_compute,
                                 main_stream);
    copy_and_report("chunked", d_prefill_out, d_decode, d_tokens,
                    h_prefill_out, h_decode_out, h_tokens, h_decode_init,
                    prefill_compute, decode_steps, decode_compute);

    reset_buffers(d_decode, d_tokens, h_decode_init, high_priority_stream);
    Timing priority = run_priority(d_prefill_in, d_prefill_out, d_decode,
                                   d_tokens, prefill_elems, chunks, decode_n,
                                   decode_steps, prefill_compute,
                                   decode_compute, low_priority_stream,
                                   high_priority_stream);
    copy_and_report("priority", d_prefill_out, d_decode, d_tokens,
                    h_prefill_out, h_decode_out, h_tokens, h_decode_init,
                    prefill_compute, decode_steps, decode_compute);

    CUDA_CHECK(cudaProfilerStop());

    std::printf("chunked prefill shape prefillMB=%d chunks=%d decodeN=%d "
                "decode_steps=%d prefill_compute=%d decode_compute=%d "
                "stream_priority_range=[%d,%d]\n",
                prefill_mb, chunks, decode_n, decode_steps, prefill_compute,
                decode_compute, least_priority, greatest_priority);
    print_timing("monolithic", monolithic, decode_steps);
    print_timing("chunked", chunked, decode_steps);
    print_timing("priority", priority, decode_steps);
    std::printf("Nsight Systems expectation: monolithic prefill delays first decode; "
                "chunked prefill creates scheduler slots for decode; priority stream "
                "helps only at kernel boundaries and does not preempt a long running CTA.\n");
    std::printf("profile with: nsys profile --trace=cuda,nvtx,osrt "
                "--capture-range=cudaProfilerApi --capture-range-end=stop "
                "./chunked_prefill_profile ...\n");

    CUDA_CHECK(cudaStreamDestroy(main_stream));
    CUDA_CHECK(cudaStreamDestroy(low_priority_stream));
    CUDA_CHECK(cudaStreamDestroy(high_priority_stream));
    return 0;
}
