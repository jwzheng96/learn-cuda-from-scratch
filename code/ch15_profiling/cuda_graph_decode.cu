/*
 * 学习目标: 比较 eager decode kernel chain 与 CUDA Graph replay
 * 参数: --B=8 --H=4096 --steps=128
 * 预期输出: eager/graph state 与 token 等价并打印 us/token-step
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#cuda-graph-decode
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// cuda_graph_decode.cu — profile CUDA Graph replay for decode launch overhead.
//
// 学习目标:
//   1. 理解 decode 阶段多个短 kernel 为什么会被 CPU launch gap 放大
//   2. 对比 eager launch loop 与 CUDA Graph replay 的 timeline 差异
//   3. 建立按 shape 分桶捕获 graph 的工业推理优化思路
//
// 参数:
//   --B=8        batch/request 数
//   --H=1024     hidden size, 必须为偶数
//   --steps=64   decode step 数, 每步包含 4 个小 kernel
//
// 预期输出:
//   [eager_state] PASS ...
//   [graph_state] PASS ...
//   [eager_max] PASS ...
//   [graph_max] PASS ...
//   [eager_token] PASS
//   [graph_token] PASS
//
// 对应 HTML: docs/ch15-profiling/index.html#cuda-graph-decode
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
constexpr float kEps = 1.0e-5f;
constexpr float kNegInf = -3.4028234663852886e38f;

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

__host__ __device__ inline bool better_pair(float a_val, int a_idx,
                                            float b_val, int b_idx) {
    return (a_val > b_val) || (a_val == b_val && a_idx < b_idx);
}

__global__ void rmsnorm_small_kernel(const float* x, const float* gamma, float* y,
                                     int B, int H) {
    extern __shared__ float smem[];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float local = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float v = x[size_t(b) * H + h];
        local += v * v;
    }
    smem[tid] = local;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }

    float scale = rsqrtf(smem[0] / float(H) + kEps);
    for (int h = tid; h < H; h += blockDim.x) {
        y[size_t(b) * H + h] = x[size_t(b) * H + h] * scale * gamma[h];
    }
}

__global__ void rope_pair_kernel(const float* x, const float* cos_tbl,
                                 const float* sin_tbl, float* y, int B, int H) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs_per_row = H / 2;
    int total_pairs = B * pairs_per_row;
    if (pair_idx >= total_pairs) return;
    int b = pair_idx / pairs_per_row;
    int p = pair_idx - b * pairs_per_row;
    int h0 = 2 * p;
    int h1 = h0 + 1;
    float a = x[size_t(b) * H + h0];
    float c = x[size_t(b) * H + h1];
    float cs = cos_tbl[p];
    float sn = sin_tbl[p];
    y[size_t(b) * H + h0] = a * cs - c * sn;
    y[size_t(b) * H + h1] = a * sn + c * cs;
}

__global__ void residual_mix_kernel(const float* rope, float* state, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = tanhf(rope[i]);
    state[i] = 0.97f * state[i] + 0.03f * v;
}

__global__ void argmax_hidden_kernel(const float* state, float* max_values,
                                     int* token_ids, int B, int H) {
    __shared__ float s_values[kBlock];
    __shared__ int s_indices[kBlock];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float best = kNegInf;
    int best_idx = H;

    for (int h = tid; h < H; h += blockDim.x) {
        float x = state[size_t(b) * H + h];
        if (better_pair(x, h, best, best_idx)) {
            best = x;
            best_idx = h;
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
        token_ids[b] = s_indices[0];
    }
}

static void rmsnorm_cpu(const std::vector<float>& x, const std::vector<float>& gamma,
                        std::vector<float>& y, int B, int H) {
    for (int b = 0; b < B; ++b) {
        double ss = 0.0;
        for (int h = 0; h < H; ++h) {
            float v = x[size_t(b) * H + h];
            ss += double(v) * double(v);
        }
        float scale = 1.0f / std::sqrt(float(ss / double(H)) + kEps);
        for (int h = 0; h < H; ++h) {
            y[size_t(b) * H + h] = x[size_t(b) * H + h] * scale * gamma[h];
        }
    }
}

static void rope_pair_cpu(const std::vector<float>& x, const std::vector<float>& cos_tbl,
                          const std::vector<float>& sin_tbl, std::vector<float>& y,
                          int B, int H) {
    int pairs_per_row = H / 2;
    for (int b = 0; b < B; ++b) {
        for (int p = 0; p < pairs_per_row; ++p) {
            int h0 = 2 * p;
            int h1 = h0 + 1;
            float a = x[size_t(b) * H + h0];
            float c = x[size_t(b) * H + h1];
            float cs = cos_tbl[p];
            float sn = sin_tbl[p];
            y[size_t(b) * H + h0] = a * cs - c * sn;
            y[size_t(b) * H + h1] = a * sn + c * cs;
        }
    }
}

static void residual_mix_cpu(const std::vector<float>& rope,
                             std::vector<float>& state) {
    for (size_t i = 0; i < state.size(); ++i) {
        float v = std::tanh(rope[i]);
        state[i] = 0.97f * state[i] + 0.03f * v;
    }
}

static void argmax_hidden_cpu(const std::vector<float>& state,
                              std::vector<float>& max_values,
                              std::vector<int>& token_ids, int B, int H) {
    for (int b = 0; b < B; ++b) {
        float best = kNegInf;
        int best_idx = H;
        for (int h = 0; h < H; ++h) {
            float x = state[size_t(b) * H + h];
            if (better_pair(x, h, best, best_idx)) {
                best = x;
                best_idx = h;
            }
        }
        max_values[b] = best;
        token_ids[b] = best_idx;
    }
}

static void decode_cpu(std::vector<float>& state, const std::vector<float>& gamma,
                       const std::vector<float>& cos_tbl,
                       const std::vector<float>& sin_tbl,
                       std::vector<float>& max_values,
                       std::vector<int>& token_ids,
                       int B, int H, int steps) {
    std::vector<float> norm(size_t(B) * H);
    std::vector<float> rope(size_t(B) * H);
    for (int s = 0; s < steps; ++s) {
        rmsnorm_cpu(state, gamma, norm, B, H);
        rope_pair_cpu(norm, cos_tbl, sin_tbl, rope, B, H);
        residual_mix_cpu(rope, state);
        argmax_hidden_cpu(state, max_values, token_ids, B, H);
    }
}

static void launch_decode_step(const DeviceBuffer<float>& gamma,
                               const DeviceBuffer<float>& cos_tbl,
                               const DeviceBuffer<float>& sin_tbl,
                               DeviceBuffer<float>& state,
                               DeviceBuffer<float>& norm,
                               DeviceBuffer<float>& rope,
                               DeviceBuffer<float>& max_values,
                               DeviceBuffer<int>& token_ids,
                               int B, int H, cudaStream_t stream,
                               bool check_launch = true) {
    int elems = B * H;
    int pair_grid = (B * (H / 2) + kBlock - 1) / kBlock;
    int elem_grid = (elems + kBlock - 1) / kBlock;
    rmsnorm_small_kernel<<<B, kBlock, kBlock * sizeof(float), stream>>>(
        state.ptr, gamma.ptr, norm.ptr, B, H);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
    rope_pair_kernel<<<pair_grid, kBlock, 0, stream>>>(
        norm.ptr, cos_tbl.ptr, sin_tbl.ptr, rope.ptr, B, H);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
    residual_mix_kernel<<<elem_grid, kBlock, 0, stream>>>(rope.ptr, state.ptr, elems);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
    argmax_hidden_kernel<<<B, kBlock, 0, stream>>>(state.ptr, max_values.ptr, token_ids.ptr, B, H);
    KERNEL_CHECK_ASYNC();
    if (check_launch) CUDA_CHECK(cudaPeekAtLastError());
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

}  // namespace

int main(int argc, char** argv) {
    const int B = std::max(1, arg_int(argc, argv, "B", 8));
    int H = std::max(2, arg_int(argc, argv, "H", 1024));
    if (H % 2 != 0) ++H;
    const int steps = std::max(1, arg_int(argc, argv, "steps", 64));
    const int elems = B * H;

    std::vector<float> h_state0 = make_random(size_t(elems), 17, 0.5f);
    std::vector<float> h_gamma(size_t(H), 1.0f);
    std::vector<float> h_cos(size_t(H / 2));
    std::vector<float> h_sin(size_t(H / 2));
    for (int h = 0; h < H; ++h) {
        h_gamma[h] = 0.8f + 0.2f * std::sin(float(h) * 0.013f);
    }
    for (int p = 0; p < H / 2; ++p) {
        float angle = float(p) * 0.001f;
        h_cos[p] = std::cos(angle);
        h_sin[p] = std::sin(angle);
    }

    std::vector<float> h_ref_state = h_state0;
    std::vector<float> h_ref_max(size_t(B));
    std::vector<int> h_ref_token(size_t(B));
    decode_cpu(h_ref_state, h_gamma, h_cos, h_sin, h_ref_max, h_ref_token, B, H, steps);

    DeviceBuffer<float> d_gamma(size_t(H)), d_cos(size_t(H / 2)), d_sin(size_t(H / 2));
    DeviceBuffer<float> d_state_eager(size_t(elems)), d_state_graph(size_t(elems));
    DeviceBuffer<float> d_norm(size_t(elems)), d_rope(size_t(elems));
    DeviceBuffer<float> d_eager_max(size_t(B)), d_graph_max(size_t(B));
    DeviceBuffer<int> d_eager_token(size_t(B)), d_graph_token(size_t(B));

    d_gamma.copy_from_host(h_gamma.data());
    d_cos.copy_from_host(h_cos.data());
    d_sin.copy_from_host(h_sin.data());

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    d_state_eager.copy_from_host(h_state0.data());
    launch_decode_step(d_gamma, d_cos, d_sin, d_state_eager, d_norm, d_rope,
                       d_eager_max, d_eager_token, B, H, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    d_state_eager.copy_from_host(h_state0.data());

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    d_state_graph.copy_from_host(h_state0.data());
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_decode_step(d_gamma, d_cos, d_sin, d_state_graph, d_norm, d_rope,
                       d_graph_max, d_graph_token, B, H, stream, false);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaPeekAtLastError());
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    d_state_graph.copy_from_host(h_state0.data());

    CUDA_CHECK(cudaProfilerStart());

    float eager_ms = 0.0f;
    {
        NvtxRange range("decode/eager_launch_loop");
        GpuTimer timer;
        timer.start(stream);
        for (int s = 0; s < steps; ++s) {
            launch_decode_step(d_gamma, d_cos, d_sin, d_state_eager, d_norm, d_rope,
                               d_eager_max, d_eager_token, B, H, stream);
        }
        timer.stop(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        eager_ms = timer.ms();
    }

    float graph_ms = 0.0f;
    {
        NvtxRange range("decode/cuda_graph_replay_loop");
        GpuTimer timer;
        timer.start(stream);
        for (int s = 0; s < steps; ++s) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        }
        timer.stop(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        graph_ms = timer.ms();
    }

    CUDA_CHECK(cudaProfilerStop());

    std::vector<float> h_eager_state(size_t(elems)), h_graph_state(size_t(elems));
    std::vector<float> h_eager_max(size_t(B)), h_graph_max(size_t(B));
    std::vector<int> h_eager_token(size_t(B)), h_graph_token(size_t(B));
    d_state_eager.copy_to_host(h_eager_state.data());
    d_state_graph.copy_to_host(h_graph_state.data());
    d_eager_max.copy_to_host(h_eager_max.data());
    d_graph_max.copy_to_host(h_graph_max.data());
    d_eager_token.copy_to_host(h_eager_token.data());
    d_graph_token.copy_to_host(h_graph_token.data());

    report("eager_state", allclose(h_eager_state, h_ref_state, 3e-3f, 3e-3f));
    report("graph_state", allclose(h_graph_state, h_ref_state, 3e-3f, 3e-3f));
    report("eager_max", allclose(h_eager_max, h_ref_max, 3e-3f, 3e-3f));
    report("graph_max", allclose(h_graph_max, h_ref_max, 3e-3f, 3e-3f));
    report_ints("eager_token", h_eager_token, h_ref_token);
    report_ints("graph_token", h_graph_token, h_ref_token);

    double eager_us_per_token = double(eager_ms) * 1000.0 / double(steps);
    double graph_us_per_token = double(graph_ms) * 1000.0 / double(steps);
    double speedup = graph_ms > 0.0f ? double(eager_ms) / double(graph_ms) : 0.0;
    std::printf("decode graph shape B=%d H=%d steps=%d, kernels_per_step=4\n", B, H, steps);
    std::printf("eager launch loop : %.3f ms total, %.3f us/token-step, launches=%d\n",
                eager_ms, eager_us_per_token, steps * 4);
    std::printf("CUDA Graph replay : %.3f ms total, %.3f us/token-step, graph_launches=%d, speedup=%.2fx\n",
                graph_ms, graph_us_per_token, steps, speedup);
    std::printf("profile with: nsys profile --capture-range=cudaProfilerApi "
                "--capture-range-end=stop ./cuda_graph_decode ...\n");

    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
