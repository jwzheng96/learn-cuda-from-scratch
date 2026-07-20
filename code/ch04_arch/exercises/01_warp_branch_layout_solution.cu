/*
 * 学习目标: 重排分支数据，使同一 warp 的 predicate 一致
 * 参数: N=1003
 * 预期输出: interleaved/grouped 均 CPU/GPU allclose PASS 并打印耗时
 * 对应 HTML 锚点: docs/ch04-arch/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/cuda_utils.h"
#include "../../common/check.h"

__global__ void branch_transform(const int* flags, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = 1.0f;
    if (flags[i]) {
        for (int k = 0; k < 32; ++k) x = x * 1.00001f + 0.001f;
    } else {
        for (int k = 0; k < 32; ++k) x = x * 0.99999f - 0.001f;
    }
    out[i] = x;
}

static bool run_case(const char* name, bool grouped) {
    constexpr int N = 1003;
    std::vector<int> flags(N);
    std::vector<float> gpu(N), cpu(N);
    for (int i = 0; i < N; ++i) {
        flags[i] = grouped ? ((i / 32) & 1) : (i & 1);
        float x = 1.0f;
        if (flags[i]) {
            for (int k = 0; k < 32; ++k) x = x * 1.00001f + 0.001f;
        } else {
            for (int k = 0; k < 32; ++k) x = x * 0.99999f - 0.001f;
        }
        cpu[i] = x;
    }
    DeviceBuffer<int> d_flags(N);
    DeviceBuffer<float> d_out(N);
    d_flags.copy_from_host(flags.data());
    GpuTimer timer;
    timer.start();
    branch_transform<<<(N + 255) / 256, 256>>>(d_flags.ptr, d_out.ptr, N);
    KERNEL_CHECK();
    timer.stop();
    d_out.copy_to_host(gpu.data());
    CheckResult result = allclose(gpu, cpu, 1e-5f, 1e-5f);
    report(name, result);
    std::printf("%s: %.3f ms\n", name, timer.ms());
    return result.pass;
}

int main() {
    bool interleaved = run_case("interleaved", false);
    bool grouped = run_case("warp_grouped", true);
    return interleaved && grouped ? 0 : 1;
}
