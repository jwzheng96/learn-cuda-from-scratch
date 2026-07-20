/*
 * 学习目标: 重排分支数据，使同一 warp 的 predicate 一致
 * 参数: N=1003
 * 预期输出: 完成 TODO 后 interleaved/grouped 均 CPU/GPU allclose PASS
 * 对应 HTML 锚点: docs/ch04-arch/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/cuda_utils.h"
#include "../../common/check.h"

__global__ void branch_transform(const int* flags, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // TODO: out[i] = flags[i] ? 2.0f : -2.0f;
        out[i] = 0.0f;
    }
}

int main() {
    constexpr int N = 1003;
    std::vector<int> flags(N);
    std::vector<float> gpu(N), cpu(N);
    for (int i = 0; i < N; ++i) {
        flags[i] = (i / 32) & 1;
        cpu[i] = flags[i] ? 2.0f : -2.0f;
    }
    DeviceBuffer<int> d_flags(N);
    DeviceBuffer<float> d_out(N);
    d_flags.copy_from_host(flags.data());
    branch_transform<<<(N + 255) / 256, 256>>>(d_flags.ptr, d_out.ptr, N);
    KERNEL_CHECK();
    d_out.copy_to_host(gpu.data());
    CheckResult result = allclose(gpu, cpu);
    report("warp_branch_layout_starter", result);
    return result.pass ? 0 : 1;
}
