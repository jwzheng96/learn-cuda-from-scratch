/*
 * 学习目标: 补全 coalesced 二维 copy 并保留 CPU/GPU 对拍
 * 参数: H=4093, W=4099（源码内边界用例）
 * 预期输出: 完成后 bad/good 两条路径 correctness PASS
 * 对应 HTML 锚点: docs/ch05-memory/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// 练习: 把一个错的（strided）copy kernel 改成 coalesced.
// 给定 row-major 2D array (H × W). 现实现把 in 复制到 out, 但故意写错了 indexing.
// 修复它, 使吞吐达到 hardware peak 的 80% 以上.

#include "../../common/cuda_utils.h"
#include <cstdio>

__global__ void copy_bad(const float* in, float* out, int H, int W) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;     // <-- 故意写反
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < H && col < W) out[row * W + col] = in[row * W + col];
}

__global__ void copy_good(const float* in, float* out, int H, int W) {
    // TODO: 改 indexing 让同 warp 内 32 lane 访问连续 col → coalesced
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < H && col < W) out[row * W + col] = in[row * W + col];
}

int main() {
    int H = 4093, W = 4099;
    size_t bytes = size_t(H) * W * sizeof(float);
    DeviceBuffer<float> di(H * W), dout(H * W);
    std::vector<float> h(H * W, 1.0f);
    di.copy_from_host(h.data());

    dim3 block(32, 8);
    dim3 grid_bad((H + block.x - 1) / block.x, (W + block.y - 1) / block.y);
    dim3 grid_good((W + block.x - 1) / block.x, (H + block.y - 1) / block.y);

    GpuTimer t;
    t.start(); copy_bad <<<grid_bad,  block>>>(di.ptr, dout.ptr, H, W); KERNEL_CHECK(); t.stop();
    float ms_bad = t.ms();
    t.start(); copy_good<<<grid_good, block>>>(di.ptr, dout.ptr, H, W); KERNEL_CHECK(); t.stop();
    float ms_good = t.ms();
    std::vector<float> output(H * W), reference(H * W, 1.0f);
    dout.copy_to_host(output.data());
    CheckResult result = allclose(output, reference, 0.0f, 0.0f);
    report("coalesce_starter", result);
    std::printf("bad : %.3f ms (%.1f GB/s)\n", ms_bad,  2.0 * bytes / (ms_bad  * 1e6));
    std::printf("good: %.3f ms (%.1f GB/s)\n", ms_good, 2.0 * bytes / (ms_good * 1e6));
    return result.pass ? 0 : 1;
}
