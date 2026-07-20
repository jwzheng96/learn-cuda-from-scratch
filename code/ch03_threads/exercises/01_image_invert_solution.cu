/*
 * 学习目标: 使用二维 kernel 完成灰度图反相并验证边界
 * 参数: H=479, W=641（源码内边界用例）
 * 预期输出: image_invert CPU/GPU allclose PASS
 * 对应 HTML 锚点: docs/ch03-threads/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/cuda_utils.h"
#include <vector>
#include <cstdio>

__global__ void invert_kernel(const unsigned char* in, unsigned char* out, int H, int W) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < H && col < W) {
        int i = row * W + col;
        out[i] = 255 - in[i];
    }
}

int main() {
    int H = 479, W = 641;
    std::vector<unsigned char> hin(H * W), hout(H * W), href(H * W);
    for (int i = 0; i < H * W; ++i) hin[i] = (unsigned char)(i & 0xff);
    for (int i = 0; i < H * W; ++i) href[i] = 255 - hin[i];

    unsigned char *din, *dout;
    CUDA_CHECK(cudaMalloc(&din,  H * W));
    CUDA_CHECK(cudaMalloc(&dout, H * W));
    CUDA_CHECK(cudaMemcpy(din, hin.data(), H * W, cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((W + 15) / 16, (H + 15) / 16);
    invert_kernel<<<grid, block>>>(din, dout, H, W);
    KERNEL_CHECK();

    CUDA_CHECK(cudaMemcpy(hout.data(), dout, H * W, cudaMemcpyDeviceToHost));
    bool pass = hout == href;
    std::printf("[image_invert] %s\n", pass ? "PASS" : "FAIL");
    CUDA_CHECK(cudaFree(din));
    CUDA_CHECK(cudaFree(dout));
    return 0;
}
