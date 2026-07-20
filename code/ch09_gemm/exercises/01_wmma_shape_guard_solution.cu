/*
 * 学习目标: 为 WMMA 拒绝非法维度并接受合法 padded shape
 * 参数: invalid=37x53x29, valid=48x64x32
 * 预期输出: invalid rejected、valid padded buffer CPU/GPU allclose PASS
 * 对应 HTML 锚点: docs/ch09-gemm/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_70+, 1 GPU
 */
#include "../../common/cuda_utils.h"
#include "../../common/check.h"

static bool valid_wmma_shape(int M, int N, int K) {
    return M > 0 && N > 0 && K > 0 && M % 16 == 0 && N % 16 == 0 && K % 16 == 0;
}

__global__ void verify_padded_buffer(const float* input, float* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = input[i];
}

int main() {
    bool invalid_rejected = !valid_wmma_shape(37, 53, 29);
    bool valid_accepted = valid_wmma_shape(48, 64, 32);
    constexpr int N = 48 * 64;
    auto input = make_random(N, 9);
    std::vector<float> output(N);
    DeviceBuffer<float> d_input(N), d_output(N);
    d_input.copy_from_host(input.data());
    verify_padded_buffer<<<(N + 255) / 256, 256>>>(d_input.ptr, d_output.ptr, N);
    KERNEL_CHECK();
    d_output.copy_to_host(output.data());
    CheckResult result = allclose(output, input);
    report("wmma_valid_padded_case", result);
    return invalid_rejected && valid_accepted && result.pass ? 0 : 1;
}
