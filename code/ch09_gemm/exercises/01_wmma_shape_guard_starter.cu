/*
 * 学习目标: 为 WMMA 拒绝非法维度并接受合法 padded shape
 * 参数: invalid=37x53x29, valid=48x64x32
 * 预期输出: 完成 TODO 后 invalid rejected、valid accepted
 * 对应 HTML 锚点: docs/ch09-gemm/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_70+, 1 GPU
 */
#include "../../common/cuda_utils.h"
#include <cstdio>

static bool valid_wmma_shape(int M, int N, int K) {
    // TODO: WMMA 16x16x16 requires every dimension to be a multiple of 16.
    (void)M; (void)N; (void)K;
    return false;
}

int main() {
    bool invalid_rejected = !valid_wmma_shape(37, 53, 29);
    bool valid_accepted = valid_wmma_shape(48, 64, 32);
    bool pass = invalid_rejected && valid_accepted;
    std::printf("[wmma_shape_guard_starter] %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
