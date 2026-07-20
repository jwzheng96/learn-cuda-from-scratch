/*
 * 学习目标: 观察 KERNEL_CHECK 如何暴露非法 launch configuration
 * 参数: --trigger=invalid-launch
 * 预期输出: 默认模式 PASS；触发模式由 CUDA_CHECK 报错并非零退出
 * 对应 HTML 锚点: docs/ch02-hello/index.html#errors
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// error_handling.cu — demonstrate CUDA_CHECK / KERNEL_CHECK catching bugs.
//
// 学习目标:
//   1. 默认路径展示一条完整且正确的 allocation / launch / copy 流程
//   2. 用 --trigger=invalid-launch 观察非法 block 配置被立即报告
//   3. 每个 runtime API 与 kernel launch 都遵守统一检查契约
//
// 运行: 默认返回 PASS；加 --trigger=invalid-launch 触发非零退出
//
// 对应 HTML: docs/ch02-hello/index.html#errors
// =============================================================================
#include "../common/cuda_utils.h"
#include <cstdio>

__global__ void write_kernel(int* p) {
    p[0] = 42;
}

int main(int argc, char** argv) {
    bool invalid_launch = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--trigger=invalid-launch") == 0) {
            invalid_launch = true;
        }
    }

    DeviceBuffer<int> d(1);
    if (invalid_launch) {
        std::printf("triggering invalid launch (10000 threads/block)\n");
        write_kernel<<<1, 10000>>>(d.ptr);
        KERNEL_CHECK();
        return 1;
    }

    write_kernel<<<1, 1>>>(d.ptr);
    KERNEL_CHECK();
    int value = 0;
    d.copy_to_host(&value);
    if (value != 42) {
        std::fprintf(stderr, "FAIL: expected 42, got %d\n", value);
        return 1;
    }
    std::printf("PASS: valid launch wrote %d\n", value);
    return 0;
}
