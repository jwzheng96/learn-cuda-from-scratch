/*
 * 学习目标: 使用 pinned memory 与多 stream 重叠 H2D/kernel/D2H
 * 参数: N=4012, chunks=4（每个 chunk 为 1003 个元素）
 * 预期输出: single/multi-stream 结果与 CPU reference 一致
 * 对应 HTML 锚点: docs/ch08-async/index.html#streams
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// multi_stream.cu — overlap H2D, kernel, D2H using N streams + pinned mem.
//
// 学习目标:
//   1. 同一份工作切成 nStreams 个 chunk, 分到 nStreams 个 stream
//   2. 用 cudaMemcpyAsync + pinned host memory 实现真正异步
//   3. 看到 wall time 显著缩短（接近 1/3, 因为 H2D/计算/D2H 三阶段重叠）
//
// 对应 HTML: docs/ch08-async/index.html#streams
// =============================================================================
#include "../common/cuda_utils.h"
#include "../common/check.h"
#include <cstdio>

__global__ void heavy_kernel(float* x, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    for (int it = 0; it < iters; ++it) v = v * 1.000001f + 1e-7f;
    x[i] = v;
}

int main() {
    const int N = 4 * 1003;           // each chunk has a partial final block
    const int chunks = 4;
    const int chunk = N / chunks;
    size_t bytes = N * sizeof(float);

    // pinned host buffer (required for async memcpy)
    float* hbuf;
    CUDA_CHECK(cudaMallocHost(&hbuf, bytes));
    for (int i = 0; i < N; ++i) hbuf[i] = float(i);
    std::vector<float> input(hbuf, hbuf + N), reference(input), serial_output(N);

    float* dbuf; CUDA_CHECK(cudaMalloc(&dbuf, bytes));

    cudaStream_t streams[chunks];
    for (int i = 0; i < chunks; ++i) CUDA_CHECK(cudaStreamCreate(&streams[i]));

    int block = 256, grid = (chunk + block - 1) / block;
    int iters = 1000;
    for (float& value : reference) {
        for (int it = 0; it < iters; ++it) value = value * 1.000001f + 1e-7f;
    }
    GpuTimer t;

    // --- baseline: single default stream, fully serialized ---
    t.start();
    CUDA_CHECK(cudaMemcpy(dbuf, hbuf, bytes, cudaMemcpyHostToDevice));
    heavy_kernel<<<grid * chunks, block>>>(dbuf, N, iters);
    KERNEL_CHECK();
    CUDA_CHECK(cudaMemcpy(hbuf, dbuf, bytes, cudaMemcpyDeviceToHost));
    t.stop();
    float ms_serial = t.ms();
    std::copy(hbuf, hbuf + N, serial_output.begin());
    report("single_stream", allclose(serial_output, reference));

    // --- overlapped: each chunk goes through its own stream ---
    std::copy(input.begin(), input.end(), hbuf);
    t.start();
    for (int s = 0; s < chunks; ++s) {
        int off = s * chunk;
        CUDA_CHECK(cudaMemcpyAsync(dbuf + off, hbuf + off, chunk * sizeof(float),
                                   cudaMemcpyHostToDevice, streams[s]));
        heavy_kernel<<<grid, block, 0, streams[s]>>>(dbuf + off, chunk, iters);
        KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaMemcpyAsync(hbuf + off, dbuf + off, chunk * sizeof(float),
                                   cudaMemcpyDeviceToHost, streams[s]));
    }
    for (int s = 0; s < chunks; ++s) CUDA_CHECK(cudaStreamSynchronize(streams[s]));
    t.stop();
    float ms_async = t.ms();
    report("multi_stream", allclose(hbuf, reference.data(), N));

    std::printf("serial    : %.3f ms\n", ms_serial);
    std::printf("%d streams: %.3f ms  (%.2fx)\n", chunks, ms_async, ms_serial / ms_async);

    for (int i = 0; i < chunks; ++i) CUDA_CHECK(cudaStreamDestroy(streams[i]));
    CUDA_CHECK(cudaFree(dbuf));
    CUDA_CHECK(cudaFreeHost(hbuf));
    return 0;
}
