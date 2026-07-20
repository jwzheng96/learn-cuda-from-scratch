/*
 * 学习目标: 用两个 stream 重叠 H2D、kernel 与 D2H
 * 参数: N=2006, streams=2
 * 预期输出: 完成 TODO 后 overlapped 与 serial CPU reference allclose PASS
 * 对应 HTML 锚点: docs/ch08-async/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/cuda_utils.h"
#include "../../common/check.h"

__global__ void scale(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // TODO: x[i] *= 2.0f;
        x[i] = x[i];
    }
}

int main() {
    constexpr int N = 2006;
    constexpr int STREAMS = 2;
    constexpr int CHUNK = N / STREAMS;
    size_t bytes = N * sizeof(float);
    float *input = nullptr, *serial_output = nullptr, *overlap_output = nullptr;
    CUDA_CHECK(cudaMallocHost(&input, bytes));
    CUDA_CHECK(cudaMallocHost(&serial_output, bytes));
    CUDA_CHECK(cudaMallocHost(&overlap_output, bytes));
    for (int i = 0; i < N; ++i) input[i] = float(i) * 0.01f;
    std::vector<float> reference(N);
    for (int i = 0; i < N; ++i) reference[i] = input[i] * 2.0f;

    DeviceBuffer<float> device(N);
    GpuTimer serial_timer;
    serial_timer.start();
    CUDA_CHECK(cudaMemcpy(device.ptr, input, bytes, cudaMemcpyHostToDevice));
    scale<<<(N + 255) / 256, 256>>>(device.ptr, N);
    KERNEL_CHECK();
    CUDA_CHECK(cudaMemcpy(serial_output, device.ptr, bytes, cudaMemcpyDeviceToHost));
    serial_timer.stop();
    CheckResult serial_result = allclose(serial_output, reference.data(), N);
    report("serial_starter", serial_result);

    std::fill(overlap_output, overlap_output + N, 0.0f);
    // TODO 2:
    //   1. create STREAMS non-default streams;
    //   2. enqueue H2D -> scale -> D2H for each CHUNK on its stream;
    //   3. use KERNEL_CHECK_ASYNC() after each launch;
    //   4. synchronize/destroy every stream and time the whole overlap path.
    CheckResult overlap_result = allclose(overlap_output, reference.data(), N);
    report("stream_overlap_starter", overlap_result);
    std::printf("serial: %.3f ms, overlap: TODO\n", serial_timer.ms());
    CUDA_CHECK(cudaFreeHost(input));
    CUDA_CHECK(cudaFreeHost(serial_output));
    CUDA_CHECK(cudaFreeHost(overlap_output));
    return serial_result.pass && overlap_result.pass ? 0 : 1;
}
