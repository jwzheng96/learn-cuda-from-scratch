/*
 * 学习目标: 用两个 stream 重叠 H2D、kernel 与 D2H
 * 参数: N=2006, streams=2
 * 预期输出: overlapped 与 serial CPU reference allclose PASS
 * 对应 HTML 锚点: docs/ch08-async/index.html#exercises
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
#include "../../common/cuda_utils.h"
#include "../../common/check.h"

__global__ void scale(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 2.0f;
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
    report("serial", serial_result);

    cudaStream_t streams[STREAMS];
    for (auto& stream : streams) CUDA_CHECK(cudaStreamCreate(&stream));
    GpuTimer overlap_timer;
    overlap_timer.start();
    for (int s = 0; s < STREAMS; ++s) {
        int offset = s * CHUNK;
        CUDA_CHECK(cudaMemcpyAsync(device.ptr + offset, input + offset,
                                   CHUNK * sizeof(float), cudaMemcpyHostToDevice,
                                   streams[s]));
        scale<<<(CHUNK + 255) / 256, 256, 0, streams[s]>>>(device.ptr + offset, CHUNK);
        KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaMemcpyAsync(overlap_output + offset, device.ptr + offset,
                                   CHUNK * sizeof(float), cudaMemcpyDeviceToHost,
                                   streams[s]));
    }
    for (auto stream : streams) CUDA_CHECK(cudaStreamSynchronize(stream));
    overlap_timer.stop();
    CheckResult overlap_result = allclose(overlap_output, reference.data(), N);
    report("stream_overlap", overlap_result);
    std::printf("serial: %.3f ms, overlap: %.3f ms\n",
                serial_timer.ms(), overlap_timer.ms());
    for (auto stream : streams) CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFreeHost(input));
    CUDA_CHECK(cudaFreeHost(serial_output));
    CUDA_CHECK(cudaFreeHost(overlap_output));
    return serial_result.pass && overlap_result.pass ? 0 : 1;
}
