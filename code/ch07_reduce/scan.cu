/*
 * 学习目标: 使用 warp shuffle 实现 block-level inclusive scan
 * 参数: N=1003（源码内）
 * 预期输出: scan CPU/GPU allclose PASS
 * 对应 HTML 锚点: docs/ch07-reduce/index.html#scan
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// scan.cu — block-level inclusive prefix sum using warp shuffle.
//
// 算法:
//   每 warp 内用 __shfl_up_sync 做 5 步 Hillis-Steele.
//   每 warp 末尾值写 shared, 0 号 warp 再扫一次, 把偏移加回各 warp.
//   block 内输出 inclusive scan.  跨 block 拼接见练习.
//
// 用途: 后面 sampling 里 top-p (nucleus) 需要 sorted cumulative prob.
//
// 对应 HTML: docs/ch07-reduce/index.html#scan
// =============================================================================
#include "../common/cuda_utils.h"
#include "../common/check.h"
#include <cstdio>

constexpr int BLOCK = 256;

__device__ __forceinline__ float warp_inclusive_scan(float v) {
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        float t = __shfl_up_sync(0xffffffff, v, o);
        if ((threadIdx.x & 31) >= o) v += t;
    }
    return v;
}

__global__ void scan_block(const float* in, float* out, int n) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (gid < n) ? in[gid] : 0;
    v = warp_inclusive_scan(v);

    __shared__ float warp_tails[32];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 31) warp_tails[wid] = v;
    __syncthreads();

    if (wid == 0) {
        float t = (tid < BLOCK / 32) ? warp_tails[lane] : 0;
        t = warp_inclusive_scan(t);
        if (tid < BLOCK / 32) warp_tails[tid] = t;
    }
    __syncthreads();

    if (wid > 0) v += warp_tails[wid - 1];
    if (gid < n) out[gid] = v;
}

int main() {
    const int N = 1003;
    std::vector<float> hin(N), hout(N), href(N);
    for (int i = 0; i < N; ++i) hin[i] = 1.0f;
    for (int i = 0; i < N; ++i) href[i] = float(i % BLOCK + 1);
    DeviceBuffer<float> din(N), dout(N);
    din.copy_from_host(hin.data());
    scan_block<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(din.ptr, dout.ptr, N);
    KERNEL_CHECK();
    dout.copy_to_host(hout.data());
    report("block_scan", allclose(hout, href));
    return 0;
}
