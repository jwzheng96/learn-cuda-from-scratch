/*
 * 学习目标: 将逐 token K/V 追加到预分配 cache
 * 参数: steps=9, D=127（源码内）
 * 预期输出: K/V cache 全部已写 slot 与 CPU reference 一致
 * 对应 HTML 锚点: docs/ch13-llm-parts/index.html#kv-cache
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// kv_cache.cu — append new (K, V) row into a pre-allocated cache, decode style.
//
// 推理 decode 阶段每步只生成 1 个 token. 新算出的 K_new, V_new 形状 (1, D)
// 要写入 cache 的 cache[layer, head, t, d] 位置. 这里假设 single layer / head 简化.
//
// kernel 实际只是一个 indexed copy + 拼接.
//
// 对应 HTML: docs/ch13-llm-parts/index.html#kv-cache
// =============================================================================
#include "../common/cuda_utils.h"
#include <cstdio>

__global__ void append_kv(const float* K_new, const float* V_new,
                          float* K_cache, float* V_cache,
                          int t_pos, int D) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    K_cache[t_pos * D + d] = K_new[d];
    V_cache[t_pos * D + d] = V_new[d];
}

int main() {
    int T_max = 1024, D = 127;
    DeviceBuffer<float> K_cache(T_max * D), V_cache(T_max * D);
    DeviceBuffer<float> K_new(D), V_new(D);
    std::vector<float> hk(D, 0), hv(D, 0);

    for (int step = 0; step < 9; ++step) {
        for (int i = 0; i < D; ++i) { hk[i] = step + 0.1f * i; hv[i] = -step - 0.1f * i; }
        K_new.copy_from_host(hk.data()); V_new.copy_from_host(hv.data());
        append_kv<<<(D + 31) / 32, 32>>>(K_new.ptr, V_new.ptr, K_cache.ptr, V_cache.ptr, step, D);
        KERNEL_CHECK();
    }
    std::vector<float> k_gpu(9 * D), v_gpu(9 * D), k_ref(9 * D), v_ref(9 * D);
    CUDA_CHECK(cudaMemcpy(k_gpu.data(), K_cache.ptr, k_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(v_gpu.data(), V_cache.ptr, v_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int step = 0; step < 9; ++step) {
        for (int i = 0; i < D; ++i) {
            k_ref[step * D + i] = step + 0.1f * i;
            v_ref[step * D + i] = -step - 0.1f * i;
        }
    }
    report("k_cache", allclose(k_gpu, k_ref));
    report("v_cache", allclose(v_gpu, v_ref));
    return 0;
}
