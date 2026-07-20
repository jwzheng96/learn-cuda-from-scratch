/*
 * 学习目标: 比较 BSHD、BHSD 与 paged KV cache 写入布局
 * 参数: --B=2 --T=2048 --H=32 --D=128
 * 预期输出: 三种 layout 与 CPU reference 一致
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#kv-cache-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// kv_cache_profile.cu — profile KV cache write layouts for LLM inference.
//
// 学习目标:
//   1. 对比 BSHD / BHSD / paged KV cache 的全局内存写入模式
//   2. 理解 coalescing、page table 间接寻址和 decode append 的 profiler 指标
//   3. 给 PagedAttention / continuous batching 的内存布局建立微基准
//
// 参数:
//   --B=2       batch/request 数
//   --T=64      写入 token 数
//   --Tmax=0    cache 预留长度, 0 表示等于 T
//   --H=8       heads
//   --D=64      head_dim
//   --page=16   paged cache 每页 token 数
//
// 预期输出:
//   [BSHD] PASS ...
//   [BHSD] PASS ...
//   [Paged] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#kv-cache-profile
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <cstdio>
#include <vector>

__global__ void fill_bshd_kernel(const float* src, float* cache,
                                 int B, int T, int H, int D, int Tmax) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B) * T * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int h = (idx / D) % H;
    int t = (idx / (D * H)) % T;
    int b = idx / (size_t(T) * H * D);
    size_t dst = ((size_t(b) * Tmax + t) * H + h) * D + d;
    cache[dst] = src[idx];
}

__global__ void fill_bhsd_kernel(const float* src, float* cache,
                                 int B, int T, int H, int D, int Tmax) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B) * T * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int h = (idx / D) % H;
    int t = (idx / (D * H)) % T;
    int b = idx / (size_t(T) * H * D);
    size_t dst = ((size_t(b) * H + h) * Tmax + t) * D + d;
    cache[dst] = src[idx];
}

__global__ void fill_paged_kernel(const float* src, float* pool, const int* block_table,
                                  int B, int T, int H, int D,
                                  int page_size, int max_pages) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B) * T * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int h = (idx / D) % H;
    int t = (idx / (D * H)) % T;
    int b = idx / (size_t(T) * H * D);
    int logical_page = t / page_size;
    int offset = t - logical_page * page_size;
    int phys_page = block_table[b * max_pages + logical_page];
    size_t dst = (((size_t(phys_page) * page_size + offset) * H + h) * D + d);
    pool[dst] = src[idx];
}

static void ref_bshd(const std::vector<float>& src, std::vector<float>& cache,
                     int B, int T, int H, int D, int Tmax) {
    std::fill(cache.begin(), cache.end(), 0.0f);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d) {
                    size_t s = ((size_t(b) * T + t) * H + h) * D + d;
                    size_t c = ((size_t(b) * Tmax + t) * H + h) * D + d;
                    cache[c] = src[s];
                }
}

static void ref_bhsd(const std::vector<float>& src, std::vector<float>& cache,
                     int B, int T, int H, int D, int Tmax) {
    std::fill(cache.begin(), cache.end(), 0.0f);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d) {
                    size_t s = ((size_t(b) * T + t) * H + h) * D + d;
                    size_t c = ((size_t(b) * H + h) * Tmax + t) * D + d;
                    cache[c] = src[s];
                }
}

static void ref_paged(const std::vector<float>& src, std::vector<float>& pool,
                      const std::vector<int>& table,
                      int B, int T, int H, int D, int page_size, int max_pages) {
    std::fill(pool.begin(), pool.end(), 0.0f);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d) {
                    int logical_page = t / page_size;
                    int offset = t % page_size;
                    int phys_page = table[b * max_pages + logical_page];
                    size_t s = ((size_t(b) * T + t) * H + h) * D + d;
                    size_t p = (((size_t(phys_page) * page_size + offset) * H + h) * D + d);
                    pool[p] = src[s];
                }
}

static double bandwidth_gbs(size_t bytes, float ms) {
    return double(bytes) / (double(ms) * 1.0e6);
}

int main(int argc, char** argv) {
    const int B = arg_int(argc, argv, "B", 2);
    const int T = arg_int(argc, argv, "T", 64);
    int Tmax = arg_int(argc, argv, "Tmax", 0);
    const int H = arg_int(argc, argv, "H", 8);
    const int D = arg_int(argc, argv, "D", 64);
    const int page_size = std::max(1, arg_int(argc, argv, "page", 16));
    if (Tmax <= 0 || Tmax < T) Tmax = T;

    const size_t total = size_t(B) * T * H * D;
    const size_t cache_elems = size_t(B) * Tmax * H * D;
    const int max_pages = (Tmax + page_size - 1) / page_size;
    const size_t pool_elems = size_t(B) * max_pages * page_size * H * D;
    const int block = 256;
    const int grid = int((total + block - 1) / block);

    std::vector<float> h_src = make_random(total, 123, 1.0f);
    std::vector<float> h_out(std::max(cache_elems, pool_elems));
    std::vector<float> h_ref(std::max(cache_elems, pool_elems));
    std::vector<int> h_table(size_t(B) * max_pages);
    for (int b = 0; b < B; ++b)
        for (int p = 0; p < max_pages; ++p)
            h_table[b * max_pages + p] = b * max_pages + p;

    DeviceBuffer<float> d_src(total), d_cache(cache_elems), d_pool(pool_elems);
    DeviceBuffer<int> d_table(h_table.size());
    d_src.copy_from_host(h_src.data());
    d_table.copy_from_host(h_table.data());

    float ms_bshd = 0.0f;
    {
        CUDA_CHECK(cudaMemset(d_cache.ptr, 0, d_cache.bytes()));
        GpuTimer timer;
        timer.start();
        fill_bshd_kernel<<<grid, block>>>(d_src.ptr, d_cache.ptr, B, T, H, D, Tmax);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());
        timer.stop();
        KERNEL_CHECK();
        ms_bshd = timer.ms();
    }
    d_cache.copy_to_host(h_out.data());
    ref_bshd(h_src, h_ref, B, T, H, D, Tmax);
    report("BSHD", allclose(h_out.data(), h_ref.data(), cache_elems, 0.0f, 0.0f));

    float ms_bhsd = 0.0f;
    {
        CUDA_CHECK(cudaMemset(d_cache.ptr, 0, d_cache.bytes()));
        GpuTimer timer;
        timer.start();
        fill_bhsd_kernel<<<grid, block>>>(d_src.ptr, d_cache.ptr, B, T, H, D, Tmax);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());
        timer.stop();
        KERNEL_CHECK();
        ms_bhsd = timer.ms();
    }
    d_cache.copy_to_host(h_out.data());
    ref_bhsd(h_src, h_ref, B, T, H, D, Tmax);
    report("BHSD", allclose(h_out.data(), h_ref.data(), cache_elems, 0.0f, 0.0f));

    float ms_paged = 0.0f;
    {
        CUDA_CHECK(cudaMemset(d_pool.ptr, 0, d_pool.bytes()));
        GpuTimer timer;
        timer.start();
        fill_paged_kernel<<<grid, block>>>(d_src.ptr, d_pool.ptr, d_table.ptr,
                                           B, T, H, D, page_size, max_pages);
    KERNEL_CHECK_ASYNC();
        CUDA_CHECK(cudaPeekAtLastError());
        timer.stop();
        KERNEL_CHECK();
        ms_paged = timer.ms();
    }
    d_pool.copy_to_host(h_out.data());
    ref_paged(h_src, h_ref, h_table, B, T, H, D, page_size, max_pages);
    report("Paged", allclose(h_out.data(), h_ref.data(), pool_elems, 0.0f, 0.0f));

    const size_t bytes = total * sizeof(float) * 2;
    std::printf("KV shape B=%d T=%d H=%d D=%d, Tmax=%d, page=%d\n",
                B, T, H, D, Tmax, page_size);
    std::printf("BSHD : %.3f ms, %.2f GB/s, append-friendly layout\n",
                ms_bshd, bandwidth_gbs(bytes, ms_bshd));
    std::printf("BHSD : %.3f ms, %.2f GB/s, attention-friendly layout\n",
                ms_bhsd, bandwidth_gbs(bytes, ms_bhsd));
    std::printf("Paged: %.3f ms, %.2f GB/s, max_pages=%d, indirection=%zu ints\n",
                ms_paged, bandwidth_gbs(bytes, ms_paged), max_pages, h_table.size());
    std::printf("profile with: ncu --section MemoryWorkloadAnalysis "
                "--kernel-name 'regex:fill_.*' ./kv_cache_profile ...\n");
    return 0;
}
