/*
 * 学习目标: 比较 prefix alias、miss fill 与 copy fallback
 * 参数: --B=8 --hit=50 --share=2
 * 预期输出: alias/copy cache 结果等价并报告 HBM bytes
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#prefix-cache-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// prefix_cache_profile.cu — profile prefix cache hit/miss paths for paged KV.
//
// 学习目标:
//   1. 对比无 prefix cache、block table alias 命中、复制命中 KV block 三种路径
//   2. 理解 hit rate、page size、prompt 共享度对 KV cache HBM 流量的影响
//   3. 在 Nsight Systems / Nsight Compute 中识别 prefix cache 命中是否真的省掉拷贝
//
// 参数:
//   --B=8          request 数
//   --prefix=64    每个 request 的 prefix page 数
//   --hit=75       prefix page 命中率百分比
//   --share=4      每多少个 request 共享同一段 prefix
//   --page=16      每页 token 数
//   --H=16         KV heads
//   --D=128        head_dim
//   --repeats=20   重复次数, 用于放大 profiler 信号
//
// 预期输出:
//   [no_cache] PASS ...
//   [prefix_alias_cache] PASS ...
//   [prefix_alias_probe] PASS ...
//   [prefix_alias_table] PASS ...
//   [prefix_copy] PASS ...
//
// 对应 HTML: docs/ch15-profiling/index.html#prefix-cache-profile
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <cuda_profiler_api.h>

#if defined(USE_NVTX)
  #if __has_include(<nvtx3/nvToolsExt.h>)
    #include <nvtx3/nvToolsExt.h>
    #define CH15_HAS_NVTX 1
  #elif __has_include(<nvToolsExt.h>)
    #include <nvToolsExt.h>
    #define CH15_HAS_NVTX 1
  #endif
#endif

#ifndef CH15_HAS_NVTX
  #define CH15_HAS_NVTX 0
#endif

namespace {

constexpr int kBlock = 256;

struct NvtxRange {
    explicit NvtxRange(const char* name) {
#if CH15_HAS_NVTX
        nvtxRangePushA(name);
#else
        (void)name;
#endif
    }
    ~NvtxRange() {
#if CH15_HAS_NVTX
        nvtxRangePop();
#endif
    }
};

__host__ __device__ inline float kv_value(int owner, int logical_page, int elem) {
    float base = 0.00013f * float((owner * 131 + logical_page * 17 + elem) & 1023);
    float wave = 0.00003f * float((elem * 7 + owner * 5) & 255);
    return base + wave;
}

__host__ __device__ inline float page_probe_value(int owner, int logical_page, int page_elems) {
    int mid = page_elems / 2;
    int tail = page_elems > 0 ? page_elems - 1 : 0;
    return kv_value(owner, logical_page, 0) +
           0.5f * kv_value(owner, logical_page, mid) +
           0.25f * kv_value(owner, logical_page, tail);
}

__global__ void fill_no_cache_kernel(float* cache,
                                     int B, int prefix_pages, int hit_pages,
                                     int page_elems, int share) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B) * prefix_pages * page_elems;
    if (idx >= total) return;

    int elem = int(idx % page_elems);
    int logical_page = int((idx / page_elems) % prefix_pages);
    int b = int(idx / (size_t(prefix_pages) * page_elems));
    int owner = logical_page < hit_pages ? b / share : b;
    cache[idx] = kv_value(owner, logical_page, elem);
}

__global__ void alias_hit_pages_kernel(int* block_table,
                                       float* page_probe,
                                       const float* cached_probe,
                                       int B, int prefix_pages, int hit_pages,
                                       int miss_pages, int share,
                                       int cached_pages) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * prefix_pages;
    if (idx >= total) return;

    int b = idx / prefix_pages;
    int logical_page = idx - b * prefix_pages;
    if (logical_page < hit_pages) {
        int group = b / share;
        int phys = group * hit_pages + logical_page;
        block_table[idx] = phys;
        page_probe[idx] = cached_probe[phys];
    } else {
        int miss_page = logical_page - hit_pages;
        int phys = cached_pages + b * miss_pages + miss_page;
        block_table[idx] = phys;
    }
}

__global__ void fill_miss_pages_kernel(float* cache,
                                       float* page_probe,
                                       int* block_table,
                                       int B, int prefix_pages, int hit_pages,
                                       int miss_pages, int page_elems,
                                       int cached_pages) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B) * miss_pages * page_elems;
    if (idx >= total) return;

    int elem = int(idx % page_elems);
    int miss_page = int((idx / page_elems) % miss_pages);
    int b = int(idx / (size_t(miss_pages) * page_elems));
    int logical_page = hit_pages + miss_page;
    size_t dst = (size_t(b) * prefix_pages + logical_page) * page_elems + elem;
    cache[dst] = kv_value(b, logical_page, elem);

    if (elem == 0) {
        int page_idx = b * prefix_pages + logical_page;
        block_table[page_idx] = cached_pages + b * miss_pages + miss_page;
        page_probe[page_idx] = page_probe_value(b, logical_page, page_elems);
    }
}

__global__ void copy_hit_pages_kernel(const float* cached_pages_data,
                                      float* cache,
                                      float* page_probe,
                                      int* block_table,
                                      const float* cached_probe,
                                      int B, int prefix_pages, int hit_pages,
                                      int page_elems, int share) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B) * hit_pages * page_elems;
    if (idx >= total) return;

    int elem = int(idx % page_elems);
    int logical_page = int((idx / page_elems) % hit_pages);
    int b = int(idx / (size_t(hit_pages) * page_elems));
    int group = b / share;
    int phys = group * hit_pages + logical_page;
    size_t src = size_t(phys) * page_elems + elem;
    size_t dst = (size_t(b) * prefix_pages + logical_page) * page_elems + elem;
    cache[dst] = cached_pages_data[src];

    if (elem == 0) {
        int page_idx = b * prefix_pages + logical_page;
        block_table[page_idx] = phys;
        page_probe[page_idx] = cached_probe[phys];
    }
}

static int div_up(size_t n, int block) {
    return int((n + size_t(block) - 1) / size_t(block));
}

static std::vector<float> int_table_as_float(const std::vector<int>& table) {
    std::vector<float> out(table.size());
    for (size_t i = 0; i < table.size(); ++i) out[i] = float(table[i]);
    return out;
}

static void make_cached_pages(std::vector<float>& cached,
                              std::vector<float>& cached_probe,
                              int groups, int hit_pages, int page_elems) {
    std::fill(cached.begin(), cached.end(), 0.0f);
    std::fill(cached_probe.begin(), cached_probe.end(), 0.0f);
    for (int g = 0; g < groups; ++g) {
        for (int p = 0; p < hit_pages; ++p) {
            int phys = g * hit_pages + p;
            cached_probe[size_t(phys)] = page_probe_value(g, p, page_elems);
            for (int elem = 0; elem < page_elems; ++elem) {
                cached[size_t(phys) * page_elems + elem] = kv_value(g, p, elem);
            }
        }
    }
}

static void make_full_cache_ref(std::vector<float>& cache,
                                int B, int prefix_pages, int hit_pages,
                                int page_elems, int share) {
    for (int b = 0; b < B; ++b) {
        for (int p = 0; p < prefix_pages; ++p) {
            int owner = p < hit_pages ? b / share : b;
            for (int elem = 0; elem < page_elems; ++elem) {
                cache[(size_t(b) * prefix_pages + p) * page_elems + elem] =
                    kv_value(owner, p, elem);
            }
        }
    }
}

static void make_alias_ref(std::vector<float>& cache,
                           std::vector<float>& probe,
                           std::vector<int>& table,
                           int B, int prefix_pages, int hit_pages,
                           int miss_pages, int page_elems, int share,
                           int cached_pages) {
    std::fill(cache.begin(), cache.end(), 0.0f);
    std::fill(probe.begin(), probe.end(), 0.0f);
    std::fill(table.begin(), table.end(), 0);

    for (int b = 0; b < B; ++b) {
        for (int p = 0; p < prefix_pages; ++p) {
            int page_idx = b * prefix_pages + p;
            if (p < hit_pages) {
                int group = b / share;
                int phys = group * hit_pages + p;
                table[size_t(page_idx)] = phys;
                probe[size_t(page_idx)] = page_probe_value(group, p, page_elems);
            } else {
                int miss_page = p - hit_pages;
                int phys = cached_pages + b * miss_pages + miss_page;
                table[size_t(page_idx)] = phys;
                probe[size_t(page_idx)] = page_probe_value(b, p, page_elems);
                for (int elem = 0; elem < page_elems; ++elem) {
                    cache[(size_t(b) * prefix_pages + p) * page_elems + elem] =
                        kv_value(b, p, elem);
                }
            }
        }
    }
}

static float run_no_cache(DeviceBuffer<float>& cache,
                          int B, int prefix_pages, int hit_pages,
                          int page_elems, int share, int repeats) {
    size_t total = size_t(B) * prefix_pages * page_elems;
    int grid = div_up(total, kBlock);
    GpuTimer timer;
    NvtxRange range("prefix_cache/no_cache_recompute_all");
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        fill_no_cache_kernel<<<grid, kBlock>>>(
            cache.ptr, B, prefix_pages, hit_pages, page_elems, share);
    KERNEL_CHECK_ASYNC();
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static float run_alias(DeviceBuffer<float>& cache,
                       DeviceBuffer<float>& probe,
                       DeviceBuffer<int>& table,
                       const DeviceBuffer<float>& cached_probe,
                       int B, int prefix_pages, int hit_pages, int miss_pages,
                       int page_elems, int share, int cached_pages, int repeats) {
    size_t page_count = size_t(B) * prefix_pages;
    size_t miss_elems = size_t(B) * miss_pages * page_elems;
    int page_grid = div_up(page_count, kBlock);
    int miss_grid = div_up(std::max<size_t>(miss_elems, 1), kBlock);
    GpuTimer timer;
    NvtxRange range("prefix_cache/alias_hits_fill_misses");
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        alias_hit_pages_kernel<<<page_grid, kBlock>>>(
            table.ptr, probe.ptr, cached_probe.ptr,
            B, prefix_pages, hit_pages, miss_pages, share, cached_pages);
    KERNEL_CHECK_ASYNC();
        if (miss_pages > 0) {
            fill_miss_pages_kernel<<<miss_grid, kBlock>>>(
                cache.ptr, probe.ptr, table.ptr,
                B, prefix_pages, hit_pages, miss_pages, page_elems, cached_pages);
    KERNEL_CHECK_ASYNC();
        }
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static float run_copy(DeviceBuffer<float>& cache,
                      DeviceBuffer<float>& probe,
                      DeviceBuffer<int>& table,
                      const DeviceBuffer<float>& cached,
                      const DeviceBuffer<float>& cached_probe,
                      int B, int prefix_pages, int hit_pages, int miss_pages,
                      int page_elems, int share, int cached_pages, int repeats) {
    size_t hit_elems = size_t(B) * hit_pages * page_elems;
    size_t miss_elems = size_t(B) * miss_pages * page_elems;
    int hit_grid = div_up(std::max<size_t>(hit_elems, 1), kBlock);
    int miss_grid = div_up(std::max<size_t>(miss_elems, 1), kBlock);
    GpuTimer timer;
    NvtxRange range("prefix_cache/copy_hits_fill_misses");
    timer.start();
    for (int r = 0; r < repeats; ++r) {
        if (hit_pages > 0) {
            copy_hit_pages_kernel<<<hit_grid, kBlock>>>(
                cached.ptr, cache.ptr, probe.ptr, table.ptr, cached_probe.ptr,
                B, prefix_pages, hit_pages, page_elems, share);
    KERNEL_CHECK_ASYNC();
        }
        if (miss_pages > 0) {
            fill_miss_pages_kernel<<<miss_grid, kBlock>>>(
                cache.ptr, probe.ptr, table.ptr,
                B, prefix_pages, hit_pages, miss_pages, page_elems, cached_pages);
    KERNEL_CHECK_ASYNC();
        }
    }
    CUDA_CHECK(cudaPeekAtLastError());
    timer.stop();
    CUDA_CHECK(cudaDeviceSynchronize());
    return timer.ms();
}

static double gbs(double bytes, float ms) {
    return bytes / (double(ms) * 1.0e6);
}

static void print_mode(const char* name, float ms, int repeats, double bytes) {
    std::printf("%-18s: %.3f ms total, %.3f us/iter, approx %.2f GB/s materialized\n",
                name, ms, 1000.0f * ms / float(repeats), gbs(bytes, ms));
}

}  // namespace

int main(int argc, char** argv) {
    const int B = std::max(1, arg_int(argc, argv, "B", 8));
    const int prefix_pages = std::max(1, arg_int(argc, argv, "prefix", 64));
    const int hit_percent = std::max(0, std::min(100, arg_int(argc, argv, "hit", 75)));
    const int share = std::max(1, arg_int(argc, argv, "share", 4));
    const int page_size = std::max(1, arg_int(argc, argv, "page", 16));
    const int H = std::max(1, arg_int(argc, argv, "H", 16));
    const int D = std::max(1, arg_int(argc, argv, "D", 128));
    const int repeats = std::max(1, arg_int(argc, argv, "repeats", 20));

    const int hit_pages = (prefix_pages * hit_percent + 50) / 100;
    const int miss_pages = prefix_pages - hit_pages;
    const int groups = (B + share - 1) / share;
    const int page_elems = page_size * H * D;
    const int cached_pages = groups * hit_pages;
    const size_t total_elems = size_t(B) * prefix_pages * page_elems;
    const size_t page_count = size_t(B) * prefix_pages;
    const size_t cached_elems = std::max<size_t>(size_t(cached_pages) * page_elems, 1);
    const size_t cached_probe_elems = std::max<size_t>(size_t(cached_pages), 1);

    std::vector<float> h_cached(cached_elems, 0.0f);
    std::vector<float> h_cached_probe(cached_probe_elems, 0.0f);
    make_cached_pages(h_cached, h_cached_probe, groups, hit_pages, page_elems);

    std::vector<float> h_full_ref(total_elems);
    std::vector<float> h_alias_ref(total_elems);
    std::vector<float> h_probe_ref(page_count);
    std::vector<int> h_table_ref(page_count);
    make_full_cache_ref(h_full_ref, B, prefix_pages, hit_pages, page_elems, share);
    make_alias_ref(h_alias_ref, h_probe_ref, h_table_ref,
                   B, prefix_pages, hit_pages, miss_pages,
                   page_elems, share, cached_pages);

    DeviceBuffer<float> d_cached(cached_elems);
    DeviceBuffer<float> d_cached_probe(cached_probe_elems);
    DeviceBuffer<float> d_no_cache(total_elems);
    DeviceBuffer<float> d_alias_cache(total_elems);
    DeviceBuffer<float> d_copy_cache(total_elems);
    DeviceBuffer<float> d_alias_probe(page_count);
    DeviceBuffer<float> d_copy_probe(page_count);
    DeviceBuffer<int> d_alias_table(page_count);
    DeviceBuffer<int> d_copy_table(page_count);

    d_cached.copy_from_host(h_cached.data());
    d_cached_probe.copy_from_host(h_cached_probe.data());
    CUDA_CHECK(cudaMemset(d_alias_cache.ptr, 0, d_alias_cache.bytes()));

    CUDA_CHECK(cudaProfilerStart());
    float no_cache_ms = run_no_cache(d_no_cache, B, prefix_pages, hit_pages,
                                     page_elems, share, repeats);
    float alias_ms = run_alias(d_alias_cache, d_alias_probe, d_alias_table,
                               d_cached_probe, B, prefix_pages, hit_pages,
                               miss_pages, page_elems, share, cached_pages, repeats);
    float copy_ms = run_copy(d_copy_cache, d_copy_probe, d_copy_table,
                             d_cached, d_cached_probe, B, prefix_pages, hit_pages,
                             miss_pages, page_elems, share, cached_pages, repeats);
    CUDA_CHECK(cudaProfilerStop());

    std::vector<float> h_no_cache(total_elems);
    std::vector<float> h_alias_cache(total_elems);
    std::vector<float> h_copy_cache(total_elems);
    std::vector<float> h_alias_probe(page_count);
    std::vector<int> h_alias_table(page_count);
    d_no_cache.copy_to_host(h_no_cache.data());
    d_alias_cache.copy_to_host(h_alias_cache.data());
    d_copy_cache.copy_to_host(h_copy_cache.data());
    d_alias_probe.copy_to_host(h_alias_probe.data());
    d_alias_table.copy_to_host(h_alias_table.data());

    report("no_cache", allclose(h_no_cache, h_full_ref, 0.0f, 0.0f));
    report("prefix_alias_cache", allclose(h_alias_cache, h_alias_ref, 0.0f, 0.0f));
    report("prefix_alias_probe", allclose(h_alias_probe, h_probe_ref, 0.0f, 0.0f));
    report("prefix_alias_table",
           allclose(int_table_as_float(h_alias_table), int_table_as_float(h_table_ref),
                    0.0f, 0.0f));
    report("prefix_copy", allclose(h_copy_cache, h_full_ref, 0.0f, 0.0f));

    const double page_bytes = double(page_elems) * sizeof(float);
    const double no_cache_bytes = double(repeats) * double(B) * prefix_pages * page_bytes;
    const double alias_bytes = double(repeats) *
        (double(B) * miss_pages * page_bytes +
         double(B) * prefix_pages * double(sizeof(int) + sizeof(float)));
    const double copy_bytes = double(repeats) *
        (double(B) * hit_pages * page_bytes * 2.0 +
         double(B) * miss_pages * page_bytes);

    std::printf("prefix cache shape B=%d prefix_pages=%d hit_pages=%d miss_pages=%d "
                "hit_rate=%.1f%% share=%d page=%d H=%d D=%d repeats=%d\n",
                B, prefix_pages, hit_pages, miss_pages,
                100.0 * double(hit_pages) / double(prefix_pages),
                share, page_size, H, D, repeats);
    std::printf("cached physical pages=%d, request logical pages=%zu, page_bytes=%.1f KiB\n",
                cached_pages, page_count, page_bytes / 1024.0);
    print_mode("no_cache", no_cache_ms, repeats, no_cache_bytes);
    print_mode("prefix_alias", alias_ms, repeats, alias_bytes);
    print_mode("prefix_copy", copy_ms, repeats, copy_bytes);
    std::printf("alias traffic vs no_cache: %.2fx, copy-hit traffic vs no_cache: %.2fx\n",
                alias_bytes / no_cache_bytes, copy_bytes / no_cache_bytes);
    std::printf("profile with: ncu --section MemoryWorkloadAnalysis "
                "--kernel-name 'regex:(fill_no_cache|alias_hit|fill_miss|copy_hit).*' "
                "./prefix_cache_profile ...\n");
    return 0;
}
