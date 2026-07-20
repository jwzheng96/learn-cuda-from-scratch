/*
 * 学习目标: 比较 contiguous、ordered-paged 与 fragmented-paged KV scan
 * 参数: --B=2 --T=2048 --H=32 --D=128 --page=16
 * 预期输出: 三种 scan 输出等价并报告 table/payload bytes
 * 对应 HTML 锚点: docs/ch15-profiling/index.html#paged-kv-decode-profile
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// paged_kv_decode_profile.cu — profile paged KV decode scan indirection.
//
// 学习目标:
//   1. 对比连续 BHSD KV cache 与 paged KV block table decode scan
//   2. 观察 page size、block table 读取和物理页碎片化对 L2/DRAM 的影响
//   3. 给 PagedAttention / vLLM 风格长上下文 decode 建立 profiler 微基准
//
// 参数:
//   --B=2         batch/request 数
//   --T=1024      历史 token 数
//   --H=16        KV heads
//   --D=128       head_dim
//   --page=16     每个 KV block/page 的 token 数
//   --repeats=10  重复 kernel launch 次数, 用于放大 profiler 信号
//
// 预期输出:
//   [contiguous_scan] PASS ...
//   [paged_ordered_scan] PASS ...
//   [paged_fragmented_scan] PASS ...
//   paged KV decode shape ...
//
// 对应 HTML: docs/ch15-profiling/index.html#paged-kv-decode-profile
// =============================================================================
#include "../common/check.h"
#include "../common/cuda_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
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

__host__ __device__ inline float kv_value(int b, int t, int h, int d, int lane) {
    int x = (b * 131 + t * 17 + h * 7 + d * 3 + lane * 19) & 2047;
    return (float(x) - 1024.0f) * 1.0e-4f;
}

__host__ __device__ inline float combine_kv(float k, float v) {
    return fmaf(k, 0.7f, v * 0.3f);
}

__global__ void contiguous_scan_kernel(const float* kv, float* out,
                                       int B, int T, int H, int D) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B) * H * D;
    if (idx >= total) return;
    int d = int(idx % D);
    int h = int((idx / D) % H);
    int b = int(idx / (size_t(H) * D));

    float acc = 0.0f;
    for (int t = 0; t < T; ++t) {
        size_t base = ((((size_t(b) * H + h) * T + t) * D + d) * 2);
        float k = kv[base + 0];
        float v = kv[base + 1];
        acc += combine_kv(k, v);
    }
    out[idx] = acc;
}

__global__ void paged_scan_kernel(const float* pool, const int* block_table,
                                  float* out, int B, int T, int H, int D,
                                  int page_size, int max_pages) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(B) * H * D;
    if (idx >= total) return;
    int d = int(idx % D);
    int h = int((idx / D) % H);
    int b = int(idx / (size_t(H) * D));

    float acc = 0.0f;
    for (int logical_page = 0; logical_page < max_pages; ++logical_page) {
        int start_t = logical_page * page_size;
        if (start_t >= T) break;
        int end_t = start_t + page_size;
        if (end_t > T) end_t = T;
        int phys_page = block_table[b * max_pages + logical_page];
        for (int t = start_t; t < end_t; ++t) {
            int offset = t - start_t;
            size_t base = ((((size_t(phys_page) * page_size + offset) * H + h) * D + d) * 2);
            float k = pool[base + 0];
            float v = pool[base + 1];
            acc += combine_kv(k, v);
        }
    }
    out[idx] = acc;
}

static int div_up(size_t n, int block) {
    return int((n + size_t(block) - 1) / size_t(block));
}

static void fill_contiguous(std::vector<float>& kv,
                            int B, int T, int H, int D) {
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int t = 0; t < T; ++t) {
                for (int d = 0; d < D; ++d) {
                    size_t base = ((((size_t(b) * H + h) * T + t) * D + d) * 2);
                    kv[base + 0] = kv_value(b, t, h, d, 0);
                    kv[base + 1] = kv_value(b, t, h, d, 1);
                }
            }
        }
    }
}

static std::vector<int> make_ordered_table(int B, int max_pages) {
    std::vector<int> table(size_t(B) * max_pages);
    for (int b = 0; b < B; ++b) {
        for (int p = 0; p < max_pages; ++p) {
            table[size_t(b) * max_pages + p] = b * max_pages + p;
        }
    }
    return table;
}

static std::vector<int> make_fragmented_table(int B, int max_pages) {
    const int total_pages = B * max_pages;
    std::vector<int> perm(size_t(total_pages));
    std::iota(perm.begin(), perm.end(), 0);
    unsigned state = 20260716u;
    for (int i = total_pages - 1; i > 0; --i) {
        state = state * 1664525u + 1013904223u;
        int j = int(state % unsigned(i + 1));
        std::swap(perm[size_t(i)], perm[size_t(j)]);
    }

    std::vector<int> table(size_t(B) * max_pages);
    for (int i = 0; i < total_pages; ++i) {
        table[size_t(i)] = perm[size_t(i)];
    }
    return table;
}

static void fill_paged_pool(std::vector<float>& pool, const std::vector<int>& table,
                            int B, int T, int H, int D,
                            int page_size, int max_pages) {
    std::fill(pool.begin(), pool.end(), 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int logical_page = 0; logical_page < max_pages; ++logical_page) {
            int start_t = logical_page * page_size;
            if (start_t >= T) break;
            int end_t = std::min(start_t + page_size, T);
            int phys_page = table[size_t(b) * max_pages + logical_page];
            for (int t = start_t; t < end_t; ++t) {
                int offset = t - start_t;
                for (int h = 0; h < H; ++h) {
                    for (int d = 0; d < D; ++d) {
                        size_t base =
                            ((((size_t(phys_page) * page_size + offset) * H + h) * D + d) * 2);
                        pool[base + 0] = kv_value(b, t, h, d, 0);
                        pool[base + 1] = kv_value(b, t, h, d, 1);
                    }
                }
            }
        }
    }
}

static void make_reference(std::vector<float>& out,
                           int B, int T, int H, int D) {
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int t = 0; t < T; ++t) {
                    float k = kv_value(b, t, h, d, 0);
                    float v = kv_value(b, t, h, d, 1);
                    acc += combine_kv(k, v);
                }
                out[(size_t(b) * H + h) * D + d] = acc;
            }
        }
    }
}

static double bandwidth_gbs(size_t bytes, int repeats, float ms) {
    return double(bytes) * double(repeats) / (double(ms) * 1.0e6);
}

static void print_timing(const char* name, float ms, int repeats,
                         size_t payload_bytes, size_t table_bytes) {
    size_t logical = payload_bytes + table_bytes;
    std::printf("%-18s: %.3f ms, payload %.2f GB/s, logical %.2f GB/s",
                name, ms, bandwidth_gbs(payload_bytes, repeats, ms),
                bandwidth_gbs(logical, repeats, ms));
    if (table_bytes > 0) {
        std::printf(", table %.2f MiB/read", double(table_bytes) / (1024.0 * 1024.0));
    }
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    const int B = std::max(1, arg_int(argc, argv, "B", 2));
    const int T = std::max(1, arg_int(argc, argv, "T", 1024));
    const int H = std::max(1, arg_int(argc, argv, "H", 16));
    const int D = std::max(1, arg_int(argc, argv, "D", 128));
    const int page_size = std::max(1, arg_int(argc, argv, "page", 16));
    const int repeats = std::max(1, arg_int(argc, argv, "repeats", 10));
    const int max_pages = (T + page_size - 1) / page_size;
    const int total_pages = B * max_pages;

    const size_t out_elems = size_t(B) * H * D;
    const size_t contiguous_elems = size_t(B) * H * T * D * 2;
    const size_t pool_elems = size_t(total_pages) * page_size * H * D * 2;
    const int grid = div_up(out_elems, kBlock);

    std::vector<float> h_contiguous(contiguous_elems);
    std::vector<float> h_pool_ordered(pool_elems);
    std::vector<float> h_pool_fragmented(pool_elems);
    std::vector<float> h_out(out_elems, 0.0f);
    std::vector<float> h_ref(out_elems, 0.0f);
    std::vector<int> h_table_ordered = make_ordered_table(B, max_pages);
    std::vector<int> h_table_fragmented = make_fragmented_table(B, max_pages);
    fill_contiguous(h_contiguous, B, T, H, D);
    fill_paged_pool(h_pool_ordered, h_table_ordered, B, T, H, D, page_size, max_pages);
    fill_paged_pool(h_pool_fragmented, h_table_fragmented, B, T, H, D, page_size, max_pages);
    make_reference(h_ref, B, T, H, D);

    DeviceBuffer<float> d_contiguous(contiguous_elems);
    DeviceBuffer<float> d_pool_ordered(pool_elems);
    DeviceBuffer<float> d_pool_fragmented(pool_elems);
    DeviceBuffer<float> d_out(out_elems);
    DeviceBuffer<int> d_table_ordered(h_table_ordered.size());
    DeviceBuffer<int> d_table_fragmented(h_table_fragmented.size());
    d_contiguous.copy_from_host(h_contiguous.data());
    d_pool_ordered.copy_from_host(h_pool_ordered.data());
    d_pool_fragmented.copy_from_host(h_pool_fragmented.data());
    d_table_ordered.copy_from_host(h_table_ordered.data());
    d_table_fragmented.copy_from_host(h_table_fragmented.data());

    CUDA_CHECK(cudaProfilerStart());

    float ms_contiguous = 0.0f;
    {
        NvtxRange range("paged_kv/contiguous_bhsd_scan");
        GpuTimer timer;
        timer.start();
        for (int r = 0; r < repeats; ++r) {
            contiguous_scan_kernel<<<grid, kBlock>>>(d_contiguous.ptr, d_out.ptr,
                                                     B, T, H, D);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        timer.stop();
        ms_contiguous = timer.ms();
    }
    d_out.copy_to_host(h_out.data());
    report("contiguous_scan", allclose(h_out, h_ref, 2e-4f, 2e-4f));

    float ms_ordered = 0.0f;
    {
        NvtxRange range("paged_kv/paged_ordered_block_table_scan");
        GpuTimer timer;
        timer.start();
        for (int r = 0; r < repeats; ++r) {
            paged_scan_kernel<<<grid, kBlock>>>(d_pool_ordered.ptr, d_table_ordered.ptr,
                                                d_out.ptr, B, T, H, D,
                                                page_size, max_pages);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        timer.stop();
        ms_ordered = timer.ms();
    }
    d_out.copy_to_host(h_out.data());
    report("paged_ordered_scan", allclose(h_out, h_ref, 2e-4f, 2e-4f));

    float ms_fragmented = 0.0f;
    {
        NvtxRange range("paged_kv/paged_fragmented_block_table_scan");
        GpuTimer timer;
        timer.start();
        for (int r = 0; r < repeats; ++r) {
            paged_scan_kernel<<<grid, kBlock>>>(d_pool_fragmented.ptr,
                                                d_table_fragmented.ptr,
                                                d_out.ptr, B, T, H, D,
                                                page_size, max_pages);
    KERNEL_CHECK_ASYNC();
            CUDA_CHECK(cudaPeekAtLastError());
        }
        timer.stop();
        ms_fragmented = timer.ms();
    }
    d_out.copy_to_host(h_out.data());
    report("paged_fragmented_scan", allclose(h_out, h_ref, 2e-4f, 2e-4f));

    CUDA_CHECK(cudaProfilerStop());

    const size_t payload_bytes = size_t(B) * H * T * D * 2 * sizeof(float) +
                                 out_elems * sizeof(float);
    const size_t table_bytes = size_t(B) * H * D * max_pages * sizeof(int);
    std::printf("paged KV decode shape B=%d T=%d H=%d D=%d page=%d "
                "max_pages=%d repeats=%d pool_padding_tokens=%d\n",
                B, T, H, D, page_size, max_pages, repeats,
                total_pages * page_size - B * T);
    print_timing("contiguous", ms_contiguous, repeats, payload_bytes, 0);
    print_timing("paged_ordered", ms_ordered, repeats, payload_bytes, table_bytes);
    print_timing("paged_fragmented", ms_fragmented, repeats, payload_bytes, table_bytes);
    std::printf("Nsight Compute expectation: paged scans add block_table loads; "
                "fragmented physical pages usually reduce L2 locality and raise DRAM traffic. "
                "Sweep --page to trade internal fragmentation against table overhead.\n");
    std::printf("profile with: ncu --section MemoryWorkloadAnalysis "
                "--kernel-name 'regex:(contiguous_scan|paged_scan).*' "
                "./paged_kv_decode_profile ...\n");
    return 0;
}
