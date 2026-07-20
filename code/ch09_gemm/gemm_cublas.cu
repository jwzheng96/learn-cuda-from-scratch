/*
 * 学习目标: 使用 cuBLAS SGEMM 建立 row-major GEMM 性能与正确性基线
 * 参数: --M=37 --N=53 --K=29
 * 预期输出: cuBLAS CPU/GPU allclose PASS 并打印 GFLOPS
 * 对应 HTML 锚点: docs/ch09-gemm/index.html#baseline
 * 硬件要求: CUDA 12.4+, sm_75+, 1 GPU
 */
// =============================================================================
// gemm_cublas.cu — cuBLAS sgemm baseline for comparison.
//
// 注意: cuBLAS 默认 column-major. 对 row-major C = A @ B 可用恒等:
//   C_row^T = B_row^T @ A_row^T,
//   而 row-major M 转 column-major 就是它的 transpose.
// 我们直接用 C^T = B^T @ A^T = cuBLAS(B, A) (各种 layout 都标 N), 结果也是 N×M col-major,
// 它就等于 row-major (M, N) 的 C —— 巧妙又省一次 transpose.
//
// 对应 HTML: docs/ch09-gemm/index.html#baseline
// =============================================================================
#include "../common/cuda_utils.h"
#include "../common/cpu_ref.h"
#include "../common/check.h"
#include <cublas_v2.h>
#include <cstdio>

#define CUBLAS_CHECK(call) do {                                                \
    cublasStatus_t status = (call);                                            \
    if (status != CUBLAS_STATUS_SUCCESS) {                                     \
        std::fprintf(stderr, "cuBLAS error at %s:%d: status=%d\n",             \
                     __FILE__, __LINE__, int(status));                         \
        std::exit(EXIT_FAILURE);                                               \
    }                                                                          \
} while (0)

int main(int argc, char** argv) {
    int M = arg_int(argc, argv, "M", 37);
    int N = arg_int(argc, argv, "N", 53);
    int K = arg_int(argc, argv, "K", 29);

    auto hA = make_random(M * K, 1, 0.01f);
    auto hB = make_random(K * N, 2, 0.01f);
    DeviceBuffer<float> dA(M*K), dB(K*N), dC(M*N);
    dA.copy_from_host(hA.data()); dB.copy_from_host(hB.data());

    cublasHandle_t h; CUBLAS_CHECK(cublasCreate(&h));

    float alpha = 1.f, beta = 0.f;
    GpuTimer t;
    // C_row(M,N) = A_row(M,K) * B_row(K,N)
    // == C_col(N,M)^T = (B_col^T) * (A_col^T)
    // call: sgemm(N, N, N, M, K, B, N, A, K, &C, N)
    t.start();
    CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                             &alpha, dB.ptr, N, dA.ptr, K, &beta, dC.ptr, N));
    t.stop(); KERNEL_CHECK();
    std::vector<float> hC(M * N), href(M * N);
    dC.copy_to_host(hC.data());
    cpu_ref::gemm(hA.data(), hB.data(), href.data(), M, N, K);
    report("cublas_sgemm", allclose(hC, href, 1e-3f, 1e-3f));

    std::printf("cuBLAS sgemm  MNK=%dx%dx%d  %.3f ms  %.1f GFLOPS\n",
                M, N, K, t.ms(), gflops(matmul_ops(M, N, K), t.ms()));
    CUBLAS_CHECK(cublasDestroy(h));
    return 0;
}
