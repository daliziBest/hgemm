#include <cublas_v2.h>
#include <cuda_fp16.h>

#include "host_utils.h"


void cublas_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs = 10)
{
    const half alpha = __float2half(hgemm_params.alpha);
    const half beta = __float2half(hgemm_params.beta);
    const int M = hgemm_params.M;
    const int N = hgemm_params.N;
    const int K = hgemm_params.K;

    // warmup
    cublasHandle_t handle;
    cublasCreate(&handle);
    CUDA_CHECK(cudaMemcpy(hgemm_params.D, hgemm_params.C, M * N * sizeof(half), cudaMemcpyDeviceToDevice));
    // https://docs.nvidia.com/cuda/cublas/index.html#cublas-level-3-function-reference
    // 因为要求输入ABC矩阵均列优先，但是构造的矩阵都是行优先
    // (AB + C)^T = (AB)^T + C^T = B^T * A^T + C^T
    cublasStatus_t status = cublasHgemm(handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        hgemm_params.B,
        N,
        hgemm_params.A,
        K,
        &beta,
        hgemm_params.C,
        N
    );
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        throw std::runtime_error("cuBLAS kernel failed");
    }


    for (int i = 0; i < num_runs; i++)
    {
        // 恢复C
        CUDA_CHECK(cudaMemcpy(hgemm_params.C, hgemm_params.D, M * N * sizeof(half), cudaMemcpyDeviceToDevice));
        timer.Start();
        cublasStatus_t status = cublasHgemm(handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            hgemm_params.B,
            N,
            hgemm_params.A,
            K,
            &beta,
            hgemm_params.C,
            N
        );
        timer.Stop();

        if (status != CUBLAS_STATUS_SUCCESS)
        {
            throw std::runtime_error("cuBLAS kernel failed");
        }
    }
    CUDA_CHECK(cudaMemcpy(hgemm_params.D, hgemm_params.C, M * N * sizeof(half), cudaMemcpyDeviceToDevice));
    double gflops_per_sec = timer.logKernelStats(M, N, K);
    std::cout << "cuBLAS: " << gflops_per_sec << " GFLOPS/sec for " << M << "x" << N << "x" << K << std::endl;
}