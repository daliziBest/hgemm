#include <cublas_v2.h>
#include <cuda_fp16.h>

#include "host_utils.h"


void cublas_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs = 10)
{
    const int M = hgemm_params.M;
    const int N = hgemm_params.N;
    const int K = hgemm_params.K;

    // warmup
    cublasHandle_t handle;
    cublasCreate(&handle);
    CUDA_CHECK(cudaMemcpy(hgemm_params.D, hgemm_params.C, M * N * sizeof(half), cudaMemcpyDeviceToDevice));
    // https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmex
    // https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmalgo-t    On sm_80 and newer GPU architectures, this enumerant has no effect
    // 因为要求输入ABC矩阵均列优先，但是构造的矩阵都是行优先
    // (AB + C)^T = (AB)^T + C^T = B^T * A^T + C^T
    cublasStatus_t status = cublasGemmEx(handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &(hgemm_params.alpha),
        hgemm_params.B,
        CUDA_R_16F,
        N,
        hgemm_params.A,
        CUDA_R_16F,
        K,
        &(hgemm_params.beta),
        hgemm_params.C,
        CUDA_R_16F,
        N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT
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
        cublasStatus_t status = cublasGemmEx(handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &(hgemm_params.alpha),
            hgemm_params.B,
            CUDA_R_16F,
            N,
            hgemm_params.A,
            CUDA_R_16F,
            K,
            &(hgemm_params.beta),
            hgemm_params.C,
            CUDA_R_16F,
            N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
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