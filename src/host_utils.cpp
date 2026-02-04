#include "host_utils.h"
#include "kernel_launch.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>


half rand_half(float LO, float HI) {
  float r = LO + static_cast<float>(rand()) / (static_cast<float>(RAND_MAX) / (HI - LO));
  // https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/struct____half.html#_CPPv4N6__halfaSEKf
  return r;
}


HgemmParams hgemm_setup(uint32_t M, uint32_t N, uint32_t K, float alpha , float beta) {
  half *A, *B, *C, *D;
  A = (half *)malloc(M * K * sizeof(half));
  B = (half *)malloc(K * N * sizeof(half));
  C = (half *)malloc(M * N * sizeof(half));
  D = (half *)malloc(M * N * sizeof(half));

  half *dev_A, *dev_B, *dev_C, *dev_D;
  CUDA_CHECK(cudaMalloc((void **)&dev_A, M * K * sizeof(half)));
  CUDA_CHECK(cudaMalloc((void **)&dev_B, K * N * sizeof(half)));
  CUDA_CHECK(cudaMalloc((void **)&dev_C, M * N * sizeof(half)));
  CUDA_CHECK(cudaMalloc((void **)&dev_D, M * N * sizeof(half)));

  srand(1234);
  for (int i = 0; i < M * N; i++) {
    C[i] = rand_half(); // [-1,1]
  }
  for (int i = 0; i < K * N; i++) {
    B[i] = rand_half();
  }
  for (int i = 0; i < M * K; i++) {
    A[i] = rand_half();
  }

  CUDA_CHECK(
      cudaMemcpy(dev_A, A, M * K * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(dev_B, B, K * N * sizeof(half), cudaMemcpyHostToDevice));
  CUDA_CHECK(
      cudaMemcpy(dev_C, C, M * N * sizeof(half), cudaMemcpyHostToDevice));

  return {dev_A, dev_B, dev_C, dev_D, alpha, beta, M, N, K, A, B, C, D};
}


void hgemm_verify(HgemmParams hgemm_params)
{
    const uint32_t M = hgemm_params.M;
    const uint32_t N = hgemm_params.N;
    half *actual = (half *)malloc(M * N * sizeof(half));
    CUDA_CHECK(cudaMemcpy(actual, hgemm_params.D, M * N * sizeof(half), cudaMemcpyDeviceToHost));

    KernelTimer timer("cublas");
    cublas_launch(hgemm_params, timer, 1);
    CUDA_CHECK(cudaMemcpy(hgemm_params.host_D, hgemm_params.D, M * N * sizeof(half), cudaMemcpyDeviceToHost));
    elementwise_isclose(actual, hgemm_params.host_D, M * N);
    free(actual);
    return;
}

void elementwise_isclose(half* actual, half* expected, int size, float atol, float rtol)
{
    for (int i = 0; i < size; i++)
    {
      float a_val = __half2float(actual[i]);
      float e_val = __half2float(expected[i]);
      float diff = std::abs(a_val - e_val);
      float tolerance = atol + rtol * std::abs(e_val);
      if (diff > tolerance)
      {
          std::cerr << "Mismatch at index " << i << std::endl;
          std::cerr << "actual:" << a_val << " expected:" << e_val << std::endl;
          return;
      }
    }
    std::cout << "All elements are right" << std::endl;
    return;
}

void hgemm_free(HgemmParams hgemm_params)
{
    free(hgemm_params.host_D);
    free(hgemm_params.host_C);
    free(hgemm_params.host_B);
    free(hgemm_params.host_A);

    cudaFree(hgemm_params.D);
    cudaFree(hgemm_params.C);
    cudaFree(hgemm_params.B);
    cudaFree(hgemm_params.A);
}