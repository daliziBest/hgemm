#include "host_utils.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

HgemmParams hgemm_setup(unsigned int M, unsigned int N, unsigned int K, float alpha , float beta) {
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

  return {{dev_A, dev_B, dev_C, dev_D, alpha, beta, M, N, K}, A, B, C, D};
}