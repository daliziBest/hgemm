#pragma once

#include <cuda_runtime.h>
#include <iostream> // std::cerr
#include <cstdlib> // std::exit
#include <cuda_fp16.h>
#include <cstdint>
#include <vector>
#include <utility> // std::pair
#include <thread>
#include <chrono>
#include <numeric>  // std::accumulate


#define CUDA_CHECK(status)                                                     \
  {                                                                            \
    cudaError_t error = status;                                                \
    if (error != cudaSuccess) {                                                \
      std::cerr << "Got bad cuda status: " << cudaGetErrorString(error)        \
                << " at line: " << __LINE__                                    \
                << " in file: " << __FILE__ << std::endl;                      \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  }


struct HgemmParams {
  half *A;
  half *B;
  half *C;
  half *D;
  float alpha;
  float beta;
  uint32_t M;
  uint32_t N;
  uint32_t K;
  half *host_A;
  half *host_B;
  half *host_C;
  half *host_D;
};

struct KernelTimer // 成员默认public
{
  cudaEvent_t start;
  cudaEvent_t stop;
  std::vector<float> times;
  std::string kernelName;
  std::vector<std::pair<std::string, double>> logs; // 一轮迭代统计一次

  KernelTimer(std::string kernelName) : kernelName(kernelName) {
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
  }

  ~KernelTimer() {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
  }

  void Start() { cudaEventRecord(start, 0); }

  void Stop() {
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    float elapsed;
    cudaEventElapsedTime(&elapsed, start, stop); // ms
    times.push_back(elapsed);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  double logKernelStats(const uint32_t M, const uint32_t N,
                        const uint32_t K) {
    double avg_time_ms = getAvgTime();
    double total_flops = 2.0 * M * N * K;
    double gflops_per_sec = (total_flops) / (avg_time_ms * 1.0e6);
    times.clear();
    std::string info =
        std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
    logs.push_back(std::make_pair(info, gflops_per_sec));
    return gflops_per_sec;
  }

  double getAvgTime() {
    return std::accumulate(times.begin(), times.end(), 0.0) /
           times.size(); // accumulate根据第三个参数类型决定返回类型
  }
};


half rand_half(float LO = -1.0f, float HI = 1.0f);
HgemmParams hgemm_setup(uint32_t M, uint32_t N, uint32_t K, float alpha = 0.7, float beta = 0.3);
bool hgemm_verify(HgemmParams hgemm_params);
void host_hgemm(HgemmParams params);
bool elementwise_isclose(half* actual, half* expected, int size, float atol = 1e-3, float rtol = 1e-3);   // 浮点误差不具备交换律，累加使用fp16会造成较大误差
void hgemm_free(HgemmParams hgemm_params);