#include <assert.h>
#include <iostream>

#include "host_utils.h"

void cublas_launch(DeviceHgemmParams device_hgemm_params, KernelTimer& timer, const unsigned int num_runs);



int main(int argc, char **argv) {
  if (argc != 6) {
    std::cerr << "Usage: " << argv[0] << " kernel_id num_iterations M N K"
              << std::endl;
    return 1;
  }

  const unsigned int kernel_id = std::stoi(argv[1]);
  std::string kernel_name = "kernel_" + std::to_string(kernel_id);
  const unsigned int num_iterations = std::stoi(argv[2]);
  const unsigned int M = std::stoi(argv[3]);
  const unsigned int N = std::stoi(argv[4]);
  const unsigned int K = std::stoi(argv[5]);

  KernelTimer timer(kernel_name);
  auto hgemm_params = hgemm_setup(M, N, K);
  
  switch (kernel_id) {
    case 99:
      cublas_launch(hgemm_params.device_params, timer, num_iterations);
      break;
  }

  return 0;
}