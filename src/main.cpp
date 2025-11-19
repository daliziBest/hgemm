#include <assert.h>
#include <iostream>

#include "host_utils.h"

void cublas_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs);
void kernel_1_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs);

int main(int argc, char **argv) {
  if (argc != 6) {
    std::cerr << "Usage: " << argv[0] << " kernel_id num_iterations M N K"
              << std::endl;
    return 1;
  }

  const uint32_t kernel_id = std::stoi(argv[1]);
  std::string kernel_name = "kernel_" + std::to_string(kernel_id);
  const uint32_t num_iterations = std::stoi(argv[2]);
  const uint32_t M = std::stoi(argv[3]);
  const uint32_t N = std::stoi(argv[4]);
  const uint32_t K = std::stoi(argv[5]);

  KernelTimer timer(kernel_name);
  auto hgemm_params = hgemm_setup(M, N, K);

  assert(kernel_id != 99 && hgemm_verify(hgemm_params));
  
  switch (kernel_id) {
    case 1:
      kernel_1_launch(hgemm_params, timer, num_iterations);
      break;
    case 99:
      cublas_launch(hgemm_params, timer, num_iterations);
      break;
  }

  return 0;
}