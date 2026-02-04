#include <assert.h>
#include <iostream>

#include "host_utils.h"
#include "kernel_launch.h"



int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "Usage: " << argv[0] << " num_iterations M N K"
              << std::endl;
    return 1;
  }

  // const uint32_t kernel_id = std::stoi(argv[1]);
  // std::string kernel_name = "kernel_" + std::to_string(kernel_id);
  const uint32_t num_iterations = std::stoi(argv[1]);
  const uint32_t M = std::stoi(argv[2]);
  const uint32_t N = std::stoi(argv[3]);
  const uint32_t K = std::stoi(argv[4]);

  KernelTimer timer("");
  auto hgemm_params = hgemm_setup(M, N, K);
  

  kernel_1_launch(hgemm_params, timer, num_iterations);
  kernel_2_launch(hgemm_params, timer, num_iterations);
  kernel_3_launch(hgemm_params, timer, num_iterations);
  kernel_4_launch(hgemm_params, timer, num_iterations);
  kernel_5_launch(hgemm_params, timer, num_iterations);
  kernel_6_launch(hgemm_params, timer, num_iterations);
  kernel_7_launch(hgemm_params, timer, num_iterations);
  cublas_launch(hgemm_params, timer, num_iterations);


  hgemm_free(hgemm_params);

  return 0;
}