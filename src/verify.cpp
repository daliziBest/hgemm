#include <assert.h>
#include <iostream>

#include "host_utils.h"
#include "kernel_launch.h"



int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "Usage: " << argv[0] << " kernel_id M N K"
              << std::endl;
    return 1;
  }

  const uint32_t kernel_id = std::stoi(argv[1]);
  // std::string kernel_name = "kernel_" + std::to_string(kernel_id);
  // const uint32_t num_iterations = std::stoi(argv[1]);
  const uint32_t M = std::stoi(argv[2]);
  const uint32_t N = std::stoi(argv[3]);
  const uint32_t K = std::stoi(argv[4]);

  KernelTimer timer("");
  auto hgemm_params = hgemm_setup(M, N, K);
  
  switch (kernel_id) {
    case 99:
      cublas_launch(hgemm_params, timer, 1);
      break;
    case 1:
      kernel_1_launch(hgemm_params, timer, 1);
      break;
    case 2:
      kernel_2_launch(hgemm_params, timer, 1);
      break;
    case 3:
      kernel_3_launch(hgemm_params, timer, 1);
      break;
    case 4:
      kernel_4_launch(hgemm_params, timer, 1);
      break;
    case 5:
      kernel_5_launch(hgemm_params, timer, 1);
      break;
    case 6:
      kernel_6_launch(hgemm_params, timer, 1);
      break;
    case 7:
      kernel_7_launch(hgemm_params, timer, 1);
      break;
    default:
      std::cerr << "Invalid kernel_id: " << kernel_id << std::endl;
      return 1;
  }

  hgemm_verify(hgemm_params);

  hgemm_free(hgemm_params);

  return 0;
}