#include <torch/extension.h>
#include <cuda_fp16.h>

#include "host_utils.h"

// C++接口和对应函数声明
using HgemmFn = void(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs);

HgemmFn kernel_1_launch;
HgemmFn kernel_2_launch;
HgemmFn kernel_3_launch;
HgemmFn kernel_4_launch;
HgemmFn kernel_5_launch;   




// 包装函数  f(A, B, C, D)
// 为了复用，这里使用模板
template<HgemmFn hgemm>
at::Tensor hgemm_wrapper(
  at::Tensor& A,
  at::Tensor& B,
  at::Tensor& C
) {
  uint32_t M = A.size(0);
  uint32_t K = A.size(1);
  uint32_t N = B.size(1);

  auto A_ptr = reinterpret_cast<half *>(A.data_ptr());
  auto B_ptr = reinterpret_cast<half *>(B.data_ptr());
  auto C_ptr = reinterpret_cast<half *>(C.data_ptr());

  at::Tensor D = at::empty_like(C);   // O(1)
  auto D_ptr = reinterpret_cast<half *>(D.data_ptr());
  
  KernelTimer timer("");

  hgemm({A_ptr, B_ptr, C_ptr, D_ptr, 0.7f, 0.3f, M, N, K, nullptr, nullptr, nullptr, nullptr}, timer, 1);
  return D;
}


// 绑定
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hgemm_v1", &hgemm_wrapper<kernel_1_launch>);
  m.def("hgemm_v2", &hgemm_wrapper<kernel_2_launch>);
  m.def("hgemm_v3", &hgemm_wrapper<kernel_3_launch>);
  m.def("hgemm_v4", &hgemm_wrapper<kernel_4_launch>);
  m.def("hgemm_v5", &hgemm_wrapper<kernel_5_launch>);
}