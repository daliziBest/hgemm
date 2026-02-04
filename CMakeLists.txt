cmake_minimum_required(VERSION 3.12)
project(hgemm_by_tensor_core LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)
set(CMAKE_CUDA_ARCHITECTURES 75)

add_library(kernel_launch STATIC src/host_utils.cpp src/cublas_launch.cu src/kernel1.cu src/kernel2.cu src/kernel3.cu src/kernel4.cu src/kernel5.cu src/kernel6.cu src/kernel7.cu)
target_link_libraries(kernel_launch PRIVATE CUDA::cublas CUDA::cudart)
target_compile_options(kernel_launch PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas -dlcm=cg>) # 关闭L1,仅用L2 cache
target_compile_options(kernel_launch PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)



add_executable(verify src/verify.cpp)
target_link_libraries(verify kernel_launch CUDA::cudart)

add_executable(benchmark src/benchmark.cpp)
target_link_libraries(benchmark kernel_launch CUDA::cudart)