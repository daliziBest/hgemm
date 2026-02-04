#pragma once

#include <cstdint>

#include "host_utils.h"



void cublas_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs);
void kernel_1_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs);
void kernel_2_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs);
void kernel_3_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs);
void kernel_4_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs);
void kernel_5_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs);
void kernel_6_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs);
void kernel_7_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs);
