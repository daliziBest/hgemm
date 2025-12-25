#ifndef BM_DIM
#define BM_DIM 256
#endif

#ifndef BN_DIM
#define BN_DIM 128
#endif

#ifndef BK_DIM
#define BK_DIM 64
#endif

#ifndef WARPS_PER_BLOCK_M
#define WARPS_PER_BLOCK_M 4
#endif

#ifndef WARPS_PER_BLOCK_N
#define WARPS_PER_BLOCK_N 2
#endif

#ifndef WARPS_PER_BLOCK_K
#define WARPS_PER_BLOCK_K 2
#endif

#include <cuda_fp16.h>
#include <mma.h>


#include "host_utils.h"
#include "device_utils.cuh"


template <uint32_t BM,
uint32_t BN,
uint32_t BK,
uint32_t WM,
uint32_t WN,
uint32_t WK,
uint32_t NUM_THREADS>
__launch_bounds__(NUM_THREADS)  // 编译期间确定线程块大小可以告诉编译器优化
__global__ void
kernel_5(
  half* A,
  half* B,
  half* C,
  half* D,
  const float alpha,
  const float beta,
  const uint32_t M,
  const uint32_t N,
  const uint32_t K)
{
    const uint32_t block_m = blockIdx.y;
    const uint32_t block_n = blockIdx.x;
    const uint32_t warp_m = threadIdx.y;
    const uint32_t warp_n = threadIdx.x / 32;
    const uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    const uint32_t lane_id = threadIdx.x % 32;


    extern __shared__ half shmem[];
    // https://docs.nvidia.com/cuda/cuda-c-programming-guide/#cvta-generic-to-shared
    uint32_t A_block_smem = __cvta_generic_to_shared(shmem);
    uint32_t B_block_smem = A_block_smem + BM * BK * sizeof(half);
    

    const uint32_t MMA_M = 16;
    const uint32_t MMA_N = 8;
    const uint32_t MMA_K = 8;

    const uint32_t mma_tiles_per_warp_k = WK / MMA_K;
    const uint32_t mma_tiles_per_warp_m = WM / MMA_M;
    const uint32_t mma_tiles_per_warp_n = WN / MMA_N;
    
    // ncu可以看到cublas底层用的HMMA.1688.FP16，说明tensor core累加器C/D用的fp16，我们这里保持一致
    uint32_t acc_register[mma_tiles_per_warp_m][mma_tiles_per_warp_n][2];  
    uint32_t A_register[mma_tiles_per_warp_m][mma_tiles_per_warp_k][2];
    uint32_t B_register[mma_tiles_per_warp_k][mma_tiles_per_warp_n];

    // reinterpret_cast强转引用或者指针
    half (&acc_register_) [mma_tiles_per_warp_m][mma_tiles_per_warp_n][4] = reinterpret_cast<half(&)[mma_tiles_per_warp_m][mma_tiles_per_warp_n][4]>(acc_register);
    for (uint32_t mma_m = 0; mma_m < mma_tiles_per_warp_m; mma_m++)
    {
        for (uint32_t mma_n = 0; mma_n < mma_tiles_per_warp_n; mma_n++)
        {
            acc_register_[mma_m][mma_n][0] = 0;
            acc_register_[mma_m][mma_n][1] = 0;
            acc_register_[mma_m][mma_n][2] = 0;
            acc_register_[mma_m][mma_n][3] = 0;
        }
    }

    
    const uint32_t num_block_tiles_k = K / BK;
    const uint32_t warp_tiles_per_block_k = BK / WK;

    const uint32_t Agmem_stride = K;
    const uint32_t Bgmem_stride = N;
    const uint32_t CDgmem_stride = N;
    half* A_block_gmem = A + (block_m * BM * Agmem_stride);
    half* B_block_gmem = B + (block_n * BN);

    tileMemcpyVecSwizzle<BM, BK, NUM_THREADS>(A_block_gmem, cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(A_block_smem, 0), K, tid);
    tileMemcpyVecSwizzle<BK, BN, NUM_THREADS>(B_block_gmem, cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(B_block_smem, 0), N, tid);
    float4 A_register_from_gmem[BM * BK / (NUM_THREADS * 8)];
    float4 B_register_from_gmem[BK * BN / (NUM_THREADS * 8)];

    for (uint32_t block_k = 0; block_k < num_block_tiles_k; block_k++)
    {
        __syncthreads();
        // gmem->register
        if (block_k < num_block_tiles_k - 1) {
            A_block_gmem += BK;
            B_block_gmem += BK * Bgmem_stride;
            gmem2rmem_block<BM * BK / (NUM_THREADS * 8), NUM_THREADS / (BK / 8), BK / 8>(reinterpret_cast<float4*>(A_block_gmem), A_register_from_gmem, K / 8, tid);
            gmem2rmem_block<BK * BN / (NUM_THREADS * 8), NUM_THREADS / (BN / 8), BN / 8>(reinterpret_cast<float4*>(B_block_gmem), B_register_from_gmem, N / 8, tid);
        }
        // compute on smem
        uint32_t A_warp_k_offset = (warp_m * WM * BK) * sizeof(half); 
        uint32_t B_warp_k_offset = (warp_n * WN) * sizeof(half);
        for (uint32_t warp_k = 0; warp_k < warp_tiles_per_block_k; warp_k++)
        {
            // https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-ldmatrix
            for (uint32_t mma_m = 0; mma_m < mma_tiles_per_warp_m; mma_m++)
            {
                for (uint32_t mma_k = 0; mma_k < mma_tiles_per_warp_k; mma_k++)
                {
                    const uint32_t row_offset = mma_m * MMA_M + lane_id % 16;
                    const uint32_t col_offset = mma_k * MMA_K;
                    const uint32_t addr = cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(A_block_smem, block_k) + swizzle<BK * sizeof(half)>(A_warp_k_offset + (row_offset * BK + col_offset) * sizeof(half));
                    asm volatile (
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16"
                        "{%0, %1}, [%2];"
                        : "=r"(A_register[mma_m][mma_k][0]), "=r"(A_register[mma_m][mma_k][1])
                        : "r"(addr)
                    );
                }
            }
            A_warp_k_offset += WK * sizeof(half);

            
            for (uint32_t mma_k = 0; mma_k < mma_tiles_per_warp_k; mma_k++)
            {
                for (uint32_t mma_n = 0; mma_n < mma_tiles_per_warp_n; mma_n++)
                {
                    const uint32_t row_offset = mma_k * MMA_K + lane_id % 8;
                    const uint32_t col_offset = mma_n * MMA_N;
                    const uint32_t addr = cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(B_block_smem, block_k) + swizzle<BN * sizeof(half)>(B_warp_k_offset + (row_offset * BN + col_offset) * sizeof(half));
                    asm volatile (
                        "ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 "
                        "{%0}, [%1];"
                        : "=r"(B_register[mma_k][mma_n])
                        : "r"(addr)
                    );
                }
            }
            B_warp_k_offset += WK * BN * sizeof(half);


            // 进行mma计算 https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma          
            for (uint32_t mma_m = 0; mma_m < mma_tiles_per_warp_m; mma_m++)
            {
                for (uint32_t mma_n = 0; mma_n < mma_tiles_per_warp_n; mma_n++)
                {
                    for (uint32_t mma_k = 0; mma_k < mma_tiles_per_warp_k; mma_k++)
                    {
                        asm volatile (
                        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16"
                        "{%0, %1}, "
                        "{%2, %3}, "
                        "{%4}, "
                        "{%5, %6};"
                        : "=r"(acc_register[mma_m][mma_n][0]), "=r"(acc_register[mma_m][mma_n][1])
                        : "r"(A_register[mma_m][mma_k][0]), "r"(A_register[mma_m][mma_k][1]),
                          "r"(B_register[mma_k][mma_n]),
                          "r"(acc_register[mma_m][mma_n][0]), "r"(acc_register[mma_m][mma_n][1])
                        );
                    }
                }
            }
        }
        __syncthreads();

        // rmem to smem
        rmem2smem_block<BM * BK / (NUM_THREADS * 8), NUM_THREADS / (BK / 8), BK / 8>(A_register_from_gmem, cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(A_block_smem, block_k + 1), tid);
        rmem2smem_block<BK * BN / (NUM_THREADS * 8), NUM_THREADS / (BN / 8), BN / 8>(B_register_from_gmem, cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(B_block_smem, block_k + 1), tid);       
    }

    // load C from gmem to C_register, scale C_register by beta and add to acc_register, and write acc_register to D
    half alpha_ = __float2half(alpha);
    half beta_ = __float2half(beta);
    uint32_t C_register[mma_tiles_per_warp_m][mma_tiles_per_warp_n][2];
    half (&C_register_) [mma_tiles_per_warp_m][mma_tiles_per_warp_n][4] = reinterpret_cast<half(&)[mma_tiles_per_warp_m][mma_tiles_per_warp_n][4]>(C_register);

    for (uint32_t mma_m = 0; mma_m < mma_tiles_per_warp_m; mma_m++)
    {
        for (uint32_t mma_n = 0; mma_n < mma_tiles_per_warp_n; mma_n++)
        { 
            uint32_t row_offset = block_m * BM + warp_m * WM + mma_m * MMA_M;
            uint32_t col_offset = block_n * BN + warp_n * WN + mma_n * MMA_N;

            half* C_mma_tile = C + (row_offset * CDgmem_stride + col_offset);
            gmem2rmem_m16n8(C_mma_tile, C_register[mma_m][mma_n], CDgmem_stride, lane_id);
            
            acc_register_[mma_m][mma_n][0] = acc_register_[mma_m][mma_n][0] * alpha_ + C_register_[mma_m][mma_n][0] * beta_;
            acc_register_[mma_m][mma_n][1] = acc_register_[mma_m][mma_n][1] * alpha_ + C_register_[mma_m][mma_n][1] * beta_;
            acc_register_[mma_m][mma_n][2] = acc_register_[mma_m][mma_n][2] * alpha_ + C_register_[mma_m][mma_n][2] * beta_;
            acc_register_[mma_m][mma_n][3] = acc_register_[mma_m][mma_n][3] * alpha_ + C_register_[mma_m][mma_n][3] * beta_;

            half* D_mma_tile = D + (row_offset * CDgmem_stride + col_offset);
            rmem2gmem_m16n8(D_mma_tile, acc_register[mma_m][mma_n], CDgmem_stride, lane_id);
        }
    }
}

// grid and block 2D布局代码简单
void kernel_5_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs = 10)
{
    const uint32_t M = hgemm_params.M;
    const uint32_t N = hgemm_params.N;
    const uint32_t K = hgemm_params.K;
    
    const uint32_t WARP_SIZE = 32;
    const uint32_t BlocksY = M / BM_DIM;
    const uint32_t BlocksX = N / BN_DIM;
    const uint32_t ThreadsY = WARPS_PER_BLOCK_M;
    const uint32_t ThreadsX = WARP_SIZE * WARPS_PER_BLOCK_N;
    dim3 gridDim(BlocksX, BlocksY);
    dim3 blockDim(ThreadsX, ThreadsY);
    const uint32_t shmem_bytes = (BM_DIM * BK_DIM + BK_DIM * BN_DIM) * sizeof(half) * 2;


    const uint32_t WM = BM_DIM / WARPS_PER_BLOCK_M;
    const uint32_t WN = BN_DIM / WARPS_PER_BLOCK_N;
    const uint32_t WK = BK_DIM / WARPS_PER_BLOCK_K;

    const uint32_t NumThreads = ThreadsY * ThreadsX;
    
    auto kernel = kernel_5<BM_DIM, BN_DIM, BK_DIM, WM, WN, WK, NumThreads>;
    if (shmem_bytes > 48000) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_bytes)); 
    }

    for (int i = 0; i < num_runs; i++)
    {
        timer.Start();
        kernel<<<gridDim, blockDim, shmem_bytes>>>(
            hgemm_params.A,
            hgemm_params.B,
            hgemm_params.C,
            hgemm_params.D,
            hgemm_params.alpha,
            hgemm_params.beta,
            M,
            N,
            K
        );
        timer.Stop();
    }
    double gflops_per_sec = timer.logKernelStats(M, N, K);
    std::cout << timer.kernelName << " " << gflops_per_sec << " GFLOPS/sec for " << M << "x" << N << "x" << K << std::endl;
    CUDA_CHECK(cudaGetLastError());
}


