#ifndef BM_DIM
#define BM_DIM 128
#endif

#ifndef BN_DIM
#define BN_DIM 128
#endif

#ifndef BK_DIM
#define BK_DIM 32
#endif

#ifndef WARPS_PER_BLOCK_M
#define WARPS_PER_BLOCK_M 2
#endif

#ifndef WARPS_PER_BLOCK_N
#define WARPS_PER_BLOCK_N 2
#endif

#ifndef WARPS_PER_BLOCK_K
#define WARPS_PER_BLOCK_K 1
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
kernel_7(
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
    

    constexpr uint32_t MMA_M = 16;
    constexpr uint32_t MMA_N = 8;
    constexpr uint32_t MMA_K = 8;

    constexpr uint32_t mma_tiles_per_warp_k = WK / MMA_K;
    constexpr uint32_t mma_tiles_per_warp_m = WM / MMA_M;
    constexpr uint32_t mma_tiles_per_warp_n = WN / MMA_N;
    
    // 换用cublasGemmEx接口，累加器用fp32
    float4 acc_register[mma_tiles_per_warp_m][mma_tiles_per_warp_n];  
    uint32_t A_register[mma_tiles_per_warp_m][mma_tiles_per_warp_k][2];
    uint32_t B_register[mma_tiles_per_warp_k][mma_tiles_per_warp_n];

    for (uint32_t mma_m = 0; mma_m < mma_tiles_per_warp_m; mma_m++)
    {
        for (uint32_t mma_n = 0; mma_n < mma_tiles_per_warp_n; mma_n++)
        {
            acc_register[mma_m][mma_n] = make_float4(0, 0, 0, 0);
        }
    }

    
    const uint32_t num_block_tiles_k = K / BK;
    constexpr uint32_t warp_tiles_per_block_k = BK / WK;

    const uint32_t Agmem_stride = K;
    const uint32_t Bgmem_stride = N;
    const uint32_t CDgmem_stride = N;
    half* A_block_gmem = A + (block_m * BM * Agmem_stride);
    half* B_block_gmem = B + (block_n * BN);

    tileMemcpyVecSwizzle<BM, BK, NUM_THREADS>(A_block_gmem, cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(A_block_smem, 0), K, tid);
    tileMemcpyVecSwizzle<BK, BN, NUM_THREADS>(B_block_gmem, cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(B_block_smem, 0), N, tid);
    
    {   // 限定A_register_from_gmem生命期
        float4 A_register_from_gmem[BM * BK / (NUM_THREADS * 8)];
        float4 B_register_from_gmem[BK * BN / (NUM_THREADS * 8)];


        uint32_t a_row_offset = lane_id % 16;
        uint32_t a_col_offset = lane_id / 16 * 8;
        uint32_t a_swizzle_offset = swizzle<BK * sizeof(half)>((warp_m * WM * BK) * sizeof(half) + (a_row_offset * BK + a_col_offset) * sizeof(half));
        uint32_t b_row_offset = lane_id % 8;
        uint32_t b_col_offset = lane_id / 8 * 8;
        uint32_t b_swizzle_offset = swizzle<BN * sizeof(half)>((warp_n * WN) * sizeof(half) + (b_row_offset * BN + b_col_offset) * sizeof(half));
        for (uint32_t block_k = 0; block_k < num_block_tiles_k - 1; block_k++)
        {
            __syncthreads();
            // gmem->register
            A_block_gmem += BK;
            B_block_gmem += BK * Bgmem_stride;
            gmem2rmem_block<BM * BK / (NUM_THREADS * 8), NUM_THREADS / (BK / 8), BK / 8>(reinterpret_cast<float4*>(A_block_gmem), A_register_from_gmem, K / 8, tid);
            gmem2rmem_block<BK * BN / (NUM_THREADS * 8), NUM_THREADS / (BN / 8), BN / 8>(reinterpret_cast<float4*>(B_block_gmem), B_register_from_gmem, N / 8, tid);

            // compute on smem
            // uint32_t A_warp_k_offset = (warp_m * WM * BK) * sizeof(half); 
            // uint32_t B_warp_k_offset = (warp_n * WN) * sizeof(half);
            
            // https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-ldmatrix
            // optimize A swizzle index calculation, 目前只能定制化处理，手动展开 64*32   8*4个 88tile
            // ldmatrix改为x4
            // 其实蛮简单，一次处理2 * 2个 88tile，向右循环一次，向下循环4次
            // https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-ldmatrix
            assert(BK == 32);
            assert(mma_tiles_per_warp_m == 4);
            assert(mma_tiles_per_warp_k == 4);
            
            uint32_t smem_base = cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(A_block_smem, block_k);
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(A_register[0][0][0]), "=r"(A_register[0][0][1]), "=r"(A_register[0][1][0]), "=r"(A_register[0][1][1])
                : "r"(smem_base + a_swizzle_offset)
            );
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(A_register[0][2][0]), "=r"(A_register[0][2][1]), "=r"(A_register[0][3][0]), "=r"(A_register[0][3][1])
                : "r"(smem_base + a_swizzle_offset ^ 0b100000)
            );
            a_swizzle_offset += 16 * BK * sizeof(half);
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(A_register[1][0][0]), "=r"(A_register[1][0][1]), "=r"(A_register[1][1][0]), "=r"(A_register[1][1][1])
                : "r"(smem_base + a_swizzle_offset)
            );
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(A_register[1][2][0]), "=r"(A_register[1][2][1]), "=r"(A_register[1][3][0]), "=r"(A_register[1][3][1])
                : "r"(smem_base + a_swizzle_offset ^ 0b100000)
            );
            a_swizzle_offset += 16 * BK * sizeof(half);
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(A_register[2][0][0]), "=r"(A_register[2][0][1]), "=r"(A_register[2][1][0]), "=r"(A_register[2][1][1])
                : "r"(smem_base + a_swizzle_offset)
            );
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(A_register[2][2][0]), "=r"(A_register[2][2][1]), "=r"(A_register[2][3][0]), "=r"(A_register[2][3][1])
                : "r"(smem_base + a_swizzle_offset ^ 0b100000)
            );
            a_swizzle_offset += 16 * BK * sizeof(half);
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(A_register[3][0][0]), "=r"(A_register[3][0][1]), "=r"(A_register[3][1][0]), "=r"(A_register[3][1][1])
                : "r"(smem_base + a_swizzle_offset)
            );
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(A_register[3][2][0]), "=r"(A_register[3][2][1]), "=r"(A_register[3][3][0]), "=r"(A_register[3][3][1])
                : "r"(smem_base + a_swizzle_offset ^ 0b100000)
            );
            a_swizzle_offset -= 48 * BK * sizeof(half);

            // optimize B swizzle index calculation, 目前只能定制化处理，手动展开 32*64   4*8个 88tile
            // ldmatrix改为x4
            // 很简单，一次处理1 * 4个 88tile，向右循环一次，向下循环4次
            assert(BN == 128);
            assert(mma_tiles_per_warp_k == 4);
            assert(mma_tiles_per_warp_n == 8);
            
            smem_base = cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(B_block_smem, block_k);
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(B_register[0][0]), "=r"(B_register[0][1]), "=r"(B_register[0][2]), "=r"(B_register[0][3])
                : "r"(smem_base + b_swizzle_offset)
            );
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(B_register[0][4]), "=r"(B_register[0][5]), "=r"(B_register[0][6]), "=r"(B_register[0][7])
                : "r"(smem_base + b_swizzle_offset ^ 0b1000000)
            );
            b_swizzle_offset += 8 * BN * sizeof(half);
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(B_register[1][0]), "=r"(B_register[1][1]), "=r"(B_register[1][2]), "=r"(B_register[1][3])
                : "r"(smem_base + b_swizzle_offset)
            );
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(B_register[1][4]), "=r"(B_register[1][5]), "=r"(B_register[1][6]), "=r"(B_register[1][7])
                : "r"(smem_base + b_swizzle_offset ^ 0b1000000)
            );
            b_swizzle_offset += 8 * BN * sizeof(half);
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(B_register[2][0]), "=r"(B_register[2][1]), "=r"(B_register[2][2]), "=r"(B_register[2][3])
                : "r"(smem_base + b_swizzle_offset)
            );
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(B_register[2][4]), "=r"(B_register[2][5]), "=r"(B_register[2][6]), "=r"(B_register[2][7])
                : "r"(smem_base + b_swizzle_offset ^ 0b1000000)
            );
            b_swizzle_offset += 8 * BN * sizeof(half);
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(B_register[3][0]), "=r"(B_register[3][1]), "=r"(B_register[3][2]), "=r"(B_register[3][3])
                : "r"(smem_base + b_swizzle_offset)
            );
            asm volatile (
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                "{%0, %1, %2, %3}, [%4];"
                : "=r"(B_register[3][4]), "=r"(B_register[3][5]), "=r"(B_register[3][6]), "=r"(B_register[3][7])
                : "r"(smem_base + b_swizzle_offset ^ 0b1000000)
            );
            b_swizzle_offset -= 24 * BN * sizeof(half);



            // 进行mma计算 https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma   
            // k移到外层循环，防止内层指令间有依赖  
            for (uint32_t mma_k = 0; mma_k < mma_tiles_per_warp_k; mma_k++)
            {  
                for (uint32_t mma_m = 0; mma_m < mma_tiles_per_warp_m; mma_m++)
                {
                    for (uint32_t mma_n = 0; mma_n < mma_tiles_per_warp_n; mma_n++)
                    {
                        asm volatile (
                        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
                        "{%0, %1, %2, %3}, "
                        "{%4, %5}, "
                        "{%6}, "
                        "{%7, %8, %9, %10};"
                        : "=f"(acc_register[mma_m][mma_n].x), "=f"(acc_register[mma_m][mma_n].y), "=f"(acc_register[mma_m][mma_n].z), "=f"(acc_register[mma_m][mma_n].w)
                        : "r"(A_register[mma_m][mma_k][0]), "r"(A_register[mma_m][mma_k][1]),
                        "r"(B_register[mma_k][mma_n]),
                        "f"(acc_register[mma_m][mma_n].x), "f"(acc_register[mma_m][mma_n].y), "f"(acc_register[mma_m][mma_n].z), "f"(acc_register[mma_m][mma_n].w)
                        );
                    }
                }
            }
            

            // rmem to smem
            rmem2smem_block<BM * BK / (NUM_THREADS * 8), NUM_THREADS / (BK / 8), BK / 8>(A_register_from_gmem, cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(A_block_smem, block_k + 1), tid);
            rmem2smem_block<BK * BN / (NUM_THREADS * 8), NUM_THREADS / (BN / 8), BN / 8>(B_register_from_gmem, cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(B_block_smem, block_k + 1), tid);       
        }
    }

    __syncthreads();
    // load C from gmem to C_register, scale C_register by beta and add to acc_register, and write acc_register to D
    uint32_t C_register[mma_tiles_per_warp_m][mma_tiles_per_warp_n][2];
    half (&C_register_) [mma_tiles_per_warp_m][mma_tiles_per_warp_n][4] = reinterpret_cast<half(&)[mma_tiles_per_warp_m][mma_tiles_per_warp_n][4]>(C_register);
    for (uint32_t mma_m = 0; mma_m < mma_tiles_per_warp_m * 2; mma_m++)
    {
        for (uint32_t mma_n = 0; mma_n < mma_tiles_per_warp_n; mma_n++)
        { 
            uint32_t row_offset = block_m * BM + warp_m * WM + mma_m * MMA_M;
            uint32_t col_offset = block_n * BN + warp_n * WN + mma_n * MMA_N;

            half* C_mma_tile = C + (row_offset * CDgmem_stride + col_offset);
            gmem2rmem_m16n8(C_mma_tile, C_register[mma_m][mma_n], CDgmem_stride, lane_id);
        }
    }



    // compute on smem 
    uint32_t A_warp_k_offset = (warp_m * WM * BK) * sizeof(half); 
    uint32_t B_warp_k_offset = (warp_n * WN) * sizeof(half);
    for (uint32_t warp_k = 0; warp_k < warp_tiles_per_block_k; warp_k++)
    {
        // https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-ldmatrix
        // optimize A swizzle index calculation, 目前只能定制化处理，手动展开 64*32   8*4个 88tile
        // ldmatrix改为x4
        // 其实蛮简单，一次处理2 * 2个 88tile，向右循环一次，向下循环4次
        // https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-ldmatrix
        assert(BK == 32);
        assert(mma_tiles_per_warp_m == 4);
        assert(mma_tiles_per_warp_k == 4);
        uint32_t row_offset = lane_id % 16;
        uint32_t col_offset = lane_id / 16 * 8;
        uint32_t swizzle_offset = swizzle<BK * sizeof(half)>(A_warp_k_offset + (row_offset * BK + col_offset) * sizeof(half));
        uint32_t smem_base = cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(A_block_smem, num_block_tiles_k - 1);
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(A_register[0][0][0]), "=r"(A_register[0][0][1]), "=r"(A_register[0][1][0]), "=r"(A_register[0][1][1])
            : "r"(smem_base + swizzle_offset)
        );
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(A_register[0][2][0]), "=r"(A_register[0][2][1]), "=r"(A_register[0][3][0]), "=r"(A_register[0][3][1])
            : "r"(smem_base + swizzle_offset ^ 0b100000)
        );
        swizzle_offset += 16 * BK * sizeof(half);
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(A_register[1][0][0]), "=r"(A_register[1][0][1]), "=r"(A_register[1][1][0]), "=r"(A_register[1][1][1])
            : "r"(smem_base + swizzle_offset)
        );
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(A_register[1][2][0]), "=r"(A_register[1][2][1]), "=r"(A_register[1][3][0]), "=r"(A_register[1][3][1])
            : "r"(smem_base + swizzle_offset ^ 0b100000)
        );
        swizzle_offset += 16 * BK * sizeof(half);
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(A_register[2][0][0]), "=r"(A_register[2][0][1]), "=r"(A_register[2][1][0]), "=r"(A_register[2][1][1])
            : "r"(smem_base + swizzle_offset)
        );
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(A_register[2][2][0]), "=r"(A_register[2][2][1]), "=r"(A_register[2][3][0]), "=r"(A_register[2][3][1])
            : "r"(smem_base + swizzle_offset ^ 0b100000)
        );
        swizzle_offset += 16 * BK * sizeof(half);
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(A_register[3][0][0]), "=r"(A_register[3][0][1]), "=r"(A_register[3][1][0]), "=r"(A_register[3][1][1])
            : "r"(smem_base + swizzle_offset)
        );
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(A_register[3][2][0]), "=r"(A_register[3][2][1]), "=r"(A_register[3][3][0]), "=r"(A_register[3][3][1])
            : "r"(smem_base + swizzle_offset ^ 0b100000)
        );
        A_warp_k_offset += WK * sizeof(half);

        // optimize B swizzle index calculation, 目前只能定制化处理，手动展开 32*64   4*8个 88tile
        // ldmatrix改为x4
        // 很简单，一次处理1 * 4个 88tile，向右循环一次，向下循环4次
        assert(BN == 128);
        assert(mma_tiles_per_warp_k == 4);
        assert(mma_tiles_per_warp_n == 8);
        row_offset = lane_id % 8;
        col_offset = lane_id / 8 * 8;
        swizzle_offset = swizzle<BN * sizeof(half)>(B_warp_k_offset + (row_offset * BN + col_offset) * sizeof(half));
        smem_base = cal_smem_addr<(BM * BK + BK * BN) * sizeof(half)>(B_block_smem, num_block_tiles_k - 1);
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(B_register[0][0]), "=r"(B_register[0][1]), "=r"(B_register[0][2]), "=r"(B_register[0][3])
            : "r"(smem_base + swizzle_offset)
        );
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(B_register[0][4]), "=r"(B_register[0][5]), "=r"(B_register[0][6]), "=r"(B_register[0][7])
            : "r"(smem_base + swizzle_offset ^ 0b1000000)
        );
        swizzle_offset += 8 * BN * sizeof(half);
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(B_register[1][0]), "=r"(B_register[1][1]), "=r"(B_register[1][2]), "=r"(B_register[1][3])
            : "r"(smem_base + swizzle_offset)
        );
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(B_register[1][4]), "=r"(B_register[1][5]), "=r"(B_register[1][6]), "=r"(B_register[1][7])
            : "r"(smem_base + swizzle_offset ^ 0b1000000)
        );
        swizzle_offset += 8 * BN * sizeof(half);
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(B_register[2][0]), "=r"(B_register[2][1]), "=r"(B_register[2][2]), "=r"(B_register[2][3])
            : "r"(smem_base + swizzle_offset)
        );
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(B_register[2][4]), "=r"(B_register[2][5]), "=r"(B_register[2][6]), "=r"(B_register[2][7])
            : "r"(smem_base + swizzle_offset ^ 0b1000000)
        );
        swizzle_offset += 8 * BN * sizeof(half);
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(B_register[3][0]), "=r"(B_register[3][1]), "=r"(B_register[3][2]), "=r"(B_register[3][3])
            : "r"(smem_base + swizzle_offset)
        );
        asm volatile (
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
            "{%0, %1, %2, %3}, [%4];"
            : "=r"(B_register[3][4]), "=r"(B_register[3][5]), "=r"(B_register[3][6]), "=r"(B_register[3][7])
            : "r"(smem_base + swizzle_offset ^ 0b1000000)
        );
        B_warp_k_offset += WK * BN * sizeof(half);



        // 进行mma计算 https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma   
        // k移到外层循环，防止内层指令间有依赖  
        for (uint32_t mma_k = 0; mma_k < mma_tiles_per_warp_k; mma_k++)
        {  
            for (uint32_t mma_m = 0; mma_m < mma_tiles_per_warp_m; mma_m++)
            {
                for (uint32_t mma_n = 0; mma_n < mma_tiles_per_warp_n; mma_n++)
                {
                    asm volatile (
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"
                    "{%0, %1, %2, %3}, "
                    "{%4, %5}, "
                    "{%6}, "
                    "{%7, %8, %9, %10};"
                    : "=f"(acc_register[mma_m][mma_n].x), "=f"(acc_register[mma_m][mma_n].y), "=f"(acc_register[mma_m][mma_n].z), "=f"(acc_register[mma_m][mma_n].w)
                    : "r"(A_register[mma_m][mma_k][0]), "r"(A_register[mma_m][mma_k][1]),
                    "r"(B_register[mma_k][mma_n]),
                    "f"(acc_register[mma_m][mma_n].x), "f"(acc_register[mma_m][mma_n].y), "f"(acc_register[mma_m][mma_n].z), "f"(acc_register[mma_m][mma_n].w)
                    );
                }
            }
        }
    }


    

    for (uint32_t mma_m = 0; mma_m < mma_tiles_per_warp_m; mma_m++)
    {
        for (uint32_t mma_n = 0; mma_n < mma_tiles_per_warp_n; mma_n++)
        { 
            uint32_t row_offset = block_m * BM + warp_m * WM + mma_m * MMA_M;
            uint32_t col_offset = block_n * BN + warp_n * WN + mma_n * MMA_N;

            
            acc_register[mma_m][mma_n].x = acc_register[mma_m][mma_n].x * alpha + __half2float(C_register_[mma_m][mma_n][0]) * beta;
            acc_register[mma_m][mma_n].y = acc_register[mma_m][mma_n].y * alpha + __half2float(C_register_[mma_m][mma_n][1]) * beta;
            acc_register[mma_m][mma_n].z = acc_register[mma_m][mma_n].z * alpha + __half2float(C_register_[mma_m][mma_n][2]) * beta;
            acc_register[mma_m][mma_n].w = acc_register[mma_m][mma_n].w * alpha + __half2float(C_register_[mma_m][mma_n][3]) * beta;

            half* D_mma_tile = D + (row_offset * CDgmem_stride + col_offset);
            rmem2gmem_m16n8(D_mma_tile, reinterpret_cast<float(&)[4]>(acc_register[mma_m][mma_n]), CDgmem_stride, lane_id);
        }
    }
}

// grid and block 2D布局代码简单
void kernel_7_launch(HgemmParams hgemm_params, KernelTimer& timer, const uint32_t num_runs = 10)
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
    
    auto kernel = kernel_7<BM_DIM, BN_DIM, BK_DIM, WM, WN, WK, NumThreads>;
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
    std::cout << "kernel7" << " " << gflops_per_sec << " GFLOPS/sec for " << M << "x" << N << "x" << K << std::endl;
    CUDA_CHECK(cudaGetLastError());
}


