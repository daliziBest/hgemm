#pragma once

#include <cuda_fp16.h>
#include <cstdint>

// 模板函数实现必须放到头文件中
template <int DST_ROW, int DST_COL, int THREAD_SIZE>
__device__ void tileMemcpy(
    half* src,
    half* dst,
    uint32_t src_stride,
    uint32_t tid
)
{ 
    // 每个线程一次负责移动一个元素
    const int num_elems = 1;
    const int num_iters = DST_ROW * DST_COL / (THREAD_SIZE * num_elems);

    for (int iter = 0; iter < num_iters; iter++) {
        const int idx = (iter * THREAD_SIZE + tid) * num_elems;
        const int row = idx / DST_COL;
        const int col = idx % DST_COL;
        
        dst[row * DST_COL + col] = src[row * src_stride + col];
    }
}

// 声明实现分离，kernel1找不到（编入同一个库，cu隔离）
// 在.cuh中实现，kernel1 kernel2 include出现重复定义，所以必须加上__forceinline__
// 数组引用保留维度信息, 编译器会严格检查传入的实参
__device__ void  __forceinline__ gmem2rmem_m16n8(
    half* mma_tile,
    uint32_t (&reg)[2],
    uint32_t src_stride,
    uint32_t lane_id
)
{
    const uint32_t row_offset = lane_id / 4;
    const uint32_t col_offset = lane_id % 4 * 2;
    half* src = mma_tile + row_offset * src_stride + col_offset;
    reg[0] = reinterpret_cast<uint32_t*>(src)[0];
    src += 8 * src_stride;
    reg[1] = reinterpret_cast<uint32_t*>(src)[0];
}


__device__ void  __forceinline__ rmem2gmem_m16n8(
    half* mma_tile,
    float (&reg)[4],
    uint32_t dst_stride,
    uint32_t lane_id
)
{
    const uint32_t row_offset = lane_id / 4;
    const uint32_t col_offset = lane_id % 4 * 2;
    half* dst = mma_tile + row_offset * dst_stride + col_offset;
    reinterpret_cast<half2*>(dst)[0] = __floats2half2_rn(reg[0], reg[1]);
    dst += 8 * dst_stride;
    reinterpret_cast<half2*>(dst)[0] = __floats2half2_rn(reg[2], reg[3]);
}



template <int DST_ROW, int DST_COL, int THREAD_SIZE>
__device__ void tileMemcpyVec(
    half* src,
    half* dst,
    uint32_t src_stride,
    uint32_t tid
)
{ 
    // 每个线程一次负责移动8个元素, float4
    constexpr int num_elems = 8;
    constexpr int num_iters = DST_ROW * DST_COL / (THREAD_SIZE * num_elems);

    #pragma unroll
    for (int iter = 0; iter < num_iters; iter++) {
        const int idx = (iter * THREAD_SIZE + tid) * num_elems;
        const int row = idx / DST_COL;
        const int col = idx % DST_COL;
        
        reinterpret_cast<float4*>(dst + row * DST_COL + col)[0] = reinterpret_cast<float4*>(src + row * src_stride + col)[0];
    }
}

// 自动swizzle，适配多种stride 16, 32, 64, 128, 256...
// stride is bytes offset at major dimension
// index is offset in bytes
template <int STRIDE>
__device__ __forceinline__
uint32_t swizzle(uint32_t index) {
  // no need swizzling
  if constexpr (STRIDE == 16)
    return index;
  
  // row index
  uint32_t row_idx = (index / STRIDE) % 8;
  uint32_t bits_to_xor = row_idx / max(128 / STRIDE, 1);  // 32:4   64:2   128:1  256:1

  return index ^ (bits_to_xor << 4);
}


template <int DST_ROW, int DST_COL, int THREAD_SIZE>
__device__ void tileMemcpyVecSwizzle(
    half* src,
    uint32_t dst,
    uint32_t src_stride,
    uint32_t tid
)
{ 
    // 每个线程一次负责移动8个元素, float4
    constexpr int num_elems = 8;
    constexpr int num_iters = DST_ROW * DST_COL / (THREAD_SIZE * num_elems);
    constexpr int step_row = THREAD_SIZE / (DST_COL / 8);
    const int row = tid * num_elems / DST_COL;
    const int col = tid * num_elems % DST_COL;
    half* gmem_addr = src + row * src_stride + col;
    uint32_t dst_swizzle = dst + swizzle<DST_COL * sizeof(half)>((row * DST_COL + col) * sizeof(half));

    #pragma unroll
    for (int iter = 0; iter < num_iters; iter++) { 
        auto val =  reinterpret_cast<float4*>(gmem_addr)[0];
        gmem_addr += step_row * src_stride;
        // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-st-shared-memory
        asm volatile (
        "st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
        : : "r"(dst_swizzle),
            "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w)
        );
        dst_swizzle += step_row * DST_COL * sizeof(half);
    }
}

// src_stride in float4
template <int NUM_ITER, int STEP_ROW, int THREAD_NUM_PER_LINE>
__device__ void gmem2rmem_block(
    float4* src,
    float4 (&dst)[NUM_ITER],
    uint32_t src_stride_in_float4,
    int tid
)
{
    int row_offset = tid / THREAD_NUM_PER_LINE;
    int col_offset = tid % THREAD_NUM_PER_LINE;
    auto index = row_offset * src_stride_in_float4 + col_offset;
    #pragma unroll
    for (int iter = 0; iter < NUM_ITER; iter++) {
        dst[iter] = src[row_offset * src_stride_in_float4 + col_offset];
        index += STEP_ROW * src_stride_in_float4;
    }
}

// DST_COL in float4
template <int NUM_ITER, int STEP_ROW, int DST_COL>
__device__ void rmem2smem_block(
    float4 (&src)[NUM_ITER],
    uint32_t dst,
    int tid
)
{
    int row_offset = tid / DST_COL;
    int col_offset = tid % DST_COL;
    auto dst_swizzle = dst + swizzle<DST_COL * sizeof(float4)>((row_offset * DST_COL + col_offset) * sizeof(float4));
    for (int iter = 0; iter < NUM_ITER; iter++) {
        auto val = src[iter];     
        asm volatile (
        "st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
        : : "r"(dst_swizzle),
            "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w)
        );
        // row_offset += STEP_ROW;
        dst_swizzle += STEP_ROW * DST_COL * sizeof(float4);
    }
}

template <uint32_t MEM_OFFSET>
__device__ __forceinline__
uint32_t cal_smem_addr(
    uint32_t addr,
    uint32_t iter
)
{
    return addr + (iter % 2) * MEM_OFFSET;
}