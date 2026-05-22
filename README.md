# hgemm by tensor core

## 测试条件
Nvidia T4 GPU, compile with CUDA 12.8

## 测试结果
kernel1 4605.69 GFLOPS/sec for 4096x4096x4096

kernel2 5261.52 GFLOPS/sec for 4096x4096x4096

kernel3 13144.3 GFLOPS/sec for 4096x4096x4096

kernel4 15273.6 GFLOPS/sec for 4096x4096x4096

kernel5 15483 GFLOPS/sec for 4096x4096x4096

kernel6 16996.7 GFLOPS/sec for 4096x4096x4096

cuBLAS: 18275 GFLOPS/sec for 4096x4096x4096

## benchmark
`make build`

`make run`

## profile
`make profile`

## version 1
tile结构见tile\_arch.png
### 踩坑记录
- [记一次IMA定位](https://zhuanlan.zhihu.com/p/2038348626825565062)


## version 2
gmem to smem：循环展开+向量化访问(float4)

## version 3
swizzle
### 解决方案参考
- [Tensor Core MMA Swizzle Layout](https://yang-yifan.github.io/blogs/mma_swizzle/mma_swizzle.html)

## version 4
overlap：目前gmem to smem是阻塞的，无法overlap，pipeline会卡住

将gmem to smem拆分成两阶段。第一阶段是gmem to rmem，第二阶段是rmem to smem

然后将计算部分插入这两个阶段之间

代码结构

```
load 0th block_k to smem
预分配rmem
for block_k
    sync
    rmem = gmem[next block_k]
    compute on smem
    sync
    smem = rmem  
```

## version 5

如果此时加入double buffer可减少一个sync

代码结构

```
load 0th block_k to smem0
预分配rmem
for block_k
    sync
    rmem = gmem[next block_k]
    compute on smem0
    1smem = rmem  
```

## version6
optimize swizzle index calculation
### 踩坑记录
- [记一次cuda优化](https://zhuanlan.zhihu.com/p/2042404225968230448)

## version7
Epilogue Optimization，让C的加载和最后一个block computation overlap，不过效果不明显，虽然stall long显著降低，但是其他增加
