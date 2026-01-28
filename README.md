# hgemm by tensor core
# 测试条件
Nvidia T4 GPU, compile with CUDA 12.8
# 测试结果
 v1 4736.97 GFLOPS/sec for 4096x4096x4096

 v2 5261.16 GFLOPS/sec for 4096x4096x4096

 v3 13127.3 GFLOPS/sec for 4096x4096x4096

 v4 15484.3 GFLOPS/sec for 4096x4096x4096

 v5 16234.3 GFLOPS/sec for 4096x4096x4096

 v6 16876.8 GFLOPS/sec for 4096x4096x4096
 
cuBLAS: 20868 GFLOPS/sec for 4096x4096x4096

# benchmark
`make build`
`make run`


# profile
`make profile`

# version 1
tile结构见tile_arch.png

# version 2
gmem to smem：循环展开+向量化访问(float4)

# version 3
swizzle 

# version 4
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

# version 5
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

# version6
optimize swizzle index calculation



