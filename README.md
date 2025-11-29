# hgemm by tensor core
# 测试条件
Nvidia T4 GPU, compile with CUDA 12.8
# 测试结果


# benchmark
`make build`
`./build/runner 99 20 4096 4096 4096`


# profile
`make profile KERNEL=1`

# version 1
tile结构见tile_arch.png

# version 2
循环展开+向量化访问(float4)

