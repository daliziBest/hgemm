# hgemm by tensor core
# 测试条件
Nvidia T4 GPU, compile with CUDA 12.8
# 测试结果


# benchmark

`make build`

`./build/runner 99 20 4096 4096 4096`


# profile
`make profile KERNEL=99`

