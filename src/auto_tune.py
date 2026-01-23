from pathlib import Path
import time
from torch.utils.cpp_extension import load  # 动态编译加载 CUDA/C++ 扩展
from triton.testing import do_bench
import pandas as pd
import torch
import torch.nn.functional as F

m = 4096
n = 4096
k = 4096
mma_m = 16
mma_n = 8
mma_k = 8


bm_set = [128, 256]
bn_set = [128, 256]
bk_set = [32, 64]
warps_m_set = [2, 4]
warps_n_set = [1, 2]
warps_k_set = [2, 4]


def generate_input(*shape):
    return torch.randn(shape).add(0.5).half().cuda()
A = generate_input(m, k)
B = generate_input(k, n)
C = generate_input(m, n)


results = []
for bm in bm_set:
    for bn in bn_set:
        for bk in bk_set:
            for warps_m in warps_m_set:
                for warps_n in warps_n_set:
                    for warps_k in warps_k_set:
                        print(f"begin {bm}, {bn}, {bk}, {warps_m}, {warps_n}, {warps_k}")
                        # 检查参数
                        if m % bm != 0 or n % bn != 0 or k % bk != 0:
                            results.append([f"{bm}, {bn}, {bk}, {warps_m}, {warps_n}, {warps_k}", "invalid 1"])
                            continue
                        thread_size = warps_m * warps_n * 32
                        if bk % 8 != 0 or thread_size % (bk // 8) != 0 or bm % (thread_size // (bk // 8)) != 0:
                            results.append([f"{bm}, {bn}, {bk}, {warps_m}, {warps_n}, {warps_k}", "invalid 2"])
                            continue
                        if bn % 8 != 0 or thread_size % (bn // 8) != 0 or bk % (thread_size // (bn // 8)) != 0:
                            results.append([f"{bm}, {bn}, {bk}, {warps_m}, {warps_n}, {warps_k}", "invalid 3"])
                            continue
                        if bk % warps_k != 0 or bm % warps_m != 0 or bn % warps_n != 0:
                            results.append([f"{bm}, {bn}, {bk}, {warps_m}, {warps_n}, {warps_k}", "invalid 4"])
                            continue
                        wk = bk // warps_k
                        wm = bm // warps_m
                        wn = bn // warps_n
                        if wm % mma_m != 0 or wn % mma_n != 0 or wk % mma_k != 0:
                            results.append([f"{bm}, {bn}, {bk}, {warps_m}, {warps_n}, {warps_k}", "invalid 5"])
                            continue
                        if (bm * bk + bk * bn) * 2 > 99328:   # v1 v2 v3 v4
                        # if (bm * bk + bk * bn) * 2 * 2> 99328:   # v5
                            results.append([f"{bm}, {bn}, {bk}, {warps_m}, {warps_n}, {warps_k}", "invalid 6"])
                            continue


                        # 获取当前目录（不包含文件名），也是Path对象
                        CURRENT_DIR = Path(__file__).parent
                        # 编译 CUDA/C++ 源码并将其加载为 Python 可调用的模块
                        module = load(
                            "my_ext",   # 共享库名称
                            sources=list(CURRENT_DIR.glob("kernel*.cu")) + ["host_utils.cpp", "interface.cpp", "cublas_launch.cu"],  # 匹配所有 kernel* 文件，glob返回的是生成器对象
                            extra_cuda_cflags=["-lcublas", f"-DBM_DIM={bm}", f"-DBN_DIM={bn}", f"-DBK_DIM={bk}", f"-DWARPS_PER_BLOCK_M={warps_m}", f"-DWARPS_PER_BLOCK_N={warps_n}", f"-DWARPS_PER_BLOCK_K={warps_k}"], 
                            verbose=False,
                        )
                        f = getattr(module, f"hgemm_v4")
                    

                        def bench_and_print(f, name, *args):
                            # 让 GPU 温度稳定 ，避免因热 throttling（过热降频）导致性能测试结果不准确
                            time.sleep(0.5)
                            # median返回中位数，避免异常值影响结果
                            latency_ms = do_bench(lambda: f(*args), return_mode="median")
                            results.append([name, latency_ms])

                        
                        # out = f(A, B, C)
                        # torch.testing.assert_close(out, out_ref)
                        bench_and_print(f, f"{bm}, {bn}, {bk}, {warps_m}, {warps_n}, {warps_k}", A, B, C)


df = pd.DataFrame(results, columns=["params(bm, bn, bk, warps_m, warps_n, warps_k)", "Latency (ms)"])
markdown_table = df.to_markdown(index=False)
with open("../auto_tune_result.md", "a", encoding="utf-8") as f:
    f.write(markdown_table) 
    f.write("\n\n")
