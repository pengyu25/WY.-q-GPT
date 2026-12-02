"""测量 GPU 矩阵乘法耗时，对比不同步与同步两种计时方式。"""

import argparse
import time

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=4096, help="方阵边长")
    parser.add_argument("--iters", type=int, default=10, help="每段计时的矩阵乘法次数")
    parser.add_argument("--warmup", type=int, default=3, help="预热次数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    size, iters = args.size, args.iters

    a = torch.rand(size, size, device="cuda", dtype=torch.float32)
    b = torch.rand(size, size, device="cuda", dtype=torch.float32)

    # 预热：首次调用要初始化 CUDA 上下文、加载计算内核，不计入耗时
    for _ in range(args.warmup):
        a @ b
    torch.cuda.synchronize()

    # A. 不同步：只测到 CPU 把任务放进 GPU 队列的时间
    start = time.perf_counter()
    for _ in range(iters):
        a @ b
    async_seconds = time.perf_counter() - start

    # 清空 GPU 队列，避免 A 段遗留的任务被算进 B 段
    torch.cuda.synchronize()

    # B. 同步：等 GPU 实际算完再停止计时
    start = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    sync_seconds = time.perf_counter() - start

    flops_per_matmul = 2 * size**3
    tflops = iters * flops_per_matmul / sync_seconds / 1e12

    print(f"矩阵 {size}x{size}，float32，每段 {iters} 次")
    print(f"不同步：{async_seconds / iters * 1e3:.3f} ms/次")
    print(f"同步：  {sync_seconds / iters * 1e3:.2f} ms/次，{tflops:.2f} TFLOPS")


if __name__ == "__main__":
    main()
