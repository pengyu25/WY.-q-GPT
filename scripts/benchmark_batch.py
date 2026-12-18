"""测量 124M 模型在不同 micro batch 下的训练速度与显存峰值，用于选定 B"""

import argparse
import statistics
from pathlib import Path

import numpy as np
import torch

from gpt.data import TokenLoader
from gpt.model import GPT, GPTConfig
from gpt.optim import build_optimizer
from gpt.train import TrainConfig, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/shakespeare/train.npy"))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=5, help="不计入统计的前几步")
    # Windows 显存不足时会挪到内存里，不报错但极慢；某一步超过这个时间就停止这一组
    parser.add_argument("--max-step-seconds", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda"
    tokens = np.load(args.data)
    print(f"GPU: {torch.cuda.get_device_name()}，torch {torch.__version__}", flush=True)
    print(f"124M 模型，T = {args.seq_len}，bf16，每组 {args.steps} 步", flush=True)
    print(f"{'B':>3}  {'ms/step':>8}  {'tokens/s':>9}  {'MFU':>6}  {'峰值显存':>8}")

    for batch_size in args.batch_sizes:
        torch.manual_seed(args.seed)
        torch.cuda.reset_peak_memory_stats()
        model = GPT(GPTConfig()).to(device)
        config = TrainConfig(
            batch_size=batch_size,
            seq_len=args.seq_len,
            max_steps=args.steps,
            eval_interval=args.steps + 1,  # 只在最后一步评估
            use_bf16=True,
        )
        # 评估集只放一个 batch 的量，让最后一步的评估很快结束
        val_tokens = tokens[: batch_size * args.seq_len + 1]

        optimizer = build_optimizer(model, config.max_lr, config.weight_decay)
        loader = TokenLoader(tokens, batch_size, args.seq_len)

        records = []
        too_slow = False
        for record in train(model, optimizer, loader, val_tokens, config, device):
            records.append(record)
            n_tokens = batch_size * args.seq_len
            if n_tokens / record["tokens_per_sec"] > args.max_step_seconds:
                too_slow = True
                break
        peak_gib = torch.cuda.max_memory_allocated() / 2**30

        if too_slow:
            print(
                f"{batch_size:>3}  超出显存（某一步超过 {args.max_step_seconds} 秒），峰值 {peak_gib:.2f} GiB",
                flush=True,
            )
        else:
            measured = records[args.warmup :]
            tokens_per_sec = statistics.median(r["tokens_per_sec"] for r in measured)
            mfu = statistics.median(r["mfu"] for r in measured)
            ms_per_step = batch_size * args.seq_len / tokens_per_sec * 1000
            print(
                f"{batch_size:>3}  {ms_per_step:>8.1f}  {tokens_per_sec:>9,.0f}  "
                f"{mfu:>6.1%}  {peak_gib:>6.2f} GiB",
                flush=True,
            )

        # 删除对模型、优化器（含 m 和 v）和日志的引用，再把 PyTorch 缓存的空闲显存还给驱动
        del model, optimizer, loader, records
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
