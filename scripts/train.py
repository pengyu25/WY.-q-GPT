"""小模型完整训练 Shakespeare"""

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from gpt.data import TokenLoader
from gpt.model import GPT, GPTConfig
from gpt.optim import build_optimizer
from gpt.train import TrainConfig, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/shakespeare"))
    # 每次训练都应该存到不同的目录
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=TrainConfig.max_steps)
    parser.add_argument("--seed", type=int, default=0)
    # action="store_true" 表示命令行写了 --bf16 就是 True，不写就是 False，后面不用跟值
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    train_config = TrainConfig(max_steps=args.max_steps, use_bf16=args.bf16)
    model_config = GPTConfig(block_size=256, n_layer=6, n_head=6, n_embd=384)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_tokens = np.load(args.data_dir / "train.npy")
    val_tokens = np.load(args.data_dir / "val.npy")

    # parents=True 会把中间缺少的目录一起建好
    args.output_dir.mkdir(parents=True)
    # 拿到当前的 Git commit
    # capture_output 接收输出，text 转成字符串，check 命令失败时报错，.strip() 去掉末尾的换行
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout
    run = {
        "git_commit": commit,
        "git_dirty": bool(status.strip()),  # True 表示有未提交的修改
        "seed": args.seed,
        "data_dir": str(args.data_dir),
        "model": asdict(model_config),  # asdict 把配置对象转成字典
        "train": asdict(train_config),
    }
    config_path = args.output_dir / "config.json"
    # write_text 把字符串写进文件, json.dumps 把字典转成 JSON 字符串，indent=2 让它分行缩进
    config_path.write_text(json.dumps(run, indent=2), encoding="utf-8")

    model = GPT(model_config).to(device)
    with open(args.output_dir / "log.jsonl", "w", encoding="utf-8") as f:
        optimizer = build_optimizer(
            model, train_config.max_lr, train_config.weight_decay
        )
        loader = TokenLoader(
            train_tokens, train_config.batch_size, train_config.seq_len
        )
        for record in train(model, optimizer, loader, val_tokens, train_config, device):
            f.write(json.dumps(record) + "\n")  # 每一步一行
            f.flush()  # 立刻写入磁盘
            if "val_loss" in record:
                print(record)


if __name__ == "__main__":
    main()
