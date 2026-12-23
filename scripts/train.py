"""按配置文件训练 GPT，支持从 checkpoint 续训"""

import argparse
import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from gpt.checkpoint import load_checkpoint, save_checkpoint
from gpt.data import ShardedTokenLoader
from gpt.hellaswag import evaluate_hellaswag, load_hellaswag
from gpt.model import GPT, GPTConfig
from gpt.optim import build_optimizer
from gpt.samples import generate_samples
from gpt.train import TrainConfig, train

SAMPLE_PROMPT = "Hello, I'm a language model,"
SAMPLE_COUNT = 4
SAMPLE_NEW_TOKENS = 32


def truncate_log(log_path: Path, next_step: int) -> float:
    """删掉 step >= next_step 的记录，这些步续训时会重新训练

    返回保留下来的最后一条记录的 elapsed_sec，没有记录时返回 0.0
    """
    lines = log_path.read_text(encoding="utf-8").splitlines()
    kept = [line for line in lines if json.loads(line)["step"] < next_step]
    elapsed_offset = json.loads(kept[-1])["elapsed_sec"] if kept else 0.0
    log_path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    return elapsed_offset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    # 每次训练都应该存到不同的目录
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--max-steps", type=int, default=None, help="覆盖配置中的训练步数"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=100,
        help="每隔几步保存一次 checkpoint",
    )
    # action="store_true" 表示命令行写了 --resume 就是 True，不写就是 False，后面不用跟值
    parser.add_argument(
        "--resume", action="store_true", help="从输出目录中的 checkpoint 续训"
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    config_path = args.output_dir / "config.json"
    log_path = args.output_dir / "log.jsonl"
    checkpoint_path = args.output_dir / "checkpoint.pt"

    torch.manual_seed(args.seed)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    train_config = TrainConfig(**config["train"])
    if args.max_steps is not None:
        train_config = replace(train_config, max_steps=args.max_steps)
    model_config = GPTConfig(**config["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = torch.autocast(
        device, dtype=torch.bfloat16, enabled=train_config.use_bf16
    )

    # train*.npy 能同时匹配 train.npy 和 train_000001.npy
    # glob 返回所有匹配的路径，由于不保证顺序所以使用 sorted 同时变为列表
    train_paths = sorted(args.data_dir.glob("train*.npy"))
    val_paths = sorted(args.data_dir.glob("val*.npy"))
    val_tokens = np.load(val_paths[0])[: train_config.eval_tokens]

    model = GPT(model_config).to(device)
    optimizer = build_optimizer(model, train_config.max_lr, train_config.weight_decay)
    loader = ShardedTokenLoader(
        train_paths, train_config.batch_size, train_config.seq_len
    )

    if args.resume:
        start_step = load_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            loader,
            device,
            model_config,
            train_config,
        )
        elapsed_offset = truncate_log(
            log_path, start_step
        )  # 删掉 start_step 之后的旧记录，返回时间偏移
        log_mode = "a"
    else:
        elapsed_offset = 0.0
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
        # write_text 把字符串写进文件, json.dumps 把字典转成 JSON 字符串，indent=2 让它分行缩进
        config_path.write_text(json.dumps(run, indent=2), encoding="utf-8")
        start_step = 0
        log_mode = "w"

    examples = load_hellaswag() if train_config.hellaswag_interval > 0 else []
    with open(log_path, log_mode, encoding="utf-8") as f:
        for record in train(
            model,
            optimizer,
            loader,
            val_tokens,
            train_config,
            device,
            start_step=start_step,
        ):
            record["elapsed_sec"] += elapsed_offset
            step = record["step"]
            is_last_step = step == train_config.max_steps - 1
            # 定期 hellaswag 评估
            h_interval = train_config.hellaswag_interval
            s_interval = train_config.sample_interval
            if h_interval > 0 and ((step + 1) % h_interval == 0 or is_last_step):
                with autocast:
                    res = evaluate_hellaswag(model, examples, device)
                record["hellaswag_acc"] = res["acc"]
                record["hellaswag_acc_norm"] = res["acc_norm"]
            if s_interval > 0 and ((step + 1) % s_interval == 0 or is_last_step):
                with autocast:
                    samples = generate_samples(
                        model, SAMPLE_PROMPT, SAMPLE_COUNT, SAMPLE_NEW_TOKENS, device
                    )
                for text in samples:
                    print(f"  {text!r}")
                record["samples"] = samples
            f.write(json.dumps(record) + "\n")  # 每一步一行
            f.flush()  # 立刻写入磁盘
            if "val_loss" in record:
                print(record)

            if (step + 1) % args.checkpoint_interval == 0 or is_last_step:
                tmp_path = checkpoint_path.with_suffix(".tmp")
                save_checkpoint(
                    tmp_path,
                    model,
                    optimizer,
                    loader,
                    step + 1,
                    model_config,
                    train_config,
                )
                tmp_path.replace(checkpoint_path)  # 写完再改名，旧文件始终完整


if __name__ == "__main__":
    main()
