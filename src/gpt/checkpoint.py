from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from gpt.data import ShardedTokenLoader, TokenLoader
from gpt.model import GPTConfig
from gpt.train import TrainConfig


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: TokenLoader | ShardedTokenLoader,
    next_step: int,
    model_config: GPTConfig,
    train_config: TrainConfig,
) -> None:
    """把续训需要的全部状态存进一个文件"""
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "next_step": next_step,
            "loader": loader.state_dict(),
            "model_config": asdict(model_config),
            "train_config": asdict(train_config),
        },
        path,
    )


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: TokenLoader | ShardedTokenLoader,
    device: str,
    model_config: GPTConfig,
    train_config: TrainConfig,
) -> int:
    """把文件里的状态恢复到传入的对象上，返回续训应从哪一步开始; 配置与保存时不一致时抛出 ValueError"""
    checkpoint = torch.load(path, map_location=device)
    for name, config in (
        ("model_config", model_config),
        ("train_config", train_config),
    ):
        saved = checkpoint[name]
        current = asdict(config)
        if saved != current:
            changed = {
                # 以后 TrainConfig 新增了一个字段，用旧的 checkpoint 续训时，saved 里没有这个键，saved[k] 就会报 KeyError
                k: (saved.get(k), current[k])
                for k in current
                if saved.get(k) != current[k]
            }
            raise ValueError(f"{name} 与 checkpoint 不一致：{changed}")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    loader.load_state_dict(checkpoint["loader"])
    return checkpoint["next_step"]
