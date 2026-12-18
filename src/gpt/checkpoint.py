from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from gpt.data import TokenLoader
from gpt.model import GPTConfig
from gpt.train import TrainConfig


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: TokenLoader,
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
            "loader_position": loader.position,
            "model_config": asdict(model_config),
            "train_config": asdict(train_config),
        },
        path,
    )


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: TokenLoader,
    device: str,
) -> int:
    """把文件里的状态恢复到传入的对象上，返回续训应从哪一步开始"""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    loader.position = checkpoint["loader_position"]
    return checkpoint["next_step"]
