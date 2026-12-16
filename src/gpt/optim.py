import math

import torch
from torch import nn


def build_optimizer(
    model: nn.Module, lr: float, weight_decay: float
) -> torch.optim.AdamW:
    """创建 AdamW：二维及以上的参数做权重衰减，bias 和 LayerNorm 不做"""
    decay_params = []
    no_decay_params = []

    for p in model.parameters():
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.95))


def learning_rate_at(
    step: int, max_lr: float, min_lr: float, warmup_steps: int, max_steps: int
) -> float:
    """第 step 步（从 0 开始）的学习率：线性预热，再余弦衰减到 min_lr"""
    if step < warmup_steps:
        lr = max_lr * (step + 1) / warmup_steps
    elif step >= max_steps:
        lr = min_lr
    else:
        r = (step - warmup_steps) / (max_steps - warmup_steps)
        lr = min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (max_lr - min_lr)
    return lr
