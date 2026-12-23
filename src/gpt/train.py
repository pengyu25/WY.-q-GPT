import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from gpt.data import ShardedTokenLoader, TokenLoader
from gpt.model import flops_per_token
from gpt.optim import learning_rate_at


@torch.no_grad()
def evaluate(
    model: nn.Module, tokens: np.ndarray, batch_size: int, seq_len: int, device: str
) -> float:
    """在整条 tokens 上计算平均损失，结束后恢复训练模式"""
    loader = TokenLoader(tokens, batch_size, seq_len)
    n_batches = (tokens.size - 1) // (batch_size * seq_len)
    # 评估时要关掉 dropout 这类带随机性的层，否则同样的模型和数据，每次算出的损失都不同，就没法比较了
    model.eval()
    total = 0.0
    for _ in range(n_batches):
        x, y = loader.next_batch()
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total += loss.item()
    # 评估完要接着训练
    model.train()
    return total / n_batches


@dataclass
class TrainConfig:
    """训练超参数；默认值用于莎士比亚数据"""

    batch_size: int = 16
    seq_len: int = 256
    accum_steps: int = 1  # 每次更新累积几个 batch
    max_steps: int = 500
    warmup_steps: int = 50
    max_lr: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    eval_interval: int = 50  # 每隔几步评估一次
    eval_tokens: int | None = None  # 只用验证集的前多少个 token，None 表示全部
    hellaswag_interval: int = 0  # 每隔几步评估一次 HellaSwag，0 表示不评估
    sample_interval: int = 0  # 每隔几步生成一次样例，0 表示不生成
    use_bf16: bool = False
    # 计算 MFU 用的峰值算力；默认值为 RTX 5060 Laptop 实测的 bf16 矩阵乘法速度
    peak_flops: float = 32e12


def train(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: TokenLoader | ShardedTokenLoader,
    val_tokens: np.ndarray,
    config: TrainConfig,
    device: str,
    start_step: int = 0,
) -> Iterator[dict[str, float]]:
    """从 start_step 训练到 max_steps，每训练一步，交出这一步的日志

    optimizer 和 loader 由调用方创建并持有，每次 yield 暂停时调用方可以保存它们的状态，
    续训时传入恢复后的 optimizer、loader 和对应的 start_step
    """
    if (loader.batch_size, loader.seq_len) != (config.batch_size, config.seq_len):
        raise ValueError(
            f"loader 的形状 ({loader.batch_size}, {loader.seq_len}) "
            f"与配置 ({config.batch_size}, {config.seq_len}) 不一致"
        )

    # torch.autocast 会自动为每种运算选择格式
    autocast = torch.autocast(device, dtype=torch.bfloat16, enabled=config.use_bf16)

    # 每个 token 的训练计算量只取决于模型结构与序列长度，循环前算一次
    token_flops = flops_per_token(model.config, config.seq_len)

    train_start = time.perf_counter()  # 总时间计时

    for step in range(start_step, config.max_steps):
        start = time.perf_counter()  # 每步开头计时
        lr = learning_rate_at(
            step, config.max_lr, config.min_lr, config.warmup_steps, config.max_steps
        )
        for group in optimizer.param_groups:
            group["lr"] = lr  # 将学习率写入优化器中

        optimizer.zero_grad()
        train_loss = 0.0
        for _ in range(config.accum_steps):
            x, y = loader.next_batch()
            x, y = x.to(device), y.to(device)
            # 矩阵乘法 (nn.Linear、@): bf16
            # softmax、LayerNorm、交叉熵: fp32
            # 反向会沿用前向的格式
            with autocast:
                _, loss = model(x, y)
            loss = loss / config.accum_steps
            loss.backward()  # 真正梯度累加的步骤
            train_loss += loss.item()

        # 裁剪梯度，并拿到裁剪前的范数用于记录，返回的是裁剪之前的全局范数
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.max_grad_norm
        )
        optimizer.step()

        # grad_norm.item() 要把数值取回 CPU，必须等 GPU 把前面提交的任务都做完，包括 optimizer.step()
        # 这里不需要 synchronize()
        grad_norm = grad_norm.item()
        elapsed = time.perf_counter() - start
        n_tokens = config.batch_size * config.seq_len * config.accum_steps
        tokens_per_sec = n_tokens / elapsed
        mfu = token_flops * tokens_per_sec / config.peak_flops

        record = {
            "step": step,
            "lr": lr,
            "train_loss": train_loss,
            "grad_norm": grad_norm,
            "tokens_per_sec": tokens_per_sec,
            "mfu": mfu,
        }
        if (step + 1) % config.eval_interval == 0 or step == config.max_steps - 1:
            with autocast:
                record["val_loss"] = evaluate(
                    model, val_tokens, config.batch_size, config.seq_len, device
                )
        record["elapsed_sec"] = time.perf_counter() - train_start  # 记录总用时
        yield record
