import numpy as np
import torch
from torch import nn

from gpt.data import TokenLoader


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
