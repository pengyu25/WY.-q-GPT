import numpy as np
import pytest
import torch

from gpt.model import GPT, GPTConfig
from gpt.train import evaluate


def test_gradient_accumulation_matches_large_batch():
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=50, block_size=8, n_layer=1, n_head=2, n_embd=8)
    model = GPT(config).double()  # 用 float64，减小舍入误差
    tokens = torch.randint(0, config.vocab_size, (4, 9))
    x, y = tokens[:, :-1], tokens[:, 1:]

    _, loss = model(x, y)
    loss.backward()
    large = [p.grad.clone() for p in model.parameters()]

    model.zero_grad()
    accum_steps = 2
    for i in range(accum_steps):
        # i = 0 时取第 0、1 行，i = 1 时取第 2、3 行
        micro_x, micro_y = x[2 * i : 2 * i + 2], y[2 * i : 2 * i + 2]
        _, loss = model(micro_x, micro_y)
        (loss / accum_steps).backward()

    for p, g in zip(model.parameters(), large):
        torch.testing.assert_close(p.grad, g)


def test_evaluate_averages_all_batches():
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=50, block_size=8, n_layer=1, n_head=2, n_embd=8)
    model = GPT(config).double()
    # 48 是 B×T = 16 的整数倍，但 y 要多用 1 个，所以只能取 2 个 batch，不是 3 个
    stream = torch.randint(0, config.vocab_size, (48,))
    x = stream[:32].view(4, 8)
    y = stream[1:33].view(4, 8)
    with torch.no_grad():
        _, loss = model(x, y)
    expected = loss.item()

    tokens = stream.numpy().astype(np.uint16)
    actual = evaluate(model, tokens, batch_size=2, seq_len=8, device="cpu")

    assert actual == pytest.approx(expected)
    assert model.training
