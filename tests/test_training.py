import itertools

import numpy as np
import pytest
import torch

from gpt.data import TokenLoader
from gpt.model import GPT, GPTConfig
from gpt.optim import build_optimizer, learning_rate_at
from gpt.train import TrainConfig, evaluate, train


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


def make_model_and_tokens():
    """固定种子创建小模型，以及周期为 16 的 token 流"""
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=50, block_size=8, n_layer=1, n_head=2, n_embd=16))
    # np.random.default_rng(0): 创建一个种子为 0 的随机数生成器
    # .integers(0, 50, 16): 生成 16 个 0 到 49 的整数
    pattern = np.random.default_rng(0).integers(0, 50, 16)
    # np.tile 把整个数组首尾相接地重复
    tokens = np.tile(pattern, 40).astype(np.uint16)
    return model, tokens


def run_train(model, train_tokens, val_tokens, config: TrainConfig):
    """创建优化器和 loader，从头训练，返回全部日志"""
    optimizer = build_optimizer(model, config.max_lr, config.weight_decay)
    loader = TokenLoader(train_tokens, config.batch_size, config.seq_len)
    return list(train(model, optimizer, loader, val_tokens, config, "cpu"))


def test_train_reduces_loss_and_logs_each_step():
    train_config = TrainConfig(
        batch_size=2,
        seq_len=8,
        accum_steps=2,
        max_steps=25,
        warmup_steps=5,
        max_lr=1e-2,
        eval_interval=10,
    )
    model, tokens = make_model_and_tokens()
    train_tokens = tokens[65:]
    val_tokens = tokens[:65]
    log = run_train(model, train_tokens, val_tokens, train_config)

    assert len(log) == train_config.max_steps
    assert log[-1]["train_loss"] < 0.6 * log[0]["train_loss"]
    for record in log:
        assert record["lr"] == learning_rate_at(
            record["step"],
            train_config.max_lr,
            train_config.min_lr,
            train_config.warmup_steps,
            train_config.max_steps,
        )
        assert record["tokens_per_sec"] > 0
        assert 0 < record["mfu"] < 1
    assert [r["step"] for r in log if "val_loss" in r] == [9, 19, 24]
    elapsed = [r["elapsed_sec"] for r in log]
    assert all(a < b for a, b in itertools.pairwise(elapsed))


def test_train_applies_lr_and_clipping():
    """测试学习率和裁剪是否真的生效"""
    config = TrainConfig(
        batch_size=2,
        seq_len=8,
        max_steps=1,
        warmup_steps=10,
        max_lr=1e-2,
        weight_decay=0.0,
        max_grad_norm=0.1,
    )
    model, tokens = make_model_and_tokens()
    # 优化器是原地修改，所以必须使用.clone()
    before = [p.detach().clone() for p in model.parameters()]

    run_train(model, tokens, tokens, config)

    for p, q in zip(model.parameters(), before):
        change = (p - q).abs().max().item()
        # 第 0 步的学习率是 1e-2 × 1/10 = 1e-3, 每个参数的最大变化量约为 1e-3
        assert change == pytest.approx(1e-3, rel=0.01)

    grads = [p.grad for p in model.parameters()]
    assert torch.nn.utils.get_total_norm(grads).item() == pytest.approx(
        config.max_grad_norm, rel=0.01
    )


def test_train_accumulates_and_clears_gradients():
    """测试梯度累积和清零"""
    model, tokens = make_model_and_tokens()

    x, y = TokenLoader(tokens, 2, 8).next_batch()
    _, loss = model(x, y)
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    # 只计算一组梯度的全局范数，不做裁剪
    expected = torch.nn.utils.get_total_norm(grads).item()

    # 学习率为 0，参数不变；每个 batch 正好是一个周期，内容相同，所以每步梯度都应相同
    config = TrainConfig(
        batch_size=2, seq_len=8, accum_steps=2, max_steps=3, max_lr=0.0, min_lr=0.0
    )
    log = run_train(model, tokens, tokens, config)

    for record in log:
        assert record["grad_norm"] == pytest.approx(expected, rel=1e-4)


def test_train_with_bf16_matches_fp32():
    model, tokens = make_model_and_tokens()
    config = TrainConfig(
        batch_size=2,
        seq_len=8,
        accum_steps=2,
        max_steps=5,
        warmup_steps=5,
        max_lr=1e-2,
        eval_interval=10,
        use_bf16=True,
    )
    log_use_bf16 = run_train(model, tokens, tokens, config)
    for p in model.parameters():
        assert p.dtype == torch.float32

    model, tokens = make_model_and_tokens()
    config = TrainConfig(
        batch_size=2,
        seq_len=8,
        accum_steps=2,
        max_steps=5,
        warmup_steps=5,
        max_lr=1e-2,
        eval_interval=10,
    )
    log_not_use_bf16 = run_train(model, tokens, tokens, config)

    for p in model.parameters():
        assert p.dtype == torch.float32

    for p, q in zip(log_use_bf16, log_not_use_bf16):
        assert p["train_loss"] == pytest.approx(q["train_loss"], rel=1e-3)
    assert any(
        p["train_loss"] != q["train_loss"]
        for p, q in zip(log_use_bf16, log_not_use_bf16)
    )
