import pytest

from gpt.model import GPT, GPTConfig, count_parameters
from gpt.optim import build_optimizer, learning_rate_at


def test_build_optimizer_splits_decay_groups():
    config = GPTConfig(vocab_size=50, block_size=8, n_layer=2, n_head=2, n_embd=8)
    optimizer = build_optimizer(GPT(config), lr=3e-4, weight_decay=0.1)
    decay, no_decay = optimizer.param_groups

    for group in optimizer.param_groups:
        assert group["lr"] == 3e-4
        assert group["betas"] == (0.9, 0.95)

    assert decay["weight_decay"] == 0.1
    assert all(p.dim() >= 2 for p in decay["params"])
    assert no_decay["weight_decay"] == 0.0
    assert all(p.dim() == 1 for p in no_decay["params"])

    n_decay = sum(p.numel() for p in decay["params"])
    n_no_decay = sum(p.numel() for p in no_decay["params"])

    assert n_decay + n_no_decay == count_parameters(config)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (0, 3e-5),  # 预热第一步，不为 0
        (4, 1.5e-4),  # 预热过半
        (9, 3e-4),  # 预热结束
        (10, 3e-4),  # 衰减开始，r = 0
        (20, 2.6046e-4),  # r = 0.25，能区分余弦与直线
        (30, 1.65e-4),  # r = 0.5
        (50, 3e-5),  # 衰减结束
        (60, 3e-5),  # 超过 max_steps 后保持 min_lr
    ],
)
def test_learning_rate_at(step, expected):
    lr = learning_rate_at(step, max_lr=3e-4, min_lr=3e-5, warmup_steps=10, max_steps=50)

    assert lr == pytest.approx(expected, rel=1e-4)
