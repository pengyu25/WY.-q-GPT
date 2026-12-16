from gpt.model import GPT, GPTConfig, count_parameters
from gpt.optim import build_optimizer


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
