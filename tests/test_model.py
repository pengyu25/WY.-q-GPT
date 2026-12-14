import math

import pytest
import torch
import torch.nn.functional as F

from gpt.model import GPT, MLP, Block, CausalSelfAttention, GPTConfig, count_parameters


def test_gpt2_small_parameter_count():
    assert count_parameters(GPTConfig()) == 124_439_808


def test_parameter_count_scales_with_layers():
    # 少 6 层，参数量应恰好少 6 个 Block；能发现把层数 L 写死成 12 的错误
    C = GPTConfig().n_embd
    per_block = 12 * C**2 + 13 * C
    full = count_parameters(GPTConfig())
    half = count_parameters(GPTConfig(n_layer=6))
    assert full - half == 6 * per_block


def make_small_config() -> GPTConfig:
    """创建测试用的小配置，各维长度互不相同"""
    config = GPTConfig(block_size=8, n_layer=1, n_head=2, n_embd=8, vocab_size=50)
    return config


def test_attention_output_shape():
    torch.manual_seed(0)
    config = make_small_config()
    x = torch.randn(2, 6, 8, requires_grad=True)
    attention = CausalSelfAttention(config)
    context = attention(x)
    assert context.shape == (2, 6, 8)


def test_attention_is_causal():
    torch.manual_seed(0)
    config = make_small_config()
    attention = CausalSelfAttention(config)
    x = torch.randn(2, 6, 8, requires_grad=True)
    context = attention(x)
    x2 = x.clone()
    x2[:, -1, :] = torch.randn(2, 8)
    context2 = attention(x2)
    torch.testing.assert_close(context[:, :-1, :], context2[:, :-1, :])
    assert not torch.allclose(context[:, -1, :], context2[:, -1, :])


def test_attention_matches_sdpa():
    torch.manual_seed(0)
    config = make_small_config()
    attention = CausalSelfAttention(config)
    x = torch.randn(2, 6, 8, requires_grad=True)

    B, T, C = x.shape
    qkv = attention.c_attn(x)
    q, k, v = qkv.split(C, dim=2)
    head_dim = config.n_embd // config.n_head
    q = q.view(B, T, config.n_head, head_dim).transpose(1, 2)
    k = k.view(B, T, config.n_head, head_dim).transpose(1, 2)
    v = v.view(B, T, config.n_head, head_dim).transpose(1, 2)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    context = attention.c_proj(y)

    context2 = attention(x)

    torch.testing.assert_close(context, context2)


def test_attention_rejects_indivisible_heads():
    config = GPTConfig(n_embd=10, n_head=3)
    with pytest.raises(ValueError):
        CausalSelfAttention(config)


def test_mlp_output_shape():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 8, requires_grad=True)
    config = make_small_config()
    y = MLP(config)(x)

    assert x.shape == y.shape


def test_block_parameter_count():
    config = make_small_config()
    block = Block(config)
    n_params = sum(p.numel() for p in block.parameters())

    assert n_params == 12 * config.n_embd**2 + 13 * config.n_embd


def test_block_is_causal():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 8, requires_grad=True)
    x2 = x.clone()
    x2[:, -1, :] = torch.randn(2, 8)
    config = make_small_config()
    block = Block(config)
    y = block(x)
    y2 = block(x2)

    torch.testing.assert_close(y[:, :-1, :], y2[:, :-1, :])
    assert not torch.allclose(y[:, -1, :], y2[:, -1, :])


def test_block_identity_when_branches_are_zero():
    # 两个子层的输出投影全为 0 时，pre-norm 的残差路径使输出严格等于输入；
    # 去掉残差（输出为 0）或改成 post-norm（输出为 LN(x)）都会失败
    torch.manual_seed(0)
    x = torch.randn(2, 6, 8, requires_grad=True)
    config = make_small_config()
    block = Block(config)
    with torch.no_grad():
        block.attn.c_proj.weight.zero_()
        block.attn.c_proj.bias.zero_()
        block.mlp.c_proj.weight.zero_()
        block.mlp.c_proj.bias.zero_()

    assert x.equal(block(x))


def test_gpt_parameter_count_matches_formula():
    # 用默认配置建立真实的 124M 模型，参数量应与公式和 GPT-2 一致；
    # 若 lm_head 未与 wte 共享权重，会多出 V × C 个参数
    config = GPTConfig()
    model = GPT(config)
    n_params = sum(p.numel() for p in model.parameters())

    assert n_params == count_parameters(config) == 124_439_808


def test_gpt_ties_lm_head_to_wte():
    model = GPT(make_small_config())

    assert model.transformer.wte.weight is model.lm_head.weight


def test_gpt_logits_shape_and_loss():
    torch.manual_seed(0)
    config = make_small_config()
    model = GPT(config)
    ids = torch.randint(0, config.vocab_size, (2, 6))
    targets = torch.randint(0, config.vocab_size, (2, 6))
    logits1, loss1 = model(ids)
    _, loss2 = model(ids, targets)

    assert logits1.shape == (2, 6, config.vocab_size)
    assert loss1 is None
    assert loss2.ndim == 0


def test_gpt_rejects_too_long_sequence():
    config = make_small_config()
    model = GPT(config)
    x = torch.randint(0, config.vocab_size, (2, config.block_size + 1))
    with pytest.raises(ValueError):
        model(x)


def test_gpt_initial_loss_near_ln_vocab():
    torch.manual_seed(0)
    config = GPTConfig()
    model = GPT(config)
    idx = torch.randint(0, config.vocab_size, (2, 64))
    targets = torch.randint(0, config.vocab_size, (2, 64))
    with torch.no_grad():
        _, loss = model(idx, targets)

    assert abs(loss.item() - math.log(config.vocab_size)) < 0.3


def test_gpt_init_scales_residual_projections():
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=50, block_size=8, n_layer=2, n_head=2, n_embd=64)
    model = GPT(config)

    for block in model.transformer.h:
        for proj in (block.attn.c_proj, block.mlp.c_proj):
            assert torch.std(proj.weight).item() == pytest.approx(
                0.02 / (2 * config.n_layer) ** 0.5, rel=0.1
            )
        assert torch.std(block.mlp.c_fc.weight).item() == pytest.approx(0.02, rel=0.1)

    for name, p in model.named_parameters():
        if name.endswith(".bias"):
            assert torch.all(p == 0), name
