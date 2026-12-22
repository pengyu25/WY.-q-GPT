"""HellaSwag 评估的测试：题目渲染、选项平均损失与数据加载"""

import pytest
import torch
import torch.nn.functional as F

from gpt.data import ENCODING
from gpt.hellaswag import (
    ending_losses,
    evaluate_hellaswag,
    load_hellaswag,
    render_example,
)
from gpt.model import GPT, GPTConfig

EXAMPLE = {
    "ctx": "A man is sitting on a roof. He",
    "endings": [
        "starts pulling up roofing.",
        "is using wrap to wrap a pair of skis.",
        "is holding a cube.",
        "falls.",
    ],
    "label": "2",
}


def test_render_example_shapes_and_label():
    """tokens 与 mask 的形状和类型、label 转为整数、短行末尾补 0"""
    tokens, mask, label = render_example(EXAMPLE)

    ctx_len = len(ENCODING.encode_ordinary(EXAMPLE["ctx"]))
    ending_lens = [len(ENCODING.encode_ordinary(" " + e)) for e in EXAMPLE["endings"]]

    assert tokens.shape == (4, ctx_len + max(ending_lens))
    assert tokens.dtype == torch.long
    assert mask.dtype == torch.long
    assert mask.shape == tokens.shape
    assert isinstance(label, int)
    assert label == 2
    for i, n in enumerate(ending_lens):
        # torch.all 对空张量返回 True
        assert torch.all(tokens[i, ctx_len + n :] == 0)


def test_render_example_mask_selects_endings():
    """mask 在情景部分为 0，为 1 的位置正好是 " " + 选项"""
    tokens, mask, _ = render_example(EXAMPLE)

    ctx_tokens = ENCODING.encode_ordinary(EXAMPLE["ctx"])
    ctx_len = len(ctx_tokens)
    for i, ending in enumerate(EXAMPLE["endings"]):
        # 情景部分：token 等于情景的编码，mask 全为 0
        assert tokens[i, :ctx_len].tolist() == ctx_tokens
        assert torch.all(mask[i, :ctx_len] == 0)
        # 选项部分：mask 为 1 的 token 解码后正好是 " " + 选项
        assert ENCODING.decode(tokens[i][mask[i] == 1].tolist()) == " " + ending


def test_ending_losses_matches_separate_cross_entropy():
    """4 行一起算的结果与每个选项单独前向、不补 0 的平均损失一致"""
    torch.manual_seed(0)
    config = GPTConfig(block_size=32, n_layer=2, n_head=2, n_embd=16, vocab_size=50257)
    model = GPT(config)
    model.eval()
    with torch.no_grad():
        tokens, mask, _ = render_example(EXAMPLE)
        logits, _ = model(tokens)
        losses = ending_losses(logits, tokens, mask)

        # 参考版本：每个选项单独前向，不补 0、不用 mask，直接按下标取出选项部分
        ctx_len = len(ENCODING.encode_ordinary(EXAMPLE["ctx"]))
        ending_tokens = [ENCODING.encode_ordinary(" " + e) for e in EXAMPLE["endings"]]
        expected = []
        for i, ending in enumerate(ending_tokens):
            length = ctx_len + len(ending)
            row = tokens[i, :length]  # (length,)
            # [None] 在最前面插入一个新维度，作为批次维
            row_logits, _ = model(row[None])  # (1, length, V)
            row_logits = row_logits[0]  # (length, V)
            # 第 p 个 token 由第 p - 1 个位置的 logits 预测
            pred_logits = row_logits[ctx_len - 1 : length - 1]  # (len(ending), V)
            targets = row[ctx_len:length]  # (len(ending),)
            expected.append(F.cross_entropy(pred_logits, targets).item())

        torch.testing.assert_close(losses, torch.tensor(expected))


@pytest.mark.slow
def test_load_hellaswag():
    """验证集共 10,042 道题，每题 4 个选项，label 为 "0" 到 "3"（首次运行需下载）"""
    examples = load_hellaswag()

    assert len(examples) == 10042
    assert all(len(ex["endings"]) == 4 for ex in examples)
    assert all(ex["label"] in {"0", "1", "2", "3"} for ex in examples)


def test_evaluate_hellaswag_counts_correct_predictions():
    torch.manual_seed(0)
    config = GPTConfig(block_size=32, n_layer=2, n_head=2, n_embd=16, vocab_size=50257)
    model = GPT(config)
    model.eval()
    example_1 = {**EXAMPLE, "label": "3"}
    example_2 = {**EXAMPLE, "label": "0"}
    examples_1 = [example_1, example_2]

    tokens, mask, _ = render_example(EXAMPLE)
    logits, _ = model(tokens)
    losses = ending_losses(logits, tokens, mask)
    p = losses.argmin().item()

    example_3 = {**EXAMPLE, "label": str(p)}
    example_4 = {**EXAMPLE, "label": str((p + 1) % 4)}
    examples_2 = [example_3, example_4]

    res_1 = evaluate_hellaswag(model, examples_1, "cpu")
    res_2 = evaluate_hellaswag(model, examples_2, "cpu")

    assert res_1["acc"] == 0.5
    assert res_2["acc_norm"] == 0.5
    assert model.training
