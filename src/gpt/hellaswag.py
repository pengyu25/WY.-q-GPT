"""HellaSwag 常识推理评估：把每个选项接在情景后面，选平均损失最低的选项"""

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import nn

from gpt.data import ENCODING

# 固定数据集版本，保证在任何电脑上下载到的都是同一份数据
HELLASWAG_REPO = "Rowan/hellaswag"
HELLASWAG_REVISION = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
HELLASWAG_VAL_FILE = "data/validation-00000-of-00001.parquet"


def load_hellaswag() -> list[dict]:
    """下载（首次）并读取 HellaSwag 验证集，返回 10,042 道题，每道题是一个字典"""
    # hf_hub_download 第一次运行时下载文件，以后直接从 HF_HOME 读取，返回本地路径
    path = hf_hub_download(
        HELLASWAG_REPO,
        HELLASWAG_VAL_FILE,
        repo_type="dataset",
        revision=HELLASWAG_REVISION,
    )
    # pq.read_table 读取 parquet 文件
    return pq.read_table(path).to_pylist()


def render_example(example: dict) -> tuple[torch.Tensor, torch.Tensor, int]:
    """把一道题拼成 4 行：情景 + 选项，返回 tokens 与 mask（均为 (4, L)）和正确答案的编号

    较短的行在末尾补 0；mask 在选项 token 的位置为 1，其余为 0
    """
    # 取出情景文字，并编码为 token id 列表
    ctx_tokens = ENCODING.encode_ordinary(example["ctx"])
    # 编码选项，添加空格来分割情景和选项
    ending_tokens = [ENCODING.encode_ordinary(" " + e) for e in example["endings"]]
    # 计算最长的一行有多长
    length = max(len(ctx_tokens) + len(e) for e in ending_tokens)
    # 创建全 0 张量，再逐行填入
    tokens = torch.zeros((4, length), dtype=torch.long)
    mask = torch.zeros((4, length), dtype=torch.long)
    for i, ending in enumerate(ending_tokens):
        row = ctx_tokens + ending
        tokens[i, : len(row)] = torch.tensor(row)
        mask[i, len(ctx_tokens) : len(row)] = 1
    # label是正确答案
    return tokens, mask, int(example["label"])


def ending_losses(
    logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """返回 4 个选项各自的平均 token 损失，形状 (4,)；logits 为 (4, L, V)"""
    pre_logits = logits[:, :-1]  # (4, L-1, V)
    targets = tokens[:, 1:]  # (4, L-1)
    target_mask = mask[:, 1:]  # (4, L-1)
    V = logits.size(-1)
    losses = F.cross_entropy(
        pre_logits.reshape(-1, V), targets.reshape(-1), reduction="none"
    ).view(targets.shape)  # (4, L-1)
    losses_masked = (losses * target_mask).sum(dim=1)
    return losses_masked / target_mask.sum(dim=1)


@torch.no_grad()
def evaluate_hellaswag(
    model: nn.Module, examples: list[dict], device: str
) -> dict[str, float]:
    """逐题评估，返回 {"acc": ..., "acc_norm": ...}，结束后恢复训练模式"""
    model.eval()
    correct_norm = 0
    correct_sum = 0
    for ex in examples:
        # 逐题 render_example
        tokens, mask, label = render_example(ex)
        tokens, mask = tokens.to(device), mask.to(device)
        logits, _ = model(tokens)
        losses = ending_losses(logits, tokens, mask)
        ending_lens = mask.sum(dim=1)  # (4,) 每个选项的 token 数
        pred_norm = losses.argmin().item()  # 按平均损失选，对应 acc_norm
        pred_sum = (losses * ending_lens).argmin().item()  # 按总损失选，对应 acc
        # 两种预测分别和 label 比较，累加正确数
        if pred_norm == label:
            correct_norm += 1
        if pred_sum == label:
            correct_sum += 1
    num_examples = len(examples)
    acc_norm = correct_norm / num_examples
    acc = correct_sum / num_examples
    model.train()
    return {"acc": acc, "acc_norm": acc_norm}
