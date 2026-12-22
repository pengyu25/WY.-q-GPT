"""训练过程中用固定开头生成样例"""

import torch

from gpt.data import ENCODING
from gpt.model import GPT


def generate_samples(
    model: GPT,
    prompt: str,
    num_samples: int,
    max_new_tokens: int,
    device: str,
    seed: int = 42,
    top_k: int = 50,
) -> list[str]:
    """用固定的随机种子续写 prompt，返回 num_samples 段文本（含 prompt），结束后恢复训练模式"""
    # 开头加 <|endoftext|> 告诉模型这里开始一篇新文章，开头是 prompt
    ids = [ENCODING.eot_token, *ENCODING.encode_ordinary(prompt)]
    tokens = torch.tensor(ids, dtype=torch.long, device=device).repeat(
        num_samples, 1
    )  # (B, T)
    generator = torch.Generator(device=device).manual_seed(seed)
    model.eval()
    output = model.generate(
        tokens, max_new_tokens, temperature=1.0, top_k=top_k, generator=generator
    )
    model.train()
    return [ENCODING.decode(row) for row in output[:, 1:].tolist()]
