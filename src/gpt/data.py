import numpy as np
import tiktoken
import torch

# GPT-2 的 BPE 编码器
ENCODING = tiktoken.get_encoding("gpt2")


def tokenize_document(text: str) -> np.ndarray:
    """把一篇文档编码成一维 uint16 数组，开头加 <|endoftext|> 标记文档边界

    用 encode_ordinary 编码，正文中的 "<|endoftext|>" 字样只当作普通文字
    """
    ids = ENCODING.encode_ordinary(text)  # 字符串 → list[int]
    # 在开头加上结束符并转成 uint16 数组
    return np.array([ENCODING.eot_token, *ids], dtype=np.uint16)


class TokenLoader:
    """从一维 token 流中按顺序取出 batch，读到末尾后回到开头"""

    def __init__(self, tokens: np.ndarray, batch_size: int, seq_len: int) -> None:
        if batch_size * seq_len + 1 > tokens.size:
            raise ValueError(
                f"当前 token 总数为: {tokens.size}，至少需要 {batch_size * seq_len + 1}"
            )
        self.tokens = tokens
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.position = 0  # 记录读到了哪里

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 x 和 y，形状都是 (B, T)，dtype 为 int64；y 是 x 的下一个 token"""
        B = self.batch_size
        T = self.seq_len
        batch_len = B * T + 1
        buf = self.tokens[self.position : self.position + batch_len]
        # nn.Embedding 能传入 int32 或 int64，F.cross_entropy 只能传入 int64
        buf_tensor = torch.from_numpy(buf.astype(np.int64))
        # 步长为 1 的一维切片仍然连续，可以用 view
        x = buf_tensor[:-1].view(B, T)
        y = buf_tensor[1:].view(B, T)
        self.position += B * T
        if self.tokens.size - self.position < batch_len:
            self.position = 0
        return x, y
