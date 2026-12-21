from collections.abc import Iterable, Iterator
from pathlib import Path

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

    def state_dict(self) -> dict:
        return {"position": self.position}

    def load_state_dict(self, state_dict: dict) -> None:
        self.position = state_dict["position"]


class ShardedTokenLoader:
    """按顺序从多个分片文件中取 batch，内存中只保留当前分片，全部读完后回到第一个"""

    def __init__(self, paths: list[Path], batch_size: int, seq_len: int) -> None:
        if not paths:
            raise ValueError(f"paths: {paths} 为空")
        self.paths = paths
        self.batch_size = batch_size
        self.seq_len = seq_len
        self._load_shard(0)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.loader.next_batch()
        if self.loader.position == 0:
            index = (self.shard_index + 1) % len(self.paths)
            self._load_shard(index)
        return x, y

    def _load_shard(self, index: int) -> None:
        self.shard_index = index
        tokens = np.load(self.paths[index])
        self.loader = TokenLoader(tokens, self.batch_size, self.seq_len)

    def state_dict(self) -> dict:
        return {"shard_index": self.shard_index, "position": self.loader.position}

    def load_state_dict(self, state_dict: dict) -> None:
        self._load_shard(state_dict["shard_index"])
        self.loader.position = state_dict["position"]


def iter_shards(
    documents: Iterable[np.ndarray], shard_size: int
) -> Iterator[np.ndarray]:
    """把逐篇的 token 数组拼成连续的流，每满 shard_size 个 token 产出一个分片

    最后不足 shard_size 的部分也作为一个（较短的）分片产出
    """
    if shard_size <= 0:
        raise ValueError(f"shard_size 必须为正数，当前为 {shard_size}")
    buffer = np.empty(shard_size, dtype=np.uint16)
    filled = 0
    for doc in documents:
        pos = 0
        while pos < len(doc):
            remaining = len(doc) - pos
            space = shard_size - filled
            n = min(remaining, space)
            buffer[filled : filled + n] = doc[pos : pos + n]
            filled += n
            pos += n
            if filled == len(buffer):
                yield buffer
                # yield 后需要新建缓冲区
                buffer = np.empty(shard_size, dtype=np.uint16)
                filled = 0
    if filled > 0:
        yield buffer[:filled]


def tokenize_documents(texts: list[str]) -> list[np.ndarray]:
    """批量编码多篇文档，结果与逐篇调用 tokenize_document 相同"""
    ids_list = ENCODING.encode_ordinary_batch(texts, num_threads=8)
    return [np.array([ENCODING.eot_token, *ids], dtype=np.uint16) for ids in ids_list]
