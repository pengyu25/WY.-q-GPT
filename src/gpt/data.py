import numpy as np
import tiktoken

# GPT-2 的 BPE 编码器
ENCODING = tiktoken.get_encoding("gpt2")


def tokenize_document(text: str) -> np.ndarray:
    """把一篇文档编码成一维 uint16 数组，开头加 <|endoftext|> 标记文档边界

    用 encode_ordinary 编码，正文中的 "<|endoftext|>" 字样只当作普通文字
    """
    ids = ENCODING.encode_ordinary(text)  # 字符串 → list[int]
    # 在开头加上结束符并转成 uint16 数组
    return np.array([ENCODING.eot_token, *ids], dtype=np.uint16)
