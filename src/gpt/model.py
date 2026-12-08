from dataclasses import dataclass


@dataclass
class GPTConfig:
    """GPT-2 模型结构配置"""

    # 词表大小：50000 个 BPE 合并结果 + 256 个字节 + 1 个 <|endoftext|>
    vocab_size: int = 50257
    block_size: int = 1024  # 最长上下文长度，也就是位置编码的个数
    n_layer: int = 12  # Block 的层数
    n_head: int = 12  # 注意力头数，每头维度 head_dim = 768 / 12 = 64
    n_embd: int = 768  # 每个 token 的特征维度


def count_parameters(config: GPTConfig) -> int:
    """计算参数总数

    公式：VC + TC + L × (12C² + 13C) + 2C
    V: vocab_size   词表大小
    T: block_size   最长上下文长度
    L: n_layer      Block 的层数
    C: n_embd      每个 token 的特征维度
    lm_head 因为和 wte 共享权重，所以不计入
    """
    V = config.vocab_size
    T = config.block_size
    L = config.n_layer
    C = config.n_embd
    embedding = V * C + T * C
    per_block = 12 * C**2 + 13 * C
    final_norm = 2 * C
    return embedding + L * per_block + final_norm
