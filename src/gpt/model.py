from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

# HF 用 Conv1D 实现的 4 类线性层，权重按 (in, out) 存储，加载时需要转置
HF_TRANSPOSED = (
    "attn.c_attn.weight",
    "attn.c_proj.weight",
    "mlp.c_fc.weight",
    "mlp.c_proj.weight",
)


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


class CausalSelfAttention(nn.Module):
    """多头注意力类"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        # 拆头的方式是把 C 个通道平均分给 n_head 个头，每个头分到 head_dim = C / n_head 个
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd 需要能被 n_head 整除")
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        # (B, T, C) → (B, T, 3C), 一次算出所有头的 Q、K、V
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # (B, T, C) → (B, T, C), 把各个头拼回后的结果再做一次投影，混合不同头的信息
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        # mask = torch.tril(
        #     torch.ones(config.block_size, config.block_size, dtype=torch.bool)
        # )
        # 掩码也需要搬到GPU上，用register_buffer 注册
        # 前两维的 1 可以广播到 (B, n_head)
        # 按最长的 block_size 构造一次，前向时根据实际长度 T 取前 T 行 T 列：self.mask[:, :, :T, :T]
        # persistent=False 表示不保存到 state_dict 里
        # self.register_buffer(
        #     "mask",
        #     mask.view(1, 1, config.block_size, config.block_size),
        #     persistent=False,
        # )
        # 由于 forward 中直接使用 F.scaled_dot_product_attention， mask 缓冲区无需使用，暂时注释掉

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_attn(x)  # (B, T, 3C)
        q, k, v = qkv.split(C, dim=2)  # 各 (B, T, C)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)

        # @ 只对最后两维做矩阵乘法，前面的维度都当作批量维度，各自独立计算, 可以同时算出所有头的结果
        # att = q @ k.transpose(-2, -1) * self.head_dim**-0.5  # (B, nh, T, T)
        # att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        # weight = torch.softmax(att, dim=-1)
        # y = weight @ v  # (B, nh, T, hd)
        # 上述为我手写的注意力计算，由于不使用 Flash Attention 会导致显存峰值超出上限，这里暂时先直接使用 torch 库中的内容
        # 使用 SDPA 是为了不保存 (B, nh, T, T) 的分数矩阵，T=1024 时显存从 8.6 GiB 降到 5.2 GiB
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # (B, nh, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        context = self.c_proj(y)
        return context


class MLP(nn.Module):
    """逐位置前馈网络：先升到 4C 维，经过 GELU，再投影回 C 维"""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        # (B, T, C) → (B, T, 4C)
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        # GPT-2 使用 tanh 近似的 GELU；没有参数，属性名不影响加载 HF 权重
        self.gelu = nn.GELU(approximate="tanh")
        # (B, T, 4C) → (B, T, C)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.c_fc(x)  # (B, T, 4C)
        hidden = self.gelu(hidden)  # (B, T, 4C)
        return self.c_proj(hidden)  # (B, T, C)


class Block(nn.Module):
    """Transformer Block：pre-norm 结构的注意力子层与 MLP 子层，各带一条残差

    post-norm: x = LN(x + f(x))
    每个 LN 都会对梯度重新缩放和投影，层数一多，梯度在路上会被反复改变。
    所以 post-norm 必须用 warmup 和较小的学习率，否则训练容易发散。

    pre-norm: x = x + f(LN(x))
    x_L = x_0 + f_1(...) + f_2(...) + ... + f_L(...)
    对 x_0 求导时，其中有一项恰好是单位矩阵，梯度可以直接原样传回第一层。
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    """GPT类

    输入：idx (B, T)，targets (B, T)(可选)
    输出：logits (B, T, V)，loss，不传 targets 时 loss 为 None
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        # wte: token 嵌入，输出：(B, T, C)
        # wpe: 位置嵌入，输出：(T, C)
        # h: L 个 block，输出：(B, T, C)
        # ln_f：最后一次归一化，输出：(B, T, C)
        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(config.vocab_size, config.n_embd),
                "wpe": nn.Embedding(config.block_size, config.n_embd),
                "h": nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                "ln_f": nn.LayerNorm(config.n_embd),
            }
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight  # 与wte共享权重
        self._init_weights()

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        T = idx.shape[1]
        if T > self.config.block_size:
            raise ValueError(f"序列长度 {T} 超过 block_size {self.config.block_size}")
        token_emb = self.transformer.wte(idx)  # (B, T, C)
        pos = torch.arange(T, device=idx.device)
        position_emb = self.transformer.wpe(pos)  # (T, C)
        x = token_emb + position_emb  # (B, T, C)
        for block in self.transformer.h:
            x = block(x)  # (B, T, C)
        x = self.transformer.ln_f(x)  # (B, T, C)
        logits = self.lm_head(x)  # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size), targets.reshape(-1)
            )
        return logits, loss

    def _init_weights(self) -> None:
        """Linear 和 Embedding 用 std 0.02，c_proj 再乘 1/√(2L)，bias 置零，LayerNorm 保持默认。"""
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = 0.02
                if name.endswith("c_proj"):
                    # pre-norm 的残差流 x_L = x_0 + f_1 + ... + f_2L，每层有注意力和 MLP
                    # 两个分支，共 2L 项。设各分支输出独立、方差都为 σ²，则分支部分的总
                    # 方差为 2L·σ²，会随层数增长。分支输出由 c_proj 产生（bias 为 0），
                    # 权重乘以 a 时输出方差变为 a²·σ²，总方差为 a²·2L·σ²。
                    # 取 a = 1/√(2L)，总方差保持为 σ²，与层数无关。
                    std *= (2 * self.config.n_layer) ** -0.5
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @classmethod
    def from_hf_state_dict(cls, hf_state_dict: dict[str, torch.Tensor]) -> "GPT":
        """用 HF GPT-2 的 state_dict 创建模型

        输入: HF GPT-2 的 state_dict（如 GPT2LMHeadModel.state_dict()）
        输出: 加载了这份权重的 GPT 模型

        HF 的 GPT-2 用的是 transformers 自定义的 Conv1D 类，权重的储存方式不同
        nn.Linear: 公式: y = x @ Wᵀ + b，权重: (out, in)
        Conv1D: 公式: y = x @ W + b，权重: (in, out)
        attn.c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj 需要转置
        转置后存储方式和 nn.Linear 一致，计算结果相同
        """
        model = cls(GPTConfig())
        new_sd = {}
        for name, tensor in hf_state_dict.items():
            if name.endswith(HF_TRANSPOSED):
                tensor = tensor.T
            new_sd[name] = tensor
        model.load_state_dict(new_sd, strict=True)
        return model

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """输入: idx (B, T)，输出: (B, T + max_new_tokens)

        不会提前停止，每次都生成正好 max_new_tokens 个 token
        temperature 为 0 时是贪心生成
        top_k 为 None 时不截断
        generator 用于控制随机数，使结果可以复现
        调用前应该先调用 .eval()
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            next_token = sample_next_token(
                logits=logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
            idx = torch.cat((idx, next_token), dim=1)
        return idx


def sample_next_token(
    logits: torch.Tensor,  # (B, V)，最后一个位置的 logits
    temperature: float = 1.0,  # temperature=0 表示贪心生成
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """输入: logits (B, V)，输出: token_ids (B, 1)

    temperature 为 0 时是贪心生成
    top_k 为 None 时不截断
    generator 用于控制随机数，使结果可以复现
    """
    if temperature < 0:
        raise ValueError(f"temperature 必须 ≥ 0，收到 {temperature}")
    if temperature == 0:
        token_ids = torch.argmax(logits, dim=-1, keepdim=True)
    else:
        if top_k is not None:
            top_k = min(top_k, logits.size(-1))
            # values：每一行最大的 k 个 logits，从大到小排列
            # indices：这些值在原来那一行中的位置，也就是 token id
            values, _ = torch.topk(logits, top_k, dim=-1)
            threshold = values[:, -1:]  # (B, 1)
            # logits < threshold 会把 (B, 1) 广播到 (B, V)，得到一个布尔掩码：低于本行阈值的位置为 True
            logits = logits.masked_fill(logits < threshold, float("-inf"))
        probs = torch.softmax(logits / temperature, dim=-1)
        # 输出每一行抽中的类别编号（也就是 token id），dtype 为 long
        token_ids = torch.multinomial(probs, num_samples=1, generator=generator)
    return token_ids


def flops_per_token(config: GPTConfig, seq_len: int) -> int:
    """训练时每个 token 的浮点运算次数：6N（带权重的矩阵乘法）+ 12·L·T·C（注意力）"""
    # 参与矩阵乘法的权重个数：每个 Block 12C²，加上与 wte 共享的 lm_head（VC）
    N = 12 * config.n_layer * config.n_embd**2 + config.vocab_size * config.n_embd
    return 6 * N + 12 * config.n_layer * seq_len * config.n_embd
