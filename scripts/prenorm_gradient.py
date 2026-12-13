"""对比 pre-norm 与 post-norm 在初始化时各层的梯度大小

把多个 Block 直接堆叠（不含 embedding 和 lm_head），输入随机张量，
令 loss = (out * g).sum()，g 为固定的随机上游梯度，然后记录每层的两个量：

- W-grad：该层 attn.c_attn.weight 的梯度范数，决定这一层每步更新多少
- dL/dx：残差流上该层输入处的梯度范数，反映梯度能否传回前面的层

两种结构用同一个种子创建，权重、输入和 g 完全相同，唯一区别是 LN 的位置。

初始化方案：
- default：PyTorch 默认初始化
- 浮点数（如 0.02、0.2）：线性层权重取 N(0, std²)，bias 置零
- gpt2：std = 0.02，两个 c_proj 再乘 1/√(2L)

实测结果（C=64、T=32、B=8，min dL/dx / |g| 为各层 dL/dx 的最小值与 |g| 之比）：
- pre-norm 在所有设置下 min dL/dx / |g| ≥ 1.00：dL/dx 从输出端的 |g| 往输入端单调增大，
  不会低于 |g|，这是残差恒等路径的保证；代价是靠近输入的层梯度更大
- post-norm 没有这个下界：默认初始化 L=96 时为 0.48，std=0.2、L=96 时为 0.26
  （seed=1 时为 0.08），且 dL/dx 在层间忽高忽低
- 0.02 或 gpt2 初始化：分支输出接近 0，两种网络都约等于恒等映射，各层梯度几乎相同，
  刚初始化时分不出两者
- gpt2 初始化下 W-grad 从 L=24 的约 8 降到 L=96 的约 4，正好是 √(24/96) = 1/2，
  来自 c_proj 的 1/√(2L) 缩放

本实验代码部分由AI完成编写
"""

import argparse

import torch
from torch import nn

from gpt.model import Block, GPTConfig


class PostNormBlock(Block):
    """参数与 Block 完全相同，只把 LN 移到残差相加之后"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln_1(x + self.attn(x))
        x = self.ln_2(x + self.mlp(x))
        return x


def parse_init(name: str) -> tuple[float | None, bool]:
    """把初始化方案名解析为 (权重 std, 是否对 c_proj 缩放 1/√(2L))；std 为 None 表示默认初始化"""
    if name == "default":
        return None, False
    if name == "gpt2":
        return 0.02, True
    return float(name), False


@torch.no_grad()
def init_weights(blocks: nn.Sequential, std: float, scale_proj: bool) -> None:
    """线性层权重取 N(0, std²)、bias 置零；LayerNorm 保持 γ=1、β=0"""
    n_layer = len(blocks)
    for name, module in blocks.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        module_std = std
        if scale_proj and name.endswith("c_proj"):
            module_std *= (2 * n_layer) ** -0.5
        module.weight.normal_(0.0, module_std)
        module.bias.zero_()


def layer_grad_norms(
    block_cls: type[Block],
    config: GPTConfig,
    init: str,
    batch_size: int,
    seed: int,
) -> tuple[list[float], list[float], float]:
    """返回 (各层 W-grad, 各层 dL/dx, |g|)"""
    torch.manual_seed(seed)
    blocks = nn.Sequential(*(block_cls(config) for _ in range(config.n_layer)))
    std, scale_proj = parse_init(init)
    if std is not None:
        init_weights(blocks, std, scale_proj)

    x = torch.randn(batch_size, config.block_size, config.n_embd)  # (B, T, C)
    # 逐层前向，保留每层输入的梯度（非叶子张量默认不保存 .grad）
    stream = []
    h = x.requires_grad_()
    for block in blocks:
        h.retain_grad()
        stream.append(h)
        h = block(h)  # (B, T, C)

    g = torch.randn_like(h)  # 固定的随机上游梯度，(B, T, C)
    loss = (h * g).sum()
    loss.backward()

    weight_grads = [block.attn.c_attn.weight.grad.norm().item() for block in blocks]
    stream_grads = [t.grad.norm().item() for t in stream]
    return weight_grads, stream_grads, g.norm().item()


def report(config: GPTConfig, init: str, batch_size: int, seed: int) -> None:
    pre_w, pre_x, g_norm = layer_grad_norms(Block, config, init, batch_size, seed)
    post_w, post_x, _ = layer_grad_norms(PostNormBlock, config, init, batch_size, seed)

    L = config.n_layer
    print(f"\n=== L={L}  init={init}  seed={seed}  |g|={g_norm:.1f} ===")
    print(f"{'layer':>5}  {'pre W-grad':>11}  {'post W-grad':>11}", end="")
    print(f"  {'pre dL/dx':>10}  {'post dL/dx':>10}")
    for i in sorted({0, L // 4, L // 2, 3 * L // 4, L - 1}):
        print(f"{i + 1:>5}  {pre_w[i]:>11.3g}  {post_w[i]:>11.3g}", end="")
        print(f"  {pre_x[i]:>10.3g}  {post_x[i]:>10.3g}")
    print(
        f"min dL/dx / |g|:  pre {min(pre_x) / g_norm:.2f}"
        f"  post {min(post_x) / g_norm:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--depths", type=int, nargs="+", default=[24, 96])
    parser.add_argument(
        "--inits", nargs="+", default=["default", "0.2", "0.02", "gpt2"]
    )
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for n_layer in args.depths:
        config = GPTConfig(
            block_size=args.seq_len,
            n_layer=n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
        )
        for init in args.inits:
            report(config, init, args.batch_size, args.seed)


if __name__ == "__main__":
    main()
