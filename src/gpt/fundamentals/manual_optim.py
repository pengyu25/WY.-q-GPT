import torch


@torch.no_grad()
def adamw_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    step: int,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> None:
    """对一个参数做一步 AdamW 更新，原地修改 param、m 和 v

    step 从 1 开始计数；m 和 v 与 param 形状相同，第一步之前为全 0
    """
    param.mul_(1 - lr * weight_decay)  # 权重衰减: p = p·(1 − lr·λ)
    m.mul_(beta1).add_(grad, alpha=1 - beta1)  # 一阶矩: m = β₁m + (1−β₁)g
    v.mul_(beta2).add_(grad**2, alpha=1 - beta2)  # 二阶矩: v = β₂v + (1−β₂)g²
    m_hat = m / (1 - beta1**step)  # 偏差修正: m̂ = m/(1−β₁ᵗ)
    v_hat = v / (1 - beta2**step)  # 偏差修正: v̂ = v/(1−β₂ᵗ)
    # alpha 只接受单个数，不能传张量
    param.sub_(m_hat / (v_hat.sqrt() + eps), alpha=lr)  # 更新: p = p − lr·m̂/(√v̂ + ε)


@torch.no_grad()
def clip_grad_norm(grads: list[torch.Tensor], max_norm: float) -> torch.Tensor:
    """把所有梯度的全局范数限制在 max_norm 以内，原地修改，返回裁剪前的全局范数"""
    total = sum((g**2).sum() for g in grads).sqrt()
    if total.item() > max_norm:
        coef = max_norm / (total.item() + 1e-6)
        for g in grads:
            g.mul_(coef)
    return total
