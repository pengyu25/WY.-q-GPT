import pytest
import torch

from gpt.fundamentals.manual_optim import adamw_step, clip_grad_norm


@pytest.mark.parametrize("weight_decay", [0.0, 1.0])
def test_adamw_step_matches_torch(weight_decay):
    torch.manual_seed(0)
    ours = torch.randn(3, 4, dtype=torch.float64)
    # 把张量包装成"可训练参数"，默认 requires_grad=True
    reference = torch.nn.Parameter(ours.clone())
    # eps 取得比默认的 1e-8 大，才能发现 eps 误放进根号之类的错误
    hparams = {"lr": 0.1, "eps": 1e-3, "weight_decay": weight_decay}
    optimizer = torch.optim.AdamW([reference], **hparams)

    m = torch.zeros_like(ours)
    v = torch.zeros_like(ours)
    for step in range(1, 11):
        grad = torch.randn_like(ours)  # 每步换一个随机梯度，有正有负
        adamw_step(ours, grad, m, v, step, **hparams)
        reference.grad = grad
        optimizer.step()
        # .detach()：取出 reference 的数值，不带梯度信息，方便比较
        torch.testing.assert_close(ours, reference.detach())


@pytest.mark.parametrize("max_norm", [0.5, 1000.0])  # 需要裁剪、不需要裁剪
def test_clip_grad_norm_matches_torch(max_norm):
    torch.manual_seed(0)
    params = [
        torch.nn.Parameter(torch.zeros(shape)) for shape in [(3, 4), (5,), (2, 2, 2)]
    ]
    grads = [torch.randn_like(p) for p in params]
    for p, g in zip(params, grads):
        p.grad = g.clone()  # 手动把梯度传入p中

    ours = clip_grad_norm(grads, max_norm)
    reference = torch.nn.utils.clip_grad_norm_(params, max_norm)

    torch.testing.assert_close(ours, reference)
    for p, g in zip(params, grads):
        torch.testing.assert_close(g, p.grad)
