import torch
import torch.nn.functional as F


class LinearFunction(torch.autograd.Function):
    """手写反向的线性层: y = x @ weight.T + bias。

    形状: x (N, in), weight (out, in), bias (out,)，输出 y (N, out)。
    """

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        """手写前向传播，保存反向传播需要用到的x、weight"""
        ctx.save_for_backward(x, weight)
        # x(N, in) @ weight.T(in, out) + bias(out,) -> (N, out)
        return x @ weight.T + bias

    @staticmethod
    def backward(
        ctx, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """手写反向传播，取出前向传播时保存的x、weight，依照公式 上游梯度 * 局部梯度 计算"""
        x, weight = ctx.saved_tensors
        grad_x = grad_out @ weight  # grad_out(N, out) @ weight(out, in) -> (N, in)
        grad_weight = grad_out.T @ x  # grad_out.T(out, N) @ x(N, in) -> (out, in)
        grad_bias = grad_out.sum(0)  # -> (out,)
        return grad_x, grad_weight, grad_bias


class CrossEntropyFunction(torch.autograd.Function):
    """手写的交叉熵计算类：
    log_p = logits - logsumexp(logits)
    loss = -(1/N) * Σ_n log_p[n, target[n]]

    形状：logits (N, V), target (N,)，输出 loss 为标量。
    """

    @staticmethod
    def forward(ctx, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """手写交叉熵计算，保存反向传播需要的log_p、target"""
        # p为logits经softmax运算后得到的probs，由于L_n = -log_p[t]，直接求log_p
        # 若无keepdim=True，logsumexp求和的维度会消失，得到的张量大小为(N,)，
        # 广播时与logits.shape[1]=V对应，大小不等无法广播
        log_p = logits - torch.logsumexp(logits, dim=1, keepdim=True)  # (N, V)
        N = logits.shape[0]
        ctx.save_for_backward(log_p, target)  # 反向传播需要用到p，取出后直接exp(log_p)
        # 直接log_p[target]取出的是log_p的第target[n]行，使用torch.arange(N)
        # 依次取出每一行，再依次按照target中的元素取出对应的元素
        # log_p[torch.arange(N), target] 为 (N,)，取负号求平均后为标量
        loss = -log_p[torch.arange(N), target].mean()
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        """手写交叉熵的反向传播，取出计算交叉熵时保存的log_p、target"""
        log_p, target = ctx.saved_tensors
        p = torch.exp(log_p)  # (N, V)
        N, V = p.shape
        onehot = F.one_hot(target, num_classes=V).to(p.dtype)  # (N, V)
        # dL/dz = ((p - onehot(target)) / N) * grad_out，grad_out 为标量
        grad_logits = (p - onehot) / N * grad_out  # (N, V)
        # backward返回的梯度要与forward的ctx后的形参一一对应，这里target没有导数，所以返回None
        return grad_logits, None
