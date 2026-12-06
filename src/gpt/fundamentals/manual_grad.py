import torch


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
