import torch
import torch.nn.functional as F

from gpt.fundamentals.manual_grad import LinearFunction


def make_linear_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """固定随机种子，生成 Linear 的 float64 输入：x (3, 4)、weight (5, 4)、bias (5,)。"""
    torch.manual_seed(0)
    x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(5, dtype=torch.float64, requires_grad=True)
    return x, weight, bias


def test_linear_forward_matches_torch():
    x, weight, bias = make_linear_inputs()

    y = LinearFunction.apply(x, weight, bias)
    y_f = F.linear(x, weight, bias)

    torch.testing.assert_close(y, y_f)


def test_linear_gradcheck():
    x, weight, bias = make_linear_inputs()

    # gradcheck 不通过时直接抛出 GradcheckError
    torch.autograd.gradcheck(LinearFunction.apply, (x, weight, bias))


def test_linear_uses_custom_backward():
    x, weight, bias = make_linear_inputs()

    y = LinearFunction.apply(x, weight, bias)

    assert type(y.grad_fn).__name__ == "LinearFunctionBackward"
