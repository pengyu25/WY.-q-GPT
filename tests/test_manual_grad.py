import torch
import torch.nn.functional as F

from gpt.fundamentals.manual_grad import CrossEntropyFunction, LinearFunction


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


def make_cross_entropy_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    """固定随机种子，生成 CrossEntropy 的 float64 输入：logits (4, 7)、target (4,)。"""
    torch.manual_seed(0)
    # requires_grad记录一个张量是否需要梯度，为True式有一下效果
    # 1、每一步运算都会被记录到计算图里，结果会有 grad_fn。
    # 2、调用 backward() 时，它的梯度会被算出来，存进 .grad。
    logits = torch.randn(4, 7, dtype=torch.float64, requires_grad=True)
    target = torch.randint(low=0, high=7, size=(4,))
    return logits, target


def test_cross_entropy_forward_matches_torch():
    logits, target = make_cross_entropy_inputs()
    loss = CrossEntropyFunction.apply(logits, target)
    loss_f = F.cross_entropy(logits, target)

    torch.testing.assert_close(loss, loss_f)


def test_cross_entropy_gradcheck():
    logits, target = make_cross_entropy_inputs()

    # 由于target不需要梯度，所以这里使用lambda保持target固定，这样gradcheck不会计算target的梯度
    torch.autograd.gradcheck(lambda z: CrossEntropyFunction.apply(z, target), (logits,))


def test_cross_entropy_large_logits():
    logits, target = make_cross_entropy_inputs()
    loss = CrossEntropyFunction.apply(logits * 1000, target)

    # 在值既不是 inf、也不是 nan 时才返回 True
    assert torch.isfinite(loss)
