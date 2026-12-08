import torch
import torch.nn.functional as F

from gpt.fundamentals.manual_grad import (
    CrossEntropyFunction,
    GELUFunction,
    LayerNormFunction,
    LinearFunction,
)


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


def make_layer_norm_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """固定随机种子，生成 LayerNorm 的 float64 输入：x (4, 6)、weight (6,)、bias (6,)。"""
    torch.manual_seed(0)
    x = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(6, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(6, dtype=torch.float64, requires_grad=True)
    return x, weight, bias, 1e-5


def test_layer_norm_forward_matches_torch():
    x, weight, bias, eps = make_layer_norm_inputs()
    C = x.shape[1]
    y = LayerNormFunction.apply(x, weight, bias, eps)
    y_f = F.layer_norm(
        x, (C,), weight, bias, eps
    )  # (C,) 表示只对最后一维（长度为 C）归一化

    torch.testing.assert_close(y, y_f)


def test_layer_norm_gradcheck():
    x, weight, bias, eps = make_layer_norm_inputs()

    torch.autograd.gradcheck(
        lambda x, weight, bias: LayerNormFunction.apply(x, weight, bias, eps),
        (x, weight, bias),
    )


def test_layer_norm_grad_x_rows_sum_to_zero():
    # Σ_i dx[n, i] = Σ_i dxc[n, i] − C × mean(dxc[n])
    #              = Σ_i dxc[n, i] − C × (1/C) × Σ_i dxc[n, i]
    #              = 0
    x, weight, bias, eps = make_layer_norm_inputs()
    y = LayerNormFunction.apply(x, weight, bias, eps)

    # v = torch.randn_like(y) 生成一个和 y 形状、dtype、device 都相同的随机张量，元素服从标准正态分布。
    # backward() 需要从一个标量开始。 y 是 (4, 6) 的张量，不能直接调用。
    # dL/dy[n, j] = v[n, j]  →  dL/dy = v
    # 反向传播到 LayerNormFunction 时，传进 backward 的 grad_out 就是这个随机张量 v。
    (y * torch.randn_like(y)).sum().backward()
    row_sums = x.grad.sum(1)

    # torch.zeros_like(row_sums) 生成一个和 row_sums 形状、dtype 都相同的全 0 张量
    torch.testing.assert_close(row_sums, torch.zeros_like(row_sums))


def make_gelu_inputs() -> torch.Tensor:
    """固定随机种子，生成 GELUFunction 的 float64 输入: x (4, 6)。"""
    torch.manual_seed(0)
    # requires_grad_(True) 放在外面是为了让x成为叶子节点
    x = (3 * torch.randn(4, 6, dtype=torch.float64)).requires_grad_(True)
    return x


def test_gelu_forward_matches_torch():
    x = make_gelu_inputs()
    gelu = GELUFunction.apply(x)
    gelu_f = F.gelu(x, approximate="tanh")

    torch.testing.assert_close(gelu, gelu_f)


def test_gelu_gradcheck():
    x = make_gelu_inputs()

    torch.autograd.gradcheck(GELUFunction.apply, (x,))
