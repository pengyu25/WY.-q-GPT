import pytest
import torch

from gpt.fundamentals.scalar_autograd import Value


def test_matches_torch_on_example():
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    f = Value(-2.0)

    a_t = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)
    c_t = torch.tensor(10.0, dtype=torch.float64, requires_grad=True)
    f_t = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)

    e = a * b
    d = e + c
    L = d * f

    e_t = a_t * b_t
    d_t = e_t + c_t
    L_t = d_t * f_t

    L.backward()
    L_t.backward()

    assert b.grad == pytest.approx(b_t.grad.item())
    assert a.grad == pytest.approx(a_t.grad.item())
    assert c.grad == pytest.approx(c_t.grad.item())
    assert f.grad == pytest.approx(f_t.grad.item())


def test_reused_node_accumulates():
    a = Value(2.0)
    b = Value(-3.0)

    a_t = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)

    c = a + a
    d = a * b + a * c

    c_t = a_t + a_t
    d_t = a_t * b_t + a_t * c_t

    d.backward()
    d_t.backward()

    assert a.grad == pytest.approx(a_t.grad.item())


def test_shared_intermediate_node():
    x = Value(2.0)
    h = x * x
    z = h + h

    x_t = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    h_t = x_t * x_t
    z_t = h_t + h_t

    z.backward()
    z_t.backward()

    assert x.grad == pytest.approx(x_t.grad.item())


def test_pow_and_tanh():
    # a³ = 0.125，tanh 处在非饱和区，梯度明显不为 0
    a = Value(0.5)
    a_t = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)

    L = (a**3).tanh()
    L_t = torch.tanh(a_t**3)

    L.backward()
    L_t.backward()

    assert a.grad == pytest.approx(a_t.grad.item())


@pytest.mark.parametrize(
    "fn",
    [
        lambda x, y: x - y,
        lambda x, y: x / y,
        lambda x, y: -x + y,
    ],
)
def test_composite_ops(fn):
    a = Value(3.0)
    b = Value(5.0)
    a_t = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)

    fn(a, b).backward()
    fn(a_t, b_t).backward()

    assert a.grad == pytest.approx(a_t.grad.item())
    assert b.grad == pytest.approx(b_t.grad.item())


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: 2 * x + 1,
        lambda x: 1 - x,
        lambda x: 3 / x,
    ],
)
def test_mixed_with_numbers(fn):
    a = Value(3.0)
    a_t = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)

    fn(a).backward()
    fn(a_t).backward()

    assert a.grad == pytest.approx(a_t.grad.item())


def test_neuron():
    # tanh 的输入为 0.5×(-1.0) + (-0.3)×2.0 + 0.1 = -1.0，处在非饱和区
    w1 = Value(0.5)
    x1 = Value(-1.0)
    w2 = Value(-0.3)
    x2 = Value(2.0)
    b = Value(0.1)

    w1_t = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    x1_t = torch.tensor(-1.0, dtype=torch.float64, requires_grad=True)
    w2_t = torch.tensor(-0.3, dtype=torch.float64, requires_grad=True)
    x2_t = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)

    L = (w1 * x1 + w2 * x2 + b).tanh()
    L_t = torch.tanh(w1_t * x1_t + w2_t * x2_t + b_t)

    L.backward()
    L_t.backward()

    nodes = [w1, x1, w2, x2, b]
    tensors = [w1_t, x1_t, w2_t, x2_t, b_t]
    names = ["w1", "x1", "w2", "x2", "b"]

    for name, node, tensor in zip(names, nodes, tensors):
        assert node.grad == pytest.approx(tensor.grad.item()), f"{name} 的梯度不一致"
