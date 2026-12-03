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
