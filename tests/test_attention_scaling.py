import pytest
import torch


def dot_product_variance(d: int) -> tuple[float, float]:
    torch.manual_seed(0)
    q = torch.randn(100000, d, dtype=torch.float64)
    k = torch.randn(100000, d, dtype=torch.float64)
    scores = (q * k).sum(dim=1)
    var = scores.var()
    var_scaled = (scores / d**0.5).var()
    return var.item(), var_scaled.item()


@pytest.mark.parametrize("d", [16, 64, 256])
def test_dot_product_variance_equals_d(d):
    var, var_scaled = dot_product_variance(d)
    assert var == pytest.approx(d, rel=0.05)
    assert var_scaled == pytest.approx(1, rel=0.05)
