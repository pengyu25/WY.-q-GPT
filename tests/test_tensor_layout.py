import itertools

import pytest
import torch


def read_by_stride(
    flat: torch.Tensor,
    offset: int,
    stride: tuple[int, ...],
    index: tuple[int, ...],
) -> int:
    """按 offset + Σ index[d] × stride[d] 从一维数据 flat 中取出元素。"""
    return flat[offset + sum(i * s for i, s in zip(index, stride))].item()


def test_transpose_shares_storage():
    x = torch.arange(6).view(2, 3)
    t = x.T
    assert t.stride() == (1, 3)
    assert x.data_ptr() == t.data_ptr()
    assert not t.is_contiguous()


def test_view_requires_compatible_stride():
    x = torch.arange(6).view(2, 3)
    t = x.T
    with pytest.raises(RuntimeError):
        t.view(6)
    c = t.contiguous()
    assert torch.equal(c.view(6), torch.tensor([0, 3, 1, 4, 2, 5]))
    assert c.view(6).data_ptr() != x.data_ptr()
    assert t.view(3, 1, 2).stride() == (1, 6, 3)


def test_expand_has_zero_stride():
    x = torch.tensor([1, 2, 3])
    e = x.expand(4, 3)
    assert e.stride() == (0, 1)
    assert x.data_ptr() == e.data_ptr()


def test_stride_formula():
    x = torch.arange(6).view(2, 3)
    cases = [
        (x.T, x.flatten()),
        (x[:, 1], x.flatten()),
        (x.T.view(3, 1, 2), x.flatten()),
        (torch.arange(24).view(4, 6)[:, ::2].view(12), torch.arange(24)),
    ]
    for t, flat in cases:
        for index in itertools.product(*(range(n) for n in t.shape)):
            assert t[index] == read_by_stride(
                flat, t.storage_offset(), t.stride(), index
            )


def test_view_mutation_visible():
    x = torch.arange(6).view(2, 3)
    v = x.view(3, 2)
    v[0, 0] = 100
    assert x[0, 0] == 100
