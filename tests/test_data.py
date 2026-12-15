import numpy as np
import pytest
import torch

from gpt.data import ENCODING, TokenLoader, tokenize_document


def test_tokenize_document_round_trip():
    text = "Hello, 你好！\nsecond line 🚀"
    tokens = tokenize_document(text)

    assert ENCODING.decode(tokens[1:].tolist()) == text


def test_tokenize_document_has_single_eot():
    tokens = tokenize_document("before <|endoftext|> after")

    assert tokens[0] == ENCODING.eot_token
    assert (tokens == ENCODING.eot_token).sum() == 1


def test_tokenize_document_dtype_and_shape():
    tokens = tokenize_document("Hello")

    assert tokens.dtype == np.uint16
    assert tokens.ndim == 1


@pytest.mark.parametrize(
    ("n_tokens", "expected_starts"),
    [
        (13, [10, 16, 10]),  # 取完第一个 batch 后恰好剩 B×T + 1 个，还能再取一个
        (12, [10, 10, 10]),  # 差一个，回到开头
    ],
)
def test_token_loader_advances_and_wraps(n_tokens, expected_starts):
    tokens = np.arange(10, 10 + n_tokens, dtype=np.uint16)
    loader = TokenLoader(tokens, batch_size=2, seq_len=3)
    for start in expected_starts:
        x, _ = loader.next_batch()
        assert x[0, 0].item() == start


def test_token_loader_first_batch():
    tokens = np.arange(10, 23, dtype=np.uint16)
    loader = TokenLoader(tokens, batch_size=2, seq_len=3)
    x, y = loader.next_batch()

    assert torch.equal(x, torch.tensor([[10, 11, 12], [13, 14, 15]]))
    assert torch.equal(y, torch.tensor([[11, 12, 13], [14, 15, 16]]))
    assert x.dtype == torch.int64
    assert y.dtype == torch.int64


def test_token_loader_rejects_short_stream():
    tokens1 = np.arange(10, 16, dtype=np.uint16)
    tokens2 = np.arange(10, 17, dtype=np.uint16)
    with pytest.raises(ValueError):
        TokenLoader(tokens1, batch_size=2, seq_len=3)
    TokenLoader(tokens2, batch_size=2, seq_len=3)
