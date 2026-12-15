import numpy as np

from gpt.data import ENCODING, tokenize_document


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
