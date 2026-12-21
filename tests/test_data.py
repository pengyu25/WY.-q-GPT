import numpy as np
import pytest
import torch

from gpt.data import (
    ENCODING,
    ShardedTokenLoader,
    TokenLoader,
    iter_shards,
    tokenize_document,
    tokenize_documents,
)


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


def test_iter_shards_splits_across_documents():
    documents = [
        np.arange(0, 3, dtype=np.uint16),
        np.arange(3, 7, dtype=np.uint16),
        np.arange(7, 9, dtype=np.uint16),
        np.arange(9, 14, dtype=np.uint16),
    ]

    shards = list(iter_shards(documents, shard_size=5))

    assert len(shards) == 3
    np.testing.assert_array_equal(shards[0], np.arange(0, 5, dtype=np.uint16))
    np.testing.assert_array_equal(shards[1], np.arange(5, 10, dtype=np.uint16))
    np.testing.assert_array_equal(shards[2], np.arange(10, 14, dtype=np.uint16))


def test_iter_shards_exact_multiple_has_no_empty_tail():
    documents = [
        np.arange(0, 3, dtype=np.uint16),
        np.arange(3, 7, dtype=np.uint16),
        np.arange(7, 9, dtype=np.uint16),
        np.arange(9, 10, dtype=np.uint16),
    ]

    shards = list(iter_shards(documents, shard_size=5))
    assert len(shards) == 2
    np.testing.assert_array_equal(shards[0], np.arange(0, 5, dtype=np.uint16))
    np.testing.assert_array_equal(shards[1], np.arange(5, 10, dtype=np.uint16))


def test_iter_shards_long_document_spans_several_shards():
    documents = [np.arange(0, 12, dtype=np.uint16)]

    shards = list(iter_shards(documents, 5))

    assert len(shards) == 3
    np.testing.assert_array_equal(shards[0], np.arange(0, 5, dtype=np.uint16))
    np.testing.assert_array_equal(shards[1], np.arange(5, 10, dtype=np.uint16))
    np.testing.assert_array_equal(shards[2], np.arange(10, 12, dtype=np.uint16))


def test_iter_shards_rejects_non_positive_size():
    documents = [np.arange(0, 12, dtype=np.uint16)]

    with pytest.raises(ValueError, match="shard_size"):
        list(iter_shards(documents, shard_size=0))


@pytest.mark.parametrize(
    "texts",
    [
        ["Hello, 你好！\nsecond line 🚀"],
        [
            "starts pulling up roofing.",
            "is using wrap to wrap a pair of skis.",
            "is holding a cube.",
            "falls.",
        ],
    ],
)
def test_tokenize_documents_matches_single(texts):
    documents = tokenize_documents(texts)
    expected = [tokenize_document(tx) for tx in texts]

    assert [d.tolist() for d in documents] == [d.tolist() for d in expected]
    assert all(d.dtype == np.uint16 for d in documents)


def test_sharded_loader_advances_and_wraps(tmp_path):
    path_0 = tmp_path / "train_000001.npy"
    path_1 = tmp_path / "train_000002.npy"
    paths = [path_0, path_1]
    np.save(path_0, np.arange(13, dtype=np.uint16))
    np.save(path_1, np.arange(100, 112, dtype=np.uint16))

    loader = ShardedTokenLoader(paths, 2, 3)
    starts = [loader.next_batch()[0][0, 0].item() for _ in range(5)]

    assert starts == [0, 6, 100, 0, 6]


def test_sharded_loader_rejects_empty_paths():
    with pytest.raises(ValueError, match="paths"):
        ShardedTokenLoader([], 2, 3)


def test_sharded_loader_resumes_inside_second_shard(tmp_path):
    path_0 = tmp_path / "train_000001.npy"
    path_1 = tmp_path / "train_000002.npy"
    paths = [path_0, path_1]
    np.save(path_0, np.arange(13, dtype=np.uint16))
    np.save(path_1, np.arange(100, 119, dtype=np.uint16))

    loader_1 = ShardedTokenLoader(paths, 2, 3)
    for _ in range(3):
        loader_1.next_batch()
    state = loader_1.state_dict()

    loader_2 = ShardedTokenLoader(paths, 2, 3)
    loader_2.load_state_dict(state)
    starts = [loader_2.next_batch()[0][0, 0].item() for _ in range(3)]

    assert state["shard_index"] == 1
    assert state["position"] == 6
    assert starts == [106, 112, 0]
