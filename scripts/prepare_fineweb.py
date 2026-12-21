"""下载 FineWeb-Edu，编码后切成固定大小的分片；第一个分片作验证集，其余作训练集"""

import argparse
import json
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from gpt.data import ENCODING, iter_shards, tokenize_documents

FINEWEB_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEWEB_NUM_FILES = 14


def iter_documents() -> Iterator[np.ndarray]:
    """按文件顺序逐篇产出编码后的文档，用到哪个 parquet 才下载哪个"""
    for i in range(FINEWEB_NUM_FILES):
        path = hf_hub_download(
            FINEWEB_REPO,
            f"sample/10BT/{i:03d}_00000.parquet",
            repo_type="dataset",
            revision=FINEWEB_REVISION,
        )
        # iter_batches 返回的是生成器
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=1024, columns=["text"]
        ):
            texts = batch.column("text").to_pylist()
            yield from tokenize_documents(texts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/fineweb_edu"))
    parser.add_argument("--num-shards", type=int, default=11)
    parser.add_argument("--shard-size", type=int, default=100_000_000)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"{args.output_dir} 已存在，请换一个目录或先删除")
    args.output_dir.mkdir(parents=True)

    total_tokens = 0
    start = time.perf_counter()
    for i, shard in enumerate(iter_shards(iter_documents(), args.shard_size)):
        # 第一个分片作验证集，其余作训练集
        filename = "val_000000.npy" if i == 0 else f"train_{i:06d}.npy"
        np.save(args.output_dir / filename, shard)

        total_tokens += len(shard)
        elapsed_sec = time.perf_counter() - start
        print(
            f"{i + 1:>4}/{args.num_shards}  {filename:<18}  "
            f"{len(shard):>11,} tokens  {elapsed_sec:7.1f}s  "
            f"{total_tokens / elapsed_sec / 1e6:.2f}M tokens/s",
            flush=True,
        )

        if i + 1 == args.num_shards:
            break

    meta = {
        "dataset": FINEWEB_REPO,
        "subset": "sample/10BT",
        "revision": FINEWEB_REVISION,
        "encoding": ENCODING.name,
        "shard_size": args.shard_size,
        "num_shards": i + 1,
        "total_tokens": total_tokens,
    }
    meta_path = args.output_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
