"""下载 TinyShakespeare，编码后切分为训练集和验证集，存成 .npy 文件"""

import argparse
import urllib.request
from pathlib import Path

import numpy as np

from gpt.data import tokenize_document

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download_text(url: str) -> str:
    """下载 url 指向的 UTF-8 文本，返回字符串"""
    return urllib.request.urlopen(url).read().decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/shakespeare"))
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()

    output_dir, val_fraction = args.output_dir, args.val_fraction

    text = download_text(DATA_URL)
    tokens = tokenize_document(text)
    n_train = int(len(tokens) * (1 - val_fraction))
    train_set = tokens[:n_train]
    val_set = tokens[n_train:]

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "train.npy", train_set)
    np.save(output_dir / "val.npy", val_set)

    print(f"总数：{tokens.size:,} 个 token")
    print(f"训练集：{train_set.size:,} 个 token")
    print(f"验证集：{val_set.size:,} 个 token")


if __name__ == "__main__":
    main()
