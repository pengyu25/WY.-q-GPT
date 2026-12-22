"""用 OpenAI 的 GPT-2 权重在 HellaSwag 验证集上评估，验证评估代码（预期 acc_norm ≈ 0.2955）"""

import argparse
import time

import transformers

from gpt.hellaswag import (
    evaluate_hellaswag,
    load_hellaswag,
)
from gpt.model import GPT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--limit", type=int, default=None, help="只评估前 N 道题（调试用），默认全部"
    )
    args = parser.parse_args()

    hf_model = transformers.GPT2LMHeadModel.from_pretrained("gpt2")
    model = GPT.from_hf_state_dict(hf_model.state_dict())
    model.to(args.device)

    examples = load_hellaswag()[: args.limit]

    start = time.perf_counter()
    res = evaluate_hellaswag(model, examples, args.device)
    elapsed_sec = time.perf_counter() - start
    print(
        f"final  acc {res['acc']:.4f}  acc_norm {res['acc_norm']:.4f}  "
        f"({len(examples)} 题，{elapsed_sec:.1f}s)"
    )


if __name__ == "__main__":
    main()
