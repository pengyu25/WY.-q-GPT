"""用 OpenAI 的 GPT-2 权重在 HellaSwag 验证集上评估，验证评估代码（预期 acc_norm ≈ 0.2955）"""

import argparse
import time

import torch
import transformers

from gpt.hellaswag import ending_losses, load_hellaswag, render_example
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
    model.eval().to(args.device)

    examples = load_hellaswag()[: args.limit]

    correct_norm = 0
    correct_sum = 0
    start = time.perf_counter()
    with torch.no_grad():
        for i, ex in enumerate(examples):
            # 逐题 render_example
            tokens, mask, label = render_example(ex)
            tokens, mask = tokens.to(args.device), mask.to(args.device)
            logits, _ = model(tokens)
            losses = ending_losses(logits, tokens, mask)
            ending_lens = mask.sum(dim=1)  # (4,) 每个选项的 token 数
            pred_norm = losses.argmin().item()  # 按平均损失选，对应 acc_norm
            pred_sum = (losses * ending_lens).argmin().item()  # 按总损失选，对应 acc
            # 两种预测分别和 label 比较，累加正确数
            if pred_norm == label:
                correct_norm += 1
            if pred_sum == label:
                correct_sum += 1

            if (i + 1) % 1000 == 0:
                elapsed_sec = time.perf_counter() - start
                acc_norm = correct_norm / (i + 1)
                acc = correct_sum / (i + 1)
                print(
                    f"{i + 1:>6}/{len(examples)}  acc {acc:.4f}  "
                    f"acc_norm {acc_norm:.4f}  {elapsed_sec:.1f}s"
                )

    elapsed_sec = time.perf_counter() - start
    num_examples = len(examples)
    acc = correct_sum / num_examples
    acc_norm = correct_norm / num_examples
    print(
        f"final  acc {acc:.4f}  acc_norm {acc_norm:.4f}  "
        f"({num_examples} 题，{elapsed_sec:.1f}s)"
    )


if __name__ == "__main__":
    main()
