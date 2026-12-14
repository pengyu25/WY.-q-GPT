import pytest
import torch

from gpt.model import GPT

HF_MODEL_NAME = "openai-community/gpt2"


transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def models():
    """加载 HF 的 GPT-2，并用同一份权重创建我的模型，同一个文件里的测试共用这两个模型"""
    hf = transformers.GPT2LMHeadModel.from_pretrained(HF_MODEL_NAME).eval()
    ours = GPT.from_hf_state_dict(hf.state_dict()).eval()
    return hf, ours


@pytest.mark.slow
def test_logits_match_hf(models):
    torch.manual_seed(0)
    hf, ours = models
    idx = torch.randint(0, ours.config.vocab_size, (2, 32))

    with torch.no_grad():
        hf_logits = hf(idx).logits
        our_logits, _ = ours(idx)

    # 实测最大相对误差约为 1e-6，最大绝对误差约为 1e-4 量级，两个容差都留了约 10 倍余量
    torch.testing.assert_close(our_logits, hf_logits, atol=1e-4, rtol=1e-5)
