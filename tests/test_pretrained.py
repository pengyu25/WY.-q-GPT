import pytest
import torch

from gpt.data import tokenize_document
from gpt.model import GPT

HF_MODEL_NAME = "openai-community/gpt2"


transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def models():
    """加载 HF 的 GPT-2，并用同一份权重创建我的模型，同一个文件里的测试共用这两个模型"""
    hf = transformers.GPT2LMHeadModel.from_pretrained(HF_MODEL_NAME).eval()
    ours = GPT.from_hf_state_dict(hf.state_dict()).eval()
    return hf, ours


@pytest.fixture(scope="module")
def tokenizer():
    return transformers.GPT2TokenizerFast.from_pretrained(HF_MODEL_NAME)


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


@pytest.mark.slow
def test_greedy_generation_matches_hf(models, tokenizer):
    # encode 返回一维的 list[int]，比如 [15496, 11, 314, ...]；
    # 模型要求输入是 (B, T)，所以传入 [ids]
    ids = tokenizer.encode("Hello, I am a language model,")
    idx = torch.tensor([ids])  # (1, T)
    hf, ours = models

    ours_out = ours.generate(idx, max_new_tokens=20, temperature=0)
    hf_out = hf.generate(
        idx, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id
    )

    assert ours_out.shape == hf_out.shape
    assert torch.equal(ours_out, hf_out), (
        f"\n我的模型: {tokenizer.decode(ours_out[0])!r}\nHF: {tokenizer.decode(hf_out[0])!r}"
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "text",
    [
        "Hello, I am a language model,",
        "你好世界",
        "Hello, 你好！\nsecond line 🚀",
        "春风若有怜花意！",
        # 缩进、空行、制表符与连续空格
        "def f(x):\n    return x**2\n\n\tdone   here  ",
    ],
)
def test_tokenize_document_matches_hf(tokenizer, text):
    assert tokenize_document(text)[1:].tolist() == tokenizer.encode(text)
