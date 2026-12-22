from gpt.model import GPT, GPTConfig
from gpt.samples import generate_samples

PROMPT = "Hello, I'm a language model,"


def make_small_config() -> GPTConfig:
    """创建测试用的小配置"""
    config = GPTConfig(block_size=32, n_layer=2, n_head=2, n_embd=16, vocab_size=50257)
    return config


def make_small_model():
    """初始化小参数模型并设置为 eval 模式"""
    config = make_small_config()
    model = GPT(config)
    model.eval()
    return model


def test_generate_samples_start_with_prompt():
    model = make_small_model()
    num_samples = 2
    max_new_tokens = 5
    samples = generate_samples(
        model,
        PROMPT,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        device="cpu",
    )

    assert len(samples) == num_samples
    assert all(sample.startswith(PROMPT) for sample in samples)


def test_generate_samples_reproducible_with_seed():
    model = make_small_model()
    num_samples = 2
    max_new_tokens = 5
    samples_1 = generate_samples(
        model,
        PROMPT,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        device="cpu",
    )
    samples_2 = generate_samples(
        model,
        PROMPT,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        device="cpu",
    )

    assert samples_1 == samples_2


def test_generate_samples_restores_train_mode():
    model = make_small_model()
    num_samples = 2
    max_new_tokens = 5
    generate_samples(
        model,
        PROMPT,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        device="cpu",
    )

    assert model.training
