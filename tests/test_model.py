from gpt.model import GPTConfig, count_parameters


def test_gpt2_small_parameter_count():
    assert count_parameters(GPTConfig()) == 124_439_808


def test_parameter_count_scales_with_layers():
    # 少 6 层，参数量应恰好少 6 个 Block；能发现把层数 L 写死成 12 的错误
    C = GPTConfig().n_embd
    per_block = 12 * C**2 + 13 * C
    full = count_parameters(GPTConfig())
    half = count_parameters(GPTConfig(n_layer=6))
    assert full - half == 6 * per_block
