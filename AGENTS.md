# GPT-2 复现与 nanochat 演进

## 目标

按完整的工程流程从零复现 GPT-2 124M，然后以 GPT-2 为基线，逐项改成 nanochat 的结构并测量每项改动的效果。项目有三个目的：

1. **理解 PyTorch 的原理**：张量存储、自动求导、设备、混合精度和优化器的实际行为。
2. **理解 Transformer 的数学**：能推导前向和反向计算、注意力缩放、初始化、归一化和优化器更新规则，并用实验验证。
3. **积累项目经验**：代码分模块、写测试、管理配置、记录实验、用 Git 控制版本、写结果报告。

参考资料：

- [GPT-2 论文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)。超参数参考 [GPT-3 论文](https://arxiv.org/abs/2005.14165) 中的 Small 配置。
- [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)、[karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt)。
- 预训练权重：[openai-community/gpt2](https://huggingface.co/openai-community/gpt2)。数据：[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)。
- nanochat 本地副本 `D:\Study\nanochat\upstream`，固定在 commit `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`。

## 前置学习

用户已在 `D:\Study\nanochat` 完成 nanochat 主线学习，过程记录在该目录的 `AGENTS.md`，练习代码在 `uv-practice`。已在 CPU 上用很小的规模亲手实现并验证过：

- 张量、广播、softmax、交叉熵、autograd、SGD
- 字节级 BPE、EOS/BOS、训练和验证集划分、连续流取样、best-fit 装箱
- Embedding、因果单头和多头注意力、残差、LayerNorm/RMSNorm、ReLU² 前馈层、多层 Block、RoPE
- 学习率调度、梯度累积、checkpoint 续训、BPB、CORE 选择题评分与随机基线校正
- SFT 对话渲染与目标掩码、自回归生成、CLI 对话、KV cache 与 RoPE 位置偏移、生成式聊天评估

**还没碰过**，是本项目要补的部分：

- GPU 与 device、bf16 混合精度、SDPA/Flash Attention、`torch.compile`
- AdamW 与权重衰减、梯度裁剪、权重初始化
- 真实规模的数据与吞吐量，显存预算
- 规范的项目结构、pytest、配置管理、实验记录

## 协作方式

**用户主导学习与实现，助手以辅助为主。** 用户亲自写代码、运行命令、观察结果并解释原理。助手负责拆解任务、讲解概念、提供渐进提示、审阅代码和协助排错。默认先给最小可做的练习和验收标准，留出用户自己尝试的空间。用户明确要求时，可以给出完整示例或代为执行指定操作。

讲解新概念时，先说明它的用途、输入、输出以及在流程中的位置，再举具体例子，最后安排只依赖已讲知识的练习。用户在 nanochat 学习中已掌握的内容不重复讲定义，直接指出 GPT-2 的做法与之前练习有何不同。

**数学推导要落到代码验证。** 每个推导配一个能运行的检查，比如用 `gradcheck` 核对手推梯度，或用统计实验验证方差结论。只给结论的讲解不算完成。

**本项目按正式工程标准写代码**，不再采用练习脚本的写法。审阅代码时同时检查正确性、结构、命名和测试覆盖。

根据用户反馈和可核实的结果更新进度。完成练习、通过验收、遇到阻碍或调整顺序时，同步更新「当前进度」，并在「进度记录」追加简短条目。区分计划、已尝试和已验收。每次继续前先读取本文件，从下一项开始。

## 学习路径

| 阶段 | 实现内容 | 原理专题 | 验收 |
| --- | --- | --- | --- |
| 0. 工程骨架与 GPU 环境 | uv 依赖与 CUDA 版 PyTorch、pytest、Git 提交习惯 | device、CPU/GPU 数据搬运、异步执行与同步计时 | `uv run pytest` 通过；同一矩阵乘法在 CPU 与 GPU 结果一致；能正确测出 GPU 耗时 |
| 1. 张量与自动求导原理 | 标量自动求导引擎；手写 Linear、softmax+交叉熵、LayerNorm、GELU 的反向 | storage/stride/view/contiguous；计算图与反向拓扑排序；链式法则与雅可比向量积 | 自写引擎与 torch 梯度一致；手写反向通过 `torch.autograd.gradcheck` |
| 2. GPT-2 模型 | `GPTConfig`、因果自注意力（合并的 QKV 投影）、MLP、Block、权重共享、初始化 | 注意力为何除以 √d_head；参数量推导；std=0.02 与残差投影 1/√(2L) 缩放；pre-norm | 参数量为 124,439,808；形状、因果性、初始损失约为 ln(50257)≈10.82 的测试通过 |
| 3. 预训练权重对齐 | 加载 HF 权重（处理 Conv1D 转置）、采样（temperature、top-k） | 浮点误差与 `allclose` 容差；采样分布 | 与 `transformers` 的 logits 在容差内一致；贪心生成与 HF 逐 token 相同 |
| 4. 训练基建 | tiktoken 编码、数据分片、DataLoader、AdamW、warmup+cosine、梯度裁剪、梯度累积、bf16、SDPA、`torch.compile`、checkpoint、日志 | AdamW 一阶二阶矩与解耦权重衰减；梯度范数；bf16/fp16/fp32 数值范围；显存预算（参数、梯度、优化器状态、激活）；FLOPs 与 MFU | 单 batch 过拟合到接近 0；小数据集训练曲线正常；测出 tokens/s 和 MFU；中断续训后损失曲线连续 |
| 5. 预训练与评估 | 按实测吞吐确定 token 预算，在 FineWeb-Edu 上从零训练 124M；验证集损失；HellaSwag 评估 | 交叉熵、困惑度与 BPB 的关系；评估集污染；随机基线 | 先用 OpenAI 权重验证评估代码（HellaSwag 约 0.29）；产出损失曲线、HellaSwag 分数、生成样例和实验报告 |
| 6. 向 nanochat 演进 | 以小模型、固定 token 预算为基线，每次只改一处：RoPE、RMSNorm、ReLU²、不共享权重、去掉偏置、QK norm、logit softcap、Muon 等 | 每项改动的动机；实验噪声与对照设计 | 先用两个随机种子测出基线噪声；产出消融结果表，每项写出结论及其可信度 |
| 7. 微调与对话（可选） | 对话模板与特殊 token、SFT 目标掩码、CLI、KV cache | 复用 nanochat 第 6 阶段知识，规模换成真实数据 | 完成小规模 SFT，并在 CLI 中多轮对话 |

### 各阶段要点

**阶段 0**：RTX 50 系列（Blackwell）需要 CUDA 12.8 及以上的 PyTorch 构建。安装前先查 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 和 [uv 的 PyTorch 指南](https://docs.astral.sh/uv/guides/integration/pytorch/)，在 `pyproject.toml` 中显式配置 CUDA 索引，然后核对 `torch.version.cuda` 和 `torch.cuda.get_device_name()`。GPU 计时练习要体会 `torch.cuda.synchronize()` 的作用。

**阶段 1**：自动求导引擎控制在约 100 行，支持加、乘、幂、tanh 和 `backward()`。手写反向时用 float64 运行 `gradcheck`。要重点推出交叉熵对 logits 的梯度等于 softmax(logits) − onehot(target)。

**阶段 2**：模块与参数名尽量和 HF 的 GPT-2 一致（`transformer.wte`、`h.{i}.attn.c_attn` 等），方便阶段 3 加载。√d_head 专题要先推导：q、k 各分量独立且方差为 1 时，点积方差为 d_head；再实验对比缩放前后 softmax 的饱和程度。这一项来自 nanochat 学习的待讲列表。

**阶段 3**：`transformers` 只作为开发和测试依赖，不进入模型代码。HF 用 `Conv1D` 存储的四类权重需要转置。

**阶段 4**：先估算显存再选 micro batch。124M 参数在 fp32 下，参数、梯度和 AdamW 状态大约需要 16 字节/参数，激活另算。Windows 上 `torch.compile` 依赖 Triton，若不可用就记录原因并跳过，不要卡在这里。

**阶段 5**：完整 10B token 在笔记本上耗时很长。先测 tokens/s，再选择能在一晚或一天内跑完的预算，并在报告中注明。

**阶段 6**：消融实验用小模型（例如 6 到 8 层）与短预算，保证每组实验在一小时左右跑完。所有对照使用同样的数据、token 数与评估集。

## 工程规范

- **目录**：`src/gpt/` 放库代码（模型、数据、优化器、配置、训练循环），`scripts/` 放命令行入口，`tests/` 放 pytest 测试，`configs/` 放实验配置。数据、checkpoint 和运行输出放在 `data/`、`checkpoints/`、`experiments/`，不提交到 Git。
- **配置**：超参数集中在 dataclass 中，命令行参数可以覆盖。不在代码中写死路径和超参数。
- **测试**：每个模块至少一个测试。核心测试包括形状、因果性、梯度检查、HF 对齐、单 batch 过拟合和续训一致性。慢速测试用 marker 标出。
- **实验记录**：每次训练记录 Git commit、完整配置、数据版本、随机种子、硬件、耗时和指标。结论汇总到 `README.md` 的结果表。
- **Git**：每个可验收的小步骤提交一次，提交信息说明做了什么。每个阶段验收后打 tag，例如 `stage-2`。
- **代码风格**：函数和类型注解清晰，张量注释写明形状，例如 `# (B, T, C)`。

## 环境

- Windows 11，PowerShell。GPU 为 RTX 5060 Laptop，显存约 8 GiB，驱动 621.47（支持 CUDA 13.5）。内存约 31 GiB。PyTorch 使用 cu134 构建。
- Python 3.13，uv 0.11.24，Git 2.54。
- 项目包名 `gpt`，采用 src 布局，由 `uv_build` 构建。

## 待深入讲解

- 暂无。

## 当前进度

- **当前阶段**：阶段 5。
- **已完成**：阶段 0 已验收并打 `stage-0` 标签（`a4d8527`）。环境为 torch 2.15.0+cu134、numpy 2.5.5、pytest 9.2.0；`tests/test_device.py` 验证 CPU 与 GPU 一致；`scripts/benchmark_matmul.py` 测得 float32 矩阵乘法约 9 TFLOPS，作为阶段 4 bf16 的对照基准。
- **阶段 1 专题一（张量布局）已验收**：`tests/test_tensor_layout.py` 共 5 个测试，覆盖共享内存、view 的拆分与合并条件、expand 零步长、view 修改可见，以及用步长公式手动取值。项目已引入 ruff（`ruff format`、`ruff check`），提交前运行。
- **阶段 1 专题二（标量自动求导引擎）已验收**：`src/gpt/fundamentals/scalar_autograd.py` 约 110 行，支持加、乘、幂、tanh、取负、减、除，可与普通数字混合运算（含 4 个反射方法），`backward()` 基于 DFS 拓扑排序。`tests/test_scalar_autograd.py` 共 11 个测试用例（含 parametrize），全部与 torch 对照叶子节点梯度。已验证：改用正序调用、删掉 tanh 的 `_backward` 时，相应测试都会失败。
- **阶段 1 专题三（手写反向）已验收**：手写 Linear、softmax+交叉熵、LayerNorm、GELU 的反向（`torch.autograd.Function`），代码放在 `src/gpt/fundamentals/manual_grad.py`，测试放在 `tests/test_manual_grad.py`，用 float64 运行 `gradcheck`。
- **Linear 已完成**：`LinearFunction` 前向与 `F.linear` 一致，gradcheck 通过，`grad_fn` 为自定义节点；把 grad_weight 改错时 gradcheck 会失败。
- **softmax + 交叉熵已完成**：`CrossEntropyFunction` 用 logsumexp 实现数值稳定的前向，反向为 (p − onehot)/N × grad_out。3 个测试：与 `F.cross_entropy` 对照、gradcheck、logits×1000 时结果有限。已验证：去掉 /N 时 gradcheck 失败，换成朴素 softmax 时大数值测试失败。用户的学习笔记保留在代码注释中。
- **LayerNorm 已完成**：`LayerNormFunction` 按 5 步分解实现前向与反向，3 个测试：与 `F.layer_norm` 对照、gradcheck、dx 每行之和为 0。已验证改用无偏方差时前向测试失败。注意它只对 dim=1 归一化，用于 (B, T, C) 时需先 view 成 (B×T, C)。
- **GELU 已完成**：`GELUFunction` 为 tanh 近似版本（与 GPT-2 一致），常量 `SQRT_2_OVER_PI`、`GELU_TANH_COEF` 定义在模块开头。2 个测试：与 `F.gelu(x, approximate="tanh")` 对照、gradcheck，输入为 3×randn 以覆盖正负区域。已验证：与 erf 精确版对照时前向不一致，去掉经过 t 的路径时 gradcheck 失败。
- **阶段 1 已验收**：自写标量引擎与 torch 梯度一致；Linear、交叉熵、LayerNorm、GELU 的手写反向全部通过 gradcheck。共 28 个测试，ruff 检查通过。
- **阶段 1 已打标签** `stage-1`（`daddd62`）。
- **GPTConfig 与参数量公式已完成**：`src/gpt/model.py` 中的 `GPTConfig`（dataclass）和 `count_parameters`，公式 VC + TC + L(12C² + 13C) + 2C；`tests/test_model.py` 有 2 个测试（默认配置为 124,439,808、层数缩放），已验证把 L 写死成 12 时缩放测试失败。
- **√d_head 专题已完成**：推导 q·k 的方差为 d、除以 √d 后为 1；`scripts/attention_scaling.py` 实验 1 测得方差/d 在 0.99–1.01，实验 2（d=64、16 个 key）平均最大概率缩放前 0.84、缩放后 0.25，softmax 雅可比矩阵范数 0.18 对 0.30；`tests/test_attention_scaling.py` 用 parametrize 检验 d=16/64/256，已验证误除以 d 时失败。
- **CausalSelfAttention 已完成**：合并的 `c_attn`、view/transpose 拆头、乘 `head_dim**-0.5`、用 `register_buffer(persistent=False)` 注册的 bool 下三角掩码（前向时取 `[:T, :T]`）、softmax、拼回、`c_proj`；参数名与 HF 一致，`state_dict` 中没有掩码。`tests/test_model.py` 新增 4 个测试：输出形状、因果性（只改最后一个位置时前 T−1 个输出不变、最后一个改变）、与 `F.scaled_dot_product_attention` 对照、头数不能整除时抛出 `ValueError`。已验证：去掉 `masked_fill` 时因果性与 SDPA 测试失败，缩放改为 `head_dim**-1` 时 SDPA 测试失败，去掉整除检查时 `ValueError` 测试失败。共 37 个测试。
- **MLP 与 Block 已完成**：`MLP` 为 `c_fc`（C→4C）、tanh 近似 GELU、`c_proj`（4C→C）；`Block` 为 pre-norm 残差 `x + attn(ln_1(x))`、`x + mlp(ln_2(x))`，参数名与 HF 一致。新增 4 个测试：MLP 形状、Block 参数量为 12C² + 13C、Block 因果性、两个 `c_proj` 置零时输出严格等于输入。已验证：去掉残差或改成 post-norm 时最后一个测试失败。共 41 个测试。
- **pre-norm 与 post-norm 梯度对比实验已完成**：`scripts/prenorm_gradient.py` 堆叠 Block（`PostNormBlock` 继承 Block 只改 forward，同种子保证权重相同），记录各层 `c_attn.weight` 梯度范数与残差流梯度 dL/dx，可选初始化 default/std/gpt2。结果：pre-norm 在所有设置下 min dL/dx / |g| ≥ 1.00（恒等路径的下界，靠近输入的层梯度更大）；post-norm 无此下界，默认初始化 L=96 为 0.48，std=0.2、L=96 为 0.26（seed=1 为 0.08）；0.02 与 gpt2 初始化下两者几乎相同（初始化时都约等于恒等映射）。gpt2 初始化下 W-grad 从 L=24 的约 8 降到 L=96 的约 4，比值 √(24/96)。修正了此前"post-norm 初始化时梯度随深度明显变化、pre-norm 各层均匀"的过度简化预测。
- **GPT 已完成**：`GPT` 含 `transformer`（`nn.ModuleDict`：`wte`、`wpe`、`h` 为 `nn.ModuleList`、`ln_f`）与 `lm_head`（无 bias，与 wte 共享权重）；forward 接收 idx (B, T) 与可选 targets，返回 (logits, loss)，超长输入抛出 `ValueError`，位置索引与 idx 同设备。参数名与 HF 一致，实际参数量 124,439,808。新增 4 个测试（默认配置参数量、权重共享、logits 形状与 loss、超长输入），已验证去掉权重共享时前两个失败。共 45 个测试。默认初始化下 124M 模型初始损失约 473（logits 标准差约 27.8），远高于 ln(50257)≈10.82。
- **GPT-2 初始化已完成**：推导默认初始化下损失约 473 的原因（N(0,1) 向量长度约 √C；输入 token 自身的 logit 约为 C·cosθ，实测 477，其他 token 的 logit 标准差为 σ√C = 27.7，argmax 100% 等于输入 token），以及初始化正确时损失约为 ln V + s²/2（s = 0.02√C ≈ 0.554，预期 10.98，实测 10.97）。`GPT._init_weights` 在 `__init__` 末尾调用：Linear 与 Embedding 权重 std 0.02，`c_proj` 再乘 1/√(2L)，bias 置零，LayerNorm 保持默认；1/√(2L) 的推导写在代码注释中。实验（C=128，L=6/24/96）：有缩放时分支部分方差约 0.0016 不随层数变化，无缩放时为 0.023/0.107/0.451，随 L 线性增长（未写成测试，用户决定）。新增 2 个测试：初始损失与 ln V 相差小于 0.3、`c_proj`/`c_fc` 的 std 与所有 bias 为 0。已验证：不调用初始化时两个测试都失败（损失约 462），去掉缩放或去掉 bias 置零时第二个测试失败。共 47 个测试。
- **阶段 2 已验收**：参数量 124,439,808；注意力、Block、GPT 的形状与因果性测试通过；初始损失 10.97 ≈ ln(50257)。
- **阶段 2 已打标签** `stage-2`（`19b7634`，轻量标签）。
- **HF 权重加载已完成**：`transformers` 5.27.1 作为 dev 依赖，`HF_HOME` 设为 `D:\Cache\huggingface`。HF 与本模型的 state_dict 均为 149 个键、完全一致（5.x 不再含 `attn.bias`/`attn.masked_bias` 缓冲区）。`GPT.from_hf_state_dict` 按模块级常量 `HF_TRANSPOSED` 转置 4 类 Conv1D 权重（`attn.c_proj` 为方阵，形状比较无法发现，必须按名字转置），再 `load_state_dict(strict=True)`；模型代码不依赖 transformers。`tests/test_pretrained.py` 用 `importorskip`、module 级 fixture 与 `slow` 标记（已在 pyproject 注册），随机 (2, 32) 输入的 logits 与 HF 对照，`atol=1e-4, rtol=1e-5`（实测最大绝对误差 6e-5–9e-5、最大相对误差约 1e-6，GPT-2 的 logits 全为 −29 到 −135 的负数）。已验证：漏转置 `attn.c_proj` 时 100% 元素不一致，最大误差 87。共 48 个测试，`-m "not slow"` 时取消选中 1 个。
- **采样函数已完成**：模块级纯函数 `sample_next_token(logits, temperature, top_k, generator)`，输入 (B, V)、输出 (B, 1)；temperature 为 0 时取 argmax（贪心），为负时抛出 `ValueError`；top-k 用 `torch.topk` 取第 k 大值为阈值（`values[:, -1:]` 保持 (B, 1)），低于阈值的 logits 置 −inf；`torch.multinomial` 抽样并可传入独立的 `torch.Generator`。新增 3 个快速测试，使用专门设计的 `SAMPLE_LOGITS`（两行 argmax 位于 2、1，前两名为 {2, 4}、{1, 3}）：贪心等于 argmax、top-2 抽 1000 次的集合恰好等于前两名、T=0.7 抽 10 万次的频率与 softmax(z/T) 相差小于 0.01（实测最大差 0.0013）。已验证：argmax 改为 dim=0、去掉温度、阈值改为第 1 大值时各有一个测试失败。共 51 个测试（50 个快速）。
- **生成函数已完成**：`GPT.generate(idx, max_new_tokens, temperature, top_k, generator)` 带 `@torch.no_grad()`，每步用 `idx[:, -block_size:]` 截断上下文（切片越界自动截到开头，无需 if），取最后位置 logits 调用 `sample_next_token`，`torch.cat` 拼接；不提前停止，由调用方负责 `.eval()`。快速测试 3 个（形状与前缀、超过 block_size、负数 temperature 直接测 `sample_next_token`），辅助函数 `make_small_model()`；慢速测试用 `GPT2TokenizerFast` fixture 编码 "Hello, I am a language model,"，贪心生成 20 个 token 与 HF `generate(do_sample=False, pad_token_id=eos)` 逐 token 相同（续写陷入重复，演示贪心退化）。已验证：截断少冒号时两个快速测试失败，改用第一个位置的 logits 时 HF 对照失败。共 55 个测试（53 个快速）。
- **阶段 3 已验收**：logits 与 HF 在 atol=1e-4、rtol=1e-5 内一致；贪心生成与 HF 逐 token 相同；采样分布用频率测试验证。
- **阶段 3 已打标签** `stage-3`（`887584a`，附注标签）；`stage-2` 也已改为附注标签。
- **阶段 4 ① tiktoken 编码已完成**：`tiktoken` 0.14.0 为正式依赖，`TIKTOKEN_CACHE_DIR` 设为 `D:\Cache\tiktoken`。`src/gpt/data.py` 的 `tokenize_document(text)` 返回一维 `uint16` 数组，约定 `<|endoftext|>`（50256）放在每篇文档**开头**，正文用 `encode_ordinary` 编码。`tests/test_data.py` 3 个快速测试（往返、结束符位置与个数、dtype 与维数），`tests/test_pretrained.py` 用 5 段文本与 HF tokenizer 逐 id 对照。已验证：识别正文中的结束符、结束符移到末尾、改用 int64 时相应测试失败；换成 `p50k_base`（空白处理不同）时只有含缩进和连续空格的那段文本能发现。共 63 个测试（56 个快速）。
- **阶段 4 ② 数据准备脚本已完成**：`scripts/prepare_shakespeare.py` 下载 TinyShakespeare，整份编码为一篇文档，按位置切分后存成 `data/shakespeare/train.npy`（304,223 个 token）和 `val.npy`（33,803 个），均为一维 uint16；`--output-dir` 与 `--val-fraction` 可配置。已核对两份文件首尾相接等于完整编码结果，没有遗漏或重叠。
- **阶段 4 ② TokenLoader 已完成**：`TokenLoader(tokens, batch_size, seq_len).next_batch()` 按顺序读取 B×T + 1 个 token、前进 B×T 个，返回 int64 的 x 和 y（y 错后一位），剩余不足一个 batch 时回到开头；`position` 属性供以后续训使用；token 不足时抛出 `ValueError`。新增 4 个测试用例：首个 batch 的 x、y 与 dtype，13 与 12 个 token 两种边界下的前进与回绕，6 与 7 个 token 的长度检查。已验证 7 种故意改错（`<=`、漏 `+1`、多前进 1 个、y 不错位、int32、长度检查偏松或偏紧）均被发现。训练集在 B=4、T=32 时一轮为 2376 个 batch。共 67 个测试（60 个快速）。
- **阶段 4 ③ 手写 AdamW 已完成**：`src/gpt/fundamentals/manual_optim.py` 的 `adamw_step` 原地更新 param、m、v，顺序为权重衰减、一阶矩、二阶矩、偏差修正、更新。`tests/test_manual_optim.py` 用 (3, 4) 的 float64 随机张量与 `torch.optim.AdamW` 连续对照 10 步（`weight_decay` 为 0 和 1，`eps=1e-3`）。已验证：去掉任一偏差修正、ε 放进根号、衰减加进梯度、去掉衰减、二阶矩不平方均被发现。共 69 个测试（62 个快速）。
- **阶段 4 ③ 单 batch 过拟合已验收**：`scripts/overfit_batch.py` 在 GPU 上用 124M 模型反复训练同一个 batch（B=4、T=32、lr=3e-4），50 步损失从 11.02 降到 0.039，固定种子后结果可复现；漏掉 `zero_grad()` 时第 3 步冲到 13.55，最低 3.27 后回升。B=32 时 50 步只降到 4.16（需记住的 token 为 8 倍）。`test_gpt_overfits_single_batch` 用 2 层小模型在 CPU 上训练 100 步（lr=1e-2），损失约 0.003，阈值 0.05，约 0.2 秒。已验证：去掉 `zero_grad()`、去掉 `step()`、去掉位置嵌入时测试均失败。共 70 个测试（63 个快速）。
- **阶段 4 ③ 参数分组已完成**：`src/gpt/optim.py` 的 `build_optimizer(model, lr, weight_decay)` 按 `p.dim() >= 2` 分组，二维及以上的参数衰减，bias 与 LayerNorm 不衰减，`betas=(0.9, 0.95)`。默认配置下衰减组 50 个张量共 124,318,464（每个 Block 4 个 × 12，加 wte、wpe），不衰减组 98 个共 121,344（每个 Block 8 个 × 12，加 ln_f 的 2 个）。`tests/test_optim.py` 检查两组的维数、`weight_decay`、`lr`、`betas` 与参数总数。共 71 个测试（64 个快速）。③ 全部完成。
- **阶段 4 ④ 学习率调度已完成**：`src/gpt/optim.py` 的纯函数 `learning_rate_at(step, max_lr, min_lr, warmup_steps, max_steps)`，线性预热（`step + 1`，第 0 步不为 0）、余弦衰减到 `min_lr`、之后保持不变。测试用 8 个点覆盖各段与边界，其中 r = 0.25 的点用来区分余弦与直线。已验证：预热漏 `+1`、改成直线、边界用 `<=`、不限制末端、r 多加 1、r 除以 `max_steps` 均被发现。共 79 个测试（72 个快速）。
- **阶段 4 ④ 梯度裁剪已完成**：`manual_optim.py` 的 `clip_grad_norm(grads, max_norm)` 计算全部梯度的全局范数，超过上限时原地乘以 `max_norm / (total + 1e-6)`，返回裁剪前的范数；用三种形状的梯度与 `torch.nn.utils.clip_grad_norm_` 对照（触发与不触发裁剪各一次）。正式训练用官方版本。实测 124M 模型在莎士比亚数据上训练 60 步（B=4、T=256、无预热），梯度范数平时约 2，第 24 步突然到 83，第 48 步到 15.7。已验证：范数直接相加、总是缩放、非原地、漏开根号、不裁剪均被发现；漏掉 1e-6 发现不了，相对影响约 2e-7，可忽略。共 81 个测试（74 个快速）。
- **阶段 4 ④ 梯度累积已验证**：`tests/test_training.py` 用 float64 小模型比较 4 行一次反向与 2×2 行累积（每份损失除以 `accum_steps`）的梯度，两者一致。已验证：不除以步数、不清空梯度时测试失败。共 82 个测试（75 个快速）。
- **阶段 4 ④ 验证集评估已完成**：`src/gpt/train.py` 的 `evaluate(model, tokens, batch_size, seq_len, device)` 每次从头遍历整条 tokens 求平均损失，共 (N − 1) // (B×T) 个 batch，评估时切到 eval 模式，结束后恢复 train 模式。测试用 48 个 token 与一次前向的结果对照。已验证：不求平均、只算一个 batch、不恢复训练模式、batch 数漏减 1 均被发现；模型没有 dropout，去掉 `model.eval()` 目前发现不了。共 83 个测试（76 个快速）。
- **试跑参考**：6 层、6 头、C=384、T=256、B=16、max_lr=1e-3、min_lr=1e-4、预热 50 步、共 500 步，莎士比亚验证损失从 10.86 降到 5.20，用时 82 秒，显存峰值 4.1 GiB（fp32）。
- **阶段 4 ④ 训练循环已完成**：`src/gpt/train.py` 的 `TrainConfig`（dataclass，默认值用于莎士比亚数据）与 `train(model, train_tokens, val_tokens, config, device)`，每步依次为写入学习率、清零、累积（每份除以 `accum_steps` 后反向）、裁剪、更新、记录；在第 `eval_interval` 的整数倍次更新后及最后一步评估，返回每步日志（step、lr、train_loss、grad_norm，评估步另有 val_loss）。3 个新测试：损失下降与日志、单步验证学习率与裁剪生效（AdamW 第一步每个参数移动约 lr）、学习率为 0 时验证累积与清零。9 种故意改错均被发现。共 86 个测试。
- **显存实测**：124M 模型参数 0.48 GiB，反向后 0.94 GiB，第一次 `step()` 后 1.87 GiB；参数、梯度、m、v 各占 4 字节，合计 16 字节/参数，与预算一致。优化器状态在第一次 `step()` 时才创建，与参数同设备。
- **阶段 4 ④ 训练脚本已完成，小数据集训练曲线已验收**：`train` 改为生成器，每步 `yield` 一条日志（调用后须迭代才会执行，测试中用 `list()` 取完）。`scripts/train.py` 把 Git commit、是否有未提交修改（`git_dirty`）、种子与两份配置写入 `<output-dir>/config.json`，每步日志立即写入 `log.jsonl`，评估步打印；输出目录已存在时报错。莎士比亚 500 步（6 层、C=384、B=16、T=256，fp32，约 85 秒）：训练损失 10.86 → 4.74（最后 50 步平均 4.42），验证损失 6.30（第 49 步）→ 5.20，约 6.7 轮，后期过拟合；287 步触发裁剪；两次运行逐位相同。
- **阶段 4 ④ 已全部完成**：干净工作区（`4e48ea9`）重跑的 `experiments/shakespeare-fp32` 与首次运行的 500 条日志完全相同，已写入 `README.md` 结果表。
- **阶段 4 ⑤ 吞吐量基准**：`train` 每步记录 `tokens_per_sec`（B×T×`accum_steps` ÷ 耗时，不含评估；停表前的 `grad_norm.item()` 会等待 GPU，无需 `synchronize()`）。6 层模型、B=16、T=256、fp32：第 1 步约 8,000（预热），之后中位数约 **2.7 万 tokens/s**（每步约 151 ms）；评估一次约 0.45 秒。
- **阶段 4 ⑤ bf16 混合精度已完成**：`TrainConfig.use_bf16`（默认关闭以保留 fp32 基线），`train` 在循环外创建 `torch.autocast(device, dtype=torch.bfloat16, enabled=...)`，只包住前向与评估；反向沿用前向记录的格式，参数、梯度与优化器状态保持 fp32。`scripts/train.py` 加 `--bf16`。实测 6 层模型 B=16、T=256：fp32 每步 151 ms、2.7 万 tokens/s、显存峰值 4.12 GiB；bf16 每步 84 ms、**4.9 万 tokens/s**（1.8 倍）、3.24 GiB，第 44 步损失 7.7770 两者相同到 4 位小数。新测试比较 5 步的 fp32 与 bf16：损失相对差约 3e-5（25 步时累积到 4.7e-4，故取 5 步），每步都不完全相等，参数仍为 fp32。已验证：关闭 autocast、两边都开启、把模型整体转为 bf16 时测试失败；换成 fp16 时发现不了。共 87 个测试。
- **bf16 莎士比亚 500 步**：`experiments/shakespeare-bf16`，验证损失 5.22（fp32 为 5.20），各评估点相差不超过 0.05；训练损失第 0 步相差 5e-5，之后逐步分开（平均差 0.015）；吞吐量中位数 4.97 万 tokens/s；289 步触发裁剪（fp32 为 287）。运行时只有测试文件未提交，训练代码与 `1f20300` 相同。已写入 README。
- **阶段 4 ⑤ SDPA 已完成**：`CausalSelfAttention.forward` 改用 `F.scaled_dot_product_attention(q, k, v, is_causal=True)`，删除 `mask` 缓冲区（原代码按用户要求以注释保留）。手写注意力移入 `test_attention_matches_manual_computation` 作为参考实现。实测（bf16）：6 层、B=16、T=256 每步 108 → 88 ms（3.8 万 → 4.6 万 tokens/s），显存 3.24 → 3.03 GiB；124M、B=4、T=1024 手写注意力显存峰值 8.62 GiB 超出显卡容量，Windows 挪到共享内存后每步 3.6 秒，SDPA 为 266 ms、5.24 GiB（约 1.5 万 tokens/s）。HF logits 与贪心生成对照仍通过。已验证：`is_causal=False` 与错误缩放均被发现。共 87 个测试。
- **`torch.compile` 暂时跳过**：Windows 版 PyTorch 不带 Triton，实测报 `TritonMissing`。它只影响速度（合并逐元素运算，估计提升 1.2 到 2 倍），不影响结果。以后可在 5080 的 WSL2 中或尝试 `triton-windows` 再启用。
- **阶段 4 ⑤ FLOPs 与 MFU**：用户推导 Linear 前向 2·C_in·C_out、反向 4 倍于权重个数，得每个 token 6N；N = 12LC² + VC = 123,532,032（与总参数差 907,776，即 wpe、bias、LayerNorm）；注意力无参数的两次矩阵乘法为 12LTC。`model.py` 新增 `flops_per_token(config, seq_len)`，124M、T=1024 时为 8.54 亿，注意力占约 13%。实测 bf16 矩阵乘法峰值约 32 TFLOPS（fp32 9 TFLOPS），124M、B=4、T=1024 的 1.54 万 tokens/s 对应约 13.2 TFLOPS，**MFU 约 41%**（相对实测峰值）。测试 2 个，已验证注意力项误用 `block_size`、漏 lm_head、系数写成 4 时均失败。共 89 个测试。
- **两台电脑的分工（初步）**：5060 笔记本开发与测试，5080 台式机做阶段 5 正式训练（估计快 2 到 3 倍，待实测），可用 VS Code Remote-SSH 远程操作。5060 上 124M 约 1.5 万 tokens/s，10 亿 token 约 18 小时。
- **MFU 已写入日志**：`TrainConfig.peak_flops`（默认 32e12，即本机实测 bf16 峰值），`train` 在循环前算一次 `flops_per_token`，每步停表后记录 `mfu`。6 层模型、T=256、bf16 实测约 5.5 万 tokens/s、MFU 约 32%（小模型与短序列时非矩阵乘法部分占比更大）。
- **124M micro batch 已选定**：`scripts/benchmark_batch.py` 一次测多个 B（bf16、T=1024、每组 15 步取后 10 步中位数，某步超过 2 秒即判为超出显存）。结果：B=1 1.15 万 tokens/s、2.59 GiB；B=2 1.54 万、3.43 GiB；**B=4 1.73 万、MFU 46%、5.23 GiB**；B=6 因 7.02 GiB 超过空闲的 6.88 GiB（显卡共 7.93 GiB，系统占约 1 GiB）被挪到内存，反而降到 1.23 万；B=8 超出显存。选定 **B=4、accum_steps=128**，每次更新 2¹⁹ = 524,288 个 token，约 30 秒；10 亿 token 约 16 小时。每行激活约 0.84 GiB，其中 fp32 logits 约 0.19 GiB。
- **日志新增 `elapsed_sec`**：从训练开始到该步结束的总时长（含评估），与只计训练部分的 `tokens_per_sec` 互补。
- **`train` 改为由调用方持有优化器与 loader**：签名为 `train(model, optimizer, loader, val_tokens, config, device, start_step=0)`，循环 `range(start_step, max_steps)`，loader 形状与配置不一致时抛出 `ValueError`。lr 由 `learning_rate_at(step)` 计算，无需保存。测试新增辅助函数 `run_train`；两个脚本在 `model.to(device)` 之后创建优化器与 loader。改动前后 60 步 bf16 训练逐位相同。
- **阶段 4 ⑥ checkpoint 函数已完成**：`src/gpt/checkpoint.py` 的 `save_checkpoint` 保存模型、优化器（含 m、v 与每个参数的步数）、`loader_position`、`next_step` 与用 `asdict` 转成字典的两份配置；`load_checkpoint` 用 `map_location` 恢复到传入对象并返回 `next_step`。配置须转成字典，否则 PyTorch 2.6 起默认的 `weights_only=True` 会拒绝加载自定义类（pickle 加载自定义对象可执行任意代码），不改用 `weights_only=False`。续训测试：连续 10 步与"5 步、保存、换种子新建、加载、再 5 步"的确定字段完全相等；用非周期的随机 token，否则不恢复 loader 位置也测不出。已验证不恢复模型、优化器、位置，以及 `next_step` 多加 1 时均失败。不恢复优化器时续训第 2 步起损失即分开。共 90 个测试。
- **阶段 4 ⑥ 训练脚本支持保存与续训**：`scripts/train.py` 新增 `--checkpoint-interval`（默认 100）与 `--resume`。checkpoint 固定为 `<output-dir>/checkpoint.pt`，每隔若干步及最后一步保存，先写 `.tmp` 再 `replace` 改名保证磁盘上始终有完整文件；先写日志再保存。续训时 `load_checkpoint` 先核对两份配置（不一致抛出列明差异的 `ValueError`，缺键用 `get`），再恢复状态；`truncate_log` 删掉 `step >= next_step` 的旧记录后以追加模式继续。新增测试：配置不一致时报错且不改动传入的模型。GPU 验收（6 层、bf16、100 步、每 40 步保存，在第 40 步后中断再续训）：与连续训练的 100 条日志**逐位相同**，验证损失均为 6.2947（第 49 步）、5.7985（第 99 步）。已知局限：续训时 `elapsed_sec` 从 0 重新计时。共 91 个测试。
- **阶段 4 已验收**：单 batch 过拟合到 0.039；莎士比亚训练曲线正常（验证损失 5.20 / bf16 5.22）；124M、B=4、T=1024 测得 1.73 万 tokens/s、MFU 46%；中断续训与连续训练逐位相同。`torch.compile` 因缺 Triton 跳过。"数据分片"尚未实现，移到阶段 5 的 FineWeb-Edu 数据准备中完成。
- **阶段 4 已打标签** `stage-4`。
- **阶段 5 ① 交叉熵、困惑度与 BPB 已讲解**：损失单位为 nats/token，困惑度 = e^loss（等可能候选数，几何平均）；除以 ln 2 换成 bits（−log₂ p 是用模型概率编码时的码长，交叉熵是平均码长）；BPB = (loss / ln 2) × token 数 ÷ 原文 UTF-8 字节数，可在不同 tokenizer 之间比较。练习：损失 5.2 对应困惑度约 181；7.50 bits/token、3.08 字节/token 对应 BPB 约 2.43，优于 BPB 2.60 的字节级模型（用户初算 2.84，已纠正）。
- **阶段 5 ② HellaSwag 数据与选项损失已完成**：`huggingface-hub` 与 `pyarrow` 为正式依赖；`src/gpt/hellaswag.py` 的 `load_hellaswag` 从固定版本（`218ec52`）的 `Rowan/hellaswag` 下载验证集 parquet（10,042 道题，label 为字符串）；`render_example` 把情景与 4 个选项（前加空格）拼成 (4, L) 的 tokens 与 mask，短行补 0；`ending_losses` 错开一位、`reduction="none"` 后用 mask 求每个选项的平均 token 损失（`logits[:, :-1]` 切片后不连续，须用 `reshape`）。随机基线 0.25，标准差约 0.0043；用平均而非总损失，因为总损失偏向短选项。助手用 OpenAI 权重预跑：acc 0.2858，**acc_norm 0.2955**。`tests/test_hellaswag.py` 4 个测试（形状与 label、mask 解码等于选项、与逐个选项单独前向对照、慢速的数据完整性），不错开、mask 错位、只求和、除以整行长度均被发现。共 95 个测试。
- **阶段 5 ② HellaSwag 评估已验证**：`scripts/eval_hellaswag.py` 用 transformers 加载 OpenAI GPT-2，转成本模型后逐题评估（fp32，GPU），全部 10,042 道题 **acc 0.2858、acc_norm 0.2955**，用时 198 秒，与预跑结果完全一致。验证集按来源排序：前约 3,240 道为 ActivityNet（每行约 44 个 token），之后为 WikiHow（约 113 个 token），所以速度在 3000 题后减半，前 3000 题 acc_norm 约 0.344、WikiHow 部分粗算约 0.275。`--limit` 只取前面的题目，分数会偏高，比较模型须用全部题目或相同子集。
- **阶段 5 ③ 分片函数已完成**：FineWeb-Edu `sample/10BT`（数据集版本 `87f0914`）共 14 个 parquet，前 13 个各 2.0 GiB、最后一个 0.5 GiB，共 26.6 GiB；先准备前 1 到 2 个文件（约 7 到 15 亿 token）。约定每个分片 1 亿个 token（uint16，约 200 MB），第一个分片作验证集，其余为训练集；多分片后续训需记录分片编号与分片内位置，且文件顺序须固定。`src/gpt/data.py` 的 `iter_shards(documents, shard_size)` 把逐篇 token 数组拼成连续的流，每满 `shard_size` 产出一个分片，文档可跨分片，最后不足的部分单独产出（不产出空分片），`shard_size <= 0` 抛出 `ValueError`；yield 后必须新建缓冲区，否则调用方先收集再使用时前面的分片会被覆盖（逐个 `np.save` 时看不出）。初版满的判断写成 `len(buffer) - 1`，`filled` 越过后 `n` 恒为 0 导致死循环。`tests/test_data.py` 新增 4 个测试（跨文档切分、整倍数不留空尾、长文档跨多个分片、非正大小报错），不新建缓冲区、总产出尾巴、丢掉尾巴、尾巴产出整个缓冲区均被发现，长度检查漏掉 0 时测试卡死。加入开发依赖 `pytest-timeout`，全局 `timeout = 120`；Windows 上超时会结束整个 pytest 进程并打印卡住处的调用栈。共 99 个测试。
- **阶段 5 ③ 批量编码与数据准备脚本已完成**：`src/gpt/data.py` 的 `tokenize_documents(texts)` 用 `encode_ordinary_batch`（8 线程）批量编码，测试与逐篇 `tokenize_document` 对照；实测 1 线程 560 万、8 线程 1870 万 tokens/s，再加线程不再提高。`scripts/prepare_fineweb.py` 的 `iter_documents` 按文件顺序下载、`iter_batches` 分批读取并逐篇产出，`main` 用 `iter_shards` 切分，保存为 `val_000000.npy` 与 `train_000001.npy` 起的训练分片，够数后 `break`（不再下载后面的文件），最后写 `meta.json`（数据集、版本、编码、分片大小、实际分片数、token 总数；有此文件即表示全部写完）；输出目录已存在时报错。助手用 14 个本地小 parquet 核对：分片拼接与逐篇编码逐 token 相同，数据不足时如实记录分片数。用户试跑 3 个 100 万 token 的分片（`data/fineweb_test`），前 200 篇与原 parquet 逐 token 一致。第一个 parquet 为 72.6 万篇、约 7.56 亿个 token；每篇平均 1065、中位数 594 个 token；约 4.64 字节/token。验证集与训练集的 token 不重叠，但边界上的一篇文档会被切开，影响可忽略。共 101 个测试。
- **阶段 5 ③ 多分片 loader 已完成**：`src/gpt/data.py` 的 `ShardedTokenLoader(paths, batch_size, seq_len)` 内部复用 `TokenLoader`，内存中只保留当前分片；取出 batch 后若内部 `position == 0` 就换到下一个分片，全部读完回到第一个；`paths` 为空时抛出 `ValueError`。`paths` 由调用方用 `sorted(glob("train_*.npy"))` 准备。分片末尾不足一个 batch 的部分丢弃（B=4、T=1024 时每个分片 256 个 token）。14 个训练分片可供约 2670 步不重复读取。2 个新测试（两个分片的 5 个 batch 起点为 0、6、100、0、6；空列表报错），换分片后多取一次、停在最后分片、从不换分片、只检查 None 均被发现。助手另用 100 组随机分片各读两轮核对 x 与 y。共 103 个测试。
- **阶段 5 ③ checkpoint 支持多分片已完成**：`TokenLoader` 与 `ShardedTokenLoader` 提供 `state_dict`/`load_state_dict`，后者保存 `shard_index` 与分片内 `position`；恢复时须先 `_load_shard` 再设位置，反过来位置会随旧 loader 丢掉且不报错。checkpoint 中的键由 `loader_position` 改为 `loader`，以前的莎士比亚 checkpoint 不能再用于续训。新测试在 19 个 token 的第二个分片中间中断（状态为 1、6），恢复后起点为 106、112、0；漏恢复分片编号、漏恢复位置、顺序反过来、checkpoint 不恢复 loader 均被发现。助手另在 20 个不同位置中断并逐 batch 对照。共 104 个测试。
- **阶段 5 ④ 训练脚本支持配置文件与分片数据**：`scripts/train.py` 用必填的 `--config` 读取 `configs/*.json`（`model` 与 `train` 两部分，未写的字段用 dataclass 默认值），`--data-dir` 改为必填，`--bf16` 移除，`--max-steps` 默认 `None`、传入时用 `replace` 覆盖；训练数据用 `sorted(glob("train*.npy"))` 加 `ShardedTokenLoader`，单文件与多分片通用；`TrainConfig.eval_tokens` 限制验证集只取前若干个 token。`configs/gpt2-124m.json`：B=4、T=1024、accum 128、1907 步（约 10 亿 token，待实测 5080 后再定）、预热 100 步、lr 6e-4 → 6e-5、每 100 步评估前 100 万个验证 token。验收：莎士比亚 500 步（`experiments/shakespeare-check`，验证损失 5.175）与重构前脚本**逐位相同**；`fineweb_test` 两个分片能正常训练。与 `shakespeare-bf16`（5.222）不同，是因为后者在换 SDPA 之前运行（用 `1f20300` 的代码重跑，第 0 步与其完全一致）；以后重构以 `shakespeare-check` 为基准。仅舍入误差就能使最终验证损失相差约 0.05。
- **阶段 5 ④ HellaSwag 评估已移入库**：`src/gpt/hellaswag.py` 的 `evaluate_hellaswag(model, examples, device)` 逐题评估并返回 `{"acc", "acc_norm"}`，开头 `eval()`、结束恢复 `train()`，不移动模型（由调用方负责设备）；题目由调用方读一次后传入。`scripts/eval_hellaswag.py` 改为调用它，重跑结果与之前逐位相同（acc 0.2858、acc_norm 0.2955，198.5 秒）。测试利用随机初始化模型每个 token 的损失都约为 11：按总损失必选最短的选项（第 3 个），按平均损失的选择无法手算，先用 `ending_losses` 求出再设 label；两种预测写反、不转 int、分母错、不恢复训练模式均被发现。共 105 个测试。
- **阶段 5 正式数据已生成**：`data/fineweb_edu` 共 15 个分片（`val_000000` 与 `train_000001`～`train_000014`），每个 1 亿 token，共 15 亿；`meta.json` 已写出。
- **阶段 5 ④ 训练中定期评估 HellaSwag**：`TrainConfig.hellaswag_interval`（默认 0 表示不评估），训练脚本在 `yield` 之后、写日志之前判断 `interval > 0 and ((step + 1) % interval == 0 or is_last_step)`，在 bf16 autocast 下调用 `evaluate_hellaswag`，结果记为 `hellaswag_acc`、`hellaswag_acc_norm`；题目只在需要时读取一次。`configs/gpt2-124m.json` 设为 250（约 8 次，每次约 3 分钟）。评估耗时计入下一步的 `elapsed_sec`；续训时 `truncate_log` 会删掉旧记录，不会重复。验收：间隔为 0 时莎士比亚 500 步与 `shakespeare-check` 逐位相同；临时配置（间隔 1000、`--max-steps 2`）只在最后一步评估，acc_norm 0.2536、acc 0.26，均接近随机。HellaSwag 最长一题 166 个 token。
- **阶段 5 ④ 生成样例函数已完成**：`src/gpt/samples.py` 的 `generate_samples(model, prompt, num_samples, max_new_tokens, device, seed=42, top_k=50)` 在 prompt 前加结束符（表示新文档开头），复制成 `num_samples` 行一起生成，用固定种子的独立 `torch.Generator`（不同步数可比较、不消耗全局随机数），结束后恢复训练模式，去掉结束符后逐行解码。测试 prompt 用 GPT-2 演示句 "Hello, I'm a language model,"。3 个测试（以 prompt 开头且个数正确、同种子可复现、恢复训练模式），不用 generator、不恢复训练模式、不去掉结束符、只生成一行、不加结束符均被发现。共 108 个测试。
- **下一项**：训练脚本定期调用 `generate_samples`（`sample_interval`）并写入日志；可选让续训时 `elapsed_sec` 累计；然后用 124M 配置在 `fineweb_edu` 上短时间试跑，再实测 5080 并确定预算。

## 进度记录

| 日期 | 进展 | 下一步 |
| --- | --- | --- |
| 2026-12-01 | 回顾 nanochat 学习记录，确定以 GPT-2 复现为主线、再向 nanochat 演进的路线。建立本文件和项目骨架。 | 首次提交，配置 GPU 环境与 pytest。 |
| 2026-12-01 | 开始阶段 0。讲解驱动、PyTorch 自带的 CUDA 运行时和 CUDA Toolkit 三者的区别，以及 uv 如何从 PyTorch 专用索引安装。安排首次提交和 CUDA 版 PyTorch 配置。 | 用户报告驱动支持的 CUDA 版本和四项 torch 检查输出。 |
| 2026-12-01 | 用户完成首次提交，并把 `.gitattributes` 移到根目录。用户曾用全局 pip 安装 cu134 版 torch，核实其不在项目环境中，且因旧驱动只支持 CUDA 12.9 而无法使用 GPU。用户已卸载该 torch，并从官网将驱动更新到 621.47，现支持 CUDA 13.5。 | 配置 cu134 索引并用 uv 安装 torch。 |
| 2026-12-01 | 用户配置 cu134 索引，安装 torch、numpy 和 pytest。四项检查输出 `2.15.0+cu134`、`13.4`、`True` 和 RTX 5060 Laptop GPU，验收通过。解释 NumPy 警告和跨盘硬链接警告。用户将 uv 缓存移到 D 盘，助手按要求清理了 C 盘旧缓存，共 4.2 GiB。 | 提交依赖变更，学习 device 并编写第一个测试。 |
| 2026-12-02 | 用户完成 device 观察练习，四步结果正确，补充说明 `.to()` 是逐字节复制所以逐位相等。`test_matmul_cpu_gpu_match` 修正 device 对象比较和过宽容差后通过，最大误差 6.9e-5，相对误差约 5e-7，已提交。讲解 pytest 输出捕获与 `-s`。 | GPU 计时练习。 |
| 2026-12-02 | 用户提交计时脚本初版：不同步 0.8 ms，同步 0.299 s，约 4.6 TFLOPS。助手复现发现第一段循环遗留的 GPU 任务被计入第二段，实测修正后约 15 ms/次、9.2 TFLOPS；另有计时起点变量错误、main 定义在入口保护内、单位和标签缺失。 | 用户修正计时脚本，并学习如何预估两种计时的倍数。 |
| 2026-12-02 | 用户修正同步位置、计时起点和 `main` 结构，测得 14.7 ms/次、9.32 TFLOPS。按用户要求，助手完成其余整理：加入 argparse 参数、预热循环、单位格式和命名。复测 4096 时为 15.31 ms/次，1024 时为 0.24 ms/次（约 1/64）；不同步耗时都约 0.03 ms，验证了任务提交开销与矩阵大小无关。阶段 0 验收通过。 | 提交并打 `stage-0` 标签，进入阶段 1。 |
| 2026-12-02 | 用户提交计时脚本并打 `stage-0` 标签。开始阶段 1，讲解张量的存储与步长，安排交互预测和布局测试。 | 用户报告预测与实际结果，编写 `tests/test_tensor_layout.py`。 |
| 2026-12-02 | 用户追问 `view` 的作用及可行条件，讲解"拆分总可行、合并需满足 stride[i]==size[i+1]×stride[i+1]"，并用 GPT-2 注意力的拆头和拼回说明 `.contiguous()` 的必要性。用户报告 10 项观察输出均正确，但第 4 项的原因只说了"不连续"，第 9、10 项缺少用规则作出的解释和 stride。 | 用户用合并条件解释第 4、9 项，按拆分规则算出第 10 项的 stride，然后编写布局测试。 |
| 2026-12-02 | 推导拆分步长 (b×s, s) 和合并后沿用内层步长，讲解切片 step、`*` 解包、`itertools.product`。审阅布局测试，先后发现：漏写方法调用括号（`flatten`、`data_ptr`，后者使断言恒真）、`contiguous()` 的返回值未接收、变量复用导致 stride 判断错误、两个测试同名导致前一个被覆盖（只收集到 5 个）。用户修正后 6 个测试通过，引入 ruff，检查全部通过。 | 移动一处断言后提交，进入自动求导引擎。 |
| 2026-12-02 | 用户移动断言，助手补上文档字符串，并按用户要求提交 `563340e`（ruff）和 `8b3a4e0`（布局测试）。阶段 1 专题一完成。开始专题二，讲解计算图、链式法则和梯度累加。 | 用户手算示例表达式的 6 个梯度，实现前向的 `Value` 类。 |
| 2026-12-02 | 审阅 `Value` 初版，发现：放在了 `src/fundamentals`（可编辑安装下碰巧能导入，打包时会缺失）、两个 `__init__` 互相覆盖、`__repr__` 用 print 而非 return、`_prev` 用了列表、叶子节点构造不便。移动文件夹时编辑器仍开着旧路径，导致出现两份文件。用户修正后 ruff 通过。手算 6 个梯度 `-2, 4, -2, -2, 6, -4` 全对，前向检查三项正确。 | 用户补充 dL/da 的推导和 `_prev` 链的解释；用闭包实现 `_backward`，手动按逆序调用并核对梯度。 |
| 2026-12-02 | 用户正确推导 dL/da 的链式法则。讲解"上游梯度"按梯度流向命名（即 dL/d(out)），以及 `+=` 用于累加多条路径（残差、权重共享），清零是它的代价，也是梯度累积的基础。用户实现加法和乘法的 `_backward`，代码正确。逆序手动调用得到 6 个梯度与手算一致；顺序反过来时 e、c、a、b 的梯度均为 0；`a+a` 得 2，`a*a` 得 6。讲解类级属性注解与 `__init__` 赋值的区别。 | 用户解释顺序反过来时梯度为 0 的原因；实现基于拓扑排序的 `backward()`，并编写对照 torch 的测试。 |
| 2026-12-02 | 用户正确解释逆序调用时梯度为 0。`backward()` 初版按正序调用，结果和手动顺序反过来时相同；且用一个列表同时做访问判断和拓扑排序。修正为 `reversed(topo)`，并拆分 `visited` 集合与 `topo` 列表。测试初版写死手算值，改为与 torch 对照；先后遇到读取非叶子张量 `.grad` 得到 None 的问题（`d_t`、`z_t`），讲解 torch 只保存叶子节点的梯度。两个场景共用 `a` 时梯度跨 `backward()` 累加为 13。9 个测试和 ruff 检查全部通过，已提交。 | 补充更多运算。 |
| 2026-12-04 | 审阅 `__pow__` 初版（跳过了推导步骤）：局部导数按指数函数求成 aⁿ·ln a，且误写为 `math.log(math.e, a)`（即 1/ln a）；缺少 `out.grad` 并用了 `=`；`isinstance(x, int or float)` 实际只检查 int；`(self)` 不是元组；参数名 `pow` 遮蔽内置函数。另外，`__mul__` 的注解 `"Value" \| float` 在 Python 3.13 中会在定义时求值，导致整个模块导入失败。 | 用户区分幂函数与指数函数并推导 d(aⁿ)/da，修正以上问题。 |
| 2026-12-04 | 用户修正 `__pow__`，局部导数 n·aⁿ⁻¹ 与 torch 对照 5 组（含负指数和小数指数）一致。讲解 `float` 注解包含 int（PYI041）、`assert` 与 `raise TypeError` 的区别、tanh 导数推导与饱和、特殊方法不可自造（用普通方法 `tanh`）。实现 tanh、取负、减法、除法和反射方法：`tanh` 曾用 `=`（已改为 `+=`），`__add__` 曾缺数字包装；`__rsub__`/`__rtruediv__` 写成 `other - self`，导致无限递归。其余运算与 torch 对照一致。 | 用户修正两个反射方法，补充文档字符串和测试。 |
| 2026-12-04 | 讲解反射方法的调用时机（左操作数返回 NotImplemented 后才调用右操作数的 `__rxxx__`）。用户修正递归问题，补写 4 个测试，13 个全部通过。审阅发现：`test_pow_and_tanh`（a³=27）和 `test_neuron`（输入 49）都使 tanh 饱和，torch 梯度恰为 0，即使把 tanh 的 `_backward` 整个删掉，这两个测试也会通过（已实测）；`test_composite_ops` 只除以数字，没有覆盖 Value/Value 的除法和减法；`test_mixed_with_numbers` 让三次 backward 的梯度叠加；文档字符串过简；ruff 有 1 个 UP034 和 2 个文件需要格式化。 | 用户改用不饱和的输入，补充覆盖并修复格式。 |
| 2026-12-05 | 按用户要求，助手把两个 tanh 测试的输入改到非饱和区，复验删掉 tanh 的 `_backward` 后两个测试都会失败。用户用 parametrize 改写组合运算和混合运算的测试（`-x` 改为 `-x + y`，使两个叶子节点都参与），`test_neuron` 改用 zip 逐个比较并附带出错参数名，补齐文档字符串。17 个测试和 ruff 检查全部通过，已提交。专题二完成。 | 专题三：手写反向与 gradcheck。 |
| 2026-12-05 | 开始专题三。讲解张量反向的输入输出（grad_out 与原张量同形状）、下标推导法、向量-雅可比积、`autograd.Function` 的 `ctx.save_for_backward` 与 `apply`，以及 gradcheck 的数值求导原理和为何需要 float64。以 dL/dx = g @ W 作示例。 | 用户推导 dL/dW、dL/db，实现 `LinearFunction` 并通过 gradcheck。 |
| 2026-12-05 | 用户得出 dW = g.T @ x、db = g.sum(0)。追问较多，依次讲解：W 存为 (out, in) 时下标为 W[o,i]（与 HF Conv1D 的 (in,out) 对比）、L 的含义、偏导中只有含目标变量的项留下、求和维度由"影响哪些输出"决定、求和式写回矩阵时按被求和下标的位置决定是否转置、`sum(dim)` 消去该维、广播即 expand，反向为求和（B = 1 @ bᵀ 验证）、完整雅可比矩阵是 N 个 W 组成的块对角矩阵（GPT-2 MLP 约 10 TB，而 VJP 约 3 MB）、为何必须继承 `autograd.Function`。用户实现 `LinearFunction`：前向与 `F.linear` 一致，gradcheck 通过，`grad_fn` 为自定义节点；类名误拼为 `LinearFuntion`。讲解 ctx 和 `apply` 的执行过程（ctx 即 grad_fn 节点，每次调用各一个；`save_for_backward` 有原地修改检查）。 | 修正类名和命名，补注解与形状注释，编写测试。 |
| 2026-12-06 | 用户修正类名、命名、注解与文档字符串；助手按要求统一形状注释的括号，并改正 `weight.T` 的形状。讲解 `grad_fn`、形状注释位置、`F.linear` 与 `apply` 的参数、gradcheck 的必要性、`type(...).__name__`、张量 `==` 逐元素比较导致 assert 报错。3 个 Linear 测试通过（共 20 个），已验证把 grad_weight 乘 2 时 gradcheck 失败。待改：未固定随机种子、三处重复构造输入、未使用的 pytest 导入、import 顺序与格式。 | 用户整理测试后提交 Linear；进入 softmax + 交叉熵。 |
| 2026-12-06 | 讲解 `_backward` 的意义（延迟执行、闭包、各节点自带求导使引擎与运算解耦）。用户改用 randn 并修复 ruff；按用户要求，助手加入固定种子的 `make_linear_inputs()`、去掉 gradcheck 前多余的 assert、补文档字符串空行，复验改错时 gradcheck 失败，已提交。 | softmax + 交叉熵。 |
| 2026-12-07 | 用户推导出 ∂L_n/∂z_k = p_k − 1[k=t]（第二项曾漏掉 exp 和链式法则的内层导数），讲解自然对数、logsumexp 不可拆、onehot 的含义与 `num_classes`、`math` 不能用于张量、`keepdim` 与广播方向、高级索引 `log_p[arange(N), target]`、返回 None 的原因。`CrossEntropyFunction` 经多轮修正（形状读取、非标量损失、漏乘 grad_out）后：前向与 `F.cross_entropy` 一致、gradcheck 通过、grad_out=0.25 时梯度正确、logits×1000 时损失有限。按用户要求，助手补充形状注释并整理 grad_logits，学习笔记保留在代码注释中。更正了"gradcheck 必须用 lambda"的说法（实测它会跳过不需要梯度的输入）。测试 6 个通过，但大数值测试用 `!= inf` 判断，已实测朴素 softmax 得到 nan 时它仍通过。 | 用户改用 `torch.isfinite`，修正文档字符串与格式后提交。 |
| 2026-12-07 | 用户改用 `torch.isfinite` 并整理测试；复验朴素 softmax 时大数值测试失败、去掉 /N 时 gradcheck 失败，已提交 `678ec4d`。开始 LayerNorm：把前向拆成 5 个简单步骤，先推导 dβ、dγ、dx̂。 | 用户推导 dβ、dγ、dx̂，再逐步反推 dx。 |
| 2026-12-07 | 讲解有偏与无偏方差、逐元素乘法的广播、归约运算改变形状（前向归约↔反向广播）。用户逐步推导 LayerNorm 反向：dγ 曾误用 x、dvar 的局部导数曾误写为 var·2xc、dμ 曾漏负号和求和，均已纠正；最终 dx = dxc − mean(dxc)，并给出完整推导与"每行梯度和为 0"的解释。`LayerNormFunction` 初版两处把梯度变量与前向变量混用（`x_hat`/`grad_x_hat`、`rstd`/`grad_rstd`），gradcheck 失败；修正后前向与 `F.layer_norm` 一致、gradcheck 通过，dx 每行之和约 1e-16。 | 编写 LayerNorm 测试后提交。 |
| 2026-12-07 | 讲解 `normalized_shape` 按位置对应最后几维、N=C 时的风险、每行梯度和为 0 的两种证明（代数与平移不变性）、`randn_like` 构造随机 grad_out、期望为 0 时只有 atol 起作用。用户完成 3 个 LayerNorm 测试，26 个测试和 ruff 全部通过，已提交。 | GELU。 |
| 2026-12-07 | 用户推导出 tanh 近似 GELU 的导数 0.5(1+t) + 0.5x(1−t²)·√(2/π)(1+3·0.044715x²)，与 torch 在 [−4, 4] 上一致（最大误差约 6e-17）；书面写法有一处括号未闭合。提醒 `F.gelu` 默认是 erf 精确版，需传 `approximate="tanh"`（两者最大相差约 4e-4）。 | 用户实现 `GELUFunction` 与测试。 |
| 2026-12-08 | `GELUFunction` 初版：对浮点数调用 `torch.sqrt` 报错、误把 `torch.rsqrt`（平方根倒数）当平方、局部导数用了 `grad_` 前缀。修正后改为从 grad_out 逐步回传，常量提到模块开头；辅助函数曾命名为 `test_gelu_inputs` 被 pytest 当成测试并警告，已改名。28 个测试、ruff 全部通过，无警告，已提交。阶段 1 验收通过。 | 打 `stage-1` 标签，进入阶段 2。 |
| 2026-12-08 | 用户打 `stage-1` 标签。开始阶段 2，讲解 GPT-2 124M 的 5 个配置项与各模块的参数形状，安排手算参数量和 `GPTConfig`。 | 用户报告各部分参数量与总数，实现 `GPTConfig` 和参数量公式函数。 |
| 2026-12-08 | 用户手算参数量：wte、wpe、每个 Block 各部分全对，每个 Block 为 12C² + 13C = 7,087,872，12 层共 85,054,464；`ln_f` 曾误以为是 ln_1 + ln_2，纠正为独立的 2C；讲解权重共享使 `lm_head` 计入 0（不共享时约 163M）。总数核对为 124,439,808，公式为 VC + TC + L(12C² + 13C) + 2C（用户初写时把 L 写成了 12）。 | 实现 `GPTConfig` 和 `count_parameters`，编写测试。 |
| 2026-12-08 | 用户实现 `GPTConfig` 和 `count_parameters`。测试初版传入的是类 `GPTConfig` 而非实例，因 dataclass 默认值保留为类属性而碰巧算对；另有 `congif` 等拼写错误。修正后，按用户要求，助手补充层数缩放测试并整理注释，30 个测试和 ruff 全部通过，已提交。 | √d_head 专题，然后实现 `CausalSelfAttention`。 |
| 2026-12-08 | 开始 √d_head 专题。讲解期望与方差的三条性质（方差定义、独立变量乘积的期望、独立变量和的方差），以及缩放 aX 的方差为 a²Var(X)。 | 用户推导单项 q_i·k_i 的均值与方差、点积的方差、除以 √d 后的方差，然后做统计实验。 |
| 2026-12-10 | 用户推导点积方差：曾把 E[q²] 当成 (E[q])² 得到方差 0，纠正后得到 Var = d、缩放后为 1。讲解大小写区分矩阵与向量、`torch.var` 的无偏估计与本场景的关系、样本方差的相对误差约 √(2/n)、einsum、softmax 雅可比矩阵 diag(p) − ppᵀ 及其两种推导、Frobenius 范数、scores 与 weights 的区别。实验 1 初版 q、k 形状写反成 (d, 100000)，结果约 10 万（与推导一致的错误）；修正后方差/d 在 0.99–1.01。实验 2 显示缩放前平均最大概率 0.84、范数 0.18，缩放后 0.25、0.30。按用户要求，助手调整打印格式。测试改用 parametrize，33 个测试与 ruff 全部通过，已提交。√d_head 待讲项已移除。 | 实现 `CausalSelfAttention`。 |
| 2026-12-11 | 讲解转置交换 shape 与 stride、`is_contiguous` 的判断标准、注意力所需的线性层、n_embd 须被 n_head 整除的原因、`split` 与 `q @ k.transpose(-2, -1)`。`CausalSelfAttention` 初版有 4 处错误：缺 `super().__init__()`、掩码属性误拼为 `mark` 且与 `register_buffer` 冲突、整除检查写成 `n_embd % n_embd`、`head_dim` 用 `/` 得到浮点数；修正后形状、因果性、SDPA 对照、参数名与 `ValueError` 检查全部通过。编写测试时依次遇到：float64 输入与 float32 参数的 dtype 不一致（借此讲解 `Module.to()` 原地修改、`Tensor.to()` 返回新张量，以及 `to(dtype)` 不转换 bool 缓冲区）、修改最后一个位置需先 `clone()`、前缀切片误写为 `:6`（应为 `:-1`）、SDPA 对照缺少拼回步骤、`pytest.raises` 未配合 `with` 而假通过、with 块中放的是不会报错的 `GPTConfig(...)`。修正后 37 个测试与 ruff 全部通过，三项故意改错检验均按预期失败，已提交。`Module.to()` 待讲项已移除。 | 实现 `MLP` 与 `Block`。 |
| 2026-12-12 | 讲解 pre-norm 与 post-norm 的区别（残差主路径上是否经过 LN、展开后对 x_0 的导数含单位矩阵、`ln_f` 与 1/√(2L) 缩放的由来）、`nn.LayerNorm(C)` 按位置取最后几维而非按数值匹配（整数会被包成 `(C,)`；`F.layer_norm` 只接受元组）、`sum(p.numel() for p in module.parameters())` 统计参数量且共享权重只计一次、用 `no_grad` 加 `.zero_()` 原地修改参数（不能给子模块名赋张量，Linear 的 weight 形状为 (out, in)，bias 也要置零）。`MLP` 一次写对，助手按要求整理命名与注释；`Block` 初版 `__init__` 拼写为 `__inti__`，`forward` 把 LN 放在子层输出之后且 MLP 接收了注意力分支输出，修正后形状、参数量 872、置零恒等均正确。用户编写 4 个测试，助手修正两处命名后 41 个测试与 ruff 全部通过，故意改错检验按预期失败，已提交。讲解梯度直达第一层的好处。 | pre-norm 与 post-norm 梯度对比实验，然后实现 `GPT`。 |
| 2026-12-12 | 讲解堆叠 Block 不需要完整 GPT、随机种子用于复现与对照、梯度范数 `.grad.norm().item()` 的含义。用户写出 `PostNormBlock` 与初版实验：默认初始化 24 层时 pre-norm 的权重梯度从输入端 709 降到输出端 372，post-norm 约 518 到 413，与助手预测不符。助手补充对照后修正结论：残差保证 dL/dx 不低于输出梯度但不保证各层均匀；post-norm 在深层或大分支时梯度衰减并波动；小初始化下两者初始化时几乎相同。按用户要求，助手重写脚本（记录 dL/dx、初始化方案、argparse、表格输出），已提交。 | 实现 `GPT` 与初始化。 |
| 2026-12-13 | 讲解 `lm_head` 的作用（隐藏向量与每个 token 的输出向量做点积得到 logits，与 wte 共用一张表、方向相反）、完整的数据流与各步形状、在 `__init__` 中保存 `self.config` 供 forward 使用、`view` 与 `reshape` 的区别（logits 一定连续；`idx[:, 1:]` 不连续时 view 报错、reshape 悄悄复制）。`GPT` 初版：缺少外层 `GPT` 与 `transformer` 前缀、未真正共享权重、直接调用 `ModuleList`（无 forward）、`ln_f` 外多加了残差、`arange` 未指定设备，另有命名、`!= None`、类型注解等问题；修正后参数量、权重共享、参数名、超长报错与 GPU 运行全部正确。测试初版用浮点数作 token id 与 targets（Embedding 需整数下标，cross_entropy 的浮点 target 被当作概率分布）、对整数张量设 `requires_grad`、种子在建模型之后、`tset_` 拼写使测试未被收集。修正后助手把默认配置换到参数量测试（验收 124,439,808）、权重共享测试改用小配置，45 个测试与 ruff 通过，已提交。 | GPT-2 初始化与初始损失验收。 |
| 2026-12-13 | 讲解 N(0, σ²) 的含义（第二个参数是方差，`nn.init.normal_` 接收标准差）、`wte[v]` 是按 token id 取行。推导默认初始化下损失约 473：用户起初以为模型倾向于其他 token，讲解点积的两种写法、N(0,1) 向量长度 √C、LayerNorm 输出满足 \|h\|² = C、固定 h 与独立随机向量点积的方差 σ²\|h\|²，实测自身 logit 477、其他 logit 标准差 27.7。用户推出 std 0.02 时标准差为 0.02√C、均匀分布时交叉熵为 ln V，补充 ln V + s²/2 的修正。用户推导 1/√(2L)（总方差 2Lσ² → a²·2Lσ²，取 a = 1/√(2L)）。`_init_weights` 初版未被调用、c_proj 的 std 多了平方且对 int 调用 `torch.sqrt`、c_proj 初始化两次；第二版方法名写成 `__init__weights` 触发名称改写、缩放被后一行覆盖；讲解循环内重新赋值与 float 不可变。测试初版对模块调用 `torch.std`、小矩阵波动约 18% 超出容差、按名字遍历可能空跑，讲解 `torch.all(p == 0)`。47 个测试与 ruff 通过，三项故意改错均按预期失败，已提交。阶段 2 验收。 | 打 `stage-2` 标签，进入阶段 3。 |
| 2026-12-13 | 讲解 HF（Hub 与 transformers 库）及其在本项目中作为参考答案的角色、REPL 的使用与 `...` 续行。用户观察 state_dict：判断一一对应但只检查了单向的前 16 个键；转置的权重漏掉了方阵 `attn.c_proj`；不清楚转置原因，讲解 Conv1D 的 (in, out) 存储。`from_hf_state_dict` 初版把 `c_attn` 拼成 `c_atten`、转置结果只赋给循环变量而未保存；修正后 logits 与 HF 最大差 6e-5、argmax 全同。讲解浮点加法不满足结合律、allclose 的判断条件、rtol 与 atol 的分工（用户误把最大绝对误差当相对容差）、`.eval()` 与 dropout、pytest fixture 与 `importorskip`、slow 标记。测试初版把 `(logits, loss)` 解包反了导致 `None mismatch`，`assert_close` 参数顺序颠倒。助手修正导入排序、文档字符串并为常量补注释，48 个测试与 ruff 通过，已提交。 | 生成函数与贪心对照。 |
| 2026-12-13 | 用户回答采样问题：T→0 趋于贪心、T→∞ 趋于均匀（补充概率比 exp((z_i−z_j)/T) 的推导）；截断设 −inf 使概率为 0（GPT-2 的 logits 全为负，设 0 反而最大）；贪心可对照是因为 argmax 是 logits 的确定函数（补充前两名差距小于浮点误差时可能分叉，采样消耗随机数无法逐 token 对照）。讲解 `torch.multinomial` 的输入输出与 `torch.Generator`、top-k 阈值写法与 `-1:` 保持维度。`sample_next_token` 初版未处理 `top_k=None` 与贪心分支（T=0 时 nan）；修正后补负数检查。测试设计：手写 logits 避免巧合，top-k 须断言集合相等而非子集（只保留第一名的错误实现也满足子集）。测试初版下标从 1 开始、只抽 10 次、贪心断言对多元素张量用 assert；频率测试 `bincount` 收到二维输入、未除以样本数、softmax 缺 dim、`assert_close` 只给 atol。修正后 50 个快速测试与 ruff 通过，三项故意改错各被一个测试发现。助手只提交采样函数与测试，`generate` 占位留在工作区。 | 实现 `GPT.generate` 与 HF 贪心对照。 |
| 2026-12-14 | 讲解 `max_new_tokens` 是循环次数（HF 中为上限，遇结束符提前停止）。`generate` 初版 `torch.cat` 未用元组、截断写成 `idx[:, -block_size]` 少了冒号（单个下标去掉维度，与 `values[:, -1:]` 同理），讲解切片越界自动截断可省去 if、`int \| None` 注解。用户与 HF 贪心对照一致，GPT-2 续写陷入重复，讲解贪心退化与采样的作用。讲解快速测试用小配置与随机 id、慢速测试用 fixture 中的预训练模型与 tokenizer、`[ids]` 增加批次维、断言附带解码文本；`do_sample` 与 `pad_token_id` 的含义。测试中形状断言缺失、负数 temperature 测试绕经 generate、辅助函数返回值不便复用、失败信息只写了一半、写死 50256；修正后助手补全 generator 注解、删去多余的 eval、调整注释位置。55 个测试与 ruff 通过，两项故意改错按预期失败，已提交。阶段 3 验收。 | 打 `stage-3` 标签，进入阶段 4。 |
| 2026-12-14 | 用户打 `stage-3` 标签，进入阶段 4。讲解 tiktoken 在数据流程中的位置。用户预测：带空格的词 id 不同（对）；不清楚汉字的编码，讲解"你好"为 6 个 UTF-8 字节、合并后 4 个 token；把 `encode_ordinary` 与 `allowed_special` 的结果说反；空间节省误乘词表大小，讲解词表大小（token 种类数，决定 dtype）与数据 token 总数（决定文件大小）的区别。按用户要求逐步带写 `tokenize_document`，介绍 `np.ndarray` 与 `np.array`、tiktoken 的方法。用户问结束符为何放开头，讲解拼接后它是分隔符，开头与结尾几乎等价，统一约定即可。用户写完 3 个快速测试与 HF 对照测试；助手补一段含缩进与连续空格的文本并修正格式，63 个测试与 ruff 通过，已提交。 | 小数据集与 DataLoader。 |
| 2026-12-14 | 讲解 x 是输入、y 是每个位置的下一个 token。用户手算 2×3 的 batch 正确、下一个 batch 的起点正确、不能打乱 token 的理由正确；所需 token 数答成 2BT，纠正为 BT + 1（x 与 y 只错开一位）。讲解 `urlopen` 只读入内存、下载单独成函数、argparse 属性名规则、B 和 T 属于 DataLoader 而非数据文件。脚本初版两段长度各自取整漏掉 1 个 token（且比例为 0 时 `tokens[-0:]` 取到全部），改为共用分界点；随后把完整的 `tokens` 存进 `train.npy`、未存 `val.npy`，讲解数据泄漏与保存后读回核对。修正后核对通过，已提交。 | 实现 `TokenLoader`。 |
| 2026-12-14 | 用户以为切片后不能用 `view`，讲解步长为 1 的一维切片仍连续，与 `idx[:, 1:]` 的区别。`TokenLoader` 一次写对；助手发现自己建议的 14 个 token 的流测不出边界错误，改用 13 和 12。测试初版没有检查 y（y 等于 x 时全部通过）、dtype 和长度边界，补齐后 7 种故意改错均被发现。讲解取出 batch 时转 int64 的原因：uint16 不被 Embedding 接受，int32 能过 Embedding 但 `cross_entropy` 的 target 不接受。助手删去不再使用的 `STREAM`，67 个测试与 ruff 通过，已提交。 | AdamW 原理与手写对照。 |
| 2026-12-15 | 推导 AdamW。用户依次提问并理解：βᵗ 的 t 是步数的次方、λp 来自 L2 惩罚项的导数、权重衰减与梯度更新是同一步的两部分、一阶矩（方向及其稳定性）与二阶矩（梯度的典型大小）的作用、真实梯度每步都变而恒定梯度只是简化例子、m 的更新是指数移动平均且偏差修正等于把权重归一化。带写 `adamw_step`：初版把张量放进 `sub_` 的 `alpha`，标量手算例子能通过而矩阵报错，改正后与 torch 误差 2e-16。讲解 `Parameter(ours.clone())` 作对照组、m 和 v 在循环外创建。测试初版用默认 ε 与全正梯度，ε 放进根号时发现不了，助手改为 `eps=1e-3` 与正负随机梯度。69 个测试与 ruff 通过，已提交。 | 训练循环与单 batch 过拟合。 |
| 2026-12-15 | 讲解 `description=__doc__` 在 `--help` 中的作用。`overfit_batch.py` 初版 `model.parameters` 与 `loss.item` 漏括号、未移到 GPU、`--data` 定义后未使用、batch 默认值为 32；修正后 50 步损失降到 0.039。用户对比去掉 `zero_grad()` 的结果，讲解梯度累加使过时梯度永不淡出、损失冲高后回升，且不会报错。测试初版用 124M 默认配置在 CPU 上耗时 37 秒，用户问是否改用 GPU；讲解小模型在 GPU 上因提交开销反而更慢、测试检查代码逻辑与模型大小无关，改用小配置后约 0.2 秒。70 个测试与 ruff 通过，三项故意改错按预期失败，已提交。 | 权重衰减的参数分组。 |
| 2026-12-15 | 讲解参数分组：bias 与 LayerNorm 不衰减的原因、`param_groups` 的写法、`betas` 取 0.95 的含义、`parameters()` 每次返回一个参数且自动去重。`build_optimizer` 初版 `p.dim` 漏括号（第三次漏写方法括号）、函数名拼错；修正后两组数量与预期一致。讲解用 `numel()` 求两组的参数总数。测试原先不检查 `lr` 与 `betas`，且 `lr=1e-3` 恰好等于 PyTorch 默认值，助手补上断言并改用 3e-4。71 个测试与 ruff 通过，已提交。 | 学习率调度。 |
| 2026-12-15 | 学习率调度：用户手算 4 个点正确，并正确解释预热用 `step + 1` 的原因；追问 r 为何不加 1，讲解 r 是衰减进度，从 0 开始对应 `max_lr`，与预热末步相接。`learning_rate_at` 初版公式全对，漏写 `return lr`。测试补上 r = 0.25 的点，因为中点处余弦与直线结果相同。79 个测试与 ruff 通过，6 种故意改错均被发现，已提交。 | 梯度裁剪。 |
| 2026-12-16 | 梯度裁剪：展示真实训练中梯度范数的突增，讲解全局范数与同比例缩小不改变方向。用户手算三题全对。`clip_grad_norm` 初版漏掉里层 `.sum()`，单元素手算例子掩盖了错误，换成不同形状的梯度才报错；讲解 `params` 与 `grads` 一一对应、官方函数从 `.grad` 读取。测试初版 `p.grad = g` 未复制导致官方函数拿到已裁剪的梯度，并对多元素张量用 `assert ==`；讲解从报错的文件名和行号判断该改函数还是测试。81 个测试与 ruff 通过，已提交。 | 梯度累积。 |
| 2026-12-16 | 梯度累积：用户推导出分 N 份时每份损失除以 N；讲解前提是各份大小相同，AdamW 会掩盖漏除的错误而裁剪和日志会受影响。用户问 `loss.backward()` 的起始梯度，讲解起点为 1，对应标量引擎的初始 `grad = 1`，除以累积步数使传到 loss 的梯度变为 1/N。测试一次写对，82 个测试与 ruff 通过，已提交。 | 验证集评估与训练循环。 |
| 2026-12-16 | 验证集评估：`evaluate` 初版 `tokens.size()` 多写括号（NumPy 的 `size` 是属性）、用 `%` 代替 `//`、漏了调用模型。讲解 `eval()` 修改模型状态需手动恢复，而 `no_grad` 在函数结束后自动恢复；`expected` 是 32 个位置的平均损失而非 token id 的平均。测试正确；助手把流长从 33 改为 48，使 batch 数漏减 1 也能被发现。83 个测试与 ruff 通过，已提交。 | `TrainConfig` 与训练循环。 |
| 2026-12-16 | 训练循环：讲解创建优化器时的 lr 只是占位、`clip_grad_norm_` 同时裁剪并返回裁剪前的范数、优化器跟随参数的设备且状态在第一次 `step()` 时创建。`train` 初版 `next_batch` 漏括号、漏写反向（用户自己发现疑问），讲解反向须放在累积循环内；采用用户提出的 `(step + 1) % eval_interval`。用户质疑验证数据与训练数据重叠，改为不重叠，并观察到错开一位后验证损失变差，因为小模型学到了位置规律。测试初版评估步数只检查子集，且 5 种错误测不出；补两个场景测试。用户把配置提进公用函数导致期望值失效，讲解只提取不影响期望值的部分。讲解 `.clone()` 必需、`.detach()` 为好习惯。助手改正测试 B 误贴的配置，86 个测试与 ruff 通过，已提交。 | 训练脚本与莎士比亚训练曲线。 |
| 2026-12-17 | 用户提出让脚本定期交出日志，讲解 `yield` 与 `return` 的区别，`train` 改为生成器。训练脚本：讲解必填参数与默认值的取舍、`--data-dir` 指向目录的原因、`asdict`、`subprocess.run`、`json.dumps`、`flush`。初版依次出现 `--ouput-dir` 拼写错误、缺少 `main()` 调用导致什么都没发生、实际训练用了默认 124M 配置而与记录不符、日志后缀误写为 `.json`。跑完 500 步，曲线正常且与助手试跑逐位相同。发现记录的 commit 不含未提交的修改，加入 `git_dirty`；讲解变量需先赋值与需要 import 的区别。86 个测试与 ruff 通过，已提交。 | 干净工作区重跑基线，进入 ⑤ 提速。 |
| 2026-12-17 | 用户在干净工作区重跑基线，结果与首次逐位相同；助手写入 README 结果表。讲解吞吐量的计时起止、排除评估与首步预热、`.item()` 已起到同步作用。用户一次写对 `tokens_per_sec` 与三个因子的乘积；助手把变量名与含义对齐并修正格式。86 个测试与 ruff 通过，已提交。基准约 2.7 万 tokens/s。 | bf16 混合精度。 |
| 2026-12-17 | bf16：讲解浮点数的指数位与尾数位，fp16 范围小（70000 溢出、1e-8 变 0）、bf16 精度低（1.001→1.0、257→256）；用户正确回答梯度下溢的后果与参数须用 fp32（1.0 + 0.0001 = 1.0）。讲解 autocast 只决定前向运算的格式、反向沿用前向格式、参数转换节点的反向把梯度转回 fp32、评估也用同样格式以便对比。用户问训练为何在 max_steps 停止，讲解 `range` 到不了 max_steps、末端分支用于防止余弦回升、需要尾段时应把衰减步数与训练步数分开。用户提出 25 步的测试配置，实测余量仅 2 倍，改为 5 步。87 个测试与 ruff 通过，已提交。 | bf16 重跑与 SDPA。 |
| 2026-12-17 | 用户用 bf16 跑完莎士比亚，验证损失 5.22（fp32 为 5.20）、4.97 万 tokens/s；运行时仅测试文件未提交，核对训练代码与 `1f20300` 相同后写入 README。SDPA：基准测试中 124M 手写注意力显存超出 8 GiB、被 Windows 挪到共享内存后极慢，讲解分数矩阵随 T² 增长与 Flash Attention 分块计算不保存 T×T 矩阵。用户把手写注意力移入测试作为参考实现，初版掩码多用了两个下标且漏了 `~`；讲解二维掩码可直接广播、旧代码可由 Git 找回（用户选择保留注释）。87 个测试与 ruff 通过，已提交。 | `torch.compile`。 |
| 2026-12-17 | `torch.compile` 因缺少 Triton 不可用，安装第三方包的尝试被拦截，按计划记录并跳过；讲解它只影响速度。用户询问阶段 5 的耗时与是否换到 5080，给出粗略估算、两台电脑结果不逐位相同但结论一致、可用 Remote-SSH 远程操作。推导 FLOPs：用户得出 Linear 为 6·C_in·C_out（bias 只多 C_out 次加法）、N = 12LC² + VC；注意力项起初把点积长度当成 T、得到整个序列的 CT²，纠正为每个 token 12LTC；占比与 MFU 的单位算错，纠正为 13% 与 41%。`flops_per_token` 公式正确，函数名写成 `float_per_token`，测试中又一次把类 `GPTConfig` 当实例传入，助手改正。89 个测试与 ruff 通过，已提交。 | MFU 写入日志、micro batch 与显存。 |
| 2026-12-17 | 用户问 MFU 在哪一步计算，讲解它依赖停表后的 tokens/s，而每 token 的计算量可在循环前算一次。实现正确；助手把与函数名几乎相同的变量 `flops_per_tokens` 改为 `token_flops`、`token_per_sec` 改为复数，并补上 `0 < mfu < 1` 的断言。89 个测试与 ruff 通过，已提交。 | micro batch 与激活显存。 |
| 2026-12-18 | 用户估算每行激活约 0.835 GiB、不留余量时 B 最大 7、凑 2¹⁹ 需 accum 128，全部正确；讲解留余量的原因（实测空闲仅 6.88 GiB）与 B 取 2 的幂才能整除 2¹⁹。讲解基准脚本一次跑完的注意事项、`del` 与 `empty_cache` 的分工、优化器随生成器释放。用户的基准脚本有参数名、括号位置、未传 B 与 T、读取不存在的键等问题，按用户要求由助手改好并实测，选定 B=4。用户在日志里加入每步耗时，建议改为含评估的总时长 `elapsed_sec`；助手补上递增断言。89 个测试与 ruff 通过，已提交。 | checkpoint 与续训。 |
| 2026-12-18 | checkpoint 前置：用户列出需保存模型参数、m、v、步数与 loader 位置，讲解 lr 可由步数算出无需保存、还需保存配置；讲解不保存优化器会使偏差修正重新开始、不保存位置会从数据开头重读。选定做法 B，由脚本持有优化器与 loader，利用生成器在 yield 处暂停来保存。用户修改 `train` 与测试，助手修改基准脚本；89 个测试与 ruff 通过，60 步训练与改动前逐位相同，已提交。 | `save_checkpoint`/`load_checkpoint` 与续训测试。 |
| 2026-12-18 | checkpoint：讲解保存 `next_step` 而非已完成步数、`map_location`、`tmp_path`，以及中断时不应改小 `max_steps`（它决定学习率曲线）而应在第 4 步后 `break`。用户的初版直接保存配置对象被 `weights_only` 拒绝，讲解 pickle 的安全风险与用 `asdict` 只存基本数据；`train_config` 误存为模型配置；整条日志比较会受计时字段影响，改为只比较确定字段。助手发现周期为 16 的数据使不恢复 loader 位置也能通过，改用随机 token。90 个测试与 ruff 通过，4 种故意改错均被发现，已提交。 | 训练脚本支持保存与续训，GPU 上验收。 |
| 2026-12-18 | 带写配置不一致的测试，讲解 `dataclasses.replace`、`pytest.raises(match=...)`、用不同种子与参数快照检验"先检查再恢复"的顺序。带写训练脚本的保存与续训，讲解日志截断、先写临时文件再改名、续训时核对配置、`--resume` 用开关而非路径。脚本初版依次有 `out_dir` 拼写、`mkdir` 调用两次、`json.load` 与 `json.loads` 混淆、`write_text` 传入列表；修正后又因 `step + 1 % interval` 的运算符优先级只在最后一步保存。GPU 上中断续训与连续训练的 100 条日志逐位相同。91 个测试与 ruff 通过，已提交。阶段 4 验收。 | 打 `stage-4` 标签，进入阶段 5。 |
| 2026-12-20 | 用户打 `stage-4` 标签，进入阶段 5。讲解困惑度、nats 与 bits、BPB 及其中字节数的含义，用户完成困惑度与 BPB 练习。讲解 HellaSwag 的形式、随机基线、平均损失与 mask（标记哪些位置的损失属于选项）。`render_example` 初版把列表直接赋给张量切片；`ending_losses` 一次写对，讲解 N、V 的取值与切片后须用 `reshape`。测试中依次遇到：小配置的 `block_size` 与 `vocab_size` 装不下真实 token、参考版本复用了 mask 与被测变量名、漏去掉批次维导致切出空张量、`assert` 套在 `assert_close` 外、`all(len(...))` 只检查非 0。助手按要求改了变量名、补了文档字符串。95 个测试与 ruff 通过，已提交 `dc0b354`。 | 用 OpenAI 权重复现 HellaSwag acc_norm 约 0.2955。 |
| 2026-12-20 | 讲解 `from_pretrained` 是类方法、评估时 forward 只取 logits（自带的损失为单个平均值、不看 mask、需已错位的 targets）、acc 由平均损失乘以选项 token 数还原总损失、进度打印的内容。`eval_hellaswag.py` 初版 `model.eval` 与 `argmin` 漏括号、分母用了可能为 None 的 `args.limit`、`i + 1 % 100` 再次出现运算符优先级错误、批量替换把文档字符串中的 acc_norm 改成了变量名。按用户要求，助手写打印部分并改了命名。全量评估 acc_norm 0.2955，与预期一致；发现验证集按来源排序导致准确率与速度在前后段不同。已提交。 | FineWeb-Edu 数据准备与分片。 |
| 2026-12-20 | 讲解分片的必要性、uint16 的范围、多分片续训需记录的信息、整片作验证集的理由（固定、无需额外记录、天然不重叠）。用户手算分片切分全对；推出缓冲区复用时为 `klmnj`，误以为列表存副本，讲解列表与 yield 传递的是对象引用、切片是 view，以及逐个保存时因生成器暂停而看不出错误。`iter_shards` 初版满的判断多减 1 导致死循环，修正后 300 组随机输入的拼接、长度与 dtype 检查全部通过。测试初版未检查分片个数与内容，补齐后 4 种改错被发现，漏掉 0 的改错使测试卡死；用户选择加 `pytest-timeout`，助手安装并配置 120 秒。用户决定测试函数名已说明用途时不写文档字符串。99 个测试与 ruff 通过，已提交 `90582a8`。 | FineWeb-Edu 数据准备脚本。 |
| 2026-12-21 | 讲解 `append` 与 `extend`、`num_threads` 只影响速度、`iter_batches` 返回生成器、`mkdir` 默认在目录已存在时报错、为何须手动 `break`、`meta.json` 的作用。`tokenize_documents` 初版逐篇调用且写成 `list.append`，第二版漏加结束符，由对照测试发现；讲解数组列表不能直接用 `==` 比较。`prepare_fineweb.py` 初版漏掉逐批循环、把 `num_shards` 当作分片大小传入、文件名编号未补零导致 10 号排在 2 号之前、计时起点放在循环内只测到保存时间，均已改正；按用户要求，助手优化了打印。试跑数据核对通过，101 个测试与 ruff 通过，已提交。 | 生成正式数据，实现多分片 loader。 |
| 2026-12-21 | 多分片 loader：用户手算换分片时忘记回到第 0 个（得到 0、6、100、100、100），讲解 `position` 为 0 即换分片、取余回到开头、为何要允许重复读取（步数与数据量互不限制，正式训练用不到）。`ShardedTokenLoader` 初版换分片后多取一次而丢掉每个分片的最后一个 batch，且只检查 `paths is None`；提取 `_load_shard` 后 `__init__` 仍接收其返回值 None 而报错，均已改正。测试中讲解 `tmp_path` 是目录、需拼接不同文件名，否则第二次保存覆盖第一次。助手统一测试名并补上 dtype 与 `match`。103 个测试与 ruff 通过，已提交。 | checkpoint 支持多分片续训。 |
| 2026-12-21 | checkpoint 支持多分片：讲解给对象设置不存在的属性不会报错、由 loader 负责自己的状态、恢复的先后顺序（用户回答正确）。`checkpoint.py` 初版保存与读取的键名不一致，由原有续训测试发现。续训测试初版第二个分片只有 12 个 token，中断处恰好回到起点，3 种改错都测不出；改用 19 个 token 后用户手算状态与起点全对，改错均被发现。104 个测试与 ruff 通过，已提交。 | 训练脚本支持分片数据与 124M 配置。 |
| 2026-12-21 | 训练脚本重构：讲解 `glob`、`**` 展开配置、`json.load` 与 `json.loads`、`eval_tokens` 为何属于配置。初版对路径而非数组做切片，`--max-steps` 默认值仍为 500 而会悄悄覆盖配置，124M 配置误为莎士比亚的副本，均已改正。验收时助手起初选错对照（`shakespeare-bf16` 早于 SDPA），改与重构前脚本对比，500 步逐位相同；讲解重构须逐位相同而不能只看损失接近。104 个测试与 ruff 通过，已提交。 | 训练中定期评估 HellaSwag 与生成样例。 |
| 2026-12-21 | HellaSwag 评估移入库函数：用户正确推出随机模型按总损失必选最短选项、acc 为 1/2，并指出 acc_norm 不能手算（补充：结果是确定的，只是 4 个平均损失相差极小）。函数初版在内部移动模型、`no_grad` 写了两次；测试初版漏掉恢复训练模式的断言，该改错测不出，补上后 4 种改错均被发现。讲解 `{**dict, key: value}` 复制并覆盖。105 个测试与 ruff 通过，已提交。 | 训练中定期评估 HellaSwag 与生成样例。 |
| 2026-12-21 | 训练中定期评估 HellaSwag：用户正确回答评估耗时计入下一步、续训不会重复记录。初版判断条件漏掉 `== 0`（会在非整倍数的每一步评估），且间隔为 0 时 `% 0` 报错；讲解 `and` 短路与括号的必要性。助手生成临时配置并确认最长题目不超过 `block_size`，两项验收通过。正式数据已生成。105 个测试与 ruff 通过，已提交。 | 训练中定期生成样例。 |
| 2026-12-22 | 生成样例：讲解固定种子独立 Generator 的两个作用、开头加结束符的含义、多行一起生成更快但具体 token 与循环生成不同。`generate_samples` 初版对列表调用 `.repeat`、输出多写一个下标、`decode` 传入二维列表，均已改正。用户列出阶段 5 剩余内容的问题已答复。助手修掉测试中的 ruff 问题并合并重复调用。108 个测试与 ruff 通过，已提交。 | 训练脚本定期生成样例，124M 试跑。 |
