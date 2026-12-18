# gpt

从零复现 GPT-2 124M，并以它为基线逐项演进到 nanochat 的结构。学习路线与进度见 [AGENTS.md](AGENTS.md)。

## 结果

| 实验 | 配置 | 数据 / token 数 | val loss | HellaSwag | 备注 |
| --- | --- | --- | --- | --- | --- |
| shakespeare-fp32 | 6 层、C=384、B=16、T=256，500 步 | TinyShakespeare / 205 万 | 5.20 | — | fp32 基线，commit `4e48ea9`，种子 0 |
| shakespeare-bf16 | 同上，bf16 autocast | TinyShakespeare / 205 万 | 5.22 | — | 4.97 万 tokens/s（fp32 约 2.7 万），commit `1f20300`；运行时仅测试文件有未提交修改 |
