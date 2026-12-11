import torch


def dot_product_variance(d: int) -> tuple[float, float]:
    torch.manual_seed(0)
    q = torch.randn(100000, d, dtype=torch.float64)
    k = torch.randn(100000, d, dtype=torch.float64)
    scores = (q * k).sum(dim=1)
    var = torch.var(scores)
    scaled_var = (scores / d**0.5).var()
    return var.item(), scaled_var.item()


def softmax_saturation(d: int, scaled: bool) -> tuple[float, float]:
    torch.manual_seed(0)
    q = torch.randn(10000, d, dtype=torch.float64)
    k = torch.randn(10000, 16, d, dtype=torch.float64)
    # q.unsqueeze(1)：在第 1 维插入一个长度为 1 的维度，形状变成 (10000, 1, d)
    # * k：和 (10000, 16, d) 逐元素相乘，长度为 1 的那一维广播成 16，也就是同一个 query 分别乘以 16 个 key
    # .sum(dim=-1)：沿最后一维 d 求和，得到 (10000, 16)
    scores = (q.unsqueeze(1) * k).sum(dim=-1)
    scale = d**-0.5 if scaled else 1.0
    probs = torch.softmax(scores * scale, dim=-1)
    avg_max_probs = probs.max(dim=-1).values.mean()
    # 雅可比矩阵把所有"输出对输入"的偏导数排成一个 16 × 16 的矩阵 J[i, j] = ∂p[i] / ∂z[j]
    # 第 i 行第 j 列表示：第 j 个分数稍微变大一点，第 i 个概率会变化多少。
    # J[i, j] = p[i] × (1[i = j] − p[j]) = J[i, j] = p[i] × 1[i = j]  −  p[i] × p[j]
    # diag(p)：把向量 p 放在对角线上，其余位置都是 0 的方阵
    # p.unsqueeze(-1) * p.unsqueeze(-2)：形状 (10000, 16, 1) 乘以 (10000, 1, 16)
    # 广播成 (10000, 16, 16)，每个位置是 p[i] × p[j]。这就是 10000 个外积
    J = torch.diag_embed(probs) - probs.unsqueeze(-1) * probs.unsqueeze(-2)
    # Frobenius 范数：‖J‖ = √(所有元素的平方和), J 的范数直接反映了梯度能传过去多少
    avg_norm = torch.linalg.matrix_norm(J).mean()
    return avg_max_probs.item(), avg_norm.item()


def main():
    print("实验 1：点积的方差")
    print(f"{'d':>5} {'方差(缩放前)':>12} {'方差/d':>8} {'方差(缩放后)':>12}")
    for d in (16, 64, 256):
        var, scaled_var = dot_product_variance(d)
        print(f"{d:>5} {var:>16.2f} {var / d:>10.3f} {scaled_var:>16.3f}")

    d = 64
    avg_max_probs_not_scaled, avg_norm_not_scaled = softmax_saturation(d, scaled=False)
    avg_max_probs_scaled, avg_norm_scaled = softmax_saturation(d, scaled=True)
    print()
    print(f"实验 2：softmax 饱和（d = {d}，16 个 key）")
    print(f"{'指标':<14} {'缩放前':>8} {'缩放后':>8}")
    print(
        f"{'平均最大概率':<10} {avg_max_probs_not_scaled:>11.4f} {avg_max_probs_scaled:>11.4f}"
    )
    print(
        f"{'雅可比矩阵范数':<9} {avg_norm_not_scaled:>11.4f} {avg_norm_scaled:>11.4f}"
    )


if __name__ == "__main__":
    main()
