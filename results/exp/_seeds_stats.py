"""calib_long vs norm_exact 种子复现统计（n=6 配对：s20261210..20261215）。
读 eval_abl_*.json（s10）/ eval_seed_*.json（s11–15），输出配对表 + 单侧配对 t（主终点 new_1m bpb）。
预注册判定：mean Δnew ≤ −0.02 且 t ≤ −2.015（df=5）→ 判真实收益。
用法: python results/exp/_seeds_stats.py
"""
import json
import math
from pathlib import Path

EXP = Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\results\exp")
SEEDS = [20261210, 20261211, 20261212, 20261213, 20261214, 20261215]


def load(tag, seed):
    p = EXP / (f"eval_abl_{tag}.json" if seed == 20261210 else f"eval_seed_{tag}_s{seed}.json")
    d = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for k in ("old", "new"):
        b = d["evals"][k]["bpe"]["128"]
        out[k] = (b["own"]["bpb_cal"], b["own"]["bpb_cal_ci"], b["acc"], b["acc_ci_pct"])
    return out


def t_cdf(t, df):
    """单侧 p = P(T_df >= t)：数值积分 t 密度。"""
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))

    def pdf(x):
        return c * (1 + x * x / df) ** (-(df + 1) / 2)

    # 从 t 到 200 的 Simpson 积分（步长 0.002）
    n = 100000
    a, b = t, 200.0
    if b <= a:
        return 0.0
    h = (b - a) / n
    s = pdf(a) + pdf(b)
    for i in range(1, n):
        s += (4 if i % 2 else 2) * pdf(a + i * h)
    return s * h / 3


def stats(diffs):
    n = len(diffs)
    m = sum(diffs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1)) if n > 1 else 0.0
    t = m / (sd / math.sqrt(n)) if sd > 0 else float("inf")
    # 单侧下尾 p = P(T_df <= t) = 1 - P(T_df >= t)
    return m, sd, t, 1.0 - t_cdf(t, n - 1) if n > 1 else float("nan")


rows = []
for s in SEEDS:
    try:
        ne = load("norm_exact", s)
        cl = load("calib_long", s)
    except FileNotFoundError:
        print(f"(missing eval for seed {s})")
        continue
    rows.append((s, ne, cl))

print("| seed | norm_exact old | norm_exact new | calib_long old | calib_long new | Δold | Δnew |")
print("|---|---|---|---|---|---|---|")
for s, ne, cl in rows:
    do = cl["old"][0] - ne["old"][0]
    dn = cl["new"][0] - ne["new"][0]
    print(f"| {s} | {ne['old'][0]:.5f} | {ne['new'][0]:.5f} | {cl['old'][0]:.5f} | {cl['new'][0]:.5f} | {do:+.4f} | {dn:+.4f} |")
print()
for k in ("old", "new"):
    diffs = [cl[k][0] - ne[k][0] for _, ne, cl in rows]
    m, sd, t, p = stats(diffs)
    print(f"[{k}] diffs = {[round(x,4) for x in diffs]}")
    print(f"[{k}] mean={m:+.5f}  sd={sd:.5f}  t={t:.3f}  one-sided p={p:.4f}  n={len(diffs)}")
for k in ("old", "new"):
    a = [ne[k][2] for _, ne, _ in rows]
    b = [cl[k][2] for _, _, cl in rows]
    print(f"[acc {k}] norm_exact mean={sum(a)/len(a):.3f}  calib_long mean={sum(b)/len(b):.3f}")
print("verdict: meanΔnew <= -0.02 and t <= -2.015 ->", end=" ")
diffs = [cl["new"][0] - ne["new"][0] for _, ne, cl in rows]
m, sd, t, p = stats(diffs)
print(bool(m <= -0.02 and t <= -2.015), f"(mean={m:+.4f}, t={t:.3f}, p={p:.4f})")
