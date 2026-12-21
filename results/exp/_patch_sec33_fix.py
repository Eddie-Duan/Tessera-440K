# -*- coding: utf-8 -*-
"""修正 §33 的 int4 税口径：12/17 int4-per-row QAT 实测 +0.058/+0.066 bpb（不是 +0.022/+0.029）。
同步修 `_shapesC_summary.py` 的注释与 `shapesC_summary.txt`。"""
from pathlib import Path

DOC = Path("docs/90_experiment_report.md")
t = DOC.read_text(encoding="utf-8")

old = """- **口径与代价**：以上是 **fp32 代理**（无 int4 量化损失）。参考 12/18 int4 L4F104 实测：int4 相对 int8 同形代价 ≈ **+0.022 old / +0.029 new**（int4 L4F104 2.5050/2.3388 vs fp32 2.48292/2.30937）；若大形状 int4 代价同量级，**净收益估计 L4F312/L5F232/L6F176 ≈ −0.03~−0.04 old / −0.05~−0.06 new bpb**（仍需 int4 实训练证，下一轮）。"""
new = """- **口径与代价**：以上是 **fp32 代理**（无 int4 量化损失）。12/17 int4-per-row QAT 实测（6k 步、从 v27 init、L2F320 形）：old 2.73691 [2.7188,2.7561] / new 2.63497 [2.6291,2.6408] vs v27 int8 2.67926/2.56951 → **int4 税 ≈ +0.058 old / +0.066 new bpb**（CI 均不重叠；步数/形状不同，仅作量级参考）。按此量级，L4F312/L5F232/L6F176 的 **int4 净收益 ≈ old −0.055~−0.067 + 0.058 ≈ 0~−0.01、new −0.077~−0.087 + 0.066 ≈ −0.01~−0.02 bpb** → 净收益很小/不确定；**要判定必须 int4 实训练证**（3 候选 × 15–30k int4 训练 ≈ 1–2 h/个）。"""
assert old in t, "old1 missing"
t = t.replace(old, new, 1)

old2 = """- **int4 大形状方向性正**：L4F312 / L5F232 / L6F176 在 fp32 代理下 −0.055~−0.067 old / −0.077~−0.087 new，是当前最明确的精度上探方向；下一轮 → ① int4 重训验证（先 **L4F312**：容量最宽松、L=4 层循环可复用 v30 的层循环/KV 结构）② RTL int4 双 nibble 通路 + 表宽扩展 ③ 再 sim/构建/上板。若 int4 代价同 L4F104（+0.022/+0.029），净收益预计 −0.03~−0.04 old / −0.05~−0.06 new。"""
new2 = """- **int4 大形状：fp32 下明显正（−0.055~−0.067 old / −0.077~−0.087 new），但按既往 int4 税（≈+0.058/+0.066）估净收益仅 0~−0.02 bpb → 性价比低于 q15，优先级低**；若要做，先 int4 重训 **L4F312**（容量 388,608 B 最宽松、L=4 层循环可复用 v30 结构）验证，再谈 RTL int4 双 nibble 通路 + 表宽扩展 + sim/构建/上板。"""
assert old2 in t, "old2 missing"
t = t.replace(old2, new2, 1)

lines = t.split("\n")
for i, l in enumerate(lines):
    if l.startswith("| 101 |"):
        l2 = l.replace("（int4 代价约 +0.022/+0.029 → 净 ≈ −0.03~−0.04 old / −0.05~−0.06 new）",
                       "（按 12/17 int4 税 +0.058/+0.066 估：净收益 ≈ 0~−0.02 bpb，性价比存疑，需 int4 实训练证）")
        l2 = l2.replace("方向性正；**需 int4 实训练证**", "fp32 方向性正（−0.055~−0.067 / −0.077~−0.087）；**需 int4 实训练证**")
        lines[i] = l2
        break
t = "\n".join(lines)
DOC.write_text(t, encoding="utf-8", newline="\n")
print("docs fixed")

OLD_NOTE = "对照 L4F104 s10 fp32 代理：2.48292 / 2.30937（int4 L4F104 2.5050/2.3388，int4 代价 ≈ +0.022/+0.029）。"
NEW_NOTE = "对照 L4F104 s10 fp32 代理：2.48292 / 2.30937。int4 税参考 12/17 int4-per-row QAT（6k 步，L2F320）：+0.058 old / +0.066 new（步数/形状不同，仅量级）；按此估上述大形状 int4 净收益 ≈ 0~−0.02 bpb，需 int4 实训练证。"
for p in [Path("results/exp/_shapesC_summary.py"), Path("results/exp/shapesC_summary.txt")]:
    s = p.read_text(encoding="utf-8")
    if OLD_NOTE in s:
        s = s.replace(OLD_NOTE, NEW_NOTE)
        p.write_text(s, encoding="utf-8", newline="\n")
        print("fixed", p)
    else:
        print("note not found in", p)
