# -*- coding: utf-8 -*-
"""Append docs/90 §19 (accuracy probe: int8 grid vs fp32 forward) + ledger row 64."""
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
p = REPO / "docs" / "90_experiment_report.md"
s = p.read_text(encoding="utf-8")

ROW = (
    "| 64 | 精度方向探测：部署 int8 格点 vs 同权重 fp32（12/16 15:35） | 新探针 `tools/tessera/bpe/_probe_fp32_gap.py`：同一 ckpt 分别 `hard=True`(部署硬口径) / `hard=False`(fp32 前向)，协议同 `eval_bpe.py`（seq128 全量窗口） "
    "| old_100k: int8 2.8165 vs fp32 2.8189 → Δbpb **−0.0024**；new_1M: int8 2.7364 vs fp32 2.7391 → **−0.0027** → **部署量化代价 ≈ 0**（训练即 int8-STE，硬格点与训练匹配；数值精度不是精度瓶颈） "
    "| 已记录（不改部署） | `results/exp/_probe_fp32_gap.{json,log}`、`docs/90` §19 |\n"
)

anchor = "| 63 | hw_measure.csv 并入 v26 安静口径"
if anchor not in s:
    raise SystemExit("anchor row 63 missing")
if "| 64 | 精度方向探测" not in s:
    # insert after the row-63 line
    i = s.index(anchor)
    j = s.index("\n", i) + 1
    s = s[:j] + ROW + s[j:]
    print("ledger row 64 inserted")

SEC = """

## 19. 精度方向探测（12/16 15:35）：部署 int8 格点的精度代价 ≈ 0

> 背景：用户问「有没有提升精度的方法」。当前生产是 BPE-int8（v21–v26 同一权重：`tools/tessera/bpe/trained_bpe_i8.npz`，0.39M 参数，bpb old_100k 2.8165 / new_1M 2.7364）。先回答最便宜的问题——**数值精度（int8 实现 vs fp32）值不值得再往上做**：同一 checkpoint 分别按部署硬口径（`hard=True`：int8 权重 + BFP int8 激活 + 硬移位/查表）与纯 fp32 前向（`hard=False`）在 eval_old_100k / eval_new_1m 上全量评测（协议同 `eval_bpe.py`，seq128，own-σ）。探针 `tools/tessera/bpe/_probe_fp32_gap.py`，结果 `results/exp/_probe_fp32_gap.{json,log}`（GPU ~10 s 复现）。

| 评测集 | int8 硬口径 acc / bpb | fp32 前向 acc / bpb | Δbpb (int8 − fp32) |
|---|---|---|---|
| old_100k (seq128) | 14.347% / 2.8165 | 14.303% / 2.8189 | **−0.0024** |
| new_1M (seq128) | 16.233% / 2.7364 | 16.208% / 2.7391 | **−0.0027** |

- **结论：部署 int8 格点的代价 ≈ 0**——bpb 差 −0.0024/−0.0027（噪声内 int8 还略优：训练即 int8-STE 前向，硬格点与训练匹配；fp32 前向反而略失配）。→ **「提高数值精度（int8→int16/fp32、更细 LUT/缩放/标定）」没有收益，不要在这条路花时间。**
- 已知的量化格点影响到此为止：int4→int8（byte 口径）曾实测 **+1.26~+1.31 pt**（old64 43.86→45.20、old128 42.78→44.25、new64 44.29→44.95、new128 43.26→44.03）；BPE 口径 int8 相对 int4 bpb −0.05/−0.06（§13）。到 int8 后已无量化损失。
- 剩下的精度空间只能来自 **模型能力**（容量/训练/数据）或评测口径，且都昂贵：
  - **容量边界**（§10/§15）：int8 ROM 393,728 B 已满（`w.mem` 3×32,768×32 字，96 RAMB36；BRAM 116.5/140 仅余 23.5 块）。FFN=448 int8 需 491,520 B（装不下）；FFN=384 int8 需 442,368 B → 要把 3×32,768 字分体改成 3×36,864 字（108 tiles，128.5/140 理论可行），但 **int4 下 FFN 宽度实测收益 ≈ 0**（§10：FFN=448 30k 与 v16 tie），不划算。**L=3 层 int4** 是唯一显著增容路（emb int8 65,536 + 3 层 int4 245,760 + γ 512 = 311,808 B ≤ 393,216 B），代价是恢复 int4 权重路径（v20 后 wmem 已改 int8 3×32b）+ 训练/导出/量化重做 + RTL 层循环，工作量大、收益未验证。
  - **训练侧（不改 RTL，最便宜的下注）**：当前 best@27500 已平台（val 4.18–4.25）；S0–S3 筛选显示配方差异 ≤±0.5 pt；BPE 学生 0.39M vs teacher 10.8M（teacher 自然温度 bpb≈1.70，口径不同仅示 headroom）。可试：更强 teacher / 更长训练 / 更多语料 —— 预期 **+0.02~+0.1 bpb 级**（§13 结论「30k 续训预期 ≲0.02 bpb」）。若要判读「加容量值不值」，先做**不改 RTL 的精度探针**（L=3 或 FFN=384 的 int8 学生训练 ~30–40 min GPU，只测 bpb，不部署），有实质提升再谈 RTL 改造。
  - **BPE 词表**：512 受 ROM 约束（1024 需 emb +65 KB，装不下）；已上线（§13）。
- 一句话给用户：**数值精度不用再追（已测≈0 代价）；提升生成质量只剩训练/容量两条重路，先跑不改 RTL 的精度探针判读收益，再决定是否动 RTL/重新上板。**
"""

if "## 19. 精度方向探测" not in s:
    s = s.rstrip() + "\n" + SEC
    print("section 19 appended")

p.write_text(s, encoding="utf-8", newline="\n")
print("docs/90 updated:", len(s), "chars")
