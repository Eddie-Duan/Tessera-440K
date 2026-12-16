# -*- coding: utf-8 -*-
"""12/16 16:35: 把 lscale 温度对照写入 docs/90 §20.6 / 台账行 68，
并把 §20.4 的归因改成「权重/温度/容量已排除，剩余=TesseraFP32 结构前向」。
用法: python results/exp/_patch_lscale_docs.py
"""
import io, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D90 = os.path.join(ROOT, "docs", "90_experiment_report.md")
D50 = os.path.join(ROOT, "docs", "50_technique.md")


def rd(p):
    return io.open(p, encoding="utf-8").read()


def wr(p, s):
    tmp = p + ".tmp"
    io.open(tmp, "w", encoding="utf-8", newline="\n").write(s)
    os.replace(tmp, p)


s = rd(D90)
n = 0

# --- 1. §20.3 last bullet: gap attribution summary ---
old = "- **差距的来源不是容量、不是温度**：同拓扑 fp32 学生 = 2.49694/2.33951；部署 int8 = 2.8165/2.7364；差 **0.32/0.40 bpb**。`lscale` 自动取 1.0（init 逐 token std≈0.2 → floor 1.0），收敛后 σ≈1.30 → 有效训练温度 T≈0.77，接近部署 int8 的 T≈1（误差 ±0.1 步内同 NLL）→ 不是温度尺度问题。"
new = "- **差距的来源不是容量、不是温度、不是权重格点**：同拓扑 fp32 学生 = 2.49694/2.33951；部署 int8 = 2.8165/2.7364；差 **0.32/0.40 bpb**。容量（本节前三条）、训练温度（§20.6：`lscale` 1.2/1.5 对照 Δ≤0.008）、per-tensor 权重 int8（§20.4 QW）都已排除。"
if old in s:
    s = s.replace(old, new); n += 1

# --- 2. §20.4 title + bullets ---
old_title = "### 20.4 QW 归因与结论"
new_title = "### 20.4 归因与结论（权重/温度/容量均已排除，剩余=TesseraFP32 结构）"
if old_title in s:
    s = s.replace(old_title, new_title); n += 1

old_b = """- **QW 归因（per-tensor int8 权重/emb STE，其余 fp32）**：QW 相对 control 仅 **+0.0007 / +0.0012 bpb**（2.49763/2.34071 vs 2.49694/2.33951）→ **权重 int8 格点不是那 0.32/0.40 差距的来源**。
- 因此差距来自 **int8 固定点实现的粗化结构**：BFP 逐向量 int8 激活（含每向量 7-bit 尺度）、`sat8` 分数钳位、`EXP_STEP=4` 查表 softmax、LUT SwiGLU、固定 SH 移位、per-row 重量化表（Q7 `mul`+`sh`）、以及 int8-STE 训练的整体匹配。其中最可疑的是 **激活 BFP 量化**（每 8 元素一个 2 的幂尺度，16 位 hidden 状态只有 8-bit 尾数）与 **pow2-RMSNorm**。
- 下一步（判读后可选）：分别开关 ① BFP 激活量化 ② pow2-norm ③ LUT softmax/SwiGLU 的 fp32 代理训练，逐项测 **bpb 贡献**（每次 ~6 min GPU，不改 RTL）→ 找出最大的单项再决定是否改量化/结构。这是**唯一可能拿回那 0.32/0.40** 的方向。"""
new_b = """- **QW 归因（per-tensor int8 权重/emb STE，其余 fp32）**：QW 相对 control 仅 **+0.0007 / +0.0012 bpb**（2.49763/2.34071 vs 2.49694/2.33951）→ **权重 int8 格点不是那 0.32/0.40 差距的来源**。
- **温度归因（§20.6）**：`--lscale` 1.2 → 2.49929/2.33818；1.5 → 2.50479/2.34654（Δ ≤0.008）→ **训练/评测温度也不是来源**（部署有效温度 T_eff=σ_own/lscale≈34721/31954≈1.09；代理 auto=1.0、σ_own≈1.30 → T_eff≈0.77；向 T≈1 移动后 bpb 不动）。
- 因此差距来自 **TesseraFP32 结构前向本身**——`hard=False`（部署训练）也全带这些结构，所以 §19 的 hard vs 非 hard 同分只说明「取整/LUT 查表」≈0，不排除结构：pow2-RMSNorm（指数取半、2× 粒度）、各处 `sat8` 钳位、`lin`/attn/AV/SwiGLU 的固定 SH 移位与 per-row `mul` 表、`EXP_STEP=4` 软注意力 + 分数钳位 d≤31（`SCORE_SH=9`）、int8-unit 量纲（logits std≈3.2e4）。代理是「exact RMSNorm(sqrt) + 精确 softmax（SD-PA, T=1/√HD）+ 无 sat8/无 SH 表 + 自然单位」。
- 下一步（未执行、可判读）：① 在代理里加 **pow2-norm 开关**（需在 int8-unit 量纲下实现，非一行）；② 或在 `TessNet`（`hard=False`）上做**单结构消融**（临时改 forward：pow2→exact RMSNorm / 关 sat8 / 关 EXP_STEP=4），各 15k 步 ≈ 11–12 min GPU，逐项量 bpb 贡献；③ 定位到主因后再评估是否改量化/结构（可能需改 RTL）。这是**唯一可能拿回 0.32/0.40** 的方向，但要先付 ~0.5 天定位。"""
if old_b in s:
    s = s.replace(old_b, new_b); n += 1

old_one = "- **给用户的一句话**：**数值精度已无空间（§19）；加宽 FFN 无效（+0.002/−0.009）；加层（L=3）有 −0.04/−0.06 但要 int4 抵掉；同参数深窄（L3F176）只有 −0.011/−0.024 且要动 RTL。同拓扑 fp32 学生与部署 int8 之间 0.32/0.40 bpb 的差距不是容量/温度，而是 int8 固定点结构的代价——QW 归因见上，下一步用单变量探针定位到具体部件（BFP 激活/pow2-norm/LUT）再决定改不改。**"
new_one = "- **给用户的一句话**：**数值精度已无空间（§19）；加宽 FFN 无效（+0.002/−0.009）；加层（L=3）有 −0.04/−0.06 但要 int4 抵掉；同参数深窄（L3F176）只有 −0.011/−0.024 且要动 RTL。同拓扑 fp32 学生与部署 int8 之间 0.32/0.40 bpb 的差距既不是容量、也不是温度、也不是权重格点，而是 TesseraFP32 固定点结构前向的代价——下一步用单变量消融定位到具体部件（pow2-norm / sat8 / 固定 SH 表 / EXP_STEP softmax）再决定改不改。**"
if old_one in s:
    s = s.replace(old_one, new_one); n += 1

# --- 3. add §20.6 after §20.5 code block (end of file) ---
sec206 = """

### 20.6 训练/评测温度对照（lscale 1.2 / 1.5，16:22–16:33）

| 配置 | lscale | old_100k bpb | new_1M bpb | Δ old / Δ new（vs control） |
|---|---|---|---|---|
| control（auto=1.0） | 1.0 | 2.49694 | 2.33951 | +0.0000 / +0.0000 |
| T12 | 1.2 | 2.49929 | 2.33818 | +0.0024 / −0.0013 |
| T15 | 1.5 | 2.50479 | 2.34654 | +0.0079 / +0.0070 |

- 设计动机：部署训练的有效温度 T_eff = σ_own/lscale ≈ 34,721/31,954 = 1.087（≈T=1）；代理 auto 取 lscale=1.0、收敛后 σ_own≈1.30 → T_eff≈0.77（更冷）。若温度是差距来源，T12/T15 应向 2.82/2.74 方向移动。
- 结果：三者在噪声内相同（Δ≤0.008）→ **温度/lscale 不解释 0.32/0.40 差距**。
- 复现：`python results/exp/_probe_capacity.py train --steps 15000 --configs T12:2:320 --lscale 1.2 --out results/exp/probe_lscale12.json`；T15 同理 `--lscale 1.5 --out results/exp/probe_lscale15.json`。
"""
if "### 20.6 训练/评测温度对照" not in s:
    s = s.rstrip("\n") + sec206
    n += 1

# --- 4. ledger row 68 after row 67 ---
anchor = "| 67 | 精度探针结论归档 + docs/50 §9 注记 + README §6 更新（12/16 16:20） | `_patch_probe_docs.py` | `docs/90` §20（设计/结果/判读/结论/复现）；`docs/50` §9 加精度方向注记；README §6 item 6/7/8 更新 | 已记录 | 本脚本 + 上述文件 |"
row68 = "\n| 68 | 精度温度对照：lscale 1.2/1.5（12/16 16:22–16:33） | `--lscale` 控制（其余同 control） | T12 2.49929/2.33818（Δ +0.0024/−0.0013）；T15 2.50479/2.34654（Δ +0.0079/+0.0070）→ **温度不是差距来源**（Δ≤0.008）；§20.4 归因收窄到 TesseraFP32 结构前向 | 判读用 | `results/exp/probe_lscale12.json`、`probe_lscale15.json`、`docs/90` §20.6 |"
if anchor in s and "| 68 | 精度温度对照" not in s:
    s = s.replace(anchor, anchor + row68); n += 1

wr(D90, s)

t = rd(D50)
old50 = "> **12/16 精度方向（不改 RTL 的探针，`docs/90` §20）**：容量探针——control 2.49694/2.33951；FFN=384 **+0.002/−0.009（加宽无效）**；L=3 **−0.041/−0.064**（+42% 参数，但 int8 装不下、int4 抵掉净≈0）；L3F176 同参数深窄 **−0.011/−0.024**（需 RTL 层循环，暂不做）。同拓扑 fp32 学生 vs 部署 int8 差 0.32/0.40 bpb，QW 归因见 §20.4 → **数值精度无空间（§19）、容量无收益（§20）；下一步是单变量定位 int8 固定点结构里各部件（BFP 激活/pow2-norm/LUT softmax/SwiGLU）的 bpb 贡献**。"
new50 = "> **12/16 精度方向（不改 RTL 的探针，`docs/90` §20）**：数值精度**无空间**（§19：int8 vs 同权重 fp32 前向 Δbpb −0.0024/−0.0027）；容量探针——control 2.49694/2.33951；FFN=384 **+0.002/−0.009（加宽无效）**；L=3 **−0.041/−0.064**（+42% 参数，但 int8 装不下、int4 抵掉净≈0）；L3F176 同参数深窄 **−0.011/−0.024**（需 RTL 层循环，暂不做）；温度对照 lscale 1.2/1.5 **Δ≤0.008（温度无影响）**；per-tensor 权重 int8 STE **+0.0007/+0.0012（权重格点无影响）**。同拓扑 fp32 学生 vs 部署 int8 差 **0.32/0.40 bpb** → 归因收窄到 **TesseraFP32 结构前向**（pow2-norm、sat8 钳位、固定 SH/per-row 表、EXP_STEP=4 softmax、int8-unit 量纲）；下一步是**单变量消融**定位到具体部件再决定改不改（§20.4）。"
if old50 in t:
    t = t.replace(old50, new50); n += 1
wr(D50, t)

print("patched", n, "hunks")
