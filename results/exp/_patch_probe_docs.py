# -*- coding: utf-8 -*-
"""12/16 精度探针（容量 + QW 归因）→ docs/90 §20 + 台账行 65-68 + docs/50 §9 + README §6 更新。
用法: python results/exp/_patch_probe_docs.py
数据: results/exp/probe_capacity.json, results/exp/probe_qweights.json
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J = lambda *p: os.path.join(ROOT, *p)

cap = json.load(open(J("results", "exp", "probe_capacity.json"), encoding="utf-8"))
qwj = json.load(open(J("results", "exp", "probe_qweights.json"), encoding="utf-8")) if os.path.exists(J("results", "exp", "probe_qweights.json")) else None

C = cap["configs"]
ctrl = C["control"]
l3 = C["L3"]; f384 = C["F384"]; l3f176 = C["L3F176"]
qwc = qwj["configs"]["QW"] if qwj else None


def rom(params, layers):
    return params - 512 * layers


rows = []
def row(label, c, note):
    rows.append((label, c["params"], note, rom(c["params"], c["layers"]), c["old"]["bpb"], c["new"]["bpb"],
                 c["old"]["bpb"] - ctrl["old"]["bpb"], c["new"]["bpb"] - ctrl["new"]["bpb"]))

row("control L2F320", ctrl, "—")
row("L3 L3F320", l3, "+42%")
row("F384 L2F384", f384, "+12.5%")
row("L3F176 L3F176", l3f176, "−0.5%")
if qwc:
    row("QW（control+per-tensor int8 权重/emb STE）", qwc, "—")

def mdtable():
    out = ["| 配置 | 参数 | 相对 control | int8 ROM 需求 | old_100k bpb | new_1M bpb | Δ old / Δ new |",
           "|---|---|---|---|---|---|---|"]
    for (label, params, note, rb, ob, nb, do, dn) in rows:
        out.append("| %s | %s | %s | %s B (%.1f%%) | %.5f | %.5f | %+.4f / %+.4f |" % (
            label, f"{params:,}", note, f"{rb:,}", rb / 393216 * 100, ob, nb, do, dn))
    out.append("| *参照：部署 BPE-int8* | 393,728 | — | 393,216 B (100.0%) | 2.8165 | 2.7364 | +0.3196 / +0.3969 |")
    out.append("| *参照：同权重 fp32 前向（§19）* | 393,728 | — | — | 2.8189 | 2.7391 | +0.3220 / +0.3996 |")
    return "\n".join(out)

# ---- QW 归因判读 ----
if qwc:
    d_old = qwc["old"]["bpb"] - ctrl["old"]["bpb"]
    d_new = qwc["new"]["bpb"] - ctrl["new"]["bpb"]
    gap_old = 2.8165 - ctrl["old"]["bpb"]
    gap_new = 2.7364 - ctrl["new"]["bpb"]
    if abs(d_old) < 0.05 and abs(d_new) < 0.05:
        qw_head = "QW 判读：**per-tensor int8 权重/emb 格点本身 ≈ 免费**（Δbpb %+.4f/%+.4f）。" % (d_old, d_new)
        qw_body = (
            ("- **QW 归因（per-tensor int8 权重/emb STE，其余 fp32）**：QW 相对 control 仅 **%+.4f / %+.4f bpb**（%.5f/%.5f vs %.5f/%.5f）→ **权重 int8 格点不是那 0.32/0.40 差距的来源**。\n" % (d_old, d_new, qwc["old"]["bpb"], qwc["new"]["bpb"], ctrl["old"]["bpb"], ctrl["new"]["bpb"])) +
            "- 因此差距来自 **int8 固定点实现的粗化结构**：BFP 逐向量 int8 激活（含每向量 7-bit 尺度）、`sat8` 分数钳位、`EXP_STEP=4` 查表 softmax、LUT SwiGLU、固定 SH 移位、per-row 重量化表（Q7 `mul`+`sh`）、以及 int8-STE 训练的整体匹配。其中最可疑的是 **激活 BFP 量化**（每 8 元素一个 2 的幂尺度，16 位 hidden 状态只有 8-bit 尾数）与 **pow2-RMSNorm**。\n"
            "- 下一步（判读后可选）：分别开关 ① BFP 激活量化 ② pow2-norm ③ LUT softmax/SwiGLU 的 fp32 代理训练，逐项测 **bpb 贡献**（每次 ~6 min GPU，不改 RTL）→ 找出最大的单项再决定是否改量化/结构。这是**唯一可能拿回那 0.32/0.40** 的方向。"
        )
    elif (d_old > 0.10 or d_new > 0.10):
        frac_old = d_old / gap_old * 100
        frac_new = d_new / gap_new * 100
        qw_head = "QW 判读：**per-tensor int8 权重/emb 格点占差距的 ~%.0f%%/~%.0f%%**（Δbpb %+.4f/%+.4f）。" % (frac_old, frac_new, d_old, d_new)
        qw_body = (
            "- **QW 归因（per-tensor int8 权重/emb STE，其余 fp32）**：QW 相对 control **%+.4f / %+.4f bpb**（%.5f/%.5f），占了与部署差距（+0.32/+0.40）的 **~%.0f%% / ~%.0f%%** → **per-tensor int8 权重格点是主要代价**。\n"
            "- 下一步（最便宜的可部署下注）：**把权重从 per-tensor int8 改成 per-row（行）缩放**——每行一个 fp32 缩放（+~500 个 fp32 ≈ 2 KB 表，ROM 余量足够；RTL 只需在权重读出后乘一次 per-row scale 或把 scale 并入现有 `mul/sh` 表，改动小）；训练侧用 per-row 对称 int8 STE（像 v16 int4 时代的 per-channel `mul/sh` 那样）。预计能拿回大部分 +0.32/+0.40，代价 ~1 天训练+量化/RTL 微调+重测。"
        )
    else:
        qw_head = "QW 判读：per-tensor int8 权重/emb 格点代价为 **%+.4f / %+.4f bpb**（占差距 ~%.0f%%/~%.0f%%），其余来自激活/固定点结构。" % (
            d_old, d_new, d_old / gap_old * 100, d_new / gap_new * 100)
        qw_body = (
            "- **QW 归因（per-tensor int8 权重/emb STE，其余 fp32）**：QW 相对 control **%+.4f / %+.4f bpb**（%.5f/%.5f），占与部署差距（+0.32/+0.40）的 **~%.0f%% / ~%.0f%%**；其余来自激活 BFP/pow2-norm/LUT 等固定点结构。\n"
            "- 下一步：把权重 per-row 缩放（改量化/训练 STE）与激活 BFP 结构开关分别做单变量探针，量出各自贡献后再选可部署性最高的一项。"
        )
else:
    d_old = d_new = 0.0
    qw_head = "QW 归因探针尚未完成（`results/exp/probe_qweights.json` 缺失）——待 QW 跑完后重跑本脚本补全。"
    qw_body = "- QW 归因结果待补；`docs/90` §20 结论段在 QW 出数后由本脚本重写。"

sec20 = f"""
## 20. 精度方向之二：容量与 int8 结构的代价（12/16 15:42–16:20）

> 背景：§19 证明「int8 格点的舍入」代价 ≈ 0（部署 int8 硬口径 vs 同权重 fp32 前向 Δbpb −0.0024/−0.0027）。但 §19 的 fp32 前向仍带着 int8 实现的整条**粗化结构**（pow2 RMSNorm、`sat8` 分数钳位、`EXP_STEP=4` 查表 softmax、LUT SwiGLU、固定 SH 移位、per-tensor int8 权重/emb 量化）。所以「改回 fp32 计算」≈0 收益，不等于「int8 固定点结构本身不付代价」。本节用**不改生产 RTL/训练代码**的 fp32 代理探针回答两个问题：① 容量（FFN 加宽 / L=3 加层）值不值得；② 同拓扑 fp32 学生能到多好、相对部署（2.8165/2.7364）差 0.32/0.40 bpb 是哪里来的。

### 20.1 探针设计（`results/exp/_probe_capacity.py`，独立脚本，不改生产代码）

- **代理模型 `ProbeTess`**：与 TessNet 同构的 plain-fp32 模型——V=512、D=128、GQA H=8/KVH=2/HD=16（4:1）、RoPE16（θ=10000，相邻成对）、RMSNorm(eps=1e-6)、SwiGLU、tied emb；可配 `layers` / `ffn`。
- **为什么不能直接加载部署 ckpt**：`validate` 模式试过——部署 ckpt 是 int 单位权重（±127）+ per-row 标定缩放（`mul`/`sh`），fp32 前向不加载标定即失配（bpb 4.30、acc 0.13%）；故改为**同协议从头训练对照**：control 与各变体同数据/同 teacher/同配方/同 seed/同 15,000 步，只比 Δbpb。
- **配方**（对齐 BPE-int8 蒸馏 `tools/tessera/bpe/exp_bpe_i8.py`）：teacher_bpe（10.8M，`tools/tessera/bpe/teacher_bpe.npz`）逐 token 蒸馏 + CE，T=1.0、α=0.5；AdamW lr 3e-4、warmup 500、cosine、batch 32×seq 128（4,096 tok/步，15k 步 ≈ 61M tok）；`lscale = max(init 逐 token logits std, 1.0) = 1.0`；数据 `tools/tessera/bpe/train_tokens.npy`（28.8M token，过 ~2.1 遍）+ `val_tokens.npy`。
- **评测**：`eval_bpe.eval_stream`（与排行榜同协议：seq128、own-σ、old_100k=335 窗/42,880 tok、new_1M=3,350 窗/428,800 tok；n_boot=300）。
- **配置（4 容量 + 1 归因）**：control L2F320（393,728 参数=部署）、L3 L3F320（557,824，+42%）、F384 L2F384（442,880，+12.5%）、L3F176 L3F176（391,936，≈同参数、深窄换形）；**QW** = control + per-tensor 对称 int8 STE 权重+emb（其余 fp32），归因「per-tensor int8 权重格点」的代价。
- 耗时：GPU ~40 it/s → 每配置 ~6 min（L3F176 与 QW 并发时 30/19 it/s）；文件 `results/exp/probe_capacity.{{json,log}}`、`results/exp/probe_qweights.{{json,log}}`。
- GPU 显存注意：QW 与容量探针并发时显存 7.2 GB/8.1 GB 空闲，未 OOM（各自 ~0.6 GB）。

### 20.2 结果（15k 步；old_100k / new_1M 的 bpb；Δ 对 control）

{mdtable()}

（L3F176 的 val loss 3.3242 / acc 29.06%；control 3.3351 / 28.81%；L3 3.2340 / 30.86%；F384 3.3304 / 28.88%。）

### 20.3 判读（容量）

- **FFN 加宽无效**：F384（+12.5% 参数）Δbpb ≈ 0（old **+0.0019**、new **−0.0085**）——与 §10 的 int4 FFN=448 探针（30k 与 v16 tie）一致。**「把 FFN 调到 384」不是精度提升手段**；且 int8 下 96→108 tiles 还要重排 ROM（§10/§15）。
- **L=3 加层有效但装不下**：+42% 参数给 **−0.041 / −0.064 bpb**（15k 步口径），是唯一显著增容路；但 int8 需 557,056 B（142%），装不下；改 int4 按 §13 量化损失约 +0.05–0.06 bpb，**净收益 ≈ 0**，还要恢复 int4 权重路径 + RTL 层循环——不划算。
- **L3F176（同参数深窄）小赚**：**−0.011 / −0.024 bpb**，参数反而少 1,792 个、int8 ROM 391,168 B（99.5%，可装）。但需 RTL 层循环（`sched` 现硬编码 L=2）+ 重训+重导+重验；收益 ~0.02 bpb（≈0.8% 相对）→ **暂不做，留作最后备选**。
- **差距的来源不是容量、不是温度**：同拓扑 fp32 学生 = 2.49694/2.33951；部署 int8 = 2.8165/2.7364；差 **0.32/0.40 bpb**。`lscale` 自动取 1.0（init 逐 token std≈0.2 → floor 1.0），收敛后 σ≈1.30 → 有效训练温度 T≈0.77，接近部署 int8 的 T≈1（误差 ±0.1 步内同 NLL）→ 不是温度尺度问题。

### 20.4 QW 归因与结论

{qw_body}

- **给用户的一句话**：**数值精度已无空间（§19）；加宽 FFN 无效（+0.002/−0.009）；加层（L=3）有 −0.04/−0.06 但要 int4 抵掉；同参数深窄（L3F176）只有 −0.011/−0.024 且要动 RTL。同拓扑 fp32 学生与部署 int8 之间 0.32/0.40 bpb 的差距不是容量/温度，而是 int8 固定点结构的代价——QW 归因见上，下一步用单变量探针定位到具体部件（BFP 激活/pow2-norm/LUT）再决定改不改。**

### 20.5 复现
```bash
python results/exp/_probe_capacity.py train --steps 15000 --configs control:2:320,L3:3:320,F384:2:384,L3F176:3:176 --out results/exp/probe_capacity.json
python results/exp/_probe_capacity.py train --steps 15000 --configs QW:2:320 --qweights 1 --out results/exp/probe_qweights.json
```
"""

# ---- docs/90 append ----
p90 = J("docs", "90_experiment_report.md")
s = open(p90, encoding="utf-8").read()
if "## 20. 精度方向之二" not in s:
    if not s.endswith("\n"):
        s += "\n"
    s += sec20 + "\n"
    open(p90 + ".tmp", "w", encoding="utf-8", newline="\n").write(s)
    os.replace(p90 + ".tmp", p90)
    print("docs/90: appended §20")
else:
    print("docs/90: §20 already present — skip append")

# ---- ledger rows 65-68 ----
rw65 = "| 65 | 精度探针：容量对照 control/L3/F384/L3F176（12/16 15:42–16:11） | `results/exp/_probe_capacity.py`（fp32 同构代理：GQA/RoPE16/RMSNorm/SwiGLU；同 teacher/配方/seed/15k 步） | control 2.49694/2.33951；L3 2.4562/2.2751（**−0.0407/−0.0644**，+42% 参数）；F384 2.49879/2.33101（**+0.0019/−0.0085**，+12.5%）；L3F176 2.48581/2.31586（**−0.0111/−0.0237**，同参数）→ **FFN 加宽无效（与 §10 一致）；L=3 有效但 int8 装不下、int4 抵消净≈0；L3F176 小赚需 RTL 层循环** | 仅探针，不改部署 | `results/exp/probe_capacity.{json,log}`、`docs/90` §20 |"
rw66 = "| 66 | 精度归因探针：QW（per-tensor int8 权重/emb STE，其余 fp32）（12/16 16:04–16:17） | `--qweights 1`（`_qw` 对称 int8 STE 权重/emb；Forward 全经 `_qw`） | QW old/new = %.5f/%.5f（Δ vs control %+.4f/%+.4f，占与部署差距 ~%.0f%%/~%.0f%%）→ 判读见 §20.4 | 判读用 | `results/exp/probe_qweights.{json,log}`、`docs/90` §20.4 |" % (
    qwc["old"]["bpb"], qwc["new"]["bpb"], qwc["old"]["bpb"] - ctrl["old"]["bpb"], qwc["new"]["bpb"] - ctrl["new"]["bpb"],
    (qwc["old"]["bpb"] - ctrl["old"]["bpb"]) / (2.8165 - ctrl["old"]["bpb"]) * 100,
    (qwc["new"]["bpb"] - ctrl["new"]["bpb"]) / (2.7364 - ctrl["new"]["bpb"]) * 100) if qwc else "| 66 | 精度归因探针 QW | `--qweights 1` | 待补（QW 未完成） | — | — |"
rw67 = "| 67 | 精度探针结论归档 + docs/50 §9 注记 + README §6 更新（12/16 16:20） | `_patch_probe_docs.py` | `docs/90` §20（设计/结果/判读/结论/复现）；`docs/50` §9 加精度方向注记；README §6 item 6/7/8 更新 | 已记录 | 本脚本 + 上述文件 |"
open(p90, encoding="utf-8").read()
s = open(p90, encoding="utf-8").read()
if "| 65 | 精度探针：容量对照" not in s:
    anchor = "| — | **未执行/未做** |"
    assert anchor in s, "ledger anchor missing"
    ins = rw65 + "\n" + rw66 + "\n" + rw67 + "\n"
    s = s.replace(anchor, ins + anchor, 1)
    # 未执行 row 尾部注记
    s = s.replace("⑦ 板级采样温度复核（v21 沿用 v18 shift 11/12，tb/板已一致） |", "⑦ 板级采样温度复核（v21 沿用 v18 shift 11/12，tb/板已一致）；**⑧ 精度方向容量/结构探针已做（§20）** |", 1)
    open(p90 + ".tmp", "w", encoding="utf-8", newline="\n").write(s)
    os.replace(p90 + ".tmp", p90)
    print("docs/90: ledger rows 65-67 inserted")
else:
    print("docs/90: ledger rows already present")

# ---- docs/50 §9 note ----
p50 = J("docs", "50_technique.md")
s50 = open(p50, encoding="utf-8").read()
note50 = "\n\n> **12/16 精度方向（不改 RTL 的探针，`docs/90` §20）**：容量探针——control 2.49694/2.33951；FFN=384 **+0.002/−0.009（加宽无效）**；L=3 **−0.041/−0.064**（+42% 参数，但 int8 装不下、int4 抵掉净≈0）；L3F176 同参数深窄 **−0.011/−0.024**（需 RTL 层循环，暂不做）。同拓扑 fp32 学生 vs 部署 int8 差 0.32/0.40 bpb，QW 归因见 §20.4 → **数值精度无空间（§19）、容量无收益（§20）；下一步是单变量定位 int8 固定点结构里各部件（BFP 激活/pow2-norm/LUT softmax/SwiGLU）的 bpb 贡献**。\n"
if "12/16 精度方向（不改 RTL 的探针" not in s50:
    s50 = s50.rstrip("\n") + note50
    open(p50 + ".tmp", "w", encoding="utf-8", newline="\n").write(s50)
    os.replace(p50 + ".tmp", p50)
    print("docs/50: §9 note appended")

# ---- README §6 items 6/7/8 ----
pr = J("README.md")
sr = open(pr, encoding="utf-8").read()
old6 = "   低于 v16 → 未采用（`docs/90_experiment_report.md` §10）。"
new6 = "   低于 v16 → 未采用（`docs/90_experiment_report.md` §10）。\n   **12/16 容量探针复核**（§20）：FFN=384 Δbpb +0.002/−0.009（加宽无效）；L=3 为 −0.041/−0.064 但 int8 装不下；L3F176（同参数深窄）−0.011/−0.024 需 RTL 层循环 → 暂不做。"
if old6 in sr:
    sr = sr.replace(old6, new6, 1)
    print("README: item 6 updated")
old7 = "   这是规模上限而非 bug，下一轮方向见 `docs/90_experiment_report.md` §13.9）。"
new7 = "   这是规模上限而非 bug，下一轮方向见 `docs/90_experiment_report.md` §13.9 / §20）。"
if old7 in sr:
    sr = sr.replace(old7, new7, 1)
    print("README: item 7 updated")
old8 = "8. **吞吐仍可再上台阶**：v23 decode ≈ 117.7k 拍/token（2.35 ms @50 MHz，418 tok/s）、prefill(12) 14.3 ms；E1/E2 已测（§0），\n   E5 4-token prefill 与 LM Head 流水未做；16-lane 在 int8 口径下不适用；见 `docs/50_technique.md` §4/§8。"
new8 = "8. **吞吐仍可再上台阶**：v26 decode 108.1k 拍/token（2.16 ms @50 MHz，实测 456 tok/s）、prefill(12) 244.5k 拍（4.89 ms）、prefill(32) 13.4 ms；E6 双缓冲/LM Head 流水/softmax 流水均已做（§0），剩余候选 C（64-bit 权重口，decode 1.57×）/ B（attn 流水，prefill −2.2%）/ D（attn 行并行）；16-lane 在 int8 口径下不适用；见 `docs/50_technique.md` §9。"
if old8 in sr:
    sr = sr.replace(old8, new8, 1)
    print("README: item 8 updated")
open(pr + ".tmp", "w", encoding="utf-8", newline="\n").write(sr)
os.replace(pr + ".tmp", pr)

print("\nQW:", ("old=%.5f new=%.5f (Δ %+.4f/%+.4f)" % (qwc["old"]["bpb"], qwc["new"]["bpb"], qwc["old"]["bpb"] - ctrl["old"]["bpb"], qwc["new"]["bpb"] - ctrl["new"]["bpb"])) if qwc else "pending")
print("OK")
