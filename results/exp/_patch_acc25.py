# -*- coding: utf-8 -*-
"""Patch docs/90 (§25/§26 + 台账 87/88 + §24 指针) and README for the 12/17 22:20+ round."""
import io, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P90 = os.path.join(ROOT, "docs", "90_experiment_report.md")
PRM = os.path.join(ROOT, "README.md")

def rd(p):
    with io.open(p, encoding="utf-8") as f:
        return f.read()
def wr(p, s):
    with io.open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)

def rep1(s, old, new, tag):
    assert s.count(old) == 1, "anchor %s count=%d" % (tag, s.count(old))
    return s.replace(old, new)

s = rd(P90)

# --- §24.5 pointers ---
s = rep1(s,
    "- **QAT**：`hard=True` 的反传经 `floor`+`frexp` 产生 `inf` → 训练发散/NaN（台账行 17/33 已记），要可用需重写 STE；成本高、收益未知 → 本轮不做。",
    "- **QAT**：`hard=True` 的反传曾产生 `inf` → 训练发散/NaN（台账行 17/33 已记）；当时归因于 `floor`+`frexp`，**12/17 22:20 后补测更正**：根因是三处 STE 断梯度/梯度放大（`_RS.shift`、硬 softmax、SwiGLU），重写后 QAT-10k 仍为负结果 → 见 §25。",
    "qat-bullet")
s = rep1(s,
    "- **未测**：更长上下文（seq>128 需重做 KV/位置）、更大词表（emb 变 int8 后 ROM 承压）、权重 4-bit/混合精度（v16–v19 已证 int4 掉 0.8–1.8 bpb）、QAT-2（STE 重写）。",
    "- **未测（截至 22:10）**：更长上下文（seq>128 需重做 KV/位置）、更大词表（emb 变 int8 后 ROM 承压）。**12/17 22:20 后已补测**：QAT（STE 重写，§25）与 int4-per-row+QAT（§26）均负；容量/硬件可行性见 §26。",
    "untested-line")

# --- 台账 rows 87/88 ---
row86 = "| 86 | 精度：低 LR 续训 warm-start（22:00–22:04） | `exp_bpe_i8 --init v27 --steps 10000 --lr 5e-5` | val8 3.9903@5000（v27 3.8528）→ 更差；~5.1k 因僵尸进程 pid 19124 占显存 OOM 终止；判负不重跑 |\n"
assert s.count(row86) == 1, "row86 anchor"
rows = (
    "| 87 | QAT：根因 + STE 重写 + 10k 续训（22:20–23:08） | `_qat_diag.py`；`train.py` 三处 STE（`_RS.shift` y/d 梯度、硬 softmax STE、SwiGLU STE）；`--check-ref`；`_qat_base_eval.py`；`exp_bpe_i8.py --phase qat --init v27 --steps 10000 --lr 1e-4 --warmup 200 --val-every 500 --recal 250`；`eval_bpe_i8` | 前向与 ref_int 逐位一致（max|diff|=0）；旧 hard=True 反传：6 矩阵梯度=0、4 个 inf、emb/gamma NaN；修后 nonfinite=0。10k：best val8 4.0887@8000 / full 4.0855（v27 硬基线 4.1189/4.1154）；eval old **2.68625** [2.6684,2.7051] / 16.919%、new **2.58422** [2.5785,2.5901] / 19.315% → vs v27 old +0.0070（CI 重叠）、new **+0.0147（CI 不重叠）**、acc −0.18/−0.83 pt | ❌ 负结果；QAT 同格点无收益，生产维持 v27 | `results/exp/_qat_diag.py`、`bpe_i8_qat_train.log`、`eval_qat.log`、`bpe_i8_eval_qat.json`、`docs/90` §25 |\n"
    "| 88 | 容量：int4 per-row + QAT 探针（22:41–23:09） | `quantize.py` 核查（per-tensor 量化 + 逐行输出表）；`_qat_i4_probe.py`（`q_ste_rows` 每行 amax/7、emb/γ int8）；`_eval_i4.py` | 6k 步：val8 4.1142@6000 / full 4.1086；eval old **2.73691** [2.7188,2.7561] / 15.518%、new **2.63497** [2.6291,2.6408] / 18.12% → vs v27 **+0.0577/+0.0655 bpb**（CI 均不重叠）、acc −1.58/−2.02 pt；> L3F320 容量收益（−0.041/−0.064） | ❌ L3F320-int4 判负；**L3F176-int8 唯一可行正收益（≤−0.02 bpb，3–4 h RTL，未实施，§26.4）** | `results/exp/eval_i4.json`、`bpe_i4_qat_train.log`、`docs/90` §26 |\n"
)
s = s.replace(row86, row86 + rows)

# --- append §25/§26 ---
sec = u"""

## 25. QAT：STE 重写与 10k 续训（12/17 22:20–23:08）

### 25.1 授权与口径

- 用户 12/17 22:20 授权「容量/硬件改造或重写 STE 做 QAT，你来安排，今晚做实验」。本轮两条线：① 修 QAT（重写 STE）从 v27 权重续训；② 容量/硬件可行性（L3/FFN/emb→LUTRAM/int4 组合）。
- 判定口径同 §24：`eval_bpe_i8`（old_100k / new_1M 的 bpb+acc+bootstrap CI，n_boot=1000，hard=True 部署口径）；有确证收益才部署，否则记负结果。生产基线 v27：old 2.67926 / 17.101%、new 2.56951 / 20.143%。

### 25.2 根因诊断（`_qat_diag.py`，22:24–22:31）

- 诊断：加载 v27 ckpt `trained_bpe_i8_v27.npz`，CAL=`[80,388,96,61,3]`，`TessNet(hard=False/True)`，batch 取自 `train_tokens.npy`，loss=`T._normed_ce(lg,y,lscale)`。
- 旧 hard=True 反传：emb 25,433 个 nonfinite（NaN）；L0_wq/L0_wk/L0_gate/L1_wq/L1_wk/L1_gate 梯度 **=0**；L0_wv/L0_wo/L0_up/L0_down/L1_wv = **inf**；L1_wo=7.55e14、L1_up=1.31e10、L1_down=1.79e3；γ NaN/inf。hard=False 全部有限。
- **三处根因**（此前归因 floor+frexp 是误记；`norm_exact` 硬前向走 `.detach().cpu().numpy()`，frexp 无梯度经过）：
  1. `_RS.shift` 的 STE 梯度写成 1 而非 1/2^s：`h + (x - x.detach())` → 链乘 2^s 因子后爆炸到 inf/NaN；
  2. attention 硬 softmax 用 LUT 对分数无梯度 → wq/wk 梯度为 0；
  3. SwiGLU 硬查表对 g 无梯度 → gate 梯度为 0。
- 修法（`tools/tessera/train.py`，仅 hard 分支，前向位不变）：`_RS.shift`：`y = x / d; h = floor(y+0.5); h + (y - y.detach())`（梯度 1/d）；attn：`p = p_h + (p_s - p_s.detach())`，`p_s = sat8(128*exp(-d/EXP_STEP)/Σ)`；swiglu：`silu = silu_h + (gs - gs.detach())`，`gs = g*sigmoid(g)`。
- 验证：`python -X utf8 tools\\tessera\\train.py --check-ref --out tools\\tessera\\bpe\\trained_bpe_i8_v27.npz` → **逐位一致 = True，最大差 = 0，argmax 一致 = True**（log：`results/exp/_checkref.log`）；诊断重跑：hard=True nonfinite=0，hard/soft 梯度比 ~1–2（合理）。

### 25.3 QAT 10k 结果（22:37–23:08）

- 命令：`python -X utf8 -u tools\\tessera\\bpe\\exp_bpe_i8.py --phase qat --init tools\\tessera\\bpe\\trained_bpe_i8_v27.npz --out tools\\tessera\\bpe\\trained_bpe_i8_qat.npz --steps 10000 --lr 1e-4 --warmup 200 --val-every 500 --recal 250 --meta results\\exp\\bpe_i8_qat_train.meta.json`。全程 `SH_ADD extra=1`；学生 logits std=38,765.7（=硬基线）；教师 T=1.0、α=0.5；wall 2,461.4 s（4.1 it/s）。
- val8 曲线（loss）：4.1217@500 → 4.1166@1000 → 4.1130@1500 → 4.1516@2000 → 4.1244@2500 → 4.1053@3000 → 4.1218@3500 → 4.1010@4000 → 4.1206@4500 → 4.1474@5000 → 4.0925@5500 → 4.1105@6000 → 4.1116@6500 → 4.1381@7000 → 4.1632@7500 → **4.0887@8000**（best，acc 19.53%）→ 4.1268@8500 → 4.1251@9000 → 4.1102@9500 → 4.1148@10000；full-val 4.0855 / 19.56%。基线（同硬口径 `_qat_base_eval.py`）：v27 val8 4.1189 / 20.04%、full 4.1154 / 20.13%。
- 全量评测（`eval_bpe_i8.py --bpe-ckpt tools\\tessera\\bpe\\trained_bpe_i8_qat.npz --out results\\exp\\bpe_i8_eval_qat.json --bpe-seqs 128 --byte-seqs 128 --no-cross --no-sensitivity --skip-gen --n-boot 1000`；`σ_own` old 41,205.1 / new 41,160.3）：

| 权重 | old bpb (CI) / acc | new bpb (CI) / acc | 对 v27 |
|---|---|---|---|
| v27（生产） | 2.67926 [2.6606,2.6985] / 17.101% | 2.56951 [2.5639,2.5752] / 20.143% | — |
| QAT-i8 10k | 2.68625 [2.6684,2.7051] / 16.919% | 2.58422 [2.5785,2.5901] / 19.315% | old +0.0070（CI 略重叠，不显著）；new **+0.0147（CI 不重叠，显著更差）**；acc −0.18 / −0.83 pt |

- **结论：QAT 同格点从 v27 续训无收益**（val8 loss 略降 0.030，但全量评测量化后 bpb 与 acc 均更差）。STE 重写本身是正确的（前向逐位不变、梯度有限、可复用于任何 hard 训练），但该配方下 QAT 不是提精度杠杆。**判负，不部署。**

### 25.4 产物

`results/exp/_qat_diag.py`、`_qat_base_eval.py`、`_qat_i4_probe.py`、`_eval_i4.py`；`tools/tessera/bpe/trained_bpe_i8_qat.npz`（+meta）；`results/exp/bpe_i8_qat_train.log`、`eval_qat.log`、`bpe_i8_eval_qat.json`；`tools/tessera/train.py` STE 重写（含 `--check-ref`）。

## 26. 容量与硬件可行性：int4-per-row QAT 与 L3F176（12/17 22:20–23:20）

### 26.1 资源账（v28 实测）

- BRAM **116.5/140**：ROM 96 块（393,216 B = 6×16,384×32，权重+emb）+ 其余 20.5 块（amem 16、小表 ~4.5）；**空闲 23.5 块**。LUT 16,630（31.3%）、FF 6,210、DSP 66/220。
- 权重预算 393,216 B；参数 393,728（emb 65,536 int8 + 权重 327,680 int8 + γ 512）；词表 512（BPE）。

### 26.2 候选方案账（容量收益取 §20.2 的 fp32 探针值）

| 方案 | 参数 | 权重+emb ROM | ROM 块 | 总 BRAM | fp32 收益 (old/new) | 格点代价/实测 | 判定 |
|---|---|---|---|---|---|---|---|
| L2F320 int8（v28 现状） | 393,728 | 393,216 B | 96 | 116.5 | — | — | **生产** |
| L3F176 int8 | 391,936 | 391,168 B | 95.5 | ~118.5（+KV 2 块） | −0.011 / −0.024 | int8 同口径 | **唯一可行正收益**；RTL 需 layer 2-bit；估 3–4 h |
| L3F320 int8 | 557,824 | 557,056 B | 136 | ~157.5 | −0.041 / −0.064 | — | **装不下**（emb→LUTRAM 后 120+20.5≈140.5 + KV 1–2 块 ≈141.5–142.5 > 140） |
| L3F320 int4（per-row） | 557,824 | 312,064 B | 76.2 | ~98 | −0.041 / −0.064 | int4-per-row+QAT 实测 **+0.058 / +0.066** | 净收益 ≤0 → **判负** |
| F384 int8 | 442,880 | 442,368 B | 108 | ~128.5 | +0.0019 / −0.0085 | — | 装得下但收益 ≈0，不优先 |

### 26.3 int4 per-row + QAT 探针（22:41–23:09）

- **口径**：`quantize.py` 的 `quantize_tensor` 是 **per-tensor** 对称量化，而硬口径下逐行输出表 `(MUL,SH)` 会把每行幅度归一化，**per-row 权重尺度被输出表吸收、RTL 零额外代价**（旧 int4 v16–v18 即 per-row，余弦 0.9906–0.9999；v20 起改 int8）。故探针改为 `q_ste_rows`：`amax=p.detach().abs().amax(dim=1,keepdim=True)`、`t=p/(amax/7)`、`q=clamp(round(t),-8,7)`、`return q+(t-t.detach())`；emb/γ 仍 int8 per-tensor（`Q.W_QMAX=7` 只影响权重）。
- **配置**：`_qat_i4_probe.py --steps 6000 --lr 1e-4 --warmup 200 --out trained_bpe_i4_qat.npz`，从 v27 初始化；`SH_ADD extra=1`，学生 logits std=35,885.8；wall 1,682.8 s（3.6 it/s）。首版曾用 per-tensor int4（错口径）在 ~100 步停掉。
- **val8**：4.2586@500 → 4.1982@1000 → 4.2227@1500 → 4.1791@2000 → 4.2059@2500 → 4.1405@3000 → 4.1772@3500 → 4.1708@4000 → 4.1873@4500 → 4.1979@5000 → 4.1361@5500 → **4.1142@6000**（best，acc 17.92%）；full 4.1086 / 17.95%。接近 v27 硬基线 val8 4.1189，但**全量评测更差**：
- **评测**（`_eval_i4.py`，`results/exp/eval_i4.json`；int4 模型 hard 前向）：

| 权重 | old bpb (CI) / acc | new bpb (CI) / acc | 对 v27 |
|---|---|---|---|
| v27（生产 int8） | 2.67926 [2.6606,2.6985] / 17.101% | 2.56951 [2.5639,2.5752] / 20.143% | — |
| int4 per-row + QAT 6k | 2.73691 [2.7188,2.7561] / 15.518% | 2.63497 [2.6291,2.6408] / 18.12% | **+0.0577 / +0.0655 bpb**（CI 均不重叠）；acc −1.58 / −2.02 pt |

- **结论**：per-row int4 + 6k QAT 仍无法补回格点损失（+0.06 bpb），且与 L3F320 容量收益（−0.041/−0.064）抵消 → **L3F320-int4 净收益 ≤ 0，判负**。"QAT 能救 int4"在该步数/配方下不成立。

### 26.4 L3F176-int8：唯一正收益路线（未实施，供决定）

- **预算**：L3 × F176 = 层 108,544 × 3 + emb 65,536 + γ 768 = **391,936** 参数 → ROM 391,936 B（含 γ）≈ 95.7 块 ≤ 96 块现有 ROM；总 BRAM ≈ 96 + 20.5 + ~2（KV +1,024 词 → amem 扩容）≈ **118.5/140** ✓ 装得下。
- **预期**：fp32 探针 −0.011/−0.024 bpb（§20.2）→ 上线约 −0.01~−0.025 bpb（相对 ~0.4–1%），acc 持平或略升；无 int4 格点风险。
- **改动清单（估 3–4 h）**：训练/量化侧 `ref_int._build_layout` 泛化到 L 层（现硬编码 L0/L1）、`quantize.py` 的 `MAT_SH/SH_KEYS/T_*`、`export_mem.py` 6 数组重排、`exp_bpe_i8 --layers 3 --ffn 176`（30k 步 ≈30 min GPU）；RTL 侧 `sched.sv` layer 2-bit（已有 `layer` 位与逐层 mux，32 处引用）+ 尾层判定 `layer==2`、KV 基址 `layer*512`、`params.svh`/`tess_pkg.svh` 的 A_*/AN_*/SH_* 表、`gram` 6 行；10 个 tb 尺寸/golden；sim + 构建（10–15 min）+ 上板（40 min）。时序余量 WNS +3.039 有空间；tb_model 逐位兜底。
- **建议**：单独为此做性价比低（≤0.02 bpb / 3–4 h）；可与其他改动打包。不做则保持 v27 权重 + v28 结构。

### 26.5 结论

1. **QAT**：STE 三处修好、前向逐位一致，但 10k 续训无收益（new +0.0147 bpb、acc −0.83 pt）→ 负结果。
2. **容量线**：L3F320-int8 装不下；L3F320-int4 per-row+QAT 实测 +0.058/+0.066 → 判负；F384-int8 装得下但收益 ≈0；**L3F176-int8 是唯一可行正收益路线（≤−0.02 bpb，需 3–4 h RTL）**。
3. 生产维持 **v27 权重 + v28 结构**；无部署动作。
"""
s = s.rstrip("\n") + sec
wr(P90, s)

# --- README ---
r = rd(PRM)
r = rep1(r,
    "③ 精度：BPE-int8 只到\"局部通顺的碎片\"（v27 2.57 bpb）；结构主因（精确 RMSNorm）已落地，容量（L3/F384）与温度已排除（`docs/90` §20–§21） |",
    "③ 精度：BPE-int8 只到\"局部通顺的碎片\"（v27 2.57 bpb）；结构主因（精确 RMSNorm）已落地，容量（L3/F384）与温度已排除（`docs/90` §20–§21）；**12/17 22:20 后补测**：QAT 10k 与 int4-per-row+QAT 6k 均负（new bpb +0.0147 / +0.0655），L3F320-int4 净收益 ≤0 判负，唯一可行正收益为 L3F176-int8（≤−0.02 bpb，未实施；§25–§26） |",
    "readme-limitation")
r = rep1(r,
    "    **12/16 容量探针复核**（§20）：FFN=384 Δbpb +0.002/−0.009（加宽无效）；L=3 为 −0.041/−0.064 但 int8 装不下；L3F176（同参数深窄）−0.011/−0.024 需 RTL 层循环 → 暂不做。",
    "    **12/16 容量探针复核**（§20）：FFN=384 Δbpb +0.002/−0.009（加宽无效）；L=3 为 −0.041/−0.064 但 int8 装不下；L3F176（同参数深窄）−0.011/−0.024 需 RTL 层循环 → 暂不做。\n    **12/17 补测**（§25–§26）：QAT 10k（new 2.5842 vs 2.5695）与 int4-per-row+QAT 6k（2.6350 vs 2.5695）均负 → int4 格点代价 > L3F320 容量收益，L3F320-int4 判负；L3F176-int8 仍装得下（391,936 B），是唯一可行正收益路线（≤−0.02 bpb，估 3–4 h RTL，未实施）。",
    "readme-ffn")
r = rep1(r,
    "| **v26/v25/v24/v23/v22/v21/v20 历史** | 见 `docs/90` §12–§18；bit 存档 `results/bit_v2x/`（v16–v23 当时误删，v23 可由 `106a9cc` 重建） |",
    "| **精度第三轮：QAT 与 int4 容量探针（12/17 22:20–23:20）** | STE 三处重写（`train.py`）→ QAT 10k 负（old 2.68625/new 2.58422；v27 2.67926/2.56951）；int4-per-row+QAT 6k 负（2.73691/2.63497）→ L3F320-int4 净收益 ≤0 判负；容量账：L3F176-int8 唯一可行（≤−0.02 bpb，未实施）；生产维持 **v27 权重 + v28 结构**；`docs/90` §25–§26 |\n| **v26/v25/v24/v23/v22/v21/v20 历史** | 见 `docs/90` §12–§18；bit 存档 `results/bit_v2x/`（v16–v23 当时误删，v23 可由 `106a9cc` 重建） |",
    "readme-row")
wr(PRM, r)
print("OK docs/90 lines=", s.count("\n") + 1, "README patched")
