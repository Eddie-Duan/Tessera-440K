"""回填 docs/90 §27（12/18 12:10）：calib_long 正收益 + CI 口径 + 台账行 89/90。幂等。"""
import io
import pathlib

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
p = REPO / "docs" / "90_experiment_report.md"
text = io.open(p, encoding="utf-8").read()

SEC = """## 27. 定点税归因实验（12/18 08:00–12:15，P0；用户授权"可改架构"）

### 27.1 问题：剩余精度差距在哪
- 生产 v27（BPE-int8，部署 hard 口径，`eval_bpe_i8`）：old_100k / new_1m **2.6793 / 2.5695 bpb**（acc 17.10 / 20.14%）。
- 同权重 fp32 前向（§19）：2.6754 / 2.5654 → int8 **权重格点**代价仅 −0.0024 / −0.0027 bpb。
- fp32 代理 `ProbeTess`（同配方 15k 步，§20）control：**2.49694 / 2.33951**。→ 相对部署 v27 的 Tessera 结构定点税 ≈ +0.18 / +0.23 bpb（相对 old 软基线 2.8196 / 2.7397 则 0.32 / 0.40）。
- 已定位并拿回的一项：Pow2-RMSNorm → 精确 RMSNorm（v27，§21/§22）：**−0.107 / −0.130**。其余结构项本轮逐项归因。

### 27.2 结构清单与消融设计（soft 与部署口径共有的"税源"）
| # | 结构 | 部署语义 | 假设（税从哪来） | 消融/修复 | 状态 |
|---|------|----------|------------------|-----------|------|
| 1 | 逐行输出增益表（MUL Q7∈[64,127] + SH，gain≈127/rowmax_标定；5-token 标定）+ sat8 | `lin`: y=sat8(rs((A·Wᵀ)·MUL, 7+SH)) | 5-token 标定的 rowmax 远小于 128-token batch/val 的 rowmax → 训练期就大量饱和（down_L0 79%、norm 输出 37%），训练与部署不一致 | `calib_long`（128-token 标定重训）、`calib_closure`（表↔rowmax 闭合重训） | ✅ 已测：**calib_long 大正**；closure 负（27.4c） |
| 2 | sat8 饱和区梯度=0 | soft：裸 clamp | 饱和单元无梯度 → 死单元；STE 让饱和区梯度=1（前向不变、零 RTL） | `sat_ste` | ❌ 已测：训练崩（27.4c） |
| 3 | 后验改标定（不重训） | — | 换表=换函数，权重已按旧表训练，不能部署端修 | `_recal_long_v27.py` | ❌ 已证伪（27.4a） |
| 4 | 注意力结构：score sat8±127 / d≤31 clamp / EXP_STEP=4 粗 exp / AV 全局 shift | `attn` | 旧消融（旧 base，§21）：exp2、nat、score_wide 均更差（+0.022~+0.065）、sat_off 大差 → 未在 norm_exact 基线重测 | 待定 | 候选（旧证据已负） |
| 5 | RoPE Q15 / SwiGLU SILU_SH / 残差 SH_ADD / 权重 per-tensor int8 STE | rope/swiglu/residual/q_ste | 单项幅度未知 | 待定 | 候选 |
| 6 | 形状（同参数预算的深窄形） | — | 容量内是否有比 L2F320 更优形 | 形状扫描 `_probe_capacity.py` | 进行中（L3F160/L3F176 小幅正） |

### 27.3 统一口径与环境约束
- 训练消融：`results/exp/_ablate_struct.py --variant X --steps 15000`；同配方（seq 128、batch 32、lr 3e-4、warmup 500、T=1.0、α=0.5、seed 20261210、pinned calib `[80,388,96,61,3]`）。
- **评测口径统一用 `eval_bpe_i8`**（hard=True 整数精确 RMSNorm、per-row 表 plain 标定、bpe seq128、自举 2000 次）：对照（`abl_norm_exact.npz`，12/16 15k，12/18 重评）**2.72183 [2.7029,2.7401] / 16.593%；2.62566 [2.6199,2.6315] / 18.963%**；v27（30k，参照）= 2.67926 [2.6606,2.6985] / 17.101%；2.56951 [2.5639,2.5752] / 20.143%。
  - 注：`_ablate_struct.eval_hard` 数字与 `eval_bpe_i8` 不完全可比——12/16 那次进程中 `T.TessNet.norm=_norm_exact`（float 版）在 eval 时仍生效（hard 路径也走 float）→ norm_exact 的 2.7096 偏乐观；closure 变体在进程内沿用闭合表 → 2.7529/2.7032。**以 `eval_bpe_i8` 表（`results/exp/eval_abl_*.json`）为准**。
- 形状扫描：`_probe_capacity.py train --configs ...`（fp32 代理，15k；结果 `results/exp/probe_shapes.json` / `probe_shapes2.json`）。
- 环境：15.7 GB RAM + 8 GB GPU（RTX 5070 Laptop）。12/17 遗留 3 个不可杀 zombie python（PID 11660/19124/22972，各 3.9/3.9/3.5 GB commit）→ **同时只能 2 个训练进程**：第 3 个 OOM（sat_ste 前 3 次启动失败；形状扫描在 L3F160 eval 处 WinError 1450 崩）。

### 27.4 结果

#### (a) 后验长标定（不重训）→ 不可行
`_recal_long_v27.py`：v27 权重不变，重算 SH/表后直接评估（val 8×128 与 full-val）：

| 标定表 | val8 loss / acc | full-val loss / acc |
|---|---|---|
| baseline（部署 5-token 表） | 4.1189 / 20.04% | 4.1154 / 20.13% |
| long-train128（128 token，8 轮闭合，SH_ADD extra=2） | 4.8418 / 7.30% | 4.8374 / 7.29% |
| long-val128（128 token，同 SH） | 4.7126 / 8.90% | 4.7066 / 8.92% |

→ 增益/表已"烘进"权重（STE 训练），换表 = 换函数 → 只能训练期改。

#### (b) 饱和归因（`_stats_v27b.py` / `_calib_closure.py`，v27 权重）
- 部署 v27 饱和率：norm 输出 xn1 27–35%、xn2 35.6%、xn_final 37.3%；**down_L0 79.5%**（pre 均值 565、max 50,804）；gate_L1/up_L1 ~20–23%；q/k_L0 ~18–20%；attn d31 clamp 87–91%；残差 res_f_L0 8.0%；logits 0.00%。
- 标定闭合检查（gain×rowmax 应 ≈127）：5-token 标定下 down_L0 p50 160–877（>127 即过标定）；128-token val 下 down_L0 p50 **2648**、max 50,804 → **5-token 标定的 rowmax 远小于长序列 → 增益表严重过标定 + 饱和**。饱和随 Tn 变化不大（Tn=5 → down_L0 60%，Tn=128 → 79%）。
- → 训练期改标定为唯一路径；`calib_long` 用 128-token 重标定。

#### (c) 形状扫描（fp32 代理，15k 步；Δ vs control）
| shape | params | old_100k / new_1m bpb | Δ old / new | 备注 |
|---|---|---|---|---|
| control L2F320 | 393,728 | 2.49694 / 2.33951 | — | §20 |
| L3F128 | 336,640 | 2.49927 / 2.33611 | +0.0023 / −0.0034 | 少 14% 参数不掉点 |
| L3F160 | 373,504 | 2.48918 / 2.32646 | −0.0078 / −0.0131 | CI [2.4727,2.5079] / [2.3214,2.3317]；val best 3.333 |
| L3F176 | 391,936 | 2.48581 / 2.31586 | −0.0111 / −0.0237 | §20；目前唯一正收益形 |
| L4F64 / L4F96 / L4F104 / L5F64 / L6F32 | — | sweep2 进行中（L4F96 中途 val 3.3256 略好） | — | 12:5x 完 |

#### (d) 训练消融（15k，`eval_bpe_i8` 口径，hard=True 整数语义）
| ckpt | 标定 | old_100k bpb [CI] / acc | new_1m bpb [CI] / acc | Δ vs 对照(15k) | 判 |
|---|---|---|---|---|---|
| 对照 norm_exact（12/16 ckpt） | 5-token | 2.72183 [2.7029,2.7401] / 16.593% | 2.62566 [2.6199,2.6315] / 18.963% | — | 基线 |
| calib_closure | 5-token + 表闭合 | 2.82491 [2.8055,2.8436] / 12.843% | 2.71538 [2.7093,2.7215] / 15.583% | +0.103 / +0.090 | ❌ 有害 |
| calib_long_closure | 128-token + 表闭合 | 2.70751 [2.6881,2.7263] / 16.346% | 2.60218 [2.5964,2.6080] / 18.923% | −0.014 / −0.024 | 弱 |
| **calib_long** | 128-token，不闭合 | **2.67497** [2.6560,2.6931] / 17.106% | **2.54738** [2.5416,2.5531] / 21.003% | **−0.047 / −0.078** | ✅ CI 不重叠 |
| 参照 v27（30k） | 5-token | 2.67926 [2.6606,2.6985] / 17.101% | 2.56951 [2.5639,2.5752] / 20.143% | −0.043 / −0.056 | 生产 |
| sat_ste | 5-token | 崩（见下） | | | ❌ |

- **`calib_long`（只把标定序列 5-token → 128-token，不闭合）**：15k 即达 old 2.675 / new 2.547——old ≈ v27-30k（CI 重叠）、**new 优于 v27-30k（2.570，CI 不重叠，−0.022）**；相对对照 15k −0.047/−0.078（CI 不重叠）。✅
- `calib_closure`（5-token+闭合）：train val 3.9781/19.26%；eval hard 2.82491/2.71538（+0.10）；`calib_long_closure`（128-token+闭合）：2.70751/2.60218（−0.014/−0.024）→ **闭合本身有害**（闭合把 rowmax 推大 → gain 过小/粗量化）→ 长标定收益全部来自"用 128-token 去标定"，不来自闭合。
- `sat_ste`：第 4 次启动后 1900 步崩——train loss 3.67→4.10→4.29（对照 2.51→2.22→2.51）、val@1500 6.8185/0.70%（对照 4.42/12.10%）、SH_ADD extra 2→3 → 饱和区放宽梯度使权重/幅值 runaway → 杀进程判负。

### 27.5 结论与下一步
- **可拿回的最大一项 = 标定数据（128-token）；零 RTL，只换权重与表**：相对 15k 对照 −0.047/−0.078 bpb；15k 版 new 已显著优于 v27。
- **30k 长标定 v29 候选训练中**（12:09 起，~50 min）：若保持优势 → 替换生产权重（RTL/bit 不变，只需 export/标定时 pin 128-token 序列）。
- 结构项：norm_exact 已在 v27 拿回（−0.107/−0.130）；attn 旧证据为负；sat_ste 负；深窄形（L3F160/L3F176）在 fp32 代理只有 −0.008~−0.024 小收益，需 RTL layer 循环（3–4 h），优先级低于零成本标定收益。
- 若继续：v29 上板验证（精度 + 拍数不变）；P1 = L3F176-int8 RTL 或 4-token prefill。
"""

text = text.split("\n## 27. 定点税归因实验")[0] + "\n" + SEC

# --- ledger rows ---
old89 = None
for line in text.splitlines():
    if line.startswith("| 89 | 定点税归因"):
        old89 = line
        break
assert old89 is not None, "row 89 not found"
new89 = ("| 89 | 定点税归因：口径/清单 + 后验标定（12/18 08:00–11:10） | 读 `train.py` soft 口径、`quantize.calibrate`、`_ablate_struct.py`、docs/90 §19–§21；`_recal_long_v27.py`；`_stats_v27b.py`；`_calib_closure.py` | 后验重标定**崩**（4.1189/20.04% → 4.8418/7.30%）；饱和归因：norm 输出 37%、down_L0 79%、attn d31 clamp 87–91%；表闭合实测 rowmax 远超标定（down_L0 标定 p50 160–877 vs 长序列 2648）；L3F128 ≈ control（2.49927/2.33611）；L3F160 −0.0078/−0.0131 | 完成（训练期改 → 行 90） | `results/exp/recal_long.log`、`_calib_closure.py`、`_stats_v27b.py`、`docs/90` §27 |")
row90 = ("| 90 | 定点税归因：训练期标定/STE 消融（12/18 10:44–12:10） | `_ablate_struct.py` 新变体（calib_closure/calib_long_closure/calib_long/sat_ste）；`_eval_abl.py` 补 CI（eval_bpe_i8 口径） | 对照 norm_exact 15k（12/16 ckpt）：hard 2.72183/16.593、2.62566/18.963；**calib_long（128-token 标定，不闭合）2.67497/17.106、2.54738/21.003 → −0.047/−0.078 bpb（CI 不重叠）**，15k 版 new 已优于 v27-30k（2.570）；calib_closure 2.82491/2.71538（+0.10，❌）；calib_long_closure 2.70751/2.60218（−0.014/−0.024，弱）；sat_ste 1900 步崩（train 4.29、val 6.82/0.70%、SH_ADD→3，❌） | ✅ **长标定为当前最大正收益（零 RTL）**；起 30k v29 候选（12:09–，`_run_v29.py`） | `results/exp/abl_*.json`、`eval_abl_*.json`、`docs/90` §27 |")
text = text.replace(old89, new89 + "\n" + row90, 1)

io.open(p, "w", encoding="utf-8", newline="\n").write(text)
print("patched: lines", text.count("\n") + 1)
