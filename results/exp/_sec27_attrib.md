
---

## 27. 定点税归因实验（12/18 08:00– ，P0；用户授权"可改架构"）

### 27.1 问题：剩余精度差距在哪
- 生产 v27（BPE-int8，hard 口径）old_100k / new_1m：**2.6793 / 2.5695 bpb**（acc 17.10 / 20.14%）；同权重 fp32 前向为 2.6754 / 2.5654 → int8 **权重格点**代价仅 −0.0024 / −0.0027 bpb（§19）。
- fp32 代理 `ProbeTess`（同配方 15k 步）control：**2.49694 / 2.33951**（§20）。→ 相对部署 v27 的 **Tessera 结构定点税 ≈ +0.18 / +0.23 bpb**（相对 old 软基线 2.8196 / 2.7397 则 0.32 / 0.40）。
- 已定位并拿回的一项：Pow2-RMSNorm → 精确 RMSNorm（v27，§21/§22）：**−0.107 / −0.130**。其余结构项尚未逐项归因 → 本轮 P0。

### 27.2 结构清单与消融设计（soft 与部署口径共有的"税源"）
| # | 结构 | 部署语义 | 假设（税从哪来） | 消融/修复 | 状态 |
|---|------|----------|------------------|-----------|------|
| 1 | 逐行输出增益表（MUL Q7∈[64,127] + SH，gain≈127/rowmax_标定；5-token 标定）+ sat8 | `lin`: y=sat8(rs((A·Wᵀ)·MUL, 7+SH)) | 5-token 标定的 rowmax 远小于 128-token batch/val 的 rowmax → 训练期就大量饱和（down_L0 79%、norm 输出 37%），信息被截断；训练与部署不一致 | `calib_long`（128-token 标定重训）、`calib_closure`（表↔实测 rowmax 闭合重训） | 训练中（10:44 起，15k） |
| 2 | sat8 饱和区梯度=0 | soft：`clamp` 裸 clamp | 饱和单元无梯度 → 大量"死"单元；STE 让饱和区梯度=1（前向不变、零 RTL） | `sat_ste`（`_ablate_struct.py` 新变体） | 排队（内存受限） |
| 3 | 后验改标定（不重训） | — | 换表=换函数，权重已按旧表训练，不能部署端修 | `_recal_long_v27.py` | ✅ 已证伪（见 27.4a） |
| 4 | 注意力结构：score sat8±127 / d≤31 clamp / EXP_STEP=4 粗 exp / AV 全局 shift | `attn` | 旧消融（旧 base 上）：exp2、nat、score_wide 均更差（§21）→ 尚未在 norm_exact 基线上复测 | 待定 | 候选 |
| 5 | RoPE Q15 / SwiGLU SILU_SH / 残差 SH_ADD / 权重 per-tensor int8 STE | rope / swiglu / residual / q_ste | 单项幅度未知 | 待定 | 候选 |
| 6 | 形状（同参数预算的深窄形） | — | 容量内是否有比 L2F320 更优形 | 形状扫描 | 进行中（见 27.4b） |

### 27.3 统一口径与环境约束
- 训练消融：`results/exp/_ablate_struct.py --variant X --steps 15000 --out results/exp/abl_X.json`；配方同 §20/§21：seq 128、batch 32、lr 3e-4、warmup 500、T=1.0、α=0.5、seed 20261210、pinned calib `[80,388,96,61,3]`；判据 `eval_bpe_i8`（old_100k / new_1m，自举 CI）；**对照 `abl_norm_exact`：soft 2.69304 / 2.58918，hard 2.70956 / 2.60701**（hard 口径比 soft 差约 0.017 → 该差即"精确整数量化"的再往下一点的税）。
- 形状扫描：`_probe_capacity.py train --configs ...`（fp32 代理，15k）。
- **环境**：15.7 GB RAM + 8 GB GPU（RTX 5070 Laptop）。12/17 遗留 **3 个不可杀 zombie python**（PID 11660 / 19124 / 22972，各占 3.9 / 3.9 / 3.5 GB commit；`taskkill /F` 报"没有运行实例"）→ commit 54/63.7 GB、空闲物理 ~1 GB → **同时只能 2 个训练进程**：第 3 个会 `bad allocation` / OpenBLAS 分配失败 / WinError 1450（sat_ste 三次启动失败；形状扫描在 L3F160 eval 处崩）。
- 队列：2 个 calib 作业（10:44–~11:20）→ `sat_ste` → 形状扫描剩余 5 形（L4F64/L4F96/L4F104/L5F64/L6F32）。

### 27.4 结果

#### (a) 后验长标定（不重训）→ 不可行
`_recal_long_v27.py`：v27 权重不变，重算 SH/表后直接评估（val 8×128 与 full-val）：

| 标定表 | val8 loss / acc | full-val loss / acc |
|---|---|---|
| baseline（部署 5-token 表） | 4.1189 / 20.04% | 4.1154 / 20.13% |
| long-train128（128 token，8 轮闭合，SH_ADD extra=2） | 4.8418 / 7.30% | 4.8374 / 7.29% |
| long-val128（128 token，同 SH） | 4.7126 / 8.90% | 4.7066 / 8.92% |

→ 增益/表已"烘进"权重（STE 训练），换表 = 换函数 → **部署端/后验改标定无效，只能训练期改**。

#### (b) 形状扫描（fp32 代理，15k 步；Δ vs control）
| shape | params | old_100k / new_1m bpb | Δ old / new | 备注 |
|---|---|---|---|---|
| control L2F320 | 393,728 | 2.49694 / 2.33951 | — | §20 |
| L3F128 | 336,640 | 2.49927 / 2.33611 | +0.0023 / −0.0034 | 少 14% 参数不掉点 |
| L3F160 | 373,504 | （eval 待重跑；val best 3.3365） | — | 崩在 eval（WinError 1450） |
| L3F176 | 391,936 | 2.48581 / 2.31586 | −0.0111 / −0.0237 | §20；目前唯一正收益形 |
| L4F64 / L4F96 / L4F104 / L5F64 / L6F32 | — | 待跑 | — | 队列 |

#### (c) 训练消融（15k）
| 变体 | 说明 | old_100k / new_1m bpb | Δ vs 对照 | 状态 |
|---|---|---|---|---|
| `calib_closure` | 5-token 标定 + 表闭合 | 待完成 | | 训练中（~11:20 完） |
| `calib_long_closure` | 128-token 标定 + 闭合 | 待完成 | | 训练中（~11:25 完） |
| `sat_ste` | 饱和区 STE 梯度（前向不变） | 待跑 | | 排队 |

### 27.5 当前结论与下一步（待回填）
- 待 calib 两结果 → 判"标定数据/闭合"是否是可拿回的税。
- 然后 `sat_ste`；再跑形状扫描剩余形。
- 若均无收益：按实际值给出 P1（L3F176-int8 RTL，3–4 h）与 P2（注意力/激活结构）建议。
