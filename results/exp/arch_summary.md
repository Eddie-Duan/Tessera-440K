# C 组：fp32 代理小架构消融——结果汇总

> 生成时间 2026-12-22T22:53:01；由 `results/exp/arch_report.py --summary` 自动生成；设计依据见 `arch_design.md`。
> 口径：ProbeTess L4F104（L=4,FFN=104,d=128,H=8,HD=16,KVH=2,V=512, params 390,144），KD teacher_bpe T=1.0 α=0.5，15k 步，batch 32×seq 128，lr 3e-4，warmup 500+cosine，seed 20261210；eval `eval_bpe.eval_stream` own-σ，old_100k 335 窗 / new_1m 3350 窗，n_boot=2000。
> 基线引用 `probe_shapes2.json::configs.L4F104`：old bpb **2.48292**（acc 23.615%），new bpb **2.30937**（acc 28.678%）。
> 注意：任务书旧口径 acc 21.64%/26.10% 与 `probe_shapes2.json` 的 23.615%/28.678% 不同（窗口批次不同；bpb 一致）；本表统一用 JSON 值。

## A. control 复现核对（与 probe_shapes2 基线逐点比对）

| 项 | 基线 probe_shapes2 | 本次 control 复跑 | 差 |
|---|---|---|---|
| old_100k bpb | 2.48292 [2.4673, 2.5027] | 2.48292 [2.4643, 2.5012] | +0.00000 |
| old_100k acc% | 23.615 | 23.615 [23.160, 24.090] | +0.000 |
| old_100k CE_cal | 4.01007 | 4.01007 | +0.00000 |
| old_100k σ | 1.3013 | 1.3013 | +0.0000 |
| new_1m bpb | 2.30937 [2.3044, 2.3147] | 2.30937 [2.3041, 2.3147] | +0.00000 |
| new_1m acc% | 28.678 | 28.678 [28.520, 28.830] | +0.000 |
| new_1m CE_cal | 3.73267 | 3.73267 | +0.00000 |
| new_1m σ | 1.2954 | 1.2954 | +0.0000 |
| best val loss | 3.2956 | 3.29559 @15000 | -0.0000 |
| train seconds | 882.2 | 911.7 | — |

- val 轨迹逐点比对（`probe_shapes2.log` `[L4F104]` vs `arch_control.log`）：共同 val 点 **30** 个，loss 与 acc 字符串**逐位相同 30/30**。
- 结论：control 复跑与基线**训练轨迹逐位一致**（同一初始化/数据顺序/数值路径），说明代理 harness 与基线完全同口径；Δ 可归因于架构改动本身。

## B. 全量结果（15,000 步；Δ 为 paired bootstrap：变体 − control）

| variant | old bpb [95% CI] | old acc% [95% CI] | new bpb [95% CI] | new acc% [95% CI] |
|---|---|---|---|---|
| **baseline ref** (probe_shapes2) | 2.48292 [2.4673, 2.5027] | 23.615 (—) | 2.30937 [2.3044, 2.3147] | 28.678 (—) |
| control (本次复跑) | 2.48292 [2.4643, 2.5012] | 23.615 [23.160, 24.090] | 2.30937 [2.3041, 2.3147] | 28.678 [28.520, 28.830] |
| qknorm | 2.51369 [2.4943, 2.5324] | 22.621 [22.160, 23.100] | 2.34070 [2.3352, 2.3461] | 27.512 [27.360, 27.670] |
| softcap10 | 2.46220 [2.4436, 2.4807] | 23.661 [23.210, 24.140] | 2.28511 [2.2798, 2.2905] | 28.528 [28.380, 28.680] |
| softcap30 | 2.48293 [2.4642, 2.5012] | 23.526 [23.080, 24.000] | 2.30962 [2.3044, 2.3150] | 28.620 [28.460, 28.770] |
| resscale | 2.48101 [2.4623, 2.4994] | 23.626 [23.180, 24.120] | 2.30707 [2.3018, 2.3124] | 28.716 [28.560, 28.870] |

### B.1 与 control 的 paired Δ（同一批窗口索引重采样，n_boot=2000，seed 20261215）

| variant | Δold bpb [95% CI] | Δnew bpb [95% CI] | Δold acc pp [95% CI] | Δnew acc pp [95% CI] |
|---|---|---|---|---|
| qknorm | +0.03077 [0.02834, 0.03319] p=0.0000 * | +0.03132 [0.03058, 0.03206] p=0.0000 * | -0.993 [-1.294, -0.702] p=0.0000 * | -1.166 [-1.258, -1.076] p=0.0000 * |
| softcap10 | -0.02072 [-0.02222, -0.01924] p=0.0000 * | -0.02426 [-0.02471, -0.02380] p=0.0000 * | +0.047 [-0.170, 0.268] p=0.6490 | -0.150 [-0.224, -0.078] p=0.0000 * |
| softcap30 | +0.00001 [-0.00051, 0.00055] p=0.9600 | +0.00025 [0.00005, 0.00044] p=0.0160 * | -0.089 [-0.236, 0.061] p=0.2490 | -0.058 [-0.111, -0.005] p=0.0320 * |
| resscale | -0.00191 [-0.00327, -0.00059] p=0.0030 * | -0.00231 [-0.00273, -0.00188] p=0.0000 * | +0.012 [-0.184, 0.198] p=0.8690 | +0.038 [-0.031, 0.103] p=0.2610 |

`*` = 95% CI 不跨 0。Δacc 单位 pp（百分点）。

### B.2 与 probe_shapes2 基线引用值的差（非配对，仅作对照）

| variant | Δold bpb | Δold acc pp | Δnew bpb | Δnew acc pp | best val | train s (it/s) |
|---|---|---|---|---|---|---|
| control | +0.00000 | +0.000 | +0.00000 | +0.000 | 3.29559 @15000 | 911.7 (16.5) |
| qknorm | +0.03077 | -0.994 | +0.03133 | -1.166 | 3.36105 @14000 | 938.3 (16.0) |
| softcap10 | -0.02072 | +0.046 | -0.02426 | -0.150 | 3.29295 @14500 | 1119.2 (13.4) |
| softcap30 | +0.00001 | -0.089 | +0.00025 | -0.058 | 3.29696 @14500 | 1190.7 (12.6) |
| resscale | -0.00191 | +0.011 | -0.00230 | +0.038 | 3.29796 @15000 | 1061.3 (14.1) |

### B.3 logit 幅度（val 前 8 batch；判断 softcap 是否真的削到）

| variant | val mean std | max|raw logit| | max|centered| | frac |x|>cap |
|---|---|---|---|---|
| control | 1.2791 | 8.7825 | 8.362 | — |
| qknorm | 1.2803 | 8.8434 | 8.6127 | — |
| softcap10 | 1.2479 | 8.5751 | 8.5491 | 0.0 |
| softcap30 | 1.2796 | 8.5774 | 8.3982 | 0.0 |
| resscale | 1.2779 | 8.8591 | 8.185 | — |

> 注意：`logit_stats` 是在 `net(xb)` 的输出上量的；对 softcap 变体该输出已被 `cap*tanh` 压过，`frac |x|>cap` 恒为 0、**不具信息量**。cap 是否真的剪到 raw logits 的 pre-cap 统计（raw maxabs、`|raw|>cap`/`>0.8cap`/`>0.5cap` 比例、压缩量）见 `arch_capbind.json` / `arch_capbind.log` 与 `arch_REPORT.md` §4.2。

### B.4 resscale 学到的残差门控 α（init=1.0）

| key | value |
|---|---|
| L0_alpha_a | 0.63652 |
| L0_alpha_f | 1.07995 |
| L1_alpha_a | 0.704 |
| L1_alpha_f | 1.26833 |
| L2_alpha_a | 0.81467 |
| L2_alpha_f | 1.51203 |
| L3_alpha_a | 0.99792 |
| L3_alpha_f | 1.64616 |

## C. smoke（300 步，仅验证代码/数值可跑，**不作结论**）

| variant | best val @300 | old bpb | new bpb | paired Δold bpb vs smoke-control | paired Δnew bpb |
|---|---|---|---|---|---|
| control | 5.75429 | 3.56280 | 3.56573 | — | — |
| qknorm | 5.75257 | 3.56261 | 3.56509 | -0.00020 [-0.00032, -0.00008] | -0.00064 [-0.00070, -0.00059] |
| softcap10 | 5.75479 | 3.56307 | 3.56604 | +0.00027 [0.00026, 0.00028] | +0.00030 [0.00030, 0.00030] |
| resscale | 5.75418 | 3.56275 | 3.56567 | -0.00005 [-0.00005, -0.00005] | -0.00006 [-0.00007, -0.00006] |

- smoke 共 4 个变体（control, qknorm, softcap10, resscale）；300 步 best val loss 5.7526–5.7548 几乎重合，只说明改动可训练、无 shape/dtype/NaN 问题；300 步时 val |logit| 只有 ~2.1，softcap 远未触发（softcap10 的 frac|x|>cap=0）。
- 未单独 smoke：softcap30（softcap30 与 softcap10 共用 `arch_logits` 同一分支，仅 cap=30；恢复 GPU 时随全量首次运行核验）。
- control smoke 中 `eval_full` 与 `eval_bpe.eval_stream` 交叉核对 old/new 的 bpb/CI/acc/sigma **逐位一致**（`arch_smoke_control.json::eval.*.xcheck_eval_stream.match=true`）。

## D. 部署代价（若收益足够才实施；详见 `arch_design.md`）

| variant | RTL 改动 | 新 LUT/常量 ROM | wrom / BRAM | 导出链 | 量级 |
|---|---|---|---|---|---|
| control | 无 | 无 | 无变化 | 无变化 | 0 |
| qknorm | sched.sv：RoPE 之后、score 之前新增 per-head RMS 状态机（Q 8 head + KVK 2 head，每 head HD=16=2 word）。需 ss=Σx²（2 word）、rsqrt/归一化（复用 norm_rms 的 T≈c/√ss 思路，√16 而非 √128），再把归一化后的 q/k 重新量化回 int8（或扩成更宽定点）写回 amem；随后重标定 SCORE_SH/score 范围（q·k 尺度从任意变成 O(1)，softmax 的 d=clamp(m-s,0..31)/EXP_LUT 量程需重推）与 SH_AV。 | 无新权重 ROM（0 参数）；可能复用/新增一个 rsqrt 小表或常数（norm_rms 的 f_rms_T 同族） | wrom 不变；amem 中 Q/KVK 布局不变（仍 int8 原地），但需额外中间态/可能多占少量寄存器 | 需改 golden/ref_int/校准（Q/K 语义变了），重训 int8 并复跑 e2e；训练脚本需支持 QK-norm 导出 | 中等偏大：约 150–250 行 RTL + 校准/golden/重训；无新参数 |
| softcap10 | 同 softcap30（cap=10→约 327,680 int 单位；|x|>~5 开始明显压缩，表量程可缩小） | 同 softcap30（更小量程的 tanh 表） | 不进 wrom、不增 BRAM | 同 softcap30（golden/ref_int 更新） | 小到中：约 80–150 行 RTL |
| softcap30 | sched.sv LM Head：S_M4B 得到 la 后对每个 logit 做 cap*tanh(la/cap)（Q15 定点，cap=30→约 983k int 单位）。对称 tanh 表 + 1 次乘法/移位；argmax、采样 PB[]、debug lg_data 全部改用 capped 值。若逐 logit 串行处理则 +512 拍/token（decode ≈63,685 拍/token，约 +0.8%）。 | 约 1–2 kbit 对称 tanh 表（如 128–256 项×16 bit，分布式 LUT/组合逻辑，可用分段线性压缩） | 不进 wrom、不增 BRAM | golden/ref_int 需按 capped logit 重算；参考实现加一个 tanh 表；int8 权重可沿用（softcap 不改权重） | 小到中：约 80–150 行 RTL + LUT 生成 + golden/ref_int 更新 |
| resscale | sched.sv 两处残差加（attn: X += rs(o,SH_ADD)；FFN: X += rs(ffn,SH_ADD)）：每层乘一个常数 α 再累加，α 为 8 个标量常数（每层 2 个，init 1.0）；需在 128 维残差通路上加定点乘/移位或并入 sh_add 前级 | 8 个标量常数（可放配置寄存器/sched 内 LUT，非 wrom） | wrom 不变、不增 BRAM | golden/ref_int 需带上 α；训练导出需多写 8 个常数；int8 权重需重训/微调验证 | 小：约 20–50 行 RTL + 8 常数导出 |

