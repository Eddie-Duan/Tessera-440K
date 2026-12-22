# C 组：fp32 代理小架构消融——结果汇总

> 生成时间 2026-12-22T18:34:31；由 `results/exp/arch_report.py --summary` 自动生成；设计依据见 `arch_design.md`。
> 口径：ProbeTess L4F104（L=4,FFN=104,d=128,H=8,HD=16,KVH=2,V=512, params 390,144），KD teacher_bpe T=1.0 α=0.5，15k 步，batch 32×seq 128，lr 3e-4，warmup 500+cosine，seed 20261210；eval `eval_bpe.eval_stream` own-σ，old_100k 335 窗 / new_1m 3350 窗，n_boot=2000。
> 基线引用 `probe_shapes2.json::configs.L4F104`：old bpb **2.48292**（acc 23.615%），new bpb **2.30937**（acc 28.678%）。
> 注意：任务书旧口径 acc 21.64%/26.10% 与 `probe_shapes2.json` 的 23.615%/28.678% 不同（窗口批次不同；bpb 一致）；本表统一用 JSON 值。

## A. control 复现核对（与 probe_shapes2 基线逐点比对）

- 全量 control 尚未完成；仅 smoke 结果见 §C。

## B. 全量结果（15,000 步；Δ 为 paired bootstrap：变体 − control）

| variant | old bpb [95% CI] | old acc% [95% CI] | new bpb [95% CI] | new acc% [95% CI] |
|---|---|---|---|---|
| **baseline ref** (probe_shapes2) | 2.48292 [2.4673, 2.5027] | 23.615 (—) | 2.30937 [2.3044, 2.3147] | 28.678 (—) |

### B.1 与 control 的 paired Δ（同一批窗口索引重采样，n_boot=2000，seed 20261215）

| variant | Δold bpb [95% CI] | Δnew bpb [95% CI] | Δold acc pp [95% CI] | Δnew acc pp [95% CI] |
|---|---|---|---|---|

`*` = 95% CI 不跨 0。Δacc 单位 pp（百分点）。

### B.2 与 probe_shapes2 基线引用值的差（非配对，仅作对照）

| variant | Δold bpb | Δold acc pp | Δnew bpb | Δnew acc pp | best val | train s (it/s) |
|---|---|---|---|---|---|---|

### B.3 logit 幅度（val 前 8 batch；判断 softcap 是否真的削到）

| variant | val mean std | max|raw logit| | max|centered| | frac |x|>cap |
|---|---|---|---|---|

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
| resscale | sched.sv 两处残差加（attn: X += rs(o,SH_ADD)；FFN: X += rs(ffn,SH_ADD)）：每层乘一个常数 α 再累加，α 为 8 个标量常数（每层 2 个，init 1.0）；需在 128 维残差通路上加定点乘/移位或并入 sh_add 前级 | 8 个标量常数（可放配置寄存器/sched 内 LUT，非 wrom） | wrom 不变、不增 BRAM | golden/ref_int 需带上 α；训练导出需多写 8 个常数；int8 权重需重训/微调验证 | 小：约 20–50 行 RTL + 8 常数导出 |

**尚未完成全量的变体**：control, qknorm, softcap10, softcap30, resscale（跑完后重跑本脚本即可补全）。

