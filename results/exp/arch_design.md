# C 组：fp32 代理小架构消融——设计依据、口径与预期

> 脚本：`results/exp/_probe_arch.py`；基线引用：`results/exp/probe_shapes2.json::configs.L4F104`；
> 结果表：`results/exp/arch_summary.md`（由 `results/exp/arch_report.py` 生成）。
> 本文件只写"为什么这么设计、预期是什么、部署要付什么代价"；实测数字以 `arch_<variant>.json` 为准。

## 0. 口径（与基线逐位对齐）

| 项 | 值 | 来源 |
|---|---|---|
| 模型 | L4F104：L=4, d=128, H=8, HD=16, KVH=2（GQA 4:1）, FFN=104, V=512, TMAX=128, tied emb | `_probe_capacity.py::ProbeTess` |
| 参数量 | 390,144 | probe_shapes2.json / 本次 control 复跑一致 |
| 训练 | teacher_bpe.npz KD：T=1.0, alpha=0.5（0.5·CE+0.5·KD），15,000 步，batch 32, seq 128，lr 3e-4，AdamW(0.9,0.95), wd=0，warmup 500 + cosine 0.1→1，clip 1.0，seed 20261210 | `_probe_capacity.py::cmd_train` |
| 选模 | 每 500 步在 val_tokens 前 8 个 batch 上算 val loss，取最小者（基线 best=3.2956@15000） | 同上 |
| 评测 | `eval_bpe.eval_stream(own sigma)`：seq 128；old_100k 335 窗/42,880 tok；new_1m 3350 窗/428,800 tok；bpb=CE_cal/(ln2·bytes_per_token)；bootstrap 按窗口重采样 n_boot=2000 | `tools/tessera/bpe/eval_bpe.py` |
| 关键实现 | 本脚本 **直接 import `ProbeTess`** 作为 control（不复制代码）；变体只重写 `forward`；训练循环与 `_probe_capacity.cmd_train` 同序（`torch.manual_seed(seed)`、teacher/val batch 顺序、`lscale` 自动=1.0） | `_probe_arch.py` |
| 评测自检 | `--xcheck-eval`：`eval_full` 与 `EB.eval_stream` 独立交叉核对；smoke 中 old/new 的 bpb、CI、acc、sigma **逐位一致** | `arch_smoke_control.json::eval.*.xcheck_eval_stream` |
| 复跑自检 | control 15k 的 val 轨迹与 `probe_shapes2.log` 的 `[L4F104]` 轨迹逐点比对（见 `arch_summary.md` §A）；被中断前的 control 已跑到 7,100 步，@500…@7000 的 val loss/acc 与基线日志**逐位相同**（4.6504/10.56% … 3.3669/27.93%） | `arch_control.log`（全量重跑后由 report 脚本自动比对） |

**基线数字口径说明**：任务书里的 acc 21.64% / 26.10% 是 12/18 另一批窗口的旧口径；`probe_shapes2.json` 的
L4F104 行是 **acc 23.615% (old) / 28.678% (new)**，bpb **2.48292 / 2.30937**。本报告统一用
`probe_shapes2.json` 的 JSON 行（bpb 两套口径一致）；`delta_vs_ref` 按这组 acc 计算。

**统计**：
- 边际 CI：每个模型自己的窗口 bootstrap（`EB.boot_mean` / `EB.boot_ratio`，seed 20261215），与排行榜一致。
- **paired Δ**：变体与 control 用**同一批窗口索引**（`np.random.default_rng(20261215)` 的 `(n_boot, n_win)` 重采样），
  Δbpb = seq·Σ(wce_var − wce_base)/(ln2·Σ win_bytes)，Δacc = mean(wacc_var − wacc_base)·100；
  报点估计、95% 百分位 CI、双侧 bootstrap p（2·min(P(Δ≤0),P(Δ≥0))）与 `sig_95`（CI 不跨 0）。
  同一对窗口的 bytes 相同，故 Δbpb 是精确的配对比率差；比"看边际 CI 是否重叠"敏感得多。
- `sig_95` 只说明"在配对窗口抽样下方向稳定"，**不等于**实际意义显著；判"是否值得做 RTL"以 |Δbpb| ≥ ~0.01–0.02（约 0.5–1% 相对）且方向一致（old/new 同号）为准。

## 1. 变体 ① `qknorm`：OLMo2 式 per-head QK RMSNorm（无参数，RoPE 之后）

**改了什么**（`QKNormTess.forward`，只动两行）：
```
q = _head_rms(_rope(Wq·h, H),  H )      # 8 个 head，各 16 维
k = _head_rms(_rope(Wk·h, KVH), KVH)    # 2 个 KV head（GQA 共享）
_head_rms(x) = x / sqrt(mean(x²)+1e-6)  # 按 head 的 16 维取 RMS
```
其余（GQA、RoPE、SDPA 默认 scale=1/√HD=1/4、SwiGLU、tied emb、RMSNorm ε=1e-6）完全不变。

**设计依据**
- 基线里 attention logit 的尺度没有任何约束：初始化时 q,k 各分量 std≈0.02·√128≈0.226，单 head q·k 的 std≈√16·0.226²≈0.20，再乘 SDPA scale 1/4，**初始 attention logits 只有 ~0.05 的 std**（近似均匀注意力）；随训练 Wq/Wk 范数增长，logits 尺度自由漂移，温度不受控。
- QK-norm 把 q,k 每个 head 的 RMS 钉在 1：q·k 各项方差≈1，16 项求和 std≈4，×1/4 后 **attention logit std≈1 恒定**——等价于给注意力一个固定的隐式温度，与权重范数增长解耦；是 OLMo2 / Qwen3 / Gemma3 等稳定训练的标配。
- **放在 RoPE 之后**：与 OLMo2 一致；且在"无 learnable γ、整 head 一个标量缩放"时，RoPE 是 head 内成对正交旋转、保 RMS，**先归一后 RoPE 与先 RoPE 后归一是同一个映射**（ε 在归一化前作用于同一 RMS）。若加 per-dim γ，两者才不等价。
- **不加 learnable γ**：0 新参数。γ 的逐通道增益可以被相邻的 Wq/Wk 输出行吸收（q'_j=γ_j q_j 与把 Wq 第 j 行乘 γ_j 只差一个整 head 标量，而整 head 标量又被固定温度吸收），因此 γ 对表达力冗余，却要为 RTL 多一张 γ ROM。故取无参数版。
- ε=1e-6（与已有 RMSNorm 一致）；head 维只有 16，q,k 的 RMS 不会接近 0（除非整 head 塌缩，那正是需要保护的情形）。

**预期（在跑之前写下）**
- 收益侧：如果基线 15k 后 attention 过尖/过平或 q·k 尺度漂移，QK-norm 能让梯度更稳、让 logit 温度与权重解耦，可能带来小幅 bpb 改善（同类文献在小模型上通常 ±0.01 量级，且常常"无损"）。
- 风险侧：固定温度可能限制需要"尖注意力"的能力（induction/copy 倾向需要大 logit margin）；4 层 / FFN 104 的模型容量瓶颈更可能在 FFN/层数，attention 温度未必是瓶颈。若 attention 已经学到了合适的 logit 尺度（比如训练后 q,k 的 RMS 本来就在 1 附近），QK-norm 可能几乎无影响或略差。
- 量级判断：|Δbpb| < 0.01 视为"不值得动 RTL"；≥ 0.02 且 old/new 同向才算候选。

**部署代价（若值得）**：**中等偏大**。
- 0 新参数 → 不增 wrom；不需要新 γ ROM（这正是选无参数版的原因）。可能新增一个 rsqrt 小表/常数（与 `norm_rms.sv` 的 `T≈2^17·√128/√ss` 同族，这里 √16）。
- 需在 `sched.sv` RoPE 之后新增 per-head 归一状态机（Q：8 head × 16 维 = 每 head 2 个 64-bit word；K：2 head），算 Σx² → rsqrt → 缩放 → 重新量化写回 amem；然后重标定 `SCORE_SH`/score 量程（q·k 从任意尺度变成 O(1)，`softmax_row` 的 d=clamp(m−s,0..31) 与 EXP_LUT 量程需重推）和 `SH_AV`。
- 约 150–250 行 RTL；golden/ref_int/校准链要改（Q/K 语义变了），并需 int8 重训验证代理收益在量化后是否保留。**若代理只给 ±0.005，则明确不建议做。**

## 2. 变体 ② `softcap30` / `softcap10`：Gemma2 式 logit soft-cap

**改了什么**：`forward` 末尾 `return cap * tanh(raw / cap)`，作用在 **raw logits**（centering 之前；Gemma2 也是对 raw logits 做），`cap=30` / `cap=10`。训练/评测的 centering、own-σ、bpb 口径不变；σ 在 capped logits 上重新测量。

**设计依据**
- 动机：logit soft-cap 把 logits 压到 (−cap, cap)，抑制极端 logit 导致的过置信/数值不稳，同时保持梯度（tanh 导数有界、尾部不饱和到 0 梯度）；是大模型（Gemma2 30、Gemma3 30、Grok 等）常用的稳定化技巧。
- 为何"可能没用"：本题的 fp32 代理 logit 幅度本来就很小——基线训练完 own-σ≈1.30（逐 token 中心化后 std），**单个 logit 的典型幅度只有 ~1.3**。cap=30 时 tanh(x/30) 在 |x|≤5 内与恒等映射的偏差 <0.5%，|x|=8 也只有 −1.2%；要触发明显削顶需要 |x|>15–20，这在 σ≈1.3 的分布里是 10σ 以上的尾部。`softcap30` 预计 **Δbpb≈0（数学上近乎恒等）**，是对照性/归档性实验。
- cap=10 是"趋势探针"：|x|=5→4.62（−7.6%），|x|=8→6.64（−17%），|x|≥10 被压到 ≤7.6。若 15k 后 val 集上 max|logit| 只有 ~7–8，则 cap=10 也几乎吃不到（只削最尾部极小比例）；若实测 max|logit| 明显 >10（重尾 token），cap=10 才可能改变 CE/acc。
- 方向预期：对已训练好的模型，soft-cap 会压缩正确类别的置信 logit，通常对 CE 略有损害（或近零）；在 KD 里教师已提供软目标，学生尾部缩小可能帮助不大。若 cap=10 的 Δ 为正（变差），30 就只是更弱的同一效应；若 cap=10 反而变好，才说明基线尾部 logit 有害。
- 为了让"是否真的削到"可验证，JSON 里记录 `logit_stats`：val 前 8 batch 的 `val_maxabs_raw / val_maxabs_centered / val_std_mean / frac_abs_gt_cap`。

**部署代价（若值得）**：**小到中**。
- 不改权重、不改 wrom；在 LM Head 产出 int32 logit 后做 `cap·tanh(x/cap)`（Q15 定点，cap=30 对应约 983k int 单位）。对称 tanh 表 + 一次乘法/移位；表约 1–2 kbit（128–256 项×16 bit，分布式 LUT/分段线性），**不进 wrom、不增 BRAM**。
- argmax、采样 PB[]、debug `lg_data` 都须改用 capped 值；若逐 logit 串行处理约 +512 拍/token（decode ≈63,685 拍/token → 约 +0.8%）；golden/ref_int 需按 capped logit 重算。约 80–150 行 RTL + LUT 生成。
- 因 cap=30 预计近乎恒等，**若实测 Δ≈0 则明确不做**；只有 cap=10 显示出有意义的收益（且可接受削顶）才值得。

## 3. 变体 ③ `resscale`：per-layer 可学习残差门控（备选）

**改了什么**：`ResScaleTess.forward`：`x = x + α_attn·o`；`x = x + α_ffn·FFN(...)`；每层两个标量 `α_attn, α_ffn`（`w` 里新增 `L{i}_alpha_a/_f`），init=1.0，共 +8 参数；其余同基线。AdamW 同样更新 α、clip 1.0 同样作用于它们。

**设计依据**
- Pre-norm 残差流里，子层输出直接加到残差上，没有可学习的"支路增益"；`g1/g2` 只管子层输入归一化，管不到支路输出幅度。per-layer 标量增益（LayerScale / ReZero / DeepNorm 家族）让模型自己决定每层写回残差流的强度：初始化 1.0 时**起点与基线逐位相同**，之后若某层子层有害/冗余可把 α 调小；α 收敛到 ≠1 说明各层贡献权重与基线不同。
- 为什么预期效果小：只有 4 层、pre-norm + RMSNorm + warmup，梯度条件本来就健康，没有深层网络的残差爆炸问题；且 `wo`/`down` 的输出行整体缩放与 α 部分冗余（差别在于 RMSNorm 在残差加之后做过归一，α 会与后续归一化交互）。预计 |Δbpb| 很小（≤0.01）；只有 α 明显偏离 1 且 old/new 同向改善才值得。
- 也考虑过但**没有跑**的备选（写明理由）：
  - `logitscale`（可学习 logit 温度）：eval 用每个模型自己的 σ 归一化，全局 logit 尺度被 own-σ 完全吸收；训练里它只等价于重参数化学习率/条件数。既有 `probe_lscale12/15`（L2F320，把训练温度改 1.2/1.5）结果为 old 2.49929/2.50479、new 2.33818/2.34654，相对基线无收益（略差），故预测 learnable temperature 的 Δ≈0，信息量低，让位给 resscale。
  - `embscale`（embedding 固定 ×√d 或可学习缩放）：tied emb 同时进入输入与 LM head，输入侧马上被第一层 RMSNorm（尺度不变）吃掉；输出侧只把 logits 整体乘常数，又被 own-σ 吸收 → 预测 Δ=0，跳过。

**部署代价（若值得）**：**小**。8 个标量常数（每层 α_attn、α_ffn，init 1.0），放在配置寄存器/sched 小表即可，不进 wrom、不增 BRAM；在 `sched.sv` 两处残差加（`X += rs(o, SH_ADD)`、`X += rs(ffn, SH_ADD)`）前各加一次定点乘/移位（128 维通路），约 20–50 行 RTL；golden/ref_int 带上 α，导出多写 8 个常数；权重可沿用/微调。

## 4. 运行顺序与取舍

- 串行顺序：`control`（先跑，产出 paired 基准窗口）→ `qknorm` → `softcap10` → `softcap30` → `resscale`。
  - `softcap10` 排在 `softcap30` 前：cap=30 预期近乎恒等，cap=10 的信息量更大；若时间不够，先拿到 control/qknorm/softcap10 三个结论。
- 每变体全量 15k；只在 smoke（300 步）验证过代码路径与数值可跑，smoke 数字不作结论（见 `arch_smoke_*.json`）。
- 每个全量 run 写 `arch_<variant>.log/.json/.npz/_windows.npz`；`arch_report.py --fix-pairs` 可在任意时刻离线重算 paired Δ（只读窗口 npz），所以即使并行/顺序变化也不影响配对统计。
- 运行前脚本会检查 `torch.cuda.mem_get_info` free ≥ `--min-free-gb`（默认 4.0 GiB）才开训，不满足直接退出（防止重演 18:18 的 OOM）。

## 5. 离线验证记录（18:24–18:35，A 组 30k 重启、GPU 暂停期间）

- **已 smoke（300 步，GPU 实测，`arch_smoke_*.json/log`）**：`control`、`qknorm`、`softcap10`、`resscale` 四个全部跑通并出 eval；`qknorm` 的 RMS 归一化、`softcap10` 的 tanh 分支、`resscale` 的 α 门控均无 shape/dtype/NaN 问题，val loss 四者 3.190–3.193 几乎重合。`softcap30` 未单独 smoke（与 `softcap10` 同一 `arch_logits` 分支，仅 cap 常数 30；18:26 起页面文件紧张、CPU 侧 `import torch` 报 WinError 1455 无法补跑，将在恢复后随全量 `--all` 首次运行并在日志/JSON 中核验）。
- **口径自检**：`arch_smoke_control.json` 中 `eval_full` 与 `eval_bpe.eval_stream` 的 old/new bpb、bpb CI、acc、sigma **逐位一致**（`xcheck_eval_stream.match=true`）；`arch_report.py --fix-pairs` 用 `*_windows.npz` 独立重算的 paired Δ 与 `_probe_arch.py` 写入值一致（18:27 实测：0 个 JSON 需更新）。
- **部分轨迹核对**：18:11–18:21 的 control 全量（因显存争用被 lead 于 ~7100 步叫停，随后 `--all` 会从 0 重跑覆盖）在已核对点 `@500 4.6504/10.56%`、`@6500 3.3776/27.83%`、`@7000 3.3669/27.93%` 与 `probe_shapes2.log` 的 `[L4F104]` **逐位相同** → 代理 harness 与基线训练轨迹同口径。全量完成后 `arch_report.py` 会逐点比对全部 30 个 val 点。
- **离线脚本**：`arch_report.py` 只依赖 stdlib+numpy（已加 `OPENBLAS_NUM_THREADS=1` 默认值，页面文件紧张时也能跑），不加载 torch/ckpt/GPU；`_probe_arch.py` 经 `py_compile` 语法检查（加了显存闸门后的版本待恢复后首次运行验证）。

## 6. 终章：全量结果与最终结论（22:12–23:05 完成）

> 最终报告见 `arch_REPORT.md`（自动生成，含 TL;DR / 方法 / 全量结果 / 逐变体 / §5 校准诊断 / §6 部署 / 局限 / 产物）；本节只记结论与对设计预期的修正。所有数字为 15k 步、seed 20261210、fp32 代理 `ProbeTess` 单次 run，paired bootstrap 2000 次（vs 同 seed control；control 与 `probe_shapes2.json` 基线 old 2.48292 / new 2.30937 **逐位一致**，30/30 val 点相同）。

### 6.1 结果总表（paired Δ vs control，`*`=95% CI 不跨 0）

| 变体 | best val @step（train s） | old bpb / acc% | new bpb / acc% | Δbpb old / new | Δacc pp old / new | 判定 |
|---|---|---|---|---|---|---|
| control | 3.29559 @15000（911.7） | 2.48292 / 23.615 | 2.30937 / 28.678 | — | — | 复现基线 |
| qknorm | 3.36105 @14000（938.3） | 2.51369 / 22.621 | 2.34070 / 27.512 | +0.03077* / +0.03132* | −0.993* / −1.166* | **显著负 → 否决** |
| softcap10 | 3.29295 @14500（1119.2） | 2.46220 / 23.661 | 2.28511 / 28.528 | −0.02072* / −0.02426* | +0.047 / −0.150* | own-σ bpb 正，但为 σ/口径效应（见 6.2）→ **不作架构候选** |
| softcap30 | 3.29696 @14500（1190.7） | 2.48293 / 23.526 | 2.30962 / 28.620 | +0.00001 / +0.00025*（量级 3e-4） | −0.089 / −0.058* | 等效（cap 不触发，恒等对照；new 的“显著”仅 0.00025/0.058pp，无实际意义）；不做 |
| resscale | 3.29796 @15000（1061.3） | 2.48101 / 23.626 | 2.30707 / 28.716 | −0.00191* / −0.00231* | +0.012 / +0.038 | 等效（|Δ|<0.003；可折叠 → 重参数化，非架构收益）；不做 |

（CI 与各变体 logit_stats、capbind 统计、逐窗口 wce/wacc 见 `arch_REPORT.md` §3–§4 与 `arch_<variant>.json` / `arch_<variant>_windows.npz`。）

### 6.2 关键修正：`softcap10` 的 own-σ bpb 正收益不是架构收益

- **现象**：softcap10 是唯一 own-σ 口径下 old/new bpb 都显著变好的变体（−0.0207/−0.0243；train 1119 s，仍慢于 control 的 912 s），new acc 还 −0.15 pp。
- **诊断**（`arch_posthoc.py`，纯 CPU，`arch_posthoc.json`；详见 `arch_REPORT.md` §5）：
  1. 不重训，仅在 **control 权重**的 logits 上做严格单增校准（shifted tanh / z-score），argmax/acc 完全不变，own-σ bpb 却大幅下降：`5·tanh((z−2.33)/5)` old −0.120 / new −0.137；`10·tanh((z−5)/10)` −0.131 / −0.157；`z-score` −0.049/−0.064。即 own-σ bpb 对 logit 形状/方差极敏感。
  2. **固定温度扫描** `bpb(t)=CE((z−mean)/t)`（t 为 raw-logit 绝对温度；t=1.0 为原生温度）：control bpb 随 t 减小单调降到 **t\*=0.75(old)/0.70(new)**，之后回升：control t\* = 2.17842/1.91844；softcap10 t\* = 2.17791/1.92010。
  3. **固定温度下 softcap10 ≈ control**：T=1.00 时 old −0.00178 / new −0.00068；t\* 时 −0.00051 / +0.00166（new 略差）。own-σ（≈1.30/1.295）是过度压平的温度；softcap10 的 σ 更小（1.2724/1.2654 vs 1.3013/1.2954），在 bpb(t) 随 t 减小而下降的区间里“σ 更小 ⇒ 有效温度更锐 ⇒ bpb 更低”——**收益几乎全部来自 σ 缩小**。
  4. resscale 同样：fixed-T 下 −0.00170/−0.00075（T=1.0）、−0.00222/−0.00047（t\*），与 own-σ 的 −0.00191/−0.00231 同量级 → 确为微弱/重参数化效应。
- **建议口径**：评测同时报一个固定温度口径（T=1.0 或 val 选 T，或至少 t=0.75 的 bpb）作对照；只看 own-σ bpb 会把“σ 变小”误读为“模型更好”。已把温度换算给 lead 的 int8 温度审计：`t = σ_own / τ`（τ 为相对 σ_own 的倍率）→ 代理 old τ\*≈0.75/1.3013→**1.74**，new τ\*≈0.70/1.2954→**1.85**；等价地 **T\* ≈ 0.54–0.58 × σ_own**（最优 per-token logit std ≈1.74/1.85）。lead 的 int8 审计 τ 网格 0.55–1.10 停留在“越锐越好”的边界，应扩到 ~1.9–2.0；int8 模型需用各自 σ_own 重算（T\*=τ\*·σ_own）。
- **若只要 own-σ bpb**：不重训的 LM-head 单调校准（如 `5·tanh((z−2.33)/5)`，−0.12/−0.14）是 softcap10 重训收益的 5–8 倍、argmax/acc 不变；但属**校准/后处理**而非架构，且 int8 域的 tanh 阈值需按部署 logit 量纲（golden std≈33.6k int 单位）重推并复测。是否计入成绩由 lead 定；C 组不把它当架构收益上报。若 lead 决定做校准项：RTL 小（LM-head 后 tanh 查表 + 常量，约 80–150 行、+0.8% 周期、不进 wrom/不增 BRAM），无需重训、不改权重导出。

### 6.3 各变体结论与部署代价（最终）

- **qknorm（否决）**：无参数 per-head RMSNorm（RoPE 之后，q/k 各自 per-head RMS，eps=1e-6）；负收益大（old/new Δbpb +0.031、acc −1.0/−1.2 pp，≈seed 噪声 6–8 倍，best val 差 +0.065）→ 假设“归一化 Q/K 改善泛化”在 fp32 代理上被否；带 learnable γ 版未测（多 256 参数、多 RTL），在无 γ 版已大幅负收益下不建议追。部署代价（若做）：中等偏大（约 150–250 行 RTL：8 Q head + 2 K head 的 per-head RMS 归约 + rsqrt 近似/LUT + 再量化 + softmax 量程校准；0 新权重、不增 wrom/BRAM，但改 golden/ref_int/校准并需 int8 重训）。**→ 不做，直接关闭。**
- **softcap30（等效对照）**：30·tanh(raw/30) 在代理 raw 最大值 8.8（std 1.28）下只命中 |raw|>30 的 0%（>0.8·cap 也 0%，最大压缩 0.25 个 logit 单位）→ 与 control 无差异，符合恒等对照预期。**→ 不做。** 若作为后处理项：cap 值需在 int8 域按部署 logit 量纲（std≈2^15 int 单位）换算，且不重训对部署模型几乎不触发。
- **softcap10（不作架构候选）**：cap 确实剪到（control 权重上 cap10：>cap 0.060%、>0.8cap 0.401%；softcap10 自身 raw max|·|=12.84、mean −2.83、cap 后 std 1.248），但收益归因于 σ 缩小/口径（6.2）；fixed-T 下等价、new acc −0.15 pp、train 更慢。**→ 不排 int8 重训、不改 RTL。**
- **resscale（等效，零 RTL 可折叠）**：α 大幅偏离 1（α_attn 0.637–0.998，α_ffn 1.080–1.646），但 per-layer 标量残差门控**可完全折进 wo/down 输出行**：`x + α_a·(o·Wo) ≡ x + o·(α_a·Wo)`（FFN 的 `down` 同理）→ 函数类与基线相同、不增表达力，α 只是优化动力学重参数化（Adam 逐参数自适应 + 全局 grad-clip 非重参数化不变）；Δbpb 仅 −0.0019/−0.0023（<0.003 门槛、≈seed 噪声量级），acc 不显著。**→ 不做；若有人要复用该训练配方：折叠 α 后推理端与基线完全同构（0 行 RTL、0 新参数、不改导出链/golden）；保留运行时 α 才需 ~20–50 行 + 8 常数。**
- **未跑的备选**：`logitscale`（可学习温度）——eval 的 own-σ 会吸收全局尺度、既有 L2F320 温度实验略差；`embscale`——tied emb 幅度被首层 RMSNorm 吃掉 / 输出侧乘常数被 own-σ 吸收 → 预期 Δ=0，信息量低，未排期。

### 6.4 最终建议（给 lead）

1. 本轮 C 组 **没有任何变体值得做架构 RTL 改动**；`qknorm`、`softcap30`、`softcap10`、`resscale` 全部关闭（负结果/等效，fp32 代理证据方向明确；只有正收益才需 int8 重训验证，而本组没有“固定温度/架构意义上”的正收益）。
2. **口径建议**：后续变体（含其他组）若改动了 logit 尺度/形状，own-σ bpb 变化应配 fixed-T（T=1.0 + val 选 T 或 t≈0.75）复算确认，避免把 σ 效应当收益（模板：`arch_posthoc.py` 的 `temp_sweep`；温度换算 t=σ_own/τ、T\*≈0.54–0.58σ_own）。
3. **可选校准项**（非架构、由 lead 定是否做）：LM-head 后处理单调 tanh 校准可把 own-σ bpb 再降 0.12–0.16（5·tanh((z−2.33)/5)），argmax 不变；风险是 int8 域阈值换算/部署复测，以及“own-σ 口径本身偏乐观”的争议。
4. 产物：`arch_REPORT.md`（最终报告）、`arch_summary.md`、本文件、`_probe_arch.py`、`arch_<variant>.json/.log/.npz/_windows.npz`、`arch_capbind.*`、`arch_posthoc.*`、`arch_report.py`；复现命令见 `arch_REPORT.md` §8。
