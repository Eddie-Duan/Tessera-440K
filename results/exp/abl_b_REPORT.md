# B 组：训练侧便宜实验（15k 消融）报告

> 状态：**完成（2026-12-22 22:45）**。全量执行记录见第 5 节，全量结果见第 6 节，结论与 30k 建议见第 7 节；
> 自动汇总表见 [`abl_b_summary.md`](abl_b_summary.md)（由 `abl_b_summarize.py` 生成）。

## 1. 目的与范围

在 L4F104 15k 消融基线上，用**同配方、同 seed、同评测口径**测试便宜的**训练侧**改动，看能否在不加参数/不加推理开销的前提下改善 int8-deploy 口径的 bpb / acc，并判断哪些值得上 30k 验证。

| 候选 | 变体 | 默认参数 | 说明 |
|---|---|---|---|
| ① weight decay | `--wd` | 0.01 | decoupled AdamW，仅作用于非 emb/非 γ 的矩阵；emb 与 γ 的 wd=0 |
| ② dropout | `--dropout` / `--res-dropout` | 0.1 / 0.0 | embedding 输出 dropout 0.1，仅训练前向；residual dropout 可选（默认 0） |
| ③ cosine LR | `--lr-sched` / `--cosine-frac` | `const_then_cosine` / 0.5 | **基线已是全程 cosine（warmup 500 → 3e-4→3e-5），候选③已含在基线里**；另实现"前段平台 + 后段余弦"作为可选 flag |
| ④ EMA/SWA | `--ema` / `--swa-last` / `--save-last` | `0.997,0.999` / `1500,3000` / 1 | 同一 run 内维护 EMA 影子权重、最后 N 步 SWA、最后一步快照，训练结束后落盘并评测 |

## 2. 实现（`tools/tessera/train.py` + `tools/tessera/train_distill.py`）

`git diff --stat`：`tools/tessera/train.py +13`，`tools/tessera/train_distill.py +162/-2`。全部是新增分支/新增函数，**默认值走原语句**；新 flag 在 `run_distill` 里用 `getattr(args, …, 默认)` 读取，旧 Namespace（`_ablate_fp.py` / `_run_abc_train.py` 的 `base_args`）不传也保持默认。

- **模型（train.py）**：`TessNet.__init__` 增加 `self.drop_p=0.0`、`self.res_drop_p=0.0`；`forward` 里在 `X=rs.sat8(emb[tokens])` 后、`o=lin(att, wo)` 后、`d=lin(h, down)` 后各加 `if self.training and drop_p>0: F.dropout(...)`。默认 0 → 不执行。
- **wd**：`wd>0` 时把参数分两组交给 `AdamW`：decay 组 `weight_decay=wd`，nodecay 组（`emb`、`R.is_gamma` 的 γ）`weight_decay=0`；`wd==0` 时仍用原来的 `AdamW(net.parameters(), lr, betas=(0.9,0.95), weight_decay=0.0)`。
- **LR 调度**：`sched(step)` 默认 `lr_sched=="cosine"` 走原式 `w*(0.1+0.9*0.5*(1+cos(pi*step/steps)))`；`const_then_cosine` 为前 `(1-cosine_frac)` 平台、后段余弦到 0.1×lr；`constant` 为 warmup 后恒定。
- **EMA/SWA**：循环前为每个 EMA decay 拷贝 `state_dict`；每步 `opt.step()` 后 `sh = decay*sh + (1-decay)*w`；`step >= steps-n` 的步累加进 SWA 累加器。训练结束、恢复 best 权重**之前**：EMA → `abl_b_<tag>_<decay>.npz`；SWA → `..._swa<N>.npz`（`sum/n`）；last → `..._last.npz`。落盘用 `save_student_sd`（与 `save_student` 同 ckpt 格式：顶层 `emb` + `R.LAYOUT` 名字），评测走 `load_student(hard=True)`（内部会从权重重新 `recalibrate`；已确认 `recalibrate` 只改标定表、不动权重，故 SWA 跨 recal 边界安全）。
- **meta**：只有非默认配置才追加 `wd/dropout/lr_sched/.../avg_ckpts`，默认 meta 逐键不变。
- **不需要动**：ckpt 格式、teacher、评测代码、数据。

### 默认路径逐位不变验证（实测）

用 `git show HEAD:tools/tessera/{train.py,train_distill.py}` 把改前代码放到临时 shadow 目录（`B_LEGACY_DIR` 环境变量，不改工作区），改前/改后各跑 300 步默认参数（`_run_b_train.py --variant base --steps 300 --paired 0 --evals old --n-boot 200`，seed 20261210，其余同基线配方）：

| 项 | 改前（HEAD） | 改后（当前） |
|---|---|---|
| step 100/200/300 loss | 4.2658 / 3.6779 / 3.5659 | 4.2658 / 3.6779 / 3.5659 |
| val @300 / 最终 val | 5.8907 / 6.6831 | 5.8907 / 6.6831 |
| ckpt sha256 | `4c236db53152cb63…` | `4c236db53152cb63…`（**完全相同**） |
| eval old bpb / acc | 4.35108 / 0.415% | 4.35108 / 0.415% |

产物：`abl_b_base_smoke_pre.*`、`abl_b_base_smoke_post.*`。→ 默认行为逐位不变。

## 3. 评测与统计口径

- 评测：`eval_ckpt_windows`（`_run_b_train.py`）用与 `_ablate_fp.eval_ckpt` 相同的原语复刻 `eval_bpe.eval_stream`：`TD.load_student(ckpt, dev, hard=True)`；`old`=`eval_old_tokens.npy`（100k 字节，n_win 335）、`new`=`eval_new_tokens.npy`（1m 字节，n_win 3350）；seq 128、batch 32；`EV.measure_temp` → `EV.eval_windows`；`acc=win_acc.mean()`，`bpb=mean(win_ce)/(ln2*bytes_per_token)`（等价 total CE/(ln2×total bytes)）；CI 用 `EB.boot_mean`/`EB.boot_ratio`/`EB.ci_of`，n_boot=2000，seed=20261215。
- 曲线：**paired bootstrap**——基线与变体 ckpt 用同一批重采样窗口索引（n_boot=2000，seed=20261215）；`Δbpb = bpb(变体) − bpb(基线)`（**负 = 变体更好**）；`Δacc` 单位 pp；CI 为 2.5%/97.5% 分位；CI 不含 0 才判"显著"。每个全量 run 都会重评一次基线 ckpt，并校验其与 `abl_fp_base.json` 逐位一致。
- 注意：lead 消息里写的基线 acc 20.73% / 24.34% 与 `abl_fp_base.json` 实际值 **17.959% / 20.828%** 不符；本报告一律以 `abl_fp_base.json` 为准（并已用基线的 bpb 2.66522 / 2.54962 对齐确认）。

## 4. Smoke（300 步，仅验证 flag/产物/流程；数字不作效果结论）

| 运行 | old bpb（300 步） | 备注 |
|---|---|---|
| base post | 4.35108 | 与 pre 完全相同；main ckpt = `4c236db5…` |
| wd 0.01 | （eval 被 18:18 GPU 事故打断，ckpt 已存） | 训练正常：loss 4.2664→3.6721→3.5922；分组 decay 28 张量/323,584 参、nodecay 9 张量/66,560 参 |
| dropout 0.1 | 4.37102 | 训练正常：loss 4.2446→3.7266→3.6147 |
| ema | main 4.35108（=last=base）；EMA0.997 4.19817；EMA0.999 4.37583；SWA150 4.86175；SWA300 4.13066 | 产物/JSON/meta 均正确；300 步时 EMA0.999 几乎停在初始化附近，SWA 覆盖高 LR 段（4.86 偏差属预期，不代表 15k 末段低 LR 行为） |

## 5. 全量方案与实际执行

### 5.1 计划

- 命令（仓库根目录；`--steps 15000` 默认；每次运行自动做 paired 基线重评）：
  - `python -X utf8 results/exp/_run_b_train.py --variant ema --steps 15000`（`--ema 0.997,0.999 --swa-last 1500,3000 --save-last 1`；脚本内 `--variant ema` 自动带这些默认）
  - `python -X utf8 results/exp/_run_b_train.py --variant wd --steps 15000`（`--wd 0.01`）
  - `python -X utf8 results/exp/_run_b_train.py --variant dropout --steps 15000`（`--dropout 0.1`；**未跑全量**）
- 单 run 耗时：训练 ≈62min（smoke 实测 3.5–4.4 it/s，与基线 4.1 it/s 同量级）+ 评测：old ~4s、new ~30–40s、每 ckpt ≈40s；ema run 共 6 个 ckpt（main 若与基线 sha 相同则复用基线评测，否则重评）+ 基线重评，约 66–70min。
- 期望的强校验：ema run 不改训练轨迹 → 其 main(best-val) ckpt sha256 应等于基线 `dba67090…`；若相同，driver 直接复用基线评测（`main_equals_base_ckpt=true`），`Δmain=0`。

### 5.2 实际执行记录（2026-12-22）

- **20:22:53 第一轮起跑（白跑 1100 步）**：ema + wd 两并发。起跑时 GPU used 510MiB / free 7382MiB；step 100 @21.3s（4.7 it/s）、step 1100 @208s（5.3 it/s）看着正常。**20:26:41 两个 run 同时卡死**（ema 停在 step 1100 / val@1000 loss 5.0346 之后；wd 停在 step 1100 / val@1000 loss 4.5442 之后），之后 67 分钟日志零增长。进程仍存活但 WS=1MB、thr=1、CPU 各空转 1 核、GPU util 0%。同刻 arch-probe 的 2 个 worker（20:26:49、20:29:35 起）也冻住。事后定位为 **Windows 系统 commit 耗尽**（RAM 15.7GB；20:48 实测 RAM free 0.17GB / commit free 0.16GB；vivado 构建 ~7GB commit + 4 个训练进程把 commit 挤爆），**不是显存**（GPU free 始终 ~4.5GB）。两进程后来成无法回收的僵尸（各占 4.28GB commit + ~1.1GB GPU 上下文）；`Stop-Process`/`taskkill` 报 "no running instance" 却无效，最终由 lead 用 WMI `Invoke-CimMethod -MethodName Terminate` 清掉（commit free 5.21→12.72GB、GPU used 1247MiB）。
- **21:35:17 第二次起跑 ema（失败）**：重启 ema 单跑，**21:35:37 在第一步 `clip_grad_norm_` 处 `torch.AcceleratorError: CUDA error: out of memory`**（traceback 见 `abl_b_ema.stdout.log` 的旧内容已被 22:33 的成功 run 覆盖，此处以当时读到的为准；当时 arch-probe 的 control/qknorm 两个 15k 以 `--force-mem` 在跑、val 时瞬时大分配，且两僵尸仍占 8.6GB commit）。教训：起跑前同时看 **GPU free 与 commit free（`(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory`，<3GB 危险）**。
- **21:41:03 第三次起跑 ema（成功）**：僵尸清掉后（commit free 12.36GB、GPU free 6644MiB）单跑起 ema。训练 21:41:03→22:33:04（`train done wall=3113.0s`；`15000 步 / 3104s`，4.8–5.3 it/s）；评测 22:33:04→22:36:55（基线重评 + main 复用 + 4 个 avg ckpt），exit 0，`abl_b_ema.json` 16286B。
- **21:51:19 起跑 wd（成功）**：arch control 结束（virtFree 12.06GB）后加起 wd。训练 21:51:19→22:42:5x（`train done wall=3059.7s`，4.7–4.8 it/s；期间 arch softcap30 同跑三进程，后段 2 进程）；评测 ~50s（基线重评 + main），22:43:39 exit 0，`abl_b_wd.json` 5926B。
- 全量跑期间系统状态：virtFree 4.3–10.1GB、RAM free 0.4–1.7GB、GPU used 2.2–2.9GB / free ~5GB / util 90–97%，**无 OOM、无卡死**。速度实测：3 进程（ema+wd+arch 1 个）时每 run ~4.7–4.9 it/s，2 进程 4.8–5.3 it/s，单跑 5.3 it/s（并非预估的 9 it/s；单跑时 arch 的 2 个 probe 在跑则是 4.1–4.2 it/s）。
- **dropout 全量未跑**：lead 22:05 裁决——22:45 前 ema+wd 未全完成则 dropout 只报 smoke（实际 ema+wd 全部 eval 完 22:43:39，窗口不足；且 arch softcap30/resscale 在共享 GPU）。cosine 已含基线（第 1 节）。

## 6. 全量结果

全量 run 配置：`ema` = `--ema 0.997,0.999 --swa-last 1500,3000 --save-last 1`；`wd` = `--wd 0.01`；其余同基线配方；每个 run 的基线重评与 `abl_fp_base.json` **逐位一致** ✓（`base_eval_reproduces_json`）；配对 bootstrap n_boot=2000、seed=20261215，Δ=变体−基线（负=更好）。自动表见 [`abl_b_summary.md`](abl_b_summary.md)。

### 6.1 old / new bpb + acc（hard=True deploy 口径）

| 变体/权重 | old bpb [95%CI] | Δold bpb [95%CI] | old acc% [95%CI] | Δold acc pp | new bpb [95%CI] | Δnew bpb [95%CI] | new acc% [95%CI] | Δnew acc pp | 判定 old/new |
|---|---|---|---|---|---|---|---|---|---|
| base（best-val） | 2.66522 [2.64660, 2.68330] | — | 17.959 [17.570, 18.380] | — | 2.54962 [2.54400, 2.55530] | — | 20.828 [20.690, 20.970] | — | 基线 |
| **ema:0.997** | **2.64219** [2.62340, 2.65990] | **−0.02303** [−0.02504, −0.02112]（−0.86%） | **18.358** [17.970, 18.740] | **+0.399** [+0.156, +0.627] | **2.52521** [2.51950, 2.53090] | **−0.02442** [−0.02506, −0.02380]（−0.96%） | **21.374** [21.240, 21.520] | **+0.546** [+0.459, +0.626] | **显著更好 / 显著更好** |
| ema:0.999 | 2.66640 [2.64750, 2.68420] | +0.00118 [−0.00091, +0.00325]（+0.04%） | 17.551 [17.150, 17.980] | −0.408 [−0.667, −0.138] | 2.55172 [2.54610, 2.55740] | +0.00209 [+0.00138, +0.00283]（+0.08%） | 20.640 [20.510, 20.770] | −0.188 [−0.277, −0.100] | 无显著差异 / 显著更差 |
| ema swa:1500 | 2.65679 [2.63840, 2.67440] | −0.00842 [−0.01073, −0.00626]（−0.32%） | 17.738 [17.340, 18.140] | −0.222 [−0.462, +0.023] | 2.53934 [2.53370, 2.54500] | −0.01029 [−0.01095, −0.00960]（−0.40%） | 20.998 [20.860, 21.130] | +0.170 [+0.084, +0.253] | 显著更好 / 显著更好 |
| ema swa:3000 | 2.65541 [2.63700, 2.67280] | −0.00981 [−0.01192, −0.00770]（−0.37%） | 17.838 [17.450, 18.250] | −0.121 [−0.378, +0.117] | 2.54349 [2.53800, 2.54920] | −0.00614 [−0.00680, −0.00548]（−0.24%） | 20.967 [20.830, 21.100] | +0.139 [+0.049, +0.220] | 显著更好 / 显著更好 |
| ema last:0（末步权重，不选 best） | 2.67307 [2.65480, 2.69060] | +0.00785 [+0.00556, +0.01021]（+0.29%） | 17.505 [17.090, 17.930] | −0.455 [−0.718, −0.191] | 2.55714 [2.55150, 2.56280] | +0.00751 [+0.00677, +0.00825]（+0.29%） | 20.507 [20.360, 20.650] | −0.321 [−0.407, −0.233] | 显著更差 / 显著更差 |
| **wd=0.01**（best-val） | **2.66271** [2.64390, 2.68090] | **−0.00251** [−0.00534, +0.00014]（−0.09%） | **17.418** [17.020, 17.830] | **−0.541** [−0.816, −0.266] | **2.54323** [2.53760, 2.54880] | **−0.00639** [−0.00733, −0.00551]（−0.25%） | **20.898** [20.760, 21.040] | **+0.070** [−0.029, +0.170] | 无显著差异 / 显著更好 |

说明：Δbpb 负=变体更好；Δacc 正=变体更好；CI 不含 0 → 显著。`P(Δbpb<0)`：ema:0.997 old/new 均 1.000；wd old 0.966、new 1.000；swa 均 1.000；ema:0.999 old 0.63（不显著）、new ~0；last 均 ~0。

### 6.2 关键事实与校验

- **ema run 的 main(best-val) ckpt 与基线逐位相同**：sha256 `dba6709028ebc40c529638c100a50a9e3449858db8268f2efe97860127482c89`（`main_equals_base_ckpt=true`，driver 复用基线评测 → Δmain=0）→ 证明 EMA/SWA 投影不改变训练轨迹，差异全部来自权重平均本身。训练 val：best loss 3.8310 / acc 21.44%（`[distill]`），15000 步 / 3104s。
- **ema 影子权重/快照**（`tools/tessera/bpe/abl_b_ema_*.npz`，sha256 前 16 位）：`_997` `dccc1e8bf537bd33…`、`_999` `0a26acbbe8bfeb61…`、`_swa1500` `c2b5cf9144ed19e6…`、`_swa3000` `6ccef24e87aa35fa…`、`_last` `a88c59fd9a2f096b…`；均经 `load_student(hard=True)` 重标定后评测。
- **wd run**：ckpt `abl_b_wd.npz` sha256 `80321b99ce52af111569ce62ca777fa0f4f827b7d18b94be90f2c1b219841948`；训练 val：best loss 3.8469 / acc 21.31%；val@5000 4.1838/15.38%、@10000?、@14000 4.2607/15.01%、@14500 3.8963/20.87%（best 3.8628）。分组：decay 28 张量 323,584 参 / nodecay 9 张量 66,560 参。
- wd 的 old 口径 bpb 降幅（−0.0025，CI 跨 0）不显著且 old acc **显著降 0.541pp**；new 口径 bpb 显著降 −0.00639（−0.25%）但 new acc +0.070pp 不显著 → **old/new 不一致、且伴随 old acc 损失**，收益主要是"置信度/校准"而非准确率。
- 末步权重（last）比 best-val 差 +0.0079/+0.0075 bpb（显著）→ 15k 末段权重仍在震荡，`best-val 选择`本身贡献 ~0.008 bpb；EMA 0.997 相对 best-val 的增益是在此之上的额外 +0.023/+0.024 bpb。
- 对照量级：15k 基线 2.66522 / 2.54962；EMA 0.997 → 2.64219 / 2.52521。EMA 0.997 的有效平均窗口 ≈ 1/(1−0.997) = 333 步；0.999 ≈ 1000 步。

## 7. 结论与 30k 建议

1. **EMA(0.997) 是 B 组唯一明确、稳定、零推理成本的赢家**：old bpb −0.02303（−0.86%）CI [−0.02504, −0.02112]，old acc +0.399pp [+0.156, +0.627]；new bpb −0.02442（−0.96%）CI [−0.02506, −0.02380]，new acc +0.546pp [+0.459, +0.626]。bpb 与 acc 同向改善、CI 远离 0、P(Δbpb<0)=1.000，old/new 一致。**建议上 30k 验证：EMA 0.997（并小扫 0.995 / 0.998）。** 部署：只需把最终权重换成 EMA 影子权重（同 ckpt 格式、同 int8 重标定/导出流程），**推理零额外开销、不改 RTL/评测**；训练侧每步 O(params) lerp（可忽略）。注意 0.997 在 15k 是 333 步窗口；30k 时窗口绝对长度不变（相对更短），也可试 0.998（500 步）或按步数缩放 decay。
2. **SWA（末 1500/3000 步平均）也显著小赢**：old −0.0084/−0.0098、new −0.0103/−0.0061 bpb，但只有 EMA 0.997 的 ~1/3–1/2，且 old acc 略降（−0.22/−0.12pp，不显著）。可作为"不想每步维护 EMA"的简化替代（只在最后 N 步累加），但优先 EMA 0.997。
3. **wd=0.01（仅非 emb/γ 矩阵）收益边际且不一致**：new bpb −0.00639 显著，但 old bpb −0.00251 CI 跨 0、old acc −0.541pp 显著更差、new acc +0.070pp 不显著 → **不建议优先上 30k**；若要再试，可扫 wd（0.003/0.03）或与 EMA 组合（未测）。
4. **不要用**：EMA 0.999（old 不显著、new 显著更差、acc 降）与 last-step 权重（显著更差 +0.008 bpb）→ 保留 best-val 选择。
5. **cosine LR**：基线已是 warmup 500 → cosine 3e-4→3e-5 全程；候选③已含在基线里，`const_then_cosine` 仅实现未跑全量。
6. **dropout 只有 smoke**（300 步 old bpb 4.37102 vs base 4.35108，Δ+0.02；仅验证 flag/产物/流程，数字不作效果结论）→ 未测，如需可另排 15k（约 50min 单跑）。
7. **30k 优先序**：① ema 0.997（+0.995/0.998 小扫，成本=1–3 个 run，直接出权重）→ ② 可选 ema+wd 组合（若想再压 new bpb）→ ③ dropout 视时间。**不要**把 30k 预算花在 ema 0.999 / last-step 上。

## 8. 产物

- 驱动：`results/exp/_run_b_train.py`；汇总：`results/exp/abl_b_summarize.py` → `abl_b_summary.md`
- 全量 JSON/日志：`results/exp/abl_b_ema.json`（16286B）+ `abl_b_ema.log` + `abl_b_ema.stdout.log`；`results/exp/abl_b_wd.json`（5926B）+ `abl_b_wd.log` + `abl_b_wd.stdout.log`
- 全量 ckpt：`tools/tessera/bpe/abl_b_ema.npz`（= best-val；sha `dba67090…`）+ `abl_b_ema_997.npz` / `_999.npz` / `_swa1500.npz` / `_swa3000.npz` / `_last.npz`；`tools/tessera/bpe/abl_b_wd.npz`（sha `80321b99…`）
- Smoke/验证：`results/exp/abl_b_{base_smoke_pre,base_smoke_post,wd_smoke,dropout_smoke,ema_smoke}.*`、`abl_b_ema_smoke_swa.json`、`tools/tessera/bpe/abl_b_*_smoke*.npz`
- 代码改动：`tools/tessera/train.py`（+13）、`tools/tessera/train_distill.py`（+162/−2）（未 commit；默认行为逐位不变，见第 2 节）
- 报告：`results/exp/abl_b_REPORT.md`（本文件）、`results/exp/abl_b_summary.md`（自动生成）

## 9. 局限

- 单 seed（20261210）；paired bootstrap 只反映评测窗口抽样不确定性，不反映训练随机性；小 Δ 需 30k/多 seed 复核。
- 15k 结论外推到 30k 需谨慎（LR 末尾 10%、EMA 有效窗口随 steps 变化；0.997@15k ≈ 333 步）。
- **dropout 未跑全量**（只 300 步 smoke，数字不可当效果证据）；wd 只测了 0.01 一个点；`const_then_cosine`、EMA+wd 组合未测。
- 20:22 第一轮因系统 commit 耗尽白跑（见 5.2）；全量数据来自 21:41:03 起的成功 run（同 seed/配方，单 run 独立进程）。
- 300 步 smoke 的 EMA/SWA 数字不可当效果证据。
