# B 组：训练侧便宜实验（15k 消融）报告

> 状态：**草稿（2026-12-22 18:35，全量训练前的离线版本）**。全量结果、结论见第 6/7 节，待 GPU 恢复后回填；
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

## 5. 全量方案

- 命令（仓库根目录；`--steps 15000` 默认；每次运行自动做 paired 基线重评）：
  - `python -X utf8 results/exp/_run_b_train.py --variant ema --steps 15000`
  - `python -X utf8 results/exp/_run_b_train.py --variant wd --steps 15000`
  - `python -X utf8 results/exp/_run_b_train.py --variant dropout --steps 15000`
- 顺序：等 A 组 30k 完成 → `nvidia-smi` 确认 free≥4.5GB → 先 **ema + wd 并行**（各约 2GB，lead 已批准），dropout 视剩余时间。
- 单 run 耗时：训练 ≈62min（smoke 实测 3.5–4.4 it/s，与基线 4.1 it/s 同量级）+ 评测：old ~4s、new ~30–40s、每 ckpt ≈40s；ema run 共 6 个 ckpt（main 若与基线 sha 相同则复用基线评测，否则重评）+ 基线重评，约 66–70min。
- 期望的强校验：ema run 不改训练轨迹 → 其 main(best-val) ckpt sha256 应等于基线 `dba67090…`；若相同，driver 直接复用基线评测（`main_equals_base_ckpt=true`），`Δmain=0`。

## 6. 全量结果

（待填：见 `abl_b_summary.md` / 各 `abl_b_<variant>.json`）

## 7. 结论与 30k 建议

（待填）

## 8. 产物

- 驱动：`results/exp/_run_b_train.py`；汇总：`results/exp/abl_b_summarize.py` → `abl_b_summary.md`
- 全量：`results/exp/abl_b_{ema,wd,dropout}.json` + `.log`；ckpt `tools/tessera/bpe/abl_b_{ema,wd,dropout}.npz` 及 `abl_b_ema_{997,999,swa1500,swa3000,last}.npz`；`abl_b_ema_swa.json`（SWA 汇总）
- Smoke/验证：`results/exp/abl_b_{base_smoke_pre,base_smoke_post,wd_smoke,dropout_smoke,ema_smoke}.*`、`tools/tessera/bpe/abl_b_*_smoke*.npz`
- 代码改动：`tools/tessera/train.py`、`tools/tessera/train_distill.py`（未 commit；默认行为不变，见第 2 节）

## 9. 局限

- 单 seed（20261210）；paired bootstrap 只反映评测窗口抽样不确定性，不反映训练随机性；小 Δ 需 30k/多 seed 复核。
- 15k 结论外推到 30k 需谨慎（LR 末尾 10%、EMA 有效窗口随 steps 变化）。
- 300 步 smoke 的 EMA/SWA 数字不可当效果证据。
