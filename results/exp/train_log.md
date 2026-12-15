# train-exp 实验日志（agent: train / task-3）

统一配置（除标注外）：学生 `TessNet(hard=False)`（393,728 参数，int4 权重 STE、hard=False 训练）；
教师 `tools/tessera/teacher.npz`（v1, 10.8M）；`T=1.0`、`alpha=0.5`、`lr 3e-4`、`warmup 500`、
`recal 250`、`--phase float`、`--seed 20261210`、`--val-every 500`、`--device cuda`。

脚本：`tools/tessera/train_distill.py distill`（未修改生产逻辑）。
产物目录：`tools/tessera/exp/`；日志：`results/exp/*.log`。

## 0. Smoke（300 步，seq64×batch64，corpus_en）

命令（在仓库根 `Tessera-440K/` 下）：
```
.\.venv_gpu\Scripts\python.exe tools\tessera\train_distill.py distill ^
  --data tools\tessera\data\corpus_en.txt --seq 64 --batch 64 --steps 300 ^
  --lr 3e-4 --warmup 500 --recal 250 --val-every 500 --phase float ^
  --T 1.0 --alpha 0.5 --device cuda --teacher tools\tessera\teacher.npz ^
  --out tools\tessera\exp\smoke.npz --seed 20261210
```

结果（`results/exp/smoke.log`，产物 `tools/tessera/exp/smoke.npz`）：
- 启动/数据/标定 ~5 s；训练 300 步 **19.0 s（15.9 it/s 末尾，均值 ~15.8 it/s）**；总墙钟 ~39 s
- 显存：GPU 总 8151 MiB，训练前空闲 99 MiB；见下方 S0 进程峰值记录
- `[val @ 300] loss 2.8737 acc 28.81%`；末次 `best val loss 2.8713 acc 29.09%`
- 结论：命令可跑，`--data/--out/--teacher` 均可指向实验目录，不触碰生产权重；`--recal 250` 生效（`SH_ADD extra=1→2`）。
- 显存：S0 期间 `nvidia-smi` 实测 **峰值 ~1151 MiB / 8151 MiB**（与 bpe `_bench.py` 并发；8 GB 卡余量很大，全程无 OOM、无降速）。

## 1. 8k 步筛选（4096 token/步；seq64×batch64 或 seq128×batch32）

数据：S0/S1 用 `tools/tessera/data/corpus_en.txt`（21,501,242 B）；S2/S3 用 `tools/tessera/data/corpus_v2_train.txt`（67,559,820 B，data 任务 FINAL）。
内部 val 口径（train_distill 自带，非最终排名）：各数据文件末 100,000 B，8-batch（`va_b[:8]`，seed1234）每个 `[val]` 行；末行 `best val loss` 是 best ckpt 在 24-batch 上的内部值。**排名以 eval 的 eval_v2 leaderboard 为准**。

| run | seq×batch | 数据 | 步数 | 墙钟 | it/s | best `[val]`(8-batch) | 末次 `best val`(24-batch) | 产物 | 日志 |
|---|---|---|---|---:|---:|---|---|---|---|
| S0 (control) | 64×64 | corpus_en | 8000 | 515.7 s | 15.5 | loss 2.3691 @6500 / acc 42.66% | loss 2.4631 / acc 41.20% | `tools/tessera/exp/S0.npz` | `results/exp/S0.log` |
| S1 | 128×32 | corpus_en | 8000 | 542.1 s（重跑，单跑） | 15.1 | loss 2.3856 @6500 / acc 42.21% | loss 2.4981 / acc 38.98% | `tools/tessera/exp/S1.npz`（sha256:2DF75532C4F9BEE8…） | `results/exp/S1.log` |
| S2 | 64×64 | corpus_v2_train | 8000 | **551.2 s**（重跑，单跑） | 14.5 | loss 2.4019 @6500 / acc 40.92% | loss 2.4345 / acc 40.43% | `tools/tessera/exp/S2.npz`（sha256:CACF254C2601B708…） | `results/exp/S2.log` |
| S3 | 128×32 | corpus_v2_train | 8000 | **474.8 s** | 16.9 | loss 2.4051 @7500 / acc 41.08% | loss 2.4328 / acc 40.87% | `tools/tessera/exp/S3.npz`（sha256:0E5217C13E1973B5…） | `results/exp/S3.log` |

S3 完整 `[val]` 曲线（`results/exp/S3.log`）：500 3.0797/23.57% → 1000 2.6269/30.57% → 1500 2.6118/34.74% → 2000 2.5236/38.42% → 2500 2.5188/39.58% → 3000 2.5349/39.36% → 3500 2.4924/39.74% → 4000 2.4637/39.47% → 4500 2.4701/39.97% → 5000 2.4799/40.82% → 5500 2.4569/40.31% → 6000 2.4482/41.06% → 6500 2.4518/40.72% → 7000 2.4323/41.06% → 7500 **2.4051/41.08%** → 8000 2.4315/40.88%。best ckpt = @7500；末次 24-batch 内部值 2.4328/40.87%。

### 1.2 新尺排名（eval-v2 leaderboard：hard=True int4 部署口径，old100k + new1m，acc% [bootstrap 95% CI]；来源 eval 消息）

| ckpt（配置） | old64 | old128 | new64 | new128 |
|---|---|---|---|---|
| v16 `trained_distill`（30k, seq64, corpus_en，docs/65_distill.md:112） | 43.859 [43.552,44.196] | 42.784 [42.469,43.130] | 44.289 [44.184,44.400] | 43.264 |
| **S3**（seq128, corpus_v2, 8k） | 42.496 [42.185,42.841] | **42.749** [42.426,43.080] | 42.427 [42.317,42.529] | **42.717** [42.613,42.833] |
| S0（seq64, corpus_en, 8k） | 42.473 [42.157,42.804] | 41.345 [41.035,41.686] | 42.430 [42.317,42.533] | 41.330 [41.229,41.435] |
| S2（seq64, corpus_v2, 8k） | 42.413 [42.100,42.745] | 41.009 [40.663,41.360] | 42.520 [42.415,42.619] | 41.282 [41.188,41.381] |
| S1（seq128, corpus_en, 8k） | 42.067 [41.775,42.395] | 42.245 [41.935,42.591] | 41.937 [41.833,42.046] | 42.214 [42.100,42.332] |

关键配对差（Δ=后−前，95% CI，全部 P 存 `results/eval_v2/results.json`）：
- S1→S3（同 seq128，en→v2 数据效应）：old64 +0.428 [+0.232,+0.615]、old128 **+0.504 [+0.306,+0.694]**、new64 +0.490 [+0.425,+0.555]、new128 **+0.503 [+0.443,+0.565]**；ΔCE_uni 四格全负（−0.003..−0.007 显著变好）→ **seq128 训练下 corpus_v2 明确优**。
- S2→S3（同 v2，训练 seq64→seq128）：old64 +0.083 [−0.124,+0.300] ns、old128 **+1.740 [+1.533,+1.964]**、new64 −0.093 [−0.166,−0.019]、new128 **+1.435 [+1.366,+1.512]** → seq128 训练在 seq128 口径大幅赢、seq64 口径基本打平。
- S0→S2（同 seq64，en→v2）：old64 −0.060 ns、new64 +0.090 [+0.028,+0.157]、old128 −0.336 [−0.548,−0.103]、new128 −0.047 ns；ΔCE_uni 四格全正（变差）→ 8k/seq64 下数据效应 acc 互换、S0 的 CE 略好。
- S3−v16：old64 −1.363、old128 **−0.035 [−0.265,+0.185] ns**、new64 −1.863、new128 −0.546 → 8k 已摸到 v16 的 old128。
- eval 推荐 30k 跑 **S3 配置**（seq128 训练在 8k 时 seq64 口径与 seq64 训练打平，而 seq128 口径 +0.5~+1.7 pt 且 CE 最好；v2 在 seq128 下显著更好、30k 时重复率更低；同 token 预算 122.9M 与 v16 30k 对齐）。
- 备注：S0/S1/S2/S3 的 ckpt 为 best-val（S0/S1/S2 @6500、S3 @7500）而非末步。

S0 命令：
```
.\.venv_gpu\Scripts\python.exe tools\tessera\train_distill.py distill ^
  --data tools\tessera\data\corpus_en.txt --seq 64 --batch 64 --steps 8000 ^
  --lr 3e-4 --warmup 500 --recal 250 --val-every 500 --phase float ^
  --T 1.0 --alpha 0.5 --device cuda --teacher tools\tessera\teacher.npz ^
  --out tools\tessera\exp\S0.npz --seed 20261210
```

S0 完整 `[val]` 曲线（`results/exp/S0.log`）：500 3.0230/25.65% → 1000 2.7449/26.12% → 1500 2.4838/39.43% → 2000 2.5141/40.36% → 2500 2.4229/41.47% → 3000 2.4545/41.59% → 3500 2.4097/42.46% → 4000 2.4224/42.06% → 4500 2.4021/42.07% → 5000 2.4252/42.30% → 5500 2.4028/41.97% → 6000 2.4099/41.94% → 6500 **2.3691/42.66%** → 7000 2.3730/43.06% → 7500 2.3992/42.57% → 8000 2.3782/43.18%。best ckpt = @6500（loss 最低）。

### 1.1 中途事故与处理（重要，已实测归因）

- **并发 OOM（17:28:36）**：S1（seq128×b32）与 S2（seq64×b64, corpus_v2）曾尝试与 bpe 的 `exp_bpe.py teacher` 三方并发；两者同时在 `loss.backward()` 报 `torch.AcceleratorError: CUDA error: out of memory` 退出（S1 到 step 2000、S2 到 step 700；当时 GPU 总占用 ~3.8 GB / 8.1 GB，但**系统可用 RAM 仅 ~1.1 GB**）。
  归因：不是单进程显存不够，而是**宿主 RAM 紧张**（bpe teacher + 2 个训练进程 + 其他 agent 进程）导致 CUDA 分配失败。处理：**train 队列改回串行**（不再与自身并发；bpe 并发可接受，但总进程数保持 ≤2 个重量级），重跑 S1、S2。S2 的 500 步部分 ckpt 已删除（重跑覆盖）。
- **val@500 崩（已知坑 docs §5.9）**：S1/S2 在 `[recal @ 500] SH_ADD extra=3` 后 `[val @ 500]` 掉到 ~2%（S1 4.93/2.10%、S2 5.23/2.28%），下一个 `extra=2` recal 后恢复；**不是模型坏**，只影响该步 val 与“best”选择（S2 首次保存的 500 步 ckpt 因此是坏的，已删）。评测以 eval-v2 部署口径为准。
- S1 单独跑速度：前 500 步 22 it/s，bpe student 30k 于 ~17:33 启动后降到 ~15.1 it/s（整跑均值 15.1 it/s）；seq128×b32 与 seq64×b64 同为 4096 token/步，单跑时 seq128×b32 更快（batch 元素减半）；GPU 总占用（含 bpe）~1.7 GB。
- S2 完整 `[val]` 曲线（`results/exp/S2.log`，内部 val=corpus_v2 尾 100k）：500 5.2343/2.28%(extra=3) → 1000 2.6132/31.32%(extra=3) → 1500 2.9039/27.79% → 2000 2.5184/37.98% → 2500 2.7638/32.60% → 3000 2.4883/39.09% → 3500 2.4772/39.41% → 4000 2.4289/40.45% → 4500 2.4844/40.30% → 5000 2.4498/39.79% → 5500 2.4053/40.03% → 6000 2.4756/41.05% → 6500 **2.4019/40.92%** → 7000 2.4033/41.13% → 7500 2.4200/41.22% → 8000 2.4053/41.41%。best ckpt = @6500；末次 24-batch 内部值 2.4345/40.43%。注意 S2 在 500–1000 步连续 extra=3（S1 只 500 步），500 步坏 ckpt 已被后续 best 覆盖。
- S1 完整 `[val]` 曲线（`results/exp/S1.log`）：500 4.9288/2.10%(extra=3 崩) → 1000 2.7814/27.63%(extra=3) → 1500 2.5217/37.86% → 2000 2.4932/39.08% → 2500 2.5451/39.85% → 3000 2.4876/41.20% → 3500 2.4448/41.63% → 4000 2.4793/40.66% → 4500 2.4696/41.36% → 5000 2.4553/41.45% → 5500 2.4466/41.35% → 6000 2.4407/41.44% → 6500 **2.3856/42.21%** → 7000 2.4365/41.73% → 7500 2.4138/42.76% → 8000 2.3958/42.62%。best ckpt = @6500（loss 最低）；末次 24-batch 内部值 2.4981/38.98%。

## 2. 30k 满跑（按 eval 推荐选 S3 配置；18:00:45 启动）

配置：seq128×batch32（4096 token/步，30k 步 = 122.9M token，与 v16 30k 的 token 预算对齐），`corpus_v2_train.txt`，其余同筛选（teacher.npz、T=1.0、alpha=0.5、lr 3e-4、warmup 500、recal 250、phase float、seed 20261210、val-every 500）。
命令：
```
.\.venv_gpu\Scripts\python.exe tools\tessera\train_distill.py distill ^
  --data tools\tessera\data\corpus_v2_train.txt --seq 128 --batch 32 --steps 30000 ^
  --lr 3e-4 --warmup 500 --recal 250 --val-every 500 --phase float ^
  --T 1.0 --alpha 0.5 --device cuda --teacher tools\tessera\teacher.npz ^
  --out tools\tessera\exp\best_S3_30k.npz --seed 20261210
```
日志 `results/exp/best_S3_30k.log`；产物 `tools/tessera/exp/best_S3_30k.npz`（best-val ckpt，按 val loss 最低保存）；跑完通知 eval 复评（old100k+new1m × seq64/128 + 配对 v16→best、S3→best）。

### 2.1 首跑崩溃与重启（18:02:16 崩 → 18:05 重启）

- **首跑（18:00:45–18:02:16）在 step ~1750 崩**：`torch.AcceleratorError: CUDA error: out of memory`，栈在 `train_distill.py:422 run_distill` 的 `loss.backward()`；当时 GPU 总占用实测仅 85 MiB 空闲（无训练并发）——**外部占卡**：bpe 代理 18:01–18:02:33 在 GPU 上跑生成（`results/bpe/gen.json` 18:02:19、`gen_ngen48.json` 18:02:33），18:03:45 跑完 teacher eval；S3.npz 同配置（seq128×b32）跑满 8000 步 474.8s 无 OOM，可证配置/显存本身没问题。首跑日志留存 `results/exp/best_S3_30k_crash_1802.log`；1500 步部分 ckpt（`best_S3_30k.npz`，val 2.6003/35.58%）已删除，eval 未评它。
- **重启（18:05:00）**：同命令同 seed 从 0 重跑，出 `results/exp/best_S3_30k.log`；无并发时 **~18.4 it/s**（比 8k 筛选期 16.9 it/s 快），30k 预计 ~1630 s ≈ 27 min → ETA ~18:33。崩溃前后均无生产文件被触碰。

## 3. 数据文件 sha256（评测/训练口径）

- `tools/tessera/data/corpus_v2_train.txt`（S2/S3/best 训练数据）：`5b093364ff985e5628f50c7edfdc6d52c46f9e1dc77c6189acbcf1fc002121c1`（67,559,820 B）
- `tools/tessera/data/corpus_en.txt`（S0/S1 训练数据）：`f98430c348c38d1d9fe824be12277910763e87739f2af2462c88ba941d01ba26`（21,501,242 B）
- `tools/tessera/data/eval_new_1m.bin`：`ea5ee5f1b92098a6916ec203abbd64659b0c236347bb774eb6233137b9a3a7b7`
- `tools/tessera/data/eval_old_100k.bin`：`8be97b618c91b921ccbfa58fdbfb7a6800ad5329fe546fec6cf1e3a45db17901`
- 注：`corpus_v2_train.txt` 尾 100k 为 66 本新书中的最后 100k 字节（内部 val 用），非评测集；新尺评测集为 `eval_new_1m.bin`（5 本留出书，与训练数据 disjoint，data 任务已核）。

## 4. best_S3_30k 最终化记录（18:34:00 落盘）

- 产物：`tools/tessera/exp/best_S3_30k.npz`（1,579,544 B，mtime 2026-12-15 18:34:00）；**sha256=`785e8cbc2e7480862eee93cb15fb58b7bac37f9820090193120e6d8ba86c97d0`**
- 配置 meta（`results/exp/best_S3_30k.log` 末行 JSON 同款）：seq 128 / batch 32 / steps 30000 / **1729.4 s**（17.3 it/s，无并发期；含 QQ GPU 进程干扰，前期 18.4–19.9 it/s）/ lr 3e-4 / warmup 500 / recal 250 / T=1.0 / alpha=0.5 / data `corpus_v2_train.txt`（sha 5b093364…，67,559,820 B）/ teacher `teacher.npz` / seed 20261210 / lscale 31235.4 / tscale 5.448215。
- **best-val ckpt = @27500**（按 val loss 最低保存；内部 8-batch val **2.4010 / 41.16%**）；末步 @30000 内部 val 2.4293/41.27%；最终 24-batch 内部值 **2.4454 / 40.95%**（T=1 裸 logits），`[distill] best val loss 2.4454 acc 40.95%`。
- 30k 完整 `[val]` 曲线（`results/exp/best_S3_30k.log`，内部 val=corpus_v2 尾 100k，8-batch）：500 4.8815/2.13%(extra=3) → 1000 2.6436/31.11% → 1500 2.6003/35.58% → 2000 2.5967/36.41% → 2500 2.5817/38.03% → 3000 2.6078/37.33% → 3500 2.8235/30.58% → 4000 2.5699/38.27% → 4500 2.7623/32.68% → 5000 2.5132/39.37% → 5500 2.6343/34.91% → 6000 2.5113/39.12% → 6500 2.5283/37.81% → 7000 2.5233/39.58% → 7500 2.4940/38.57% → 8000 2.6493/35.39% → 8500 2.4743/39.34% → 9000 2.5008/39.45% → 9500 2.4845/39.74% → 10000 2.4799/39.54% → 10500 2.5545/36.60% → 11000 2.4398/40.08% → 11500 2.4518/40.49% → 12000 2.4495/40.20% → 12500 2.4119/40.72% → 13000 2.4586/40.28% → 13500 2.4640/39.99% → 14000 2.4597/40.50% → 14500 2.4420/40.56% → 15000 2.4584/40.53% → 15500 2.4387/40.85% → 16000 2.4455/40.69% → 16500 2.4245/40.59% → 17000 2.4515/40.36% → 17500 2.4532/40.47% → 18000 2.4553/40.91% → 18500 2.4651/40.50% → 19000 2.5047/39.91% → 19500 2.4579/40.12% → 20000 2.4193/40.59% → 20500 2.4709/40.33% → 21000 2.4619/40.21% → 21500 2.4328/40.73% → 22000 2.4689/41.09% → 22500 2.4159/40.31% → 23000 2.4708/40.62% → 23500 2.4569/40.60% → 24000 2.4311/40.84% → 24500 2.4467/40.34% → 25000 2.4637/40.84% → 25500 2.4753/40.64% → 26000 2.4625/40.70% → 26500 2.4077/40.71% → 27000 2.4558/40.84% → 27500 **2.4010/41.16%** → 28000 2.5039/37.74% → 28500 2.4504/40.65% → 29000 2.7390/30.29% → 29500 2.4254/40.78% → 30000 2.4293/41.27%。
  - 读法：30k 的 lr 余弦在 8k 时仍 ~2.75e-4（8k 筛选跑在 8k 时 lr≈1e-5），所以 8k–15k 的内部 val（2.43–2.65）不能和 8k 筛选 ckpt 的 2.4019/2.4051 直接比；15k 后稳定在 2.40–2.47；@27500 取到最低 2.4010；@29000 的 2.7390/30.29% 是又一次 `SH_ADD extra=3` 式抖动（非坏 ckpt，未影响 best 选择）。
- 安全核对：本任务只写 `tools/tessera/exp/*`、`results/exp/*`、`results/eval_v2/*`（经 eval）；未改 `train_distill.py`/`train.py`、未覆盖 `trained_*.npz`/`teacher*.npz`。**18:34:00 起 `trained_distill.npz`/`trained.npz`/`distill_meta.json` 被 lead 的部署流程更新为 best_S3_30k**（非 train 任务所写；见 git status 中 `M tools/tessera/distill_meta.json`、`M trained.npz`、`M trained_distill.npz`，内容与 `best_S3_30k.log` 末行 JSON 一致）。


## 5. 部署建议（train 视角，已按 eval 复评定稿 2026-12-15 18:36）

- **结论：v17 = 否；不替换生产，v16（`trained_distill.npz`）继续作为部署权重。** 依据 `results/eval_v2/leaderboard.md` C.0 终局结论 + 本轮 30k 满跑复评。
- **候选 ckpt（已评，不推荐部署）**：`tools/tessera/exp/best_S3_30k.npz`（sha256 `785e8cbc2e7480862eee93cb15fb58b7bac37f9820090193120e6d8ba86c97d0`，1,579,544 B）——30k 步、seq128×b32、corpus_v2_train（sha `5b093364…`）、teacher v1、T=1.0/α=0.5/lr3e-4/warmup500/recal250/seed20261210、best-val @27500（内部 val 2.4010/41.16%，24-batch 2.4454/40.95%）。部署口径 int4 `W_QMAX=7`、`hard=True`。
- **新尺复评（eval-v2，hard=True int4，全量 old100k+new1m，acc%）**：

| ckpt | old64 | old128 | new64 | new128 |
|---|---|---|---|---|
| v16（旧生产） | **43.859** | **42.784** | **44.289** | **43.264** |
| best_S3_30k | 42.314 | 42.395 | 42.439 | 42.701 |
| v16−best 配对差 [CI] | −1.545 [−1.760,−1.339] | −0.389 [−0.622,−0.144] | −1.851 [−1.921,−1.783] | −0.562 [−0.635,−0.488] |

  CI 全不跨 0（P=0）；CE_uni 四格全变差（+0.0892/+0.0416/+0.0907/+0.0426）；Δbpb_uni +0.129/+0.060/+0.131/+0.062。完整排名见 `results/eval_v2/leaderboard.md`。
- **30k 为何白跑**：best_30k vs S3@8k：old64 −0.182 [−0.409,+0.013]（P0.040）、old128 −0.354 [−0.553,−0.166]、new64 +0.012 ns、new128 −0.016 ns → 30k 无 acc 收益（S3 配置 8k 已平台；内部 val 8k 2.4051 vs 30k 2.4010）。疑点：`teacher.npz` 真实 seq128 仅 47.80%（`teacher.meta` 的 seq128 读数实为 seq64；`train_distill.py:295` `min(seq,128)`）→ seq128 蒸馏被教师压住。不是选错 ckpt（@27500 best-val）。
- **部署与回退现状（train 观察，非 train 写入）**：lead 部署流程 18:34:00 已将 `trained_distill.npz`/`trained.npz`/`distill_meta.json` 换成 best（sha 785e8cbc…），18:34:49–18:35:20 按 best 重生 `mem/emb.mem`、`mem/L0_*.mem`、`mem/hex/*.mem`、`rtl/params.svh`、`results/vectors/golden_board_prompts.json`（18:34:58）。**回退 v16（train 实测核对版，2026-12-15 18:40）**：
  1. 权重：`Copy-Item tools\tessera\trained_v16.npz tools\tessera\trained_distill.npz -Force` + 同法覆盖 `trained.npz`（`trained_v16.npz` 实测 sha256=`c4a36f807aeb169dab5773145e7d1ea32b1d9643ec5e46a569d6a96adc77794a`，1,579,544 B，= HEAD 版；或 `git checkout -- trained_distill.npz trained.npz`）。`teacher.npz` 未动（sha 67638d5f…）。
  2. mem：`Copy-Item results\mem_v16_backup\mem\* mem\ -Recurse -Force`（12-15 12:44 的 v16 备份，59 文件含 hex/7 文件；实测备份 vs 当前差异恰为 51 个权重派生文件 emb/L0_*/L1_*/mul_*/sh_*/w.mem/params.json/hex/{mul,sh,w}.mem，非权重文件全一致；回退后 `mem/emb.mem` sha16=`e331f5b452e6d7b8` 262,615 B、`mem/w.mem` sha16=`b1af8d241107e1c4`）。
  3. `rtl/params.svh`：`Copy-Item results\mem_v16_backup\params.svh rtl\params.svh -Force`（v16 版备份 12-15 00:10；**不要**用 `git checkout`——HEAD 的 `07ff18…` 也不是 v16）。
  4. `distill_meta.json`：`git checkout -- tools/tessera/distill_meta.json`（HEAD = 12,434 B 的 v16 生产 meta；当前 1,303 B 是 best 的 run meta）。
  5. 重生成 golden：`python tools\tessera\gen_board_prompts.py`（当前 `results/vectors/golden_board_prompts.json` 18:34:58 是按 best mem 生成的，回退后必须重生成，现含 3 组 prompt：zzzzzzzz / `First:\n\n` / ROMEO:）；可选 `run_all.py` 刷新 `results/python_selftest.log`（18:34:49 是 best 版）。
  - **陷阱（已实测）**：`git checkout -- mem/` 是错的——`HEAD:mem/emb.mem` = 197,079 B sha16 `2c26bed261d44e06`，是 12-11 **v7** 旧 mem（mem/ 从未随 v16 提交）。eval 的 leaderboard 回退命令里 `mem/` 部分已告知更正。
  - 其它 18:35 前后被改的 `tb/tb_axil.sv`、`tb/tb_sample.sv`、`sw/*`、`gen_board_prompts.py`、`.gitignore` 是 board/fw 侧改动，与权重无关，回退勿动。
  - `exp/best_S3_30k.npz` 保留作负结果记录。
- 训练数据 sha256：`corpus_v2_train.txt` = `5b093364ff985e5628f50c7edfdc6d52c46f9e1dc77c6189acbcf1fc002121c1`；评测集：`eval_new_1m.bin` = `ea5ee5f1b92098a6916ec203abbd64659b0c236347bb774eb6233137b9a3a7b7`、`eval_old_100k.bin` = `8be97b618c91b921ccbfa58fdbfb7a6800ad5329fe546fec6cf1e3a45db17901`。
- 风险/注意：(1) 30k 只导出 @27500 best-val；若日后换更强 seq128 teacher 重跑，需同时导出末步 ckpt 供比较；(2) 8k 筛选仅 1 个 seed（20261210），0.1 pt 量级差异已由 eval 配对 CI 判读；(3) 训练与 eval 期间有 bpe 代理与 QQ GPU 进程并发，速度 14.5–19.9 it/s；30k 首跑 18:02:16 OOM 为 bpe 生成抢卡（日志 `best_S3_30k_crash_1802.log`，非配置问题），重启后 1729.4 s 完成；(4) 旧口径 24-batch 44.06%（v16）vs 新全量 old64 43.859% = −0.20 pt 不显著。
