# B 组：训练侧便宜实验 15k 消融汇总（自动生成，勿手改）

- 生成：`python -X utf8 results/exp/abl_b_summarize.py`
- 基线：`abl_fp_base.json`（L4F104 15k，ckpt sha256 `dba6709028ebc40c529638c100a50a9e3449858db8268f2efe97860127482c89`）
- 配方：batch 32 / seq 128 / lr 3e-4 / warmup 500 / recal 250 / KD alpha 0.5 T=1.0 / teacher_bpe / seed 20261210 / 5-token calib / phase float（hard=False 训练）/ init fresh；评测 hard=True（deploy 口径）。
- Δbpb = 变体 − 基线（负 = 变体更好）；Δacc 单位 pp（百分点）；CI 为 paired bootstrap 95% CI（同一批重采样窗口索引，n_boot=2000，seed=20261215）；CI 不含 0 → 显著。
- 基线值（旧评测 / 新评测）：
  - old: bpb **2.66522** CI [2.64660, 2.68330]，acc **17.959%** CI [17.570, 18.380]，sigma 38951.7
  - new: bpb **2.54962** CI [2.54400, 2.55530]，acc **20.828%** CI [20.690, 20.970]，sigma 38844.1

## 结果总表

| 变体 | 权重 | old bpb [95%CI] | Δold bpb [95%CI] | old acc% [95%CI] | Δold acc pp | new bpb [95%CI] | Δnew bpb [95%CI] | new acc% [95%CI] | Δnew acc pp | 判定(old/new) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | best-val | 2.66522 [2.64660, 2.68330] | — | 17.959 [17.570, 18.380] | — | 2.54962 [2.54400, 2.55530] | — | 20.828 [20.690, 20.970] | — | 基线 |

## 各 run 配置与校验

## 校验

- 所有已汇总 run：recipe / lr / seed 与基线一致；paired 基线 ckpt sha 一致；基线重评与 `abl_fp_base.json` 逐位一致。

## 口径备注

- 基线 `train_distill.run_distill` 默认 LR 已是 warmup 500 → cosine 3e-4→3e-5（末段 10% lr）全程衰减，所以候选③ cosine 已含在基线里；B 组另实现 `const_then_cosine`（前段平台、后段余弦）作为可选 flag，未单独跑全量。
- 平均权重（EMA/SWA/last）取自同一次 15k 训练最后一步时的权重路径；`main(best-val)` 是 run_distill 按验证集 loss 选出的 best 权重（与基线同规则）。平均权重 ckpt 同样经 `load_student(hard=True)` 重标定后评测。
- 每个 ckpt 的官方数是 `bpb = total CE / (ln2 × total bytes)`（`eval_bpe.eval_stream` 同一套原语、`boot_ratio`/`boot_mean`/`ci_of`，n_boot=2000，seed=20261215）。

