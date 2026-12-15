# Tessera-440K 夜间推进日志（2026-12-15 12:20–17:00）

> 背景：v16 板-仿分叉修复完成（`f_sat8` 位级饱和，tag `board-v16-fixed`，板上 48 token 与 golden 逐位一致）后，
> lead 授权全自主推进三件事：① 学生质量（教师 v2 + 大语料 + 蒸馏 → 能否超过基线 44.06%）；
> ② 采样 RTL（CTRL[2]/CTRL[3]）上板验证；③ 落文档 / 提交 / 推 main。
> 所有数字均为本机实测，日志在 `results/` 下同名文件。

## 1. 时间线（实测）

| 时间 | 事件 | 结果 / 产物 |
|---|---|---|
| 12:21–12:41 | 教师 v2 训练（`train_distill.py teacher`，d=512 / 8 层 / 16 头 / FFN 1536 / 27,533,312 参数，seq128 batch48） | 8000 步 / 1224 s；val seq64 loss 1.4503 acc **57.01%**，seq128 loss 1.4089 acc **57.89%**。→ `tools/tessera/teacher_v2.npz`（110 MB；**超 GitHub 100MB 限制 → 不入库**，留本地 + `.gitignore`，重建命令见 `docs/65_distill.md` §2.1）；`teacher.meta.json` = v2，v1 备份 `teacher.meta.v1.json`；旧 `teacher.npz` 未动 |
| 12:45–12:52 | 蒸馏超参 sweep（2000 步/alpha，seq128 batch48，teacher_v2） | α=0.3 → 24.81%；**α=0.5 → 40.36%（最优）**；α=0.7 → 24.62%（0.3/0.7 后期崩，0.5 稳）→ 取 α=0.5。日志 `results/distill_sweep_v2.log` |
| 12:52–13:19 | run A：70k 步、seq128、batch48、α=0.5、teacher_v2 → `trained_v2.npz` | step ~13100 CUDA OOM 中断（RTX 5070 Laptop 8 GB；正常占用 ~1.27 GB，当时有其它进程）；**best（8-batch 口径 loss 2.3304 @ 8.5k）已保存** |
| 13:20–13:59 | resume 60k（`--init trained_v2.npz` → `trained_v2b.npz`） | 轨迹 41.6–42.9%（8-batch）徘徊；res 23000 起掉到 35.8% / 34.8% / 36.3%（loss 2.55–2.59）→ **13:59:59 手动终止**（best 2.3359 @ res13500 保留） |
| 13:49–14:50 | fresh 对照 run（旧配方 + 教师 v2：seq64、batch64、30k 步、α=0.5、warmup 500、recal 250）→ `trained_v2c.npz` | 早期与旧 v1 齐平（@3500 41.82% vs 旧 41.54%）；**最终结果见 §4** |
| 14:27–14:37 | v2c 低 lr 续训 `trained_v2d.npz`（20k 预算：seq64、batch64、lr 1e-4、warmup 300、α=0.5） | ~5k 步 best 2.2982；**10,800 步第二次 CUDA OOM**（`loss.backward`）中止；24-batch 43.42% / 42.32% → 不如 v2c（`distill_v2d.log`、`eval_v2d.log`） |
| 13:32 | v17 bit（v16 权重 + 未标定采样 RTL） | 上板贪心 48/48 金标 ✓；**采样 T=1 乱码**（见 §2） |
| 13:47:34–13:58:30 | v18 bit（v16 权重 + 标定后采样 RTL） | 0 error / 0 critical warning；post-impl WNS **1.721 ns**；$readmem check PASSED；bit md5 `20491335F795A5C748F43B6702545F09`，4,045,674 B → `prj/tessera_ps/tessera_ps_v18.bit` |
| 13:59:21 | v18 上板对拍（`results/hw_v18_all.log`） | 见 §3 |

## 2. 采样温度标定（v17 乱码的根因与修复）

* **现象（v17）**：板上采样输出非语料乱码（168/181/234… 大量 ≥256 的 token），与仿真逐位一致 → 不是硬件 bug。
* **根因**：模型 logit 去均值后 std ≈ **35000**（训练按固定 std 归一化），RTL 用 `d=(max-logit)>>shift` + `EXP_LUT=round(128*exp(-d/4))`，等效 scale=4·2^shift。原 `shift=13` → scale=32768 ≈ T=1 → top1 仅 0.17、熵 4.37、**10.5% 概率质量落在 256..511（未训练 token）** → 采样必乱码。
* **修复**：`rtl/sched.sv` 的 `S_Z2` / `S_S2` 中 `d2` 右移从 `13/14` 改为 **`11`（T=1）/ `12`（T=2）**（等效 scale 8192/16384 ≈ 0.23×/0.47× 温度，产物温度更锐、可读不循环），注释写明标定依据；提交 `47533cf`。**贪心路径 `b3b` 未变，逐位不变**（仿真与板上均验证）。
* **验证**：`tb_sample` PASS（T=1 前 8 = `101 32 116 104 101 32 115 101` "e the se"、T=2 = `101 32 116 104 101 32 114 101` "e the re"，7 项检查）；全量 `sim.ps1` **ALL PASS**。
* **采样接口**：CTRL[2]=1 开采样、CTRL[3]=1 更散（T=2）；CTRL=1 贪心。TOKEN 0x10 bit8 空标志 + 低 8 位 token（≥256 的 token 只读得到低 8 位，开放环评测看可读文本即可）。固定种子（LFSR）+ 首 token 前 XOR prompt → 相同 prompt 重复调用逐字节相同（确定性）。

## 3. v18 上板实测（`results/hw_v18_all.log`）

* **贪心（CTRL=1）**：`zzzzzzzz` / `First:\n\n` / `ROMEO:` 三组 48 token 与 v16 金标**逐位一致**（cycles 55417 / 55417 / 19881，与 v16 相同）。
* **采样 T=1（CTRL=5）**：
  * `zzzzzzzz` → `"e the searing the man that she me in the tto and "`（可读；重复运行逐字节相同）
  * `ROMEO:` → `" And the storestice of the for the comming the s"`（可读）
  * `First:\n\n` → `"Which the who the in the to the said in the been"`（可读）
* **采样 T=2（CTRL=13）**：`zzzzzzzz` → `"e the recounter hat no the poose all the tall "`（更散，词形仍可辨）。
* **与仿真逐位一致**：T=1 前 8 token = `101 32 116 104 101 32 115 101`、T=2 前 8 = `101 32 116 104 101 32 114 101`，与 `tb_sample` xsim 输出完全相同 → 采样 RTL 与仿真一致，板上差异只来自温度映射（已修复）。

## 4. 最终评测（24-batch fair：留出 100,000 B、24×32 token、seed 1234、**默认线程**，与历史 44.06% 同口径）

`results/eval_pair.py` → `results/eval_v2_final.log`（部署口径 hard=True，GPU）：

| 权重 | seq64 loss / acc | seq128 loss / acc |
|---|---|---|
| 旧学生 `trained_distill.npz` | 2.5061 / **44.06%** | 2.5456 / **42.74%** |
| `trained_v2c.npz`（fresh、教师 v2、30k 步） | **2.4312** / 43.88% | **2.4654** / 42.55% |
| `trained_v2.npz`（runA best @8.5k） | 2.4753 / 41.67% | 2.4698 / 41.83% |
| `trained_v2b.npz`（resume best @13.5k） | 2.5223 / 41.51% | 2.5107 / 41.72% |
| `trained_v2d.npz`（v2c 低 lr 续训，10.8k/20k 步 OOM 中止） | 2.4806 / 43.42% | 2.5170 / 42.32% |
| `trained_from_mem.npz`（历史基线） | 3.3310 / 40.55% | 3.3356 / 39.34% |

## 5. 结论与建议

1. **更强教师没有带来准确率提升（负结果，如实记录）**：教师 10.8M/55.54% → 27.5M/57.01%，学生 fresh 同配方 30k 步
   从 44.06% → 43.88%（seq64，−0.18 点）、42.74% → 42.55%（seq128，−0.19 点）≈ 平手；
   **但 loss 明显下降**（2.51→2.43、2.55→2.47）→ 学生"置信度/分布拟合"更好、argmax 命中率没变。
   判断：瓶颈更像 **44 万参数 student 的容量**、而不是教师质量（教师已 57.9%，学生上限 ~44%）。
2. **生产权重保留 v16 的 44.06% 权重**（`trained_distill.npz`，`mem/` 不动）；`trained_v2c.npz` 只作备选/记录
   （loss 更低 → 可作后续采样/温度实验的基础）。
3. **采样 v18 交付**：贪心 48/48 = v16 金标、T=1/T=2 可读且与 xsim `tb_sample` 逐位一致、固定种子同 prompt
   逐字节可复现；温度标定 `shift=11/12`（原 13/14 必乱码）；`47533cf` 提交。
4. runA（OOM 中断）、resume（退化）、v2d（低 lr 续训，10.8k/20k 步 OOM 中止，43.42%/42.32%）三个 checkpoint 都明显更差，不推荐；OOM×2（runA 13.1k、v2d 10.8k）与 resume 退化（res 23k 后）是本次两个环境/训练坑（见 §1、§6）。
5. 任务目标 45% 仍未达到（44.06%），如实汇报；v2 系列说明"堆教师"不是有效方向；
   下午量化/容量诊断（§7）：int8 权重 +1.3 点但 ROM 翻倍装不下、float 学生无增益 → 瓶颈是容量，不是量化。

## 6. 遗留 / 未做

* run A 的 OOM 与 resume 不稳（res 23000 后验证崩）、v2d 的 OOM（10.8k）——v2 方案以 fresh v2c 为准；`trained_v2b.npz`/`trained_v2d.npz` 的 best 均不推荐。
* 新权重**不替换** `mem/` 生产权重（v16 保留 44.06%，见 §5）；`mem_v16_backup` 与 git 历史均可回滚。
* 准确率 45% 目标未达：下一步方向建议加宽 student / 更长训练 / 蒸馏超参（教师不是瓶颈，见 §5）。
* 历史遗留（见 `docs/90_experiment_report.md` §5）：BOOT.BIN 含旧 bit（需授权写 SD）、`hard=True` QAT 反传 NaN、权重精度 per-group 缩放等。

## 7. 量化 vs 容量诊断（12/15 下午，24-batch 公平口径；详见 `docs/65_distill.md` §3.6）

**推理期换格点（不重训；`results/diag_quant.log`）**：换格点 = 换权重，不能这样测量化损失。

| 口径 | seq64 | seq128 |
|---|---|---|
| deploy_int4（基线） | 44.06% | 42.74% |
| int4 权重 + 浮点激活/移位 | 44.06% | 42.77% |
| int8 权重（不重训）+ 浮点激活 | 39.48% | 38.52% |
| per-group(32) int4 + 浮点激活 | 38.06% | 37.02% |
| 全 fp32 | 21.44% | 37.65% |
| 去 sat8 钳位 | 23.54% | — |

**重训消融（同数据/教师 v1/30k 步/seq64/batch64/α=0.5/T=1.0/seed，唯一变量=权重格点）**：

| 权重口径 | seq64 | seq128 | 备注 |
|---|---|---|---|
| int4（v16 基线 `trained_distill.npz`） | 44.06% | 42.74% | 生产权重 |
| **int8（`trained_i8.npz`，`diag_i8.py`）** | **45.32%** | **44.05%** | +1.26/+1.31 点；部署同口径硬移位/查表；激活换 fp32 只差 0.05 点 |
| float 学生（`trained_float.npz`，`diag_float.py`，`--hard 0`） | 43.88% | 43.20% | emb 饱和污染 + 标定敏感，仅参考；**未过 45%** |

**结论**：4-bit 权重量化损失 ≈1.3 点（int8 可收回），激活/移位/查表 ≈0.05 点；**44% 天花板主因是容量/架构**
（三个重训变体都在 43–45%）。int8 的代价是 ROM 翻倍（85→~170 RAMB36/140 装不下），per-group 需改 RTL 乘法器；
**本轮只诊断、未改 RTL，生产仍是 v16 int4 权重**。若继续提分：更大 student（d=192/L=3）比 int8 权重更划算。
实验脚本：`tools/tessera/{diag_quant,diag_i8,diag_float,eval_modes}.py`；日志 `results/{diag_quant,diag_quant_disc,distill_i8,distill_float,eval_i8_deploy,eval_i8_fp32act,eval_float}.log`。

---

**晚场（17:00–20:15）续**：新尺 eval_v2 + 语料 v2 + S0–S3 筛选/30k 负结果（v17=否）+ BPE 实验 +
固件/UART 演示 + FFN 容量实验（8k/30k/384/448）+ v19 构建失败（BRAM 144.5/140，32,768 字悬崖）
+ 评测口径修复（`recalibrate` / FFN 推断 / 标签撞车）→ 全量记录见 `docs/90_experiment_report.md`
§9–§11、`docs/65_distill.md` §7–§8、`docs/20_verify.md` §8、`docs/30_build.md` §9；
计划 `results/_improve_plan.md`、训练账 `results/exp/train_log.md`、榜单 `results/eval_v2/leaderboard.md`、
BPE `results/bpe/report.md`、固件 `results/fw/report.md`。生产保持 v16（`c4a36f80`）+ v18 bit + FFN=320。