# -*- coding: utf-8 -*-
"""追加 docs/90 §24（精度第二轮：标定 prompt / 配方 / 长训练 / 证据边界）并插入台账行 81-84。
60k 结果先用 @@ 占位，等训练/评测完成由 _patch_acc24_b.py 回填。"""
import io, os

ROOT = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"
P = os.path.join(ROOT, "docs", "90_experiment_report.md")
s = open(P, encoding="utf-8").read()
assert "## 24." not in s, "§24 already present"

sec = r"""
## 24. 精度第二轮：标定 prompt / 蒸馏配方 / 长训练 / 证据边界（12/17 19:47–21:2x）

### 24.1 授权与口径

- 用户 12/17 19:47 授权继续做精度提升，并列出候选杠杆：① 结构消融单项（sat8 截断 / `EXP_STEP` / `SCORE_SH`）② 更长/更好训练 ③ 更大教师/语料 ④ 容量（L3 / F384）⑤ QAT ⑥ 标定 prompt；同时允许改硬件（"榨干 7Z020"）。
- 本轮纪律：只做**可判读**且不新增硬件风险的探针（v28 的结构提速单列 §23）；**有确证收益才重训/重导/构建/上板/推送**，没有收益就如实记负结果、不替换生产。
- 生产基线：**v27**（BPE-int8，精确 RMSNorm，`SH_ADD=1`，`ffn=320`，`L2`）。`eval_bpe_i8` 口径：
  - `old_100k`（8be97b61…）：bpe **2.67926 bpb**（CI 2.6606–2.6985）/ acc **17.101%**（16.73–17.48）
  - `new_1M`（1023e2f2…）：bpe **2.56951 bpb**（CI 2.5639–2.5752）/ acc **20.143%**（20.01–20.28）
- 评估口径：`tools/tessera/bpe/eval_bpe_i8.py`（BPE 主表 + 字节对照；`bpb_cal = CE(z/σ_own)/ln2/avgB`；hard=True 为部署口径、soft 为浮点对照；bootstrap CI n_boot=1000）。探针统一 15k 步、同 seed（20261210）、其余同 v27 重训配方（T=1.0, α=0.5, seq128, batch32, lr3e-4, warmup500, recal250）。

### 24.2 标定 prompt（`_calib_prompt_test.py`，19:56–19:58）

同一 v27 权重、只改 `quantize.calibrate` 使用的 token 序列（影响自动 `SH_ADD` 与 per-row 表；不改变训练权重）：

| 标定序列 | token 数 | SH_ADD L0/L1 | old bpb / acc | new bpb / acc |
|---|---|---|---|---|
| `tessera!`（现用，BPE `[80,388,96,61,3]`） | 5 | **1 / 1** | **2.67926 / 17.113** | **2.56951 / 20.143** |
| "The quick brown fox jumps over the lazy dog." | 23 | 2 / 2 | 3.05976 / 5.452 | 2.98563 / 7.020 |
| "It was the best of times, it was the worst of times." | 40 | 2 / 2 | 2.99042 / 6.329 | 2.90891 / 8.434 |
| val 文本前 64 BPE token | 64 | 2 / 2 | 2.98934 / 6.889 | 2.89896 / 9.070 |
| val 文本前 128 BPE token | 128 | 2 / 2 | 2.97265 / 6.817 | 2.88652 / 8.983 |

**结论**：现用 5-token `tessera!` 标定最好；"更自然/更长"的标定会令自动 `SH_ADD` 选到 2（每层残差更新减半），**掉 0.3–0.4 bpb**。→ 标定杠杆关闭，保持现状（`quantize.CALIB_PROMPT` 与固件/文档一致）。

### 24.3 蒸馏配方探针（15k 步，19:59–20:54）

| 配方 | ckpt | best val8 / full-val (loss, acc) | hard old bpb / acc | hard new bpb / acc | 结论 |
|---|---|---|---|---|---|
| v27 基线（30k，T=1.0，α=0.5） | `trained_bpe_i8_v27.npz` | 3.8528 / 3.8451, 20.58% | 2.6793 / 17.10 | 2.5695 / 20.14 | 生产 |
| α=0.8（`--alpha 0.8`） | `abl_alpha08.npz` | 3.8210 / 3.8141, 19.62% | 2.70315 / 16.730 | 2.60356 / 19.233 | 差（不采用） |
| T=2.0（`--T 2.0`） | `abl_T2.npz` | 3.9795 / 3.9725, 18.78% | **2.64856** / 16.341 | **2.54155** / 18.601 | bpb 好、acc 差 → 取舍 |
| SH_ADD+1（`_ablate2.py`，每次 recal 把 `SH_ADD_L0/L1` +1） | `abl2_shadd.npz` | 3.9202 / 3.9177, 20.91% | 2.6963 / 17.689 | 2.59182 / 20.294 | 差（不采用） |
| seed2（seed 777，`_ablate2.py`） | — | — | — | — | **CUDA OOM 崩于 ~4.4k**，未重跑 |

- **T=2.0（CI）**：old 2.64856 [2.6302, 2.6665] vs v27 old 2.67926 [2.6606, 2.6985]（略重叠 → 边缘）；new 2.54155 [2.5358, 2.5471] vs 2.56951 [2.5639, 2.5752]（**不重叠 → 显著 −0.028**）。但 argmax acc：old 16.341 [15.97, 16.74] vs 17.113 [16.74, 17.49]；new 18.601 [18.47, 18.75] vs 20.143 [20.01, 20.28] → **显著更差（−0.77 / −1.54 pt）**。`σ_own` 从 39,549 / 39,366 降到 35,529 / 35,483 → T=2 的学生分布更软，温度标定后 bpb 更优，但裸 argmax 更差。
- **处置**：不替换生产（bpb 改善与 argmax 下降互为取舍，且幅度小）；记录备查。α=0.8 与 SH_ADD+1 均明显更差 → 排除。
- **seed2**：`abl2_seed2.err` = `torch.AcceleratorError: CUDA error: out of memory`（与 T=2 / α=0.8 共用 8 GB 卡、4 个训练进程并行时崩于 ~4.4k）；种子方差不是本轮目标，未重跑（教训：8 GB 卡上最多并行 2–3 个 15k 探针）。
- **小坑**：多进程并发时 `pick_device()` 的 `torch.cuda.get_device_name(0)` 偶发抛 `AssertionError: Invalid device id`（首次启动 3 个进程全挂），重试即可；`_ablate2.py` 的 `shadd` 用包装 `Q.calibrate` 实现，日志里的 `SH_ADD extra=N` 是原值（实际已 +1）。

### 24.4 长训练 60k（19:59–22:xx）

- 配置：与 v27 重训完全一致（T=1.0、α=0.5、BPE、seq128、batch32、lr3e-4、warmup500、recal250），仅 `--steps 60000`。余弦退火被拉长：30k 时 LR 仍 1.6e-4（v27 在 30k 已退到末端），因此**不能拿中途 val 与 v27 直接比**。
- 进度：20:47 @14000 best 4.1138；21:01 @21500 best 4.0088；21:12 @30300 best 3.9421；21:17 @34000 val 4.1416（best 3.9421）。
- 结果：@@60K_RESULT@@

### 24.5 未做项的证据边界

- **QAT**：`hard=True` 的反传经 `floor`+`frexp` 产生 `inf` → 训练发散/NaN（台账行 17/33 已记），要可用需重写 STE；成本高、收益未知 → 本轮不做。
- **更大教师 / 语料**：`teacher_bpe.meta.json`：10,818,048 参数（6 层、d384、H12、FFN1024、6000 步），`val_loss_seq128=2.7076 / acc 34.64%`；`results/bpe/teacher_eval.log`：`new_1M` BPE **1.7568 bpb / 32.72%** ≪ 学生 2.57 → **教师不是瓶颈**。训练语料 29.2 MB（≈28.8M BPE token，≈73 token/参数）也与"学生欠拟合"一致（§21 证据）→ 换教师/加语料不解决。
- **容量（L3 / F384）**：int8 权重 `L=2,FFN=320` 已是 393,216 B = 6×16,384×32 = 96/140 RAMB36（v28 全系统 116.5/140）；L=3 int8 = 557,056 B（136 块）→ 超预算；F384 = 442,368 B 亦超。要上容量必须重做 ROM 组织（emb 移 LUTRAM / 外部存储 / 重排）→ 硬件大改，本轮不做。此前（12/16）FFN 探针：F384/F448 在 int4 时代都装不下，int8 更紧；FFN=448 与 v16 打成平手（§11）。
- **结构消融单项（sat8 / EXP_STEP / SCORE_SH）**：已有 12/16 消融（§21.2）：`attn_nat` 2.899/2.796、`attn_exp2` 2.867/2.776、`score_wide` 2.859/2.769、`sat_off` 3.197/3.124，全部差于 `norm_exact` 2.7096/2.6070 → 精确 RMSNorm 是主因且已落地 v27；其余结构项预期收益很小，未单项跑（成本：每个 15k 探针 ≈ 12–50 min GPU 争用）。
- **未测**：更长上下文（seq>128 需重做 KV/位置）、更大词表（emb 变 int8 后 ROM 承压）、权重 4-bit/混合精度（v16–v19 已证 int4 掉 0.8–1.8 bpb）、QAT-2（STE 重写）。

### 24.6 结论（截至 21:2x）

1. **生产维持 v27 权重**；v28 只是结构提速（逐位等价、golden 不变），**上板验收待板卡重连**（§23.7）。
2. **已证伪并关闭**：标定 prompt（保持 `tessera!` 5-token）、α=0.8、SH_ADD+1。
3. **取舍未采纳**：T=2.0（bpb 改善 vs argmax 下降）。
4. **长训练 60k**：见 24.4 回填（若显著优于 v27 则按 v29 流程重训/重导/sim/构建/上板；否则记录为"步数不是瓶颈"）。
5. 总体判断：在固定 44 万参数 + int8 ROM 预算下，v27 已是"配方+结构"的较强点；再上一档需要容量/硬件大改（L3 + ROM 重组，或更大模型）。

### 24.7 产物与命令

- 脚本：`results/exp/_calib_prompt_test.py`、`_ablate2.py`、`_patch_acc24_a.py`、`_patch_acc24_b.py`；探针 ckpt：`tools/tessera/bpe/abl_alpha08.npz`、`abl_T2.npz`、`abl2_shadd.npz`、`trained_bpe_i8_60k.npz`；JSON：`results/exp/eval_alpha08.json`、`eval_T2.json`、`abl2_shadd.json`、`bpe_i8_eval_T2.json`、`_calib_prompt_test.json`、`bpe_i8_60k_train.meta.json`。
- 命令：`python -X utf8 -u tools\tessera\bpe\exp_bpe_i8.py --out tools\tessera\bpe\trained_bpe_i8_60k.npz --meta results\exp\bpe_i8_60k_train.meta.json --steps 60000`；评测 `python -X utf8 -u tools\tessera\bpe\eval_bpe_i8.py --bpe-ckpt <npz> --out results\exp\<json> --bpe-seqs 128 --byte-seqs 128 --no-cross --no-sensitivity --skip-gen --n-boot 1000`。
"""

rows = """| 81 | 精度：标定 prompt 实验（12/17 19:56–19:58） | `_calib_prompt_test.py`：5 组标定序列 × 同 v27 权重 | 现用 5-token `tessera!` 最佳（2.6793/2.5695）；23–128 token 自然 prompt 令自动 `SH_ADD` 选到 2 → 掉 0.3–0.4 bpb；标定杠杆关闭 |
| 82 | 精度：蒸馏配方探针（19:59–20:54） | 15k×4：α=0.8 / T=2.0 / SH_ADD+1 / seed2；`eval_bpe_i8` 复核 T=2 CI | α=0.8（2.7032/2.6036）与 SH_ADD+1（2.6963/2.5918）更差；T=2 old 2.6486 / new 2.5415（new CI 不重叠 −0.028）但 acc 显著降（−0.77/−1.54 pt）→ 取舍不替换；seed2 CUDA OOM 崩于 ~4.4k 未重跑 |
| 83 | 精度：证据边界（21:15–21:18） | 读 `teacher_bpe.meta.json`/`results/bpe/teacher_eval.log`、docs/90 行 73/334、§20–§21 消融与容量账 | 教师 1.7568 bpb ≪ 学生 2.57 → 非瓶颈；QAT 早因 NaN 放弃；L3/F384 超 ROM 预算（393,216 B 已满）；结构单项（sat8/EXP_STEP/SCORE_SH）已消融均更差 |
| 84 | 精度：长训练 60k（19:59–22:xx） | `exp_bpe_i8.py --steps 60000`（其余同 v27）→ `eval_bpe_i8` | @@60K_ROW@@ |
"""

lines = s.splitlines()
idx80 = next(i for i, ln in enumerate(lines) if ln.startswith("| 80 |"))
lines[idx80 + 1:idx80 + 1] = rows.rstrip("\n").splitlines()
s = "\n".join(lines).rstrip("\n") + "\n\n" + sec.strip("\n") + "\n"
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("docs/90 lines:", len(s.splitlines()))
