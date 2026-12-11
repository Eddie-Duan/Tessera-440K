# 65 · 蒸馏 + 大语料：把 44 万参数学生训到当前最好水平

> 目标：学生结构（V=512 字节级、d=128、2 层、8 头×16、KV 头 2、FFN 320、Tmax 128、
> 权重共享 emb=LM head，393,728 参数）**不变**，用「教师蒸馏 + 更大语料 + 3 万步」
> 把验证准确率推过历史最好（41.24% 部署口径）。
>
> 全部数字都是本机实测，日志在 `results/distill_*.log`。

## 0. 结论（实测）

| 项 | 数值 |
|---|---|
| 语料 | 37 本 Project Gutenberg 纯文本 → 清洗后 **21,501,242 B（21.50 MB）**，44,513 篇文档（EOS=0x02），非 ASCII 0 B，字母表 88 |
| 教师 | d=384 / 6 层 / 12 头 / FFN 1024 / 词表 512，**10,818,048 参数（学生的 27.5×）** |
| 教师训练 | 6000 步 / 313 s（GPU batch 64 seq 64）→ val loss **1.4952**、val acc **55.54%**（seq64）/ 55.86%（seq128） |
| 蒸馏超参 | `alpha=0.5`、`T=1.0`、batch 64、seq 64、lr 3e-4 cosine（warmup 500）、每 250 步重标定 |
| 学生训练 | **30,000 步 / 2398 s（≈40 分钟）**，RTX 5070 Laptop 8 GB，GPU 利用率受小 kernel 限制（12.5 it/s） |
| 学生最终（新语料留出 100k） | 验证准确率 **44.06%**（基线同口径 40.55% → **+3.51 点**） |
| 学生（Shakespeare 历史口径） | **37.33%**（基线 41.24%；旧基线是在这 1.1 MB 文本上过拟合 45 epoch 训出来的，见 §4.3） |
| 部署口径 | 量化后 与 fp32 余弦 **1.0000**、8 步 argmax 一致 **8/8**、自检 **7/7 PASS** |
| `ROMEO:` 贪心 16 token | **`" I she seemether"`**（基线：`"\nI the shall sel"`；prompt 是剧本风格，新模型训的是散文） |
| 产物 | `tools/tessera/teacher.npz`、`trained_distill.npz`、`distill_meta.json`、对照组 `trained_from_mem.npz` |

## 1. 语料（阶段 1）

脚本：`tools/tessera/data/build_corpus.py`（可重跑；数据源清单在 `data/corpus_meta.json`）。

* 来源：`https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt`，37 本（Shakespeare 全集、
  Moby Dick、War and Peace、Ulysses、Pride and Prejudice、Sherlock Holmes、Treasure Island、
  Dracula、Wealth of Nations、Leviathan、The Republic …）。原始下载 **31.53 MB**，存
  `data/raw/pg<id>.txt` 便于复核。
* 清洗：剥 `*** START/END OF … ***` 头尾 → `\r\n`→`\n` → 只保留可打印 ASCII（0x20–0x7E）
  与 `\n` → 按空行切段，**段内原始非 ASCII 占比 >1% 或清洗后 <80 字符的整段丢弃**
  （标题/目录/页码/多语种段落）→ 每段作为一篇文档，末尾插 `0x02`（EOS，沿用
  `train.py:load_tokens` 的"空行切文档 + EOS"约定，部署侧读到 0x02 就停）。
* 结果：**21.50 MB**、44,513 篇、EOS 密度 1/483 B、字母表 88（可打印 ASCII 子集 + `\n` + EOS）。
  留出验证集 = 语料末尾 100,000 B（刻意不参与训练）。

> 注：下载时 Python `urllib` 被本机代理的自签证书挡住（`CERTIFICATE_VERIFY_FAILED`），
> 改用 `Invoke-WebRequest`（走 Windows 证书库）拉取，再交给 Python 清洗。

## 2. 教师（阶段 2）

`train_distill.py teacher`：同词表（512，EOS 相同）、同 next-byte 目标，加宽到
`d=384, 6 层, 12 头, FFN 1024`（GQA 不要了，教师用满 MHA），pre-norm RMSNorm（精确）、
RoPE、SwiGLU、emb 与 LM head 共享。

* 10,818,048 参数；lr 6e-4 cosine + 500 步 warmup，wd 0.01，batch 64，seq 64，TF32 关。
* 6000 步 / **313 s** 达到目标后早停：val loss 1.4952、**val acc 55.54%**（seq64 口径，
  与学生同口径；seq128 口径 55.86%）。比学生的历史最好（41.24%）高 **14.3 点**，
  具备蒸馏价值。

## 3. 蒸馏学生（阶段 3）

学生 = `train.py` 的 `TessNet(hard=False)`（**float 阶段口径**）：int4/int8 直通梯度量化、
Pow2-RMSNorm `k=(bitlen(Σx²)−7)>>1`、per-channel 表由 `quantize.calibrate` 每 250 步重标定。
即"部署数值语义"（同权重、同 norm、同表），只有"激活是否取整"与 hard=True 不同
（见 §5 已知坑：hard=True 的**反向**在本仓库是坏的）。

损失（逐 token 先减均值、再除以训练开始时的固定 std，与 `_normed_ce` 同口径）：

```
z_s = (logits_s - mean) / scale_s      z_t = (logits_t - mean) / scale_t
L   = alpha * CE(z_s, y) + (1-alpha) * T^2 * KL( softmax(z_t/T) ‖ softmax(z_s/T) )
```

### 3.1 超参小实验（这就是 `T=2` 在本项目不适用的证据）

`results/distill_sweep.log`、`distill_kd_tune.log`：

| 配置 | 步数 | val acc |
|---|---|---|
| alpha=0.3, T=2.0 | 3000 | 3.52% |
| alpha=0.5, T=2.0 | 3000 | 2.11% |
| **alpha=1.0（纯 CE 对照）** | 3000 | **42.56%** |
| alpha=1.0, T=1.0 | 1000 | 42.92% |
| **alpha=0.5, T=1.0** | 1000 | **42.97%** |
| alpha=0.3, T=1.0 | 1000 | 42.57% |

原因：这里的 logits 是"逐 token 标准化"后的量（先减均值、除固定 std），教师分布本身
已经很平（T=1 平均熵 **5.092 nats**，均匀分布是 6.24），再除 T=2 更平 → KL 把学生压向
均匀分布，CE 反而被破坏。**T=1.0 才是这套标准化口径下的"同形状"温度**。
最终取 `T=1.0, alpha=0.5`（短程与纯 CE 打平，保留蒸馏项）。

### 3.2 最终训练

```
python train_distill.py distill --steps 30000 --seq 64 --batch 64 --lr 3e-4 \
    --warmup 500 --recal 250 --val-every 500 --phase float --T 1.0 --alpha 0.5 \
    --device cuda --teacher teacher.npz --out trained_distill.npz
```

每 500 步验证一次，按 **val loss 最低** 保存权重；曲线见 `results/distill_student.log`
（500 步 24.3% → 3000 步 41.8% → 10000 步 43.8% → 30000 步 44.1~44.6%）。
30,000 步 / 2398 s。

### 3.3 部署口径 QAT（附加阶段，实测无增益）

float 权重再用 `--phase qat --sanitize 1 --lr 5e-5` 做 2000 步真·部署口径（所有激活边界
取整）微调：每步约 1 万个非有限梯度被清零（见 §5.1），2000 步 / 157 s，
24 batch 验证 **44.06%**，与 float 权重完全相同（float 权重直接按部署口径评测也是
44.06%，fp32 口径也是 44.06%）。**结论：本项目的 float 权重已经等于部署口径，
QAT 阶段不带来增益，最终权重仍用 float 阶段的 `trained_distill.npz`。**

### 3.4 对照组：历史最好权重（从 `mem/` 反量化找回）

12/10 20:41 的一次仓库恢复把 `trained.npz` 换成了一个近似随机的权重（`train.py --eval`
只有 2.14%、生成全冒号）。40.34% 那版权重没有丢干净：`mem/` 里的部署形态还是 v3 的
（`mem/w.mem` = emb int8 65536 B + int4 打包 163840 B + γ int8 512 B）。按
`export_mem.pack()` 的逆过程反量化回 float32（int4 低半字节在前、有符号；emb/γ int8；
`w = q * params.json:scales[name]`）得到 `tools/tessera/trained_from_mem.npz`，与
`quantize.build_weights()` **逐位一致**，实测：

* 部署口径（hard=True）Shakespeare 验证：loss 3.2281、**acc 41.24%**
* `ROMEO:` → **`"\nI the shall sel"`**（与历史记录一致）

→ 这就是本文件的对照组，也证明 41.24% 可以被复现（历史口头值 40.34% 是 fp32 口径）。

## 4. 验收（实测数字）

### 4.1 准确率

口径：留出 100,000 B、24 个 batch（32×seq64，seed 1234），逐 token argmax 比对；
两个模型（新权重 / `trained_from_mem.npz` 基线）在**同一批 batch** 上评测。

| 权重 | 新语料留出（21.5 MB 的末 100k） | Shakespeare（v3 历史口径） |
|---|---|---|
| `trained_distill.npz`（hard=True 部署口径） | **44.06%**（loss 2.5061） | 37.33%（loss 2.6878） |
| `trained_distill.npz`（同权重 fp32 口径） | 44.06%（loss 2.5168） | 37.33%（loss 2.6986） |
| 基线 `trained_from_mem.npz`（hard=True） | 40.55%（loss 3.3310） | **41.24%**（loss 3.2281） |
| 基线（fp32 口径） | 40.61%（loss 3.3372） | 41.30%（loss 3.2373） |

* **新语料口径：44.06% vs 基线 40.55%，+3.51 点**。任务目标 45%，差 0.94 点（未达到，如实报）。
* Shakespeare 口径反过来低 3.9 点，原因见 §4.3，不是评测 bug。

### 4.2 量化后一致性 / 自检

在隔离目录（`%TEMP%\runall`，拷 v3 工具 + 把 `trained_distill.npz` 当 `trained.npz`）
跑**未改动的** `run_all.py`，避免覆盖仓库里的 `mem/`、`rtl/params.svh`：

```
[PASS] 参数量：393,728（CONTRACT 393,728）
[PASS] BFP 量化往返：max 相对误差 1.076%（<2%）
[PASS] 确定性：两次运行 logits 完全一致（md5 b55e74281293）
[PASS] fp32 对照：末位余弦 实数口径 1.0000 / 同网格口径 1.0000（阈值 0.98）；
       逐位最小余弦 1.0000；8 步 argmax 与 fp32 一致 8/8
[PASS] prefill/decode 等价：prefill(8) 与 prefill(4)+decode×4 末位 logits 完全一致
[PASS] int32 不溢出：标定 max|y32| 上界 49,802（int32 上限 2,147,483,647）
[PASS] mem 回读一致：mem/ 回读后 logits 与内存模型逐位一致
结论：全部通过（7/7 PASS）
8 步 argmax = [32, 32, 32, 32, 32, 32, 32, 32]   # prompt "First:\n\n" → 8 个空格
```

自检标定出 **SH_ADD 额外 +2**（与 v3 口径一致，见表注）。

### 4.3 为什么 Shakespeare 口径更低

旧基线（41.24%）是在 **1.1 MB** 的 tinyshakespeare 上训了 6000 步 × batch128 ≈ 45 个 epoch，
对那份文本严重过拟合；新模型在 **21.5 MB**、44,513 篇的混合语料上训 2.9 个 epoch，
在没见过的 Gutenberg 散文上好 3.5 点，但在"旧模型的主场"（且 EOS 密度是训练分布的 3 倍：
Shakespeare 口径 1/154 B vs 新语料 1/483 B）上不如旧模型。**要跟历史数字比，就得看同一份
验证集**：同一份新语料留出上 44.06% > 40.55% 是可比结论。

## 5. 已知坑（都实测过，别人再踩就是浪费时间）

1. **`hard=True`（部署口径）的 `backward()` 会炸**。梯度经 `norm()` 里的
   `shift(X*g, k)`（`floor` + `pow(2, k)`，k 来自 `frexp`）与 softmax 的
   `floor(e*R/2^23)` 传播，出现 `grad max 1e33~inf`、非有限值 8k+ 个，第 1 步后
   forward 变 NaN，报 `exp_lut` 越界（`index -9223372036854775808`）。
   从随机初始化、从训练好的权重初始化都会炸；仓库自己 12/09 的 `results/train_qat.err`
   就是同一个错。**结论：本仓库只能 float 阶段训练**，部署口径靠 forward（评测/推理）
   而不是反向。若一定要 QAT，必须把反向的非有限梯度清零（`sanitize`）再 step。
   float 与部署的实测差只有 0.06 点（41.30% vs 41.24%），所以这个限制的代价很小。
2. **`RMS_TARGET` 别改小**。工作树里的 `quantize.py` 曾是 `RMS_TARGET=32`（v3 是 **64**），
   标定出来的 SH_ADD 从 2 变 4，同一个 41% 权重部署准确率直接塌到 1.75%、生成全冒号。
   v3 的源码里已经写了这条警告。**对齐到 v3 的 `RMS_TARGET=64`（份 → SH_ADD 额外 +2）**。
3. **工作树里的 `tools/tessera/*` 不一定是 v3**。`train.py`（v3 有 `--device auto`/早停/
   诊断）与 `quantize.py` 都被恢复成旧版过。本文件所有训练都用 v3 版（dangling commit
   `8ed80a3` 的 `tools/tessera`，拷到临时目录、用 `TESSERA_TOOLS` 指过去），未改工作树。
4. **`T=2` 的 KD 在本项目有害**（见 §3.1）。别的项目里 T=2 是常识，这里的 logits 已经
   逐 token 标准化过，T=1 才是原尺度。
5. **旧语料是 CRLF 的**。v3 用的是把 `\r\n` 换成 `\n`、再按空行插 EOS 的
   `tinyshakespeare`（1,108,174 B / 7,222 文档）。直接用仓库里 1,155,394 B 的原始文件评测
   会掉约 11 点准确率（41.24% → 29.68%），因为模型从没见过 0x0D。

## 6. 要把这个权重上板，需要做什么

1. **重新标定 + 导出 mem**：`python tools/tessera/run_all.py`（需要 v3 版工具；
   `quantize.RMS_TARGET` 必须是 64）。它会把 `trained_distill.npz` 量化成
   int4/int8、标定 SH + per-channel 表、写 `mem/w.mem`（229,888 B）、`mem/params.json`、
   `rtl/params.svh`、`results/vectors/golden.json`。
2. **更新 ROM 十六进制**：`python tools/tessera/make_hexmem.py` → `mem/hex/*.mem`
   （`w.mem` 24,640 字 × 16 hex；`mul.mem`/`sh.mem` 各 2,688 行）。
3. **核对 params.svh 与训练口径**：`SH_ADD_L0/L1` 的额外右移必须是训练末段标定出的
   值（本次 `extra=2`），否则准确率会崩（见 §5.2）。
4. **重跑综合/实现/比特流**：Vivado（`bd_vivado.tcl` 等脚本），BRAM 预算不变
   （int4 163,840 B + emb int8 65,536 B + γ 512 B = 229,888 B，85.5/140 BRAM）。
5. **上板对拍**：JTAG 下载后跑 `tools/tessera/compare_e2e.py`，用 `results/vectors/golden.json`
   的 8 步 logits 与板上 UART 输出逐位比（本项目已有 8/8 全等的先例）。
6. **演示**：板上 app 读到 0x02 会 break；新语料是"段落级文档"，生成会在一段结束处停。

> 铁律：`trained.npz`（历史）、`mem/`（v3 部署形态）都不要覆盖；本次产物是
> `trained_distill.npz` / `teacher.npz` / `trained_from_mem.npz`（证据）。
