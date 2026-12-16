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
| 教师 v2（12/15） | d=512 / 8 层 / 16 头 / FFN 1536 / **27,533,312 参数（学生的 70×）**；8000 步 / 1224 s → seq64 loss 1.4503 / **57.01%**，seq128 1.4089 / **57.89%** → `teacher_v2.npz` |
| 学生 v2（12/15，教师 v2 + 旧配方 fresh 30k 步） | `trained_v2c.npz`：seq64 2.4312 / **43.88%**、seq128 2.4654 / **42.55%**（旧 44.06 / 42.74）→ **准确率没超过基线（−0.18 点），但 loss 更低（2.43 vs 2.51）**；负结果，见 §3.5 |
| 量化 vs 容量诊断（12/15） | 推理期换格点必掉（换格点=换权重）；重训同配置：int8 权重 **45.32% / 44.05%**（vs int4 基线 44.06 / 42.74，**+1.26/+1.31 点**）、float 学生 43.88 / 43.20；激活/移位量化损失仅 ~0.05 点 → **4-bit 权重损失 ≈1.3 点，44% 天花板主因是容量/架构**；见 §3.6 |
| 采样（12/15） | `CTRL[2]`=采样、`CTRL[3]`=T≈2（更散）；标定 `shift=11/12`（原 13/14 必乱码）；T=1 前 8 token = `"e the se"`、T=2 = `"e the re"`，xsim `tb_sample` 与板上**逐位一致**；贪心与 v16 金标逐位不变；bit = `tessera_ps_v18.bit` |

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

### 2.1 教师 v2（12/15，加大教师）

`train_distill.py teacher` 加宽到 `d=512, 8 层, 16 头, FFN 1536`（**27,533,312 参数**，
学生的 70×；GQA 不要，RTX 5070 Laptop 8 GB 显存够用），seq 128 / batch 48 / lr 6e-4，
8000 步 / **1224 s** → val seq64 loss 1.4503 / **57.01%**，seq128 loss 1.4089 / **57.89%**
（v1 同口径 55.54% / 55.86%，+1.5 / +2.0 点）。→ `teacher_v2.npz`（105 MB 未压缩，
**超 GitHub 100 MB 单文件限制 → 不入库**：留在本地磁盘、已 `.gitignore`；旧 `teacher.npz` 不动，
`teacher.meta.json` 记 v2、`teacher.meta.v1.json` 为 v1 备份。**§3.5 的蒸馏用 v2 教师。**）

重建命令（同参数 + 默认种子 20261210 → 结果确定；RTX 5070 Laptop 8 GB 上 **1224 s**、6.5 it/s；CPU 会慢很多）：

```powershell
.venv_gpu\Scripts\python.exe -u tools\tessera\train_distill.py teacher `
  --steps 8000 --seq 128 --batch 48 --lr 6e-4 --warmup 500 `
  --d 512 --layers 8 --heads 16 --ffn 1536 --out tools\tessera\teacher_v2.npz
```

产物 `teacher_v2.npz`：110,151,378 B（105.05 MB），SHA256 `CCCAFEAF7DEEC4C8462BD2BC4558B3B061049F67F3A638D50DD823EBE7F39FAC`
（本次实测日志 `results/distill_teacher_v2.log`）。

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

### 3.5 学生 v2（12/15：教师 v2 + 更大教师；结论：没超过基线）

动机：教师从 10.8M（55.54%）加到 27.5M（57.01% / 57.89%，见 §2.1），看学生能否从 44.06% 往上走。
（`results/distill_sweep_v2.log`、`distill_v2*.log`、`eval_v2_final.log`；`tools/tessera/eval_pair.py`
24-batch 全量 val、部署口径 hard=True、默认线程。）

* 超参 sweep（2000 步/组、seq128 batch48、教师 v2）：α=0.3 → 24.81%；**α=0.5 → 40.36%**；
  α=0.7 → 24.62% → α 仍取 0.5。
* run A（70k 步、seq128、batch48、α=0.5）：step ~13100 时 CUDA OOM（8 GB 卡 + 别的进程，正常占用 ~1.27 GB）；
  best（8-batch 口径 2.3304 @8.5k）已保存 → `trained_v2.npz`。
* resume 60k（`--init trained_v2.npz`）：8-batch 在 42% 徘徊，res 23000 起掉到 35.8/34.8/36.3%（loss 2.55–2.59）
  → 手动终止；`trained_v2b.npz`（best 2.3359 @res13.5k）留证。**resume 不稳定，别直接拿 resume 的 best 当成果**（§5.7）。
* fresh 同配方重训（旧 v1 配方 + 教师 v2：30,000 步、seq64、batch64、α=0.5、warmup 500、recal 250）→
  `trained_v2c.npz`，2038 s 正常跑完（14.7 it/s；8-batch 最好 loss 2.2721、8-batch acc 最高 44.40% @29500；
  旧 v1 8-batch 最好 44.30%）。
* 低 lr 续训 `trained_v2d.npz`（`--init trained_v2c.npz`，20k 步预算：seq64、batch64、lr 1e-4、warmup 300、
  α=0.5、教师 v2）：8-batch 最好 loss 2.2982（~5k 步）、@6500 步 44.37%；**10,800 步时第二次 CUDA OOM**
  （`distill_v2d.log`，同样在 `loss.backward`）→ 未跑完；24-batch 实测 43.42%（seq64）/ 42.32%（seq128），
  比 v2c 更差 → **低 lr 续训也没带来提升**。

**24-batch 公平对比（`results/eval_v2_final.log`，部署口径 hard=True，与 44.06% 同脚本同口径）：**

| 权重 | seq64 loss / acc | seq128 loss / acc |
|---|---|---|
| 旧学生 `trained_distill.npz` | 2.5061 / **44.06%** | 2.5456 / **42.74%** |
| `trained_v2c.npz`（fresh，教师 v2） | **2.4312** / 43.88% | **2.4654** / 42.55% |
| `trained_v2.npz`（runA best） | 2.4753 / 41.67% | 2.4698 / 41.83% |
| `trained_v2b.npz`（resume best） | 2.5223 / 41.51% | 2.5107 / 41.72% |
| `trained_v2d.npz`（v2c 低 lr 续训，10.8k/20k 步 OOM 中止） | 2.4806 / 43.42% | 2.5170 / 42.32% |

**结论**：
1. **更强教师没有带来准确率提升，低 lr 续训也没有**：44.06 → 43.88（−0.18 点，≈平手），seq128 42.74 → 42.55（−0.19 点）；续训 v2d 43.42/42.32 更差（`results/eval_v2d.log`）。
2. **但 loss 明显下降**：seq64 2.51 → 2.43、seq128 2.55 → 2.47（≈−3~4%）→ 学生"置信度/分布拟合"更好，
   只是 argmax 命中率没变。**瓶颈更像是 44 万参数 student 的容量、而不是教师质量**（负结果，如实记录；
   该权重可作后续采样/温度实验的更佳基础）。
3. 三个不推荐：runA（OOM 中断）、resume（退化）、v2d（续训，OOM 中止）都明显差于 fresh v2c。
4. 生产权重因此**保留 v16 的 44.06% 权重（`trained_distill.npz`）**；`trained_v2c.npz` 仅作备选/记录。

### 3.6 容量 vs 量化：有界诊断（12/15；推理期消融 + int8/float 重训）

**问题**：44.06% 的天花板是 393,728 参数的容量所限，还是 int4 权重 / int8 激活 / 移位取整的量化损失？
口径同 §4.1（24-batch val、seq64/seq128、seed 1234、默认线程），权重一律用 ckpt 里的原始 float 参数现算前向。

**A. 推理期换格点（不重训；`tools/tessera/diag_quant.py`，日志 `results/diag_quant.log`）**

| 口径 | seq64 | seq128 |
|---|---|---|
| deploy_int4（生产基线） | 44.06% | 42.74% |
| int4 权重 + 浮点激活/移位 | 44.06% | 42.77% |
| int8 权重（不重训）+ 浮点激活 | 39.48% | 38.52% |
| per-group(32) int4 + 浮点激活 | 38.06% | 37.02% |
| 全 fp32（权重+激活都不量化） | 21.44% | 37.65% |
| 去掉 sat8 钳位（q4+f32act） | 23.54% | — |

→ 权重训练时被 STE 推到了 int4 格点上：**换格点 = 换权重**（掉 5–20 点），不能这样测量化损失，只能重训。
唯一干净的一行：int4 权重下浮点激活/移位 = 44.06%（与 deploy 同）→ **激活/移位取整 0 损失**。

**B. int8 权重重训（`tools/tessera/diag_i8.py`，`trained_i8.npz`；唯一变量 = 线性权重量化格点 int4→int8（`Q.W_QMAX=127`），其余配方/seed/教师/数据与 v16 完全一致）**

| 口径 | seq64 | seq128 |
|---|---|---|
| int8 权重 + int8 激活 + 硬移位/查表（部署同口径，`--wqmax 127 --hard 1`） | **45.32%**（loss 2.4928） | **44.05%**（2.5208） |
| int8 权重 + 浮点激活（`--hard 0`） | 45.26% | 44.00% |
| 基线 int4（`trained_distill.npz`） | 44.06% | 42.74% |

→ **int8 权重比 int4 基线 +1.26 / +1.31 点**（24-batch 公平口径）；激活/移位量化损失 ~0.05 点。
训练（`results/distill_i8.log`）：30k 步 / 1692 s，8-batch val 最高 45.58%（@25k，best ckpt 即此）。
日志 `[distill] best val loss 2.3911 acc 41.88%` 是**末步网络**的 24-batch 值（比 best ckpt 差），不是 best ckpt 的分数。

**C. float 学生重训（`tools/tessera/diag_float.py`，`trained_float.npz`；线性权重和移位都不量化，emb 仍 int8 语义）**

| 口径 | seq64 | seq128 |
|---|---|---|
| float 权重 + float 激活（`--hard 0`，emb 固定 init 标度） | 43.88% | 43.20% |

- 该 run 有两点污染，**只当参考**：① emb 固定 init 标度（`S_EMB=1391.7`）→ 训练中 emb 增长 5×，前向 `sat8` 饱和（≈±127 符号码）；② 重新标定后 24-batch 比训练内 8-batch val（最高 45.71%）低 1.3 点（该模型对 SH 标定敏感）。
- 但它说明：**去掉线性权重与移位量化并没有把准确率推过 45%**（更不是 48%+）。

**结论**：
1. **44% 天花板的主因是容量/架构**：int4/int8/float 三个重训变体 24-batch 都落在 43–45%，没有 48%+ 的迹象；393,728 参数、d=128、L=2、V=512 的表达力约就到 ~45%。
2. **4-bit 权重量化损失 ≈1.3 点**（int8 重训可收回）；**激活/移位/查表 ≈0.05 点**（可忽略，不是瓶颈）。
3. **代价（本轮只诊断、未改 RTL）**：int8 权重**装不下**——用 OOC 探针实测（`scripts/int8rom_probe/run.tcl`，`results/synth_int8rom/util_mode{2,0}.rpt`）：当前 int4 ROM（28,736×64 字）= **64 RAMB36**；同 64 位字宽改 int8（49,216×64 字）= **128 RAMB36**（Vivado 按 2^⌈log2 深度⌉ 配存储：28,736→32,768、49,216→65,536 字，所以不是"线性翻倍 85→170"，而是 ROM 64→128）。其余逻辑固定 ≈21.5 块 → int8 版总计 ≈ **149.5/140，仍装不下**（缺口 ~10 块）。72 位字宽（9 字节/字，理论 43,748 字 ≈ 86 块）装得下，但 OOC 探针 15 分钟未综合完，且数据通路要改成 9 字节取指 + 乘法器加宽，不是现成路径。**容量方向**：权重 ROM 在 32,768 字（2^15 档）以内不增块 —— 当前 28,736 字还剩 **4,032 字（≈64,512 个 int4 权重）**，例如 FFN 320→400（+3,840 字、+61,440 权重、+15.6% 参数）仍在 64 块内；更大 student（d=160/L=2 或 d=192/L=3）权重会超过 32,768 字 → 跳到 128 块 + 激活 BRAM 增长 → 装不下。per-group(32) int4 只需 +2 BRAM 但需 RTL 改乘法器，且需重新训练+重标定。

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
* **教师 v2 对照（12/15）**：`trained_v2c.npz` 44.06 → 43.88%（seq64）、42.74 → 42.55%（seq128），
  但 loss 2.51 → 2.43 / 2.55 → 2.47 —— 见 §3.5：更强教师提升的是 loss 不是 argmax 准确率。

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
6. **采样温度必须按 logit 尺度标定**（12/15）：学生 logit 去均值后 std ≈ 3.5×10⁴，RTL 的
   `d=(max-logit)>>shift` + `EXP_LUT=round(128*exp(-d/4))` 等效 scale=4·2^shift；原
   `shift=13`（≈ T=1）下 top1 仅 0.17、10.5% 概率落 256..511（词表外 token）→ 采样必乱码
   （v17 上板实测）。**标定到 shift=11（T=1）/12（T=2）**（约 0.23×/0.47× 温度）后板上
   可读（v18）。贪心路径 `b3b` 不受影响（逐位不变）。
7. **resume（`--init`）会明显退化**（12/15）：run A best 2.3304 后 resume 60k，8-batch
   val 在 42% 徘徊、res 23000 起掉到 35.8/34.8/36.3%；fresh 同配方重训（v2c）正常。
   需要续跑时先在 val 回升后再判，别直接拿 resume 的 best 当成果。
8. **`ref_int` 不会自动 reset**：同一 `Tessera` 对象连跑第二个 prompt 会串 KV/pos
   （v16 实测从第 14 token 起偏）→ 离线脚本每个 prompt 前 `m.reset()`
   （见 `gen_board_prompts.py` 注释与 `90` 问题 #20）。
9. **val 若恰落在 `extra=3` 的 recal 步 → 暂时崩，不是模型坏**（12/15）：重标定偶尔选到
   `SH_ADD extra=3`，该步 val 立刻掉到 2–10%（i8 @1000 2.36%、@13000 28.15%；float @6500 2.06%），
   下一个 recal 回到 extra=2 又恢复；训练本身继续收敛。看 500 步 val 曲线要对照 `[recal]` 行的 extra 判断，
   选 best ckpt / 终评都要用 24-batch 全量重测（`tools/tessera/eval_modes.py`），别信训练内 8-batch 数字。
10. **评测 ckpt 必须用与训练相同的权重格点**：`trained_i8.npz` 要 `--wqmax 127`，v16/v2 系列是 `--wqmax 7`；
    用错格点 = 换权重（`results/diag_quant.log` 里的 39.48% 就是 int8 ckpt 用 int4 格点评的假数）。
11. **float 学生 / 标定敏感**：`diag_float.py` 的 `_S_EMB` 由 init emb 定（固定 1391.7）；eval 进程必须先
    固定成同一个值（否则用训练后 emb 算 → 小 5× → 标度全错，24%）。该实验 emb 会饱和，结论只当参考。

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
7. **采样模式（v18 起）**：`CTRL[2]=1` 开采样、`CTRL[3]=1` 用 T=2（更散），`CTRL=1` 贪心；
   种子 LFSR 在 soft reset 时置初值、首 token 前 XOR prompt → 同 prompt 重复调用逐字节
   相同；`TOKEN` 低 8 位为 token（≥256 的越界 token 只读得到低 8 位，开放环评测看可读
   文本即可）。板上配方见 `results/_v18_board_all.tcl`（T=1: ctrl=5；T=2: ctrl=13）。
8. **若将来上 int8 权重**（§3.6 结论 3）：权重 ROM 64→128 块、总 BRAM ≈149.5/140 装不下（OOC 实测）；72 位字宽（9 字节/字）理论可到 ~86 块但探针未跑通，需先解决存储映射与乘法器位宽；
   本轮未改 RTL，生产权重仍是 v16 的 int4 44.06%。

> 铁律：`trained.npz`（历史）、`mem/`（v3 部署形态）都不要覆盖；本次产物是
> `trained_distill.npz` / `teacher.npz` / `trained_from_mem.npz`（证据）。

## 7. 改进轮（12/15 晚）：seq128 + 语料 v2 筛选、BPE、新评测尺

- **评测尺**：`tools/tessera/eval_v2.py` 全量 4 格（old100k/new1m × seq64/seq128，hard=True，
  bootstrap 95% CI，配对差 CI）。v16 = 43.859 / 42.784 / 44.289 / 43.264；旧 44.06 与新 old64
  43.859 差 −0.20 pt（不显著）。榜 `results/eval_v2/leaderboard.md`。
- **筛选 S0–S3（8k 步）**：S3（seq128×b32 + corpus_v2_train）最好（42.496/42.749/42.427/42.717）；
  语料 v2 显著好（+0.43~+0.50）、seq128 在 old128/new128 好（+1.74/+1.44）。
- **30k 满跑 `best_S3_30k`：v17 = 否**。四格全面低于 v16：Δacc = −1.545 / −0.389 / −1.851 /
  −0.562（CI 均不含 0），CE_uni +0.042~+0.091；且 best_30k 相比 S3@8k 无提升（new +0.012/−0.016）
  → 配方已到平台，问题在配置（seq128+corpus_v2 不如 v16 的 seq64+corpus_en）。根因：`teacher.npz`
  真实 seq128 仅 **47.80%**（`teacher.meta` 的 seq128 读数实为 seq64；`train_distill.py:295`
  `min(seq,128)`），seq128 蒸馏上限被教师压住。S0-30k 对照未启动。
- **BPE（V=512，`tools/tessera/bpe/`、`results/bpe/report.md`）**：bpb 2.79–2.88 vs 字节 3.56–3.67，
  Δbpb +0.74~+0.82，8/8 对照；但 Δbpb 是「BPE+corpus_v2(67.6MB,3.1×)」合并效应（teacher 同上下文
  净效应仅 +0.07~+0.17）；**"不改 RTL"不成立**：计算通路零改动，但 8-bit 传输外壳（PROMPT/FIFO/
  TOKEN 读回/预填、PL LCD 文本）+ 固件 BPE 编解码要改（~1–1.5 人日 + 上板回归）→ 值得集成，本轮未做。
- **部署闸门（教训）**：18:34 误把 `best_S3_30k` 当生产权重写入 `trained*.npz`/`mem/`，18:41 复评
  结果出来立即回退 v16（未建 v19 bit、未烧板）。**训练完成 ≠ 可部署**，上线前必须过评测闸门；
  回退 `mem/`/`params.svh` 用 `results/mem_v16_backup/`，**不要 `git checkout -- mem/`**（HEAD 是
  12-11 的 v7 旧 mem）。时间线/配方/证据见 `docs/90_experiment_report.md` §9、`results/exp/train_log.md` §5。

## 8. FFN 容量实验（12/15 19:00–20:02）：**不采用，生产保持 FFN=320**

- 探针 `tools/tessera/ffn_probe.py`（`TESS_FFN=<n>` + `ref_int.configure_ffn`/`patch_ffn`；同配方
  seq64/b32/T=1/α=0.5/lr 3e-4/warmup 500/recal 250/`teacher.npz`）：8k 步 S0=320 / F384 / F448 +
  F448 30k 满跑。
- eval_v2 四格（old64/old128/new64/new128）：v16 43.859/42.784/44.289/43.264；S0
  42.473/41.345/42.430/41.330；F384_8k 43.134/42.265/43.088/42.317；F448_8k
  44.138/43.223/44.089/43.336；F448_30k 44.323/43.010/44.156/42.901。
- 配对：F448_8k−S0 +1.666/+1.878/+1.659/+2.006（全 P=1.0）；F384_8k−v16 全负；F448_8k−v16
  +0.279/+0.439/−0.200/+0.072；F448_30k−v16 +0.464/+0.226/−0.134/−0.363；F448_30k−F448_8k
  +0.185/−0.213/+0.067/−0.435。→ 宽度只**加速收敛**、不改上限；30k 配方本身到平台。
- **装不下**：FFN=448 → w.mem 34,880 字 > 32,768 字悬崖 → BRAM 144.5/140 → place_design
  DRC UTLZ-1，无 bit；FFN ≤ 404 才装得下（FFN=384 → 31,808 字）。
- 坑（已修）：`run_distill` 恢复 `best_w` 后必须 `recalibrate(net)`（`best_w` 不含 sh/mul/shq
  校准表，否则末段 val 假跌 3+ pt；`run_distill` 与 `ffn_probe` 都已修）；eval_v2 需按 ckpt 形状
  推断 FFN，label 不能含 `/`、`--cmp` 要真实路径（标签撞车会覆盖 `trained_distill` 行与 σ_uni）。
- 完整账：`docs/90_experiment_report.md` §10；构建记录 `docs/20_verify.md` §8。

## 9. INT8 权重部署（12/15 21:10–23:15）：`trained_i8` → v20

- 生产权重由 int4（`trained_v16.npz`，FFN=320）换成 **int8**（`trained_i8.npz` → `trained.npz`/`trained_distill.npz`/`mem/`/`rtl/params.svh`）；
  配方不变（FFN=320、seq64、T=1、α=0.5）。int4 的 per-channel 重量化 / Pow2-RMSNorm / BFP / exp LUT / SH_* 全部沿用，
  只是权重每字节存 1 个 int8、ROM 改 3×32-bit 数组 + gram 分布式 LUT（γ）。
- eval_v2 四格（old64/old128/new64/new128）：int8 **45.199 / 44.254 / 44.949 / 44.029** vs v16 **+1.34 / +1.47 / +0.66 / +0.77**（CI 不含 0）；
  CE_uni 2.4769/2.5077/2.4649/2.4937；`results/eval_i8_check.log`、`docs/90` §12.1。
- 板级：v20 已上板，int8 golden **48/48×3**、采样 T=1/T=2 与 tb 一致；cycles **+10.1~10.4%**（174.9 tok/s）；BRAM 117.5/140；
  见 `docs/20_verify.md` §9、`docs/90` §12.6。
- 瓶颈：换成 int8 权重后「量化误差」已不是主要限制（权重 vs fp32 余弦 0.9997–0.99999）；
  剩余收益主要靠容量/架构/数据（见 `docs/90` §9–§10、`docs/70` §15）。

## 10. BPE-int8（v21，12/16 08:00–08:45）：BPE 词表真正上线

> v21 生产口径 = int8 格点重训的 BPE 学生 + 同尺评测 + 集成（9-bit 协议 + PL detok + 固件 tokenizer）。
> 完整版 `results/exp/bpe_i8_eval.md` / `.json`；执行计划 `results/exp/_v21_bpe_plan.md`；`docs/90` §13。

- **为什么重训**：12/15 的 `trained_bpe.npz`（sha 前缀 `76d548c7`）是 **int4 格点**（`W_QMAX=7`）训的；v20 部署是 int8
  （`W_QMAX=127`），int4 学生直接切 int8 格点导出会掉到 ~37–39%（diag_i8 教训）→ 必须重训。本次 `exp_bpe_i8.py`
  在 `Q.W_QMAX=127` + `T.q_ste` 下界 −8→−127 下重训，calib pin `[80,388,96,61,3]`；v16 配方：teacher `teacher_bpe.npz`
  （sha `aa38666169a5…`，v1 10.8M）、seq128×batch32（4096 tok/步）、30k 步 = 122.88M tok、lr 3e-4、warmup 500、
  recal 250、T=1.0、α=0.5、seed 20261210、`phase float`（STE int8 前向）。形状不变：FFN=320、393,728 参数、V=512、D=128/2 层/H=4。
- **训练结果**（`results/exp/bpe_i8_train.log`）：**30k 步完成无中断**、1618.9 s（~18.5 it/s）；**best_step=27500**，
  8-batch val best `4.1824 / 16.53%`；**全量 val 4.1793 / 16.53%**（T=1 同）；`[distill] best val loss 4.1793  acc 16.53%
  （T=1 裸 logits acc 16.53%）  30000 步 / 1619s`；val 4.80@500→4.35@2k→4.23@3k→4.18@27.5k（~10k 后平台 4.18–4.25；
  12/15 int4 学生 8k 时 4.31、best 4.2864 → int8 侧略好）。ckpt `tools/tessera/bpe/trained_bpe_i8.npz`，1,579,544 B，
  sha256 `a0bc635908c5c16a99d80740c4ed3575574182a94a0415ce00f8b4acb64cedbc`。
- **bpb 主表**（own-σ、全量窗口、hard=True 部署口径；`results/exp/bpe_i8_eval.json`）：

| 集 | 字节-int8 128（`trained_i8.npz`） | BPE-int8 128（`trained_bpe_i8.npz`） | Δbpb（byte−BPE） | 相对 |
|---|---|---|---|---|
| `eval_old_100k` | acc 44.254% · CE 2.5195 · **3.6349**（CI 3.6241–3.6462）· σ 34943.5 | acc 14.347% · CE 4.5489 · **2.8165**（CI 2.7982–2.8343）· σ 39490.8 · avgB 2.3300 | **+0.8184** | −22.5% |
| `eval_new_1m` | acc 44.029% · CE 2.4941 · **3.5983**（CI 3.5946–3.6021）· σ 34730.0 | acc 16.233% · CE 4.4229 · **2.7364**（CI 2.7306–2.7422）· σ 39436.8 · avgB 2.3319 | **+0.8619** | −24.0% |

  基线 `trained_i8.npz` = v20 生产 int8-味权重（sha 前缀 `2EAA3E4B8F21`；与 `trained.npz`/`trained_v20.npz`/`trained_distill.npz`
  字节相同，mtime 12-15 15:17）。**per-token acc 不可横比**（512 类 vs 256 类）：统一到字节，BPE 1.952/1.897 nats/B
  vs 字节 2.520/2.494 nats/B（old/new）。Δ 是阈值 0.05 的 16–17 倍；old/new bpb 的 95% CI 均不重叠。
- **8/8 配对**（Δbpb = byte−BPE，阈值 0.05）：同 token 预算 BPE128 vs 字节128 **+0.8184/+0.8619**；同字节上下文 BPE64
  （~149 B）vs 字节128 **+0.8111/+0.8575**；BPE56（~130 B）vs 字节128 **+0.8109/+0.8555**；短上下文 BPE28（~65 B）
  vs 字节64 **+0.7652/+0.8057**（old/new）→ 不是「BPE 上下文更长」的伪影。
- **跨 σ 稳健**（seq128）：BPE@字节σ 2.7395/2.6473；字节@BPEσ 3.9849/3.9633 → 任一 σ 下 BPE 仍优 0.90–1.23 bpb。
- **int4 参照**（12/15，`results/bpe/bpe_vs_byte.json`，seq128 own-σ）：字节 v16 3.6689/3.6152 → BPE-int4 2.8680/2.7946，
  Δ **+0.8010/+0.8206**；int8 相对 int4：字节 −0.034/−0.017、BPE −0.051/−0.058 → **Δ 不依赖格点**。旧 int4 数字
  本次只引用 12/15 记录；复核用 `eval_v2.set_grid(7)`（`I8_TENSORS=('emb',)`），裸 `ref_int`/`train` 是 int8 全张量口径、
  直接评 int4 ckpt 会静默按 int8 评。
- **归因诚实说明**：Δ 仍是「BPE 词表 + corpus_v2 数据」合并效应（字节基线 corpus_en 21.5MB vs BPE corpus_v2 67.6MB；
  teacher 自然温度同上下文净效应仅 +0.07–0.17）；byte-on-corpus_v2 对照未补。不影响「端到端 BPE+corpus_v2 更优」的集成决策。
- **标定口径脚注（lead 08:24 拍板，必读）**：主表**各自原生标定**——字节基线 `[116,101,115,115,101,114,97,33]`
  （= `b"tessera!"`，其训练/12-15 评测口径）；BPE 用 pin `[80,388,96,61,3]`（= `quantize.CALIB_PROMPT`，与其 recal 对齐）。
  **「同尺」= 同评测协议（窗口/σ 规则/n-boot/切分），不是同一条标定 id 串。** 反例（仅警示、不进主表）：把 BPE pin 喂给
  字节模型（id 388 ≥ 256 落在未训练 emb 行）→ 标定崩：old128 acc **21.363% / bpb 4.5017**、new128 **23.601% / 4.4100**
  （JSON `evals.*.byte_under_bpe_calib`）。⚠️ `eval_i8_check.py` 未改直接跑现在也得 **21.363%**（默认 `CALIB_PROMPT` 已是
  BPE ids）；复现字节基线必须显式传字节 tokens（`calibrate(tokens=[116,101,115,115,101,114,97,33])` 或
  `eval_bpe_i8.py --byte-calib-tokens …`），才复现 44.254%。
- **生成**（贪心，同 prompt，250 B；`bpe_i8_eval.json → gen`）：
  - BPE-int8（ctx=128 tok；124/122/83 tok）：`most marked in his heard of so me.  It was the moother came of so, the most
    marked in\nthe heard of so mean, but the marge of soo, the pions of so me.  It was the most most most side the marge of so
    me. …`；`side of fave the bread, as the bread, as the corner, as the mootty of so me. …`；`of so me.  It was the moother
    fave the moother in\nthe marks of so me.  It was not not not not not …`（长循环）。
  - 字节-int8（ctx=128 tok）：`so so so so …` / `the so so … the see the some …` / `the see the so so …`（塌缩，与 12/15
    字节 v16 `seemether the say…` 同病）。
  - → BPE-int8 出**词级英文**（真实词、标点/换行），明显优于字节-int8；与 12/15 int4 BPE 生成同档，但**对 prompt 响应弱**、
    有重复循环/词法错误，仍远弱于 teacher。板端 T=1 采样/实拍未验证；同 NGEN=48 步 BPE 出字 ~96–112 B（~2.0–2.3 B/tok）
    vs 字节 48 B。
- **风险**：① 生成/上板验收未做（bpb 结论不依赖生成，可读性收益需上板实拍）；② 学生容量瓶颈（0.39M，val 平台 4.18–4.20
  vs teacher token acc 34.6%；bpb 是学生侧下界；加宽会改形状，不做）；③ 归因含 corpus_v2 数据效应；④ 标定误用陷阱（上条）；
  ⑤ int4 旧 ckpt 裸跑会按 int8 误评（需 `eval_v2.set_grid(7)`）；⑥ RTL/固件非零改动（见下）。
- **集成增量**（`_v21_bpe_plan.md`、`docs/90` §13）：换权重 `trained_bpe_i8.npz` → `trained.npz`/`trained_distill.npz`
  （v20 备份 = `trained_i8.npz`；形状/尺寸不变，复用导出布局）；`quantize.CALIB_PROMPT=[80,388,96,61,3]`；
  协议契约：token 9-bit 0..511、0=EOS、PROMPT clear=`0x200`（旧 0x100 与 token 256 冲突）、TOKEN 读
  `{fifo_empty, tok[8:0]}`（bit9=空）、FIFO 16×9-bit、prompt_ram 9-bit、`sched:746 etok` 去截断、默认 prompt
  `"It was the best of times, it was"`→12 token `[39,93,162,121,62,409,149,287,355,170,83,135]`；PL detok：
  `mem/hex/detok.mem`（512×64-bit，`emit_rtl_tables.py`）+ `rtl/tok_detok.sv`（≈+1 BRAM36）；固件：`sw/tess_tok.h`
  （`emit_fw_tables.py`：512 decode + 422 merge + base 表）+ `sw/tess_main.c`；golden/tb/tools 按 BPE 口径重做
  （`gen_vectors.py` PROMPT、`prompt.mem` 9-bit、`tb_model/tb_axil/tb_sample`、`golden*.json`、`run_all.py`）；
  `docs/66_int8.md` v21 节 + `CONTRACT`/`README` 同步。**计算/权重/量化数学零改动；RTL 仍有小改（9-bit 外壳 + detok）。**
- **证据**：`results/exp/bpe_i8_eval.md`、`bpe_i8_eval.json`/`.log`、`bpe_i8_train.log`、`trained_bpe_i8.meta.json`；
  `tools/tessera/bpe/{exp_bpe_i8,eval_bpe_i8}.py`；`results/exp/deploy_v21_sim*.log`（仿真 ALL PASS，08:43）；
  训练/评测/上板记录见 `docs/90` §13、`docs/20_verify.md` §10。
