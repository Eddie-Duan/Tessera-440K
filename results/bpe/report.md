# BPE 词表 vs 字节词表：同参数对照实验报告（task-4 / bpe-exp）

日期：2026-12-15 · 负责人：bpe 代理 · 状态：**完成**（学生训练因外部 GPU 争用 OOM 中断于 ~20.1k/30k 步，best ckpt = step 10500；结论不受影响，见 §2）

---

## 0. 结论（TL;DR）

| 口径 | 字节 v16 基线 | BPE 学生（0.39M，同参数） | Δbpb | 相对 |
|---|---|---|---|---|
| eval_old_100k，seq128↔128（own-σ） | 3.6689 | **2.8680** | **+0.8010** | +21.83% |
| eval_old_100k，seq56(≈130B)↔128（同字节上下文） | 3.6689 | **2.8714** | **+0.7976** | +21.74% |
| eval_new_1m，seq128↔128（own-σ） | 3.6152 | **2.7946** | **+0.8206** | +22.70% |
| eval_new_1m，seq56(≈130B)↔128（同字节上下文） | 3.6152 | **2.7957** | **+0.8195** | +22.67% |

- **bpb 改善 +0.74…+0.82（20.5%–22.7%），8/8 对照全部 ≫ 0.05 阈值** → **判定：值得集成**（按端到端配方口径，见 §4 的归因限定）。
- 改善**不是评测口径伪影**：① 8 个对照含 4 组「同字节上下文」对照，仍 +0.74–0.82；② 跨 σ 双向稳健：BPE 在字节 σ 下 bpb 更低（2.7991 / 2.7135），字节 v16 在 BPE σ 下更差（3.9910 / 3.9600）；③ 留出的 eval_new（5 本未见书）上增益更大（+0.82）；④ 自然温度 teacher 对照方向一致（§3.5）。
- **生成质量明显变好**：BPE 学生 greedy 250B 是「英文词 + 局部碎片」；字节 v16 greedy 是 `the see the see…` 退化循环（§3.6）。但 BPE 学生仍明显弱于其 teacher（词法无意义串 "bready/sticed/pecectings"），板端 T=1 采样实际效果仍需上板验证。
- **「不改 RTL / 零改动」不成立**：计算通路（V=512、`token_out[8:0]`、emb 9-bit 索引）确实**零改动**、权重形状不变（`trained_bpe.npz` 与 `trained_distill.npz` 同为 1,579,544 B）；但**传输外壳仍是 8-bit**：PROMPT/FIFO/TOKEN 读回/预填路径（`tess_axil.sv`、`sched.sv`）与 PL 侧 LCD 文本输出（`tess_top.sv`）必须改，固件要加 BPE 编/解码器。清单见 §5，估工 ~1–1.5 人日 + 上板回归。
- 关键风险：① Δbpb 是「BPE 词表 + corpus_v2（67.6MB，3.1× 数据）」相对「字节 + corpus_en（21.5MB）」的**合并效应**，tokenization 与数据量未完全分离（teacher 同上下文自然温度对照只 +0.07–0.17，见 §3.5/§4）；② 学生只训到 10.5k/30k best（OOM），且 0.39M 容量对 512 类 softmax 更吃力（学生/teacher acc 比 0.42，字节侧 0.79）；③ 量化标定 token、golden/tb 全链路要重做；④ prompt 含 7 个词表外 ASCII（`# < > @ \ ^ ~`）需固件转义策略。

计数口径见 `results/bpe/bpe_vs_byte.json`（16 行：12 行模型行 + 4 组 delta + 4 项 leaderboard 自检）；逐次原始日志 `results/bpe/eval_final.log`。

---

## 1. 实验设置

### 1.1 语料与留出（data 代理产出，sha256 已核对）

| 文件 | 字节 | 说明 |
|---|---|---|
| `tools/tessera/data/corpus_v2_train.txt` | 67,559,820 | `corpus_en.txt[:-100000]` + 非留出新书清洗文本；136,121 docs（含 EOS） |
| `tools/tessera/data/eval_old_100k.bin` | 100,000 | `corpus_en.txt[-100000:]`（逐字节）→ **未进 BPE 训练**（`build_corpus_v2.py:7-9,245-246,314`）；但**是字节 v16 的 val/选模集**（存在对字节基线有利的轻微选择偏差，若影响则低估 BPE 增益） |
| `tools/tessera/data/eval_new_1m.bin` | 1,000,133 | 留出书 43/215/394/16389/19942 的清洗文本，按整篇文档截断 ≥1M；**两边都未见**；非 ASCII=0 |
| 训练/验证切分 | — | 前 66,559,820 B → `train_tokens.npy`（28,791,238 tok）；末 1,000,000 B → `val_tokens.npy`（435,060 tok）；两者合起来恰为 corpus_v2_train 的 67,559,820 B |

BPE 的 val 是 corpus_v2_train 末 1MB（不是 eval_old/eval_new），与两份评测集按文档不相交。

### 1.2 BPE tokenizer（自写，无外部依赖）

- 实现：`tools/tessera/bpe/bpe.py`（训练/编解码/载入）+ `build_tokens.py`（建词表+编码 npy）→ `tokenizer.json`（18,556 B）、`build_meta.json`、`train_tokens.npy`、`val_tokens.npy`、`eval_old_tokens.npy`、`eval_new_tokens.npy`；构建耗时 196.0 s，日志 `results/bpe/build.log`。
- **基座 = 语料实际字节字母表 90 个**（升序）：`0x02`(EOS) + `0x0A`(\n) + 可打印 ASCII `0x20,0x21,0x22,0x24…0x7D`。语料里没有的 7 个 ASCII：`#`(0x23) `<`(0x3C) `>`(0x3E) `@`(0x40) `\`(0x5C) `^`(0x5E) `~`(0x7E) 不在词表（prompt 输入需处理，见 §5/§6）。
- **ID 约定**：`id < 90` → `base_bytes[id]` 单字节；`id = 90+m` → 第 m 条 merge；**EOS 是基座 token，id=0**（=字节 `0x02`，不参与 merge）；总 **V=512**（90 base + 422 merges）。无 pre-tokenization，merge 可跨词/空白边界；编码按 merge rank 顺序左到右 greedily 应用。
- 词表统计：token 长度分布 `{1B:90, 2B:150, 3B:135, 4B:80, 5B:33, 6B:15, 7B:9}`，最长 7 B；前几条 merge：`90="e " 91="th" 92="d " 93="t " 94="s " 95="in" 96="er" 97="an" 98=", " 99=" th" 100="on" 101="en"`。解码表 `id_to_bytes_hex` 512 项，编码用 `bytes→id` LUT + 422 条 merge 规则。
- **实测压缩率**（`results/bpe/tok_stats.json`）：train **2.312 B/tok**；eval_old **2.330**（42,919 tok / 100,000 B，roundtrip ✓）；eval_new **2.332**（428,894 tok / 1,000,133 B，roundtrip ✓）。即 128 token 上下文 ≈ **298 字节**（原 128 字节），48 token 生成 ≈ **96–112 字节**（原 48 字节）。
- 词表使用分布（eval_old / eval_new）：基座单字节 token 占 **27.77%**；`id<256` 占 **78.7% / 78.4%**；**`id≥256` 占 21.3% / 21.6%**（即 1/5 目标 token 的 id 需要第 9 位）；基座 token 贡献的字节占 11.9%。若强行用 256-token 子集（90 base + 前 166 merge）以保 8-bit 传输：avgB 降到 1.90/1.91、token 数 +22%（52,554 / 524,988），且需重训，增益预期大幅缩水 → **不建议**，见 §5。

### 1.3 模型与训练配方（同结构、同 token 预算/步）

- **Teacher（v1 配方 + 同 4096 tok/步）**：`Teacher(d=384,L=6,H=12,F=1024)`，10,818,048 参数；**seq128 × batch32**（=4096 tok/步，与 v1 的 64×64 同预算），6000 步=24.58M tok，lr 3e-4（v1 为 6e-4，`--lr` 默认值；其余同 v1：cosine+500 warmup、wd 0.01、clip 1.0、seed 20261210），323 s 墙钟 327.9 s。产物 `tools/tessera/bpe/teacher_bpe.npz` + `.meta.json`；日志 `results/bpe/teacher.log`。
  - 轨迹（val）：@500 4.0730/14.85% → @1000 3.3025/25.00% → @2000 2.9934/29.52% → @3000 2.8832/31.22% → @4000 2.8142/32.40% → @5000 2.7740/33.31% → @6000 **2.7520 / 33.75%**(seq64 in-run) ；meta seq128 **2.7076 / 34.64%**（BPE teacher 训于 128，此 seq128 数为真）。
- **Student（v16 配方，不改结构/超参）**：`TessNet(hard=False, seed=20261210)`，393,728 参数；`exp_bpe.py distill --steps 30000 --seq 128 --batch 32 --lr 3e-4 --warmup 500 --recal 250 --val-every 500 --phase float --T 1.0 --alpha 0.5 --teacher tools/tessera/bpe/teacher_bpe.npz --out tools/tessera/bpe/trained_bpe.npz`；KD loss 同 v16（`T=1.0`、`alpha=0.5`、per-channel recal 每 250 步、Pow2-RMSNorm、int4/int8 straight-through 仅 qat 阶段）；随机初始化（同 v16 30k 蒸馏流程，无 `--init`）；logits `std=31385.8`（v16 为 31439）；teacher logits std 2.699。日志 `results/bpe/student.log`。产物 `tools/tessera/bpe/trained_bpe.npz`（best-val 权重）。
- 与字节基线 `tools/tessera/trained_distill.npz`（v16）：**同结构、同参数、同 token 预算**（4096 tok/步）；差异仅 = 词表/切分 + 训练数据（corpus_v2 67.6MB vs corpus_en 21.5MB）+ 步数（20k 实跑 vs 30k）。

### 1.4 评测协议（与 eval 代理/leaderboard 对齐，同一段代码路径）

- `tools/tessera/bpe/eval_bpe.py`：全量不重叠窗口（`x=tok[i:i+seq]`, `y=tok[i+1:i+seq+1]`，`i=0,seq,…`）；`hard=True` 部署口径；EOS 计入；`z=lg-mean(lg)`，`σ=mean z.std(-1)`（前 32 窗口），`CE_cal=mean F.cross_entropy(z/σ,y)`，`acc=mean(argmax==y)`；`bpb=CE_cal/(ln2·avg_bytes_per_token)`，`avg_bytes_per_token = target_bytes/n_tokens = Σ len(token_bytes[y])/n_tokens`（字节级=1.0，同段目标字节）。
- **own-σ 为主**（每个模型归一化自己的 logit 尺度，固定温度代理，非自然似然）；seq128 行另做**交叉 σ 稳健性**（BPE 用字节 σ 评、字节用 BPE σ 评）。
- 字节基线：`tools/tessera/trained_distill.npz` 在同一字节文本、同一窗口上自算。**自检：4/4 与 `results/eval_v2/leaderboard.md` 的 v16 数逐位一致**（old64 3.6219、old128 3.6689、new64 3.5608、new128 3.6152；acc/CE 同）；eval 代理另做了 8/8 字节自检（|Δ|≤0.002）。eval 代理已把本实验 8 个 `eval_*.json` 并入 leaderboard 附录 B。
- 模型选择：BPE 学生未在 eval_old/eval_new 上调参（ckpt 按 corpus_v2 val 选）；字节 v16 的 ckpt 按 eval_old（=corpus_en 尾）选（见 §1.1）。

---

## 2. 训练过程、OOM 与 ckpt 事实

| 项 | 值 |
|---|---|
| 计划 | student 30,000 步 × 4096 tok/步 = 122.9M tok，ETA ~35–40 min（17:32 起） |
| 实跑 | 到 **step 20,000**（1400.0 s、14.3 it/s、81.9M tok）；val@20000 之后下一次 backward 时 **CUDA OOM**（外部进程占卡；约 17:57，step ~20.0–20.5k 间）被中断；`student.log` 末尾为 traceback |
| **best ckpt** | **`trained_bpe.npz` = 训练期 best-val 权重，step 10500 首次达 val 4.2864/14.46% 时保存（mtime 17:43:59）**；之后 11k–20k val 在 4.29–4.34 未再刷新（@20000 4.2951/14.32%） |
| ckpt 复载 | 对同 val 切片实测 val 4.2836 / acc 14.68%（与 in-run 4.2864 的差来自 recal 重标定，非不同步数） |
| 早期 val | @500 4.8900/2.95% → @1000 4.724?… → @6500 4.3134/13.04% → @7500 4.2922/14.11% → **@10500 4.2864/14.46%（best）** |
| 是否续训 | **否**。理由：① val 7.5k–20k 已平台（4.29–4.34），30k 预期增益 ≲0.02 bpb；② OOM 主因是外部占卡（当时 train 代理/其它作业），不是配方；③ 结论对 0.02 bpb 不敏感；④ 当前 GPU 空、train 代理要重启 30k（~18:36 后落盘）。若需 30k ckpt 可另排期重跑（~35 min），预期不改变判读 |

> 备注：18:02:16 train 代理的 30k 训练 OOM 与我 18:02:19–18:02:33 的 250B greedy 生成时间重叠（我的生成 ~1–2GB 显存）；此后我只跑了 45s 的 teacher 前向（18:04:19–18:04:45），18:04:45 后我未再占卡。已与 eval、train 侧同步。

---

## 3. 评测结果

### 3.1 主表（own-σ，全量窗口，hard=True；`results/bpe/eval_{old,new}_seq*.json`）

**eval_old_100k**（100,000 B；字节 v16 的 val 集；未进 BPE 训练）：

| 模型 | seq | 有效字节上下文 | acc% | CE_cal (nats/tok) | avgB/tok | **bpb** | n_win | n_tok | σ_own |
|---|---|---|---|---|---|---|---|---|---|
| byte v16 | 64 | 64 B | 43.86 | 2.5105 | 1.000 | **3.6219** | 1562 | 99,968 | 35171.5 |
| byte v16 | 128 | 128 B | 42.78 | 2.5431 | 1.000 | **3.6689** | 781 | 99,968 | 35044.4 |
| BPE student | 128 | ≈298 B | 12.21 | 4.6319 | 2.330 | **2.8680** | 335 | 42,880 | 39270.9 |
| BPE student | 64 | ≈149 B | 12.20 | 4.6385 | 2.330 | **2.8721** | 670 | 42,880 | 39284.6 |
| BPE student | 56 | ≈130 B | 12.17 | 4.6374 | 2.330 | **2.8714** | 766 | 42,896 | 39192.9 |
| BPE student | 28 | ≈65 B | 11.93 | 4.6511 | 2.330 | **2.8799** | 1532 | 42,896 | 39012.7 |

**eval_new_1m**（1,000,133 B；5 本留出书，两边均未见）：

| 模型 | seq | 有效字节上下文 | acc% | CE_cal (nats/tok) | avgB/tok | **bpb** | n_win | n_tok | σ_own |
|---|---|---|---|---|---|---|---|---|---|
| byte v16 | 64 | 64 B | 44.29 | 2.4681 | 1.000 | **3.5608** | 15627 | 1,000,128 | 34721.4 |
| byte v16 | 128 | 128 B | 43.26 | 2.5059 | 1.000 | **3.6152** | 7813 | 1,000,064 | 34709.9 |
| BPE student | 128 | ≈298 B | 14.41 | 4.5170 | 2.332 | **2.7946** | 3350 | 428,800 | 39174.1 |
| BPE student | 64 | ≈149 B | 14.31 | 4.5186 | 2.332 | **2.7956** | 6701 | 428,864 | 38961.2 |
| BPE student | 56 | ≈130 B | 14.29 | 4.5188 | 2.332 | **2.7957** | 7658 | 428,848 | 38869.6 |
| BPE student | 28 | ≈65 B | 13.99 | 4.5323 | 2.332 | **2.8041** | 15317 | 428,876 | 38610.1 |

> `seq` 是 token 数；"有效字节上下文" = seq × avgB（≈2.33）。`eval_old` 的 BPE bpb 略高（2.87 vs 2.80）且 acc 略低（12.2 vs 14.4），符合 old 集更「旧书风格」+ 字节 v16 在 old 上调过 ckpt 的预期。

### 3.2 判定表（8 个对照，全部通过 Δ≥0.05 阈值）

| 评测集 | BPE seq | 字节参照 seq | 字节 bpb | BPE bpb | **Δbpb** | 相对 | 同字节上下文？ |
|---|---|---|---|---|---|---|---|
| old | 128 | 128 | 3.6689 | 2.8680 | **+0.8010** | +21.83% | 否（BPE 视 298B） |
| old | 64 | 128 | 3.6689 | 2.8721 | **+0.7969** | +21.72% | 是（≈149B vs 128B） |
| old | 56 | 128 | 3.6689 | 2.8714 | **+0.7976** | +21.74% | 是（≈130B vs 128B） |
| old | 28 | 64 | 3.6219 | 2.8799 | **+0.7420** | +20.49% | 是（≈65B vs 64B） |
| new | 128 | 128 | 3.6152 | 2.7946 | **+0.8206** | +22.70% | 否（BPE 视 298B） |
| new | 64 | 128 | 3.6152 | 2.7956 | **+0.8196** | +22.67% | 是（≈149B vs 128B） |
| new | 56 | 128 | 3.6152 | 2.7957 | **+0.8195** | +22.67% | 是（≈130B vs 128B） |
| new | 28 | 64 | 3.5608 | 2.8041 | **+0.7567** | +21.25% | 是（≈65B vs 64B） |

所有对照 `verdict_vs_threshold=integration_worthwhile`（阈值 Δbpb ≥ 0.05）。**注意**：Δbpb 对「字节参照取 seq64 还是 seq128」敏感（字节 64 比 128 好 ~0.05–0.06 bpb），所以 28↔64 那两行 Δ 小 ~0.06；即使如此仍 +0.74/+0.76。

### 3.3 跨 σ 稳健性（seq128；`results/bpe/eval_{old,new}_seq128.json`）

| 口径 | old 128 | new 128 |
|---|---|---|
| 字节 v16（own-σ） | 3.6689 | 3.6152 |
| BPE student（own-σ，主口径） | 2.8680 | 2.7946 |
| BPE student **在字节 σ 下** | **2.7991**（CE 4.5207） | **2.7135**（CE 4.3859） |
| 字节 v16 **在 BPE σ 下** | **3.9910**（CE 2.7664） | **3.9600**（CE 2.7449） |
| Δ（byte-σ 口径：字节 own vs BPE@byte-σ） | +0.8698 | +0.9017 |
| Δ（BPE-σ 口径：字节@BPE-σ vs BPE own） | +1.1230 | +1.1654 |

→ 无论用哪边的温度，BPE 都赢 0.80–1.17 bpb；own-σ 既不是 BPE 的优势来源，也不能翻盘。另：两组 own-σ 的 σ 量级一致（BPE 39.2k vs 字节 35.0k，比值 1.12），不存在「BPE 靠更小温度取巧」。

### 3.4 per-token acc 为什么不能直接比

BPE 的 per-token acc 只有 12–14%（512 类，且 21% 目标 token 是合并 token）；字节 v16 是 43–44%（256 类，~5.4 bits/token 可分性）。**两者单位不同，不可横比**。统一到字节：BPE 的 CE 4.63 nats/tok ÷ 2.330 B/tok = 1.99 nats/B vs 字节 2.54 nats/B；bpb 2.87 vs 3.67。per-token acc 的下降是词表变大 + 合并 token 更难预测的预期结果，不构成「模型变差」的证据；反之，若只看 acc 会得出错误结论。

### 3.5 自然温度 teacher 对照（bayes/上限参考，**非 deploy 口径**；`results/bpe/teacher_eval.json`）

raw softmax CE（无 σ 标定），full window，seq64/seq128，`bpb=CE/(ln2·avgB)`：

| teacher | 训练数据/步数 | old seq64 | old seq128 | new seq64 | new seq128 |
|---|---|---|---|---|---|
| byte `teacher.npz`（10.8M，v1） | corpus_en 21.5MB；6000 步；训于 seq64 | 2.1614 (acc 55.29%) | 2.7142 (47.80%) | 1.9494 (58.64%) | 2.5383 (50.80%) |
| BPE `teacher_bpe.npz`（10.8M，v1 配方） | corpus_v2 67.6MB；6000 步；训于 seq128 | 2.0910 (25.21%) | 2.0737 (25.85%) | 1.7805 (31.97%) | 1.7568 (32.72%) |
| Δbpb（byte − BPE） | — | **+0.070** | **+0.640** | **+0.169** | **+0.781** |

- **同上下文（seq64）**：BPE 只快 **0.07–0.17 bpb**；seq128 上 byte teacher 退化（训于 64，长上下文 OOD），Δ 才到 0.64–0.78。**且混杂**：BPE teacher 用了 3.1× 数据。→ 大模型上 tokenization 本身的净收益有限；学生侧 +0.8 主要来自「小模型 + 128-token 有效上下文 ×2.33 + 数据」，见 §4。
- **陷阱提醒**：`tools/tessera/teacher.meta.v1.json` 的 `val_loss_seq128=1.4757/val_acc_seq128=0.5586` **其实是在 seq64 上量的**（`train_distill.py` run_teacher 里 `va_b128 = batches(va, min(args.seq,128), 16, 12)`，seq64 → 64）；byte teacher 真 seq128 是 47.80%/1.8814。BPE teacher 训于 128，其 seq128 数（2.7076/34.64%）为真。若引用请用 `teacher_eval.json`。
- teacher 自然温度 bpb 与 §3.1 学生 own-σ bpb **不可比**（温度口径不同）；BPE teacher 在其 val（corpus_v2 末 1MB）上 2.7076 nats/tok → ≈1.70 bpb（自然温度），学生 2.87（own-σ）→ 仍有明显 headroom。

### 3.6 生成样例（贪心；prompt 相同；`results/bpe/gen.json`、`gen_ngen48.json`）

BPE 学生 greedy，250 字节（`exp_bpe.py gen --max-bytes 250`；ctx=128 token）：

- prompt `It was the best of times, it was the `（127 tok / 250 B，1.97 B/tok）：
  > please of such bready and sticed himself came of so
  > still stained to a sttained to amment, the patic corned in
  > the heard and still corned in
  > the pasting the side and still came of such corned in
  > the heard and still came still corned in
  > side and still
- prompt `The door opened and `（116 tok / 250 B，2.16 B/tok）：
  > and the please of so
  > the heard and some pecectings of such came of stain, but the pasting the side and some please of such came of his heard and some motting the side and some please of such came of his heard and some motty of so
  > some motty of such c
- prompt `In the beginning `（126 tok / 250 B，1.98 B/tok）：
  > and some mottings of such corner, the heard and some motting the side and some mootty and side and still came of such corner, the heard and still corner, the heard and still corn, the pastings of so
  > still corn, the pasting the side and still came of

字节 v16 greedy，同 prompt 250 字节（ctx=64 / ctx=128 token）：

- prompt1 ctx64：`seemether the say the say the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the `（"the see" 循环）
- prompt1 ctx128：`seemether the say the say the see the seemetion of the seemether the say the seell the the the the senee the the   art sten the tro t  the s the the strecen stred the the the stee the to t  the s the s the trore ceee s the s   at t the s oreee the th`
- prompt2 ctx64：`the seemeth the seemether the seemeth the say the say the see the see the say the see the see the see the say the see the see the say the see the see the see the see the see the see the see the see the see the see the see the see the see the`
- prompt3 ctx64：`the seemered the seemether the say the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the see the`

→ **BPE 生成明显更像英文**（真实词、句子结构、少退化循环；仍有词法错误/语义重复）；字节 v16 greedy 两种 ctx 都塌缩为 `the see/seemether` 循环。与仓库既有结论一致（v16 贪心会塌缩，板端默认 T=1 采样）。

**NGEN=48 视图**（`gen_ngen48.json`；板端 `NGEN=48`）：BPE 48 token → **96–109 B** vs 字节 48 token → 48 B；同样 48 步，BPE 出字量 ~2.1×：
- prompt1 BPE：`please of such bready and sticed himself came of so\nstill stained to a sttained to amment, the p`（96 B）；byte ctx128：`seemether the say the say the see the seemetion `（48 B）
- prompt2 BPE：`and the please of so\nthe heard and some pecectings of such came of stain, but the pasting the side and some p`（109 B）；byte ctx128：`the seemeth the seemether the seemeth the say th`（48 B）
- prompt3 BPE：`and some mottings of such corner, the heard and some motting the side and some mootty and side and `（99 B）；byte ctx128：`the seemered the seemether the say the see the s`（48 B）

**Teacher 参考**（自然温度 greedy；`teacher_eval.json`）：BPE teacher ~800 B：`most sense of that\nsort of five minutes in such an interest in consequence of manner\nand sensations of fear or interesting and interesting interests, …`（可读但重复）；byte teacher 250 B：`same thing that he was a sort of strange\nand the same that he was that wat wot wardiny thwhe was allesinchsoune thathawasstenreamathlenatingeaniminorpinarrheinnasstoonenrnouthlooneshelevn andereshintheanideed the the thinted their oforteses, theses a`（词级乱码）。→ BPE 的生成优势在 teacher 侧也成立；学生侧仍有大差距（学生输出词法错误明显多于 teacher）。

---

## 4. 判读

1. **bpb 改善明显且远超阈值**：8/8 对照 Δbpb +0.742…+0.821（20.5%–22.7%），阈值 0.05 的 15–16 倍。不是口径伪影（同字节上下文、交叉 σ、留出集 new 更大增益、teacher 自然温度方向一致）。
2. **对部署最相关的是「同 NGEN 步数下每字节信息」**：板端每 token 一次 forward；BPE 同 48 token 覆盖 ~2.3× 字节且每字节 CE 更低（1.99 vs 2.54 nats/B）。即使只按「同字节上下文」比较，BPE 仍 +0.74–0.80 bpb。
3. **生成质量**：BPE 学生 greedy 明显比字节 v16 可读（词级 vs 循环塌缩）；但学生远弱于 teacher（词法错误、重复），板端 T=1 采样与 detokenizer 需上板实拍确认。
4. **归因诚实说明**：本实验按任务设计要求，BPE 用 corpus_v2（67.6MB），字节基线 trained_distill 用 corpus_en（21.5MB）。因此 Δbpb 是**「BPE 词表 + 3.1× 更多/更多样数据」的合并效应**；同参数 teacher 自然温度、同 seq64 对照只 +0.07–0.17（且仍混杂），提示大模型上 tokenization 净收益小、小模型端到端收益大（有效上下文 128→298 B、每步覆盖 2.33× 字节、训练轮数 2.8 vs 5.7）。**若要把 Δ 归因到 tokenization 单独一项**：需补一版 byte v16 配方在 corpus_v2 上的对照（30k 步 ~35–40 min；待 train 代理 30k 完成后可用卡），预期 byte-on-v2 会比 byte-on-en 好一些，但不太可能抹平与 BPE 的 0.8 差距（teacher 同数据量对照与同字节上下文对照都指向 BPE 仍优）；不补也不影响「集成 BPE+corpus_v2 端到端更好」的决策。
5. **集成判读**：**值得集成**（Δ≥0.05，且幅度 ~+0.8）。但**不能宣称零 RTL 改动**；按 §5 清单落地，分两阶段：先做 9-bit 传输 + 固件 BPE 编解码（小改，可先只保 UART 文本、LCD 暂显示 token 占位），再做 LCD 文本 detokenizer/显示迁移与 golden 全链路重做。

---

## 5. 集成清单（若决定集成）

### 5.1 表与算法（tokenizer；`tokenizer.json` 为唯一真源）

- **decode 表**：512 项 `id→bytes`，最长 7 B（固定 8 B/项：len + 7B = 4 KB；或变长表 ~1.4 KB + 512×2B 偏移）。固件 `detokenize(ids) → bytes`：逐 id 查表追加，遇 `id==0`(EOS) 停。
- **encode 表**：256 B `byte→base_id` LUT（不在字母表的 7 个 ASCII + 非 ASCII → 转义策略见 §5.4）+ 422 条 merge `(a,b)→new_id`（rank 顺序；rank 查找可用 512×512 稀疏/开放寻址表而非 512²=256K 表；固件按 rank 循环、每次合并一对，prompt ≤32 B，O(422×32) 可忽略）。建议加 `tools/tessera/bpe/emit_fw_tables.py` 从 `tokenizer.json` 生成 C 数组/头文件（尚未写，列入待办）。
- **EOS**：`id=0` 即 EOS（`eos_id=0`）；固件判 `token == 0` 停（比旧 `c==0x02` 干净，旧注释「某些 token 低 8 位恰为 0x02」的坑消失）。`sw/tess_main.c:67 TESS_EOS 0x02`、`:258`、`:260` 的日志文案需换。

### 5.2 RTL：计算通路零改动，传输/显示外壳**必须改**（不是零 RTL 改动）

**已天然支持（零改动）**：`rtl/sched.sv:57` `output logic [8:0] token_out // argmax 0..511`，`:1037 token_out <= best_n`；emb 9-bit 索引、V=512、权重形状/`mem/*.mem` 尺寸（同 trained_distill）；TMAX=128、`NPM=32`（`sched.sv:93`）、`NGEN=48`（`tess_axil.sv:50`、`tess_top.sv:41`）。

**必改点（9-bit 传输 + 文本输出）**：

| 位置 | 现状 | 改法 |
|---|---|---|
| `rtl/tess_axil.sv:217` | `prompt_ram [0:31]` 8-bit | 改 9-bit（32×9，LUTRAM 仍极小） |
| `rtl/tess_axil.sv:292` | `assign pdata = {1'b0, prompt_ram[paddr[4:0]]}` | `assign pdata = prompt_ram[paddr[4:0]]`（保持 9-bit） |
| `rtl/tess_axil.sv:400` | `prompt_ram[prompt_ptr] <= w_data_r[7:0]` | `<= w_data_r[8:0]` |
| `rtl/tess_axil.sv:384` | `prompt_clr_fire = prompt_wr_fire && (w_data_r[8:0] == 9'h100)` | **冲突**：token id 256 恰为 `0x100`！必须换 clear 编码（如 `w_data_r[9] && w_data_r[8:0]==0`，即 0x200；或挪到独立寄存器/CTRL 位） |
| `rtl/tess_axil.sv:311,317,324` | `fifo_mem [0:15]` 8-bit；`tok_head` 8-bit；`fifo_mem[fifo_wp] <= token_out[7:0]` | FIFO 改 9-bit（16×9）；`tok_head` 9-bit；存 `token_out[8:0]` |
| `rtl/tess_axil.sv:492` | `rd_data = {23'd0, fifo_empty, tok_head[7:0]}`（bit8=empty） | 9-bit token + empty：如 `{22'd0, fifo_empty, tok_head[8:0]}` → bit9=empty、bits8:0=token（或 empty 移到 STATUS）；同步改 `sw/tess_main.c:108 TOKEN_EMPTY`、`:246-247` 掩码 |
| `rtl/tess_axil.sv:441` | dbg 生成 token `{24'd0, token_out[7:0]}` | 若用 TESS_DBG 抓 token，改 `[8:0]`/按需 |
| `rtl/sched.sv:731` | `etok <= (gen_cnt == 0) ? {1'b0, pdata[7:0]} : tok_cur` | prefill 的 prompt token 必须是 9-bit：`etok <= (gen_cnt == 0) ? pdata : tok_cur`（否则默认 prompt 里 id 409/287/355 会被截断成 153/31/99 → 完全不同 prompt） |
| `rtl/sched.sv:733` | `lfsr <= lfsr ^ {23'd0, pdata}` | 仅影响采样随机序列，9-bit 仍可（无需改；若要严格复现旧采样序列再加宽无关） |
| `rtl/tess_top.sv:215-216, 297-298` | `tok_ch <= printable(token_out[7:0]) ? ... : '.'`；UART TX 同 | **多字节 token 无法逐 token 显示**：PL 侧 prompt 回显 + 生成文本都会变成 `.`/乱码（21% token id≥256；prompt "It was the best of times, it was" 里 3 个 id≥256）。需二选一：(a) **PL detokenizer**：`id→bytes` ROM（512×8B=4KB，1 个 BRAM36 足够）+ 输出字节缓冲（≥256 B）+ 追加 FSM，LCD/UART 改吃解码后字节；(b) **把 LCD 文本渲染迁回 PS**（硬件加字符写口/旧 LCDTXT 恢复）——改动更大。最小临时方案：LCD/串口只显示 token 占位（如索引/首字节/`.`），文本由 PS UART 的 `[out]` 输出（LCD 不可读，不推荐作为交付） |
| `mem/hex/prompt.mem`、`rtl/tess_top.sv:87-95` | prompt_rom 已是 9-bit | 填入 BPE prompt token（如默认 prompt 12 个 id：`39,93,162,121,62,409,149,287,355,170,162,121`）；tb 侧同步 |
| `rtl/tess_axil.sv:226, 405-412` | prompt_ram 复位 0；NP 钳位 1..32 | NP=token 数：≤32 仍成立（32 B 文本编码后 ≤32 token；默认 prompt 12）；`n_prompt` 1..76 无碍；TMAX：12+48=60 ≤128 ✓（最坏 32+48=80 ≤128 ✓） |

**结论**：`zero-RTL-change` 仅在「把 token id 当 8-bit 字节传输、且 prompt token 全 <256、且不要求 LCD/串口显示多字节文本」时勉强成立——而默认 prompt 就含 id≥256（409/287/355）、21% 目标 token id≥256、且显示路径必坏。**故集成 = 小改 RTL（约 6–8 处）+ 固件编解码 + PL 文本输出方案 + golden 重做；计算/权重/量化数学零改动。**

### 5.3 prompt 编码、长度与 TMAX

- 固件：读一行 ≤32 字节（`NP_MAX=32`）→ BPE encode → `NP=#tokens`（≤32 ✓）→ 写 PROMPT 9-bit token（clear 用新编码）→ `CTRL.start`；空回车默认 prompt 改为 `DEFAULT_PROMPT="It was the best of times, it was"`（32 B → 12 token `[39,93,162,121,62,409,149,287,355,170,83,135]`）；若保留旧 37 B 版 `"It was the best of times, it was the "` → 12 token `[39,93,162,121,62,409,149,287,355,170,162,121]`。
- 其他常用 prompt token 数：`"tessera!"→[80,388,96,61,3]`(5)、`"First:\n\n"→[36,152,155,27,1,1]`(6)、`"The door opened and "→[378,304,272,278,101,108,107]`(7)、`"In the beginning "→[39,74,111,146,67,95,74,144]`(8)。板端 tb/golden 建议用含 id≥256 的短 prompt（如 `tessera!` 含 388，或默认 12 token）以真正覆盖 9-bit prefill/传输。
- `TMAX=128`、`NP≤32`、`NGEN=48` 均无需改：prompt≤32 + 48 ≤ 80 ≤128。48 token ≈ 96–112 B 文本（vs 旧 48 B）；若想固定输出 ~48 B 文本，可把 NGEN 调到 ~22（但会改 `tess_top.sv:41` 的 `8+48=56≤64` 注释/预算与 golden 步数，非必要不建议动）。
- `sched` 预填：`etok` 取 9-bit `pdata`（§5.2）；`n_prompt` 7-bit 1..76 不动。

### 5.4 固件（`sw/tess_main.c`）改动

1. 加 tokenizer 表/编解码（§5.1；建议生成头文件 `tess_tokenizer.h`）。
2. prompt：`buf[32]` 先 `bpe_encode` 成 `u16 ids[32]`；词表外字节转义：`# < > @ \ ^ ~` 与所有 ≥0x80/控制字符（除 `\n`）——建议**输入时替换为空格**（或直接拒绝该字符并提示；`\n` 只能来自默认 prompt 或串口二进制，不需支持在行内输入）。非 ASCII 数据（西班牙语/法语引号等）本语料为 0，但 prompt 可能键入 → 同上处理。
3. 写 NP/PROMPT：9-bit token；PROMPT clear 用新编码（如 0x200）；TOKEN 读回 `v & 0x1FF`，empty 用新 bit（如 `v & 0x200`）；EOS：`token == 0`（不是 0x02）。
4. 输出：`outbuf[TESS_NGEN + 1]` 改为 `decode_total+1`（`48×7+1=337` 或按实际文本；`[out]` 改为边收 token 边 decode 追加字节，只打可打印/按字节输出）；`[tok]` 行建议 `id (dec)` + 该 token 的 bytes（可打印字符显示、其余 hex）；`[eos]` 文案改 "token 0"。
5. LCD：若 PL 做 detokenizer，PS 不需要动 LCD；否则需 PS 侧渲染方案（见 §5.2）。

### 5.5 量化 / golden / tb / 评测重做

- **权重**：`quantize.py` 输入换 `tools/tessera/bpe/trained_bpe.npz`（形状/尺寸同）；`export_mem.py`/`make_hexmem.py` 仅换源，产物尺寸不变（mem/*.mem、mem/hex/*.mem 数组形状不变，因 V/d 不变）——但 SH/表/权重数值全变，全部重生成。
- **标定 prompt（注意）**：`quantize.py:32 CALIB_PROMPT=b"tessera!"` 与训练期 `train_distill.recalibrate → Q.calibrate(..., tokens=CALIB_PROMPT)` 一致，BPE ckpt 的 SH/recal 表**就是用它（8 个单字节 id：`[116,101,115,115,101,114,97,33]`，均为合法 BPE id）标定的**。两种选择：① **保持 `b"tessera!"` 不动** → 与 ckpt 内 reca 表一致、零额外工作（但标定序列是「单字符 token」分布，非合并 token 分布）；② 改为合并后 ids `[80,388,96,61,3]` → 必须**同时**重标定训练期（重跑 recal 并回写 ckpt 的 SH/表）与 `quantize.py`，否则 SH 表与权重不匹配、int4 掉点风险。**推荐 ① 先上线（零风险）**，把 ② 列为可选优化。
- **golden/tb**：`tools/tessera/gen_vectors.py:27 PROMPT=b"First:\n\n"`（8 单字节 id）改为**BPE token 列表**（建议 `tessera!` 5 tok 或默认 prompt 12 tok，含 ≥256 以覆盖 9-bit）；`prompt.mem` 9-bit；`results/vectors/golden.json` 重生成（tokens/prompt ids + 每步 logits 512）；`tb_model.sv`/`tb_axil.sv` 的 prefill 改喂 9-bit token（tb_axil 的 PROMPT 写口按新 clear/9-bit 编码改，或改从 `prompt.mem` 载入）；`compare_e2e.py` 的 prompt/步数（6 或 12 预填 + 48 生成）更新；`run_all.py` 串一遍（quantize→export→vectors→selfcheck）。
- **评测/leaderboard**：`eval_v2.py` 加 BPE 支路（token npy + tokenizer 的 `avgB`；或直接复用 `eval_bpe.py` 逻辑）；表格 BPE 行必须带 `avg_bytes_per_token`，`bpb=CE/(ln2·avgB)`；per-token acc 不可跨 tokenizer 横比（加注）；保留字节基线与 teacher 自然温度参考小节；本轮 8 个 JSON 已并入 leaderboard 附录 B。
- **文档**：`docs/65_distill.md`、`CONTRACT.md`、`README.md`、`sw/tess_main.c` 头注释（TESS_EOS/TOKEN 格式/PROMPT clear/NGEN 文本长度）同步；记录新 ckpt 来源与 OOM 事实、`teacher.meta.v1` seq128 陷阱。

### 5.6 建议的落地顺序（若集成）

1. `emit_fw_tables.py` 生成表 → 固件 encode/decode 单元测试（对 `eval_old` 前 1k 字节 roundtrip、对 6 个 prompt 断言 ids）。
2. RTL 9-bit 改动（§5.2 前 8 行）+ `sched:731`；仿真回归 `tb_axil`（新 prompt ids、golden 重生成）；`synth_core`/`timing` 看时序/BRAM（预计 +0 或 +1 BRAM 级）。
3. 量化/导出/golden 重跑（标定用 ①）；`compare_e2e` 通过；`tb_model` 对 golden 一致。
4. 固件 UART 文本 + EOS + 输出缓冲区；LCD 方案（先 PS 文本或临时占位，再 PL detokenizer）。
5. 上板：默认 prompt 空回车 + 3 个 prompt 的 T=1 采样实拍；TTFT/TPOT/总时长；与旧 v16 对照；`results/bpe/report.md` 更新实测。

---

## 6. 风险与未决

1. **Δbpb 归因混杂（中）**：BPE 用 corpus_v2（67.6MB）+ 20k 步；字节 v16 用 corpus_en（21.5MB）+ 30k 步。Δ+0.8 是「词表+数据+步数预算」合并效应；teacher 同上下文自然温度对照仅 +0.07–0.17 且仍含数据混杂 → tokenization 净收益待 byte-on-corpus_v2 对照（~35–40 min）分离。**不影响「端到端 BPE+corpus_v2 更优」的集成结论，但对外报数时须写明口径。**
2. **学生训练不完整/容量（中）**：best@10.5k（OOM 中断于 ~20.1k/30k）；0.39M 学生 vs 10.8M teacher 的 acc 比 0.42（字节侧 0.79）→ BPE 对 512 类 softmax 更吃力；现有 bpb 是**下界**（继续训可能更好），但生成词法错误（"bready/sticed/pecectings"）说明学生容量/训练不足；板端 T=1 采样可读性未验证（本报告只有 greedy）。
3. **own-σ 口径（低-中）**：是固定温度代理、非自然似然；跨 σ 双向稳健 + 自然温度 teacher 方向一致 + 留出集 new 增益更大，可信；但别把 2.8 bpb 解读为「真实压缩率」。
4. **RTL/固件工作量（中）**：不是零改动；9-bit 传输 + PROMPT clear 冲突（0x100）、TOKEN 读回格式、prefill 截断（`sched:731`）、PL LCD 文本多字节显示、golden/tb/量化全链路重做；估 1–1.5 人日 + 仿真 + 上板回归；若只做最小 UART 文本、LCD 暂占位，可先验证 bpb/生成收益。
5. **量化一致性（中）**：标定 prompt 若改合并 ids 需重标定 ckpt + quantize 同步，否则 int4 掉点；建议先用 `b"tessera!"` 保持与 ckpt 表一致，再评估 ②。
6. **词表外字符（低）**：prompt 输入含 `# < > @ \ ^ ~`（7 个 ASCII）或非 ASCII → 需替换/拒绝；语料本身非 ASCII=0，训练/评测不受影响（eval 集 roundtrip 已验证）。
7. **数据/选模细节（低）**：eval_old = 字节 v16 的 val/选模集（对字节有利的轻偏）；BPE val = corpus_v2 末 1MB（同源文档，无 eval 泄漏）；eval_new 5 本留出书两边均未见。`teacher.meta.v1.json` 的 seq128 数字有 bug（实为 seq64），引用需注意。
8. **GPU 争用（低）**：本机 8GB 与其它代理并发；本次学生 OOM 即外部占卡所致；集成阶段重跑训练/量化建议错峰或串行。

---

## 7. 产物与复现

**代码**（均 `tools/tessera/bpe/`，未改任何生产文件）：

| 文件 | 作用 |
|---|---|
| `bpe.py` | BPE 训练（`train_bpe`）、encode/decode、tokenizer 存取、`token_byte_lens` |
| `build_tokens.py` | 建 tokenizer + 编码 train/val/eval npy（196.0 s） |
| `exp_bpe.py` | 子命令 `teacher` / `distill` / `gen`：monkeypatch `train_distill.load_tokens` 读 uint16 npy；其余复用既有 Teacher/run_distill/TessNet 配方 |
| `eval_bpe.py` | 全量窗口评测：字节基线 + BPE，own-σ/交叉 σ，输出 JSON |
| `make_summary.py` | 汇总 `bpe_vs_byte.json` + Markdown 表 + leaderboard 自检 |
| `eval_teacher.py` | 自然温度 teacher 对照（seq64/128）+ teacher greedy 生成 |
| `tokenizer.json`（18,556 B）、`build_meta.json`、`*_tokens.npy` | 词表与 token 流 |
| `teacher_bpe.npz`（43.3MB）+ `.meta.json`、`trained_bpe.npz`（1,579,544 B） | BPE teacher / student ckpt |

**结果**（`results/`）：`bpe/report.md`（本文件）、`bpe/bpe_vs_byte.json`、`bpe/eval_{old,new}_seq{128,64,56,28}.json`、`bpe/eval_final.log`、`bpe/teacher_eval.json`+`.log`、`bpe/gen.json`、`bpe/gen_ngen48.json`、`bpe/gen.log`、`bpe/tok_stats.json`、`bpe/teacher.log`、`bpe/student.log`、`bpe/build.log`；`eval_v2/leaderboard.md` 附录 B（eval 代理并入本实验 8 个 JSON）。

**复现命令**（仓库根，`.\.venv_gpu\Scripts\python.exe`）：

```powershell
# 1) 建词表与 token 流（~196 s）
python tools\tessera\bpe\build_tokens.py --out tools\tessera\bpe
# 2) BPE teacher（v1 配方；seq128×batch32；6000 步；~323 s）
python tools\tessera\bpe\exp_bpe.py teacher --steps 6000 --seq 128 --batch 32 --lr 3e-4 --warmup 500 --val-every 500 --out tools\tessera\bpe\teacher_bpe.npz
# 3) BPE student（v16 配方；30k 步计划，本机因外部占卡 OOM 于 ~20.1k；best ckpt=step10500）
python tools\tessera\bpe\exp_bpe.py distill --steps 30000 --seq 128 --batch 32 --lr 3e-4 --warmup 500 --recal 250 --val-every 500 --phase float --T 1.0 --alpha 0.5 --seed 20261210 --teacher tools\tessera\bpe\teacher_bpe.npz --out tools\tessera\bpe\trained_bpe.npz
# 4) 评测矩阵（8 次；约 3–4 min；主结果）
python tools\tessera\bpe\eval_bpe.py --eval old --seq 128 --byte-seqs 64,128 --ref-seq 128 --out results\bpe\eval_old_seq128.json
python tools\tessera\bpe\eval_bpe.py --eval old --seq 64  --byte-seqs 128 --ref-seq 128 --no-cross --out results\bpe\eval_old_seq64.json
python tools\tessera\bpe\eval_bpe.py --eval old --seq 56  --byte-seqs 128 --ref-seq 128 --no-cross --out results\bpe\eval_old_seq56.json
python tools\tessera\bpe\eval_bpe.py --eval old --seq 28  --byte-seqs 64  --ref-seq 64  --no-cross --out results\bpe\eval_old_seq28.json
python tools\tessera\bpe\eval_bpe.py --eval new --seq 128 --byte-seqs 64,128 --ref-seq 128 --out results\bpe\eval_new_seq128.json
python tools\tessera\bpe\eval_bpe.py --eval new --seq 64  --byte-seqs 128 --ref-seq 128 --no-cross --out results\bpe\eval_new_seq64.json
python tools\tessera\bpe\eval_bpe.py --eval new --seq 56  --byte-seqs 128 --ref-seq 128 --no-cross --out results\bpe\eval_new_seq56.json
python tools\tessera\bpe\eval_bpe.py --eval new --seq 28  --byte-seqs 64  --ref-seq 64  --no-cross --out results\bpe\eval_new_seq28.json
# 5) 汇总（bpe_vs_byte.json + 表）
python tools\tessera\bpe\make_summary.py
# 6) 生成样例（250B 与 NGEN=48 视图）
python tools\tessera\bpe\exp_bpe.py gen --ckpt tools\tessera\bpe\trained_bpe.npz --byte-ckpt tools\tessera\trained_distill.npz --out results\bpe\gen.json --max-bytes 250 --byte-ctxs 64,128
python tools\tessera\bpe\exp_bpe.py gen --ckpt tools\tessera\bpe\trained_bpe.npz --byte-ckpt tools\tessera\trained_distill.npz --out results\bpe\gen_ngen48.json --max-bytes 999 --max-ntok 48 --byte-bytes 48 --byte-ctxs 128
# 7) 自然温度 teacher 对照
python tools\tessera\bpe\eval_teacher.py
```

---

## 8. 未决 / 建议下一步

1. （可选，归因）补 **byte v16 配方在 corpus_v2 上** 的 30k 对照（~35–40 min；需等 train 代理 30k 落盘/错峰），分离 tokenization 与数据量 — 不影响集成结论。
2. （可选）BPE student 30k 完整训练（~35 min）+ 重评：预期 bpb 再降 ~0.02–0.05、生成略好；若集成，**上线前建议至少把 best 训到 ≥20k 步并重登记 ckpt/评测**（当前 best@10.5k 偏早）。
3. （集成前）`emit_fw_tables.py` + 固件 tokenizer 单测；RTL 9-bit 改动与 tb 回归；量化/golden 重做（标定先保持 `b"tessera!"`）。
4. （上板）默认 prompt 与 3 prompt 的 T=1 采样实拍、TTFT/TPOT；`docs/65`/`CONTRACT`/`README` 更新。
5. 可把 `eval_bpe.py` 的 BPE 支路合入 `eval_v2.py`（tokenizer + token npy + avgB），供后续 BPE 系 ckpt 统一评测。
