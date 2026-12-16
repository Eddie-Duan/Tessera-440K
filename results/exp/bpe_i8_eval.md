# v21 BPE-int8 评测：同尺 bpb 对照与集成增量（12/16）

> 范围：本文件只报 **v21 口径**（int8 格点 + 部署硬移位/查表 + BPE 学生按 int8 重训，seq128×batch32，30k 步）与 **字节-int8 基线**的同尺对照、生成样例、以及集成的 v21 增量说明。
> 其余结论（tokenizer、RTL 9-bit 外设改动清单、固件/golden/tb 重做、数据/归因、风险）沿用 `results/bpe/report.md`；v21 详细执行计划见 `results/exp/_v21_bpe_plan.md`。
> 数据/代码：评测脚本 `tools/tessera/bpe/eval_bpe_i8.py`；JSON `results/exp/bpe_i8_eval.json`；日志 `results/exp/bpe_i8_eval.log`；训练日志 `results/exp/bpe_i8_train.log`。

## 0. 结论（TL;DR）

1. **值得集成（v21 BPE-int8）**。主表（own-σ，部署硬口径 hard=True，全量窗口）：

   | 留出集 | 字节-int8 128（v20 基线） | BPE-int8 128（v21 候选） | Δbpb（byte − BPE） | 相对 |
   |---|---|---|---|---|
   | `eval_old_100k` | acc 44.254% · CE 2.5195 · **bpb 3.6349** | acc 14.347% · CE 4.5489 · **bpb 2.8165** | **+0.8184** | **−22.5%** |
   | `eval_new_1m` | acc 44.029% · CE 2.4941 · **bpb 3.5983** | acc 16.233% · CE 4.4229 · **bpb 2.7364** | **+0.8619** | **−24.0%** |

   Δ 是阈值（0.05）的 16–17 倍；两集 bpb 的 95% CI 均**不重叠**（old: 字节 [3.6241,3.6462] vs BPE [2.7982,2.8343]；new: 字节 [3.5946,3.6021] vs BPE [2.7306,2.7422]）。
2. **不是「同 token 预算下 BPE 上下文更长」的伪影**：同字节上下文（BPE 64 tok ≈ 149 B vs 字节 128 tok = 128 B；BPE 56 tok ≈ 130 B）Δbpb 仍为 **+0.811（old）/ +0.857（new）**；更短上下文（BPE 28 tok ≈ 65 B vs 字节 64 tok）Δ 仍 **+0.765 / +0.806**。
3. **跨 σ 双向稳健**：BPE 用字节 σ 评 bpb 2.7395/2.6473，字节用 BPE σ 评 3.9849/3.9633 → BPE 在任一 σ 下仍优 0.90–1.23 bpb。
4. **与 12/15 int4 实验一致**：int4 参照 Δ = +0.801（old）/ +0.821（new）；v21 int8 两侧 bpb 都略降（字节 −0.034/−0.017，BPE −0.051/−0.058），**Δ 基本不变（+0.82/+0.86）→ 结论不依赖量化格点**。
5. **生成**：BPE-int8 输出词级英文（可读但重复、词法错误、有 `not not not...` 长循环，且对 prompt 响应弱）；字节-int8 塌缩成 `so so so...`/`the see...` 循环（与 12/15 字节 v16 同病）。BPE-int8 明显比字节-int8 可读；与 BPE-int4 生成同档。学生远弱于 teacher（词法错误明显），板端 T=1 采样/实拍未验证。
6. **per-token acc 不可横比**：BPE 14.3–16.2%（512 类）vs 字节 44.0–44.3%（256 类）是词表/单位差异；统一到字节：BPE 1.952/1.897 nats/B vs 字节 2.520/2.494 nats/B（old/new）。

### 0.1 口径脚注（标定 token 按 tokenizer，**必读**）

- 主表字节基线 `trained_i8.npz` 用**字节原生标定** `b"tessera!" = [116,101,115,115,101,114,97,33]`（其训练/12-15 评测口径）；BPE 学生用 v21 pin `[80,388,96,61,3]`（= `quantize.CALIB_PROMPT`，与其训练期 recal 对齐）。**"同尺"= 同一评测协议（窗口/σ 规则/n-boot/切分），不是同一条标定 id 串。**
- 把 BPE pin 喂给字节模型会踩未训练 emb 行（id 388 ≥ 256）→ 标定崩：old128 **acc 21.363% / bpb 4.5017**、new128 **23.601% / 4.4100**。该行仅作为 `byte_under_bpe_calib` 警示保留，**不进主表**（JSON 的 `footnote` 字段与 `evals.*.byte_under_bpe_calib`）。
- 字节模型用当前 `eval_i8_check.py`（未改）直接跑 = 21.363%，就是同一原因（`quantize.CALIB_PROMPT` 已是 BPE ids）；显式传字节 tokens 才复现 44.254%。**任何用默认标定复现字节基线的人都会得到 21% 的错数字。**

## 1. ckpt、训练与评测事实

| 项 | 值 |
|---|---|
| 字节基线 ckpt | `tools/tessera/trained_i8.npz`，sha256 前 12 位 `2EAA3E4B8F21`（= v20 生产权重；与 `trained.npz`/`trained_v20.npz`/`trained_distill.npz` 字节相同；int8-味 fp32 master） |
| BPE student ckpt | `tools/tessera/bpe/trained_bpe_i8.npz`，1,579,544 B，sha256 `a0bc635908c5c16a99d80740c4ed3575574182a94a0415ce00f8b4acb64cedbc`（08:37:18 落盘） |
| BPE teacher | `tools/tessera/bpe/teacher_bpe.npz`（v1 配方，10.8M，6000 步；sha256 `aa38666169a5fada1c113a77d123b44f73564e9c29087047a5f44f01311e1b5f`） |
| 结构 | 同 v20：D=128、2 层、H=4、FFN=320、V=512、393,728 参数；int8 ROM 393,728 B 布局不变 |
| 训练配方 | v16 配方 + int8 格点：`exp_bpe_i8.py distill`，`phase float`（STE int8 前向）、`W_QMAX=127`、`q_ste` 下界 −127、30,000 步、seq 128 × batch 32（4096 tok/步 = 122.88M tok，与 12/15 int4 的 30k×4096 同预算）、lr 3e-4、warmup 500、recal 250、T 1.0、α 0.5、seed 20261210 |
| 训练结果 | 30000/30000 步完成、**无中断**；1618.9 s（~18.5 it/s）；8-batch val best `4.1824 / 16.53% @ step 27500`；全量 val loss `4.1793`、acc `16.53%`（T=1 同）；`[distill] best val loss 4.1793  acc 16.53%  （T=1 裸 logits acc 16.53%）  30000 步 / 1619s`；保存权重 = `best_step=27500` |
| val 轨迹 | 4.8032@500 → 4.4973@1k → 4.3481@2k → 4.2325@3k → 4.2463@10k → 4.2084@11.5k → 4.1824@27.5k；10k 后基本在 4.18–4.25 平台（对比 12/15 int4 BPE 学生：4.31@8k、best 4.2864@12k、平台 ~4.29 → int8 侧略好） |
| 训练期标定 | `[calib] phase=float SH_ADD extra=2`；recal 与最终 ckpt 均用 pin `[80,388,96,61,3]`（meta 记录 `wqmax=127, grid=int8, calib_tokens=[80,388,96,61,3]`） |
| 评测协议 | `eval_bpe_i8.py`：窗口 `x=tok[i:i+seq], y=tok[i+1:i+seq+1]` 全量；`hard=True`；`σ_own`=首 32 窗逐 token std 均值；`CE_cal=mean CE(z/σ_own,y)`；bootstrap 2000 窗；字节 `bpb=CE/ln2`，BPE `bpb=CE/(ln2·avgB)`，`avgB` 取同段字节文本 总字节/编码 token 数 |
| 留出集 | `eval_old_100k.bin` 100,000 B → 42,919 tok，avgB **2.3300**；`eval_new_1m.bin` 1,000,133 B → 428,894 tok，avgB **2.3319** |
| 格点说明 | 裸 `ref_int`/`train` 是 int8 全张量口径（`I8_TENSORS`=全部、`FFN=320`），直接用 `W_QMAX=7` 评 int4 ckpt 会静默按 int8 评（v16 σ 35171.52→36215.46）；需 `eval_v2.set_grid(7)`（`I8_TENSORS=('emb',)`）才复现 12/15 int4 数字。本次 `int4_reference` 仅引用 12/15 记录（`bpe_vs_byte.json`），未重评 |

## 2. 主表（own-σ，全量窗口，hard=True；`results/exp/bpe_i8_eval.json`）

### 2.1 `eval_old_100k`（100,000 B；42,919 BPE tok；avgB = 2.3300）

| 模型 | seq | acc% | CE (nats/tok) | σ_own | bpb | 95% CI (bpb) | n_win |
|---|---|---|---|---|---|---|---|
| 字节-int8（`trained_i8`） | 128 | 44.254 | 2.5195 | 34943.5 | **3.6349** | [3.6241, 3.6462] | 781 |
| 字节-int8 | 64 | 45.199 | 2.4980 | 35116.0 | 3.6038 | [3.5935, 3.6143] | 1562 |
| BPE-int8（`trained_bpe_i8`） | 128 | 14.347 | 4.5489 | 39490.8 | **2.8165** | [2.7982, 2.8343] | 335 |
| BPE-int8 | 64 | 14.090 | 4.5606 | 39492.6 | 2.8238 | [2.8072, 2.8402] | 670 |
| BPE-int8 | 56 | 13.980 | 4.5609 | 39403.1 | 2.8240 | [2.8086, 2.8396] | 766 |
| BPE-int8 | 28 | 13.579 | 4.5846 | 39350.6 | 2.8387 | [2.8238, 2.8543] | 1532 |

### 2.2 `eval_new_1m`（1,000,133 B；428,894 BPE tok；avgB = 2.3319）

| 模型 | seq | acc% | CE (nats/tok) | σ_own | bpb | 95% CI (bpb) | n_win |
|---|---|---|---|---|---|---|---|
| 字节-int8 | 128 | 44.029 | 2.4941 | 34730.0 | **3.5983** | [3.5946, 3.6021] | 7813 |
| 字节-int8 | 64 | 44.949 | 2.4680 | 34779.3 | 3.5605 | [3.5570, 3.5640] | 15627 |
| BPE-int8 | 128 | 16.233 | 4.4229 | 39436.8 | **2.7364** | [2.7306, 2.7422] | 3350 |
| BPE-int8 | 64 | 16.050 | 4.4300 | 39262.4 | 2.7408 | [2.7352, 2.7463] | 6701 |
| BPE-int8 | 56 | 15.954 | 4.4333 | 39225.5 | 2.7428 | [2.7375, 2.7483] | 7658 |
| BPE-int8 | 28 | 15.539 | 4.4527 | 38937.1 | 2.7548 | [2.7499, 2.7597] | 15317 |

### 2.3 对照表（Δbpb = 字节 − BPE，正值 = BPE 更好；阈值 0.05）

| 对照 | old 字节 bpb | old BPE bpb | old Δ | new 字节 bpb | new BPE bpb | new Δ | 判读 |
|---|---|---|---|---|---|---|---|
| 同 token 预算：BPE128 vs 字节128 | 3.6349 | 2.8166 | **+0.8184** | 3.5983 | 2.7364 | **+0.8619** | 通过（16–17×） |
| 同字节上下文：BPE64（~149 B）vs 字节128（128 B） | 3.6349 | 2.8238 | **+0.8111** | 3.5983 | 2.7408 | **+0.8575** | 通过 |
| 同字节上下文：BPE56（~130 B）vs 字节128 | 3.6349 | 2.8240 | **+0.8109** | 3.5983 | 2.7428 | **+0.8555** | 通过 |
| 短上下文：BPE28（~65 B）vs 字节64（64 B） | 3.6038 | 2.8387 | **+0.7652** | 3.5605 | 2.7548 | **+0.8057** | 通过 |

Δ 的 8 个对照全部 95% CI 不重叠（见 JSON `deltas.*.bpb_delta_ci_note`）。

### 2.4 跨 σ 稳健性（seq128）

| 集 | BPE @ 自身 σ | BPE @ 字节 σ | 字节 @ 自身 σ | 字节 @ BPE σ | BPE 在字节σ下 Δ | 字节在 BPEσ下 Δ |
|---|---|---|---|---|---|---|
| old | 2.8166 | 2.7395 | 3.6349 | 3.9849 | **+0.8954** | **+1.1684** |
| new | 2.7364 | 2.6473 | 3.5983 | 3.9633 | **+0.9510** | **+1.2269** |

### 2.5 int4 参照（12/15，`results/bpe/bpe_vs_byte.json`；int4 格点 + 字节-prompt 标定，own-σ，seq128）

| 集 | 字节 v16（`trained_distill.npz`） | BPE-int4（`trained_bpe.npz`） | Δbpb | v21 int8 同格点 Δ |
|---|---|---|---|---|
| old | 3.6689（acc 42.784%） | 2.8680（acc 12.215%） | **+0.8010** | +0.8184 |
| new | 3.6152（acc 43.264%） | 2.7946（acc 14.409%） | **+0.8206** | +0.8619 |

int8 相对 int4 的 bpb 变化：字节 old −0.0340 / new −0.0169；BPE old −0.0514 / new −0.0582。→ 换 int8 格点两侧都略好，BPE 的相对优势不变。
（注：12/15 BPE-int4 的 recal 用的是字节 prompt `[116,101,115,115,101,114,97,33]`（当时 `quantize.CALIB_PROMPT` 还是 bytes）；v21 BPE-int8 用 pinned `[80,388,96,61,3]`。这是两版之间唯一的标定序列差异，量级远小于 Δbpb。）

## 3. 生成样例（贪心；prompt 相同；`results/exp/bpe_i8_eval.json → gen`）

BPE-int8（`hard=True` 部署口径；ctx=128 token；max 250 B；未停 EOS：124/122/83 token → 250/251/250 B）：

- prompt `It was the best of times, it was the `（124 tok / 250 B，2.02 B/tok）：
  > most marked in his heard of so me.  It was the moother came of so, the most marked in
  > the heard of so mean, but the marge of soo, the pions of so me.  It was the most most most side the marge of so me.  It was a fave the marks of so me.  It was the m
- prompt `The door opened and `（122 tok / 251 B，2.06 B/tok）：
  > side of fave the bread, as the bread, as the corner, as the mootty of so me.  It was a days of his heard of soo, the marge of soo, though to about the most most side of father, the marge of so me.  It was the most most most side the marge of fave the 
- prompt `In the beginning `（83 tok / 250 B，3.01 B/tok）：
  > of so me.  It was the moother fave the moother in
  > the marks of so me.  It was not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not not 

字节-int8（ctx=128 token；250 B）：

- prompt1：`so so so so so so so so so so so so so she so so so so so so so so so so so the herd and there heren theat herdect attint the soon thereathereathereathe soon there there there there there there the the sountentere there the rene t he and he athere th`
- prompt2：`the so so ... [20× so] the see the some the see the see the sare the sattin there the soon thereathereathereathereathereathereathe soon the somererner atteent herened attintrent theme attintes asto her atteent`
- prompt3：`the see the so so so ... [20× so] the see hat herener at at an the sen the soone thereathereathereathereathereathereathereathereathereathereathe soon the here aresened t at therenthe therento`

**判读**：
- BPE-int8 生成的是**词级英文**（真实词、句逗/换行、2 词以上语块），优于字节-int8 的 `so so so...`/`the see...` 塌缩；但与 12/15 BPE-int4 生成同档（`please of such bready and sticed himself...`），且**对 prompt 响应弱**（三个 prompt 都回到 `the marge of so me` / `It was the most most most...`；prompt3 陷入 `not not not...`）。→ BPE 生成优势成立，但学生侧仍明显弱于 BPE teacher（`results/bpe/report.md` §3.6；teacher ~800B 可读但有重复）。
- 同 NGEN=48 步的出字量：BPE ≈ 96–112 B（int4 实测）/ 本轮 int8 同量级（~2.0–2.3 B/tok）vs 字节 48 B；板端同步数覆盖 ~2.1× 字节。
- 上板默认 T=1 采样与 detokenizer 实拍仍未验证（沿用 `report.md` 风险 2/4）。

## 4. 判读

1. **阈值判读：值得集成**。Δbpb +0.82/+0.86（相对 −22.5%/−24.0%），8/8 对照通过、CI 不重叠、跨 σ 稳健、留出集 new 增益更大（+0.86 vs +0.81）、int4/int8 两版结论一致。
2. **对部署最相关的是「同 NGEN 步数下每字节信息」**：板端每 token 一次 forward；BPE 同 48 token 覆盖 ~2.3× 字节且每字节 CE 更低（1.95/1.90 vs 2.52/2.49 nats/B）。
3. **Δ 的归因仍是「BPE 词表 + corpus_v2 数据」合并效应**（沿用 `report.md` §4.4：字节基线用 corpus_en 21.5MB，BPE 用 corpus_v2 67.6MB；同参数 teacher 自然温度同上下文对照净 tokenization 仅 +0.07–0.17）。不影响「v21 BPE+corpus_v2 端到端更优」的集成决策，但对外报数须写明口径。本轮没有补 byte-on-corpus_v2 对照。
4. **学生容量/训练**：v21 BPE-int8 训满 30k 步，val 平台 ~4.18–4.20（best 4.1793/16.53%），远低于 teacher（34.6% token acc）；相比 12/15 int4 学生（best 4.2864/13.94%，未训满）只略好。→ 当前 bpb 可视为**学生侧下界**；继续训/加容量可能再降，但生成已出现重复循环，说明 0.39M 学生容量是真瓶颈。**不阻塞集成**：bpb 优势已远超阈值。
5. **字节侧 int8 基线比 v16 int4 略好（−0.017~−0.034 bpb，acc 44.25% vs 42.78%）**，说明 v20 int8 重训本身有效；BPE 的 Δ 不是拿旧 int4 字节基线比出来的。

## 5. 集成的 v21 增量说明（相对 `results/bpe/report.md` §5）

`report.md` §5 的 tokenizer/RTL 9-bit/固件/golden/tb/量化清单**全部沿用**；v21 落地时相对 12/15 的增量（已由 `_v21_bpe_plan.md` 定稿，py/rtl/fw 推进中）：

1. **权重**：上线用 `tools/tessera/bpe/trained_bpe_i8.npz`（sha `a0bc6359…`，int8 格点 + BPE pin 标定），**不要**用 12/15 的 int4 `trained_bpe.npz`（int4 格点直接换 int8 格点导出会掉点 ~37–39%，见 `_v21_bpe_plan.md` §2）；落盘后覆盖 `tools/tessera/trained.npz`/`trained_distill.npz`（v20 已备份 = `trained_i8.npz`，sha 2EAA…）。形状/尺寸不变（FFN=320、393,728 参数、ROM 393,728 B）→ 复用 v20 导出布局。
2. **标定**：`quantize.CALIB_PROMPT` 已改为 BPE pin `[80,388,96,61,3]`（与 BPE ckpt 的 recal 对齐；py 已改）；这是 v21 生产口径。**对照/复现字节基线时必须显式传字节 tokens** `[116,101,115,115,101,114,97,33]`（见 §0.1），否则得到 21% 的假数字。
3. **指标**：v21/leaderboard 的 BPE 行与字节基线行用本文件 §2 同尺数字；`bpb = CE/(ln2·avgB)`（old avgB 2.3300 / new 2.3319）；`eval_v2` 的 leaderboard 主榜仍可保留 v20 部署口径，但**附录的「int8 口径」应指向本文件的同尺表**（此前 leaderboard 没有 trained_i8 的 int8-口径全量 bpb）。
4. **RTL/固件/tokenizer**：协议契约 v21 已细化（`_v21_bpe_plan.md` §3–§5）：PROMPT clear = `0x200`（旧 0x100 与 token 256 冲突）、TOKEN 读 `{fifo_empty, tok[8:0]}`（bit9=空）、FIFO 16×9-bit、prompt_ram 9-bit、`sched:746 etok` 去截断、`detok.mem`（512×64-bit）+ `rtl/tok_detok.sv`（PL detokenizer，LCD/UART 文本经它）、`sw/tess_tok.h`（decode 表 + 422 merge 对 + base 表）、默认 prompt `"It was the best of times, it was"` → 12 token `[39,93,162,121,62,409,149,287,355,170,83,135]`。**计算/权重/量化数学零改动；RTL 仍不是零改动**（9-bit 外壳 + detok）。
5. **golden/tb/tools**：`gen_vectors.py` PROMPT 改 BPE token（含 ≥256 覆盖 9-bit）、`prompt.mem` 9-bit、`tb_model/tb_axil/tb_sample` 改 BPE 口径、`results/vectors/golden*.json` 重生成、`run_all.py` 串跑。
6. **文档**：`docs/66_int8.md` v21 节、`docs/65` §10、`CONTRACT`/`README` 同步（lead/py 负责）。本文件可作为 `docs/90` 台账与 `docs/66` 的 bpb 数字来源。

## 6. 风险与未决

1. **生成/上板验收（中）**：BPE-int8 生成有重复循环与 prompt 响应弱；板端 T=1 采样、detokenizer 文本、LCD/UART 实拍未做。bpb 结论不依赖生成，但「可读性收益」需上板确认。
2. **学生容量/训练（中）**：val 平台 4.18–4.20，best 在 27.5k（30k 内基本收敛）；若集成后再训/加宽会改形状（不做）；当前 bpb 是下界。
3. **归因混杂（中）**：Δ 含 corpus_v2 数据效应（byte-on-corpus_v2 对照未补）；对外报数须带口径说明。`report.md` 风险 1 仍适用。
4. **标定误用（中）**：字节基线用 BPE pin 会崩到 21%（已在 §0.1 记录）；任何新脚本若用 `quantize.CALIB_PROMPT` 默认值评字节模型都会复现该陷阱。`eval_bpe_i8.py` 与 `eval_i8_check.py` 的正确用法：BPE→pin、字节→原生 bytes。
5. **int4 口径坑（低）**：裸 `ref_int`/`train` 是 int8 全张量口径，直接评 int4 ckpt 会把线性权重静默按 int8 评；复核 12/15 int4 数字用 `eval_v2` 的 `set_grid(7)`（`I8_TENSORS=('emb',)`）即可复现（v16 σ 35171.52）。`int4_reference` 只引用记录。
6. **量化一致性（已由 v21 处理）**：BPE ckpt 的 recal 与 `quantize.CALIB_PROMPT` 已同为 `[80,388,96,61,3]`；不再需要「先保持 bytes 标定」的旧方案（旧方案是因为当时 ckpt 用 bytes prompt recal；v21 重训已对齐）。
7. **RTL/固件工作量（中，沿用）**：9-bit 传输 + PROMPT clear 冲突 + TOKEN 读回格式 + PL detok + 固件 tokenizer + golden/tb 重做；见 `report.md` §5.2–§5.6。
8. **GPU 争用（低）**：本轮训练与评测有并发（it/s 14–19）；无 OOM/中断；v21 后续量化/golden/仿真错峰即可。

## 7. 产物与复现

**本实验产物**：
- `tools/tessera/bpe/exp_bpe_i8.py`（int8 格点 + pin 的 distill/teacher/gen；patch 在 import 前）
- `tools/tessera/bpe/trained_bpe_i8.npz` + `.meta.json`（best_step 27500、val8、val_history、calib、sha）
- `tools/tessera/bpe/eval_bpe_i8.py`（本文件全部数字；含 byte/BPE 各自原生标定、cross-σ、sensitivity、int4 参照、gen）
- `results/exp/bpe_i8_train.log`、`results/exp/bpe_i8_eval.json`、`results/exp/bpe_i8_eval.log`、`results/exp/bpe_i8_train.meta.json`（同 meta 副本）

**复现命令（仓库根，`.\.venv_gpu\Scripts\python.exe`）**：
```powershell
# 1) BPE-int8 学生（int8 格点 + BPE pin；30k 步；~27 min；GPU 空闲时）
python tools\tessera\bpe\exp_bpe_i8.py distill --steps 30000 --seq 128 --batch 32 --lr 3e-4 --warmup 500 --recal 250 --val-every 500 --phase float --T 1.0 --alpha 0.5 --seed 20261210 --teacher tools\tessera\bpe\teacher_bpe.npz --out tools\tessera\bpe\trained_bpe_i8.npz
# 2) 同尺评测 + 生成（~50 s）：字节基线用原生字节标定，BPE 用 pin
python tools\tessera\bpe\eval_bpe_i8.py
```
`eval_bpe_i8.py` 关键参数：`--bpe-ckpt`（默认 `trained_bpe_i8.npz`）、`--byte-ckpt`（默认 `tools/tessera/trained_i8.npz`）、`--calib-tokens 80,388,96,61,3`、`--byte-calib-tokens 116,101,115,115,101,114,97,33`、`--evals old,new`、`--byte-seqs 128,64`、`--bpe-seqs 128,64,56,28`、`--n-boot 2000`。

**未决/建议下一步**：
1. （可选）补 byte-on-corpus_v2 30k 对照分离归因（需卡 ~40 min；不影响集成决策）。
2. （可选）BPE 学生加宽/再训以改善生成（会改形状，需重做集成；不做）。
3. 集成按 `_v21_bpe_plan.md` §7 验收：`run_all.py` → `sim.ps1` → Vivado v21 → 固件 → 上板 48/48；**上板后把实测文本/TTFT/TPOT 回填到 `docs/66`/`results/bpe/report.md`**。
4. 把本文件 §2 同尺表并入 leaderboard 附录（eval 代理/lead）。
