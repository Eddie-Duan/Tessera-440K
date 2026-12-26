# Tessera-440K 模型架构详解

> ver2026-12-18（v30：L4F104 深窄形，见 §21；v21：BPE 512 词表 + 9-bit token；int8 权重；v20 及以前的字节级描述见 §2 历史注记与 git 历史）
> 所有数值取自 `rtl/tess_pkg.svh`、`mem/params.json` 与当前部署权重（`trained.npz`，= `trained_bpe_i8.npz`，BPE-int8）的实测标定结果。v21 的架构变化见 §18。

---

## 0. 一页速览

| 项 | 值 | 出处 |
|---|---|---|
| 参数量 | **393,728** | `params.json:total` |
| 词表 `VOCAB` | **512**（v21：BPE = 90 基础字节 + 422 merge，9-bit token id；v20 及以前是字节级） | `tess_pkg.svh` / `tools/tessera/bpe/tokenizer.json` |
| d_model `D` | **128** | 同上 |
| 层数 `NLAYER` | **2** | 同上 |
| 注意力头 | **8 头 × 16 维**（q）；**2 头 × 16 维**（k/v，GQA） | `NHEAD/HDIM/KVHEAD` |
| FFN 中间维 `FFN` | **320**（SwiGLU，2 个矩阵） | 同上 |
| 上下文 `TMAX` | **128** | 同上 |
| 单次生成上限 `NGEN` | **48**（遇 EOS 提前停；v21：EOS = token id 0） | `tess_axil`/`sw` |
| 权重精度 | **int8**（per-tensor /127；每行一组 `MUL/SH` 重量化缩放） | `quantize.py` |
| 激活精度 | **int8**，累加 **int32** | — |
| 权重 ROM | **393,728 B**（v28：`w.mem` 393,216 B = **6×16,384×32 同址拼 64-bit 字**（49,152 个 64-bit 字）；γ 512 B 走 64×64 位 gram） | `params.json:wmem_words` |
| token 反查 ROM | **512×64-bit**（`mem/hex/detok.mem`，1 块 BRAM；EOS len=0，最长 token 7 字节） | `tok_detok.sv` |
| BRAM 占用 | **118.5 / 140** 块（v21：v20 的 117.5 + detok ROM 1 块 512×64） | `docs/20_verify.md` §10 / `results/bd_vivado_v21.log` |
| 时钟 | **50 MHz**，post-impl WNS **+2.260 ns** / WHS +0.065（v21，0 违例；post-synth +6.123） | `docs/20_verify.md` §10 |
| 默认 prompt | 12 token `It was the best of times, it was` = `[39,93,162,121,62,409,149,287,355,170,83,135]` | `mem/hex/prompt.mem` |
| token 传输 | **9-bit**：PROMPT/TOKEN 寄存器 + FIFO 16×9（v21 协议） | `docs/66` §13.3 / §18.2 |

权重布局（`params.json:layout`，偏移 = 字节偏移 = 元素偏移；`w.mem` 每字节 1 个 int8；
线序 8 字节/拍（v28 起）：64-bit 字地址 = 字节 ÷ 8；`w0..w5` 六个 16,384×32 数组同址读拼 64-bit 字（`pair=waddr[15:14]`、`off=waddr[13:0]`）：

```
0x00000  emb        512×128   65,536 B
0x10000  L0.wq      128×128   16,384
0x14000  L0.wk       32×128    4,096
0x15000  L0.wv       32×128    4,096
0x16000  L0.wo      128×128   16,384
0x1A000  L0.gate    320×128   40,960
0x24000  L0.up      320×128   40,960
0x2E000  L0.down    128×320   40,960
0x38000  L1.wq      128×128   16,384
0x3C000  L1.wk       32×128    4,096
0x3D000  L1.wv       32×128    4,096
0x3E000  L1.wo      128×128   16,384
0x42000  L1.gate    320×128   40,960
0x4C000  L1.up      320×128   40,960
0x56000  L1.down    128×320   40,960
0x60000  γ×4        128×4        512   → gamma.mem / gram
```

（末尾 0x60200 = 393,728 B。lm_head 复用 `emb` 转置，不单独存。）

---

## 1. 端到端数据流

```
prompt 字节串
   │  ① 字节 → token id（恒等映射，见 §2）
   ▼
  emb[t]                         int8 [128]   ×  scale 0.00670
   │
   ├───────────── L0 ─────────────┐
   │  X ─→ RMSNorm ─→ QKV ─→ RoPE ─→ 因果注意力 ─→ wo ─→ (+X)
   │       └─→ RMSNorm ─→ gate/up ─→ SiLU ⊙ ─→ down ─→ (+X)
   └──────────────────────────────┘
   │
   ├───────────── L1（同构）───────┘
   │
  RMSNorm（复用 L1.g2 的 γ）
   │
  LM Head（权重 = emb，转置复用）
   │
  512 个 int32 logits ─→ argmax ─→ 下一个 token
   │
  （写回 KV cache，进入 decode 循环）
```

**注意：这不是 MoE 模型。** 见 §12 的说明。

> **v21**：上图的「字节 → token id」改为 BPE 编码（9-bit token id，0..511），输出 token 经 `tok_detok` 解码成文本；其余数据流与数值语义不变，见 §18。

---

## 2. Tokenizer：v21 起 BPE 512 词表（v20 及以前字节级）

**v21（当前生产）**：9-bit token id（0..511），BPE 词表 `tools/tessera/bpe/tokenizer.json`：

| 项 | 值 |
|---|---|
| 词表大小 | **512** = 90 个基础字节（语料实际出现的字节，升序：id0=EOS `0x02`、id1=LF `0x0a`…id89=`}`）+ **422 条 merge**（id 90..511，2..7 字节，最长 7） |
| 特殊符 | **EOS = id 0**（解码为空串 `len=0`；生成时遇 0 即停） |
| token id | **9-bit**（0..511） |
| 编解码 | `tools/tessera/bpe/bpe.py`（`encode_text` / `decode_display`）；RTL 反查 `tok_detok.sv` → `mem/hex/detok.mem` |
| 默认 prompt | `It was the best of times, it was` = `[39,93,162,121,62,409,149,287,355,170,83,135]`（12 token） |
| 校准 prompt | `tessera!` = `[80,388,96,61,3]` |
| 词表为何还是 512 | `emb` 是查表 ROM，512×128 已占 65,536 B（1/3 ROM）；v21 在**不扩词表 ROM**的前提下把 256 个字节槽换成「90 基础字节 + 422 merge」，再大（如 32k）装不下 |

**为什么 v21 才上 BPE**：v20 及以前是字节级（UTF-8 字节直接当 token id，EOS=0x02，256–511 占位）——先保证「能装进 FPGA + 数值逐位可验证」，代价是模型只能在字符级学词形（同一个词的大小写/时态都要单独学）。v21 用 BPE-int8 蒸馏（`docs/65_distill.md`）重训，权重为 `trained.npz`（= `trained_bpe_i8.npz`）；协议与 PL 去 token 化见 §18。

**v20 及以前（历史）**：字节级 256 字节 + EOS 0x02 + 256–511 占位；中文按 UTF-8 拆 3 字节/字，模型只见过英文，输出高位乱码显示成 `.`。旧 8-bit 协议与字节模型见 git 历史与 `results/_v20_board_all.tcl`。

---

## 3. Embedding

```
x[j] = emb[token][j]                    j = 0..127
```

| 项 | 值 |
|---|---|
| 形状 | 512 × 128 |
| 精度 | **int8**（与全部权重同规则：per-tensor /127） |
| 缩放 | 相对尺度由后续 GEMM 的行 `MUL/SH` 吸收（emb 查表直接出 int8 激活，不重量化） |
| ROM 偏移 | `0x00000`，65,536 B = 16,384 个 32 位字 |

**为什么 emb 值得高精度：** embedding 是整条残差流的起点，任何误差会被后续 2 层放大。int4 时代实测把它降到 int4，与 fp32 的余弦从 0.996 掉到 0.86，所以 emb 一直保 int8；v20 起全部权重统一 int8。

**权重共享：** LM Head 直接用 `emb` 的转置，**不额外存一份**。所以总参数 393,728 = ROM 393,728 B（int8 每权重 1 字节，外加 γ）。

---

## 4. RMSNorm（精确整数 rsqrt，v27 起）

> v27 起数值语义换成**精确 RMSNorm**（消融显示旧 Pow2 近似是精度主因，见 `docs/90` §21）；`rtl/norm_pow2.sv` 已删除，由 `rtl/norm_rms.sv` 取代。历史 Pow2 口径保留在本文底部「历史」段。

标准写法：

```
y[j] = x[j] / sqrt(mean(x²) + ε) × γ[j]
```

硬件实现（`rtl/norm_rms.sv`，与 `tools/tessera/norm_exact.py` 逐位一致）：

```
ss   = Σ x[j]²                          （int32，128 项；v27 实测 163,840 行：10,176 .. 630,750）
S    = 17
T    = ⌊2^17 · √128 / √ss⌋              （由 256 项 LUT + 移位给出；相对误差 ≤ 0.24%）
y[j] = sat8( (x[j]·γ[j]·T + 2^16) >> 17 )（round-half-up）
```

| 项 | 值 |
|---|---|
| `T` 位宽 | 22-bit（0..1,483,024；进 DSP48E1 的 25×18 中 18-bit 有效） |
| `T` 计算 | `K=bitlen(ss)−1`、`u=K−16`、`p=u&1`、`w=u>>1`；`tbl=⌊2^(5+w)·2^24/√(2^(1+p)·(64+m))⌋`，`m`=归一化高 6 位 → `T=tbl>>(5+w)`；`T[0]=0`；ss<128 时左移（RTL 支持，实测不出现） |
| `ss` 位宽 | int32（128×127² ≈ 2.07M，安全） |
| `γ` 精度 | **int8**（每层 2 个），共 512 B |
| 输出 | int8，`sat8` 到 ±127 |
| 与 float 精确参考（`√(mean+1e-12)`）差 | mean|Δ|=0.143、max=1（γ=1）；旧 Pow2 口径 mean 6.93、max 37、rel RMS 12.8% |
| 流水 | pass1 4 拍/字（同旧）→ `S_T` 1 拍 → pass2 4 拍/字（旧 3 拍）：每 norm 约 +17 拍，每 token 5 次 norm ≈ **+85 拍/token** |

**历史（Pow2 近似，v2–v26）：** `k = (nbl − 7) >> 1`、`y[j] = sat8(rsh(x[j]·γ[j], k))`；v1 时 `k=nbl−7`（等效除 **r²** 而非 r，norm 输出只剩 3~4 个电平），v2 加 `>>1` 后升到 30~82 电平，准确率 27.9%→40.3%。v3 实测 rms 80.2~97.0。

**实测电平数（v3）：** rms 80.2~97.0，每行不同取值的中位数 50~81，max=127。

---

## 5. QKV 投影与 GQA

```
Q = Wq · X     128 → 128     （8 头 × 16 维）
K = Wk · X     128 →  32     （2 头 × 16 维）
V = Wv · X     128 →  32     （2 头 × 16 维）
```

| 项 | 值 |
|---|---|
| q 头数 / 头维 | **8 / 16** |
| kv 头数 / 头维 | **2 / 16** |
| GQA 映射 | q 头 `h` 使用 kv 头 `h >> 2`（即 `h//4`） |
| 权重形状 | Wq 128×128，Wk/Wv 各 32×128 |
| 权重精度 | int8 + 每行一组 `MUL/SH` |
| 输出 | int8（`sat8`） |

**为什么用 GQA：** k/v 只占 32/128 = 1/4 的投影宽度，**KV cache 省 4 倍**。在 128 上下文、2 层、2 kv 头的配置下，KV cache 只要 32×128×2 层 = 8,192 个 int8（8 KB），塞进 BRAM 毫无压力。若用标准 MHA（8 个 kv 头），要 32 KB。

**代价：** 4 个 q 头共享一组 k/v，表达能力有损。在 44 万参数这个量级，这个损失小于 KV cache 省下的收益。

---

## 6. RoPE（旋转位置编码）

| 项 | 值 |
|---|---|
| 作用维度 | 头内**相邻成对** `(2i, 2i+1)`，i = 0..7 |
| 表 | `rope_cos` / `rope_sin`，各 **1024 项**，Q15 定点 |
| 形状 | 128（位置）× 8（维对） |
| 索引 | `pos * 8 + i` |
| 变换 | `(x0, x1) → (x0·cos − x1·sin, x0·sin + x1·cos)` |
| 精度 | 乘法后右移 15 位，再 `sat8` |

**为什么表只有 128×8：** TMAX=128，每位置 8 个维对，正好 1024 项。表是**只读常量**，综合进 LUT/BRAM，占不到 1 块 BRAM。

---

## 7. 注意力分数（本项目历史上的最大 bug 点）

```
s32 = Σ_{j=0..15} q[j] · k[j]        （int32，16 项）
s8  = sat8( rsh(s32, SCORE_SH) )      ← SCORE_SH = 9（v3 起）
```

| 项 | 值 |
|---|---|
| 点积长度 | 16（一个头维） |
| 累加精度 | int32 |
| 右移 `SCORE_SH` | **9**（v1/v2 是 2 / 8） |
| 输出 | int8，`sat8` 到 ±127 |
| 因果掩码 | 位置 > 当前 token 的分数置为极小值（等价 `-∞`） |

**为什么 `SCORE_SH` 这么关键：** int8 的 q/k 均值约 65~75，16 维点积的典型幅值约 **2.1×10⁴**（p90 ≈ 3.5×10⁴）。右移 2 位后仍有 5,000，**98% 的分数被 `sat8` 截断到 ±127**——截断点梯度为 0，注意力权重永远学不动。

实测扫描（`results/_probe_sat.log`）：

| `SCORE_SH` | 饱和率 |
|---|---|
| 2 | 98.1% / 99.1% |
| 6 | 70.7% |
| 7 | 44.8% |
| 8 | 12.7% |
| **9** | **0.73% / 1.92%**（训练后实测） |

这是准确率从 27.9% → 40.3% 的另一个主因。

---

## 8. Softmax

```
m     = max_{j<=t} s8[j]              （因果范围内）
d[j]  = sat8( m - s8[j] )             （非负，clamp 到 31）
e[j]  = EXP_LUT[d[j]]                 （uint8）
S     = Σ e[j]                        （int32）
R     = floor(2^30 / S)               （Q30 倒数）
p[j]  = sat8( rsh(e[j] * R, 23) )     （int8）
```

| 项 | 值 |
|---|---|
| `EXP_LUT` | 33 项，`round(128 · e^(−d/4))`，8 位，128 = 1.0 |
| `d` 的 clamp | 31（超过按 0 处理） |
| `R` 的位宽 | Q30，`R = ⌊2³⁰/S⌋` |
| `p` 的范围 | 0..127（int8 的正半区） |
| 溢出保护 | `p` 用 `sat8`，上限自然是 127 |

**精度要点：** `e` 是 8 位、`p` 也是 8 位，所以 softmax 的有效分辨率约 7 位。对于 128 个 token 的分布，这是够的；但如果上下文更长（比如 2k），8 位概率会明显失真。

**代价：** 这是本项目最"省"的模块——33 项的 LUT 而不是 128 项的精确表，误差集中在 `d` 较大（概率小）的尾部。

---

## 9. 注意力加权求和（AV）

```
acc32[i] = Σ_{t} p[t] · v[t][i]       （int32，t = 0..当前位置）
y[i]     = sat8( rsh(acc32[i], SH_AV) )
```

| 项 | 值 |
|---|---|
| `SH_AV_L0` | **7** |
| `SH_AV_L1` | **7** |
| `p` / `v` 精度 | int8 / int8 |
| 累加 | int32 |

`SH_AV` 同时吸收了 `p` 的 Q0.7 标度与 `v` 的尺度，所以它不是一个"纯数学"移位，而是**标定出来的**（`quantize.calibrate()` 里按残差 rms 迭代）。

---

## 10. 输出投影 + 残差

```
Y  = Wo · y                      128 → 128
X' = X + rsh(Y, SH_ADD)          ← SH_ADD = 2（两层都是 2）
X' = sat8(X')
```

| 项 | 值 |
|---|---|
| `SH_WO_L0/L1` | 7 / **6** |
| `SH_ADD_L0/L1` | **2 / 2** |
| 残差饱和率（实测） | 0.00% / 0.60%（v3） |

**`SH_ADD` 是被 `RMS_TARGET` 间接决定的**：`quantize.RMS_TARGET=64` 时标定出 2。若设成 `None`，残差饱和率会飙到 59%——那样残差流会大量截断，模型质量崩掉。这是量化标定里最容易被忽略的一个连锁参数。

---

## 11. FFN：SwiGLU（**不是 MoE**）

```
G  = Wgate · X'       128 → 320
U  = Wup   · X'       128 → 320
A  = SiLU(G) ⊙ U      （逐元素）
Y  = Wdown · A        320 → 128
X'' = X' + rsh(Y, SH_ADD)
```

| 项 | 值 |
|---|---|
| `FFN` | **320**（d 的 2.5 倍） |
| `SiLU` 实现 | **256 项查表**，`SILU_LUT[g+128] = sat8(round(silu(g)))` |
| gate/up 权重 | 各 320×128 |
| down 权重 | 128×320 |
| `SH_GATE_L0/L1` | 8 / **9** |
| `SH_UP_L0/L1` | 8 / **9** |
| `SH_DOWN_L0/L1` | 3 / **5** |

> FFN 可配（`tess_pkg.FFN` / `TESS_FFN`；默认 320）。FFN=448 会超出 w.mem 32,768 字悬崖导致
> BRAM 超限（place_design 失败），FFN=384 可装但精度低于 v16 → 生产固定 **320**；
> 实验见 `docs/90_experiment_report.md` §10。

**为什么是 SwiGLU 而不是 ReLU MLP：** SwiGLU 用两个投影（gate/up）换更好的质量，参数比同宽度的 4d ReLU MLP 少（这里是 2.5d 而不是 4d）。在 44 万参数的预算下，SwiGLU 的"每参数质量"更高。

**为什么用 LUT 而不是多项式：** `SiLU(x) = x·sigmoid(x)` 需要指数和除法；256 项 8 位 LUT 一次查表就够，误差 < 1 LSB。

---

## 12. 关于 MoE：本项目**没有** MoE

你问到"从 tokenizer、QKV、MoE 到最后的输出"——这里必须说清楚：

**Tessera-440K 是稠密（dense）模型，没有 MoE。**

| 对比项 | 稠密（本项目） | MoE |
|---|---|---|
| FFN | 每层 **1 个** SwiGLU，所有 token 都走 | N 个 expert，每个 token 只激活 top-k（通常 2） |
| 参数量 vs 计算量 | 1:1 | 参数多 k 倍，计算量只多一点 |
| 路由 | **无** | 需要 router + top-k + 负载均衡 |
| 硬件代价 | 权重全在 ROM，按行流式读 | 需要**动态选择 ROM 区域**，且 expert 并行会翻倍乘法器 |
| 本项目能否装下 | 393 KB ROM，117.5 BRAM | 4 个 expert 就要 ~790 KB，**超出 612 KB BRAM** |

**要在 Zynq-7020 上做 MoE，必须改的东西：**

1. ROM 至少 4 倍（BRAM 不够，得把部分 expert 放 DDR → 带宽瓶颈，见 `60_train.md`）
2. `sched` 加 router 分支（top-2 选择 + 顺序执行两个 expert）
3. 计算时间翻倍（decode 从 5.1 ms → ~10 ms/token），因为 expert 是串行复用同一组乘法器

**结论：** 在这个 FPGA 上，稠密的小模型比 MoE 更合理。MoE 的价值在"参数远大于计算"的场景（比如 100B 参数只激活 10B），而我们的瓶颈是 ROM 容量，不是算力。

---

## 13. 输出层

```
Z = RMSNorm(X''')            复用 L1.g2 的 γ
logits[v] = Σ_j Z[j] · emb[v][j]      v = 0..511   （权重共享）
next = argmax_v logits[v]
```

| 项 | 值 |
|---|---|
| logits 精度 | int32（512 个） |
| LM Head 权重 | **= emb**（转置复用，不额外存） |
| 采样 | **argmax（贪心）** |
| 停止 | 生成 EOS（v21：token id **0**；v20 及以前 `0x02`）或达到 `NGEN=48` |

**为什么用贪心：** 硬件里做温度采样需要随机数发生器 + 除法，代价不小。贪心的副作用是**一旦进入循环就出不来**（你会看到 `the the the`），但这在 v3 之后已经明显减轻。

---

## 14. KV Cache 与 decode 循环

| 项 | 值 |
|---|---|
| 每层每 token 的 K | 32 × int8 = 32 B |
| 每层每 token 的 V | 32 × int8 = 32 B |
| 2 层 × 128 位置 × 64 B | **16 KB** |
| 存放位置 | `amem` 的 `KVK`（256..767）/ `KVV`（768..1279） |
| 更新时机 | prefill 时逐 token 写入；decode 时写第 t 个位置 |

```
prefill:  N 个 prompt token 一次性前向，填满 KV[0..N-1]
decode:   for t = N .. N+NGEN-1:
             拿最后一个 token 的隐状态
             对 KV[0..t-1] 做注意力（因果）
             写出 token，写 KV[t]
```

**实测性能（v3，50 MHz）：**

| 指标 | 值 |
|---|---|
| prefill 6 token + decode 47 token | **13,192,617 拍 = 263.85 ms** |
| TTFT（含 prefill） | **22.37 ms** |
| TPOT（decode 段） | **5.14 ms/token** |
| decode 吞吐 | **194.6 token/s** |

---

## 15. 量化：int8 权重 + per-channel 重量化表

```
y_int8   = sat8( round(w_fp32 / s_tensor) )     s_tensor = max|w| / 127
MUL, SH  = Q7 表示的 (2^(SH) / s_row) 的近似    MUL ∈ [64,127]
y32      = Σ w_int8 · x_int8
y8       = sat8( rsh(y32 · MUL, 7 + SH) )
```

| 项 | 值 |
|---|---|
| 权重 | int8（−127..127），每字节 1 个（`w.mem` 384 KB = 393,216 B） |
| 每行缩放 | **一组 `MUL/SH`**，共 **2,688 行**（14 个矩阵行 2,176 + LM 恒等行 512；emb 不重量化） |
| `MUL` 范围 | 64..127（Q7） |
| `SH` 范围 | 0..15 |
| `γ` | int8（Q7，127≈1.0），走 `gram` 分布式 LUT（4×128 行 = 0..63 地址） |

**为什么 per-channel 值得：** int4 只有 15 个电平，若整张量共用一个 scale，异常值会吃掉分辨率。按行缩放后，与 fp32 的余弦从 0.74 提到 0.996 级，代价只是 2,688×2 字节的表（约 1 块 BRAM）。int8 权重 + 每行 `MUL/SH` 重量化继续沿用同一套行表（`SH_*` 标定值见 `mem/params.json`）。

**当前数值精度（v20 int8 权重，12/15 实测）：**

| 指标 | 值 |
|---|---|
| int8 权重 vs fp32 权重余弦（逐张量，`trained_i8` 复算） | **0.99971–0.99999**（旧 int4 per-row：0.9906–0.9996） |
| 部署口径评测（eval_v2 四格 old64/old128/new64/new128） | v16 int4 43.859/42.784/44.289/43.264 → **int8 45.199/44.254/44.949/44.029**（+1.34/+1.47/+0.66/+0.77） |
| 8 步 argmax 与 golden 一致（tb_model E2E） | **8/8**，512 logits 逐值相等 |

**v21（BPE-int8，12/16 实测）**：沿用同一 int8 权重 + 每行 `MUL/SH` 重量化；int8 权重 vs fp32 余弦 **0.9997–0.9998**，argmax 与 fp32 一致 **11/12**；重标定后的 `SH_*` 见 `docs/66` §13.6（`SH_ADD` 仍 2、残差 rms 60.4 / 饱和 1.1%）。BPE 词表带来的质量变化见 `docs/90`。

量化已经不是瓶颈——**目前的质量上限来自模型容量（44 万参数）**（v27 起数值结构主因已修：精确整数 RMSNorm，见 `docs/90` §21）。
int8→int4 的收益与代价（v20 构建、cycles、板级复核）见 `docs/90_experiment_report.md` §12 与 `docs/20_verify.md` §9。

---

## 16. 内存映射（`amem` 的 64 位字地址）

| 区 | 范围 | 用途 |
|---|---|---|
| `X` | 0 .. 127 | 残差流 |
| `Q` | 128 .. 255 | 当前 token 的 Q |
| `KVK` | 256 .. 767 | K cache（2 层 × 128 × 32 / 16 字） |
| `KVV` | 768 .. 1279 | V cache |
| `P` | 1280 .. 2303 | 概率矩阵（最大 128×128 / 16） |
| `H` | 2304 .. 2623 | FFN 中间（320） |
| `G` | 2624 .. 2943 | gate/up 临时 |

---

## 17. 每个参数是怎么定的（速查）

| 参数 | 值 | 为什么是这个值 |
|---|---|---|
| `VOCAB=512` | 512 | v21：BPE 512 = 90 基础字节 + 422 merge（9-bit）；v20 及以前：字节级 256 + EOS + 余量；再大 emb ROM 装不下 |
| `D=128` | 128 | BRAM 预算下的最大宽度 |
| `NLAYER=2` | 2 | 3 层 ROM 超 612 KB |
| `NHEAD=8, HDIM=16` | 8×16 | 头维 16 是 RoPE 表与点积流水线的折中 |
| `KVHEAD=2` | 2 | KV cache 省 4 倍 |
| `FFN=320` | 320 | 2.5d，SwiGLU 的常见比例 |
| `TMAX=128` | 128 | amem（P 区 128×128/16 字）与 BRAM 预算的折中；int8 权重不改变 amem 布局 |
| `SCORE_SH=9` | 9 | 饱和率 1.92%（8 时 35%，6 时 70%） |
| `SH_ADD=2` | 2 | 由 `RMS_TARGET=64` 标定得出，压残差饱和到 <1% |
| `MUL∈[64,127]` | Q7 | 保证 `MUL·127 < 2^15`，乘法器 16 位够用 |

---

## 18. v21：BPE 9-bit token 与 PL 去 token 化

> 2026-12-16 数据/工具链冻结（T3 `sim.ps1` 10/10 ALL PASS、T4 固件复核 17/17）；**v21 已上板验收**（贪心 5/5×48/48、采样一致、串口 3 组 + EOS、拍数与 v20 相同；`results/hw_v21_all.log`、`hw_v21_fw_uart.log`；`docs/90` §13.8）。权重/工具链细节见 `docs/66_int8.md` §13。
> 模型数值语义（§4–§13 的 BFP、RMSNorm、RoPE、softmax、SwiGLU、int8 重量化；其中 RMSNorm 在 v27 起由 Pow2 近似换成精确整数 rsqrt，§4）**全部不变**；变的是「token 是什么、怎么进出芯片、文本由谁画」。

### 18.1 Tokenizer 与数据（V=512，9-bit）

| 项 | 值 |
|---|---|
| 词表 | 512 = **90 个基础字节**（语料实际出现的字节，升序：id0=EOS `0x02`、id1=LF `0x0a` … id89=`}`）+ **422 条 merge**（id 90..511，2..7 字节；最长 7） |
| token id | **9-bit**（0..511）；id0 = EOS（RTL detok 输出空串 `len=0`，生成遇 0 即停） |
| 编解码 | `tools/tessera/bpe/bpe.py`（`encode_text`/`decode_display`/`detok_words`）；词表 `tools/tessera/bpe/tokenizer.json` |
| 默认 prompt | `It was the best of times, it was` = `[39,93,162,121,62,409,149,287,355,170,83,135]`（12 token） |
| 校准 prompt | `tessera!` = `[80,388,96,61,3]` |
| board prompts | `First:\n\n` = `[36,152,155,27,1,1]`；`ROMEO:` = `[48,45,43,35,45,27]`；`zzzzzzzz` = `[86]*8` |
| 反查表 | `mem/hex/detok.mem`：512 行×64-bit（16 hex），`word = {b6..b0, len}`；`len=word[7:0]`（0..7），字节 i 在 `word[8*(i+1)+:8]`（i=0 先出）；id0 `len=0`；sha16 `5DE857E639E18787` |
| prompt 表 | `mem/hex/prompt.mem`：12 行×3 hex（9-bit）；`mem/prompt.mem` 与 `results/vectors/prompt.mem` 同值十进制 |

- 训练：BPE-int8 蒸馏（`tools/tessera/bpe/exp_bpe_i8.py`，teacher `teacher_bpe.npz`，30k 步，best val loss 4.1793 / acc 16.53%）；权重 `trained.npz`（= `trained_bpe_i8.npz`），仍是 FFN=320、393,728 参数、int8 权重 + 每行 `MUL/SH`。
- 词表大小仍由 emb ROM 决定（512×128 = 65,536 B）；v21 在不动 ROM 的前提下用「90 基础字节 + 422 merge」替代 v20 的「256 字节 + 占位」。

### 18.2 AXI-Lite 协议（与 `docs/66_int8.md` §13.3 一致）

| 偏移 | 名 | 写 | 读 |
|---|---|---|---|
| `0x00` | CTRL | bit0=start（`1`=贪心；`5`=T1；`13`=T2）；bit1=软复位（`2`）；bit2=SAMPLE_EN；bit3=SAMPLE_T2 | — |
| `0x04` | NP | prompt token 数 1..32（0→1、>32→32 钳位） | 当前 NP |
| `0x08` | PROMPT | **`w_data[9:0]==10'h200` → 清写指针**；否则写入 9-bit token（`w_data[8:0]`），指针 0..31 自增回卷 | 当前写指针 |
| `0x10` | TOKEN | — | `{22'd0, fifo_empty, tok_head[8:0]}`（低 9 位 token id；bit9=1 表示 FIFO 空）；读即弹出 |

- FIFO **16×9**（`tess_axil`）：`token_valid` 时写入（满则丢），PS 读 `0x10` 弹出。
- `NP` 范围 1..32；默认 prompt 12 token（`tess_top` 自动运行固定 `NP=12`；`tess_axil` 的 `np_reg` 复位值 8，由 PS 显式写实际 token 数）。
- **清指针 = 写 `0x200`**（数据值为 `0x200`，地址仍是 `0x08`）：只清写指针、不擦 `prompt_ram`；写 NP / CTRL.start 只触发 PL 重画第 1 行，不动指针、不清已写 token。旧 `0x100` 清指针作废（与 token 256 冲突）。
- 旧 8-bit 协议（v20 及以前：PROMPT[7:0]、`0x100` 清指针、TOKEN[7:0]）见 `results/_v20_board_all.tcl` 与 git 历史。
- `mem/hex/prompt.mem`（12×9-bit）供 `tess_top` 上电自动跑一次（20 ms 后 start），与 PS 写 `PROMPT` 无关。

### 18.3 `tok_detok.sv`（新增，512×64-bit 反查 ROM）

- 接口：`start`（单拍，仅 IDLE 接受）、`tok[8:0]` → `out_byte[7:0]`、`out_valid`、`busy`、`done`。
- 表：`(* rom_style="block" *) logic [63:0] detok_rom [0:511]`，`$readmemh("mem/hex/detok.mem", ...)`；**1 块 BRAM**（512×64）。
- 时序（T0 = 采样到 `start=1` 的 posedge）：T0+1/T0+2 `busy=1`（同步读表 1 拍 + 装填）；**T0+3 起 `out_valid=1` 输出首字节**，之后逐字节背靠背（共 `len` 拍，中间不插空拍）；`len>=1` 时最后一字节后一拍 `busy` 落 0、`done` 单拍（T0+3+len 处 `busy=0`）；`len==0`（EOS）无 `out_valid`，T0+1 `busy=1`、T0+2 `busy=0`。调用方以 `busy` 1→0 为 token 完成。
- 实例：`tess_axil` 与 `tess_top` 各一个；`tess_axil` 的 prompt 回显与 token 文本**分时复用**同一个 detok（`pst==P_REQ` 时给 prompt token，否则给 token 缓冲；两者只在 `!dt_busy` 启动，token FSM 等 prompt 画完）。

### 18.4 `tess_axil`：LCD 双 FSM

字符缓冲 **100×30**（0 基行 0..29 × 列 0..99）；行 0 标题 `TESSERA-440K`（12 字符）复位后由 PL 画、之后不再改写；纯文本写口仲裁：标题 > token 字节 > prompt 前缀/回显。

| FSM | 触发 | 行为 |
|---|---|---|
| prompt（`P_*`） | 写 NP、写 CTRL.start（bit0）、复位 | 重画第 1 行（0 基行 1 = 物理第 2 行）：先 `"> "` 前缀（`P_GT`/`P_SP`），再对 `prompt_ram[0..NP-1]` 逐个经 detok 输出（`P_REQ`/`P_WAIT`）；`NP` 取 `np_new`/`np_reg` 钳位值 |
| token（`T_*`） | `token_valid`（锁存 9-bit） | 等 prompt 画完且 `!dt_busy` 后，经同一 detok 逐字节追加到**0 基行 2..29**（物理第 3..30 行）；写满 100 列换行；行 2..29 循环覆盖 |

- 字节→光标规则（与 v20 一致）：**LF（`0x0A`）只推光标、不写字符**；可打印 `0x20..0x7E` 原样；其余 → `'.'`（`txt_sanitize`）；写满 100 列自动换行（`pcol==99` → `pcol=0`、`prow=txt_next_row`）；`txt_next_row`：≥29 回 2（prompt 从行 1 起，之后同样是行 2…）。
- 写口仲裁保证 PS 在 token 解码中途写 NP 也不丢 token 字节（token 字节优先于 prompt 前缀/回显）；写 PROMPT 不影响显示，写 NP 后由 prompt FSM 重画；`tess_top` 的 `prompt.mem` 不参与该路径。

### 18.5 `tess_top`：PL 去 token 化（上电自动运行）

- `NP=12`（`prompt_rom[0:127]` 9-bit，读 `mem/hex/prompt.mem`）；上电 ~20 ms 后 `start_pulse` 自动跑一次，`n_gen=48`。
- `sched` 产出 9-bit `token_out`/`token_valid` → `tok_pend` + `tok_tok[8:0]` 锁存；`W_TOK_REQ` 启动 `tok_detok`；`W_TOK` 期间每个 `out_valid` 字节：① 写 LCD（可打印原样，其余含 LF → `'.'`，`dt_ch`；**tess_top 不做换行**），从 0 基行 1（物理第 2 行）起、满 100 列换行、行 1..29 循环；② 压入 `tx_buf[0:7]`（最长 token 7 字节，`tx_n` 计数）。
- 解码结束（`!dt_busy`）：若 `tx_n!=0` 进 `W_TX`，**把本 token 的整串字节逐字节经 `uart_tx` 发出**（先压缓冲、解码完再整串发）；`len=0` 无字节直接回 `W_IDLE`。
- 行 0 右侧每 ~21 ms 刷新 8 位十六进制 `cycle` 计数；`done` 后在行 2 列 0 写 `DONE`（`cw_addr=200`）。
- 该路径**不依赖 PS**：PS 只读 `TOKEN`/状态；`tess_axil`（PS 写 prompt + 读 FIFO）与 `tess_top`（ROM prompt + 自打印）共用同一套 `tok_detok` 与 `detok.mem`。

### 18.6 `sched` 与内存

- `sched`：`etok` / `token_out` / `tok_cur` 均 **9-bit**；`etok <= (gen_cnt==0) ? pdata : tok_cur`（prefill 用 prompt token，decode 用上一 token）；emb 行 = `AEW + etok*32` 字（`etok≤511 → 511*32+31 = 16,351 < AN_L0_WQ=16,384`，不越界）；其余（1 拍 ROM 读、gemm_row、KV、softmax、perf）不变。
- 内存映射 / `amem` 布局（§16）**不变**；prompt 只改用 32×9-bit 小 RAM（`tess_axil`）或 12×9-bit ROM（`tess_top`，`mem/hex/prompt.mem`）。
- BRAM 变化：新增 `tok_detok` 的 detok ROM **1 块**（512×64-bit）；其余同 v20（v20 = 117.5/140）。**v21 实构 118.5/140**、LUT 13,095、FF 5,516、DSP 36、WNS +2.260（`results/bd_vivado_v21.log`、`docs/20` §10）。

### 18.7 自检与对拍

- `run_all.py` 11 项（含 BPE 9-bit 协议：`detok.mem` 512 行逐项、board 三组 48 token+text、`prompt.mem` 三处一致）；`check_i8_torch` 10,240 logits 逐 logit 相等（max|diff|=0）。
- `tb_model` 8 步×512 logits 逐值相等（`TOKEN=[98,121,73,486,73,486,79,193]`）；`tb_axil` First/ROMEO 首 token 39/2；`tb_sample` `zzzzzzzz` 前 8 = `[108,95,1,121,73,109,67,90]`；`sim.ps1` **10/10 ALL PASS**。
- 板上对拍注意：`tessera!`（校准 prompt，不在 board golden 三组内）贪心首 token 就是 EOS id 0；默认 prompt 48 token 无 EOS。详见 `results/fw/v21_report.md` §5。

---

## 19. 已知的架构级近似（以及它们的影响）

| 近似 | 影响 | 改进成本 |
|---|---|---|
| ~~Pow2-RMSNorm~~（v27 已换精确 rsqrt） | 旧口径归一化精度 ~6 位；v27 起误差 ≤0.24% | **已做**（LUT 256×22b + 移位；成本见 `docs/20` §16） |
| int8 激活 | 每层 8 位有效位 | 提到 int16：+1~2 BRAM，乘法器翻倍 |
| 8 位 softmax | 长上下文失真 | 32 位 LUT + 更宽 `p` |
| 贪心采样（默认） | 容易循环（`the the the`） | v18 已加 LFSR 温度采样（shift 11/12，T=1/T=2 可读）；改默认需一次 bit 构建 |
| 词表固定 512（v21 起 BPE：90 基础字节 + 422 merge；v20 及以前字节级） | v21 已把词形学习从字节级提升到 merge 级；再大（如 32k）受 emb ROM（512×128）限制装不下 | 换更大 ROM 不可行；只能靠更好训练/蒸馏 |

---

## 20. 一句话总结

**Tessera-440K 是一个"把 GPT 结构的每个环节都压到 int8 权重 + int8 激活、把权重固化进 6×16,384×32 位 BRAM ROM（v28 起 64-bit 权重口）、用 8 路并行点积在一个 50 MHz 的小 FPGA 上跑完整 prefill+decode"的稠密 Transformer。** v21 起 token 为 9-bit BPE id（512 词表），文本进出由 PL 的 `tok_detok` 与 LCD/UART 状态机完成，PS 只负责写 prompt / 读 token。它的价值不在模型质量（44 万参数的模型仍偏小），而在**每个数值语义都被逐位验证过**：RTL 与 Python 参考的 512 个 logits 逐步相等，权重 int8 逐张量余弦 0.9997–0.99999（v21 BPE-int8 0.9997–0.9998），8 步 argmax 完全一致。

## 21. v30：L4F104 深窄形架构（12/18）

- **形状**：d_model 128、**层数 4**、8 头 × 16 维、KVH=2（GQA）、**FFN=104**、V=512、TMAX=128；参数 **390,144 B**（weights 389,120 + γ 1,024；emb 65,536 + 4×80,896）。
- **层循环**：`sched` 用 `layer`（2-bit，0..3）外循环：norm1 → Q → attn → 残差 → norm2 → FFN → 残差；`Q_R2` 在 `layer<LAST_LAYER` 回 `Q_CP1`，末层进 `Q_LN`（用末层 γ：`BG_LAST2`）；KV 按层 `kkb_l=KKB+layer*KVL15`、`kvb_l=KVB+layer*KVL15`（`KVL15=512` 字）；trow 表按层（每层 656 行）；γ 行 `2*l`（g1）/`2*l+1`（g2）；gram 128×64、gaddr 7-bit。
- **权重布局**：`A_L{l}_*`：L0 起始 65,536，层步长 80,896 B；层内相对字偏移 wq 0 / wk 2,048 / wv 2,560 / wo 3,072 / gate 5,120 / up 6,784 / down 8,448（每层 10,112 字）。
- **amem**：X 0..511、Q 512..1,023、KVK 1,024..3,071（4 层×512）、KVV 3,072..5,119、P 5,120..7,167、H 7,168..7,583（NPM×FFN/8）、G 7,584..7,999；AW=8,000。
- **表**：mul/sh 3,136 行（4×656 + LM 512）；SH 键 36 个。
- **回归/存储**：`TESS_L2F320` 宏可回 L2F320 回归（`-d TESS_L2F320`，清 `xsim.dir\work`）；`scripts/sim.ps1` 默认 L4F104。
- **性能**：prefill(12) 210,664 拍、decode ~63,685 拍/词（v29：161,396 / 58,449）；精度 old 2.64957 / new 2.52177 bpb（v27：2.67926 / 2.56951）→ 生产 v30（§0 表、docs/90 §29）。

## 22. v31：attn/SwiGLU 流水架构（12/19）

- **不变**：形状（L4F104，4 层/FFN=104）、权重 ROM 布局/表、amem 区（X 0..511、Q 512..1,023、KVK 1,024..3,071、KVV 3,072..5,119、P 5,120..7,167、H 7,168..7,583、G 7,584..7,999）、golden；**只改 `sched.sv`**。
- **PT 行重写**：`S_A_PT` 置 fill/first-addr → `S_A_PT0` 17 拍循环（pw=1..17）：pw=1..15 发读字，pw=2..17 写回 `pt_wi=pw-2`（ardata 2 拍后到即写；`pat_w` 按 `pt_wi*8+b > qi` 判 fill）；50→**18 拍/行**（384 行 × −32）。
- **score 流水**：`k_rd` 字计数，2 拍延迟恰好数据到达即用；`K3=37` 偶词到达（乘 `prd_a`，写回前一 key 分数+更新 mx）/`K4=27` 奇词到达（乘 `prd_b`；末 key 回 `K0=34` 收尾）；5→**2 拍/key**，50→29 拍/行。
- **AV 流水**：`tag_d1/tag_d2` 对齐 ardata；`V0=49` 每拍发地址（每 8 key 插 1 个 P 读）；P 进 `pword`；V 偶词乘 `avp_a` 累加 `acc[0:8]`、奇词 `v1<=ardata; avp_b<=avp_a` 乘进 `acc[8:16]`；`v_c` 到 `v_last_n-1` 转 `VW0`（写 avw0 同时用 `avp_b*v1` 补完 `acc[8:16]`）；5→**2 拍/key**。
- **SwiGLU**：`U4=24` 8 拍循环 1 字节/拍（`silu_sb=si-1`、`idx_r` 预取；si=8 哨兵读 hw[0] 不锁存）；21→**13 拍/字**（`U5=25` 闲置）。
- 状态号复用（K0=34 末 key 写回、K3=37 偶词到达、K4=27 奇词到达、PT0=39 17 拍循环、V0=49 合并循环、U4=24 8 拍循环；PT1/PT2、V1–V4/VP/VP1/VP2、K1/K2、U5 闲置）→ `summarize_cycles.py` 状态→语义映射不变。
- 性能：prefill(12) **178,152** 拍（v30 210,664，−15.43%）、decode **59,082** 拍/词（v30 63,685，−7.23%）；attn 54,496（−33.6%）、SwiGLU 8,116（−38.1%）；精度/语义不变。实验 L3F176（`TESS_L3F176` 宏；L=3/FFN=176，TROWS=2,912）未部署（`docs/90` §30.2）。

## 23. v32：softmax_row 跨行流式 + FIFO 反压架构（12/21）

- **softmax_row v2**（`rtl/softmax_row.sv`）：① `prenorm` 输入（1=行 max 已知 100）；② **跨行流式**：E 遍连续处理全部 `rows·stride_w` 字（每行写回 e），DIV 段 32 条 lane 并行（每行一条）31 步长除（32 拍），P 遍连续读 e 写 p；一次调用 `E(rows·stride+2) + DIV(32) + P(rows·stride+2)` 拍（rows=12,stride=16 → **420 拍**，v31 1,032 拍）；③ `prenorm=0` 保留旧逐行三遍路径（tb_softmax phase1 逐位对照）。
- **sched**：softmax 实例 `.prenorm(1'b1)`（PT 平移后行 max=100）；新增 `tok_ready` 端口，`S_FIN` 内 `if (tok_ready)` 才 `token_out<=best_n; token_valid<=1` 并推进，否则留在 S_FIN（FIFO 满时停等，不再静默丢 token）。
- **tess_axil**：`.tok_ready(~fifo_full)`；新计数器 `tok_cnt`（`tok_push` 时 +1，start 清零）、`tok_drop_cnt`（`token_valid && fifo_full`，反压后恒 0）；读口 `0x20 TOKCNT`、`0x24 TOKDROP`、`0x28 FIFOCNT`（当前占用 0..16）。`tess_top`/tb 接 `tok_ready=1'b1`。
- 性能：prefill(12) **158,568** 拍（v31 178,152，−11.0%；attn 54,496→34,912、SM2 33,056→13,472）、decode **58,506** 拍/词（v31 59,082，−1.0%）；LUT 21,163→24,737、FF 7,003→10,019（32 行缓冲 + 并行除法 + 计数器）；精度/语义/golden 不变（`docs/90` §31）。

## 24. v33：P3 提频（12/21；时钟架构）
- 时钟树：PS7 FCLK_CLK0 → `tess_axil_0/sys_clk`（AXI-Lite 异步桥 `s00_couplers`）→ `tess_axil` → `tess_top`/`sched`/`lcd_text`；v33 把 FCLK0 由 50 → 54.545456 MHz（请求 55，PS7 PLL 反算）；LCD 像素时钟 = sys_clk/2 由此随之 → ~27.3 MHz（800×480 刷新率 ~42 Hz 仍满足）。
- BD 接口属性 `FREQ_HZ` 与 FCLK 实际值绑定：`tess_axil.{sv,v}` 改 54545456 才能过 validate；`ps7_init` 必须用新 XSA 那份（旧值把 FCLK0 分频写回 50 MHz）。
- 逻辑/时序路径不变：WNS +1.256 ns @54.545 MHz；见 `docs/90` §32。

## 25. v34：q15 重量化通路与长标定（12/22）
- 数据通路：`gemm_row` 行尾 `qb[j] = sat8(f_rshmul(acc[j], MUL16, 15+SH))` — 32-bit 累加 × 16-bit MUL = 48-bit 积（`f_rshmul`）；`mul_b/shn_b` 16-bit；`mulrom/mul_b` 7→16 bit；`shrom` 仍 8-bit。
- 表：`mul_*.mem` 16-bit（Q15，3,136 行），`sh_*.mem` = SH 绝对值（shq+8）；`mem/` 重导（w.mem/emb/gamma 同形；ROM 容量不变）。
- 拍数/流水不变（q15 不改状态机/流水）：prefill 158,568、decode 58,506 拍/词；WNS +0.831 @54.545 MHz（v33 为 +1.256）；LUT +1,308（16-bit 表/乘法器）。见 `docs/90` §34。

## 26. v35：v34 权重 + EMA 0.997 影子权重（12/26）
- 架构与 v34 完全相同（L4F104、q15 16-bit 重量化、长标定、v31 流水、P1/P2、P3 54.545 MHz）；无 RTL/状态机/布局改动。
- 只有权重集换了（EMA 0.997 影子：`trained_bpe_i8_v35ema_997.npz` → `trained.npz`）→ `mem/`、`rtl/params.svh`、golden 重导；拍数同 v34（prefill 158,568、decode 58,506 拍/词）；WNS +1.002 @54.545 MHz（v34 +0.831）；LUT 26,084、FF 10,165、BRAM 116.5、DSP 74。见 `docs/90` §36。
