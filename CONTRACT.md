# Tessera-440K · 实现契约（Python 与 RTL 必须逐字一致）

本文件是唯一真值定义。Python 参考模型与 RTL 都按此实现；任何不一致都视为 bug。

> 注（2026-12-16 v21）：部署权重为 **BPE-int8**（`trained.npz` = `trained_bpe_i8.npz`，emb/线性层/γ 均 int8，FFN=320）；token 为
> **9-bit BPE id**（V=512：90 个基础字节 + 422 条 merge，EOS=0）；`.mem` 存储与 RTL 为 6×32-bit ROM 同址拼 64-bit 权重口（v28 起；v20–v27 为 3×32-bit）+ gram LUT + `detok.mem`
> 反查 ROM；PROMPT/TOKEN 协议与 PL 去 token 化见 §8 与 `docs/70_architecture.md` §18；数据/工具链见 `docs/66_int8.md` §13。
> 数学语义（BFP、exp LUT、per-row `MUL/SH` 重量化）自 v20 起不变；**RMSNorm 自 v27 起为精确整数 rsqrt（§4 下方注）；v28 起权重口 64-bit（存储布局不变，仅打包/读取变）**；v20 及以前为 8-bit 字节协议（EOS=0x02）+
> PS 写 LCDTXT，见 `results/_v20_board_all.tcl` 与 git 历史。

## 1. 模型

| 项 | 值 |
|---|---|
| V 词表 | 512（v21 起 BPE：id0=EOS、id1..89 基础单字节、id90..511 合并串；9-bit token id；v20 及以前字节级 char=byte 映射） |
| D 隐维 | 128 |
| L 层数 | 2 |
| H 头数 / HD 头维 | 8 / 16 |
| KVH KV 头 | 2（GQA，每 kv 头服务 4 个 q 头） |
| F FFN 中间维 | 320（SwiGLU） |
| TMAX 上下文 | 128 |
| 精度 | 权重 int8、激活 int8、累加 int32 |
| 结构 | pre-norm：x += Attn(Norm(x))；x += FFN(Norm(x))；末层后 Norm → LM Head（与 Embedding 共享权重） |

参数：emb 512×128 = 65,536；每层 163,840（q 16,384 / k 4,096 / v 4,096 / o 16,384 / gate 40,960 / up 40,960 / down 40,960）+ 2×norm γ(128) = 256 → 两层 328,192；合计 **393,728 字节**。

## 2. 整数语义（逐算子）

```
rs(x, s)   = (s == 0) ? x : ((x + (1 << (s-1))) >> s)        # 算术右移，round-half-up
sat8(x)    = min(127, max(-127, x))
bitlen(x)  = x == 0 ? 0 : (位数，即 floor(log2(x)) + 1)
```

1. **BFP 量化**（向量 → int8，块浮点）：`m = max|x|`；`k = max(0, bitlen(m) - 7)`；
   `q[i] = sat8(rs(x[i], k))`。k 随向量走，不存盘。
2. **矩阵乘**：`y32[n] = Σ_k a_q[k] * w_q[n][k]`（int8×int8→int32）。
   输出 `y_q[n] = sat8(rs(y32[n], SH))`，`SH` 见 `params.svh`（每矩阵一个）。
3. **残差**：`r[i] = sat8(x[i] + rs(y[i], SH_ADD))`，`SH_ADD` 每层一个。
4. **Pow2-RMSNorm**（历史：v2–v26；**v27 起改为精确整数 RMSNorm：`y=sat8((x·γ·T+2^16)>>17)`，`T=⌊2^17·√128/√ss⌋` 由 256 项 LUT 给出，见 `docs/66_int8.md` §15 与 `docs/90` §21**；以下为历史记录）：
   `ss = Σ x[i]^2`；`k = max(0, bitlen(ss) - 7) >> 1`（**指数取半，向下取整**）；
   `y[i] = sat8(rs(x[i] * γ[i], k))`，γ 为 int8。
   * 为什么要 `>> 1`：`2^k` 才是"除以 rms r"而不是"除以 r²"。设 `ss ≈ D·r²`，
     `bitlen(ss) ≈ log2(ss)+1`，取半后 `2^k ≈ √(D·r²/128) = r`（D=128），
     于是 `y ≈ x·γ/r`，输出保留 `≈ γ` 个量化电平。旧公式 `k = bitlen-7` 给出
     `2^k ≈ r²`，等效除以 r²，norm 输出只剩 3~4 个电平（实测），后级有效位被吃掉。
   * 取整方向：`k` 必须向下取整（`(bitlen-7)>>1`，bitlen 为奇数时也向下）。
     Python `ref_int._norm()` 与 RTL `norm_pow2.sv` 用同一个表达式，逐位一致。
   * 缩放量级变了之后，γ 与 `SH_ADD` 由 `quantize.calibrate()` 重新标定；
     若残差饱和率 > 1% 再考虑恢复 `RMS_TARGET` 的额外右移。
5. **RoPE**：`x'=rs(x*cos - y*sin, 15)`，`y'=rs(x*sin + y*cos, 15)`，cos/sin 为 int16 Q15，表 `rope_cos.mem` / `rope_sin.mem`（TMAX×HD/2 = 128×8 = 1024 项），按 `pos, dim/2` 索引。
6. **注意力分数**：`s32 = Σ_d q[d]*k[d]`；`s = sat8(rs(s32, 9))`。
   * 为什么是 9：int8 的 q/k 均值幅值约 65–75（per-channel 标定后每行满量程），
     16 维点积 |s32| 实测 rms ≈ 2.0×10⁴、p90 ≈ 3.5×10⁴。原来的 `>> 2`
     （=除 √HD=4）后 98%/99% 的分数被 sat8 截断，截断点梯度为 0 → 注意力学不动。
     任务书先试 `>> 6`，实测饱和率仍有 70.7%/68.1%（>20%）；加到 `>> 8` 时标定
     权重上 12.7%/9.6%，但训练 3000 步后回升到 **21.2%/35.3%**（L1 未达标）。
     v3 再挪一位到 `>> 9`：标定权重探针 **0.22%/0.07%**、训练后 **<1%**，留足余量。
   * 这与"除 √HD"不再等价，是**有意的量化取舍**：softmax 的 `d = m - s` 是平移
     不变的，score 的整体缩放只改温度；关键是不能进 sat8 饱和区。EXP_LUT 每级
     d 的间隔为 1（衰减 e^-1/4），`>> 9` 后的分辨率仍足够（1 LSB = 512 原始点积）。
   * `SCORE_SH = 9` 同时定义在 `tools/tessera/ref_int.py` 与 `rtl/sched.sv`
     （`sc_val = f_sat8(f_rsh(sc_sum, 9))`），两边必须同步。
7. **Softmax**（每行）：
   `m = max(s)`；`d[i] = m - s[i]`（≥0，>31 视为 31）；`e[i] = EXP_LUT[d]`（33 项，Q0.8，`EXP_LUT[0]=256`）；
   `S = Σ e[i]`；`R = floor(2^30 / S)`（整数除法，RTL 用恢复余数除法器）；
   `p[i] = (e[i] * R) >> 24`（0..127）。
8. **AV**：`y32[j] = Σ_i p[i] * v[i][j]`；`y = sat8(rs(y32, SH_AV))`。
9. **SwiGLU**：`g = sat8(rs(g32, SH_G))`，`u = sat8(rs(u32, SH_U))`；
   `h = sat8(rs(SILU_LUT[g + 128] * u, 7))`，SILU_LUT 为 256 项 int8。
10. **LM Head / argmax**：`y32[n] = Σ_k emb[n][k] * x[k]`，取 argmax（并列取最小下标）。

## 3. 权重内存布局（.mem：每行一个十进制有符号整数）

```
offset            size        张量
0x00000           65536       emb[512][128]
0x10000           16384       L0.wq[128][128]
0x14000            4096       L0.wk[32][128]     (KVH*HD = 32 行)
0x15000            4096       L0.wv[32][128]
0x16000           16384       L0.wo[128][128]
0x1A000           40960       L0.gate[320][128]
0x24000           40960       L0.up[320][128]
0x2E000           40960       L0.down[128][320]
0x38000           16384       L1.wq[128][128]
0x3C000            4096       L1.wk[32][128]
0x3D000            4096       L1.wv[32][128]
0x3E000           16384       L1.wo[128][128]
0x42000           40960       L1.gate[320][128]
0x4C000           40960       L1.up[320][128]
0x56000           40960       L1.down[128][320]
```

以上 `emb..L1.down` 共 `0x60000 = 393,216 B`（`mem/w.mem`；`AN = byte/4`，`AN_TOTAL=98,304`）。γ 不在 `w.mem` 里：单独
`mem/gamma.mem`（512 B，按以下偏移）与 `mem/hex/gram.mem`（64×64-bit，行 r 第 q 个字 = γ 行 r 字节 8q..8q+7）：

```
gamma.mem 偏移     大小         张量           gram 字
0x000              128         L0.g1 (γ)       0..15
0x080              128         L0.g2          16..31
0x100              128         L1.g1          32..47
0x180              128         L1.g2          48..63
```

`AN_*` 为 32-bit 字偏移（= byte/4），`A_*` 为字节偏移；`WBYTES=393,728`（int8 参数字节数，含 γ），`FFN=320` 定义在 `rtl/tess_pkg.svh`。
（v21 布局与 v20 相同；偏移以 `mem/params.json:layout` 为准。）

## 4. 激活与 KV 布局

- `X[ T ][128]`：残差流（int8）
- `Y[ T ][320]`：FFN 中间（int8）
- `P[ T ][TMAX]`：每头分数/概率（int8），按头复用
- `KV_K[L][T][KVH][HD]`、`KV_V[L][T][KVH][HD]`：int8

## 5. RTL 模块与接口（SV）

| 模块 | 说明 |
|---|---|
| `dot8.sv` | 8 路 int8 点积，单周期出 int32 部分和 |
| `gemm_row.sv` | 行缓冲 GEMM：权重行载入一次，对 T 个 token 复用；`start/busy/done` |
| `norm_rms.sv` | 精确 RMSNorm：平方和 + `f_rms_T` LUT + `f_norm8`（v27 起；历史 `norm_pow2.sv` 已删） |
| `softmax_row.sv` | max / EXP_LUT / sum / 恢复余数除法 / p7 |
| `rope.sv` | Q15 LUT 查表 + 复数旋转 |
| `kv_cache.sv` | 2 层 × 2 KV 头环形缓存 |
| `sched.sv` | 全模型 FSM：prefill(T=P) 与 decode(T=1) 共用 |
| `tok_detok.sv` | BPE token→文本字节解码器：512×64-bit 反查 ROM（`mem/hex/detok.mem`，`{b6..b0,len}`），T0+3 首字节、背靠背、len=0 空串（EOS）；`tess_axil` prompt 回显与 token 文本分时复用 |
| `perf_cnt.sv` | cycle / 权重读字节 / MAC 计数 |
| `lcd_text.sv` | 800×480，100×30 字符，8×16 字模 |
| `uart_tx.sv` / `uart_rx.sv` | 115200 @ 50 MHz |
| `tess_top.sv` | 顶层，PL 独立运行，无需 PS |

时钟：`sys_clk` 50 MHz（U18）；LCD 像素时钟 = 25 MHz（50 MHz 二分频）。

## 6. LCD（ZYNQ MicroSYS V1.3，4.3" 800×480）

H_SYNC 128 / H_BACK 88 / H_DISP 800 / H_FRONT 40 / H_TOTAL 1056
V_SYNC 2 / V_BACK 33 / V_DISP 480 / V_FRONT 10 / V_TOTAL 525
24 位 RGB（`lcd_rgb[23:0]`），`lcd_de`、`lcd_hs`、`lcd_vs`、`lcd_clk`、`lcd_bl`、`lcd_rst`。

## 7. 目录

```
Tessera-440K/
  CONTRACT.md  README.md
  docs/        00_spec 10_arch 20_verify 30_build 40_board
  tools/tessera/  model.py ref_int.py quantize.py export_mem.py gen_vectors.py make_font.py
                  check_i8_torch.py run_all.py gen_board_prompts.py bpe/{bpe.py,tokenizer.json,emit_rtl_tables.py}
  mem/         w.mem  gamma.mem  hex/{w0..w5,gram,prompt,detok}.mem  rope LUT  exp/silu LUT  mul/sh  font.mem  prompt.mem
  rtl/         *.sv
  tb/          tb_*.sv
  scripts/     sim.ps1 sim.tcl build.tcl
  results/     仿真与综合日志
```

---

## 8. v21 注记（2026-12-16 数据/工具链冻结）

- **token**：v21 起为 **9-bit BPE id**（V=512）：90 个基础字节槽（id0=`0x02` 作 EOS、id1=LF `0x0a` … id89=`0x7d`）+ 422 条 merge（id 90..511，2..7 字节，最长 7）。**EOS = id 0**（RTL 解码为空串 `len=0`，生成遇 0 即停；v20 及以前 EOS=`0x02`）。编解码见 `tools/tessera/bpe/bpe.py` 与 `tokenizer.json`。
- **PROMPT/TOKEN 协议**：按 `docs/70_architecture.md` §18.2（与 `docs/66_int8.md` §13.3 一致）：`0x00 CTRL`（写 `1`=贪心 / `5`=T1 / `13`=T2 / `2`=软复位）、`0x04 NP`（1..32，默认 prompt 12 token）、`0x08 PROMPT`（写 9-bit token；**写 `0x200` 清写指针**）、`0x10 TOKEN`（读 `{22'd0,fifo_empty,tok_head[8:0]}`，读即弹出）、FIFO 16×9。旧 8-bit 协议（v20 及以前：`0x100` 清指针、TOKEN[7:0]）作废。
- **权重与数据**：`tools/tessera/trained.npz`（= `trained_bpe_i8.npz`；FFN=320、393,728 B、int8 布局同 §3，但各行偏移以 `mem/params.json:layout` 为准）；`mem/hex/{w0..w5,gram}.mem`（v28 起 6 个 16,384×32 数组；v20–v27 为 w0/w1/w2 各 32,768 行）规则同前；新增 `mem/hex/detok.mem`（512×64-bit，`word={b6..b0,len}`，sha16 `5DE857E639E18787`）与 9-bit `mem/hex/prompt.mem`（12 行×3 hex；默认 prompt `It was the best of times, it was` = `[39,93,162,121,62,409,149,287,355,170,83,135]`）；旧 `mem/hex/w.mem` 已删。`params.json`/`params.svh` 的 `SH_*` 为 v21 重新标定值；`AN_TOTAL=98,304`、`A_TOTAL=393,216`、`WBYTES=393,728` 不变。
- **显示/串口**：文本由 PL 的 `tok_detok` 解码后写入 LCD/UART——`tess_axil` 用 prompt 回显 + token 追加双 FSM（行 0 标题、行 1 prompt `"> "` 起、行 2..29 token；LF 只推光标、非打印→`'.'`、满 100 列换行）；`tess_top` 上电自动跑（`NP=12`、读 `mem/hex/prompt.mem`），每个 token 解码后整串经 UART 发出。PS 不再写 LCDTXT（窗口保留为兼容写口）。
- **旧协议 / 基线复现**：8-bit 字节协议（v20 及以前，PS 写 LCDTXT）见 `results/_v20_board_all.tcl` 与 git 历史；`eval_i8_check.py` 默认 prompt 受 BPE 影响，**复现 v20 字节基线须显式传字节 tokens**。
- **v21 冻结数值**：SH 表、golden（`golden.json` 8 步 argmax `[98,121,73,486,73,486,79,193]`、board 三组首 8 token）、文件 sha/size 见 `docs/66_int8.md` §13.6；自检/对拍见 §13.5、§13.7。
