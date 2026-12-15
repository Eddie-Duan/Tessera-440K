# Tessera-440K · 实现契约（Python 与 RTL 必须逐字一致）

本文件是唯一真值定义。Python 参考模型与 RTL 都按此实现；任何不一致都视为 bug。

> 注（2026-12-15 v20）：部署权重为 **int8**（`trained_i8.npz`，emb/线性层/γ 均 int8，FFN=320）；`.mem` 存储与 RTL 为
> 3×32-bit ROM + gram LUT，int4 打包与位平面描述见 `docs/66_int8.md` 与 `docs/90` §12；数学语义（BFP、Pow2-RMSNorm、
> exp LUT、per-row `MUL/SH` 重量化）不变。

## 1. 模型

| 项 | 值 |
|---|---|
| V 词表 | 512（字节级 + 特殊符，char=byte 直接映射） |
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
4. **Pow2-RMSNorm**（硬件简化版，文档须注明）：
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
0x36000           16384       L1.wq[128][128]
0x3A000            4096       L1.wk[32][128]
0x3B000            4096       L1.wv[32][128]
0x3C000           16384       L1.wo[128][128]
0x40000           40960       L1.gate[320][128]
0x4A000           40960       L1.up[320][128]
0x54000           40960       L1.down[128][320]
0x5E000             128       L0.g1 (γ, int8)
0x5E080             128       L0.g2
0x5E100             128       L1.g1
0x5E180             128       L1.g2
```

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
| `norm_pow2.sv` | 平方和 + bitlen + 归一 |
| `softmax_row.sv` | max / EXP_LUT / sum / 恢复余数除法 / p7 |
| `rope.sv` | Q15 LUT 查表 + 复数旋转 |
| `kv_cache.sv` | 2 层 × 2 KV 头环形缓存 |
| `sched.sv` | 全模型 FSM：prefill(T=P) 与 decode(T=1) 共用 |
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
  mem/         w.mem  emb 表  rope LUT  exp/silu LUT  font.mem  prompt.mem
  rtl/         *.sv
  tb/          tb_*.sv
  scripts/     sim.ps1 sim.tcl build.tcl
  results/     仿真与综合日志
```
