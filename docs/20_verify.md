# 验收报告（Verification）

所有数字来自 `results/` 下的仿真/综合日志，可用 `pwsh -File scripts/sim.ps1` 一键复现
（`xvlog/xelab/xsim` 都走 `Start-Process -Wait` + 重定向；直接管道会卡住）。

本版 = **int4 权重（emb 保持 int8）+ int8 激活 + int32 累加 + per-channel 重量化
+ TMAX=128 + prefill 上限 NP_MAX=32**。

## 1. 单元级（xsim）

| tb | 覆盖 | 结果 |
|---|---|---|
| `tb_gemm_simple` | int4 半字选择 + per-channel 重量化（MUL=127/SH=1） | `[PASS] 16/16`，168 拍 |
| `tb_gemm_row` | 3 token × 16 行 × K=32 随机对拍；参考模型独立解包 int4、独立灌 MUL/SH 表 | `[PASS] 144/144`，912 拍 |
| `tb_norm` | 归一化（v27 精确 RMSNorm：3 token × 128 维 + 13 个 T 边界；旧 Pow2 71/71 已废） | `[PASS] 84/84`，387 拍 |
| `tb_softmax` | 4 行 × 32 元素：max / exp LUT / 2^30/S 除法 / p | `[PASS] 16/16`，272 拍 |
| `tb_kv` | KV cache 全量（TMAX=128 → 2048 字）+ 256 次随机字节使能 | `[PASS] 2048/2048` |
| `tb_lcd_text` | 一帧时序 + 字模像素抽样 | `[PASS] 16/16` |
| `tb_axil` | AXI4-Lite 从机：寄存器/指针/FIFO/软复位 + LCDTXT 全窗口（+0/+1984/+2999/+3072 回卷）+ 窗口外偏移仍应答 + 背靠背写不丢 B + DBG 槽位/第二窗口/内存窗口 + 逐位 token 对拍 | `[PASS] 83/83` |
| `tb_model` | 整模型 8 步推理 vs Python 位精确参考（`compare_e2e.py` 对 `golden.json`） | `E2E PASS`（8 步 × 512 logits） |
| `tb_sample` | 采样模式（`CTRL[2]`/`CTRL[3]`）：贪心 == golden、T=1/T=2 确定且与 Python 参考逐位一致 | `[PASS]`（7 项检查） |
| `tb_uart` | 自发自收 6 字节 | `[PASS] 5/5` |

### 1.1 上板实测 bug：LCDTXT 窗口 + 写响应，导致 AXI 挂死

**现象**：裸机串口日志停在 `[2] axi probe ok`，之后无输出；JTAG 看 `PC` 恒定不动、`CTRL=0`，
但 AXI 读写通路本身是通的。按 `sw/tess_main.c` 的执行顺序，`[2]` 和下一句 `[3] prompt printed`
之间只有一次 `lcd_clear_body()`（1900～3000 笔背靠背写），挂点与它吻合。

**缺陷 1（地址窗口太小）**：`rtl/tess_axil.sv` 的 LCDTXT 窗口原来是 `0x40..0x7FF`（1984 B），
而 `lcd_text` 的字符缓冲是 100×30 = 3000 B。PS 清屏一次写 3000 个字符，从第 1985 个起就
落在窗口外；原来的从机对这些越界写仍会回 B（所以它不是挂死的直接原因），但字符被丢弃，
屏幕后 10 行永远画不出来。

**缺陷 2（写响应会被合并，这才是挂总线的直接原因）**：原实现的写响应只有一个 `bvalid` 标志：

```systemverilog
if (wr_fire)                            s_axi_bvalid <= 1'b1;
else if (s_axi_bvalid && s_axi_bready)  s_axi_bvalid <= 1'b0;
```

PS 的 `Xil_Out32` 是背靠背的写（清屏是 1900～3000 笔连写），后一笔 `wr_fire` 完全可能
落在前一笔的 B 还没被接收的时候；此时第二笔的响应被"合并"进同一个 `bvalid`，主设备只
收到 1 个 B 却发了 2 笔写，于是永远等第二笔的 B —— CPU 挂在 store 指令上，PC 不动、
`CTRL=0`，与实测一致。**负向仿真已复现**：把响应逻辑换回单一 `bvalid` 标志重跑 `tb_axil`，
只有"2 笔背靠背写"这一条不过（`[FAIL] 33/34`，只收到 1 个 B）；修复后 `[PASS] 34/34`。

**修复**（`rtl/tess_axil.sv`）：

1. 窗口扩到 `0x40..0xC7F`（3072 B ≥ 3000），线性字符地址 `% 3000`：`+3000..+3135`
   回卷到 `0..135`，越界写也落在缓冲内、不会写飞。PS 侧 `LCD_ROWS_AXI` 恢复 30 行。
2. 写响应改 pending 计数（`b_pend`）：B 未接收时再来一笔就排队，B 被接收时先扣 pending
   再撤销 `bvalid`；同拍"来一笔 + 收一笔"保持 `bvalid`。每笔写事务恰好一个 `bvalid`。
3. 4 KB 窗口内未映射偏移（`0xC80..0xFFF`）读回 0、写忽略，`rvalid`/`bvalid` 照常返回。
4. `tb_axil` 新增 9 个检查（25/25 → **34/34**）：`+0`/`+1984`/`+2999`/`+3072` 四笔写落点、
   `0x43C00C80` 的写/读、背靠背两笔写必须收到正好 2 个 B（旧实现这里只有 1 个，会一直等）。

## 2. 整模型端到端（RTL vs Python 位精确参考）

`tb_model` 用 `+ng=8` 跑 prefill(8 token) + 7 次 decode（8 步 = 4096 个 logits），
`compare_e2e.py` 与 `results/vectors/golden.json` 逐值比对：

```
prompt = 'tessera!'  tokens = [116,101,115,115,101,114,97,33]
[对拍 1] prefill 末位 logits：512/512 相等，argmax 33 = 33
[对拍 2] 8 个步骤：每步 512/512 相等，argmax 全部一致
RTL token 序列 = [33,33,33,33,33,33,33,33] = golden
```

**结论：8/8 步 × 512/512 个 logits 逐值相等。**

### 2.1 已修 bug（v6）：`.g2` norm 误用 `.g1` 的 γ（2026-12-10）

* **现象**：换用蒸馏权重后 `tb_model` E2E 出现 1 LSB 差（每步 2~509 个 logits 不等，
  `max|Δ|=190`（相对 1.1e-3），argmax 8/8 一致；换回 v3 权重则 512/512 全等）。
* **定位**：给 `norm_pow2` 加 dump，把 5 次 norm 的输入 `X`/`γ`/`k` 与 Python 参考逐位对拍
  → 第 4 次（`x1_L1 → L1.g2`）输入 X 与 k 都相等，但 γ 在 dim 46/62/78 读到 126；
  而 `mem/w.mem` 里 `L1.g2` 全 127、`L1.g1` 恰好**只有**这 3 维是 126
  → 证明 `.g2` norm 用的是**上一次调用（`.g1`）的 γ**。
* **根因**：`rtl/sched.sv` 的 `S_L_NORM` 里 Q_N2 分支写成 `n_gam <= wb_g1;`
  （Q_N1 用 g1 正确、Q_LN 用 `BG21` 正确，只有 `.g2` 错了）。
* **为什么一直没发现**：v3 权重 4 个 γ 量化后全是 127（g1 ≡ g2），该 bug 不可见；
  蒸馏权重 `L1.g1` 有 3 维是 126，才第一次触发。
* **修复**：新增 `wire [15:0] wb_g2 = layer ? BG21 : BG20;`，Q_N2 改 `n_gam <= wb_g2;`。
  修后 `tb_model` 回到 **8 步 × 512/512 逐值相等**（`scripts/sim.ps1` ALL PASS）。
* **构建脚本加固**：`scripts/bd.tcl` 的 `stage_mem_all_runs` 原来只在 run 目录**没有**
  `mem/` 时才复制，会静默沿用上一次的 hex（综合不报错、`$readmem` 也能读到，
  但比特流里嵌的是旧权重）。已改成每次构建**强制删除 + 复制 + 逐字节校验**，不一致直接 error。

## 3. Python 参考模型自检（`results/python_selftest.log`）

| 项 | 结果 |
|---|---|
| 参数量 | 393,728（与 CONTRACT 一致） |
| BFP 量化往返误差 | 1.076%（< 2%） |
| 确定性 | 两次运行 logits md5 一致 |
| **与 fp32 模型余弦** | **0.9963**（实数口径）/ 0.9985（同网格），阈值 0.98，达标 |
| **argmax 与 fp32 一致** | **8/8**（逐位最小余弦 0.9904） |
| prefill(8) vs prefill(4)+decode×4 | 末位 logits 完全一致 |
| int32 溢出 | 标定 max\|y32\| = 16,256 ≪ 2³¹ |
| mem/ 回读一致 | 通过（emb int8 + int4 解包后逐值相同） |

## 4. 综合（`scripts/build.tcl`，xc7z020clg400-2，0 error / 0 critical warning）

| 配置 | LUT | BRAM | DSP | WNS @50 MHz（综合后） |
|---|---|---|---|---|
| int8 权重（最早基线，TMAX=64） | 11,576 | 139.5 | 32 | −9.016 ns |
| int4 全量化（TMAX=128） | 11,427 | 83.5 | 32 | −8.843 ns |
| int4 + emb int8 + per-channel + NP_MAX=32（流水化前） | 11,317 | 85.5 | 34 | −9.016 ns |
| **同配置 + 三级关键路径流水化（本版）** | **11,142** | **85.5** | **34** | **+6.766 ns** |

- 权重 ROM：393,728 B（全 int8）→ 197,120 B（全 int4）→ **229,888 B**（emb 留 int8）。
  BRAM 139.5 → 85.5，仍余 **54.5 块**。
- DSP 32 → 34：per-channel 的 `acc * MUL` 乘法各占一个 DSP。
- **时序已收敛**：`scripts/build.tcl` 单独综合 WNS +6.766 ns；本次（2026-12-08）
  `scripts/bd.tcl` 重建：综合后 +5.994 ns、实现后（真正的上板值）**+2.499 ns**，
  WHS +0.083 ns（TNS / THS 均 0）。
- 实现后资源（含 PS BD 与 LCD）：LUT 11,480 / FF 4,782 / BRAM 85.5 / DSP 34
  （流水化前 LUT 11,692 / FF 4,185 / BRAM 85.5：新加流水寄存器 +593 FF、组合逻辑 -233 LUT）。
- amem 4,992 → 7,680 字（NP_MAX 32）没有多耗 BRAM：8 个字节 bank 在 4,992 与 7,680
  两种深度下都落在"每 bank 2 个 RAMB36"的同一档。

### 4.1 关键路径是怎么找到的、每一级省了多少

`report_timing -max_paths 20 -nworst 20`（`scripts/timing_probe.tcl` /
`scripts/timing_map.tcl`，产物 `results/timing_paths.rpt`、`results/timing_map.txt`）
显示：**违例根本不在 `gemm_row` 的乘法加法树里**，而是调度器里"注意力分数点积"这一整块
组合逻辑（`sched.sv`：`ardata` → 16 次 MAC → `rs(·,2)` → `sat8` → `if (sc_val > mx)`）。
把这一块打拍后，违例端点从 **84 个降到 4 个**（只剩 `u_norm/ksh_reg[3:0]`），可见 84 个端点
基本都挂在这一个锥形域上（`u_sched/mx_reg[*]/CE` 以及由 `sc_val`/`mx` 驱动的 `c_wrdata[63:0]`）。

| 轮次 | 关键路径（源 → 目的） | 数据路径 | 级数 | WNS |
|---|---|---|---|---|
| 原状 | `amem` DOBDO → `u_sched/mx_reg[0]/CE` | 28.81 ns | 43 | −9.016 ns |
| ① 注意力分数两级流水 + `gemm_row` 点积两级流水 | `amem` DOBDO → `u_sched/u_norm/ksh_reg[3]/D` | 22.40 ns | 32 | −2.403 ns |
| ② `norm_pow2` pass1（平方和）两级流水 | `wmem` wdata → `u_sched/best_n_reg[0]/CE` | 18.49 ns | 27 | +1.524 ns |
| ③ LM Head 点积两级流水（仅 +1 拍/logit） | `gemm_row` `mul_r` → `wrbyte_reg[0]/D` | 13.23 ns | 15 | **+6.766 ns** |

每一级省下的就是上表相邻两行的 WNS 差：①+6.61 ns、②+3.93 ns、③+5.24 ns。
最终的残差最差路径是 per-channel 重缩放 `acc*MUL`（13.23 ns，15 级）——**不需要**
再加 `S_RQ`，它已经留了 6.8 ns 余量。实现后残差最差路径变成 `norm_pow2` pass2 的
`f_norm8`（18.08 ns，其中 62% 是布线），slack 仍为正（+1.469 ns）。


## 5. 实测性能（50 MHz，仿真计数器）

| 指标 | int8 最早版 | int4（全量化） | 流水化前 | **本版（流水化后）** |
|---|---|---|---|---|
| prefill 8 token | 1,198,056 拍 = 23.96 ms | 1,128,100 拍 = 22.56 ms | 1,136,612 拍 = 22.73 ms | **1,465,912 拍 = 29.32 ms（+29.0%）** |
| 8 步（prefill + 7 decode） | 3,113,329 拍 = 62.3 ms | 2,555,673 拍 = 51.11 ms | 2,621,809 拍 = 52.44 ms | **3,243,313 拍 = 64.87 ms（+23.7%）** |
| decode 每 token | 273,610 拍 = 5.47 ms | 203,939 拍 = 4.08 ms | 212,171 拍 = 4.24 ms（≈236 token/s） | **253,435 拍 = 5.07 ms（+19.4%，≈197 token/s）** |
| 每 token 权重读取 | 393,856 B | 197,248 B | 230,016 B（229,888 + 128 γ） | 230,016 B（不变） |
| 有效吞吐 | ≈ 2.25 MAC/cycle | ≈ 2.13 MAC/cycle | ≈ 2.08 MAC/cycle | ≈ **1.68 MAC/cycle** |

周期数代价来自三处（全部是 50 MHz 收敛的必要代价，功能逐值不变）：
- `gemm_row` 内循环每 8 个 MAC 从 3 拍变 4 拍（乘积寄存一拍）→ 主导 prefill 的 +29%；
- 注意力每算一个分数从 4 拍变 5 拍（乘积寄存一拍）；
- `norm_pow2` pass1 每字从 3 拍变 4 拍；
  LM Head 的点积流水几乎免费（用原有的等待拍换寄存器，每 logit 33→34 拍）。


## 6. 精度：per-channel 重量化 + emb 留 int8

### 6.1 公式（RTL 与 Python 参考同一份）

```
y_q[n] = sat8( rs( y32[n] * MUL[n], 7 + SH[n] ) )     每个输出行 n 一组系数
MUL ∈ [64,127]（Q7 尾数，int8 可存）   SH ∈ [0,15]（右移量，uint8 可存）
SH  = max(0, bitlen(M) - 8)      → 2^(7+SH) ≤ M，于是 127*2^(7+SH)/M ∈ (63.5,127]
MUL = round(127 * 2^(7+SH) / M)  再 clamp 到 [64,127]
```
有效增益 `MUL / 2^(7+SH) ≈ 127/M`，等价于"per-row 浮点 scale"，但只花**一次整数乘 + 一次移位**。
M 是标定时该行的 `max|y32|`（跨 token 取最大、多趟累计，避免换表后饱和）。
`quantize.row_tables()` 生成，`mem/mul_*.mem` / `mem/sh_*.mem` 落盘，`mem/hex/mul.mem`、
`mem/hex/sh.mem` 是拼好的 2,688 行字节流（`gemm_row` 内部两张 ROM，按行号索引）。

### 6.2 为什么还要把 emb 留成 int8

| 配置 | 末位余弦 | 8 步 argmax 一致 |
|---|---|---|
| 全 int4 + 全局 SH | 0.7401 | 5/8 |
| 全 int4 + per-channel | 0.8594 | 3/8 |
| **emb int8 + 其余 int4 + per-channel** | **0.9963** | **8/8** |
| 全 int8（对照） | 0.9969 | 8/8 |

逐级余弦定位（全 int4 + per-channel）：L0 已经很好（残差 0.979），误差全在 L1
（`down` 0.748、`o` 0.837），"同网格口径"余弦也只有 0.9105 —— 说明不是简单的舍入噪声。
根因：emb 是残差流的**起点**，int4 后 `X0 = emb[token]` 只有 ±8（4 bit）；而
Pow2-RMSNorm 的 `k = max(0, bitlen(ss)-7)` 是 ss 的阶跃函数，残差幅值一旦贴近 2 的幂
边界，int 与 fp32 两边的 k 会差 1，整层输出就放大/缩小 2 倍。per-channel 只作用在
GEMM 输出上，救不了起点精度；emb 占参数量的 16.6%，留 int8 只多 32,768 B ROM。

### 6.3 两个刻意的取舍

1. **AV 仍用全局 SH**：AV 输出（128 维）也试过逐行表，实测更差（0.48）——AV 的
   y32 只来自 `p·V` 的短求和，逐行缩放会把量化噪声按行放大后再进残差，反而发散。
2. **LM Head 的 per-row 表恒为 (127,0)、RTL 不消费**：logits 是 int32、跨行必须可比，
   逐行缩放会改变 argmax 语义。保留这张表是为了让"读表"这条路径在 RTL 里仍然存在
   且行为正确（表地址 `T_LM` 已生成、`params.svh` 有常量），换任何 per-row 方案都能接。

## 7. 已知限制

1. 顺序执行；`gemm_row` 每 8 个 MAC 花 4 拍（BRAM 同步读延迟 + 乘积寄存），
   LM Head 每 8 个 MAC 花 2 拍内完成，整体有效 ≈1.68 MAC/cycle。
2. `w.mem` 是混合格式：emb 65,536 B（int8）+ 其余 163,840 B（int4 打包）+ γ 512 B
   （γ=127 超出 int4 值域），合计 229,888 B = 28,736 个 64 位字。
3. 时序已收敛（见 §4.1）：综合后 WNS +6.766 ns、实现后 **+1.469 ns**。余量最小的一条
   仍是 `norm_pow2` pass2 的 `f_norm8`（18.08 ns 里有 11.25 ns 是布线）；若要再要余量，
   把 pass2 的 8 路"乘+移位+饱和"也拆成两级（多 1 拍/字，≈ +64 拍/token）即可。
4. `kv_cache.sv` 已通过自检但本版未例化（KV 暂存在 amem 的 KVK/KVV 区）。
5. NP_MAX=32 只是把 X/Q/H/G 的容量开到 32 token；`tess_top` 的 prompt 仍是 8 个
   token（`NP=8`），要真正跑 32 token prefill 需同时把 NP 与 prompt 表调到 32。
6. 上板前需 `python tools/tessera/make_hexmem.py` 生成 `mem/hex/`。
7. 离线参考 `ref_int.Tessera` 的 `prefill/forward` **不会自动清 KV/pos**：同一 model 对象
   连跑多个 prompt 会串状态（v16 实测 `zzzzzzzz` 后再跑 `ROMEO:` 从第 14 个 token 起偏）。
   生成板级 golden 时每个 prompt 前先 `m.reset()`（`tools/tessera/gen_board_prompts.py` 已这样做）。
   `tb_model`/`tb_axil`/`run_all`/`gen_vectors` 均为单次 prefill 或预期的 prefill→decode 续接，不受影响。

## 8. v19（FFN=448）构建尝试（12/15 20:00，未采用）

- 综合（`results/exp/ffn448_synth/`）：**post-synth WNS +5.357 ns**；LUT 25,088
  （15,900 logic + 9,188 mem；distributed RAM 9,126）；FF 5,512；DSP 36；
  **BRAM 144.5/140（RAMB36E1 144 + RAMB18 1 = 103.21%）**。
- 实现：`place_design` 报 **DRC UTLZ-1**（RAMB 超限）→ 未出 bit/xsa；
  `impl_1/system_wrapper.bit` 被本次构建清掉（v18 存档 bit/xsa 完好）。
- 根因：`w.mem` 34,880 字 > **32,768 字**（位平面 ROM 悬崖：每 bit 平面 64→128 块 RAMB36，
  +64 块）；`w.mem 字数 = (107,008 + 384·FFN)/8`，32,768 字上限 ⇔ **FFN ≤ 404**。
  生产保持 **FFN=320 / v16 / v18 bit**；背景与评测见 `docs/90_experiment_report.md` §10。

## 9. v20（INT8 权重）构建与上板（12/15 23:06–23:15，生产）

- 构建：`bd.tcl -tclargs bitstream`（`results/bd_vivado_v20b.log`，972 s，0 error）：
  **post-synth WNS +5.541 ns**；post-impl **WNS +1.954 ns / WHS +0.065 ns**（0 违例）；
  Slice LUT **13,483/53,200（25.34%；LUT as Logic 13,185 / LUT as Memory 298）**、FF 5,439（5.11%）、
  **BRAM 117.5/140（83.93%；RAMB36E1 117 + RAMB18E1 1）**、DSP 36（16.36%）。
  bit `prj/tessera_ps/tessera_ps_v20.bit`（4,045,674 B，SHA256 `AB4FFCBF6B166B12EBFE8713F39CC58E40EB53BDEF375EFC4263710B2A09D64A`）、
  xsa `prj/tessera_ps/tessera_ps_v20.xsa`（1,146,219 B，SHA256 `7C3EF2E3250530475BA3BD94454FD92631B9701E71A83C44621344FAC72433C3`）；
  报告 `results/exp/int8_v20_synth/`、`results/synth_ps/`。
- 构建坑（v20a）：三条 `32K×32` 同步读被 Vivado 推成 LUT（LUT 69,775/53,200 = 131%，BRAM 仅 21.5）→
  `place_design` DRC UTLZ-1；改「每数组独立读 + 寄存 mux」后 BRAM 落到 117.5；probe3 预先验证
  `RAMB36=96 RAMB18=0 LUT=32`（`results/probe3.log`）。
- 上板（`results/_v20_board_all.tcl`、`results/hw_v20_all.log`）：int8 golden **48/48 ×3 prompt**
  （`zzzzzzzz` → `"ed the so so so so so so so so so so the so so s"`；`First:\n\n` → 32×16 + `"and the so so so so so so so so "`；
  `ROMEO:` → `" the see the so so so so so so so so so so so so"`）；采样 T=1 两次逐位一致、T=2 与 `tb_sample` 一致。
- 拍数（`results/hw_v20_cycles.log`）：`zzzzzzzz`(8)+48 = **14,932,089**（298.64 ms），`ROMEO:`(6)+48 = **14,568,873**（291.38 ms）；
  v16 = 13,555,833 / 13,192,617 → **+10.1% / +10.4%**；平均 decode 285,904 拍/token（5.72 ms，**174.9 tok/s**；v16 194.4）；
  prefill(8) 仿真 1,494,585（+2.0%）。
- **v20 + 现有固件 ELF（COM11 串口，`xsdb.bat results\_program_v20.tcl`，`results/hw_v20_fw_uart.log`）**：空回车默认 prompt
  `"It was the best of times, it was"`（32 B，T=1）→ 48 token 388.019 ms；`[perf] TTFT=114.382ms TPOT=5.822ms decode=171.7 tok/s e2e=123.7 tok/s`；
  `[out]  and the stermortated the poor in the more the s`；`[tok]`/`[out]`/`>` 提示符与 LCD 文本路径正常。
- 完整账：`docs/90_experiment_report.md` §12；设计/探针 `docs/66_int8.md`。

## 10. v21（BPE 9-bit + int8-BPE 权重 + PL 去 token 化）构建与上板（12/16 08:44–09:05，生产）

- 构建：`bd.tcl -tclargs bitstream`（`results/bd_vivado_v21.log`，08:44:12→08:58:15 = 843 s，exit 0，0 error / 0 critical warning；
  `$readmem check PASSED` 含 `detok.mem`）：**post-synth WNS +6.123 ns**；post-impl **WNS +2.260 ns / WHS +0.065 ns**（TNS 0、THS 0、0 违例）；
  Slice LUT **13,095/53,200（24.61%；LUT as Logic 12,797 / LUT as Memory 298）**、FF 5,516（5.18%）、
  **BRAM 118.5/140（84.64%；RAMB36E1 118 + RAMB18E1 1）**、DSP 36（16.36%）。
  比 v20（117.5）多的 1 块 = 去 token 化 ROM（detok 512×64 = 1 块 RAMB36）；FFN 仍 320（3×32-bit ROM 每组 32,768 字已满）。
  bit `prj/tessera_ps/tessera_ps_v21.bit`（4,045,674 B，SHA256 `59498DAFEA5044D5709EC2174DA38BA094555320301B703A3C9F392838B5A519`）、
  xsa `prj/tessera_ps/tessera_ps_v21.xsa`（1,168,736 B，SHA256 `78948E228A86CC956EB2429AA1840B2255A7823AEF7BF35627DC752644965AE7`）；
  报告 `results/synth_ps/`、`results/exp/int8_v21_synth/`。
- 仿真（`results/exp/deploy_v21_sim.log`，08:38:36–08:43:46）：**10/10 tb ALL PASS**（tb_axil 113/113、tb_model E2E 8 步×512 logits 逐值、
  tb_gemm_row 144/144、tb_gemm_simple 16/16、tb_kv 2048/2048、tb_lcd_text 16/16、tb_norm 71/71、tb_sample 7/7、tb_softmax 16/16、tb_uart 5/5）。
- 上板（`results/_v21_board_all.tcl` → `results/hw_v21_all.log`；`results/_v21_verify_board.py` 自动比对）：
  **贪心 5/5 prompt × 48/48 token 全等于 golden/fw 预期**（`It was the best of times, it was`、`zzzzzzzz`、`First:\n\n`、`ROMEO:`、`tessera!`）；
  采样 T=1 两次逐位一致；T=1/T=2 前 8 token 分别 = `tb_sample` RUN 1 / RUN 3（`[108,95,207,68,187,92,149,66]` / `[135,27,2,39,119,201,226,79]`）；
  token 全在 0..511；`tessera!` 贪心首 token = EOS（JTAG 仍读满 48，固件早停）。
- 拍数（0x14 低 16 + 0x18 高 16 拼接；与 v20 同 prompt 长度对比）：`ROMEO:`(6)+48 = **14,568,873**、`zzzzzzzz`(8)+48 = **14,932,089**
  —— 与 v20 逐拍相同（9-bit 协议/去 token 化 **0 拍开销**）；`It was the best of times, it was`(12)+48 = 15,660,585；
  `tessera!`(5)+48 = 14,387,505。平均 decode ≈ 285.9k 拍（5.72 ms → 174.9 tok/s @50 MHz）。
- **v21 bit + v21 ELF（COM11 串口，`results/_program_v21.tcl` → `results/hw_v21_fw_uart.log`；`results/_v21_verify_fw_uart.py` ALL OK）**：
  空回车默认 prompt（12 token）→ `[enc] ids=[39,93,162,121,62,409,149,287,355,170,83,135]`、`[tok]` 48 行全对、`[perf] TTFT=43.839ms TPOT=5.731ms decode=174.4 tok/s e2e=153.2 tok/s (48 tok, 313.221ms)`、
  `[out] , the most most side of fave the mooccertained and side the mootty of so me.  It was a days `；
  `ROMEO:` → `[enc] ids=[48,45,43,35,45,27]`、`[out]  IIII         Marknion, I see the fave the fave the moother of so me.  It was `；
  `tessera!` → `[enc] ids=[80,388,96,61,3]`、`[eos] id=0 at token 1, generation stops`（早停）。
  LCD 文本路径同帧（tb_axil/LCD 文本对拍已过；COM11 `[out]` 文本与 golden 文本逐字节一致）。
- 完整账：`docs/90_experiment_report.md` §13；设计 `docs/66` §13、`docs/70` §18、`CONTRACT` §8。
- 回退：v20 = `tessera_ps_v20.bit` + `results/fw/_tess_main_v20_backup.c`（重编 ELF）+ `tools/tessera/trained_i8.npz`（v20 mem 未单独备份，用 v20 权重重跑 `run_all`）；v16 = `trained_v16.npz` + `results/mem_v16_backup/mem/`。

## 11. v22（gemm_row 流水化，吞吐 1.7–2.8×）构建与上板（12/16 09:29–09:45，生产）

- 改动：仅 `rtl/gemm_row.sv` 的 S_RUN 流水（删 S_RUN2/3/4，每 8-MAC 组 1 拍）；`tb_gemm_row`/`tb_gemm_simple` 期望公式同步；整数语义逐位不变。**无协议/权重/固件改动**（v21 ELF 继续用）。
- 仿真：`scripts/sim.ps1` → **10 tb ALL PASS**（`results/exp/deploy_v22_pipe_sim.log`；tb_gemm_row 144/144 cycles=3392、tb_gemm_simple 16/16 cycles=128、tb_model E2E 8 步×512 logits 逐值、tb_axil 113/113、tb_sample 金标过）。
- 构建（`results/bd_vivado_v22.log`，09:29 启动 → 09:42:08，exit 0，0 error）：**post-impl WNS +3.063 ns / WHS +0.073 ns**（TNS/THS 0，0 失败端点；19,490 端点）；LUT **13,228（24.86%）**、FF 5,519、BRAM **118.5/140**（118 RAMB36 + 1 RAMB18）、DSP 36。综合侧仅归档利用率（`results/exp/int8_v22_synth/utilization_synth.rpt`）；v22 的 post-synth 时序报告未单独出（v21 为 +6.123）。
- 产物：`prj/tessera_ps/tessera_ps_v22.bit`（4,045,674 B，SHA256 `9668D38A8987CD00F01F11113A82846EDC0F412856CCED6B71A0ADFA80527B34`）；`tessera_ps_v22.xsa`（SHA256 `BC9AD1D7025E4F3AC229A70621A49DBF2B003BB33EB634106D6C650522775CC5`）；报告归档 `results/exp/int8_v22_synth/`（routed timing + placed util + synth util）。
- 上板（`_program_v22.tcl` → `_v22_board_all.tcl` → `_v22_verify_board.py`；`results/hw_v22_all.log`）：**5/5 prompt 贪心 48/48** 对 v21 golden；采样 T=1 两次一致、T=1/T=2 前 8 与 `tb_sample` RUN1/RUN3 一致；`CYCLES` ×1.73–1.78（`ROMEO:`+48 8,402,217；`It was…`+48 8,795,817；v21 14,568,873 / 15,660,585）。
- 串口（COM11，`run_e1e2_v22.ps1`，`results/hw_measure_v22.{csv,log}`）：TTFT(12)=15.914 ms、TPOT(12)=3.404 ms、decode 293.7 tok/s、48-token e2e 175.925 ms（272.8 tok/s）；E1/E2 拟合与 v21 对比见 `docs/90` §14.4。**坑**：`_v22_board_all.tcl` 以 `rst -system` 开场且不 `dow`/`con`，跑完固件处于停止状态；测串口前先跑 `_program_v22.tcl`。
- 回退：v21 = `prj/tessera_ps/tessera_ps_v21.bit` + 同一 ELF（协议/权重/golden 不变）；v20 = `tessera_ps_v20.bit` + v20 固件 + `trained_i8.npz` 重导 mem；v16 = `trained_v16.npz` + `results/mem_v16_backup/`。


## 12. v23（gemm_row 双缓冲，decode 418 tok/s）构建与上板（12/16 11:48–12:10，生产）

- 改动：仅 `rtl/gemm_row.sv` 行缓冲乒乓双缓冲 + 单环 `t` 流水；`tb_gemm_row`/`tb_gemm_simple` 期望公式同步；`tb_axil` 仅调整 CYCLES 合理区间（下界 0.5M→0.35M）；整数语义/协议/权重/固件/golden 全不变（v21 ELF 继续用）。
- 仿真：`scripts/sim.ps1` → **10 tb ALL PASS**（`results/exp/deploy_v23_sim.log`；tb_gemm_row 144/144 cycles=2192、tb_gemm_simple 16/16 cycles=100、tb_model E2E 8 步×512 logits 逐值总拍 1,538,585、tb_axil 113/113（CYCLES=483,959）、tb_sample 金标过）。
- 构建（`results/bd_vivado_v23.log`，11:48:37→12:03:44，exit 0，0 error）：post-synth WNS **+5.819 ns**；post-impl **WNS +2.691 ns / WHS +0.058 ns**（TNS/THS 0，0 失败端点；21,010 端点）；LUT **14,197（26.69%）**、FF 5,601、BRAM **116.5/140（83.21%；116 RAMB36 + 1 RAMB18）**、DSP 36；耗时 15m07s（synth 6m38s + place 1m13s + route 1m38s + bitstream 0m35s）。报告归档 `results/exp/int8_v23_synth/`、`results/synth_ps/`。
- 产物：`prj/tessera_ps/tessera_ps_v23.bit`（4,045,674 B，SHA256 `A3B3BEAEC25665F7D60BA2B0363213A0122EFE0317CB293D49C69B03937AAC76`）；`tessera_ps_v23.xsa`（1,183,557 B，SHA256 `D6BEF3204270B5C109B92DBB6EE1E233736A57848B0E438D324AE22D00C4186D`）；v22/v21/... 保留。
- 上板（`_program_v23.tcl` → `_v23_board_all.tcl` → `_v23_verify_board.py`；`results/hw_v23_all.log`）：**5/5 prompt 贪心 48/48** 逐 token 对 v21 golden；采样 T=1 连跑 3 次一致、T=1/T=2 前 8 = `tb_sample` RUN1/RUN3；`CYCLES`：`tessera!`+48 **5,944,809**、`First:\n\n`/`ROMEO:`+48 **6,009,825**、`zzzzzzzz`+48 **6,140,337**、`It was…`+48 **6,403,425**（v22 ×1.37–1.40；v21 ×2.42–2.45）。
- 串口（COM11，`run_e1e2_v23.ps1`，`results/hw_measure_v23.{csv,log}`，两遍逐位一致）：TTFT(12)=**14.291 ms**、TPOT(12)=**2.420 ms**、decode 413.0 tok/s、48-token e2e **128.077 ms（374.7 tok/s）**；NP32 TPOT 2.487 ms（402.0 tok/s）；拟合（NP≥3）TTFT ≈ 0.4 ms + 1.18 ms×NP、TPOT ≈ 2.38 ms + 3.5 µs×NP；NP≤2 的 TTFT 被固件 ~3.47 ms 固定开销封底。E1/E2 与 v22 对比见 `docs/90` §15.4。
- 坑：`_v23_board_all.tcl` 同 v22（`rst -system` + 只 `fpga`/`ps7_init`，不 `dow`/`con`）→ 跑完固件停；测串口前先跑 `_program_v23.tcl`。另：`sample1_again` 那次丢 4 token 是 JTAG 读循环瞬态（同配置重测 3/3 一致，`results/exp/v23_sample_retest.log`），非 RTL 问题。
- 回退：v22 = `prj/tessera_ps/tessera_ps_v22.bit` + 同一 ELF；v21 = `tessera_ps_v21.bit` + 同一 ELF。

---

## 13. v24 构建 / 时序 / 资源 / 上板（12/16 12:18–12:52，E5 行并行 4 行/拍，生产）

- 改动：`rtl/gemm_row.sv` 改 4 行并行（quad = n..n+3；4 组 8 路乘积+加法树+int32 累加；4×2 组行缓冲 128×64 bit 分布式 RAM；单拍 4 字节写回 `wrdata` 64-bit + `wrsel` 半字节）、`rtl/sched.sv` 写口 mux；`tess_pkg`/协议/权重/mem/golden/固件均不变。tb：`tb_gemm_row`/`tb_gemm_simple` 写模型改 64-bit，`tb_axil` 拍数上界放宽。
- 仿真（`results/exp/deploy_v24_sim_final.log`，**10/10 ALL PASS**）：tb_axil 113/113；tb_gemm_row 144/144 **cycles=1412**（v23 2192）；tb_gemm_simple 16/16 **cycles=44**（v23 100）；tb_kv 2048/2048；tb_lcd_text 16/16；tb_model E2E 8 步 × 512 logits 逐值相等（总拍 **1,094,009**，v23 1,549,790）；tb_norm 71/71 cycles=336；tb_sample 贪心金标 PASS；tb_softmax 16/16 cycles=272；tb_uart 5/5。
- 构建（`results/bd_vivado_v24.log`，12:32:57→12:54:21，exit 0，0 error；删 `prj/tessera_ps` 干净重建）：post-synth WNS **+6.236 ns**；post-impl **WNS +2.406 ns / WHS +0.069 ns**（TNS/THS 0，0 失败端点）；LUT **16,770（31.52%；logic 15,576 + mem 1,194）**、FF 6,247、BRAM **116.5/140（83.21%；116 RAMB36 + 1 RAMB18）**、DSP 42。报告归档 `results/exp/int8_v24_synth/`、`results/synth_ps/`。
- 产物：`results/bit_v24/tessera_ps_v24.bit`（4,045,674 B，SHA256 `B997415E…AF5790AE`）、`results/bit_v24/tessera_ps_v24.xsa`（SHA256 `C1BE1098…572D0D70`）。**⚠️** 12:32:56 重建时把 `prj/tessera_ps/tessera_ps_v16…v23.{bit,xsa}` 一并删了（gitignore 无备份）；v24 起归档 `results/bit_vN/`；v23 可由 `106a9cc` 重建。
- 上板（`_program_v24.tcl` → `_v24_board_all.tcl` → `_v24_verify_board.py`；`results/hw_v24_all.log`）：**5/5 prompt 贪心 48/48** 逐 token 对 v21 golden；采样 T=1 连跑 3 次一致、T=1/T=2 前 8 = `tb_sample` RUN1/RUN3；`CYCLES`：`tessera!`+48 **5,780,049**、`First:\n\n`/`ROMEO:`+48 **5,795,889**、`zzzzzzzz`+48 **5,844,753**、`It was…`+48 **5,958,849**（v23 ×1.03–1.07；v21 ×2.49–2.71）。
- 串口（COM11，`run_e1e2_v24.ps1`，`results/hw_measure_v24.{csv,log}`，两遍逐位一致）：TTFT(12)=**5.400 ms**、TPOT(12)=**2.420 ms**、decode 413.0 tok/s、48-token e2e **119.186 ms（402.7 tok/s）**；NP32 TTFT **14.482 ms**、TPOT 2.487 ms（402.0 tok/s）；拟合（NP≥8）TTFT ≈ 3.47 ms 地板 + 0.454 ms×NP、TPOT ≈ 2.35 ms + 3.6 µs×NP；NP≤6 的 3.47 ms 是固件 `[4] start` 串口打印地板（`sw/tess_main.c:477-486`）。v23 对比：TTFT(12) 14.291、TTFT(32) 38.273 → **2.65× / 2.64×**；TPOT 2.376–2.487 不变。
- 坑：`_v24_board_all.tcl` 初版每轮读 STATUS，JTAG 读循环 stalling 会丢固件 16 深 TOKEN FIFO（`First:\n\n` 少 [162,121]）→ 改 `run_once`/`run_prompt` 只读 TOKEN + 最多 5 次重试至 48 个；紧读复测 48/48 全对 → **传输伪影非 RTL**。
- 回退：v21–v24 权重/协议/固件/golden 全同 → 回退只换 bit（旧 bit 已误删，v23 可重建）；v20 = `trained_i8.npz` 重导 + `_tess_main_v20_backup.c` 重编 ELF；v16 = `trained_v16.npz` + `results/mem_v16_backup/mem/`。

## 14. v25（LM Head 2 拍/切片流水）构建（12/16 13:38–13:57，生产候选；上板待板卡重连）

- 构建（`results/bd_vivado_v25.log`，13:38→13:57:42，exit 0、0 error；增量构建，保留 v23 重建的 impl）：post-synth WNS **+5.057 ns**；post-impl **WNS +1.822 ns / WHS +0.049 ns**（TNS/THS 0、0 失败端点；50 MHz 满足）；LUT **17,209（32.35%；logic 16,015 + mem 1,194）**、F7 996、FF **6,238**、BRAM **116.5/140（83.21%；116 RAMB36 + 1 RAMB18）**、DSP **42**。报告归档 `results/exp/int8_v25_synth/`。
- 产物：`results/bit_v25/tessera_ps_v25.bit`（4,045,674 B，SHA256 `89C74C33…19893F`）、`results/bit_v25/tessera_ps_v25.xsa`（1,266,301 B，SHA256 `822ED9F1…2E96113`）；副本 `prj/tessera_ps/tessera_ps_v25.{bit,xsa}`。
- 仿真：`results/exp/deploy_v25_sim.log` **10/10 ALL PASS**；tb_model E2E 8 步 × 512 logits **逐值相等**，总拍 **1,028,481**（v24 1,094,009，−6.0%）；tb_axil 113/113；tb_gemm_row 144/144 cycles=1412；tb_sample PASS。
- 周期（`results/exp/cycles_summary_v25.txt`）：prefill(12) **261,786 拍**（v24 269,977，−3.0%）；decode **109,529 拍/token**（v24 117,720，**−6.9%**；与设计预测 −8,191 一致）。
- **上板（12/17 22:07–22:10，COM11 + JTAG）**：`_program_v28.tcl` 两次（BIT/ELF/RUN OK）→ `_v28_board_all.tcl` → `_v28_verify_board.py`：**5/5 贪心 48 token 全部 48/48**（`ItWas`/`zzzzzzzz`/`First:\n\n`/`ROMEO:`/`tessera!`）、T1 两次逐位一致、T1/T2 前 8 = tb RUN1/RUN3（`results/hw_v28_all.log`、`results/exp/_v28_board*.json`）。
- **E1/E2（COM11 安静固件 `TESS_TOK_LOG=0`，`run_e1e2_v28.ps1 -Port COM11`，20 次全部确定）**：TTFT **1.12/1.239/1.361/2.392/3.143/4.686/4.295/8.351/13.194 ms**（NP 1/2/3/6/8/12/11/21/32）；TPOT **1.198/1.202/1.205/1.215/1.222/1.235/1.232/1.265/1.301 ms**；e2e(ItWas, 48 tok) **57.5 ms（835 tok/s, NP1）→ 74.4 ms（645 tok/s, NP32）**；`results/hw_measure_v28.{csv,log}` 已并入 `results/hw_measure.csv`（+21 行，含 E0 行）。TTFT(12) 4.69 ms（v27 9.68 ms，−51.6%；与仿真 234,292 拍 = 4.69 ms 吻合）；TPOT(NP1) 1.198 ms（v27 2.196 ms，−45.4%）；e2e(ItWas) 57.5 ms（v27 107 ms，−46%）。
- 重连后验收：`_program_v25.tcl` → `_v25_board_all.tcl` → `_v25_verify_board.py` → `_program_v25.tcl` → `run_e1e2_v25.ps1 -Port COM11`；预期 TTFT(12) ≈ 5.24 ms、TPOT(12) ≈ 2.19 ms、e2e(NP=12) ≈ 109.7 ms / 437 tok/s。

## 15. v26（softmax_row 三遍流水）构建 + 上板验收（12/16 14:14–15:35；生产）

- 仿真（`results/exp/deploy_v26_sim.log`）：**10/10 ALL PASS**；tb_model E2E 8 步 × 512 logits 逐值相等，总拍 **1,001,121**（v25 1,028,481）；tb_softmax 16/16 **cycles=200**（v25 272）；tb_axil 113/113；tb_gemm_row 144/144 cycles=1412；tb_sample PASS。
- 周期（`results/exp/cycles_summary_v26.txt`）：prefill(12) **244,506 拍**（v25 261,786，−6.6%）、decode **108,089 拍/token**（v25 109,529，−1.3%）；attn prefill 41,008（softmax 16,560）、decode 5,093（softmax 1,392）。
- 构建（`results/bd_vivado_v26.log`，exit 0）：post-synth WNS **+6.185**；impl **WNS +2.719 / WHS +0.052**（TNS/THS 0、0 失败端点）；LUT **16810（31.60%）**、FF 6262、BRAM **116.5/140（83.21%）**、DSP 42。报告副本 `results/exp/int8_v26_synth/`。
- 产物：`results/bit_v26/tessera_ps_v26.bit`（4045674 B，SHA256 `FB0C296DE6BC79700684FA3878F80D71D26923586C368A33CBEC2C60E0E14BE3`）、`results/bit_v26/tessera_ps_v26.xsa`（1249112 B，SHA256 `0DAEB0A36328B2CA36C6665FFAD3094742A25A654C4BE0C25236A4FD4A2ECDAA`）；副本 `prj/tessera_ps/tessera_ps_v26.{bit,xsa}`。
- **上板 ✅**（12/16 15:17 板卡重连）：`_program_v26.tcl` → `_v26_board_all.tcl` → `_v26_verify_board.py` **ALL OK**（5/5 贪心 48/48、采样 T1 两次一致、T1/T2=tb RUN1/RUN3）；`[5]` 拍数 5,312,001–6,062,097（v24 的 −8.0~8.1%）；COM11 安静固件 E1/E2（`results/hw_measure_v26.*`）：**TTFT(12) 4.890 ms、TPOT 2.191–2.294 ms、48-token e2e 105.1–121.2 ms（456.6–395.8 tok/s）**；e2e ≈ `[5] cycles`/50 MHz。
- **打印瓶颈 + 固件安静模式**（`docs/90` §18.4）：旧固件逐 token 打印 `[tok]`（≈2.3–2.6 ms/token）在 v26 下成为墙钟瓶颈（TTFT 地板 3.47 ms、e2e 111–128 ms）；改为 `TESS_TOK_LOG 0` + `[4] start` 打印移到 `t_start` 前 → 新 ELF 286,232 B `ACC60341…AB17`（`results/fw/v26_quiet_report.md`、`results/fw/build_v26_quiet.log`）。`results/hw_measure.csv` 已并入 v26 行（total 65）。

## 16. v27（精确 RMSNorm + 重训 BPE-int8）构建 + 上板验收（12/17 00:29–00:55；生产）

- 仿真（`results/exp/deploy_v27_sim.log`）：**10/10 ALL PASS**；tb_model E2E 8 步 × 512 logits 逐值相等，总拍 **1,002,549**（v26 1,001,121 → +1,428 = +833 prefill(12) + 7×85 decode）；tb_norm **84/84** cycles=387（含 13 个 T 边界）；tb_axil **118/118**（DBG slot48 改为 `{10'd0,T[21:0]}`）；tb_sample golden `[61,98,121,73,109,163,108,79]`。
- 构建（`results/bd_vivado_v27.log`，00:30:35–00:45:04，exit 0）：post-synth WNS **+5.987**；impl **WNS +2.381 / WHS +0.058**（TNS/THS 0、0 失败端点）；LUT **16,266（30.58%；logic 15,072 + mem 1,194）**、F7 977、FF **6,286**、BRAM **116.5/140**（116 RAMB36 + 1 RAMB18）、DSP **66**。
- 产物：`results/bit_v27/tessera_ps_v27.bit`（4,045,674 B，SHA256 `BBB5FF7C9061F4319F66D95D60DB6644913E4729BFDD8BA30D8AB6D48D27EFC9`）、`tessera_ps_v27.xsa`（1,250,808 B，`4F29EDA4…80FE31`）；报告 `results/exp/int8_v27_synth/`。
- **上板 ✅**（12/17 00:46–00:50）：`_program_v27.tcl` → `_v27_board_all.tcl` → `_v27_verify_board.py` **ALL OK**（5/5 贪心 48/48；T1 两次逐位一致；T1/T2 = `tb_sample` RUN1/RUN3；T1/T2 ≠ greedy；tokens 0..511）。
- 拍数：`tessera!`(5)+48 = **5,316,353**（v26 5,312,001，**+0.082%**）、`First:\n\n`/`ROMEO:`(6) = 5,330,821、`zzzzzzzz`(8) = 5,376,941、`ItWas`(12) = 5,485,549；采样 T1 5,437,799（×2 同）、T2 5,439,369。
- E1/E2（COM11 安静固件，`results/hw_measure_v27.{csv,log}`）：TTFT(12) **4.907 ms**、TTFT(32) **13.440 ms**、TPOT **2.193–2.296 ms**、e2e 456.2 tok/s（NP1）→ 395.4 tok/s（NP32）；相对 v26 prefill +0.3%、decode +0.09%（与 +85 拍/token 一致）。
- 精度：old **17.113% / 2.6793 bpb**、new **20.143% / 2.5695 bpb**（v21 部署 14.347/2.8165、16.233/2.7364 → −0.137/−0.167 bpb）；详见 `docs/90` §21–§22。
- **v26 起 debug slot 48/49 语义**：48 = `{10'd0,T[21:0]}`、49 = `ss[20:0]`（旧为 `ksh`）。

## 17. v28（64-bit 权重口）仿真 + 构建 + 周期 + 上板（12/17 12:14–22:10）

- 改动：ROM 改 **6×16,384×32 数组同址读 + 2 位组 mux 拼 64-bit 字**（96 RAMB36 不变；`probe4`）；`tess_axil`/`tess_top` 读口、`sched` 基址 `A_*/8` + `c_waddr/gemm_waddr/wb_*` 16-bit + emb 16 字/token + LM Head 18 拍/行、`gemm_row` 1 字/拍载入（`wdata[63:0]`，公式 `4E+(nq−1)·max(4E,nt(E+4))+nt(E+4)`，nt=1 → `4E·nq+E+4`）。权重/语义/golden 不变。
- 仿真（`results/exp/deploy_v28_sim.log`，**10/10 ALL PASS**）：tb_axil 118/118；tb_gemm_row 144/144 **cycles=772**（v27 1412）；tb_gemm_simple 16/16 **cycles=32**（v27 44）；tb_kv 2048/2048；tb_lcd_text 16/16；tb_model E2E 8 步 × 512 logits 逐值相等（**cycle=643,427**，v27 1,002,549 → **−35.8%**；step0 234,292）；tb_norm 84/84 cycles=387；tb_sample 贪心 `[61,98,121,73,109,163,108,79]`、T1 `[65,15,0,39,93,83,222,121]`、T2 `[109,62,174,104,207,73,167,105]`（与 v27 逐位相同）；tb_softmax 16/16 200；tb_uart 5/5。
- 周期（`results/exp/cycles_summary_v28.txt`）：prefill(12) **234,292**（v27 244,506 → −4.2%）；decode **58,449 拍/token**（v27 108,089 → **1.85×**）；GEMM+LM=50,226 ≈ 64-bit 权重流下限 49,216 的 98%；总拍 = 下限的 84%。
- 构建（`results/bd_vivado_v28.log`，12:43:35–13:02，7.4 min，exit 0）：post-synth WNS **+6.117 ns**；impl **WNS +3.039 / WHS +0.048**（TNS/THS 0、0 失败端点）；LUT **16630**（15772 + 858）、FF **6210**、BRAM **116.5/140**（116+1）、DSP **66**。报告 `results/exp/int8_v28_synth/`。
- 产物：`results/bit_v28/tessera_ps_v28.bit`（4,045,674 B，SHA256 `EF75A5F36D36B794E5CB7BE3B04CBC5556D3DDC237C05F81211BC617C536A3FA`）、`tessera_ps_v28.xsa`（1272666 B，`F940B6442948E317428E5BF5CDD4CD9AB8BD5BFD95ABFD2235933479D351E173`）；副本 `prj/tessera_ps/`。
- **上板：未做**（12:45–12:57 本机无 COM/CH340/FTDI、`xsdb no targets`）。重连后：`_program_v28.tcl` → `_v28_board_all.tcl` → `_v28_verify_board.py` → `_program_v28.tcl` → `run_e1e2_v28.ps1 -Port COM11`；预期 TTFT(12) ≈ 2.9 ms、TPOT ≈ 1.18 ms、e2e(ItWas) ≈ 58 ms（~850 tok/s）。

## 18. v29（8 行并行 GEMM）仿真 + 构建 + 周期 + 上板（12/18 19:27–20:12）
- 改动：`rtl/gemm_row.sv` quad→oct（8 行/次；`wb0..wb7`、`acc[0:7]`、`prd[0:7][0:7]`、`mul_b/shn_b[0:15]`、`rb_idx={n[3],t[5:0]-2}`、S_WR 整字 8 字节）；`tb/tb_gemm_row.sv`+`tb_gemm_simple.sv` 拍数公式/期望（nq=ceil(nr/8)；nt==1: 8E·nq+(E+4)；一般 8E+(nq−1)·max(8E,nt·(E+4))+nt·(E+4)）；权重/语义/golden 不变。
- 仿真（`results/exp/v29_sim.log`，**10/10 ALL PASS**）：tb_axil 118/118；tb_gemm_row 144/144 **772**；tb_gemm_simple 16/16 **28**；tb_kv 2048/2048；tb_lcd_text 16/16；tb_model E2E 8 步总拍 **523,789**（v28 643,427）；tb_norm 84/84 387；tb_sample PASS；tb_softmax 16/16 200；tb_uart 5/5。
- 周期（`results/exp/cycles_summary_v29.txt`）：prefill(12) **161,396**（v28 234,292，−31.1%）；decode **58,449 拍/token**（不变）；prefill/token 19,524→13,450（ratio 0.33→0.23）；GEMM 合计 150,614→75,718。
- 构建（`results/bd_vivado_v29.log`，19:46:50–20:05:53，19.1 min，exit 0）：impl **WNS +2.852 / WHS +0.080**（0 违例）；LUT **20,931**（39.34%）、FF **6,983**、BRAM **116.5/140**、DSP **74**。
- 产物：`results/bit_v29/tessera_ps_v29.bit`（4,045,674 B，SHA256 `C052ACF8A8A8AED1FEAE64E24A61E1EFEC2896BBD58EF993CA757FBF86161F1B`）、`tessera_ps_v29.xsa`。
- 上板（12/18 20:08–20:10，COM11+JTAG）：`_program_v29.tcl` → `_v29_board_all.tcl` → `_v29_verify_board.py`（`results/exp/hw_v29_verify.log`）：**5/5 贪心 48/48**、T1 两次逐位一致、T1/T2=tb RUN1/RUN3；`results/hw_v29_all.log`；E1/E2：`run_e1e2_v29.ps1 -Port COM11` → `results/hw_measure_v29.{csv,log}`（并入 `hw_measure.csv`）：TTFT 1.12/1.12/1.239/1.361/1.748/2.181/3.228/2.961/5.776/9.254 ms、TPOT 1.198–1.301 不变。

## 19. v30（L4F104 深窄形）仿真 + 构建 + 周期 + 上板（12/18 22:16–23:48）

- 形状/改法：L=4、FFN=104（390,144 B；`w.mem` 389,120 + 4,096 零；表 3,136 行；gram 128 行；KV 4 层、amem 8,000 字）；`tess_pkg`/`sched`/`gemm_row`/`tess_top` 泛化（layer 2-bit、KV 按层 +512 字/层、γ 8 行、trow 4 层、gaddr 7-bit、TROWS=3,136）；工具链 `TESS_LAYERS/TESS_FFN`；权重/golden 换 L4F104（`docs/90` §29；`docs/66` §17、`docs/70` §21）。
- 仿真（`results/exp/v30_sim.log`，**10/10 ALL PASS**）：tb_axil 114/114（CYCLES=168,547）；tb_gemm_row 840/840 **1715**；tb_gemm_simple 16/16 **28**；tb_kv **4096/4096**；tb_lcd_text 16/16；tb_model E2E 8 步总拍 **656,455**（v29 523,789，+25.3%）；tb_norm 84/84 387；tb_sample PASS；tb_softmax 16/16 200；tb_uart 5/5；L2F320 回归（`-d TESS_L2F320`）全绿。
- 拍数：prefill(12) **210,664**（v29 161,396，+30.5%）；decode **~63,685 拍/词**（v29 58,449，+9.0%；每步 62,684→64,700）。
- 构建（`results/bd_vivado_v30.log`，23:28–23:44:56，~17 min，exit 0）：post-synth WNS +6.339；impl **WNS +2.464 / WHS +0.024**（0 违例）；LUT **21,038**、FF **7,006**、BRAM **116.5/140**、DSP **74**。
- 产物：`results/bit_v30/tessera_ps_v30.bit`（4,045,674 B，SHA256 `ADC2D2608E4A07CF646994093407F68E022B8D73EDEF0C39A4CFF19D8453CA2B`）、`tessera_ps_v30.xsa`（1,399,741 B）；副本 `prj/tessera_ps/`。
- 上板（23:46–23:48，COM11+JTAG）：`_program_v30.tcl` → `_v30_board_all.tcl` → `_v30_verify_board.py`（`results/exp/hw_v30_verify.log`）：**5/5 贪心 48/48**、T1 两次逐位一致、T1/T2=tb RUN1/RUN3；`results/hw_v30_all.log`；E1/E2：`run_e1e2_v30.ps1 -Port COM11` → `results/hw_measure_v30.{csv,log}`（并入 `hw_measure.csv`，总 149 行）：TTFT 1.175/1.175/1.359/1.549/2.158/2.787/4.213/3.847/7.805/12.924 ms、TPOT 1.333–1.539 ms、e2e(ItWas,48) 70.321 ms（682.5 tok/s）。
- 精度（`eval_bpe_i8` CI）：old **2.64957** [2.6307,2.6676] / 18.078%、new **2.52177** [2.5162,2.5273] / 21.403% → 对 v27 **−0.02969 / −0.04774 bpb**、+0.98 / +1.26 pt（CI 不重叠）→ **v30 为生产**。

---

## 20. v31（L4F104 + attn/SwiGLU 流水）仿真 + 周期 + 构建 + 上板（12/19 10:21–10:37）

- 改法（只改 `rtl/sched.sv`，v30 权重/语义/golden 不变；证据 `_p2_pipe_*` 在 `results/exp/`）：**PT 行重写 50→18 拍/行**（`S_A_PT0` 17 拍循环，fill/first-addr 在 `S_A_PT`）、**score 5→2 拍/key**（K3/K4 偶/奇词到达 + 2 拍读延迟，K0 末 key 写回）、**AV 5→2 拍/key**（`V0` 每拍地址，每 8 key 插 P 读，`tag_d1/d2` 对齐）、**SwiGLU 21→13 拍/字**（`U4` 8 拍循环 1 字节/拍）。状态号复用（K0=34/K3=37/K4=27/PT0=39/V0=49/U4=24），无新增/改名 → `summarize_cycles.py` 不改。
- 仿真（`results/exp/v31_sim.log`，**10/10 ALL PASS**）：tb_axil 114/114（CYCLES=**153,091**；v30 168,547）；tb_gemm_row 840/840 1715；tb_gemm_simple 16/16 28；tb_kv 4096/4096；tb_lcd_text 16/16；tb_model E2E 8 步 × 512 logits 逐值相等 **591,724**（v30 656,460）；tb_norm 84/84 387；tb_sample PASS（greedy==golden；530,831/540,851/540,851/541,397；v30 575,919/585,939/585,939/586,495）；tb_softmax 16/16 200；tb_uart 5/5。
- 拍数（`results/exp/v31_cycles_summary.log`）：prefill(12) **178,152**（v30 210,664，−15.43%；per-token 14,846）；decode **59,082 拍/词**（v30 63,685，−7.23%；每步 58,684→59,484）；attn 82,016→54,496、SwiGLU 13,108→8,116。
- 构建（`results/bd_vivado_v31.log`，10:21–10:37，~16 min，exit 0）：post-synth WNS +6.409；impl **WNS +2.944 / WHS +0.045**（0 违例）；LUT **21163**、FF **7003**、BRAM **116.5**、DSP **74**。
- 产物：`results/bit_v31/tessera_ps_v31.bit`（4045674 B，SHA256 `CE88C1324E3352BDAA02740CBAB8A29D157680D2AF4FC6D663E82E3E20DA87E8`）、`tessera_ps_v31.xsa`（1393993 B）；副本 `prj/tessera_ps/`。
- 上板（17:02–17:08，COM11+JTAG）：`_program_v31.tcl` → `_v31_board_all.tcl` → `_v31_verify_board.py`（`results/exp/hw_v31_verify.log`）：**5/5 贪心 48/48**、T1 两次逐位一致、T1/T2=tb RUN1/RUN3；`results/hw_v31_all.log`；E1/E2：`run_e1e2_v31.ps1 -Port COM11` → `results/hw_measure_v31.{csv,log}`（并入 `hw_measure.csv`，总 170 行）：TTFT 1.143–9.914 ms（NP 1→32）、TPOT 1.205–1.287 ms/tok、e2e(ItWas,48) 61.583 ms / 779.4 tok/s；与 v30 对比：TTFT 1.175–12.924→1.143–9.914 ms；TPOT 1.333–1.539→1.205–1.287 ms；e2e(ItWas,48) 70.321→61.583 ms（682.5→779.4 tok/s）。
- 精度：不变（v30：old 2.64957 / new 2.52177 bpb）；**v31 为生产**。
- 实验 L3F176（§30.2，未部署）：old 2.64232 / new 2.52864 bpb；new acc 21.05% vs 21.40% → 不优于 v30，关闭。

## 21. v32（softmax_row 流水 + FIFO 反压）仿真 + 周期 + 构建 + 上板（12/21 20:24–21:20）

- 全量仿真 `scripts/sim.ps1` → **ALL PASS**（10 tb；`results/exp/v32_sim.log`）：tb_axil **117/117**（新增 TOKCNT/TOKDROP/FIFOCNT 检查；CYCLES=143,299）、tb_gemm_row 840/840 1715、tb_gemm_simple 16/16 28、tb_kv 4096/4096、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等 **cycle=568,103**（v31 591,724；STEP0 158,568 = prefill(12)）、tb_norm 84/84 387、tb_sample PASS、tb_softmax PASS（phase1 prenorm=0 16/16 cycles=86；phase2 prenorm=1 48/48 cycles=48）、tb_uart 5/5。
- 周期（`results/exp/_run_cycles_v32.log`、`results/exp/cycles_summary_v32.txt`）：**prefill(12) 158,568 拍**（v31 178,152，−11.0%；per-token 13,214）；**decode 58,506 拍/词**（v31 59,082，−0.97%；总 409,540 / 7 步：58,108/58,236/58,364/58,492/58,652/58,780/58,908）；tb_cycles 总拍 568,103。
  分解（v32）：prefill = GEMM 79,932（50.4%）+ attn 34,912（22.0%）+ norm 12,522（7.9%）+ LM 8,756（5.5%）+ SwiGLU 8,116（5.1%）+ residual 6,152 + copy 4,665 + rope 2,884 + emb 409 + misc 220；decode = GEMM 41,024（70.1%）+ LM 8,756（15.0%）+ attn 5,422（9.3%）+ norm 1,170 + swiglu 680 + residual 520 + copy 441 + rope 244 + emb 35 + misc 214。
- 构建（`results/bd_vivado_v32.log`，20:52–21:12，约 20 min，exit 0）：post-synth WNS +5.862；impl **WNS +2.643 / WHS +0.064**（TNS/THS 0，0 违例）；LUT **24,737**（46.50%）、FF **10,019**（9.42%）、BRAM **116.5/140**（83.21%）、DSP **74**（33.64%）。
- 产物：`results/bit_v32/tessera_ps_v32.bit`（4045674 B，SHA256 `5738AE6B345588C0270BC7F9DF376A891A4C6651578F28D896234E3B6D010A82`）、`tessera_ps_v32.xsa`（1460051 B，SHA256 `E9AE04A7…0F060214D`）。
- 上板（21:15–21:17，COM11+JTAG，`run_v32_board.ps1`）：`_program_v32.tcl` → `_v32_board_all.tcl`（无 RETRY）→ `_v32_verify_board.py`（`results/exp/hw_v32_verify.log`）：**5/5 贪心 48/48**（FirstNL/ROMEO/zzzzzzzz/ItWas/tessera 全 48/48）、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3、T1/T2 ≠ 贪心、tokens 0..511。板上 cycles：tessera 2,910,281 / FirstNL 2,922,635 / ROMEO 2,922,635 / ItWas 3,032,423 / zzz 3,331,666。
- E1/E2（`results/hw_measure_v32.{csv,log}`，并入 `hw_measure.csv` +21 → 191 行）：TTFT **1.131/1.131/1.244/1.359/1.720/2.166/3.172/2.916/5.588/8.831 ms**（NP 1/1/2/3/6/8/12/11/21/32）；TPOT **1.193–1.275 ms/tok**；e2e(ItWas,48) **60.650 ms / 791.4 tok/s**、e2e(NP1) 57.245 ms / 838.5 tok/s、e2e(NP32) 68.791 ms / 697.7 tok/s。
- 精度：不变（v30/v31：old 2.64957 / new 2.52177 bpb）；**v32 为生产**。

## 22. v33（P3 提频 54.545456 MHz）仿真 + 上板（12/21 21:26–21:59）
- 仿真：`pwsh -File scripts/sim.ps1` → **ALL PASS**（10/10，RTL 逻辑同 v32；`results/exp/v33_sim.log`）；golden `golden_v33_board.json` 与 v32 逐位一致。
- 构建：`scripts/bd.tcl` 请求 55 MHz → PS7 实际 **54.545456 MHz**；impl **WNS +1.256 / WHS +0.067**（0 违例）；LUT 24,739、FF 10,019、BRAM 116.5、DSP 74；bit `results/bit_v33/tessera_ps_v33.bit`（SHA256 `AA7B0860…2DDAEF`）。
- 上板：`_program_v33.tcl`（source `ps7_init_v33.tcl`）→ `_v33_board_all.tcl` → `_v33_verify_board.py`：**5/5 贪心 48/48**、T1 两次一致、T1/T2 = tb RUN1/RUN3；E1/E2：TTFT **1.037–8.095 ms**、TPOT **1.094–1.169 ms/tok**、e2e(ItWas,48) **55.596 ms / 863.3 tok/s**（详见 `docs/90` §32）。

## 23. v34（q15 重量化 + 128-token 自然窗标定）仿真 + 构建（12/22 15:00–21:28；**上板已验 12/26 19:10–19:13**）
- 训练/评测：clong 30k 负（old 2.65797 / new 2.53350）；**q15clong 30k**：old **2.58984** [2.5717,2.6075] acc 20.546%、new **2.46594** [2.4604,2.4716] acc 23.526% → 对 v33（2.64957/2.52177）**−0.0597 / −0.0558 bpb、+2.47 / +2.12 pt**，CI 不重叠；固定温度审计亦胜（`docs/90` §34.3）。
- 工具链/默认：`TESS_Q15=1`（15-bit MUL）、`TESS_CALIB_LONG=1`（`calib_long_128.npy`）设成 `run_all.py` 默认；裸 `run_all.py` exit 0（`results/exp/_default_runall_v34.log`，11/11 PASS）；`trained.npz`/`trained_distill.npz` = q15clong ckpt。
- 仿真：`pwsh -File scripts/sim.ps1` → **ALL PASS**（10/10，`results/exp/v34_sim.log`）；golden `golden_v34_board.json`；tb_axil 117/117、tb_model 8 步 568,103 拍（不变）；tb_sample golden 换 v34。
- 构建（`scripts/bd_v34.tcl` 隔离工程 `tessera_ps_v34`，因 `prj/tessera_ps` 被 Vivado GUI 占用）：post-synth **+3.307**；impl **WNS +0.831 / WHS +0.053**（0 违例）；LUT 26,047（48.96%）、FF 10,164、BRAM 116.5、DSP 74；bit `results/bit_v34/tessera_ps_v34.bit`（SHA256 `73D31193…3035`，4,045,674 B）。
- 上板（**已验 12/26 19:10–19:13**）：`run_v34_board.ps1` exit 0 → **5/5 贪心 48/48**（无 RETRY）、sample T1 first8 `[75,98,248,121,73,109,71,94]`、T2 `[144,76,215,94,169,72,176,85]`、T1==tb RUN1、T2==tb RUN3、T1/T2≠贪心、tokens 0..511；E1/E2 20 次全确定：TTFT 1.037–8.095 ms、TPOT 1.094–1.169 ms/tok、e2e NP1 52.474 ms（914.7 tok/s）/ ItWas 55.596 ms（863.3）/ NP32 63.059 ms（761.1）；`hw_measure.csv` +21 → 233 行；证据 `results/hw_v34_all.log`、`results/exp/hw_v34_verify.log`、`results/hw_measure_v34.csv`。

## 24. v35（v34 权重 + EMA 0.997 影子权重）仿真 + 构建（12/26 19:27–19:54；**上板已验 12/26 20:00–20:02**）
- 权重/工具链：`trained_bpe_i8_v35ema_997.npz` → `trained.npz`/`trained_distill.npz`（sha256 `22D9BE45…`）；裸 `run_all.py`（TESS_Q15=1、TESS_CALIB_LONG=1）exit 0（`results/exp/deploy_v35_run_all.log`，15.01 s、11/11 PASS）；golden `golden_v35_board.json`；tb_sample/tb_axil 已填（`_fill_v35_tb_golden.py`）。
- 仿真：`pwsh -File scripts/sim.ps1` → **ALL PASS**（10/10，`results/exp/v35_sim.log`）；tb_axil 117/117、tb_model 8 步 E2E PASS、tb_sample PASS（T1 first8 [150,94,149,66,135,80,137,121]、T2 [157,69,389,78,129,90,143,111]）。
- 构建（`scripts/bd_v35.tcl` 隔离工程 `tessera_ps_v35` + `bd_v35_impl.tcl`）：post-synth **+3.307**；impl **WNS +1.002 / WHS +0.060**（0 违例）；LUT **26,084**（49.03%）、FF 10,165、BRAM 116.5、DSP 74；bit `results/bit_v35/tessera_ps_v35.bit`（SHA256 `AB3E00F3…EB249`，4,045,674 B）。
- 上板（**已验 12/26 20:00–20:02**）：`run_v35_board.ps1` exit 0 → **5/5 贪心 48/48**（无 RETRY）、sample T1 first8 `[150,94,149,66,135,80,137,121]` 确定、T2 `[157,69,389,78,129,90,143,111]`、T1==tb RUN1、T2==tb RUN3、T1/T2≠贪心、tokens 0..511；E1/E2 20 次全确定且与 v34 逐项一致（TTFT 1.037–8.095 ms、TPOT 1.094–1.169 ms/tok、e2e NP1 52.474 ms（914.7 tok/s）/ ItWas 55.596 ms（863.3）/ NP32 63.059 ms（761.1））；`hw_measure.csv` +21 → 254 行；证据 `results/hw_v35_all.log`、`results/exp/hw_v35_verify.log`、`results/hw_measure_v35.csv`。
