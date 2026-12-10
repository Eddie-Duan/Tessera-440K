# 验收报告（Verification）

所有数字来自 `results/` 下的仿真/综合日志，可用 `pwsh -File scripts/sim.ps1` 一键复现
（`xvlog/xelab/xsim` 都走 `Start-Process -Wait` + 重定向；直接管道会卡住）。

本版 = **int4 权重（emb 保持 int8）+ int8 激活 + int32 累加 + per-channel 重量化
+ TMAX=128 + prefill 上限 NP_MAX=32**。

## 1. 单元级（xsim）

| tb | 覆盖 | 结果 |
|---|---|---|
| `tb_gemm_simple` | int4 半字选择 + per-channel 重量化（MUL=127/SH=1） | `[PASS] 16/16`，136 拍 |
| `tb_gemm_row` | 3 token × 16 行 × K=32 随机对拍；参考模型独立解包 int4、独立灌 MUL/SH 表 | `[PASS] 48/48`，720 拍 |
| `tb_norm` | 3 token × 128 维 Pow2-RMSNorm（含 γ 与 bitlen） | `[PASS] 48/48`，288 拍 |
| `tb_softmax` | 4 行 × 32 元素：max / exp LUT / 2^30/S 除法 / p | `[PASS] 16/16`，272 拍 |
| `tb_kv` | KV cache 全量（TMAX=128 → 2048 字）+ 256 次随机字节使能 | `[PASS] 2048/2048` |
| `tb_lcd_text` | 一帧时序 + 字模像素抽样 | `[PASS] 16/16` |
| `tb_uart` | 自发自收 6 字节 | `[PASS] 5/5` |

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

| 配置 | LUT | BRAM | DSP | WNS @50 MHz |
|---|---|---|---|---|
| int8 权重（最早基线，TMAX=64） | 11,576 | 139.5 | 32 | −9.016 ns |
| int4 全量化（TMAX=128） | 11,427 | 83.5 | 32 | −8.843 ns |
| **int4 + emb int8 + per-channel + NP_MAX=32（本版）** | **11,317** | **85.5** | **34** | **−9.016 ns** |

- 权重 ROM：393,728 B（全 int8）→ 197,120 B（全 int4）→ **229,888 B**（emb 留 int8）。
  BRAM 139.5 → 85.5，仍余 **54.5 块**。
- DSP 32 → 34：per-channel 的 `acc * MUL` 乘法各占一个 DSP。
- WNS 与最早基线相同（−9.016 ns）：仍是 `amem` 字节写 + 调度器组合路径的瓶颈，本次未处理。
- amem 4,992 → 7,680 字（NP_MAX 32）没有多耗 BRAM：8 个字节 bank 在 4,992 与 7,680
  两种深度下都落在"每 bank 2 个 RAMB36"的同一档。

## 5. 实测性能（50 MHz，仿真计数器）

| 指标 | int8 最早版 | int4（全量化） | **本版** |
|---|---|---|---|
| prefill 8 token | 1,198,056 拍 = 23.96 ms | 1,128,100 拍 = 22.56 ms | 1,136,612 拍 = 22.73 ms |
| 8 步（prefill + 7 decode） | 3,113,329 拍 = 62.3 ms | 2,555,673 拍 = 51.11 ms | 2,621,809 拍 = 52.44 ms |
| decode 每 token | 273,610 拍 = 5.47 ms | 203,939 拍 = 4.08 ms | 212,171 拍 = 4.24 ms（≈236 token/s） |
| 每 token 权重读取 | 393,856 B | 197,248 B | 230,016 B（229,888 + 128 γ） |
| 有效吞吐 | ≈ 2.25 MAC/cycle | ≈ 2.13 MAC/cycle | ≈ 2.08 MAC/cycle |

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

1. 顺序执行、每 8 个 MAC 花 3 拍（BRAM 同步读延迟），有效 ≈2.08 MAC/cycle。
2. `w.mem` 是混合格式：emb 65,536 B（int8）+ 其余 163,840 B（int4 打包）+ γ 512 B
   （γ=127 超出 int4 值域），合计 229,888 B = 28,736 个 64 位字。
3. 综合的 WNS 仍是负的（−9.016 ns），上板前要先收时序（与最早基线同一瓶颈）。
4. `kv_cache.sv` 已通过自检但本版未例化（KV 暂存在 amem 的 KVK/KVV 区）。
5. NP_MAX=32 只是把 X/Q/H/G 的容量开到 32 token；`tess_top` 的 prompt 仍是 8 个
   token（`NP=8`），要真正跑 32 token prefill 需同时把 NP 与 prompt 表调到 32。
6. 上板前需 `python tools/tessera/make_hexmem.py` 生成 `mem/hex/`。
