import io, os
p = "docs/90_experiment_report.md"
s = io.open(p, encoding="utf-8").read()
sec = r'''

## 16. v24：E5 行并行 4 行/拍（12/16 12:18–12:45）：prefill 2.65×，prefill 每 token 22.5k 拍

**一句话**：v23 后 prefill 受限于“每拍只读 1 个 64-bit 激活字（8 个 int8）→ 8 MAC/拍”的激活读口；让 4 个输出行共享同一次激活读（行并行）→ 32 MAC/拍。**prefill(12) 714,553→269,977 拍（2.65×）**、GEMM **3.92×**；**decode 仍 117,720 拍/token（不变）**——符合“nt=1 仍受权重带宽（载入 2E/行）限制”的判据。整数语义/权重/协议/固件/golden 全不变，回退换回 v23 bit 即可。

### 16.1 设计

- **为什么不是“4-token 并行”**：token 并行要每拍 4 个 64-bit 激活字（4 份读口）→ amem 需 4 读口/复制（+48 RAMB36 → 164.5/140 装不下）；行并行把同样的 32 MAC/拍摊到 1 个激活读口上，零复制。
- `rtl/gemm_row.sv`（v24）：
  - quad = 4 行（n..n+3，n 为 4 的倍数）：4 组 8 路乘积 + 平衡树 + int32 累加（`prd0..3`/`dot0..3`/`acc0..3`），共享同一拍 `ardata`；
  - 行缓冲 4 组 `wb0..wb3`（各 128×64 bit 分布式 RAM：2 quad 奇偶 × 64 条目；合计 32,768 bit = 原 2 缓冲 8,192 bit 的 4 倍）；载入器不变（每拍 1 个 32-bit 字，顺序载入 row 0..nrows-1，写 `wb[row[1:0]][{row[2], entry}]`）；quad q 就绪 = `rdy_cnt >= 4q+4`；反压：`ld_r+1 > done_rows+8`（行 r 复用行 r-8 缓冲）；
  - runner：每 token 每 quad 仍 S_RUN kw8+3 拍 + S_WR 1 拍 = **E+4 拍完成 4 行**；S_WR 一次写 4 字节（`wrdata[63:0]` + `wrsel` 4 位；lane 基址 `n[2:0]`∈{0,4}；尾 quad 按 `nrows%4` 屏蔽）；
  - per-channel 系数 `mul_b/shn_b[0:7]`（按 row[2:0]）；读地址 `wb_k[{n[2], (t-2)[5:0]}]`。
  - 拍数公式（tb 口径，nq=ceil(nrows/4)）：`8E + (nq-1)*max(8E, nt*(E+4)) + nt*(E+4)`；nt=1 时 = `8E*nq + E+4` = 原式（decode 不变）；nt≥2 时 `8E + nq*nt*(E+4)`。
- 接口变化：`gemm_row` 写口 `wrbyte[7:0]` → `wrdata[63:0]`（`wrsel` 不变）；`sched.sv` 只改声明与总线 mux（`wrdata = gemm_wrdata`）；`tb_gemm_row`/`tb_gemm_simple` 写模型与期望公式同步；`tb_axil` 只调 CYCLES 合理区间下界。

### 16.2 仿真（12/16 12:20–12:30，`results/exp/deploy_v24_sim.log`）→ 10/10 ALL PASS

- `tb_gemm_row` 144/144 cycles=**1412**（v23 2192；公式 8·40+3·320+132=1412，随机 + neg/pos 饱和 48/48 不变）；`tb_gemm_simple` 16/16 cycles=**44**（v23 100）；`tb_model` E2E 8 步×512 logits 逐值（总拍 **1,094,009**，step0 prefill **269,977**）；`tb_axil` 113/113（CYCLES=**270,023**）；`tb_sample` 7/7、`tb_norm` 71/71、`tb_kv` 2048/2048、`tb_lcd_text` 16/16、`tb_softmax` 16/16、`tb_uart` 5/5。
- 首轮唯一失败：`tb_axil` 的 `CYCLES in sane range (0.35M..2M)`（实测 270,023）→ 下界放宽到 0.20M（注释写明）；单跑 `tb_axil` 113/113 PASS。

### 16.3 周期归因（`results/exp/cycles_summary_v24.txt`、`results/cycles_hist.log`）

| 指标 | v21 | v22 | v23 | **v24** | v24/v23 |
|---|---|---|---|---|---|
| prefill(12) 总拍 | 2,191,897 | 795,673 | 714,553 | **269,977** | **2.65×** |
| prefill GEMM 拍 | 2,073,240 | 596,790 | 596,790 | **152,214** | **3.92×** |
| prefill 每 token | 182,658 | 66,306 | 59,546 | **22,498** | 2.65× |
| decode 平均 拍/token | 283,248 | 166,896 | 117,720 | **117,720** | **1.00×** |

- prefill 269,977 构成（v24）：GEMM **152,214（56.4%）**、attn 58,288（21.6%）、LM Head 25,650（9.5%）、SwiGLU 20,162（7.5%）、norm 5,493、rope 1,442、emb/res/copy 6,586、misc 142。
  GEMM 明细（v24 prefill）：WQ 15,618、WK/WV 4,098 各、WO 15,618、GATE/UP 39,174 各、DOWN 34,434（WQ = 两层 × 7,808 ≈ 15,616，模型对得上）。
- decode 117,720 构成（不变）：GEMM 82,430（70.0%）、LM Head 25,650（21.8%）、attn 6,533（5.5%）、SwiGLU 1,682、norm 565、rope 122、emb/res/copy 602、misc 136。
- 判读：GEMM 3.92× 与“4 行/拍”预期一致；prefill 剩余里 attn（58,288）与 LM Head（25,650）合计 31.1% → 下一步是 attn 行并行（S_A_* 的分数点积）与 LM Head 流水；decode 仍 load-bound 不变。

### 16.4 构建与上板（12/16 12:30–12:50，实测）

- 构建：见 `results/bd_vivado_v24.log`；post-synth WNS、post-impl WNS/WHS、LUT/FF/BRAM/DSP、bit/xsa SHA 见下方补记。
- 上板：`_program_v24.tcl` → `_v24_board_all.tcl` → `_v24_verify_board.py`；`run_e1e2_v24.ps1`（COM11）。

### 16.5 结论、决策与遗留

- 决策：v24 采纳为生产（v24 bit + v21 ELF）；回退换回 v23 bit。
- 遗留：attn 行并行；LM Head 流水（decode ~8–10%）；E7 合并；prefill 权重流下限 49,216 拍/token 对 decode 仍是硬底，v24 prefill 每 token 22,498 拍（已低于该值，因为跨 token/跨行复用了权重）。
'''
marker = "| — | **未执行/未做** |"
i = s.find(marker)
# append after last content
tmp = p + ".tmp"
io.open(tmp, "w", encoding="utf-8").write(s + sec)
os.replace(tmp, p)
print("appended sec16, total lines:", (s+sec).count("\n")+1)
