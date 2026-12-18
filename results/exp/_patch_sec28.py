# -*- coding: utf-8 -*-
"""v29（8 行并行 GEMM）文档补丁：docs/90 §28+台账、README §0、docs/20 §18、docs/30 §19、docs/50。"""
import io, re, sys

ROOT = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"
def rd(p):
    return io.open(ROOT + "\\" + p, encoding="utf-8").read()
def wr(p, t):
    io.open(ROOT + "\\" + p, "w", encoding="utf-8", newline="\n").write(t)

SEC28 = r'''
## 28. v29：8 行并行 GEMM（12/18 19:27–20:12；结构改动，权重/语义/golden 不变）

### 28.1 授权与三实验分工
- 19:27 用户（m12545）：「繼續，這幾個都可以，你來設計實驗。但是在這之前，你先來告訴我這個板子可以做文生圖的小模型么？」→ 先答 T2I 可行性（结论见对话）；随后并行推进三项：**A 种子复现第二轮**（`_run_seeds2.py`：s20261213/14/15 各跑 calib_long+norm_exact 15k，19:36 起两两并发 ~12 it/s，每对 ~21 min，三对 ~20:40，随后 `_eval_seeds2.py`）；**B 形状多种子**（control/L4F104/L3F176 新种子复跑 fp32 代理，待 GPU 空）；**C 8 行并行 GEMM（v29，本条，先做）**。
- 命名注意：§27.4f 的 ckpt `trained_bpe_i8_v29.npz` 是 30k 长标定精度候选（未部署），与本节硬件 v29 **巧合重名、无关**。

### 28.2 方案：quad→oct（8 行/次）；4-token prefill 否决
- 现状（v28）：prefill(12) 234,292 拍，GEMM 150,614（64.3%）；gemm_row 每次 4 行（quad），1 个 64-bit 激活字/拍 → 32 MAC/拍。
- **4-token prefill**（并行 4 个 prompt token）：需 4 路激活读口/乘法器（amem 读口 4×）→ 激活存储 +~45 RAMB36 → 161.5/140 装不下 → 否决。
- **行并行 8 行（v29）**：同一 token 的 8 个输出行共享 1 次激活读（每次 1 个 64-bit 字 = 8 int8）；**权重读仍 64-bit/拍**（v28 权重口不动）→ 每 oct 载入 8 行 × E 拍；只增 LUTRAM 行缓冲（8×128×64b）与 8 路乘积/累加树（DSP +8）；**BRAM 不变 116.5**。
- 改动（`rtl/gemm_row.sv`，v29）：quad→oct：`wb0..wb7 [0:127]`（slot=row[2:0]、par=row[3]）；`acc[0:7]`、`prd[0:7][0:7]`、`da[0:7][0:3]`、`db[0:7][0:1]`、`dot[0:7]`；`mul_b/shn_b[0:15]`；`rb_idx={n[3],t[5:0]-2}`；`S_RUN` 等 `({3'b0,n}+10'd8) > rdy_cnt`；乘/加循环 8 行；`S_WR` 整字 8 字节（`wrdata={qb7..qb0}`、`wrsel=q_wsel`）、`done_rows += q_rem[3:0]`、`n<=n+7'd8`；loader `case(ld_r[2:0])` 写 8 组 wb；双缓冲 16 行；反压 `ld_rp1 > done_rows+16`。
- 拍数公式（`tb/tb_gemm_row.sv`）：`nq=ceil(nrows/8)`、`E=klen/8`；`nt==1: 8E·nq+(E+4)`；一般 `8E+(nq−1)·max(8E, nt·(E+4))+nt·(E+4)`（例：klen=320/16 行/nt=3 → 772，与 v28 同值）。

### 28.3 仿真（`results/exp/v29_sim.log`，19:40–19:45）
- `scripts\sim.ps1` 全量 **10/10 ALL PASS**：tb_axil 118/118；tb_gemm_row 144/144 **cycles=772**；tb_gemm_simple 16/16 **cycles=28**（v28 32）；tb_kv 2048/2048；tb_lcd_text 16/16；tb_model E2E 8 步 × 512 logits PASS（总拍 **523,789**，v28 643,427 → −18.6%）；tb_norm 84/84 387；tb_sample PASS（T1/T2 前 8 与 v28 相同）；tb_softmax 16/16 200；tb_uart 5/5。

### 28.4 周期拆解（`results/exp/cycles_summary_v29.txt`）
- prefill(12) **161,396**（v28 234,292 → **−72,896，−31.1%**）；prefill/token **19,524→13,450**（ratio 0.33→0.23）；decode **58,449 拍/token 不变**（总 409,140/7）。
- GEMM prefill：WQ 15,490→**7,938**；WK/WV 3,970→**2,178**；WO 15,490→**7,938**；GATE/UP 38,790→**19,974**；DOWN 34,114→**17,538**（GEMM 合计 150,614→**75,718**，−49.7%）。
- 新占比：attn 41,008（25.4%）、GATE/UP 19,974（12.4%×2）、DOWN 17,538（10.9%）、swiglu 20,162（12.5%）、LM 8,756（5.4%）、WQ/WO 7,938（4.9%×2）、norm 6,326（3.9%）。

### 28.5 构建（`results/bd_vivado_v29.log`，19:46:50–20:05:53，19.1 min，exit 0）
- synth_1 19:57:16；impl_1 19:57:55→20:05:22；bitstream/xsa 20:05:53。
- 实现后 **WNS +2.852 ns / WHS +0.080 ns**（TNS/THS 0，0 违例）；Slice LUT **20,931**（39.34%）、FF **6,983**（6.56%）、BRAM **116.5/140**（83.21%）、DSP **74**（33.64%）。对比 v28：WNS +3.039/+0.048、LUT 16,630、FF 6,210、DSP 66（LUT +4,301、FF +773、DSP +8；BRAM 不变）。
- 产物：`results/bit_v29/tessera_ps_v29.bit`（4,045,674 B，SHA256 `C052ACF8A8A8AED1FEAE64E24A61E1EFEC2896BBD58EF993CA757FBF86161F1B`）、`results/bit_v29/tessera_ps_v29.xsa`（1,373,863 B）；`prj/tessera_ps/tessera_ps_v29.{bit,xsa}`。

### 28.6 上板（12/18 20:07–20:12，COM11 + JTAG）
- `_program_v29.tcl`：`HALTED EARLY / PS7 INIT OK / BIT OK / ELF OK / RUN`（安静固件 `TESS_TOK_LOG=0`）。
- `_v29_board_all.tcl` → `results/hw_v29_all.log` → `_v29_verify_board.py`（`results/exp/hw_v29_verify.log`）：**5/5 贪心 48/48**（tessera/FirstNL/ROMEO/ItWas/zzzzzzzz）、T1 两次逐位一致、T1==tb RUN1、T2==tb RUN3、T1/T2≠greedy、token 0..511 → **全部通过**。
- 板上 `[5] cycles`：ItWas（NP=12）3,064,531（v28 3,137,427，**−72,896**，与仿真 prefill 差一致）；zzzzzzzz（NP=8）2,981,003（3,029,067，−48,064）；tessera（NP=5）2,929,305（2,949,585，−20,280）；FirstNL/ROMEO 2,943,711（2,975,919，−32,208）→ 与仿真 Δprefill 吻合。
- E1/E2（`run_e1e2_v29.ps1 -Port COM11`，20 次全部确定；`results/hw_measure_v29.{csv,log}` → `hw_measure.csv` +21 行）：TTFT **1.12/1.12/1.239/1.361/1.748/2.181/3.228/2.961/5.776/9.254 ms**（NP 1/2/3/4/6/8/12/11/21/32）；v28 对应 1.12/1.12/1.239/1.361/2.392/3.143/4.686/4.295/8.351/13.194 → **NP≥6 降 27–31%**（P5 −0.644 ms、P6 −0.962、P7 −1.458、P8 −1.334、P9 −2.575、P10 −3.940），NP≤4 不变（固定开销/首 token 延迟下限 ~1.1–1.36 ms）。TPOT **1.198–1.301 ms 不变**；e2e(ItWas,48 tok) 62.750→**61.292 ms**（764.9→**783.1 tok/s**）；e2e(NP32) 74.380→**70.439 ms**（645.3→**681.4 tok/s**）；e2e(NP1) 57.467 ms 不变（835.2 tok/s）。

### 28.7 结论
- **v29 = 8 行并行 GEMM**：仿真 10/10、构建（WNS +2.852/+0.080、0 违例、LUT 20,931/BRAM 116.5/DSP 74）、上板（5/5 贪心 48/48 + T1/T2 与 tb 一致）全部通过；prefill(12) **−31.1%**、TTFT(12) **4.69→3.23 ms**、TPOT 不变；decode 仍 58,449 拍/token（权重流 49,216 的 84%）。
- 权重/语义/golden 与 v28 完全相同（同一 `trained_bpe_i8_v27.npz`）→ 生产 bit 切到 **v29**（`results/bit_v29/tessera_ps_v29.bit`）；回退只需换 bit 到 v28。
- 剩余 prefill 大头：attn 41,008（25.4%）、GATE/UP/DOWN 55k（34%）、swiglu 20k（12.5%）。
'''

LEDGER = r'''| 92 | v29：8 行并行 GEMM（12/18 19:27–20:12） | `rtl/gemm_row.sv`（quad→oct，8 行/次）；`tb/tb_gemm_row.sv`、`tb/tb_gemm_simple.sv` 拍数公式；`results/exp/_mk_v29_scripts.py`、`_program_v29.tcl`、`_v29_board_all.tcl`、`_v29_verify_board.py`、`run_e1e2_v29.ps1`、`_merge_hw_measure_v29.py`；`results/exp/cycles_summary_v29.txt`、`hw_v29_all.log`、`hw_measure_v29.{csv,log}` | 仿真 10/10 ALL PASS（tb_gemm_row 144/144 772、tb_gemm_simple 16/16 28、tb_model 643,427→523,789）；prefill(12) 234,292→161,396（−31.1%）、prefill/token 19,524→13,450、decode 58,449 不变；构建 WNS +2.852/WHS +0.080、LUT 20,931、FF 6,983、BRAM 116.5、DSP 74；上板 5/5 贪心 48/48、T1/T2 与 tb 一致；E1/E2 TTFT 1.12–9.25 ms（NP≥6 −27~−31%）、TPOT 1.198–1.301 不变；bit SHA `C052ACF8…161F1B` |
'''

SEC20 = r'''
## 18. v29（8 行并行 GEMM）仿真 + 构建 + 周期 + 上板（12/18 19:27–20:12）
- 改动：`rtl/gemm_row.sv` quad→oct（8 行/次；`wb0..wb7`、`acc[0:7]`、`prd[0:7][0:7]`、`mul_b/shn_b[0:15]`、`rb_idx={n[3],t[5:0]-2}`、S_WR 整字 8 字节）；`tb/tb_gemm_row.sv`+`tb_gemm_simple.sv` 拍数公式/期望（nq=ceil(nr/8)；nt==1: 8E·nq+(E+4)；一般 8E+(nq−1)·max(8E,nt·(E+4))+nt·(E+4)）；权重/语义/golden 不变。
- 仿真（`results/exp/v29_sim.log`，**10/10 ALL PASS**）：tb_axil 118/118；tb_gemm_row 144/144 **772**；tb_gemm_simple 16/16 **28**；tb_kv 2048/2048；tb_lcd_text 16/16；tb_model E2E 8 步总拍 **523,789**（v28 643,427）；tb_norm 84/84 387；tb_sample PASS；tb_softmax 16/16 200；tb_uart 5/5。
- 周期（`results/exp/cycles_summary_v29.txt`）：prefill(12) **161,396**（v28 234,292，−31.1%）；decode **58,449 拍/token**（不变）；prefill/token 19,524→13,450（ratio 0.33→0.23）；GEMM 合计 150,614→75,718。
- 构建（`results/bd_vivado_v29.log`，19:46:50–20:05:53，19.1 min，exit 0）：impl **WNS +2.852 / WHS +0.080**（0 违例）；LUT **20,931**（39.34%）、FF **6,983**、BRAM **116.5/140**、DSP **74**。
- 产物：`results/bit_v29/tessera_ps_v29.bit`（4,045,674 B，SHA256 `C052ACF8A8A8AED1FEAE64E24A61E1EFEC2896BBD58EF993CA757FBF86161F1B`）、`tessera_ps_v29.xsa`。
- 上板（12/18 20:08–20:10，COM11+JTAG）：`_program_v29.tcl` → `_v29_board_all.tcl` → `_v29_verify_board.py`（`results/exp/hw_v29_verify.log`）：**5/5 贪心 48/48**、T1 两次逐位一致、T1/T2=tb RUN1/RUN3；`results/hw_v29_all.log`；E1/E2：`run_e1e2_v29.ps1 -Port COM11` → `results/hw_measure_v29.{csv,log}`（并入 `hw_measure.csv`）：TTFT 1.12/1.12/1.239/1.361/1.748/2.181/3.228/2.961/5.776/9.254 ms、TPOT 1.198–1.301 不变。
'''

SEC30 = r'''
## 19. v29（8 行并行 GEMM）构建与上板（12/18 19:27–20:12）
- 前置：改 `rtl/gemm_row.sv` + 2 个 tb 公式（`docs/20` §18）；`pwsh -File scripts\sim.ps1` 10/10 ALL PASS（`results/exp/v29_sim.log`）。
- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v29.log -journal results\bd_vivado_v29.jou -tclargs bitstream`（19:46:50–20:05:53，19.1 min，exit 0）。
- 归档：`results/bit_v29/tessera_ps_v29.bit`（`C052ACF8A8A8AED1FEAE64E24A61E1EFEC2896BBD58EF993CA757FBF86161F1B`）、`tessera_ps_v29.xsa`；`prj/tessera_ps/tessera_ps_v29.{bit,xsa}`。
- 烧录：`xsdb.bat results\_program_v29.tcl`（bit `results/bit_v29/tessera_ps_v29.bit` + 安静固件 ELF `prj/vitis_gui/tess_app/Debug/tess_app.elf`）。
- JTAG 复核：`xsdb.bat results\_v29_board_all.tcl` → `python results\_v29_verify_board.py`（5/5 贪心 48/48 + T1/T2 = tb RUN1/RUN3；`results/hw_v29_all.log`、`results/exp/hw_v29_verify.log`）。
- 串口 E1/E2（COM11）：board_all 结尾 ARM 停 → 重跑 `_program_v29.tcl` 再 `pwsh -File results\exp\run_e1e2_v29.ps1 -Port COM11` → `results/hw_measure_v29.{csv,log}` → `python results\exp\_merge_hw_measure_v29.py`。
- 结果（20:08–20:10）：**上板通过**；5/5 贪心 48/48；TTFT 1.12–9.25 ms（NP≥6 较 v28 −27~−31%）、TPOT 1.198–1.301 不变；e2e(ItWas,48) 61.29 ms（783 tok/s）。
'''

# ---- docs/90 ----
p = "docs/90_experiment_report.md"
t = rd(p)
assert "## 28. v29" not in t
assert "| 91 |" in t and "| 92 |" not in t
# ledger: insert after row 91 line
lines = t.split("\n")
idx = [i for i, l in enumerate(lines) if l.startswith("| 91 |")]
assert len(idx) == 1, idx
lines.insert(idx[0] + 1, LEDGER.rstrip("\n"))
t = "\n".join(lines)
t = t.rstrip("\n") + "\n" + SEC28
wr(p, t)
print("docs/90: +%d chars" % (len(SEC28) + len(LEDGER)))

# ---- README ----
p = "README.md"
t = rd(p)
old = "## 0. 当前状态（2026-12-17，v28 = v27 + 64-bit 权重口：仿真+构建+**上板通过**；decode **58.4k 拍/token（1.85×）**、TTFT **1.12–13.19 ms**、TPOT **1.20–1.30 ms**（COM11 实测）、prefill(12) **234,292 拍（−4.2%）**）"
new = "## 0. 当前状态（2026-12-18，v29 = v28 + 8 行并行 GEMM：仿真+构建+**上板通过**；prefill(12) **161,396 拍（−31.1%）**、TTFT **1.12–9.25 ms**（NP≥6 降 27–31%）、TPOT **1.20–1.30 ms** 不变（COM11 实测）；权重/语义/golden 不变）"
assert old in t
t = t.replace(old, new)

row29 = r'''| **v29（12/18 19:27–20:12，8 行并行 GEMM）** | `gemm_row.sv` quad 4 行 → oct **8 行/次**（`wb0..wb7`、`acc[0:7]`、`prd[0:7][0:7]`、`mul_b/shn_b[0:15]`、`rb_idx={n[3],t[5:0]-2}`、S_WR 整字 8 字节、双缓冲 16 行）；tb 拍数公式 `nq=ceil(nr/8)`（`nt==1: 8E·nq+(E+4)`；一般 `8E+(nq−1)·max(8E,nt·(E+4))+nt·(E+4)`）；仿真 **10/10 ALL PASS**（tb_gemm_row 144/144 772、tb_gemm_simple 16/16 28、tb_model 8 步总拍 **523,789**，v28 643,427 → −18.6%）；build impl **WNS +2.852 / WHS +0.080**（0 违例）、LUT **20,931**、FF 6,983、BRAM **116.5/140**、DSP **74**；bit `results/bit_v29/tessera_ps_v29.bit`（SHA256 `C052ACF8A8A8AED1FEAE64E24A61E1EFEC2896BBD58EF993CA757FBF86161F1B`，4,045,674 B） |
| **v29 上板（12/18 20:08–20:10）** | ✅ 5/5 贪心 48/48、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；板上 `[5] cycles` ItWas(NP=12) **3,064,531**（v28 3,137,427，−72,896 = 仿真 Δprefill）；`results/hw_v29_all.log`、`results/exp/hw_v29_verify.log`。E1/E2（COM11，20 次全确定）：TTFT **1.12/1.12/1.239/1.361/1.748/2.181/3.228/2.961/5.776/9.254 ms**（NP 1/2/3/4/6/8/12/11/21/32；v28 为 …2.392/3.143/4.686/4.295/8.351/13.194 → NP≥6 −27~−31%，NP≤4 不变）；TPOT **1.198–1.301 ms 不变**；e2e(ItWas,48 tok) 62.75→**61.29 ms**（783 tok/s）、e2e(NP32) 74.38→**70.44 ms**（681 tok/s）；`results/hw_measure_v29.{csv,log}` 并入 `hw_measure.csv`（+21 行） |
'''
anchor = "| **板上逐 token 对拍** |"
assert anchor in t
t = t.replace(anchor, row29 + anchor, 1)

old = "| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb：tb_axil **118/118**、tb_gemm_row 144/144 **cycles=772**、tb_gemm_simple 16/16 **cycles=32**、tb_kv 2048/2048、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等 **cycle=643,427**、tb_norm 84/84 cycles=387、tb_sample PASS、tb_softmax 16/16 200、tb_uart 5/5） |"
new = "| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb：tb_axil **118/118**、tb_gemm_row 144/144 **cycles=772**、tb_gemm_simple 16/16 **cycles=28**（v28 32）、tb_kv 2048/2048、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等 **cycle=523,789**（v28 643,427）、tb_norm 84/84 cycles=387、tb_sample PASS、tb_softmax 16/16 200、tb_uart 5/5） |"
assert old in t
t = t.replace(old, new)

old = "| 时序/资源（v28） | 实现后 **WNS +3.039 ns / WHS +0.048 ns**（post-synth +6.117；TNS/THS 0，0 违例）；Slice LUT **16630**、FF 6210、BRAM **116.5/140**（116 RAMB36 + 1 RAMB18）、DSP **66** |"
new = "| 时序/资源（v29） | 实现后 **WNS +2.852 ns / WHS +0.080 ns**（TNS/THS 0，0 违例；v28 为 +3.039/+0.048）；Slice LUT **20,931**（39.3%）、FF **6,983**、BRAM **116.5/140**（116 RAMB36 + 1 RAMB18）、DSP **74**（v28：16630 / 6210 / 116.5 / 66） |"
assert old in t
t = t.replace(old, new)

old = "① 吞吐：v28 decode **58,449 拍/token** = 权重流（64-bit 口下限 **49,216** 拍）的 **84%**（GEMM 41.5k + LM 8.8k ≈ 98% 流下限）+ attn 5.1k + SwiGLU 1.7k + 其余 ~2.2k；再提速需更宽权重口（BRAM 无空间）或提频/多 bank；prefill 19,524 拍/token（GEMM 12.6k 64% + attn 3.4k 18% + SwiGLU 1.7k 9% + LM 0.7k 4% + 其余 5%）"
new = "① 吞吐：v29 decode **58,449 拍/token** 不变 = 权重流（64-bit 口下限 **49,216** 拍）的 **84%**（GEMM 41.5k + LM 8.8k ≈ 98% 流下限）+ attn 5.1k + SwiGLU 1.7k + 其余 ~2.2k；再提速需更宽权重口（BRAM 无空间）或提频/多 bank；prefill(12) **161,396 拍（−31.1%）**、per-token 13,450（GEMM 6.3k 47% + attn 3.4k 25% + SwiGLU 1.7k 12.5% + LM 0.7k 5% + 其余）"
assert old in t
t = t.replace(old, new)

old = "3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v28.tcl` → `xsdb.bat results\\_v28_board_all.tcl` → `python results\\_v28_verify_board.py` → 重跑 `_program_v28.tcl` → `pwsh -File results\\exp\\run_e1e2_v28.ps1 -Port COM11`"
new = "3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v29.tcl` → `xsdb.bat results\\_v29_board_all.tcl` → `python results\\_v29_verify_board.py` → 重跑 `_program_v29.tcl` → `pwsh -File results\\exp\\run_e1e2_v29.ps1 -Port COM11`"
assert old in t
t = t.replace(old, new)

old = "4. 调试与账：`docs/90_experiment_report.md`（v28 见 §23、v27 见 §21–§22、v26 见 §18、v25 见 §17、v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §17、`docs/30_build.md` §18"
new = "4. 调试与账：`docs/90_experiment_report.md`（v29 见 §28、v28 见 §23、v27 见 §21–§22、v26 见 §18、v25 见 §17、v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §18、`docs/30_build.md` §19"
assert old in t
t = t.replace(old, new)

old = "5. 回退 v27：v28 与 v27 权重/语义/golden 相同，**只换 bit**（`results/bit_v27/tessera_ps_v27.bit`；v27 源码 = `git checkout 4a96d39 -- rtl/ tb/ tools/ mem/ results/vectors` 后 `run_all` + 重建）。"
new = "5. 回退：v29/v28/v27 权重/语义/golden 相同，**只换 bit**（v28 `results/bit_v28/tessera_ps_v28.bit`、v27 `results/bit_v27/tessera_ps_v27.bit`；v28 源码 = `git checkout 1f4f5a2 -- rtl/ tb/` 后重建）。"
assert old in t
t = t.replace(old, new)
wr(p, t)
print("README ok")

# ---- docs/20 ----
p = "docs/20_verify.md"
t = rd(p)
assert "## 18. v29" not in t
t = t.rstrip("\n") + "\n" + SEC20
wr(p, t)
print("docs/20 ok")

# ---- docs/30 ----
p = "docs/30_build.md"
t = rd(p)
assert "## 19. v29" not in t
t = t.rstrip("\n") + "\n" + SEC30
wr(p, t)
print("docs/30 ok")

# ---- docs/50 ----
p = "docs/50_technique.md"
t = rd(p)
old = "1. **吞吐**：v28 后 prefill 每 token **19,524** 拍（GEMM 12,551 64.3% + attn 3,417 17.5% + SwiGLU 1,680 8.6% + LM 730 3.7% + 其余 3.7%）、decode **58,449** 拍/tok"
new = "1. **吞吐**：v29 后 prefill 每 token **13,450** 拍（v28 19,524；GEMM 6,310 47% + attn 3,417 25.4% + SwiGLU 1,680 12.5% + LM 730 5.4% + 其余）、decode **58,449** 拍/tok"
if old in t:
    t = t.replace(old, new)
    wr(p, t)
    print("docs/50 ok")
else:
    print("docs/50: pattern not found, skipped")
print("DONE")
