# -*- coding: utf-8 -*-
# v25（LM Head 2 拍/切片流水）文档更新：README / docs/90 / docs/20 / docs/30 / docs/50
import io, os

def patch(path, pairs, append=None):
    s = io.open(path, encoding="utf-8").read()
    for old, new in pairs:
        if old not in s:
            raise SystemExit("ANCHOR NOT FOUND in %s:\n%r" % (path, old[:120]))
        if s.count(old) != 1:
            raise SystemExit("ANCHOR NOT UNIQUE (%d) in %s:\n%r" % (s.count(old), path, old[:120]))
        s = s.replace(old, new)
    if append:
        s = s.rstrip("\n") + "\n\n" + append.strip("\n") + "\n"
    tmp = path + ".tmp"
    io.open(tmp, "w", encoding="utf-8", newline="\n").write(s)
    os.replace(tmp, path)
    print("patched", path, len(s), "chars")

# ---------------- README ----------------
readme_pairs = [
    ("## 0. 当前状态（2026-12-16，v24 = BPE 9-bit 词表 + int8 权重 + PL 去 token 化 + gemm_row 流水化/双缓冲 + E5 行并行 4 行/拍；decode 421 tok/s、prefill(12) 5.4 ms、48-token e2e(NP=12) 119.2 ms / 402.7 tok/s）",
     "## 0. 当前状态（2026-12-16，v25 = v24 + LM Head 2 拍/切片流水：仿真+构建通过、**上板待板卡重连**；板级仍 v24：decode 421 tok/s、prefill(12) 5.4 ms、48-token e2e(NP=12) 119.2 ms / 402.7 tok/s）"),
    ("| **板上逐 token 对拍** |",
     "| **v25（12/16 13:57，LM Head 2 拍/切片）** | 仿真 **10/10 ALL PASS**（tb_model 8 步总拍 **1,028,481**，v24 1,094,009 → −6.0%，logits 逐值不变）；构建 post-synth WNS **+5.057**、impl **WNS +1.822 / WHS +0.049**（0 违例）、LUT 17,209（32.35%）、FF 6,238、BRAM 116.5/140、DSP 42；bit `results/bit_v25/tessera_ps_v25.bit`（4,045,674 B，SHA256 `89C74C33…19893F`）；**上板待板卡重连**（13:57 构建完成时本机 USB 无 COM/FTDI，`xsdb` `no targets`）；周期 prefill(12) **261,786**（−3.0%）、decode **109,529 拍/token**（−6.9%；预期 ~455 tok/s、e2e(NP12) ~110 ms）；`docs/90` §17、`docs/20` §14、`docs/30` §15 |\n| **板上逐 token 对拍** |"),
    ("（总拍 **1,094,009**）、tb_sample 7/7；`results/exp/deploy_v24_sim_final.log`）",
     "（总拍 **1,028,481**，v24 1,094,009）、tb_sample 7/7；`results/exp/deploy_v25_sim.log`）"),
    ("**LM Head 21.8%（仍 3 拍/组，未流水；做掉约再 −8%）**",
     "**LM Head 15.9%（v25 已 2 拍/切片，板级待重连）**"),
    ("prefill 每 token 22,498 拍（GEMM 12,685 + **attn 4,857** + LM 2,137 + SwiGLU 1,680 + 其余 1,139）→ 下一台阶是 **attn 行并行** 与 LM Head 流水",
     "prefill 每 token 21,816 拍（GEMM 12,685 + **attn 4,857** + LM 1,455 + SwiGLU ~1,680 + 其余 ~1,140）→ 下一台阶是 **attn 行并行**"),
    ("（**先确保固件在跑**：`_v24_board_all.tcl` 结尾 ARM 是停的，测串口前重跑 `_program_v24.tcl`）",
     "（**先确保固件在跑**：`_v24_board_all.tcl` 结尾 ARM 是停的，测串口前重跑 `_program_v24.tcl`）；**v25** 对应 `_program_v25.tcl` / `_v25_board_all.tcl` / `_v25_verify_board.py` / `run_e1e2_v25.ps1`（脚本已备，板子重连后执行）"),
    ("v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）",
     "v25 见 §17、v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）"),
]
patch("README.md", readme_pairs)

# ---------------- docs/90 ----------------
d90 = """## 17. v25：LM Head 2 拍/切片流水（12/16 13:10–13:57）：decode 109.5k 拍/token（−6.9%）

### 17.1 问题与设计

- 归因（§14.2）：LM Head 25,650 拍 / 48 步（prefill 9.5%、decode 21.8%）；`sched.sv` 的 LM FSM 为 S_M0/M1/M1B 载入 `xl[0..15]`（16 个 64-bit 字 = 128 int8）→ S_M2 行起 → 16 切片 × `S_M4`（低 4 乘积 + 累加）→ `S_M4C`（高 4 乘积）→ `S_M4B`（树 + int32 累加 + 写 logits / argmax / PB / perf）→ 50 拍/行。
- 约束：权重端口 32-bit/拍（4 个 int8/拍）→ 128 MAC/行 = **32 拍下限**；旧 3 拍/切片（48 拍）里 16 拍是 A/B 串行浪费。
- 流水（A/B 交替，D 每 16 切片一次）：`S_M4`（A 拍）：`macc <= msum_hi`（上一拍 hi 部分）+ 低 4 乘积入 `mp[0..3]` + 预取下一对权重地址；`S_M4C`（B 拍）：`macc <= macc + msum_lo` + 高 4 乘积入 `mp[4..7]`；`S_M4B`（D 拍）：`la = macc + msum_hi`（最后 B 拍的 hi）→ `lg_*` / argmax / PB / `perf_macs` / `perf_wbytes`。**每行 = 1（S_M3）+ 32（A/B）+ 1（S_M4B）= 34 拍**（50→34，−32%）；16 片 × 2 拍完全覆盖 2 拍 ROM 读延迟。
- 等价性：int32 结合律；每切片 4 乘积仍并入 int32；无溢出（|logit| ≤ 130×127×128×320 ≈ 6.8e8 < 2^31）；写/argmax 顺序不变 → **逐位相同**。
- 改动：`rtl/sched.sv` +42/−32（`msum_lo`/`msum_hi` 组合和替代 `mt0/mt1/ldot`；S_M3/M4/M4C/M4B 重排）；**未动** ROM / 权重 / 协议 / 固件 / tb。

### 17.2 仿真（13:36–13:38，`results/exp/deploy_v25_sim.log`）

- `pwsh -File scripts\\sim.ps1` → **ALL PASS 10/10**：tb_axil 113/113、tb_gemm_row 144/144 cycles=1412、tb_gemm_simple 16/16 cycles=44、tb_kv 2048/2048、tb_lcd_text 16/16、**tb_model E2E PASS**（8 步 × 512 logits 逐值相等；`results/xsim_tb_model.log` cycle=**1,028,481**，v24 1,094,009 → −65,528 = −8,191/步）、tb_norm 71/71、tb_sample PASS（贪心 golden）、tb_softmax 16/16、tb_uart 5/5。
- tb 零改动：无拍数断言，golden 不变（v24 已把 tb_axil 的 CYCLES 断言放宽到 0.2M–2M）。

### 17.3 周期（`results/exp/cycles_summary_v25.txt`）

- prefill(12) **261,786 拍**（v24 269,977，−3.0%）；decode **109,529 拍/token**（v24 117,720，**−6.9%**；理论 −8,191 ✓）。
- 归因 v25：prefill GEMM 152,214（58.1%）、**attn 58,288（22.3%）**、SwiGLU 20,162（7.7%）、LM 17,459（6.7%）、norm 5,493、residual 3,076、rope 1,442、emb 1,153、misc ~2,499；decode GEMM 82,430（75.3%）、LM 17,459（15.9%）、**attn 6,533（6.0%）**、SwiGLU 1,682（1.5%）、其余 ~4%。

### 17.4 构建（13:38–13:57，`results/bd_vivado_v25.log`）

- 增量构建（保留 v23 重建的 impl；未删工程）：13:38 启动 → **13:57:42 完成**，exit 0、0 error；post-synth WNS **+5.057 ns**；impl **WNS +1.822 ns / WHS +0.049 ns**（TNS/THS 0，0 失败端点）。
- 资源：LUT **17,209（32.35%；logic 16,015 + mem 1,194）**、F7 996、FF **6,238**、BRAM **116.5/140（83.21%；116 RAMB36 + 1 RAMB18）**、DSP **42**（LUT/DSP 较 v24 各 +约 0.4k / +0；BRAM 不变）。
- 产物：`results/bit_v25/tessera_ps_v25.bit`（4,045,674 B，SHA256 `89C74C335D3E6A10205437423A764DD8C913B8B783DBA42512204C312319893F`）、`results/bit_v25/tessera_ps_v25.xsa`（1,266,301 B，SHA256 `822ED9F14D11F4E69E6CACA420042B463DA72440FFB28A93CEC0D63482E96113`）；报告 `results/exp/int8_v25_synth/`（`timing_impl.rpt`、`utilization_impl.rpt`；本次未落 post-synth 报告，post-synth WNS 取自日志）。
- 说明：v24→v25 只改 sched 的 LM FSM，LUT +439（16,770→17,209），WNS +2.406→+1.822（仍 >0，15 ns 裕量内）。

### 17.5 上板（12/16 13:57–）：**待板卡重连**

- 构建完成时本机 **无任何 COM/FTDI 设备**（`[System.IO.Ports.SerialPort]::GetPortNames()` 为空、CIM 无 FT2232/CH340）；`xsdb` 报 `no targets found` → 板卡 USB 已断开。**v25 尚未烧录、未做上板对拍与 E1/E2**；板上仍 v24（权重/协议/固件/golden 全同，回退只换 bit）。
- 重连后的验收步骤（脚本已备）：`xsdb.bat results\\_program_v25.tcl` → `xsdb.bat results\\_v25_board_all.tcl` → `python results\\_v25_verify_board.py`（期望与 v24 完全相同：5/5 贪心 48/48、T1/T2 前 8 同 `tb_sample`）→ 重跑 `_program_v25.tcl` → `pwsh -File results\\exp\\run_e1e2_v25.ps1 -Port COM11` → 预期 TTFT(12) ≈ 5.24 ms、TPOT(12) ≈ 2.19 ms、e2e(NP=12) ≈ 109.7 ms / 437 tok/s。
- `results/hw_measure.csv` 已并入 v24 行（45 行）；v25 行待实测后并入（脚本 `_merge_hw_measure_v25.py` 已备）。

### 17.6 结论 / 决策

- 采纳为生产候选（仿真 + 构建通过；**上板验收待重连**）。预期 v24→v25：decode 413→~455 tok/s（−6.9% 拍）、prefill(12) 5.40→~5.24 ms、e2e(NP12) 119.2→~109.7 ms。
- 剩余大头：**attn 行并行**（prefill 22.3% / decode 6.0%）、GEMM K=128 行仍 load-bound（32 拍/token 已与 run 对齐）、64-bit 宽 ROM 构想（decode 权重流下限 49,216 拍 → 若改宽 ROM 约 2×，需先做 BRAM 探针）。
"""

d90_pairs = [
    ("| — | **未执行/未做** | ① S0-30k 对照",
     "| 54 | LM Head 流水设计（12/16 13:10–13:20） | 读 `sched.sv` LM FSM：3 拍/切片（A/B/D 串行），32-bit 权重口 → 128 MAC 下限 32 拍；改 A/B 交替 2 拍/切片 | 50→34 拍/行；decode/prefill 各 −8,191 拍 | 采纳 | `docs/90` §17.1、`docs/50` |\n| 55 | v25 实现 + 仿真（12/16 13:18–13:38） | `rtl/sched.sv` LM FSM 重排（`msum_lo/hi`、`mp[0..3]`/`mp[4..7]`、S_M3/M4/M4C/M4B）；tb 零改动 | 10/10 ALL PASS；tb_model E2E cycle=**1,028,481**（v24 1,094,009，−6.0%）；prefill **261,786**、decode **109,529** | 采纳 | `results/exp/deploy_v25_sim.log`、`results/exp/cycles_summary_v25.txt` |\n| 56 | v25 构建（12/16 13:38–13:57） | 增量 `bd.tcl -tclargs bitstream`（保留 impl） | exit 0；post-synth WNS **+5.057**；impl **WNS +1.822 / WHS +0.049**；LUT 17,209 / FF 6,238 / BRAM 116.5 / DSP 42；bit SHA `89C74C33…19893F` | 采纳（生产候选） | `results/bd_vivado_v25.log`、`results/bit_v25/`、`results/exp/int8_v25_synth/` |\n| 57 | v25 上板 + 串口 E1/E2（12/16 13:57–） | 本机无 COM/FTDI、`xsdb` `no targets` → 板卡 USB 断开 | **未做**；板仍 v24；脚本已备，重连后执行 | 阻塞（外部） | `docs/90` §17.5、`docs/20` §14 |\n| — | **未执行/未做** | ① S0-30k 对照"),
    ("**E5 已做（v24 行并行 4 行/拍，§16）**；E7 合并、LM Head 流水（约再 −8%）、attn 行并行未做；",
     "**E5 已做（v24 行并行 4 行/拍，§16）**；**LM Head 流水已做并构建（v25，§17；上板待板卡重连）**；E7 合并、attn 行并行未做；"),
]
patch("docs/90_experiment_report.md", d90_pairs, append=d90)

# ---------------- docs/20 ----------------
d20 = """## 14. v25（LM Head 2 拍/切片流水）构建（12/16 13:38–13:57，生产候选；上板待板卡重连）

- 构建（`results/bd_vivado_v25.log`，13:38→13:57:42，exit 0、0 error；增量构建，保留 v23 重建的 impl）：post-synth WNS **+5.057 ns**；post-impl **WNS +1.822 ns / WHS +0.049 ns**（TNS/THS 0、0 失败端点；50 MHz 满足）；LUT **17,209（32.35%；logic 16,015 + mem 1,194）**、F7 996、FF **6,238**、BRAM **116.5/140（83.21%；116 RAMB36 + 1 RAMB18）**、DSP **42**。报告归档 `results/exp/int8_v25_synth/`。
- 产物：`results/bit_v25/tessera_ps_v25.bit`（4,045,674 B，SHA256 `89C74C33…19893F`）、`results/bit_v25/tessera_ps_v25.xsa`（1,266,301 B，SHA256 `822ED9F1…2E96113`）；副本 `prj/tessera_ps/tessera_ps_v25.{bit,xsa}`。
- 仿真：`results/exp/deploy_v25_sim.log` **10/10 ALL PASS**；tb_model E2E 8 步 × 512 logits **逐值相等**，总拍 **1,028,481**（v24 1,094,009，−6.0%）；tb_axil 113/113；tb_gemm_row 144/144 cycles=1412；tb_sample PASS。
- 周期（`results/exp/cycles_summary_v25.txt`）：prefill(12) **261,786 拍**（v24 269,977，−3.0%）；decode **109,529 拍/token**（v24 117,720，**−6.9%**；与设计预测 −8,191 一致）。
- **上板：未做**——13:57 构建完成时本机已无 COM/FTDI 设备（板卡 USB 断开，`xsdb` `no targets`），板仍跑 v24；v25 与 v24 权重/协议/固件/golden 相同，回退只换 bit。
- 重连后验收：`_program_v25.tcl` → `_v25_board_all.tcl` → `_v25_verify_board.py` → `_program_v25.tcl` → `run_e1e2_v25.ps1 -Port COM11`；预期 TTFT(12) ≈ 5.24 ms、TPOT(12) ≈ 2.19 ms、e2e(NP=12) ≈ 109.7 ms / 437 tok/s。
"""
patch("docs/20_verify.md", [], append=d20)

# ---------------- docs/30 ----------------
d30 = """## 15. v25（LM Head 2 拍/切片流水）构建（12/16 13:38–13:57）

- 出 bit：`vivado -mode batch -source scripts\\bd.tcl -log results\\bd_vivado_v25.log -journal results\\bd_vivado_v25.jou -tclargs bitstream`（13:38→13:57，exit 0；增量构建 ~19 min；post-synth WNS +5.057、impl WNS **+1.822**/WHS +0.049、LUT 17,209、BRAM 116.5/140、DSP 42）→ 归档 `results/bit_v25/tessera_ps_v25.bit`（SHA256 `89C74C33…19893F`）+ 副本 `prj/tessera_ps/tessera_ps_v25.bit`。
- 烧录（**板卡重连后**）：`xsdb.bat results\\_program_v25.tcl`（`fpga -file results\\bit_v25\\tessera_ps_v25.bit` + 下 `prj/vitis_gui/tess_app/Debug/tess_app.elf` + `con`）。
- JTAG 复核：`xsdb.bat results\\_v25_board_all.tcl` → `python results\\_v25_verify_board.py`（期望 5/5 贪心 48/48 + 采样 T1/T2 同 v24，`hw_v25_all.log`）。
- 串口 E1/E2（COM11）：先 `_program_v25.tcl`（board_all 结尾 ARM 停）再 `pwsh -File results\\exp\\run_e1e2_v25.ps1 -Port COM11` → `results/hw_measure_v25.{csv,log}`；预期 TTFT(12)≈5.24 ms、TPOT(12)≈2.19 ms、e2e(NP12)≈109.7 ms/437 tok/s。
- 现状：**上板未做**（板卡 USB 断开、`xsdb` `no targets`）；v25 bit/xsa 已归档待烧；板仍 v24。
"""
patch("docs/30_build.md", [], append=d30)

# ---------------- docs/50 ----------------
patch("docs/50_technique.md", [
    ("剩余：attn 行并行 / LM Head 流水（~8%）、E7 合并。",
     "**LM Head 流水已做**（v25：2 拍/切片，decode −8,191 拍/token = −6.9%，已仿真+构建、上板待重连）；剩余：attn 行并行、E7 合并。"),
])

print("ALL DOCS PATCHED")
