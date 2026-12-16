# -*- coding: utf-8 -*-
"""12/16 13:15 v24 文档收尾：README §0/复现、docs/90 §16.4/16.5/§11 台账、docs/20 §13、docs/30 §14、docs/50 时序行。"""
import os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"

def rw(path, fn):
    p = os.path.join(ROOT, path)
    s = io.open(p, encoding="utf-8").read()
    out = fn(s)
    assert out != s, "no change: " + path
    tmp = p + ".tmp"
    io.open(tmp, "w", encoding="utf-8", newline="\n").write(out)
    os.replace(tmp, p)
    print("patched", path)

# ---------------- README ----------------
README0 = """## 0. 当前状态（2026-12-16，v24 = BPE 9-bit 词表 + int8 权重 + PL 去 token 化 + gemm_row 流水化/双缓冲 + E5 行并行 4 行/拍；decode 421 tok/s、prefill(12) 5.4 ms、48-token e2e(NP=12) 119.2 ms / 402.7 tok/s）

| 项 | 状态 |
|---|---|
| **板上逐 token 对拍** | ✅ **通过**（v24：`results/bit_v24/tessera_ps.bit`，4,045,674 B，SHA256 `AA9FB3E4…2426BFFC`；v21–v24 权重/协议/固件/golden 完全相同，回退只换 bit。**注意**：v16–v23 的 bit/xsa 在 12/16 12:32 重建 `prj/tessera_ps` 时被误删（gitignore 无备份），v24 起统一归档 `results/bit_vN/`，v23 可由 commit `106a9cc` 的 RTL 重建；详见 `docs/90` §16.4） |
| 默认 prompt `It was the best of times, it was`（12 BPE token） | 贪心 48 token = 预期 **48/48**（`[out] , the most most side of fave the mooccertained and side the mootty of so me.  It was a days `） |
| `zzzzzzzz` / `First:\\n\\n` / `ROMEO:` / `tessera!` | 贪心 48 token = golden **48/48**（`tessera!` 贪心首 token=EOS：JTAG 读满 48、串口固件早停）；`results/hw_v24_all.log` 对 `results/vectors/golden_board_prompts.json` |
| **采样** | T=1 连跑 3 次 48 token 逐位一致；T=1/T=2 前 8 = `[108,95,207,68,187,92,149,66]` / `[135,27,2,39,119,201,226,79]` = `tb_sample` RUN1/RUN3；v18 标定 shift 11/12 沿用 |
| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb：tb_axil **113/113**、tb_gemm_row 144/144 **cycles=1412**、tb_gemm_simple 16/16 **cycles=44**、tb_model E2E 8 步 × 512 logits **逐值相等**（总拍 **1,094,009**）、tb_sample 7/7；`results/exp/deploy_v24_sim_final.log`） |
| 时序/资源（v24） | 实现后 **WNS +2.406 ns / WHS +0.069 ns**（post-synth WNS +6.236；TNS/THS 0，0 违例；50 MHz 满足）；Slice LUT **16,770（31.52%）**、FF 6,247、BRAM **116.5/140（83.21%）**、DSP 42（`results/bd_vivado_v24.log`；报告副本 `results/exp/int8_v24_synth/`） |
| **v24 改了什么** | 只改 `rtl/gemm_row.sv` + `rtl/sched.sv` 写口：E5 **行并行 4 行/拍**（quad = n..n+3；4 组 8 路乘积 + 加法树 + int32 累加；4×2 组行缓冲 128×64 bit 分布式 RAM；单拍写 4 字节 `wrdata` 64-bit + `wrsel` 半字节）；K=128 行 32→9 拍/token、K=320 行 80→14 拍/token；整数语义/协议/权重/固件/golden 全不变（v21 ELF 继续用）。`docs/90` §16、`docs/20` §13 |
| **吞吐实测（v24，50 MHz）** | E1/E2 板级（COM11，10 prompt×2，两遍逐位一致）：NP=12：TTFT **5.400 ms**（v23 14.291，**2.65×**；v22 15.914；v21 43.838，**8.12×**）、TPOT **2.420 ms**（同 v23）、48-token e2e **119.186 ms / 402.7 tok/s**（v23 128.077 / 374.7）；NP=32：TTFT **14.482 ms**（v23 38.273，**2.64×**）、TPOT 2.487 ms、e2e **131.390 ms / 365.3 tok/s**（v23 155.180 / 309.3）；NP=1：TTFT 3.471 ms、TPOT 2.376 ms（decode 420.7 tok/s）、e2e 117.614 ms / 408.1 tok/s；拟合（NP≥8）：**TTFT ≈ 3.47 ms 地板 + 0.454 ms×NP**、**TPOT ≈ 2.35 ms + 3.6 µs×NP**；NP≤6 的 3.47 ms 是固件 `[4] start` UART 打印地板；`results/hw_measure_v24.{csv,log}`、`results/hw_measure.csv` |
| 拍数（50 MHz，v24） | `tessera!`(5)+48 = **5,780,049**、`First:\\n\\n`/`ROMEO:`(6)+48 = **5,795,889**、`zzzzzzzz`(8)+48 = **5,844,753**、`It was…`(12)+48 = **5,958,849**（v23 1.03–1.07×；v21 2.49–2.71×）；prefill 每 token **22,498 拍**；decode ≈ **117.7k 拍/token**（2.35 ms → 421 tok/s） |
| **v23 历史（12/16 12:10，双缓冲生产）** | 已被 v24 取代（仅 gemm_row 行并行差异；协议/权重/固件/golden 相同）；bit 已误删（可 `106a9cc` 重建）；`docs/90` §15 |
| **v22 历史（12/16 09:45，流水化生产）** | 已被 v24 取代；`docs/90` §14 |
| **v21 历史（12/16 08:45，BPE 生产）** | 已被 v24 取代；`docs/90` §13 |
| **v20 历史（12/15，int8 字节模型）** | 上板 48/48×3；FFN=320；已被 v21 取代（权重/协议不兼容）；`docs/90` §12 |
| **历史：v16/v18/v19** | v16（int4 权重 43.859/42.784/44.289/43.264）；v18（采样路径 shift 11/12）；v19（FFN=448 int4，BRAM 144.5/140 未出 bit，§10）；BPE 词表实验（int4 格点，bpb +0.74~+0.82，已真上线 §13） |
| **已知限制（仍在）** | ① 吞吐：decode 117.7k 拍/token = GEMM 70% + **LM Head 21.8%（仍 3 拍/组，未流水；做掉约再 −8%）** + attn 5.5% + 其余 ~3%；K=128 行 load 32 拍 ≈ run 32 拍已对齐，GEMM 端再压只能靠更宽/多 token；prefill 每 token 22,498 拍（GEMM 12,685 + **attn 4,857** + LM 2,137 + SwiGLU 1,680 + 其余 1,139）→ 下一台阶是 **attn 行并行** 与 LM Head 流水；② FFN 仍 320（int8 3×32-bit ROM 每组 32,768 字已满，加宽即 96→128 块）；③ 生成文本弱/循环（44 万参数上限）；④ byte-on-corpus_v2 归因对照未做；⑤ v16–v23 bit 存档误删（见上） |

"""

README_REPRO = """**复现**：
1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb）
2. 出 bit：`vivado -mode batch -source scripts\\bd.tcl -tclargs bitstream` → 出 `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps/tessera_ps.xsa` 后**手动归档**到 `results/bit_vN/`（v24 在 `results/bit_v24/`；旧版仅余 `results/bit_v1/`）
3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v24.tcl`（烧 `results/bit_v24/tessera_ps.bit` + `prj/vitis_gui/tess_app/Debug/tess_app.elf`）→ `xsdb.bat results\\_v24_board_all.tcl`（5 prompt 贪心 48 + T=1 两次 + T=2；`python results\\_v24_verify_board.py` 校验）→ 对 `results/vectors/golden_board_prompts.json`/`results/fw/v21_report.md`；串口 COM11：`pwsh -File results\\exp\\run_e1e2_v24.ps1 -Port COM11`（**先确保固件在跑**：`_v24_board_all.tcl` 结尾 ARM 是停的，测串口前重跑 `_program_v24.tcl`）
4. 调试与账：`docs/90_experiment_report.md`（v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §13、`docs/30_build.md` §14、`docs/50_technique.md`、`results/hw_measure_v24.*`、`results/exp/deploy_v24_sim_final.log`、`results/exp/cycles_summary_v24.txt`、`results/exp/int8_v24_synth/`
5. 回退：v21/v22/v23/v24 权重、协议、固件、golden 全相同 → **回退只换 bit**（旧 bit 已误删，v23 可用 `git` 的 `106a9cc` RTL 重建，15 min）；v20 = `results/fw/_tess_main_v20_backup.c`（重编 ELF）+ `trained_i8.npz` 重导 mem；v16 = `trained_v16.npz` + `results/mem_v16_backup/mem/`

"""

def f_readme(s):
    i = s.index("## 0. 当前状态（2026-12-16，v23")
    j = s.index("**复现**：")
    s = s[:i] + README0 + s[j:]
    j2 = s.index("**复现**：")
    k = s.index("## 1. 模型")
    s = s[:j2] + README_REPRO + s[k:]
    return s

rw("README.md", f_readme)

# ---------------- docs/90 §16.4 / 16.5 ----------------
D90_16 = """### 16.4 构建与上板（12/16 12:32–12:52，实测）

- 构建（12:32:57 干净重建：删整个 `prj/tessera_ps` 后 `bd.tcl`；`results/bd_vivado_v24.log`）：12:53:38 出 bit、12:54:21 exit 0，0 error；**post-synth WNS +6.236 ns**；**post-impl WNS +2.406 ns / WHS +0.069 ns**（TNS/THS 0，0 失败端点）；LUT **16,770（31.52%；logic 15,576 + mem 1,194）**、FF 6,247、BRAM **116.5/140（83.21%；116 RAMB36 + 1 RAMB18）**、DSP 42（v23：LUT 14,197 / BRAM 116.5 / DSP 36 → +2,573 LUT、+6 DSP，BRAM 持平）。报告 `results/exp/int8_v24_synth/`、`results/synth_ps/`。
- 产物：`results/bit_v24/tessera_ps.bit`（4,045,674 B，SHA256 `AA9FB3E4…2426BFFC`）、`results/bit_v24/tessera_ps.xsa`（SHA256 `2B5FB338…8C7A8A9A`）。**⚠️ 误删记录**：12:32:56 删 `prj/tessera_ps` 重建时，把此前归档在 `prj/tessera_ps/` 的 `tessera_ps_v16…v23.{bit,xsa}` 一并删掉了（`.bit`/`.xsa` 被 gitignore，无副本）；v24 起产物统一归档 `results/bit_vN/`，v23 可用 `106a9cc` 的 RTL 重建（约 15 min）。
- 上板（`_program_v24.tcl` → `_v24_board_all.tcl` → `_v24_verify_board.py`；`results/hw_v24_all.log`）：**5/5 prompt 贪心 48/48** 逐 token 对 v21 golden；采样 T=1 连跑 3 次一致、T=1/T=2 前 8 与 `tb_sample` RUN1/RUN3 一致。`CYCLES`：`tessera!`+48 **5,780,049**、`First:\\n\\n`/`ROMEO:`+48 **5,795,889**、`zzzzzzzz`+48 **5,844,753**、`It was…`+48 **5,958,849**（v23 5,944,809 / 6,009,825 / 6,140,337 / 6,403,425 → 1.03–1.07×；v21 ×2.49–2.71）。
- 坑（一次真丢 token）：首版 `_v24_board_all.tcl` 每轮读 `STATUS`，JTAG 读循环一卡就把固件 16 深 TOKEN FIFO 读漏（v24 decode 2.3 ms → 16 深只够 ~37 ms；`First:\\n\\n` 少 [162,121] 两个 token）→ 改成 `run_once`/`run_prompt` 只读 TOKEN、不读 STATUS，并最多 5 次重试直到 48 个 token；紧读复测 RUN1 48/48 全对、RUN2 丢随机 token → **传输伪影而非 RTL**（同 v23 `sample1_again`）。
- 串口 E1/E2（COM11，`run_e1e2_v24.ps1`，`results/hw_measure_v24.{csv,log}`，10 prompt×2 两遍逐位一致）：TTFT(12) **5.400 ms**（v23 14.291 → **2.65×**；v22 15.914；v21 43.838 → 8.12×）、TPOT(12) **2.420 ms**、decode 413.0 tok/s、48-token e2e **119.186 ms（402.7 tok/s）**（v23 128.077 / 374.7）；NP=32：TTFT **14.482 ms**（v23 38.273 → 2.64×）、TPOT 2.487 ms、e2e **131.390 ms / 365.3 tok/s**（v23 155.180 / 309.3 → 1.18×）；NP=1：TTFT 3.471 ms、TPOT 2.376 ms（decode 420.7 tok/s）、e2e 117.614 ms / 408.1 tok/s（与 v23 相同，decode 未变）。拟合（NP≥8）：**TTFT ≈ 3.47 ms 地板 + 0.454 ms×NP**（斜率 22,700 拍/token，= tb 22,498；v23 斜率 1.198 ms/token）、**TPOT ≈ 2.35 ms + 3.6 µs×NP**；**NP≤6 的 3.47 ms 是固件 `[4] start` 的 UART 打印地板**（`sw/tess_main.c:477-486`：t_start 后 `xil_printf("[4] start, CTRL=…")` 约 3.4 ms 阻塞在串口 → 小 prompt 的 TTFT 测的是串口不是硬件）。

### 16.5 结论、决策与遗留

- 结论：E5（行并行 4 行/拍）**只压 prefill**：prefill(12) **714,553→269,977 拍（2.65×）**，GEMM **596,790→152,214（3.92×）**，prefill 每 token 59,904→**22,498 拍**（GEMM 12,685 + attn 4,857 + LM Head 2,137 + SwiGLU 1,680 + 其余 1,139 + emb/copy/misc）；decode 仍 117,720 拍/token（load-bound，不变）。累计 v21→v24：prefill **8.12×**（2,191,897→269,977）、decode **2.41×**（283,449→117,720）、48-token e2e（NP=12）**2.63×**（313.221→119.186 ms）。
- 决策：**v24 采纳为生产**（v24 bit + v21 ELF；权重/协议/golden/固件不变）。
- 遗留/下一步：① **attn 行并行**（`S_A_*` 分数点积 58,288 拍 = prefill 21.6%）；② **LM Head 流水**（25,650 拍 = prefill 9.5% / decode 21.8%，约再 −8% decode）；③ decode 权重流下限 49,216 拍/token 仍是硬底（当前 117,720 = 2.39×，双缓冲已把 load 与 run 对齐，再压须更宽并行/多 token）；④ E7 合并；⑤ prefill 每 token 22,498 拍已低于权重流下限 49,216（跨 token 复用权重）→ prefill 再上台阶靠 attn/LM Head 与更大 NP；⑥ 12/16 12:32 误删旧 bit 存档，v23 重建待用户决定。
"""

def f90(s):
    i = s.index("### 16.4 构建与上板（12/16 12:30–12:50，实测）")
    s = s[:i] + D90_16
    # 台账：更新未执行行 + 追加 47-53
    old_u = "**E5 4-token prefill、E7 合并、LM Head 流水（约再 −8%）未做**；16-lane int4 在 int8 口径下不适用"
    new_u = "**E5 已做（v24 行并行 4 行/拍，§16）**；E7 合并、LM Head 流水（约再 −8%）、attn 行并行未做；16-lane int4 在 int8 口径下不适用"
    assert old_u in s
    s = s.replace(old_u, new_u)
    rows = """| 47 | E5 设计（12/16 12:10–12:20） | 读 `gemm_row`/amem 带宽：token 并行需 4× 读口（+48 块 BRAM 装不下）→ 改行并行 4 行；4×2 行缓冲（32,768 bit 分布式 RAM）+ 4 组树/累加 + 单拍 4 字节写回 | 预期 prefill GEMM 4×、decode 不变；LUT +2.5k、DSP +6 | 采纳 | `docs/90` §16.1、`docs/50` E5 |
| 48 | v24 实现 + 仿真（12/16 12:18–12:30） | `rtl/gemm_row.sv` 4 行并行/4 组缓冲；`rtl/sched.sv` 写口 mux；tb 写模型改 64-bit `wrdata`+`wrsel` | 10/10 ALL PASS；tb_gemm_row 1412 拍、tb_gemm_simple 44 拍、tb_model cycle=**1,094,009**；prefill 714,553→**269,977**（2.65×），GEMM **3.92×**；decode 117,720 不变 | 采纳 | `results/exp/deploy_v24_sim_final.log`、`results/exp/cycles_summary_v24.txt` |
| 49 | v24 构建（12/16 12:32–12:54） | 删 `prj/tessera_ps` 干净重建后 `bd.tcl -tclargs bitstream` | exit 0；post-synth WNS **+6.236**；impl **WNS +2.406 / WHS +0.069**；LUT 16,770 / BRAM 116.5 / DSP 42；bit SHA `AA9FB3E4…` | 采纳 | `results/bd_vivado_v24.log`、`results/bit_v24/`、`results/exp/int8_v24_synth/` |
| 50 | ⚠️ **误删旧 bit 存档**（12/16 12:32） | 删 `prj/tessera_ps` 时把 `tessera_ps_v16…v23.{bit,xsa}` 一起删了（gitignore，无备份） | 仅存 v1；v24 起归档 `results/bit_vN/`；v23 可由 `106a9cc` 重建 | 已记录，待重建 v23（可选） | 本行、`docs/90` §16.4 |
| 51 | v24 上板 + 采样（12/16 12:42–12:48） | `_program_v24.tcl` → `_v24_board_all.tcl` → `_v24_verify_board.py` | 5/5 greedy 48/48；T1 3 次一致、T1/T2 前 8 同 tb RUN1/RUN3；CYCLES 5,780,049–5,958,849 | 采纳 | `results/hw_v24_all.log` |
| 52 | v24 串口 E1/E2（12/16 12:47–12:52） | `run_e1e2_v24.ps1`（COM11，10 prompt×2 遍） | TTFT(12) **5.400 ms**（2.65×）、TTFT(32) 14.482（2.64×）、TPOT 2.376–2.487 ms（不变）；斜率 0.454 ms/NP；e2e(NP12) 119.186 ms / 402.7 tok/s | 采纳 | `results/hw_measure_v24.{csv,log}`、`docs/90` §16.4 |
| 53 | `First:\\n\\n` 丢 2 token 排查（12/16 12:45–12:47） | 紧读复测 + 判读：JTAG 读循环 stalling 丢固件 16 深 FIFO（2.3 ms/tok → 37 ms） | 非 RTL：RUN1 48/48、RUN2 随机丢；脚本改只读 TOKEN + 重试 | 传输伪影 | `docs/90` §16.4 |
"""
    anchor = "| — | **未执行/未做** |"
    assert anchor in s
    s = s.replace(anchor, rows + anchor, 1)
    return s

rw("docs/90_experiment_report.md", f90)

# ---------------- docs/20 §13 ----------------
D20 = """
---

## 13. v24 构建 / 时序 / 资源 / 上板（12/16 12:18–12:52，E5 行并行 4 行/拍，生产）

- 改动：`rtl/gemm_row.sv` 改 4 行并行（quad = n..n+3；4 组 8 路乘积+加法树+int32 累加；4×2 组行缓冲 128×64 bit 分布式 RAM；单拍 4 字节写回 `wrdata` 64-bit + `wrsel` 半字节）、`rtl/sched.sv` 写口 mux；`tess_pkg`/协议/权重/mem/golden/固件均不变。tb：`tb_gemm_row`/`tb_gemm_simple` 写模型改 64-bit，`tb_axil` 拍数上界放宽。
- 仿真（`results/exp/deploy_v24_sim_final.log`，**10/10 ALL PASS**）：tb_axil 113/113；tb_gemm_row 144/144 **cycles=1412**（v23 2192）；tb_gemm_simple 16/16 **cycles=44**（v23 100）；tb_kv 2048/2048；tb_lcd_text 16/16；tb_model E2E 8 步 × 512 logits 逐值相等（总拍 **1,094,009**，v23 1,549,790）；tb_norm 71/71 cycles=336；tb_sample 贪心金标 PASS；tb_softmax 16/16 cycles=272；tb_uart 5/5。
- 构建（`results/bd_vivado_v24.log`，12:32:57→12:54:21，exit 0，0 error；删 `prj/tessera_ps` 干净重建）：post-synth WNS **+6.236 ns**；post-impl **WNS +2.406 ns / WHS +0.069 ns**（TNS/THS 0，0 失败端点）；LUT **16,770（31.52%；logic 15,576 + mem 1,194）**、FF 6,247、BRAM **116.5/140（83.21%；116 RAMB36 + 1 RAMB18）**、DSP 42。报告归档 `results/exp/int8_v24_synth/`、`results/synth_ps/`。
- 产物：`results/bit_v24/tessera_ps.bit`（4,045,674 B，SHA256 `AA9FB3E4…2426BFFC`）、`results/bit_v24/tessera_ps.xsa`（SHA256 `2B5FB338…8C7A8A9A`）。**⚠️** 12:32:56 重建时把 `prj/tessera_ps/tessera_ps_v16…v23.{bit,xsa}` 一并删了（gitignore 无备份）；v24 起归档 `results/bit_vN/`；v23 可由 `106a9cc` 重建。
- 上板（`_program_v24.tcl` → `_v24_board_all.tcl` → `_v24_verify_board.py`；`results/hw_v24_all.log`）：**5/5 prompt 贪心 48/48** 逐 token 对 v21 golden；采样 T=1 连跑 3 次一致、T=1/T=2 前 8 = `tb_sample` RUN1/RUN3；`CYCLES`：`tessera!`+48 **5,780,049**、`First:\\n\\n`/`ROMEO:`+48 **5,795,889**、`zzzzzzzz`+48 **5,844,753**、`It was…`+48 **5,958,849**（v23 ×1.03–1.07；v21 ×2.49–2.71）。
- 串口（COM11，`run_e1e2_v24.ps1`，`results/hw_measure_v24.{csv,log}`，两遍逐位一致）：TTFT(12)=**5.400 ms**、TPOT(12)=**2.420 ms**、decode 413.0 tok/s、48-token e2e **119.186 ms（402.7 tok/s）**；NP32 TTFT **14.482 ms**、TPOT 2.487 ms（402.0 tok/s）；拟合（NP≥8）TTFT ≈ 3.47 ms 地板 + 0.454 ms×NP、TPOT ≈ 2.35 ms + 3.6 µs×NP；NP≤6 的 3.47 ms 是固件 `[4] start` 串口打印地板（`sw/tess_main.c:477-486`）。v23 对比：TTFT(12) 14.291、TTFT(32) 38.273 → **2.65× / 2.64×**；TPOT 2.376–2.487 不变。
- 坑：`_v24_board_all.tcl` 初版每轮读 STATUS，JTAG 读循环 stalling 会丢固件 16 深 TOKEN FIFO（`First:\\n\\n` 少 [162,121]）→ 改 `run_once`/`run_prompt` 只读 TOKEN + 最多 5 次重试至 48 个；紧读复测 48/48 全对 → **传输伪影非 RTL**。
- 回退：v21–v24 权重/协议/固件/golden 全同 → 回退只换 bit（旧 bit 已误删，v23 可重建）；v20 = `trained_i8.npz` 重导 + `_tess_main_v20_backup.c` 重编 ELF；v16 = `trained_v16.npz` + `results/mem_v16_backup/mem/`。
"""
rw("docs/20_verify.md", lambda s: s.rstrip("\n") + "\n" + D20)

# ---------------- docs/30 §14 ----------------
D30 = """
---

## 14. v24（E5 行并行 4 行/拍）构建 / 烧录 / 复核

- 出 bit：`vivado -mode batch -source scripts\\bd.tcl -log results\\bd_vivado_v24.log -journal results\\bd_vivado_v24.jou -tclargs bitstream`（12:32:57→12:54:21，exit 0；删 `prj/tessera_ps` 后干净重建 21m24s）→ 手动归档 `results/bit_v24/tessera_ps.bit`（`AA9FB3E4…2426BFFC`）/`tessera_ps.xsa`；实测 **WNS +2.406 / WHS +0.069**、post-synth +6.236、LUT 16,770、BRAM 116.5/140、DSP 42。
- 烧录：`xsdb.bat results\\_program_v24.tcl`（`fpga -file results\\bit_v24\\tessera_ps.bit` + 下 `prj/vitis_gui/tess_app/Debug/tess_app.elf` + `con`）。
- JTAG 复核：`xsdb.bat results\\_v24_board_all.tcl` → `python results\\_v24_verify_board.py`（`results/hw_v24_all.log`：5/5 greedy 48/48 + 采样 T1/T2）。
- 串口 E1/E2（COM11）：先 `_program_v24.tcl`（board_all 结尾 ARM 停）再 `pwsh -File results\\exp\\run_e1e2_v24.ps1 -Port COM11` → `results/hw_measure_v24.{csv,log}`；`ROMEO:`+48 5,795,889 拍（v23 6,009,825）；TTFT(12) 5.400 ms、TPOT(12) 2.420 ms、e2e 119.186 ms（402.7 tok/s）；NP32 TTFT 14.482 ms、TPOT 2.487 ms。
- 注意：`.bit`/`.xsa` 被 gitignore，且 12/16 12:32 重建时误删了 `prj/tessera_ps/tessera_ps_v16…v23.*`；v24 起产物归档 `results/bit_vN/`（本次之前仅 v1 有归档）。
"""
rw("docs/30_build.md", lambda s: s.rstrip("\n") + "\n" + D30)

# ---------------- docs/50 时序行 ----------------
def f50(s):
    old = "4. **时序余量**：v24 实现后余量见 docs/20_verify.md §13 与 `results/bd_vivado_v24.log`（v23 为 WNS +2.691 ns / post-synth +5.819）。"
    new = "4. **时序余量**：v24 实现后 **WNS +2.406 ns / WHS +0.069 ns**（post-synth +6.236 ns；见 docs/20_verify.md §13 与 `results/bd_vivado_v24.log`；v23 为 +2.691 / +5.819）。"
    assert old in s
    return s.replace(old, new)
rw("docs/50_technique.md", f50)

print("ALL DOC PATCHES OK")
