# -*- coding: utf-8 -*-
"""v23 文档补丁：README / docs/50 / docs/90 / docs/20 / docs/30。逐条 replace，缺一条就报错。"""
import io, os, sys
ROOT = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"
def rd(p):
    return io.open(os.path.join(ROOT, p), encoding="utf-8").read()
def wr(p, s):
    io.open(os.path.join(ROOT, p), "w", encoding="utf-8", newline="\n").write(s)
def rep(s, old, new, what):
    if old not in s:
        raise SystemExit("NOT FOUND: " + what)
    return s.replace(old, new, 1)

# ============================== README ==============================
p = "README.md"; s = rd(p)
s = rep(s, "## 0. 当前状态（2026-12-16，v22 = BPE 9-bit 词表 + int8 权重 + PL 去 token 化 + gemm_row 流水化，吞吐 1.7–2.8×）",
        "## 0. 当前状态（2026-12-16，v23 = BPE 9-bit 词表 + int8 权重 + PL 去 token 化 + gemm_row 流水化 + 双缓冲；decode 418 tok/s、prefill(12) 14.3 ms）", "README h0")
s = rep(s, "（v22：`prj/tessera_ps/tessera_ps_v22.bit`，SHA256 `9668D38A…7B34`；v21 `59498DAF…A519`、v20、v18/v16 存档）",
        "（v23：`prj/tessera_ps/tessera_ps_v23.bit`，SHA256 `A3B3BEAE…AC76`；v22 `9668D38A…7B34`、v21 `59498DAF…A519`、v20、v18/v16 存档）", "README 对拍")
s = rep(s, "| **采样** | T=1 两次 48 token 逐位一致；T=1/T=2 前 8 = `[108,95,207,68,187,92,149,66]` / `[135,27,2,39,119,201,226,79]` = `tb_sample` RUN1/RUN3；v18 标定 shift 11/12 沿用 |",
        "| **采样** | T=1 连跑 3 次 48 token 逐位一致（`sample1_again` 曾丢 4 token = JTAG 读循环瞬态，同配置重测 3/3 一致，`docs/90` §15.5）；T=1/T=2 前 8 = `[108,95,207,68,187,92,149,66]` / `[135,27,2,39,119,201,226,79]` = `tb_sample` RUN1/RUN3；v18 标定 shift 11/12 沿用 |", "README 采样")
s = rep(s, "（10 tb：tb_axil **113/113**、tb_gemm_row 144/144 cycles=3392、tb_model E2E 8 步 × 512 logits **逐值相等**、tb_sample 7/7；`results/exp/deploy_v22_pipe_sim.log`）",
        "（10 tb：tb_axil **113/113**、tb_gemm_row 144/144 cycles=2192、tb_gemm_simple 16/16 cycles=100、tb_model E2E 8 步 × 512 logits **逐值相等**（总拍 1,538,585）、tb_sample 7/7；`results/exp/deploy_v23_sim.log`）", "README 仿真")
s = rep(s, "| 时序/资源（v22） | 实现后 **WNS +3.063 ns / WHS +0.073 ns**（TNS/THS 0，0 违例；50 MHz 满足）；Slice LUT **13,228（24.86%）**、FF 5,519、BRAM **118.5/140（84.64%）**、DSP 36（`results/bd_vivado_v22.log`） |",
        "| 时序/资源（v23） | 实现后 **WNS +2.691 ns / WHS +0.058 ns**（post-synth WNS +5.819；TNS/THS 0，0 违例；50 MHz 满足）；Slice LUT **14,197（26.69%）**、FF 5,601、BRAM **116.5/140（83.21%）**、DSP 36（`results/bd_vivado_v23.log`；报告副本 `results/exp/int8_v23_synth/`） |", "README 时序")
s = rep(s, "| **v22 改了什么** | 仅 `rtl/gemm_row.sv`：S_RUN 单计数器流水（去掉 S_RUN2/3/4），每 8-MAC 组 1 拍；行模型 4·kw8+1 → **kw8+3** 拍（K=128 行 97→52、K=320 行 241→124）；整数语义逐位不变，**协议/权重/固件/golden 全不变**（v21 ELF 继续用）。`docs/90` §14、`docs/20` §11 |",
        "| **v23 改了什么** | 仍只改 `rtl/gemm_row.sv`：行缓冲**乒乓双缓冲**（loader 预取第 n+1 行同时 runner 算第 n 行）+ `t` 单环 n 流水（S_RUN/S_RUN4 合一）；行模型 nt≥2 → `2E + nr·nt(E+4)`（每块省 (nr−1)·2E 拍启动）、nt=1 → `(2nr+1)E+4`；K=128 解码行 **52→32 拍**（load 32 与 run 32 对齐）；整数语义/协议/权重/固件/golden 全不变（v21 ELF 继续用）。`docs/90` §15、`docs/20` §12 |", "README v22改什么")
s = rep(s, "| **吞吐实测（v22，50 MHz）** | E1/E2 板级（COM11，10 prompt×2）：**TTFT = 2.30 ms + 1.175 ms×NP**（~58.7k 拍/token）、**TPOT = 3.36 ms + 3.45 µs×NP**（~173 拍/上下文 token）；NP=12：TTFT **15.914 ms**（v21 43.838，**2.76×**）、TPOT **3.404 ms**（v21 5.731，**1.68×**）、48-token e2e **175.925 ms / 272.8 tok/s**（v21 313.221 ms / 153.2 tok/s，**1.78×**）；`results/hw_measure_v22.{csv,log}` |",
        "| **吞吐实测（v23，50 MHz）** | E1/E2 板级（COM11，10 prompt×2，两遍逐位一致）：NP=12：TTFT **14.291 ms**（v22 15.914，**1.11×**；v21 43.838，**3.07×**）、TPOT **2.420 ms**（v22 3.404，**1.41×**；v21 5.731，**2.37×**）、48-token e2e **128.077 ms / 374.7 tok/s**（v22 175.925 ms / 272.8 tok/s；v21 313.221 ms / 153.2 tok/s）；NP=32：TTFT 38.273 ms、TPOT 2.487 ms、e2e 155.180 ms / 309.3 tok/s（decode 402.0 tok/s）；拟合（NP≥3）：**TTFT ≈ 0.4 ms + 1.18 ms×NP**、**TPOT ≈ 2.38 ms + 3.5 µs×NP**；NP≤2 的 TTFT 被固件固定开销 ~3.47 ms 封底；`results/hw_measure_v23.{csv,log}`、`results/hw_measure.csv` |", "README 吞吐")
s = rep(s, "| 拍数（50 MHz，v22） | `tessera!`(5)+48 = 8,337,201、`ROMEO:`(6)+48 = 8,402,217、`zzzzzzzz`(8)+48 = 8,532,729、`It was…`(12)+48 = 8,795,817（v21 对应 14.39M–15.66M，×1.73–1.78）；decode ≈ 166.9k 拍/token（3.34 ms → 299 tok/s） |",
        "| 拍数（50 MHz，v23） | `tessera!`(5)+48 = **5,944,809**、`First:\\n\\n`/`ROMEO:`(6)+48 = **6,009,825**、`zzzzzzzz`(8)+48 = **6,140,337**、`It was…`(12)+48 = **6,403,425**（v22 8.34M–8.80M → **1.37–1.40×**；v21 14.39M–15.66M → **×2.42–2.45**）；decode ≈ **117.7k 拍/token**（2.35 ms → 418 tok/s） |", "README 拍数")
s = rep(s, "| **v21 历史（12/16 08:45，BPE 生产）** | 已被 v22 取代（仅 gemm_row 流水化差异；协议/权重/固件/golden 相同）；v21 bit 保留 `tessera_ps_v21.bit`；`docs/90` §13 |",
        "| **v22 历史（12/16 09:45，流水化生产）** | 已被 v23 取代（仅 gemm_row 双缓冲差异；协议/权重/固件/golden 相同）；v22 bit 保留 `tessera_ps_v22.bit`；`docs/90` §14 |\n| **v21 历史（12/16 08:45，BPE 生产）** | 已被 v23 取代（仅 gemm_row 流水化+双缓冲差异；协议/权重/固件/golden 相同）；v21 bit 保留 `tessera_ps_v21.bit`；`docs/90` §13 |", "README v21历史")
s = rep(s, "| **已知限制（仍在）** | ① 吞吐仍有余量：decode 166.9k 拍/token 中 ~88% 是 GEMM、load 占比高 → **E6 双缓冲**预期再 ~1.4×；prefill 57–59k 拍/token 已近权重流下限 49,216 拍 → 再上台阶须 **E5 4-token prefill**（跨 token 复用权重）；② FFN 仍 320（int8 3×32-bit ROM 每组 32,768 字已满，加宽即 96→128 块）；③ 生成文本弱/循环（44 万参数上限）；④ byte-on-corpus_v2 归因对照未做 |",
        "| **已知限制（仍在）** | ① 吞吐：decode 117.7k 拍/token = GEMM 70% + **LM Head 21.8%（仍 3 拍/组，未流水；做掉约再 −8%）** + attn 5.5% + 其余 ~3%；K=128 行 load 32 拍 = run 32 拍已对齐，GEMM 端再压只能靠更宽/多 token；prefill 59.9k 拍/token（= 权重流下限 49,216 拍 ×1.22）→ 再上台阶须 **E5 4-token prefill**（跨 token 复用权重，预期 prefill 再 ~2.5–3×）；② FFN 仍 320（int8 3×32-bit ROM 每组 32,768 字已满，加宽即 96→128 块）；③ 生成文本弱/循环（44 万参数上限）；④ byte-on-corpus_v2 归因对照未做 |", "README 限制")
s = rep(s, "2. 出 bit：`vivado -mode batch -source scripts/bd.tcl -tclargs bitstream` → 归档 `prj/tessera_ps/tessera_ps_v22.bit`（旧版 v21/v20/v18/v16 在 `prj/tessera_ps/`）\n3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v22.tcl`（烧 v22 bit + v21 ELF）→ `xsdb.bat results\\_v22_board_all.tcl`（5 prompt 贪心 48 + T=1 两次 + T=2；`python results\\_v22_verify_board.py` 校验）→ 对 `results/vectors/golden_board_prompts.json`/`results/fw/v21_report.md`；串口 COM11：`pwsh -File results\\exp\\run_e1e2_v22.ps1 -Port COM11`（**先确保固件在跑**：`_v22_board_all.tcl` 结尾 ARM 是停的，测串口前重跑 `_program_v22.tcl`）\n4. 调试与账：`docs/90_experiment_report.md`（v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §11、`docs/30_build.md` §13、`docs/50_technique.md`、`results/hw_measure_v22.*`、`results/exp/deploy_v22_pipe_sim.log`、`results/exp/cycles_hist.log`\n5. 回退：v21 = `tessera_ps_v21.bit` + 同一 ELF；",
        "2. 出 bit：`vivado -mode batch -source scripts/bd.tcl -tclargs bitstream` → 归档 `prj/tessera_ps/tessera_ps_v23.bit`（旧版 v22/v21/v20/v18/v16 在 `prj/tessera_ps/`）\n3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v23.tcl`（烧 v23 bit + v21 ELF）→ `xsdb.bat results\\_v23_board_all.tcl`（5 prompt 贪心 48 + T=1 两次 + T=2；`python results\\_v23_verify_board.py` 校验）→ 对 `results/vectors/golden_board_prompts.json`/`results/fw/v21_report.md`；串口 COM11：`pwsh -File results\\exp\\run_e1e2_v23.ps1 -Port COM11`（**先确保固件在跑**：`_v23_board_all.tcl` 结尾 ARM 是停的，测串口前重跑 `_program_v23.tcl`）\n4. 调试与账：`docs/90_experiment_report.md`（v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §12、`docs/30_build.md` §14、`docs/50_technique.md`、`results/hw_measure_v23.*`、`results/exp/deploy_v23_sim.log`、`results/exp/cycles_hist.log`、`results/exp/cycles_summary_v23.txt`\n5. 回退：v22 = `tessera_ps_v22.bit` + 同一 ELF；v21 = `tessera_ps_v21.bit` + 同一 ELF；", "README 复现")
s = rep(s, "| `tb_gemm_row` | 确定性 + 随机行 × 多种 klen/nt | `[PASS] 144/144` |", "| `tb_gemm_row` | 确定性 + 随机行 × 多种 klen/nt | `[PASS] 144/144`（cycles=2192） |", "README tb行")
s = rep(s, "| `tb_gemm_simple` | 单行直读对拍 | `[PASS] 16/16` |", "| `tb_gemm_simple` | 单行直读对拍 | `[PASS] 16/16`（cycles=100） |", "README tb单行")
s = rep(s, "| `tb_model` | 整模型 E2E 8 步 × 512 logits vs Python | `[PASS]`（8 步×512 逐值相等；BPE 9-bit 口径） |", "| `tb_model` | 整模型 E2E 8 步 × 512 logits vs Python | `[PASS]`（8 步×512 逐值相等；BPE 9-bit 口径；总拍 1,538,585） |", "README tb_model")
s = rep(s, "# 3) 综合出 bit（~14 分钟；日志 results\\bd_vivado_v21.log）", "# 3) 综合出 bit（~15 分钟；日志 results\\bd_vivado_v23.log）", "README §5 3")
s = rep(s, "# 4) 上板（BOOT MODE=JTAG）：烧 v21 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v21.tcl\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v21_board_all.tcl",
        "# 4) 上板（BOOT MODE=JTAG）：烧 v23 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v23.tcl\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v23_board_all.tcl", "README §5 4")
s = rep(s, "1. **顺序执行、非流水**：每 8 个 MAC 花 3 拍（BRAM 同步读的 1 拍延迟），peak 只有 2.67 MAC/cycle；\n   换来的是每个模块都能被逐字节验证。",
        "1. **流水化到 load/run 对齐即止**：v22 后 gemm_row 每 8 MAC 1 拍（峰值 8 MAC/cycle）；v23 双缓冲后 K=128 行 load 32 拍 = run 32 拍；只剩 LM Head 仍 3 拍/组未流水。换来的是每个模块都能被逐字节验证。", "README §6.1")
s = rep(s, "+ 激活 amem 61,440 B（7,680×64 bit，部分映射 LUTRAM）+ detok 512×64（1 块）→ **118.5/140 块 BRAM（84.6%）**，余 21.5 块；",
        "+ 激活 amem 61,440 B（7,680×64 bit，部分映射 LUTRAM）+ detok 512×64（1 块）→ **116.5/140 块 BRAM（83.2%）**，余 23.5 块；", "README §6.5")
s = rep(s, "8. **吞吐未优化**：decode ≈ 285.9k 拍/token（5.72 ms @50 MHz，174.9 tok/s）；无多 token/双缓冲/16-lane 并行，\n   `docs/50_technique.md` 的 E0–E7 板级测量仍未跑。",
        "8. **吞吐仍可再上台阶**：v23 decode ≈ 117.7k 拍/token（2.35 ms @50 MHz，418 tok/s）、prefill(12) 14.3 ms；E1/E2 已测（§0），\n   E5 4-token prefill 与 LM Head 流水未做；16-lane 在 int8 口径下不适用；见 `docs/50_technique.md` §4/§8。", "README §6.8")
wr(p, s); print("README ok")

# ============================== docs/50 ==============================
p = "docs/50_technique.md"; s = rd(p)
s = rep(s, "- **状态**：**v22 已落地其中最大的一块**——gemm_row 运行流水化（每 8-MAC 组 4 拍 → 1 拍），得到 prefill **2.75×**、decode **1.70×**（见 docs/90 §14、docs/20_verify.md §11）；双缓冲/预取留作下一步（decode 已变 load-bound，预计再 ~1.4×）。",
        "- **状态**：**已做完**。v22 落地流水化（每 8-MAC 组 4 拍 → 1 拍；prefill **2.75×**、decode **1.70×**，docs/90 §14）；v23 落地行缓冲乒乓双缓冲 + 单环 `t`（loader 并行预取下一行；docs/90 §15、docs/20 §12）：prefill **1.11×**（795,673→**714,553**）、decode **1.42×**（166,896→**117,720**/token）。累计 v21→v23：prefill **3.07×**、decode **2.41×**；板级 48-token e2e **128.077 ms / 374.7 tok/s**。decode 新构成：GEMM 70.0%、**LM Head 21.8%（仍 3 拍/组，未流水）**、attn 5.5%、其余 ~2.7%；K=128 行 load 32 拍 = run 32 拍（已对齐）→ 再往上是 LM 流水（~8%）与 E5。", "50 E6")
s = rep(s, "1. **吞吐**：v22 后 GEMM 峰值利用率 prefill 5.80/8 = 72%、decode 2.49/8 = 31%（v21 为 1.90 / 1.32），比 systolic 阵列仍低一个数量级；decode 受 load 1 字/拍与单 token 串行限制。",
        "1. **吞吐**：v23 后 prefill 每 token 59.9k 拍（权重流下限 49,216 拍 ×1.22）、decode 117.7k 拍/token（GEMM 70% + LM Head 21.8% + attn 5.5%）；decode 已是 load/run 对齐后的固定成本，比 systolic 阵列仍低一个数量级；prefill 要再上台阶只能靠跨 token 复用（E5）。", "50 §7.1")
s = rep(s, "4. **时序余量**：v21 实现后 WNS +2.260 ns；v22 流水化后时序/资源见 docs/20_verify.md §11。",
        "4. **时序余量**：v23 实现后 WNS +2.691 ns（post-synth +5.819）；时序/资源见 docs/20_verify.md §12、`results/bd_vivado_v23.log`。", "50 §7.4")
s = rep(s, "→ E4 因 int8 作废；**E6 的流水化部分已做（v22：2.75× / 1.70×）**；E5（4-token prefill）与 E6 双缓冲留作下一轮，预期 prefill 再 ~2–3×、decode ~1.4×。",
        "→ E4 因 int8 作废；**E6 已做完**（v22 流水化 2.75× / 1.70× + v23 双缓冲 prefill 1.11× / decode 1.42×；累计 v21→v23 prefill 3.07×、decode 2.41×）；剩余：E5（4-token prefill，预期 prefill 再 ~2.5–3×）、LM Head 流水（~8%）、E7 合并。", "50 §8.2")
wr(p, s); print("docs/50 ok")

# ============================== docs/90 ==============================
p = "docs/90_experiment_report.md"; s = rd(p)
s = rep(s, "| — | **未执行/未做** | ① S0-30k 对照（大概率复现 v16）；② byte-on-corpus_v2 对照（BPE 归因）；③ 更强 seq128 teacher / 更大模型；④ FFN>320（int8 下 3×32-bit 已用满 32,768 字，需重排 ROM/外挂存储）；⑤ `docs/50` E0–E7：E1/E2 已测（§14.1）、v22 流水化已做（§14.3）；**E5 4-token prefill、E6 双缓冲（v22 后 decode 变 load-bound，预计再 ~1.4×）、E7 合并未做**；16-lane int4 在 int8 口径下不适用；⑦ 板级采样温度复核（v21 沿用 v18 shift 11/12，tb/板已一致） | — | 留给下一轮，按需授权 | `docs/50_technique.md`、`docs/65` §3.6 |",
        "| — | **未执行/未做** | ① S0-30k 对照（大概率复现 v16）；② byte-on-corpus_v2 对照（BPE 归因）；③ 更强 seq128 teacher / 更大模型；④ FFN>320（int8 下 3×32-bit 已用满 32,768 字，需重排 ROM/外挂存储）；⑤ `docs/50` E0–E7：E1/E2 已测（§14.1）、v22 流水化已做（§14.3）、**E6 双缓冲已做（v23，§15）**；**E5 4-token prefill、E7 合并、LM Head 流水（约再 −8%）未做**；16-lane int4 在 int8 口径下不适用；⑦ 板级采样温度复核（v21 沿用 v18 shift 11/12，tb/板已一致） | — | 留给下一轮，按需授权 | `docs/50_technique.md`、`docs/65` §3.6 |", "90 未执行")
# 台账新行（插在 row 40 之后）
row40 = "| 40 | v22 上板复核 + E1/E2（12/16 09:42–09:45） | JTAG 5 prompt 贪心 48 + 采样；COM11 10 prompt×2 | **5/5×48/48**、采样=tb RUN1/RUN3；CYCLES ×1.73–1.78；**TTFT(12)=15.914 ms（2.76×）、TPOT(12)=3.404 ms（1.68×）、e2e 175.925 ms（272.8 tok/s，1.78×）** | **采纳（生产 v22）** | §14.4、`results/hw_v22_all.log`、`results/hw_measure_v22.*` |"
newrows = row40 + "\n" + "\n".join([
 "| 41 | 实验 B / v23：E6 双缓冲（12/16 11:20–11:46） | `rtl/gemm_row.sv` 行缓冲乒乓（loader/runner 并行）+ 单环 `t`；tb 期望公式改为 `nt==1: (2nr+1)E+4`、`nt≥2: 2E+nr·nt(E+4)` | tb_gemm_row 144/144 cycles 3392→**2192**、tb_gemm_simple 16/16 128→**100**、tb_model E2E PASS（总拍 1,538,585）；首轮 tb_axil 仅 CYCLES 合理区间下界（0.5M）被新速度打破（实测 483,959）→ 放宽 0.35M；全量 **10/10 ALL PASS** | **采纳为 v23** | §15.2、`results/exp/deploy_v23_sim.log` |",
 "| 42 | 周期归因（v23，12/16 11:44–11:46） | `run_cycles.ps1` → `results/exp/cycles_summary_v23.txt` | prefill(12) **714,553**（2,191,897→795,673→714,553）；decode **117,720**/tok（283,248→166,896→117,720）；构成：GEMM 82,430（70.0%）、**LM Head 25,650（21.8%，仍 3 拍/组未流水）**、attn 6,533、SwiGLU 1,682、norm 565、rope 122、emb/res/copy ~602、misc 136 | 定位 LM Head 为下一可省项（~8%） | §15.3、`results/cycles_hist.log` |",
 "| 43 | v23 构建（12/16 11:48:37–12:03:44） | `bd.tcl -tclargs bitstream` | exit 0 / **15m07s**；post-synth WNS **+5.819**；**WNS +2.691 / WHS +0.058**（TNS/THS 0，0 违规，21,010 端点）；LUT **14,197**（26.69%）、FF 5,601、BRAM **116.5/140**、DSP 36；bit `A3B3BEAE…AC76`、xsa `D6BEF320…186D` | **采纳** | §15.4、`docs/20` §12、`results/bd_vivado_v23.log`、`results/exp/int8_v23_synth/` |",
 "| 44 | v23 上板 + E1/E2（12/16 12:04–12:10） | JTAG 5 prompt 贪心 48 + 采样；COM11 10 prompt×2 | **5/5×48/48** 逐 token；T=1 连跑 3 次一致；CYCLES 5,944,809–6,403,425（v22 ×1.37–1.40、v21 ×2.42–2.45）；**TTFT(12)=14.291 ms、TPOT(12)=2.420 ms、e2e 128.077 ms / 374.7 tok/s**；NP32 TTFT 38.273 / TPOT 2.487（402.0 tok/s） | **采纳（生产 v23）** | §15.4、`results/hw_v23_all.log`、`results/hw_measure_v23.*` |",
 "| 45 | `sample1_again` 丢 4 token 排查（12/16 12:08–12:10） | 同配置 T=1 连跑 3 次（`results/_v23_sample_retest.tcl`） | **3/3 全 48 token 逐位一致**（`sample1_a/b/c`，CYCLES 同 6,201,181）；`again` 那次 44 token、中间连续缺 4 个 = JTAG 读循环瞬态伪影，非 RTL/采样问题 | 记为读伪影，不改 RTL | §15.5、`results/exp/v23_sample_retest.log` |",
 "| 46 | v23 文档与账（12/16 12:10–12:40） | README / 50 / 90 / 20 / 30 / `hw_measure.csv` | 全部数字实测；`hw_measure.csv` 追加 v23 行 11 条；`cycles_summary_v23.txt`、`int8_v23_synth/` 归档 | 采纳 | 本节、`docs/20` §12、`docs/30` §14 |",
]) + "\n"
s = rep(s, row40 + "\n", newrows, "90 row40")
# §15 追加在文件末尾
sec15 = """

---

## 15. v23：E6 双缓冲/预取（12/16 11:20–12:15）：decode 1.42×，48-token e2e 128 ms / 374.7 tok/s

**一句话**：v22 之后 decode 变 load-bound（K=128 行 load 32 拍 vs run 20 拍）。本实验给 `gemm_row` 加**行缓冲乒乓双缓冲**，让 loader 预取下一行与 runner 计算当前行并行 → **prefill 1.11×、decode 1.42×**（v21→v23 累计 **prefill 3.07×、decode 2.41×**），板级 48-token e2e **128.077 ms（374.7 tok/s）**。整数语义与协议/权重/固件/golden 全不变，回退只需换 bit。

### 15.1 设计（load/run 对齐）

- v22 后每行：先 load 该行 E 个 64-bit 字（E 拍），再逐组 run（nt=1 时 E+4 拍）——同一份行缓冲，load 下一行必须等 run 用完 → 串行。
- v23：两块行缓冲乒乓；loader 在 runner 干当前行时预取下一行（`ld_arm`/`rdy_cnt`）；runner 用单环 `t`（发地址 / 乘 / 累加 / 写回 在同环错拍）。行模型：
  **nt=1 → `(2nr+1)E+4` 拍/块**；**nt≥2 → `2E+nr·nt(E+4)` 拍/块**（每块省 `(nr−1)·2E` 拍启动）。
  K=128 行：**32 拍/行**（load 32 = run 32 完全重叠）；K=320 行：80 拍/行；decode 每 token 的 GEMM+LM 从 166,896 → 117,720。
- 改动文件：`rtl/gemm_row.sv`（唯一 RTL 改动）；`tb/tb_gemm_row.sv`、`tb/tb_gemm_simple.sv` 期望公式同步；`tb/tb_axil.sv` 仅调 CYCLES 合理区间下界（0.5M→0.35M）。
- 未改：sched / tess_top / tess_axil / 权重 / mem / params / 固件 / golden。**LM Head 仍走 sched 内独立的 3 拍/组循环**（未走 gemm_row），因此 v22/v23 都没动它（见 §15.3）。

### 15.2 仿真（12/16 11:40–11:50，`results/exp/deploy_v23_sim.log`）→ **10/10 ALL PASS**

- `tb_gemm_row` 144/144（cycles 3392→**2192**）、`tb_gemm_simple` 16/16（cycles 128→**100**）、`tb_model` E2E 8 步×512 logits 逐值（总拍 **1,538,585**，step0 prefill 714,553）、`tb_axil` 113/113（CYCLES=483,959）、`tb_sample` 7/7、`tb_norm` 71/71、`tb_kv` 2048/2048、`tb_lcd_text` 16/16、`tb_softmax` 16/16、`tb_uart` 5/5。
- 首轮唯一失败：`tb_axil` 的 `CYCLES in sane range (0.5M..4M)` —— 速度提升后 NGEN=2/NP=6 只有 483,959 拍（v22 约 64 万）→ 下界放宽到 0.35M（注释写明只防"明显没跑"）。其余 9 tb 一次过。

### 15.3 周期归因（`results/exp/cycles_summary_v23.txt`、`results/cycles_hist.log`）

| 指标 | v21 | v22 | **v23** | v23/v22 |
|---|---|---|---|---|
| prefill(12) 总拍 | 2,191,897 | 795,673 | **714,553** | **1.11×** |
| decode 平均 拍/token | 283,248 | 166,896 | **117,720** | **1.42×** |

- prefill 714,553 构成：GEMM **596,790（83.5%）**、LM Head 25,650（3.6%）、attn 58,288（8.2%）、SwiGLU 20,162（2.8%）、norm 5,493、rope 1,442、emb/res/copy 6,586。
- decode 117,720 构成：GEMM **82,430（70.0%）**、**LM Head 25,650（21.8%，未流水）**、attn 6,533（5.5%）、SwiGLU 1,682、norm 565、rope 122、emb/res/copy 602、misc 136。
- prefill 增益只有 1.11× 的原因：prefill nt=12 时 v22 的行模型已把 load 摊销（`nr(2E+nt(E+4))` vs v23 的 `2E+nr·nt(E+4)`，只省每块启动的 (nr−1)·2E 拍）；decode 才是主要受益者（每行 52→32 拍）。
- prefill 每 token 边际成本 = **59,904 拍** = K=128 行 (1,920+512)×20 + K=320 行 256×44；权重流下限 49,216 拍 → 59,904/49,216 = **1.22×**。
- decode 剩余可省：**LM Head 25,650 拍/ token（21.8%）** 是 3 拍/组的独立循环，流水化后约 −8%（→ ~108k 拍/token ≈ 455 tok/s）；再往下是 E5。

### 15.4 上板验收（12/16 12:04–12:10，全部实测）

- 构建（`results/bd_vivado_v23.log`，11:48:37→12:03:44，exit 0）：post-synth WNS **+5.819 ns**；post-impl **WNS +2.691 / WHS +0.058**（TNS/THS 0，0 违规，21,010 端点）；LUT **14,197（26.69%）**、FF 5,601、BRAM **116.5/140（83.21%）**、DSP 36；15m07s（synth 6m38s + place 1m13s + route 1m38s + bitstream 0m35s）。
- 产物：`prj/tessera_ps/tessera_ps_v23.bit`（4,045,674 B，SHA256 `A3B3BEAEC25665F7D60BA2B0363213A0122EFE0317CB293D49C69B03937AAC76`）、`tessera_ps_v23.xsa`（`D6BEF320…186D`）；v22/v21/... 保留；**ELF 未变**（`tess_app.elf` sha256 `48FE74B1…AF145`）。
- JTAG（`_program_v23.tcl` → `_v23_board_all.tcl` → `_v23_verify_board.py` OK；`results/hw_v23_all.log`）：贪心 **5/5 × 48/48** 逐 token 一致（v21 golden）；采样 T=1 连跑 3 次一致、前 8 `[108,95,207,68,187,92,149,66]`，T=2 前 8 `[135,27,2,39,119,201,226,79]` = `tb_sample` RUN1/RUN3。
- CYCLES（同 prompt 同 ELF）：`tessera!`(5)+48 **5,944,809**（v22 8,337,201 → 1.40×；v21 14,387,505 → 2.42×）；`First:\\n\\n`/`ROMEO:`(6)+48 **6,009,825**（8,402,217 → 1.40×）；`zzzzzzzz`(8)+48 **6,140,337**（8,532,729 → 1.39×）；`It was…`(12)+48 **6,403,425**（8,795,817 → 1.37×；v21 15,660,585 → 2.45×）。
- 串口 COM11（`run_e1e2_v23.ps1`，10 prompt×2；`results/hw_measure_v23.{csv,log}`，两遍逐位一致）**TTFT/TPOT (ms)**：NP1(a) 3.471/2.376、NP1(ab) 3.471/2.587、NP2 3.470/2.373、NP3 3.932/2.390、NP6 7.355/2.400、NP8 9.653/2.407、NP11 13.127/2.417、NP12 14.291/2.420、NP21 24.919/2.450、NP32 38.273/2.487。
- 拟合：NP≥3 时 **TTFT ≈ 0.38 ms + 1.18 ms×NP**（≈59k 拍/token，与 tb 59,904 吻合）；**TPOT ≈ 2.38 ms + 3.5 µs×NP**（≈172 拍/上下文 token = tb 160 + 固件）；NP≤2 的 TTFT 被 ~3.47 ms 固定开销（固件/启动）封底，不能用于斜率拟合（v22 同值）。
- `[perf]`：NP12 `TTFT=14.291 TPOT=2.420 decode=413.0 tok/s e2e=374.7 tok/s (48 tok, 128.077ms)`；NP32 `decode=402.0 e2e=309.3 (155.180ms)`；NP1 `decode=420.7 e2e=408.1 (117.614ms)`。
- 与 v22 同测对比：prefill(12) 15.914→**14.291 ms（1.11×）**；decode(12) 3.404→**2.420 ms（1.41×）**；48-token e2e 175.925→**128.077 ms（1.37×；272.8→374.7 tok/s）**；NP1 e2e 161.584→117.614 ms（297.0→408.1 tok/s）。

### 15.5 一次采样"不一致"的排查（`sample1_again` 丢 4 token）

- 现象：`_v23_board_all.tcl` 里 T=1 跑两次，第一次 48 token，第二次 n=44 且从第 17 个起不同。
- 排查：同配置另跑 3 次（`results/_v23_sample_retest.tcl` → `results/exp/v23_sample_retest.log`）→ **3/3 全 48 token 逐位一致**，与第一次完全相同、前 8 与 `tb_sample` RUN1 一致，CYCLES 每次相同（6,201,181）。
- 结论：不是 RTL/采样问题，是 JTAG 读循环的瞬态伪影（丢的是连续 4 个 token，读循环某次 `mrd` 把非空读成空）；RTL 端 token 流由 `tbis/present` 决定，不存在丢失。记录在此以免以后误判为回归。

### 15.6 结论、决策与遗留

- **决策**：v23 采纳为生产（v23 bit + v21 ELF；仅 `gemm_row` 双缓冲；回退换回 v22 bit 即可）。
- 判读：① decode 从 load-bound 回到 load/run 平衡（K=128 行 32 = 32）；② prefill 1.11× 符合"预填已摊销 load"的预期；③ 下一步按收益排序：**LM Head 流水**（~8%，改 `sched` 的 S_M4/S_M4C/S_M4B，与 gemm_row 同型、风险低，需同步 tb 拍数）→ **E5 4-token prefill**（prefill 再 ~2.5–3×，需改 amem 布局/多累加器，工作量大）→ E7 合并；FFN>320 仍被 ROM 限制。
- 复现：`pwsh -File results\\exp\\run_cycles.ps1`（归因）→ `pwsh -File scripts\\sim.ps1`（10 tb）→ `scripts\\bd.tcl -tclargs bitstream`（~15 min）→ `_program_v23.tcl` → `_v23_board_all.tcl` + `_v23_verify_board.py` → `run_e1e2_v23.ps1 -Port COM11`（先确认固件在跑）。
"""
if not s.endswith("\n"): s += "\n"
s += sec15
wr(p, s); print("docs/90 ok")

# ============================== docs/20 ==============================
p = "docs/20_verify.md"; s = rd(p)
sec = """

## 12. v23（gemm_row 双缓冲，decode 418 tok/s）构建与上板（12/16 11:48–12:10，生产）

- 改动：仅 `rtl/gemm_row.sv` 行缓冲乒乓双缓冲 + 单环 `t` 流水；`tb_gemm_row`/`tb_gemm_simple` 期望公式同步；`tb_axil` 仅调整 CYCLES 合理区间（下界 0.5M→0.35M）；整数语义/协议/权重/固件/golden 全不变（v21 ELF 继续用）。
- 仿真：`scripts/sim.ps1` → **10 tb ALL PASS**（`results/exp/deploy_v23_sim.log`；tb_gemm_row 144/144 cycles=2192、tb_gemm_simple 16/16 cycles=100、tb_model E2E 8 步×512 logits 逐值总拍 1,538,585、tb_axil 113/113（CYCLES=483,959）、tb_sample 金标过）。
- 构建（`results/bd_vivado_v23.log`，11:48:37→12:03:44，exit 0，0 error）：post-synth WNS **+5.819 ns**；post-impl **WNS +2.691 ns / WHS +0.058 ns**（TNS/THS 0，0 失败端点；21,010 端点）；LUT **14,197（26.69%）**、FF 5,601、BRAM **116.5/140（83.21%；116 RAMB36 + 1 RAMB18）**、DSP 36；耗时 15m07s（synth 6m38s + place 1m13s + route 1m38s + bitstream 0m35s）。报告归档 `results/exp/int8_v23_synth/`、`results/synth_ps/`。
- 产物：`prj/tessera_ps/tessera_ps_v23.bit`（4,045,674 B，SHA256 `A3B3BEAEC25665F7D60BA2B0363213A0122EFE0317CB293D49C69B03937AAC76`）；`tessera_ps_v23.xsa`（1,183,557 B，SHA256 `D6BEF3204270B5C109B92DBB6EE1E233736A57848B0E438D324AE22D00C4186D`）；v22/v21/... 保留。
- 上板（`_program_v23.tcl` → `_v23_board_all.tcl` → `_v23_verify_board.py`；`results/hw_v23_all.log`）：**5/5 prompt 贪心 48/48** 逐 token 对 v21 golden；采样 T=1 连跑 3 次一致、T=1/T=2 前 8 = `tb_sample` RUN1/RUN3；`CYCLES`：`tessera!`+48 **5,944,809**、`First:\\n\\n`/`ROMEO:`+48 **6,009,825**、`zzzzzzzz`+48 **6,140,337**、`It was…`+48 **6,403,425**（v22 ×1.37–1.40；v21 ×2.42–2.45）。
- 串口（COM11，`run_e1e2_v23.ps1`，`results/hw_measure_v23.{csv,log}`，两遍逐位一致）：TTFT(12)=**14.291 ms**、TPOT(12)=**2.420 ms**、decode 413.0 tok/s、48-token e2e **128.077 ms（374.7 tok/s）**；NP32 TPOT 2.487 ms（402.0 tok/s）；拟合（NP≥3）TTFT ≈ 0.4 ms + 1.18 ms×NP、TPOT ≈ 2.38 ms + 3.5 µs×NP；NP≤2 的 TTFT 被固件 ~3.47 ms 固定开销封底。E1/E2 与 v22 对比见 `docs/90` §15.4。
- 坑：`_v23_board_all.tcl` 同 v22（`rst -system` + 只 `fpga`/`ps7_init`，不 `dow`/`con`）→ 跑完固件停；测串口前先跑 `_program_v23.tcl`。另：`sample1_again` 那次丢 4 token 是 JTAG 读循环瞬态（同配置重测 3/3 一致，`results/exp/v23_sample_retest.log`），非 RTL 问题。
- 回退：v22 = `prj/tessera_ps/tessera_ps_v22.bit` + 同一 ELF；v21 = `tessera_ps_v21.bit` + 同一 ELF。
"""
if not s.endswith("\n"): s += "\n"
s += sec
wr(p, s); print("docs/20 ok")

# ============================== docs/30 ==============================
p = "docs/30_build.md"; s = rd(p)
sec = """

## 14. v23（gemm_row 双缓冲）构建 / 烧录 / E1-E2 复测（12/16 11:48–12:10）

- 只需改 `rtl/gemm_row.sv`（+ tb 期望公式）；工具链/权重/固件均不动。
- 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb，`results/exp/deploy_v23_sim.log`）。
- 出 bit：`vivado -mode batch -source scripts\\bd.tcl -log results\\bd_vivado_v23.log -journal results\\bd_vivado_v23.jou -tclargs bitstream`（15m07s，12/16 11:48:37→12:03:44）→ 归档 `prj/tessera_ps/tessera_ps_v23.bit`（`A3B3BEAE…AC76`）、`tessera_ps_v23.xsa`；实测 **WNS +2.691 / WHS +0.058**、LUT 14,197、BRAM 116.5/140。
- 烧录：`xsdb.bat results\\_program_v23.tcl`（`fpga -file` v23 bit + 下 v21 ELF + `con`）。
- JTAG 复核：`xsdb.bat results\\_v23_board_all.tcl` → `python results\\_v23_verify_board.py`（`results/hw_v23_all.log`：5/5 greedy 48/48 + 采样 T1/T2）；采样异常排查见 `results\\_v23_sample_retest.tcl`（`results/exp/v23_sample_retest.log`）。
- 串口 E1/E2（COM11）：先 `xsdb.bat results\\_program_v23.tcl` 再 `pwsh -File results\\exp\\run_e1e2_v23.ps1 -Port COM11` → `results/hw_measure_v23.{csv,log}`（两遍逐位一致）。
- 实测：`ROMEO:`+48 6,009,825 拍（v22 8,402,217）；TTFT(12) 14.291 ms、TPOT(12) 2.420 ms、decode 413.0 tok/s、e2e 128.077 ms（374.7 tok/s）；NP32 TTFT 38.273 ms、TPOT 2.487 ms（decode 402.0 tok/s）。
- 回退：v22 = `tessera_ps_v22.bit` + 同一 ELF；v21 = `tessera_ps_v21.bit` + 同一 ELF。
"""
if not s.endswith("\n"): s += "\n"
s += sec
wr(p, s); print("docs/30 ok")
print("ALL DOCS PATCHED")
