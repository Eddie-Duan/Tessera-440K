# -*- coding: utf-8 -*-
"""v26 上板验收 + 安静固件：更新 README / docs/90 / docs/20 / docs/30 / docs/50（幂等：找不到锚点会报错）。"""
import io, os, sys

def load(p):
    return io.open(p, encoding="utf-8").read()

def save(p, s):
    tmp = p + ".tmp"
    io.open(tmp, "w", encoding="utf-8", newline="\n").write(s)
    os.replace(tmp, p)

def rep(s, old, new, tag):
    assert old in s, "MISS: " + tag
    return s.replace(old, new, 1)

# ------------------------------------------------------------------ README
p = "README.md"; s = load(p)
lines = s.split("\n")
def repl_line(pred, new, tag):
    idx = [i for i, ln in enumerate(lines) if pred(ln)]
    assert len(idx) == 1, "line match %s -> %d" % (tag, len(idx))
    lines[idx[0]] = new

repl_line(lambda l: l.startswith("## 0. 当前状态"),
  "## 0. 当前状态（2026-12-16，v26 = v25 + softmax_row 三遍流水：仿真+构建+**上板**全部通过；板级 v26：decode **456 tok/s**、prefill(12) **4.89 ms**、48-token e2e(ItWas) **109.6 ms / 437.8 tok/s**；固件默认安静模式 `TESS_TOK_LOG=0`）", "readme-hdr")

repl_line(lambda l: l.startswith("| **v26（12/16 14:44，softmax_row 三遍流水）** |"),
  "| **v26（12/16 14:44，softmax_row 三遍流水）** | 仿真 **10/10 ALL PASS**（tb_model 8 步总拍 **1,001,121**，v25 1,028,481 → −2.7%，logits 逐值不变；tb_softmax 16/16 **cycles=200**（v25 272））；构建 post-synth WNS **+6.185**、impl **WNS +2.719 / WHS +0.052**（0 违例）、LUT 16810、FF 6262、BRAM 116.5/140、DSP 42；bit `results/bit_v26/tessera_ps_v26.bit`（4045674 B，SHA256 `FB0C296D…281CE1F3`）；**上板 ✅**（15:17 重连；5/5 贪心 48/48、T1 两次一致、T1/T2=`tb_sample` RUN1/RUN3；`results/hw_v26_all.log`、`_v26_verify_board.py` ALL OK）；拍数 5.31–6.06M（v24 的 −8.0~8.1%）；TTFT(12) **4.890 ms**、TPOT **2.191–2.294 ms**、48-token e2e **105.1–121.2 ms**（456.6–395.8 tok/s，`results/hw_measure_v26.*`）；**固件默认安静**（`TESS_TOK_LOG 0`，新 ELF 286,232 B `ACC60341…AB17`，旧 `results/fw/_tess_app_v21.elf`）；`docs/90` §18.4/§18.6、`docs/20` §15、`docs/30` §16、`results/fw/v26_quiet_report.md` |", "readme-v26")

repl_line(lambda l: l.startswith("| **板上逐 token 对拍** |"),
  "| **板上逐 token 对拍** | ✅ **通过**（v26：`results/bit_v26/tessera_ps_v26.bit`，4,045,674 B，SHA256 `FB0C296D…281CE1F3`；greedy 5/5 48/48 + 采样 + E1/E2，`results/hw_v26_all.log`；v24 对照 `results/hw_v24_all.log`。v21–v26 权重/协议/固件/golden 完全相同，回退只换 bit。**注意**：v16–v23 的 bit/xsa 在 12/16 12:32 重建 `prj/tessera_ps` 时被误删（gitignore 无备份），v24 起统一归档 `results/bit_vN/`，v23 可由 commit `106a9cc` 的 RTL 重建；详见 `docs/90` §16.4） |", "readme-board")

repl_line(lambda l: l.startswith("| **吞吐实测（v24，50 MHz）** |"),
  "| **吞吐实测（v26，50 MHz，安静固件）** | E1/E2（COM11，10 prompt×2，两遍逐位一致）：NP=12：TTFT **4.890 ms**（v24 5.400；v21 43.838 的 **8.96×**）、TPOT **2.228 ms**、48-token e2e **109.616 ms / 437.8 tok/s**；NP=32：TTFT 13.397、TPOT 2.294、e2e 121.244 ms / 395.8；NP=1：TTFT 2.112、TPOT 2.191（decode 456.2 tok/s）、e2e 105.122 ms / 456.6；拟合：**TTFT ≈ 0.425 ms×NP − 0.21 ms**、**TPOT ≈ 2.19 ms + 3.3 µs×NP**（NP≥8）；e2e ≈ `[5] cycles`/50 MHz（差 <0.01 ms）。旧打印口径留 `results/hw_measure_v26_verbose.*`（`[tok]` 打印 2.3–2.6 ms/token 曾是 v26 墙钟瓶颈，`docs/90` §18.6） |", "readme-perf")

repl_line(lambda l: l.startswith("| 拍数（50 MHz，v24） |"),
  "| 拍数（50 MHz，v26） | `tessera!`(5)+48 = **5,312,001**、`First:\\n\\n`/`ROMEO:`(6)+48 = **5,326,401**、`zzzzzzzz`(8)+48 = **5,372,385**、`It was…`(12)+48 = **5,480,721**（v24 的 0.920–0.924×）；采样 T1 = 5,433,229 / T2 = 5,432,865；prefill 每 token **20,376 拍**、decode ≈ **108.1k 拍/token**（2.16 ms）；v24 对照：prefill 22,498 拍/token、decode 117,720 拍/token |", "readme-cycles")

repl_line(lambda l: l.startswith("| **已知限制（仍在）** |"),
  "| **已知限制（仍在）** | ① 吞吐：decode 108.1k 拍/token = GEMM 76.3% + LM Head 16.2% + attn 4.7% + 其余 3.8%；GEMM 已到 32-bit 权重口下限 98,432 的 90%，下一台阶是 **C 64-bit 权重口**（decode 1.57×，`docs/50` §9）；prefill 每 token 20,376 拍（GEMM 12,685 + attn 3,417 + LM 1,455 + SwiGLU 1,680 + 其余 ~1,140）；② FFN 仍 320（int8 3×32-bit ROM 每组 32,768 字已满，加宽即 96→128 块）；③ 生成文本弱/循环（44 万参数上限）；④ byte-on-corpus_v2 归因对照未做；⑤ v16–v23 bit 存档误删（见上）；⑥ 串口逐 token `[tok]` 打印默认关（`TESS_TOK_LOG 0`），要取证时改 1 重编 |", "readme-limit")

repl_line(lambda l: l.startswith("3. 上板（BOOT MODE=JTAG）："),
  "3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v26.tcl`（烧 `results/bit_v26/tessera_ps_v26.bit` + `prj/vitis_gui/tess_app/Debug/tess_app.elf`）→ `xsdb.bat results\\_v26_board_all.tcl`（5 prompt 贪心 48 + T=1 两次 + T=2；`python results\\_v26_verify_board.py` 校验）→ 对 `results/vectors/golden_board_prompts.json`/`results/fw/v21_report.md`；串口 COM11：`pwsh -File results\\exp\\run_e1e2_v26.ps1 -Port COM11`（**先确保固件在跑**：`_vNN_board_all.tcl` 结尾 ARM 是停的，测串口前重跑 `_program_vNN.tcl`）；固件重编（改 `sw/tess_main.c` 后）：先拷到 `prj/vitis_gui/tess_app/src/`，PATH 加 Vitis gcc+make（见 `sw/tess_main.c` 顶部注释）→ `cd prj\\vitis_gui\\tess_app\\Debug; make all`（日志 `results/fw/build_v26_quiet.log`）", "readme-repro3")

s = "\n".join(lines)
s = rep(s, "results/exp/int8_v26_synth/`", "results/exp/int8_v26_synth/`、`results/fw/v26_quiet_report.md`、`results/hw_measure_v26.*`", "readme-repro4")
save(p, s); print("README ok")

# ------------------------------------------------------------------ docs/90
p = "docs/90_experiment_report.md"; s = load(p)

old184 = """### 18.4 上板：**待板卡重连**
"""
i = s.index(old184)
j = s.index("### 18.5 结论 / 决策", i)
new184 = """### 18.4 上板验收 + 打印瓶颈 + 固件安静模式（12/16 15:17–15:35）

- 15:17 用户重连 JTAG：ports `[COM11, COM14]`、PnP 出现 CH340×2 + USB Serial Converter(FT2232)；`xsdb.bat results\\_program_v26.tcl` → BIT OK / ELF OK / RUN → `xsdb.bat results\\_v26_board_all.tcl` → `results/hw_v26_all.log`：**greedy 5/5 48/48**、**采样 T=1 连跑 2 次逐位一致**、T1/T2 前 8 = `[108,95,207,68,187,92,149,66]` / `[135,27,2,39,119,201,226,79]` = `tb_sample` RUN1/RUN3；`python results\\_v26_verify_board.py` → **ALL OK**。
- 拍数（`[5] done` 的 PL 计数器，50 MHz）：`tessera!`(5)+48 = **5,312,001**、`First:\\n\\n`/`ROMEO:`(6)+48 = **5,326,401**、`zzzzzzzz`(8)+48 = **5,372,385**、`It was…`(12)+48 = **5,480,721**、T1 5,433,229 / T2 5,432,865；相对 v24（5,780,049 / 5,795,889 / 5,844,753 / 5,958,849 / 5,905,597 / 5,905,233）**−8.0%~−8.1%**，与仿真（−6.6% prefill / −1.3% decode）一致。
- **打印瓶颈发现**：首次用 v21 固件（逐 token 打印 `[tok]`）测 v26 时：TTFT 被 `[4] start` 打印（在 `t_start` 之后）压到 **3.47 ms 地板**；TPOT 2.29–2.59 ms、e2e 111–128 ms——**与 v24 几乎相同**，而 `[5]` 拍数明明降了 8%。归因：`tok_drain()` 每 token 一行 `[tok] …`（26–32 字符）× 阻塞 UART 86.8 µs/字符 ≈ **2.3–2.6 ms/token**；v24 时 打印≈计算（2.42 vs 2.354 ms）临界，v26 起计算 2.16 ms < 打印 → **墙钟被打印限制**。旁证：v24 口径下 P1_a 与 P2_ab（同 NP=1、同 cycles 5,256,001）e2e 不同（117.6 vs 127.7 ms）；v26 ItWas 计算 e2e = 5,480,721/50k = 109.61 ms 而打印口径测得 116.48 ms。
- **修复**（`sw/tess_main.c`）：① 新增 `#define TESS_TOK_LOG 0`，`#if` 包住逐 token `[tok]` 打印（调试改 1）；② `[4] start` 打印移到 `XTime_GetTime(&t_start)` 之前（用 `TESS_GEN_CTRL` 常量）；③ 同步 `prj/vitis_gui/tess_app/src/tess_main.c` 后无头重编 `make all`（0 error，`results/fw/build_v26_quiet.log`）。新 ELF：**286,232 B**，SHA256 `ACC60341EFEA90E1877F23BF997A702B37D03EFD7A6F9C45858DF8B8E362AB17`（旧版备份 `results/fw/_tess_app_v21.elf`，286,244 B）；`results/elf/tess_app.elf` 已同步。
- 重测（`results/exp/run_e1e2_v26.ps1 -Port COM11` → `results/hw_measure_v26.{csv,log}`；旧口径留 `hw_measure_v26_verbose.*`）：

| prompt | NP | TTFT ms | TPOT ms | e2e ms (48 tok) | e2e tok/s | [5] cycles |
|---|---|---|---|---|---|---|
| a / ab | 1 | 2.112 / 2.113 | 2.191 | 105.122 | 456.6 | 5,256,001 |
| abc | 2 | 2.232 | 2.194 | 105.397 | 455.4 | 5,269,761 |
| abcd | 3 | 2.354 | 2.198 | 105.675 | 454.2 | 5,283,681 |
| ROMEO: | 6 | 2.740 | 2.208 | 106.530 | 450.5 | 5,326,401 |
| zzzzzzzz | 8 | 3.348 | 2.214 | 107.449 | 446.7 | 5,372,385 |
| the×10 | 11 | 4.500 | 2.224 | 109.069 | 440.0 | 5,453,385 |
| ItWas | 12 | 4.890 | 2.228 | 109.616 | 437.8 | 5,480,721 |
| the×20 | 21 | 8.554 | 2.258 | 114.684 | 418.5 | 5,734,137 |
| the×32 | 32 | 13.397 | 2.294 | 121.244 | 395.8 | 6,062,097 |

- 现在 e2e ≈ `[5] cycles`/50 MHz（差 <0.01 ms）、TPOT ≈ cycles/47；`results/hw_measure.csv` 已并入 v26 安静口径 21 行（total 65；并给 v24 行加注"v21 固件口径，含打印开销"）。
- 结论：**v26 真实吞吐 = decode 456 tok/s（NP=1）→ 396 tok/s（NP=32）；e2e(ItWas, 48 tok) 109.6 ms**（v24 真实计算 e2e 也 ≈117.7 ms，其"119.2 ms"是打印封顶；v26 相对 v24 实际快 ~7%）。**墙钟瓶颈从计算变成 UART 打印**，默认改安静模式；需要逐 token 取证时 `TESS_TOK_LOG 1` 重编。

"""
s = s[:i] + new184 + s[j:]

s = rep(s, "- 采纳为生产候选（仿真+构建通过；**上板验收待板卡重连**）。",
           "- **v26 已上板验收通过，采纳为生产**（仿真 10/10 + 构建 + 板级 48/48×5 + 采样 + E1/E2；相对 v24 实测快 ~7%，拍数 −8.0~8.1%）。", "90-185")
# 台账
old61 = "| 61 | v26 上板 + 串口 E1/E2（12/16 —） |"
lines = s.split("\n")
idx = [k for k, l in enumerate(lines) if l.startswith("| 61 | v26 上板")]
assert len(idx) == 1, idx
lines[idx[0]] = "| 61 | v26 上板 + 串口 E1/E2（12/16 15:17–15:35） | 板卡重连；`_program_v26.tcl` + `_v26_board_all.tcl` + `_v26_verify_board.py`；`run_e1e2_v26.ps1`（安静固件） | ✅ 5/5 贪心 48/48、T1 两次一致、T1/T2=RUN1/RUN3；拍数 5.31–6.06M（−8.0~8.1%）；TTFT(12)=4.890 ms、TPOT 2.19–2.29 ms、e2e 105–121 ms | 通过 | `docs/90` §18.4/§18.6、`results/hw_v26_all.log` |"
idx2 = [k for k, l in enumerate(lines) if l.startswith("| — | **未执行/未做** |")]
assert len(idx2) == 1, idx2
newrows = [
 "| 62 | 打印瓶颈发现 + 固件安静模式（12/16 15:25–15:35） | `sw/tess_main.c`（`TESS_TOK_LOG 0`、`[4] start` 移到 t_start 前）→ 无头重编 `make all` | exit 0；新 ELF 286,232 B / `ACC60341…AB17`（旧 `results/fw/_tess_app_v21.elf`）；`[tok]` 行默认关闭 | 已采纳（默认安静） | `docs/90` §18.4、`results/fw/v26_quiet_report.md`、`results/fw/build_v26_quiet.log` |",
 "| 63 | hw_measure.csv 并入 v26 安静口径（12/16 15:35） | `results/exp/_merge_hw_measure_v26q.py` | +21 行（total 65）；v24 E0 行加注「v21 固件口径」 | 完成 | `results/hw_measure.csv` |",
]
lines[idx2[0]:idx2[0]] = newrows
s = "\n".join(lines)
save(p, s); print("docs/90 ok")

# ------------------------------------------------------------------ docs/20
p = "docs/20_verify.md"; s = load(p)
s = rep(s, "## 15. v26（softmax_row 三遍流水）构建（12/16 14:14–14:44；生产候选，上板待板卡重连）",
           "## 15. v26（softmax_row 三遍流水）构建 + 上板验收（12/16 14:14–15:35；生产）", "20-15hdr")
old = "- **上板：未做**——本机仍无 COM/FTDI、`xsdb` `no targets`（板卡 USB 断开），板仍 v24；v26 与 v24/v25 权重/协议/固件/golden 完全相同 → 回退只换 bit。\n- 重连后验收：`xsdb.bat results\\_program_v26.tcl` → `xsdb.bat results\\_v26_board_all.tcl` → `python results\\_v26_verify_board.py`（期望 5/5 贪心 48/48 + 采样 T1/T2 同 v24）→ 重跑 `_program_v26.tcl` → `pwsh -File results\\exp\\run_e1e2_v26.ps1 -Port COM11`（预期 TTFT(12) ≈ 4.89 ms、TPOT ≈ 2.16 ms、e2e(NP12) ≈ 107 ms / ~448 tok/s）→ 并入 `results/hw_measure.csv`。"
new = """- **上板 ✅**（12/16 15:17 板卡重连）：`_program_v26.tcl` → `_v26_board_all.tcl` → `_v26_verify_board.py` **ALL OK**（5/5 贪心 48/48、采样 T1 两次一致、T1/T2=tb RUN1/RUN3）；`[5]` 拍数 5,312,001–6,062,097（v24 的 −8.0~8.1%）；COM11 安静固件 E1/E2（`results/hw_measure_v26.*`）：**TTFT(12) 4.890 ms、TPOT 2.191–2.294 ms、48-token e2e 105.1–121.2 ms（456.6–395.8 tok/s）**；e2e ≈ `[5] cycles`/50 MHz。
- **打印瓶颈 + 固件安静模式**（`docs/90` §18.4）：旧固件逐 token 打印 `[tok]`（≈2.3–2.6 ms/token）在 v26 下成为墙钟瓶颈（TTFT 地板 3.47 ms、e2e 111–128 ms）；改为 `TESS_TOK_LOG 0` + `[4] start` 打印移到 `t_start` 前 → 新 ELF 286,232 B `ACC60341…AB17`（`results/fw/v26_quiet_report.md`、`results/fw/build_v26_quiet.log`）。`results/hw_measure.csv` 已并入 v26 行（total 65）。"""
s = rep(s, old, new, "20-15board")
save(p, s); print("docs/20 ok")

# ------------------------------------------------------------------ docs/30
p = "docs/30_build.md"; s = load(p)
s = rep(s, "- 现状：**上板未做**（板卡 USB 断开）；v26 bit/xsa 已归档待烧；板仍 v24。",
           "- 现状（12/16 15:35）：**上板完成**（`_program_v26.tcl` → `_v26_board_all.tcl` → `_v26_verify_board.py` ALL OK；拍数 −8.0~8.1%；E1/E2 见 `docs/20` §15 / `docs/90` §18.4）；固件升级为**安静模式**（`TESS_TOK_LOG 0`）：改 `sw/tess_main.c` → 拷到 `prj/vitis_gui/tess_app/src/` → PATH 加 `D:\\Xilinx\\Vitis\\2020.2\\gnu\\aarch32\\nt\\gcc-arm-none-eabi\\bin;D:\\Xilinx\\Vitis\\2020.2\\gnuwin\\bin` → `cd prj\\vitis_gui\\tess_app\\Debug; make all`（log `results/fw/build_v26_quiet.log`，0 error；新 ELF 286,232 B `ACC60341…AB17`）→ 重烧 `_program_v26.tcl` → `run_e1e2_v26.ps1 -Port COM11`。",
           "30-16")
save(p, s); print("docs/30 ok")

# ------------------------------------------------------------------ docs/50
p = "docs/50_technique.md"; s = load(p)
s = rep(s, "已仿真+构建、上板待重连）；**LM Head 流水已做**（v25：2 拍/切片，decode −8,191 拍/token = −6.9%，已仿真+构建、上板待重连）",
           "已仿真+构建+**上板**：v26 TTFT(12) 4.890 ms、50-token e2e 109.6 ms、decode 456 tok/s）；**LM Head 流水已做**（v25：2 拍/切片，decode −8,191 拍/token = −6.9%，已被 v26 取代）", "50-7")
s = rep(s, "仿真 10/10 + 构建通过（WNS +2.719），上板待板卡重连；",
           "仿真 10/10 + 构建 + **上板通过**（v26 拍数 −8.0~8.1%，TTFT(12) 4.890 ms、TPOT 2.191–2.294 ms、48-token e2e 105–121 ms；固件改安静模式消除 `[tok]` 打印瓶颈，见 `docs/90` §18.4）；", "50-9note")
s = rep(s, "| 已完成（12/16 14:09–14:16；仿真 10/10 + 构建通过；上板待重连） |",
           "| 已完成（12/16 14:09–14:44 + 上板 15:17–15:35；仿真 10/10；构建 WNS +2.719；板级 −8.0~8.1%；`docs/90` §18.4） |", "50-9Arow")
s = rep(s, "**前提纪律**：v25/v26 先上板对拍（板卡重连后）；不变量是整数语义/权重/固件/golden 不变，回退只换 bit（v24→v26 仅 bit 不同）。",
           "**前提纪律**：不变量是整数语义/权重/golden 不变（v26 = v24 的 RTL 子集改动，回退只换 bit）；固件已升级为安静模式（`TESS_TOK_LOG 0`，新 ELF `ACC60341…AB17`），测 E1/E2 必须用这版固件，否则 TPOT/e2e 被 `[tok]` 打印封顶（`docs/90` §18.4）。", "50-9rec")
save(p, s); print("docs/50 ok")

print("ALL DOCS PATCHED")
