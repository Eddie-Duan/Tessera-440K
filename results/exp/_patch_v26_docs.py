# -*- coding: utf-8 -*-
"""v26 文档补丁：README §0 / docs/90 §18 + 台账 / docs/20 §15 / docs/30 §16 / docs/50 §9+§7。
构建数字从 results/exp/_v26_build.json 读取。"""
import io, os, json

ROOT = r"C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
os.chdir(ROOT)
B = json.load(io.open("results/exp/_v26_build.json", encoding="utf-8"))
S = {k: str(v) for k, v in B.items()}


def rd(p):
    return io.open(p, encoding="utf-8").read()


def wr(p, s):
    io.open(p, "w", encoding="utf-8", newline="").write(s)


def rep(s, old, new, tag):
    assert s.count(old) == 1, "anchor not unique/missing: " + tag
    return s.replace(old, new)


# ---------------- README §0 ----------------
README_0 = """## 0. 当前状态（2026-12-16，v26 = v25 + softmax_row 三遍流水：仿真+构建通过、**上板待板卡重连**；板级仍 v24：decode 421 tok/s、prefill(12) 5.4 ms、48-token e2e(NP=12) 119.2 ms / 402.7 tok/s）

| 项 | 状态 |
|---|---|
| **v26（12/16 @TEND@，softmax_row 三遍流水）** | 仿真 **10/10 ALL PASS**（tb_model 8 步总拍 **1,001,121**，v25 1,028,481 → −2.7%，logits 逐值不变；tb_softmax 16/16 **cycles=200**（v25 272））；构建 post-synth WNS **+@SYN@**、impl **WNS +@WNS@ / WHS +@WHS@**（0 违例）、LUT @LUT@、FF @FF@、BRAM @BRAM@/140、DSP @DSP@；bit `results/bit_v26/tessera_ps_v26.bit`（@BITSZ@ B，SHA256 `@BITSHA@`）；**上板待板卡重连**（14:07 复查本机无 COM/FTDI、`xsdb` `no targets`）；周期 prefill(12) **244,506**（v25 261,786，−6.6%）、decode **108,089 拍/token**（v25 109,529，−1.3%）；预期 TTFT(12) ≈ 4.89 ms、TPOT ≈ 2.16 ms、e2e(NP12) ≈ 107 ms / ~448 tok/s；`docs/90` §18、`docs/20` §15、`docs/30` §16 |
| **v25（12/16 13:57，LM Head 2 拍/切片）** | 已被 v26 取代（仅 softmax_row 差异；协议/权重/固件/golden 相同）；仿真 10/10、tb_model 1,028,481、prefill 261,786 / decode 109,529 拍/token；bit `results/bit_v25/tessera_ps_v25.bit`（SHA256 `89C74C33…19893F`）；**未上板**（板卡 USB 断开）；`docs/90` §17 |
| **板上逐 token 对拍** | ✅ **通过**（v24：`results/bit_v24/tessera_ps_v24.bit`，4,045,674 B，SHA256 `B997415E…AF5790AE`；v21–v26 权重/协议/固件/golden 完全相同，回退只换 bit；v25/v26 待板卡重连后烧录复核。**注意**：v16–v23 的 bit/xsa 在 12/16 12:32 重建 `prj/tessera_ps` 时被误删（gitignore 无备份），v24 起统一归档 `results/bit_vN/`，v23 可由 commit `106a9cc` 的 RTL 重建；详见 `docs/90` §16.4） |
| 默认 prompt `It was the best of times, it was`（12 BPE token） | 贪心 48 token = 预期 **48/48**（`[out] , the most most side of fave the mooccertained and side the mootty of so me.  It was a days `） |
| `zzzzzzzz` / `First:\\n\\n` / `ROMEO:` / `tessera!` | 贪心 48 token = golden **48/48**（`tessera!` 贪心首 token=EOS：JTAG 读满 48、串口固件早停）；`results/hw_v24_all.log` 对 `results/vectors/golden_board_prompts.json` |
| **采样** | T=1 连跑 3 次 48 token 逐位一致；T=1/T=2 前 8 = `[108,95,207,68,187,92,149,66]` / `[135,27,2,39,119,201,226,79]` = `tb_sample` RUN1/RUN3；v18 标定 shift 11/12 沿用 |
| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb：tb_axil **113/113**、tb_gemm_row 144/144 **cycles=1412**、tb_gemm_simple 16/16 **cycles=44**、tb_model E2E 8 步 × 512 logits **逐值相等**（总拍 **1,001,121**，v25 1,028,481）、tb_softmax 16/16 **cycles=200**、tb_sample 7/7；`results/exp/deploy_v26_sim.log`） |
| 时序/资源（v26） | 实现后 **WNS +@WNS@ ns / WHS +@WHS@ ns**（post-synth WNS +@SYN@；TNS/THS 0，0 违例；50 MHz 满足）；Slice LUT **@LUT@（@LUTP@%）**、FF @FF@、BRAM **@BRAM@/140（@BRAMP@%）**、DSP @DSP@（`results/bd_vivado_v26.log`；报告副本 `results/exp/int8_v26_synth/`） |
| **v26 改了什么** | 只改 `rtl/softmax_row.sv`（108→约 160 行）：三遍（max / 写回 e / 写回 p）由"每词 3 拍"改为**连续发地址流水**（`iss` 发地址、`q1/q2` 对齐 2 拍读延迟、`prc` 按序处理）；DIV 32 拍不变；每行 176→**86 拍**（2.05×）；整数语义/协议/权重/固件/golden 全不变（v21 ELF 继续用）。`docs/90` §18、`docs/20` §15 |
| **v24 改了什么** | 只改 `rtl/gemm_row.sv` + `rtl/sched.sv` 写口：E5 **行并行 4 行/拍**（quad = n..n+3；4 组 8 路乘积 + 加法树 + int32 累加；4×2 组行缓冲 128×64 bit 分布式 RAM；单拍写 4 字节 `wrdata` 64-bit + `wrsel` 半字节）；K=128 行 32→9 拍/token、K=320 行 80→14 拍/token；整数语义/协议/权重/固件/golden 全不变（v21 ELF 继续用）。`docs/90` §16、`docs/20` §13 |
| **吞吐实测（v24，50 MHz）** | E1/E2 板级（COM11，10 prompt×2，两遍逐位一致）：NP=12：TTFT **5.400 ms**（v23 14.291，**2.65×**；v22 15.914；v21 43.838，**8.12×**）、TPOT **2.420 ms**（同 v23）、48-token e2e **119.186 ms / 402.7 tok/s**（v23 128.077 / 374.7）；NP=32：TTFT **14.482 ms**（v23 38.273，**2.64×**）、TPOT 2.487 ms、e2e **131.390 ms / 365.3 tok/s**（v23 155.180 / 309.3）；NP=1：TTFT 3.471 ms、TPOT 2.376 ms（decode 420.7 tok/s）、e2e 117.614 ms / 408.1 tok/s；拟合（NP≥8）：**TTFT ≈ 3.47 ms 地板 + 0.454 ms×NP**、**TPOT ≈ 2.35 ms + 3.6 µs×NP**；NP≤6 的 3.47 ms 是固件 `[4] start` UART 打印地板；`results/hw_measure_v24.{csv,log}`、`results/hw_measure.csv` |
| 拍数（50 MHz，v24） | `tessera!`(5)+48 = **5,780,049**、`First:\\n\\n`/`ROMEO:`(6)+48 = **5,795,889**、`zzzzzzzz`(8)+48 = **5,844,753**、`It was…`(12)+48 = **5,958,849**（v23 1.03–1.07×；v21 2.49–2.71×）；prefill 每 token **22,498 拍**；decode ≈ **117.7k 拍/token**（2.35 ms → 421 tok/s）；v26 仿真：prefill 每 token **20,376 拍**、decode **108,089 拍/token** |
| **v23 历史（12/16 12:10，双缓冲生产）** | 已被 v24 取代（仅 gemm_row 行并行差异；协议/权重/固件/golden 相同）；bit 已误删（可 `106a9cc` 重建）；`docs/90` §15 |
| **v22 历史（12/16 09:45，流水化生产）** | 已被 v24 取代；`docs/90` §14 |
| **v21 历史（12/16 08:45，BPE 生产）** | 已被 v24 取代；`docs/90` §13 |
| **v20 历史（12/15，int8 字节模型）** | 上板 48/48×3；FFN=320；已被 v21 取代（权重/协议不兼容）；`docs/90` §12 |
| **历史：v16/v18/v19** | v16（int4 权重 43.859/42.784/44.289/43.264）；v18（采样路径 shift 11/12）；v19（FFN=448 int4，BRAM 144.5/140 未出 bit，§10）；BPE 词表实验（int4 格点，bpb +0.74~+0.82，已真上线 §13） |
| **已知限制（仍在）** | ① 吞吐：decode 108.1k 拍/token = GEMM 75.3% + LM Head 16.2% + attn 4.7% + 其余 3.8%；K=128 行 load 32 拍 ≈ run 32 拍已对齐，GEMM 端再压只能靠更宽权重口（C 64-bit）/多 token；prefill 每 token 20,376 拍（GEMM 12,685 + attn 3,417 + LM 1,455 + SwiGLU 1,680 + 其余 ~1,140）→ 下一台阶是 **64-bit 权重口**（C）或 attn PT/分数流水（B）；② FFN 仍 320（int8 3×32-bit ROM 每组 32,768 字已满，加宽即 96→128 块）；③ 生成文本弱/循环（44 万参数上限）；④ byte-on-corpus_v2 归因对照未做；⑤ v16–v23 bit 存档误删（见上） |

**复现**：
1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb）
2. 出 bit：`vivado -mode batch -source scripts\\bd.tcl -tclargs bitstream` → 出 `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps/tessera_ps.xsa` 后**手动归档**到 `results/bit_vN/`（v24/v25/v26 在各自 `results/bit_vN/`；旧版仅余 `results/bit_v1/`）
3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v24.tcl`（烧 `results/bit_v24/tessera_ps_v24.bit` + `prj/vitis_gui/tess_app/Debug/tess_app.elf`）→ `xsdb.bat results\\_v24_board_all.tcl`（5 prompt 贪心 48 + T=1 两次 + T=2；`python results\\_v24_verify_board.py` 校验）→ 对 `results/vectors/golden_board_prompts.json`/`results/fw/v21_report.md`；串口 COM11：`pwsh -File results\\exp\\run_e1e2_v24.ps1 -Port COM11`（**先确保固件在跑**：`_vNN_board_all.tcl` 结尾 ARM 是停的，测串口前重跑 `_program_vNN.tcl`）；**v25/v26** 对应 `_program_v25.tcl` / `_v25_board_all.tcl` / `_v25_verify_board.py` / `run_e1e2_v25.ps1` 与 v26 同名脚本（脚本已备，板子重连后执行；golden 与 v24 相同）
4. 调试与账：`docs/90_experiment_report.md`（v26 见 §18、v25 见 §17、v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §15、`docs/30_build.md` §16、`docs/50_technique.md`、`results/hw_measure_v24.*`、`results/exp/deploy_v26_sim.log`、`results/exp/cycles_summary_v26.txt`、`results/exp/int8_v26_synth/`
5. 回退：v21–v26 权重、协议、固件、golden 全相同 → **回退只换 bit**（旧 bit 已误删，v23 可用 `git` 的 `106a9cc` RTL 重建，15 min）；v20 = `results/fw/_tess_main_v20_backup.c`（重编 ELF）+ `trained_i8.npz` 重导 mem；v16 = `trained_v16.npz` + `results/mem_v16_backup/mem/`

"""
for k, v in S.items():
    README_0 = README_0.replace("@" + k + "@", v)

readme = rd("README.md")
i0 = readme.find("## 0. 当前状态")
i1 = readme.find("\n## 1. 模型")
assert i0 > 0 and i1 > i0, "README anchors"
readme = readme[:i0] + README_0 + readme[i1 + 1:]
wr("README.md", readme)
print("README ok")

# ---------------- docs/90 §18 + 台账 ----------------
S90 = """
## 18. v26：softmax_row 三遍读流水（12/16 14:09–@TEND@）：prefill 244.5k 拍（−6.6%）、decode 108.1k 拍/token（−1.3%）

### 18.1 问题与设计

- v25 周期归因：prefill attn 58,288 中 softmax（ST44）**33,840**（attn 58%、prefill 12.9%）；decode attn 6,533 中 softmax **2,832**（43%）。`softmax_row` 实测 **176 拍/行** = 3 遍 × 16 词 × 3 拍（S_M1/S_M2/S_M3 等）+ DIV 32 拍。
- 改法（`rtl/softmax_row.sv` 单文件，108→约 160 行）：三遍（max / 写回 e / 写回 p）由"每词 3 拍"改为**连续发地址流水**：`iss` 每拍发一个地址；amem 固有读延迟 2 拍（地址寄存 1 拍 + 存储体寄存 1 拍）用 `q1/q2` 移位对齐；数据到达后 `prc` 按序每拍处理一词；DIV 32 拍不变。
- 无冒险：写 e/p 与同遍读同一地址晚 ≥2 拍；跨遍在 DIV（32 拍）之后；tb 零改动（`tb_softmax` 无拍数断言，仅打印）。
- 数值逐位不变：处理顺序、`bmax8 > mx` 比较、`f_exp8/f_esum8/f_prob8`、DIV 位串行全部原样；仿真 tb_model 8 步 4096 logits 逐值相等为证。
- 拍数：每遍 16 词 **18 拍**（原 48）→ 每行 **86 拍**（原 176，2.05×）；`tb_softmax`（stride=4，4 行）272→**200**。
- 理论收益：prefill −17,280（−6.6%）、decode −1,440/token（−1.3%）。

### 18.2 仿真（12/16 14:09–14:16，`results/exp/deploy_v26_sim.log`）

- `pwsh -File scripts\\sim.ps1` → **10/10 ALL PASS**。`tb_model` E2E 8 步 × 512 logits **逐值相等**，总拍 **1,001,121**（v25 1,028,481，−27,360 = −17,280 prefill + 7×1,440 decode）；`tb_softmax` 16/16 **cycles=200**；`tb_axil` 113/113；`tb_gemm_row` 144/144 cycles=1412；`tb_gemm_simple` 16/16 cycles=44；`tb_sample` PASS；其余不变。
- 周期归因（`results/exp/cycles_summary_v26.txt`）：prefill(12) **244,506**（v25 261,786，−6.6%）；decode **108,089 拍/token**（v25 109,529，−1.3%；每 token 107,588→108,068→…→108,596）；attn prefill **41,008**（−17,280）、decode/tok **5,093**（−1,440）。
- 分量（prefill / decode-tok）：WQ 15,618/8,234、WK 4,098/2,090、WV 4,098/2,090、WO 15,618/8,234、GATE 39,174/20,606、UP 39,174/20,606、DOWN 34,434/20,570、SwiGLU 20,162/1,682、LM Head 17,459/17,459、**attn 41,008/5,093**、norm 5,493/565、rope 1,442/122、emb 1,153/97、residual 3,076/260、copy 2,357/245。
- 预期板级（50 MHz）：TTFT(12) ≈ 244,506/50 = **4.89 ms**；TPOT 基数 ≈ 108,089/50 = **2.16 ms**（+ 上下文项 ~160 拍/NP）；e2e(NP=12) ≈ 4.9 + 47×2.17 ≈ **107 ms（~448 tok/s）**；decode ≈ 462 tok/s（NP=1）。

### 18.3 构建（12/16 14:14–@TEND@，`results/bd_vivado_v26.log`）

- `vivado -mode batch -source scripts\\bd.tcl -tclargs bitstream`（增量构建）：exit 0、0 error；post-synth WNS **+@SYN@ ns**；post-impl **WNS +@WNS@ ns / WHS +@WHS@ ns**（TNS/THS 0、0 失败端点；50 MHz 满足）；LUT **@LUT@（@LUTP@%；logic @LUTL@ + mem @LUTM@）**、F7 @F7@、FF **@FF@**、BRAM **@BRAM@/140（@BRAMP@%；RAMB36 @R36@ + RAMB18 @R18@）**、DSP **@DSP@**。
- 产物：`results/bit_v26/tessera_ps_v26.bit`（@BITSZ@ B，SHA256 `@BITSHA@`）、`results/bit_v26/tessera_ps_v26.xsa`（@XSASZ@ B，SHA256 `@XSASHA@`）；副本 `prj/tessera_ps/tessera_ps_v26.{bit,xsa}`；报告归档 `results/exp/int8_v26_synth/`。
- 时序余量：v25 为 WNS +1.822 / post-synth +5.057；v26 为 WNS +@WNS@ / post-synth +@SYN@。

### 18.4 上板：**待板卡重连**

- 14:07 复查本机仍无任何 COM/FTDI（`[System.IO.Ports.SerialPort]::GetPortNames()` 为空、CIM 无 FT2232/CH340），`xsdb` `no targets`；板卡 USB 自 13:57 起断开 → **v26 未烧录、未上板对拍、未跑 E1/E2**；板上仍 v24。
- 脚本已备（由 v25 同名脚本替换版本号生成）：`_program_v26.tcl`、`_v26_board_all.tcl`、`_v26_verify_board.py`、`run_e1e2_v26.ps1`；golden 与 v24/v25 **完全相同**（整数逐位不变），期望 5/5 贪心 48/48 + 采样 T1/T2 前 8 同 `tb_sample`。
- 重连后执行：`xsdb.bat results\\_program_v26.tcl` → `xsdb.bat results\\_v26_board_all.tcl` → `python results\\_v26_verify_board.py` → 重跑 `_program_v26.tcl` → `pwsh -File results\\exp\\run_e1e2_v26.ps1 -Port COM11` → 并入 `results/hw_measure.csv`（脚本 `_merge_hw_measure_v25.py` 可改版本号复用）。

### 18.5 结论 / 决策

- 采纳为生产候选（仿真+构建通过；**上板验收待板卡重连**）。v24→v26 累计：prefill(12) 269,977→**244,506**（1.10×；相对 v21 2,191,897 ≈ **9.0×**）、decode 117,720→**108,089**（1.09×；相对 v21 283,248 ≈ **2.6×**）。
- softmax 不再是 attn 大头：v26 prefill attn 41,008 = softmax **16,560**（40.4%，原 58%）+ PT 9,600 + 分数 6,240 + AV 6,240 + 其余 2,368；decode attn 5,093 = softmax 1,392 + 分数 1,280 + AV 1,280 + 其余 1,141。
- 下一步候选仍是 **C 64-bit 权重口**（decode 1.57×，最大单项）、**B PT/分数流水**（prefill −2.2%）、**D attn 行并行**（~1.5%）；见 `docs/50` §9。
"""
for k, v in S.items():
    S90 = S90.replace("@" + k + "@", v)

d90 = rd("docs/90_experiment_report.md")
d90 = d90.rstrip("\n") + "\n" + S90
rows = """| 59 | 实验 A / v26：softmax_row 三遍流水（12/16 14:09–14:16） | `rtl/softmax_row.sv` 单文件重写（108→约 160 行）：`iss` 发地址 + `q1/q2` 对齐 2 拍读延迟 + `prc` 按序处理；DIV 32 拍不变；tb 零改动 | 每行 176→**86** 拍（2.05×）；tb_softmax 272→**200**；tb_model E2E PASS 总拍 **1,001,121**；prefill 261,786→**244,506**（−6.6%）、decode 109,529→**108,089**（−1.3%）；10/10 ALL PASS | **采纳（v26）** | §18.2、`results/exp/deploy_v26_sim.log`、`results/exp/cycles_summary_v26.txt` |
| 60 | v26 构建（12/16 14:14–@TEND@） | `bd.tcl -tclargs bitstream` | exit 0；post-synth WNS **+@SYN@**；impl **WNS +@WNS@ / WHS +@WHS@**（0 违例）；LUT **@LUT@**、FF @FF@、BRAM **@BRAM@/140**、DSP @DSP@；bit `@BITSHA8@…` | **采纳**（上板待重连） | §18.3、`docs/20` §15、`results/bd_vivado_v26.log` |
| 61 | v26 上板 + 串口 E1/E2（12/16 —） | 本机无 COM/FTDI、`xsdb` `no targets` → 板卡 USB 断开（14:07 复查仍无） | **未做**；板仍 v24；脚本已备（`_program_v26.tcl`/`_v26_board_all.tcl`/`_v26_verify_board.py`/`run_e1e2_v26.ps1`） | 阻塞（外部） | §18.4、`docs/20` §15 |
"""
for k, v in S.items():
    rows = rows.replace("@" + k + "@", v)
anchor = "| — | **未执行/未做** |"
assert d90.count(anchor) == 1, "ledger anchor"
d90 = d90.replace(anchor, rows + anchor)
wr("docs/90_experiment_report.md", d90)
print("docs/90 ok")

# ---------------- docs/20 §15 ----------------
S20 = """
## 15. v26（softmax_row 三遍流水）构建（12/16 14:14–@TEND@；生产候选，上板待板卡重连）

- 仿真（`results/exp/deploy_v26_sim.log`）：**10/10 ALL PASS**；tb_model E2E 8 步 × 512 logits 逐值相等，总拍 **1,001,121**（v25 1,028,481）；tb_softmax 16/16 **cycles=200**（v25 272）；tb_axil 113/113；tb_gemm_row 144/144 cycles=1412；tb_sample PASS。
- 周期（`results/exp/cycles_summary_v26.txt`）：prefill(12) **244,506 拍**（v25 261,786，−6.6%）、decode **108,089 拍/token**（v25 109,529，−1.3%）；attn prefill 41,008（softmax 16,560）、decode 5,093（softmax 1,392）。
- 构建（`results/bd_vivado_v26.log`，exit 0）：post-synth WNS **+@SYN@**；impl **WNS +@WNS@ / WHS +@WHS@**（TNS/THS 0、0 失败端点）；LUT **@LUT@（@LUTP@%）**、FF @FF@、BRAM **@BRAM@/140（@BRAMP@%）**、DSP @DSP@。报告副本 `results/exp/int8_v26_synth/`。
- 产物：`results/bit_v26/tessera_ps_v26.bit`（@BITSZ@ B，SHA256 `@BITSHA@`）、`results/bit_v26/tessera_ps_v26.xsa`（@XSASZ@ B，SHA256 `@XSASHA@`）；副本 `prj/tessera_ps/tessera_ps_v26.{bit,xsa}`。
- **上板：未做**——本机仍无 COM/FTDI、`xsdb` `no targets`（板卡 USB 断开），板仍 v24；v26 与 v24/v25 权重/协议/固件/golden 完全相同 → 回退只换 bit。
- 重连后验收：`xsdb.bat results\\_program_v26.tcl` → `xsdb.bat results\\_v26_board_all.tcl` → `python results\\_v26_verify_board.py`（期望 5/5 贪心 48/48 + 采样 T1/T2 同 v24）→ 重跑 `_program_v26.tcl` → `pwsh -File results\\exp\\run_e1e2_v26.ps1 -Port COM11`（预期 TTFT(12) ≈ 4.89 ms、TPOT ≈ 2.16 ms、e2e(NP12) ≈ 107 ms / ~448 tok/s）→ 并入 `results/hw_measure.csv`。
"""
for k, v in S.items():
    S20 = S20.replace("@" + k + "@", v)
d20 = rd("docs/20_verify.md").rstrip("\n") + "\n" + S20
wr("docs/20_verify.md", d20)
print("docs/20 ok")

# ---------------- docs/30 §16 ----------------
S30 = """
## 16. v26（softmax_row 三遍流水）构建（12/16 14:14–@TEND@）

- 出 bit：`vivado -mode batch -source scripts\\bd.tcl -log results\\bd_vivado_v26.log -journal results\\bd_vivado_v26.jou -tclargs bitstream`（14:14→@TEND@，exit 0；增量构建；post-synth WNS +@SYN@、impl WNS **+@WNS@**/WHS +@WHS@、LUT @LUT@、BRAM @BRAM@/140、DSP @DSP@）→ 归档 `results/bit_v26/tessera_ps_v26.bit`（SHA256 `@BITSHA@`）+ 副本 `prj/tessera_ps/tessera_ps_v26.bit`；报告 `results/exp/int8_v26_synth/`。
- 烧录（**板卡重连后**）：`xsdb.bat results\\_program_v26.tcl`（`fpga -file results\\bit_v26\\tessera_ps_v26.bit` + 下 `prj/vitis_gui/tess_app/Debug/tess_app.elf` + `con`）。
- JTAG 复核：`xsdb.bat results\\_v26_board_all.tcl` → `python results\\_v26_verify_board.py`（期望 5/5 贪心 48/48 + 采样 T1/T2 同 v24，`hw_v26_all.log`）。
- 串口 E1/E2（COM11）：先 `_program_v26.tcl`（board_all 结尾 ARM 停）再 `pwsh -File results\\exp\\run_e1e2_v26.ps1 -Port COM11` → `results/hw_measure_v26.{csv,log}`。
- 现状：**上板未做**（板卡 USB 断开）；v26 bit/xsa 已归档待烧；板仍 v24。
"""
for k, v in S.items():
    S30 = S30.replace("@" + k + "@", v)
d30 = rd("docs/30_build.md").rstrip("\n") + "\n" + S30
wr("docs/30_build.md", d30)
print("docs/30 ok")

# ---------------- docs/50 §9 + §7 ----------------
d50 = rd("docs/50_technique.md")
d50 = rep(d50, "## 9. 下一轮候选（v26+，设计 + 实测预估，尚未实施）",
          "## 9. 下一轮候选（v27+，设计 + 实测预估，尚未实施；v26 已实施 A）", "50-h")
old_intro_tail = "decode 109,529 拍/token = GEMM 82,430（75.3%）+ LM Head 17,459（15.9%）+ attn 6,533（6.0%）+ 其余 ~3,100。\n"
assert d50.count(old_intro_tail) == 1
d50 = d50.replace(old_intro_tail, old_intro_tail + "\n> **12/16 更新**：**A 已实施 = v26**（`docs/90` §18）：prefill 261,786→**244,506**（−6.6%）、decode 109,529→**108,089**（−1.3%），仿真 10/10 + 构建通过（WNS +@WNS@），上板待板卡重连；下表 A 行改为已做记录，剩余候选按 **C → B → D** 排。v26 周期：prefill(12) 244,506 = GEMM 152,214（62.2%）+ attn **41,008**（16.8%，softmax 16,560）+ SwiGLU 20,162 + LM 17,459 + 其余 13,663；decode 108,089 = GEMM 82,430（76.3%）+ LM 17,459（16.2%）+ attn 5,093（4.7%）+ 其余 ~3,107。\n".replace("@WNS@", S["WNS"]), "50-i")
oldA = [l for l in d50.splitlines() if l.startswith("| **A. softmax_row 流水**")]
assert len(oldA) == 1, "A row"
newA = "| ~~A. softmax_row 流水~~ **已做（v26）** | prefill | 见 `docs/90` §18：prefill attn 58,288→**41,008**、decode attn 6,533→**5,093** | **实测**：每行 176→86 拍（2.05×）、tb_softmax 272→200；prefill **−17,280（−6.6%）**、decode **−1,440/tok（−1.3%）** | 已完成（12/16 14:09–14:16；仿真 10/10 + 构建通过；上板待重连） |"
d50 = d50.replace(oldA[0], newA, 1)
oldR = "建议：**先 C（decode 1.57×，最大单项）或 A（prefill −6.4%，最省事）**；可随后叠加（A+B+C → decode ~70k、prefill ~230k）。**前提纪律**：v25 先上板对拍（板卡重连后）；不变量是整数语义/权重/固件/golden 不变，回退只换 bit。"
newR = "建议：**下一步 C（decode 1.57×，最大单项）**；A 已做（v26，prefill −6.6%）；可随后叠加 B（prefill −2.2%）。**前提纪律**：v25/v26 先上板对拍（板卡重连后）；不变量是整数语义/权重/固件/golden 不变，回退只换 bit（v24→v26 仅 bit 不同）。"
d50 = rep(d50, oldR, newR, "50-rec")
old7 = "1. **吞吐**：v24 后 prefill 每 token 22,498 拍（GEMM 12,685 + attn 4,857 + LM Head 2,137 + SwiGLU 1,680 + 其余 ~960；GEMM 已到“每拍 4 行 × 8 MAC”的激活读口上限，下一台阶是 attn 行并行 4 行与 LM Head 流水）、decode 117.7k 拍/token（GEMM 70% + LM Head 21.8% + attn 5.5%）；decode 仍是 load-bound 固定成本，比 systolic 阵列低一个数量级。"
new7 = "1. **吞吐**：v26 后 prefill 每 token **20,376** 拍（GEMM 12,685 + attn **3,417** + LM Head 1,455 + SwiGLU 1,680 + 其余 ~1,140；GEMM 已到“每拍 4 行 × 8 MAC”的激活读口上限）、decode **108,089** 拍/token（GEMM 76.3% + LM Head 16.2% + attn 4.7% + 其余 ~3.8%）；decode 仍是 load-bound 固定成本，比 systolic 阵列低一个数量级。"
d50 = rep(d50, old7, new7, "50-7-1")
old74 = "4. **时序余量**：v24 实现后 **WNS +2.406 ns / WHS +0.069 ns**（post-synth +6.236 ns；见 docs/20_verify.md §13 与 `results/bd_vivado_v24.log`；v23 为 +2.691 / +5.819）。"
new74 = "4. **时序余量**：v26 实现后 **WNS +@WNS@ ns / WHS +@WHS@ ns**（post-synth +@SYN@ ns；见 docs/20_verify.md §15 与 `results/bd_vivado_v26.log`；v25 为 +1.822 / +5.057）。".replace("@WNS@", S["WNS"]).replace("@WHS@", S["WHS"]).replace("@SYN@", S["SYN"])
d50 = rep(d50, old74, new74, "50-7-4")
wr("docs/50_technique.md", d50)
print("docs/50 ok")
print("ALL DOC PATCHES OK")
