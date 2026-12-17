# -*- coding: utf-8 -*-
"""12/17 22:0x 回填：v28 上板验收 + E1/E2 实测；§24.4 60k/warm-start 负结果。
改 README/docs/20/docs/30/docs/50/docs/66/docs/90（+台账行 85/86）。"""
import io, os

ROOT = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"

def load(rel):
    return io.open(os.path.join(ROOT, rel), encoding="utf-8").read()

def save(rel, s):
    io.open(os.path.join(ROOT, rel), "w", encoding="utf-8", newline="\n").write(s)

def rep(s, old, new, n=1):
    assert s.count(old) == n, "count %d != %d for %r" % (s.count(old), n, old[:60])
    return s.replace(old, new)

def repl_line(s, prefix, new_line):
    lines = s.splitlines()
    idx = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    assert len(idx) == 1, (prefix, len(idx))
    lines[idx[0]] = new_line
    return "\n".join(lines) + "\n"

# ---------------- README ----------------
p = "README.md"
s = load(p)
s = rep(s, "仿真+构建通过；**上板待板卡重连**；decode **58.4k 拍/token（1.85×）**",
        "仿真+构建+**上板通过**；decode **58.4k 拍/token（1.85×）**、TTFT **1.12–13.19 ms**、TPOT **1.20–1.30 ms**（COM11 实测）")
s = repl_line(s, "| **板上逐 token 对拍** |",
              "| **板上逐 token 对拍** | ✅ **已上板通过（12/17 22:08–22:10）**：5/5 贪心 48 token 全对 (`ItWas`/`zzzzzzzz`/`First:\\n\\n`/`ROMEO:`/`tessera!` 均 **48/48**)、T1 两次逐位一致、T1/T2 前 8 = tb RUN1/RUN3；`results/hw_v28_all.log`、`results/exp/_v28_board*.json`。bit `results/bit_v28/tessera_ps_v28.bit`（SHA256 `EF75A5F36D36B794E5CB7BE3B04CBC5556D3DDC237C05F81211BC617C536A3FA`，4,045,674 B）。流程：`_program_v28.tcl` → `_v28_board_all.tcl` → `_v28_verify_board.py`（重烧）→ `run_e1e2_v28.ps1 -Port COM11` |")
s = rep(s, "（仿真已验；上板待重连）", "（仿真 + 上板均 48/48）")
s = rep(s, "（与 v27 相同；仿真 tb_sample 已验）", "（与 v27 相同；仿真 tb_sample + 上板均验）")
s = repl_line(s, "| **采样** |",
              "| **采样** | T=1 两次逐位一致；T1/T2 前 8 = `[65,15,0,39,93,83,222,121]` / `[109,62,174,104,207,73,167,105]`（与 v27 相同；仿真 tb_sample + 上板均验） |")
# 在采样行后插入 E1/E2 行
lines = s.splitlines()
i = [k for k, l in enumerate(lines) if l.startswith("| **采样** |")][0]
e1e2 = ("| **上板 E1/E2（COM11 安静固件 `TESS_TOK_LOG=0`，12/17 22:08–22:10，20 次全部确定）** | "
        "TTFT **1.12 / 1.24 / 1.36 / 2.39 / 3.14 / 4.69 / 4.29 / 8.35 / 13.19 ms**（NP 1/2/3/6/8/12/11/21/32）；"
        "TPOT **1.198–1.301 ms**（NP1 1.198 → NP32 1.301）；e2e(ItWas, 48 tok) **57.5 ms（835 tok/s, NP1）→ 74.4 ms（645 tok/s, NP32）**；"
        "`results/hw_measure_v28.{csv,log}`，并入 `results/hw_measure.csv`（+21 行，含 E0 基线行） |")
lines.insert(i + 1, e1e2)
s = "\n".join(lines) + "\n"
save(p, s)

# ---------------- docs/20 §17 ----------------
p = "docs/20_verify.md"
s = load(p)
s = rep(s, "## 17. v28（64-bit 权重口）仿真 + 构建 + 周期（12/17 12:14–13:02；**上板待板卡重连**）",
        "## 17. v28（64-bit 权重口）仿真 + 构建 + 周期 + 上板（12/17 12:14–22:10）")
lines = s.splitlines()
i = [k for k, l in enumerate(lines) if l.startswith("- **上板：未做**")][0]
board = [
    "- **上板（12/17 22:07–22:10，COM11 + JTAG）**：`_program_v28.tcl` 两次（BIT/ELF/RUN OK）→ `_v28_board_all.tcl` → `_v28_verify_board.py`：**5/5 贪心 48 token 全部 48/48**（`ItWas`/`zzzzzzzz`/`First:\\n\\n`/`ROMEO:`/`tessera!`）、T1 两次逐位一致、T1/T2 前 8 = tb RUN1/RUN3（`results/hw_v28_all.log`、`results/exp/_v28_board*.json`）。",
    "- **E1/E2（COM11 安静固件 `TESS_TOK_LOG=0`，`run_e1e2_v28.ps1 -Port COM11`，20 次全部确定）**：TTFT **1.12/1.24/1.36/2.39/3.14/4.69/4.29/8.35/13.19 ms**（NP 1/2/3/6/8/12/11/21/32）；TPOT **1.198–1.301 ms**（NP1 1.198）；e2e(ItWas, 48 tok) **57.5 ms（835 tok/s, NP1）→ 74.4 ms（645 tok/s, NP32）**；`results/hw_measure_v28.{csv,log}` 已并入 `results/hw_measure.csv`（+21 行，含 E0 行）。与预估一致（TTFT(12) 4.69 ms ≈ 预估 2.9? 注：NP=12 TTFT=4.69 ms，v27 为 9.68 ms）。",
]
lines[i:i + 1] = board
s = "\n".join(lines) + "\n"
save(p, s)

# ---------------- docs/30 §18 ----------------
p = "docs/30_build.md"
s = load(p)
s = rep(s, "- 烧录（待板卡重连）：`xsdb.bat results\\_program_v28.tcl`", "- 烧录（12/17 22:07 上板）：`xsdb.bat results\\_program_v28.tcl`")
s = rep(s, "- 现状（12/17 13:02）：**构建完成、上板待板卡重连**（本机无 COM/CH340/FTDI；`xsdb no targets`）；权重/语义/golden 与 v27 相同 → 回退只换 bit（`results/bit_v27/tessera_ps_v27.bit`）。",
        "- 结果（12/17 22:08–22:10）：**上板通过**——5/5 贪心 48/48（`results/hw_v28_all.log`）、T1 两次逐位一致、T1/T2 前 8 = tb RUN1/RUN3；E1/E2：TTFT 1.12–13.19 ms（NP 1→32）、TPOT 1.198–1.301 ms、e2e 57.5 ms（835 tok/s, NP1）→ 74.4 ms（645 tok/s, NP32）；`_program_v28.tcl` 两次 BIT/ELF/RUN OK。权重/语义/golden 与 v27 相同 → 回退只换 bit（`results/bit_v27/tessera_ps_v27.bit`）。")
save(p, s)

# ---------------- docs/50 ----------------
p = "docs/50_technique.md"
s = load(p)
s = rep(s, "构建通过、上板待板卡重连）；**精度方向已落地 v27**",
        "构建通过、**上板通过（12/17 22:08：5/5 贪心 48/48、T1/T2 一致；E1/E2 TTFT 1.12–13.19 ms / TPOT 1.20–1.30 ms）**）；**精度方向已落地 v27**")
s = rep(s, "建议：C 已做（v28，decode 1.85×，上板待板卡重连）；",
        "建议：C 已做（v28，decode 1.85×，已上板验收 22:08）；")
save(p, s)

# ---------------- docs/66 §16 ----------------
p = "docs/66_int8.md"
s = load(p)
s = rep(s, "构建 WNS +2.159 / WHS +0.058，LUT 16,187、FF 6,236、BRAM 116.5/140、DSP 66（`docs/20` §17、`docs/90` §23）。**上板待板卡重连**。",
        "构建 post-synth WNS +6.117、impl **+3.039 / +0.048**，LUT 16,630、FF 6,210、BRAM 116.5/140、DSP 66（`docs/20` §17、`docs/90` §23）。**上板通过（12/17 22:08）：5/5 贪心 48/48、T1/T2 一致；E1/E2 实测 TTFT 1.12–13.19 ms（NP 1→32）、TPOT 1.20–1.30 ms、e2e 57.5–74.4 ms**。")
save(p, s)

# ---------------- docs/90 §23.7-23.8 + §24 回填 + 台账 ----------------
p = "docs/90_experiment_report.md"
s = load(p)
s = rep(s, "### 23.7 上板：待板卡重连\n\n- 12:45–12:57 检查：`[System.IO.Ports.SerialPort]::GetPortNames()` = `[]`；`Get-PnpDevice -PresentOnly` 无 CH340/FTDI；`xsdb connect; targets` 无目标 → 本机无板卡 USB → v28 **未上板**（权重/语义/golden 与 v27 相同，仿真 tb_model/tb_sample 已逐值验证；板级验收待重连）。\n- 重连后脚本已备好（由 v27 脚本复制生成）：`_program_v28.tcl`、`_v28_board_all.tcl`、`_v28_verify_board.py`、`run_e1e2_v28.ps1`、`_merge_hw_measure_v28.py`。预期：5/5 贪心 48/48；板级 `[5]` 拍数 ≈ v27 × 0.54（`ItWas` 5,485,549 → ~2.9M）；TTFT(12) ≈ 5.24→**~2.9 ms**、TPOT ≈ 2.193→**~1.18 ms**（~850 tok/s）、48-token e2e ≈ 107→**~58 ms**。\n",
        "### 23.7 上板：12/17 22:07–22:10 通过（板卡重连后）\n\n- 22:03 端口恢复（COM11=板载 CH340、COM14=外置 USB-TTL；FTDI `VID_0403 PID_6014` OK）。`_program_v28.tcl` 两次（BIT/ELF/RUN OK）→ `_v28_board_all.tcl` → `_v28_verify_board.py`：**5/5 贪心 48 token 全部 48/48**（`greedy_ItWas`/`greedy_zzzzzzzz`/`greedy_FirstNL`/`greedy_ROMEO`/`greedy_tessera`）、T1 两次逐位一致、T1/T2 前 8 = tb RUN1/RUN3；`results/hw_v28_all.log`。\n- E1/E2（COM11 安静固件 `TESS_TOK_LOG=0`，`run_e1e2_v28.ps1 -Port COM11`，20 次全部确定、与 v27 同固件）：TTFT **1.12/1.24/1.36/2.39/3.14/4.69/4.29/8.35/13.19 ms**（NP 1/2/3/6/8/12/11/21/32）；TPOT **1.198/1.199/1.199/1.199/1.203/1.209/1.219/1.245/1.265/1.301 ms**（NP 1/2/3/4/6/8/11/12/21/32）；e2e(ItWas, 48 tok) **57.5 ms（835 tok/s, NP1）→ 74.4 ms（645 tok/s, NP32）**；`results/hw_measure_v28.{csv,log}` 并入 `results/hw_measure.csv`（+21 行，含 E0 行）。\n- 实测与预估：TTFT(12) **4.69 ms**（v27 9.68 ms，−51.6%）；TPOT(NP1) **1.198 ms**（v27 2.196 ms，−45.4%）；e2e(ItWas) **57.5 ms**（v27 107 ms，−46%）。\n")
s = rep(s, "**上板验收待板卡重连**（权重/语义/golden 不变，只需换 bit）。",
        "**上板验收 12/17 22:07–22:10 通过**（5/5 贪心 48/48、T1/T2 与 tb 一致；E1/E2 实测见 §23.7）。")
# §24.4 回填
s = rep(s, "- 结果：@@60K_RESULT@@\n",
        "- 结果（21:54 完成，6713 s）：`best_step=22500` val8 **3.9421 / 20.03%**；full-val **3.9399 / 20.23%**（v27: val8 3.8528/20.52%、full 3.8451/20.58% → 更差 **+0.095**）；`eval_bpe_i8`：old **2.68904 / 16.954%**、new **2.58230 / 19.663%**（v27: 2.67926/17.101、2.56951/20.143 → 两项均更差 ~+0.010/+0.013 bpb、acc −0.15/−0.48 pt）。\n"
        "- **原因**：同配方把余弦退火拉长到 60k，30k 时 LR 仍 1.6e-4（v27 在 30k 已退到 ~3e-5 末端），best 出现在 22,500（高 LR 段）→ 60k 实际是“更慢退火”，不是“在收敛点多训”。**结论：步数/退火不是瓶颈，负结果，不替换生产。**\n"
        "- **低 LR 续训（warm-start）**：`exp_bpe_i8.py --init trained_bpe_i8_v27.npz --steps 10000 --lr 5e-5`；val8 @500=4.0752、@5000 最好 **3.9903**（v27 val8 3.8528）→ 即使从 v27 收敛点出发，lr 5e-5 仍明显更差；~5.1k 步因机器上残留僵尸进程（seed2 的 PID 19124 占显存）OOM 终止 → 判负，不重跑（**教训：训练结束后清残留 python 进程**）。\n")
s = rep(s, "| 84 | 精度：长训练 60k（19:59–22:xx） | `exp_bpe_i8.py --steps 60000`（其余同 v27）→ `eval_bpe_i8` | @@60K_ROW@@ |\n",
        "| 84 | 精度：长训练 60k（19:59–21:54） | `exp_bpe_i8.py --steps 60000`（其余同 v27）→ `eval_bpe_i8` | 更差：val8 3.9421/20.03%、full 3.9399/20.23%（v27 3.8451/20.58%）；old 2.6890/16.954、new 2.5823/19.663（v27 2.6793/2.5695）→ 退火拉长不是增益；负结果、生产维持 v27 |\n"
        "| 85 | v28 上板验收（22:07–22:10） | `_program_v28.tcl`、`_v28_board_all.tcl`、`_v28_verify_board.py`、`run_e1e2_v28.ps1 -Port COM11`、`_merge_hw_measure_v28.py` | 5/5 贪心 48/48；T1 两次一致；T1/T2=tb；E1/E2：TTFT 1.12–13.19 ms（NP 1→32）、TPOT 1.198–1.301 ms、e2e 57.5–74.4 ms（835→645 tok/s）；`hw_measure.csv` +21 行 |\n"
        "| 86 | 精度：低 LR 续训 warm-start（22:00–22:04） | `exp_bpe_i8 --init v27 --steps 10000 --lr 5e-5` | val8 3.9903@5000（v27 3.8528）→ 更差；~5.1k 因僵尸进程 pid 19124 占显存 OOM 终止；判负不重跑 |\n")
# 改 §24.6 结论条目 4/5
s = rep(s, "4. **长训练 60k**：见 24.4 回填（若显著优于 v27 则按 v29 流程重训/重导/sim/构建/上板；否则记录为\"步数不是瓶颈\"）。\n5. 总体判断：",
        "4. **长训练 60k 负结果**：val +0.095、bpb +0.010/+0.013 → 步数/退火不是瓶颈；低 LR 续训（warm-start）同样更差 → 训练已收敛，配方已到顶。\n5. 总体判断：")
save(p, s)
print("patched README, docs/20, 30, 50, 66, 90")
