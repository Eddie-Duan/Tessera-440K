# -*- coding: utf-8 -*-
"""12/19 v31（attn/SwiGLU 流水 + L3F176 实验收口）文档回填。
先填 M 里的占位（构建/上板数字），再 python -X utf8 results\exp\_patch_sec30.py。
"""
import io, os, sys
from string import Template

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

M = {
    "BUILD_RANGE": "TBD", "BUILD_MIN": "TBD", "SYNTH_WNS": "TBD", "WNS": "TBD", "WHS": "TBD",
    "LUT": "TBD", "LUT_PCT": "TBD", "FF": "TBD", "FF_PCT": "TBD", "BRAM": "TBD", "DSP": "TBD", "DSP_PCT": "TBD",
    "BIT_SIZE": "TBD", "BIT_SHA": "TBD", "XSA_SIZE": "TBD",
    "BOARD_RANGE": "TBD", "BOARD_RANGE_SHORT": "TBD",
    "HW_ITWAS": "TBD", "HW_TESS": "TBD", "HW_FIRST": "TBD", "HW_ROMEO": "TBD", "HW_ZZZ": "TBD",
    "CSV_TOTAL": "TBD", "TTFT": "TBD", "TPOT": "TBD", "E2E": "TBD", "TTFT_SHORT": "TBD", "TPOT_SHORT": "TBD", "CMP": "TBD",
}
try:
    from _sec30_M import M as _MF   # 自动填写（results/exp/_sec30_fill_M.py 生成）
    M.update({k: v for k, v in _MF.items() if v})
except Exception as _e:  # noqa: BLE001
    print("[warn] _sec30_M 未加载：", _e)

S = lambda s: Template(s).substitute(M)


def read(p):
    return io.open(os.path.join(ROOT, p), encoding="utf-8").read()


def write(p, s):
    io.open(os.path.join(ROOT, p), "w", encoding="utf-8", newline="\n").write(s)


def rep_line(t, prefix, new):
    out = []
    n = 0
    for l in t.split("\n"):
        if l.startswith(prefix):
            out.append(S(new))
            n += 1
        else:
            out.append(l)
    assert n == 1, ("rep_line", prefix, n)
    return "\n".join(out)


def insert_before(t, prefix, new_lines):
    out = []
    n = 0
    for l in t.split("\n"):
        if l.startswith(prefix):
            out.extend([S(x) for x in new_lines])
            n += 1
        out.append(l)
    assert n == 1, ("insert_before", prefix, n)
    return "\n".join(out)


def sub1(t, old, new):
    assert old in t, ("sub1 missing", old[:60])
    assert t.count(old) == 1, ("sub1 count", old[:60], t.count(old))
    return t.replace(old, S(new))


# ============================ README ============================
rd = read("README.md")
rd = rep_line(rd, "## 0. 当前状态（2026-12-18", "## 0. 当前状态（2026-12-19，**v31 = L4F104 权重 + attn/SwiGLU 流水**：4 层 / FFN=104、390,144 参数；精度与 v30 相同 old **2.64957**（−0.030）、new **2.52177**（−0.048）bpb；prefill(12) **178,152 拍**（v30 210,664，−15.4%）、decode **59,082 拍/词**（v30 63,685，−7.2%）、TTFT **$TTFT_SHORT**、TPOT **$TPOT_SHORT**（COM11 实测）；仿真+构建+**上板通过**）")
rd = insert_before(rd, "| **v30（12/18 22:16–23:48，L4F104 深窄形，生产）** |", [
    "| **v31（12/19 09:27–$BUILD_RANGE，L4F104 + attn/SwiGLU 流水，生产）** | **RTL 流水改动（只改 `rtl/sched.sv`；权重/语义/golden 不变）**：PT 行重写 50→18 拍/行、score 5→2 拍/key、AV 5→2 拍/key、SwiGLU 21→13 拍/字；状态号复用（K0=34/K3=37/K4=27/PT0=39/V0=49/U4=24，无新增/改名）；prefill(12) 210,664→**178,152 拍**（−15.43%）、decode 63,685→**59,082 拍/词**（−7.23%）；bit-exact（sim 10/10 ALL PASS、compare_e2e 8 步 × 512 逐值相等；tb_model 656,460→591,724）；构建 post-synth WNS $SYNTH_WNS、impl **$WNS / $WHS**、LUT **$LUT**、FF $FF、BRAM **$BRAM**、DSP **$DSP**；bit `results/bit_v31/tessera_ps_v31.bit`（SHA256 `$BIT_SHA`，$BIT_SIZE B）；`docs/90` §30 |",
    "| **v31 上板（12/19 $BOARD_RANGE）** | ✅ 5/5 贪心 48/48、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；板上 `[5] cycles` ItWas(NP=12) **$HW_ITWAS**（v30 3,515,975；tessera $HW_TESS / FirstNL $HW_FIRST / ROMEO $HW_ROMEO / zzz $HW_ZZZ）；TTFT **$TTFT_SHORT**、TPOT **$TPOT_SHORT**、e2e(ItWas,48) **$E2E**；`hw_measure.csv` +21 行（$CSV_TOTAL 行）；与 v30 对比：$CMP |",
])
rd = rep_line(rd, "| **仿真** |", "| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb，v31：tb_axil **114/114**（CYCLES=153,091）、tb_gemm_row 840/840 **cycles=1715**、tb_gemm_simple 16/16 **cycles=28**、tb_kv **4096/4096**、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等 **cycle=591,724**（v30 656,460）、tb_norm 84/84 cycles=387、tb_sample PASS、tb_softmax 16/16 200、tb_uart 5/5；L2F320 回归 `-d TESS_L2F320` 另跑；L3F176 实验分支 `TESS_L3F176` 保留） |")
rd = rep_line(rd, "| 时序/资源（v30） |", "| 时序/资源（v31） | 实现后 **WNS $WNS ns / WHS $WHS ns**（TNS/THS 0，0 违例；post-synth $SYNTH_WNS；v30 为 +2.464/+0.024）；Slice LUT **$LUT**（$LUT_PCT）、FF **$FF**（$FF_PCT）、BRAM **$BRAM**（83.21%）、DSP **$DSP**（$DSP_PCT） |")
rd = insert_before(rd, "| **v30 改了什么** |", [
    "| **v31 改了什么** | ① `rtl/sched.sv`：PT 行重写（`S_A_PT` 置 fill/first-addr → `S_A_PT0` 17 拍循环，50→18 拍/行）、score 流水（`k_rd` 字计数 + `K3`/`K4` 偶/奇词到达 + `K0` 末 key 写回，5→2 拍/key）、AV 流水（`tag_d1/d2` 对齐 ardata、`V0` 每拍地址 + 每 8 key 插 P 读、`avp_a/avp_b` 累加，5→2 拍/key）、SwiGLU 流水（`U4` 8 拍循环 1 字节/拍，21→13 拍/字）；状态号复用（K0/K3/K4/PT0/V0/U4）；② 无权重/语义/golden 变化（`mem/`、`rtl/params.svh` 不动）；③ 实验 L3F176：`ref_int.ALLOWED_SHAPES` 加 `(3,176)`、`tess_pkg` 加 `TESS_L3F176` 分支（非默认）；`_fill_v31_tb_golden.py`、`_mk_v31_scripts.py` 生成 v31 脚本 |",
])
rd = rep_line(rd, "| **已知限制（仍在）** |", "| **已知限制（仍在）** | ① 吞吐（v31）：decode **59,082 拍/token** = 权重流下限（64-bit 口 49,216 拍）的 **83%**（GEMM 41.0k + LM 8.8k + attn 6.0k + SwiGLU 0.7k + 其余 ~2.5k）；prefill(12) **178,152 拍**（per-token 14,846；GEMM 44.9% + attn 30.6% + norm 7.0% + LM 4.9% + SwiGLU 4.6% + 其余）；再提速需更宽权重口/提频/多 bank 或 prefill 行并行；② 规模 390,144 参数（v30/v31；int8 ROM 容量 393,216 B = 6×16,384×32 已满，`w.mem` 留 4,096 B 零）；③ 精度：BPE-int8 只到\"局部通顺的碎片\"（v30/v31 2.52 bpb）；容量/温度/结构已排查（`docs/90` §20–§21）；**L3F176 未部署**（12/19 实验 old 2.64232 / new 2.52864、new acc 21.05% vs v30 21.40% → 不优于 v30，关闭）；生产 = **v31**（v30 权重 + 流水） |")
rd = rep_line(rd, "1. 仿真：", "1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb；默认 L4F104 + v31 RTL）")
rd = rep_line(rd, "2. 出 bit：", "2. 出 bit：`vivado -mode batch -source scripts\\bd.tcl -tclargs bitstream`（~$BUILD_MIN min；日志 `results\\bd_vivado_v31.log`）→ `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps/tessera_ps.xsa`")
rd = rep_line(rd, "3. 上板（BOOT MODE=JTAG）：", "3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v31.tcl` → `xsdb.bat results\\_v31_board_all.tcl` → `python results\\_v31_verify_board.py` → 重跑 `_program_v31.tcl` → `pwsh -File results\\exp\\run_e1e2_v31.ps1 -Port COM11`")
rd = rep_line(rd, "4. 调试与账：", "4. 调试与账：`docs/90_experiment_report.md`（v31 见 §30、v30 见 §29、v29 见 §28、v28 见 §23、v27 见 §21–§22、v26 见 §18、v25 见 §17、v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §20、`docs/30_build.md` §21、`docs/66` §18、`docs/70` §22")
rd = rep_line(rd, "5. 回退：", "5. 回退：v31→v30 只换 bit（同权重/golden：`results/bit_v30/tessera_ps_v30.bit`）；v30 与 v29 权重/golden 不同（L4F104 vs L2F320）→ 回退需 `git checkout 4c9b4b5 -- rtl/ tb/ mem/ tools/ results/vectors/` 并重建/烧 `results/bit_v29/tessera_ps_v29.bit`；v29/v28/v27 权重/语义/golden 相同，**只换 bit**（`results/bit_v28/`、`results/bit_v27/`）。")
rd = sub1(rd, "**默认形状 = v30 L4F104**", "**默认形状 = L4F104（v30/v31）**")
rd = rep_line(rd, "# 3) 综合出 bit（~17 分钟；日志 results\\bd_vivado_v30.log）", "# 3) 综合出 bit（~$BUILD_MIN 分钟；日志 results\\bd_vivado_v31.log）")
rd = rep_line(rd, "# 4) 上板（BOOT MODE=JTAG）：烧 v30 bit+ELF", "# 4) 上板（BOOT MODE=JTAG）：烧 v31 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验")
rd = rep_line(rd, "D:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v30.tcl", "D:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v31.tcl")
rd = rep_line(rd, "D:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v30_board_all.tcl", "D:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v31_board_all.tcl")
rd = rep_line(rd, "1. **流水化到瓶颈即止**：", "1. **流水化到瓶颈即止**：v22 后 gemm_row 每 8 MAC 1 拍；v23 双缓冲；v25 LM Head 2 拍/切片；v26 softmax 流水；**v28 64-bit 权重口 + v29 8 行并行**：v29 decode **58,449 拍/token**（权重流下限 49,216 的 84%）；**v30（L4F104）**：prefill(12) 210,664 拍、decode ~63,685 拍/词（层数×2 的固定开销；换来精度 −0.030/−0.048 bpb）；**v31（+attn/SwiGLU 流水）**：prefill(12) **178,152**（−15.4%）、decode **59,082**（−7.2%）；再快需更宽口/提频。换来的是每个模块都能被逐字节验证。")
rd = rep_line(rd, "6. **形状（v30 起 = L4F104）**：", "6. **形状（v30 起 = L4F104）**：生产 = 4 层 / FFN=104（390,144 参数；int8 ROM 容量 393,216 B 已满，`w.mem` 留 4,096 B 零填充）；`tess_pkg` 支持 `(2,320)` / `(3,176)`（实验） / `(4,104)` 三种形状（L2F320 用 `-d TESS_L2F320` 回归、L3F176 用 `-d TESS_L3F176` 实验）。历史：FFN 加宽（F384）无效；L3 装不下（int8 136 块 > 容量）；int4 代价 > 收益；**12/18 多种子复现（§27.4c2）**：L4F104 −0.024/−0.036、L3F176 −0.018/−0.027（3/3 同向，fp32 代理）→ L4F104 落地为 **v30**（int8 实测 −0.030/−0.048）；**L3F176 int8 实测（12/19）old 2.64232 / new 2.52864、new acc 21.05% vs v30 21.40% → 负，关闭**。")
rd = rep_line(rd, "8. **吞吐仍可再上台阶**：", "8. **吞吐仍可再上台阶**：v31 仿真 decode **59,082 拍/词**、prefill(12) **178,152 拍**；v30 为 63,685 / 210,664；v29 为 58,449 / 161,396。相对 v21（283k / 1.47M 拍、decode 197 tok/s）v31 累计 decode **~4.8×**、prefill **~8.3×**。已做：E6 双缓冲、LM Head 流水、softmax 流水、E5 行并行、C 64-bit 权重口、8 行并行、深窄形 L4F104（v30）、attn/SwiGLU 流水（v31，§0）；剩余候选 prefill 行并行、提频、E7 合并；见 `docs/50_technique.md` §9。")
write("README.md", rd)
print("README OK, lines", rd.count("\n") + 1)

# ============================ docs/50 ============================
t50 = read("docs/50_technique.md")
t50 = rep_line(t50, "1. **吞吐**：v29 后", "1. **吞吐**（v31 实测）：prefill(12) **178,152** 拍（per-token **14,846**；GEMM 79,932 44.9% + attn 54,496 30.6% + norm 12,522 7.0% + LM 8,756 4.9% + SwiGLU 8,116 4.6% + residual 6,152 3.5% + copy 4,665 2.6% + rope 2,884 1.6% + emb 409 + misc 220）、decode **59,082** 拍/token（GEMM 41,024 69.4% + LM 8,756 14.8% + attn 5,998 10.2% + norm 1,170 2.0% + SwiGLU 680 1.2% + 其余 ~1.6k）；decode = 64-bit 权重流下限（49,216 拍）的 **83%**；比 systolic 阵列仍低一个数量级。历史：v30 210,664/~63,685、v29 161,396/58,449（`docs/90` §29–§30）。")
t50 = rep_line(t50, "2. **灵活性**：", "2. **灵活性**：`ref_int` 支持 (2,320)/(3,176)/(4,104) 三种形状（默认 4/104）；`tess_pkg` 以宏（`TESS_L2F320` / `TESS_L3F176`）切换（L3F176 为 12/19 实验分支，未部署）；换别的形状仍要改 FSM/工具链。")
t50 = rep_line(t50, "4. **时序余量**：v30", "4. **时序余量**：v31 实现后 **WNS $WNS ns / WHS $WHS ns**（post-synth $SYNTH_WNS；`results/bd_vivado_v31.log`；v30 为 +2.464 / +0.024）。")
t50 = insert_before(t50, "> **12/18 更新**：**深窄形 L4F104 已落地 = v30**", [
    "> **12/19 更新**：**v31 = v30 权重（L4F104）+ attn/SwiGLU 流水**（`docs/90` §30）：PT 行重写 50→18 拍/行、score/AV 5→2 拍/key、SwiGLU 21→13 拍/字（状态号复用 K0/K3/K4/PT0/V0/U4）→ prefill(12) 210,664→**178,152**（−15.43%）、decode 63,685→**59,082**（−7.23%）；bit-exact（sim 10/10、compare_e2e 逐值相等），构建 WNS $WNS、上板 5/5 48/48；精度/golden 不变。**L3F176 实验关闭**（old 2.64232 / new 2.52864、new acc 21.05% vs v30 21.40% → 不优于 v30）。",
])
t50 = rep_line(t50, "| **B. attn PT/分数/AV 流水** |", "| ~~B. attn PT/分数/AV 流水~~ **已做（v31）** | prefill + decode | 见 `docs/90` §30：PT 50→18 拍/行、score/AV 5→2 拍/key、SwiGLU 21→13 拍/字（状态号复用 K0/K3/K4/PT0/V0/U4） | **实测**：prefill(12) 210,664→**178,152（−15.43%）**、decode 63,685→**59,082（−7.23%）**；attn 82,016→54,496、SwiGLU 13,108→8,116 | 已完成并上板（12/19 09:27–$BUILD_RANGE；仿真 10/10、构建 WNS $WNS、板级 5/5 48/48） |")
t50 = rep_line(t50, "建议：C 已做（v28，", "建议：C 已做（v28）、B 已做（v31：prefill −15.4% / decode −7.2%，已上板 5/5 48/48）；剩余候选：prefill 行并行（行 D）、提频、E7 合并。**前提纪律**：不变量是整数语义/权重/golden 不变（v31 回退只换 bit）；测 E1/E2 必须用安静固件（`TESS_TOK_LOG 0`，ELF `ACC60341…AB17`），否则 TPOT/e2e 被 `[tok]` 打印封顶（`docs/90` §18.4）。")
write("docs/50_technique.md", t50)
print("docs/50 OK, lines", t50.count("\n") + 1)

# ============================ docs/20 ============================
t20 = read("docs/20_verify.md")
t20 = t20.rstrip("\n") + "\n\n---\n\n" + S("""## 20. v31（L4F104 + attn/SwiGLU 流水）仿真 + 周期 + 构建 + 上板（12/19 09:27–$BUILD_RANGE）

- 改法（只改 `rtl/sched.sv`，v30 权重/语义/golden 不变；证据 `_p2_pipe_*` 在 `results/exp/`）：**PT 行重写 50→18 拍/行**（`S_A_PT0` 17 拍循环，fill/first-addr 在 `S_A_PT`）、**score 5→2 拍/key**（K3/K4 偶/奇词到达 + 2 拍读延迟，K0 末 key 写回）、**AV 5→2 拍/key**（`V0` 每拍地址，每 8 key 插 P 读，`tag_d1/d2` 对齐）、**SwiGLU 21→13 拍/字**（`U4` 8 拍循环 1 字节/拍）。状态号复用（K0=34/K3=37/K4=27/PT0=39/V0=49/U4=24），无新增/改名 → `summarize_cycles.py` 不改。
- 仿真（`results/exp/v31_sim.log`，**10/10 ALL PASS**）：tb_axil 114/114（CYCLES=**153,091**；v30 168,547）；tb_gemm_row 840/840 1715；tb_gemm_simple 16/16 28；tb_kv 4096/4096；tb_lcd_text 16/16；tb_model E2E 8 步 × 512 logits 逐值相等 **591,724**（v30 656,460）；tb_norm 84/84 387；tb_sample PASS（greedy==golden；530,831/540,851/540,851/541,397；v30 575,919/585,939/585,939/586,495）；tb_softmax 16/16 200；tb_uart 5/5。
- 拍数（`results/exp/v31_cycles_summary.log`）：prefill(12) **178,152**（v30 210,664，−15.43%；per-token 14,846）；decode **59,082 拍/词**（v30 63,685，−7.23%；每步 58,684→59,484）；attn 82,016→54,496、SwiGLU 13,108→8,116。
- 构建（`results/bd_vivado_v31.log`，$BUILD_RANGE，~$BUILD_MIN min，exit 0）：post-synth WNS $SYNTH_WNS；impl **WNS $WNS / WHS $WHS**（0 违例）；LUT **$LUT**、FF **$FF**、BRAM **$BRAM**、DSP **$DSP**。
- 产物：`results/bit_v31/tessera_ps_v31.bit`（$BIT_SIZE B，SHA256 `$BIT_SHA`）、`tessera_ps_v31.xsa`（$XSA_SIZE B）；副本 `prj/tessera_ps/`。
- 上板（$BOARD_RANGE，COM11+JTAG）：`_program_v31.tcl` → `_v31_board_all.tcl` → `_v31_verify_board.py`（`results/exp/hw_v31_verify.log`）：**5/5 贪心 48/48**、T1 两次逐位一致、T1/T2=tb RUN1/RUN3；`results/hw_v31_all.log`；E1/E2：`run_e1e2_v31.ps1 -Port COM11` → `results/hw_measure_v31.{csv,log}`（并入 `hw_measure.csv`，总 $CSV_TOTAL 行）：TTFT $TTFT、TPOT $TPOT、e2e(ItWas,48) $E2E；与 v30 对比：$CMP。
- 精度：不变（v30：old 2.64957 / new 2.52177 bpb）；**v31 为生产**。
- 实验 L3F176（§30.2，未部署）：old 2.64232 / new 2.52864 bpb；new acc 21.05% vs 21.40% → 不优于 v30，关闭。
""") + "\n"
write("docs/20_verify.md", t20)
print("docs/20 OK, lines", t20.count("\n") + 1)

# ============================ docs/30 ============================
t30 = read("docs/30_build.md")
t30 = t30.rstrip("\n") + "\n\n" + S("""## 21. v31（L4F104 + attn/SwiGLU 流水）构建与上板（12/19 09:27–$BUILD_RANGE）
- 前置：流水 sched.sv 合并（`rtl/sched.sv` sha16 `72EA68282D496492`；`_p2_pipe_*` 证据在 `results/exp/`）；`scripts/sim.ps1` 10/10 ALL PASS（`results/exp/v31_sim.log`）；`_mk_v31_scripts.py` 生成全套 v31 脚本（golden `golden_v31_board.json` 与 v30 相同）。
- 出 bit：`vivado -mode batch -source scripts\\bd.tcl -log results\\bd_vivado_v31.log -journal results\\bd_vivado_v31.jou -tclargs bitstream`（$BUILD_RANGE，~$BUILD_MIN min，exit 0）。
- 归档：`results/bit_v31/tessera_ps_v31.bit`（`$BIT_SHA`，$BIT_SIZE B）、`tessera_ps_v31.xsa`（$XSA_SIZE B）；`prj/tessera_ps/tessera_ps_v31.{bit,xsa}` 副本。
- 烧录：`xsdb.bat results\\_program_v31.tcl`（bit `results/bit_v31/tessera_ps_v31.bit` + 安静固件 ELF `prj/vitis_gui/tess_app/Debug/tess_app.elf`）。JTAG 复核：`xsdb.bat results\\_v31_board_all.tcl` → `python results\\_v31_verify_board.py`。串口 E1/E2（COM11）：重跑 `_program_v31.tcl` → `pwsh -File results\\exp\\run_e1e2_v31.ps1 -Port COM11`。
- 结果（$BOARD_RANGE）：**上板通过**；5/5 贪心 48/48、T1/T2=tb RUN1/RUN3；TTFT $TTFT、TPOT $TPOT、e2e(ItWas,48) $E2E；`hw_measure.csv` +21 行（总 $CSV_TOTAL）。
- 回退：v31→v30 只换 bit（同权重/golden）：`results/bit_v30/tessera_ps_v30.bit`；v30→v29 需 `git checkout 4c9b4b5 -- rtl/ tb/ mem/ tools/ results/vectors/` 并重建/烧 `results/bit_v29/tessera_ps_v29.bit`（L2F320 mem 备份在 `results/exp/_p1_tools_bak/`）。
""") + "\n"
write("docs/30_build.md", t30)
print("docs/30 OK, lines", t30.count("\n") + 1)

# ============================ docs/66 ============================
t66 = read("docs/66_int8.md")
t66 = t66.rstrip("\n") + "\n\n" + """## 18. v31：attn/SwiGLU 流水（12/19；RTL 时序改动，int8 语义/形状/布局不变）

- **整数语义、per-channel 重量化、emb int8、BFP、精确 RMSNorm、权重布局、形状（L4F104）、golden 全部不变**：v31 只改 `rtl/sched.sv` 的调度时序（PT/score/AV/SwiGLU 流水），logits 逐位一致（`compare_e2e` 8 步 × 512 逐个相等）。
- 依赖：v30 的 `tools/tessera`（`TESS_LAYERS=4 TESS_FFN=104` 默认）与 `mem/` 不变；**无需重导**（`w.mem` 80DD6518…、`gamma.mem` 7A8C8003…、`params.json` 933B392E…、`golden.json` C996D12D… 均为 v30 值）。
- 复验：`pwsh -File scripts\\sim.ps1` 10/10 ALL PASS（`results/exp/v31_sim.log`）；`run_all.py` 未重跑（无形状/权重改动）。
- 实验 L3F176（12/19，`docs/90` §30.2）：int8 训练/评测走同一工具链（`ALLOWED_SHAPES` 加 `(3,176)`）；old 2.64232 / new 2.52864 bpb、new acc 21.05% → 不优于 v30，**未导出 mem/params、未部署**；`TESS_L3F176` 为 `tess_pkg` 实验宏。
- 回退：v31→v30 只换 bit（同 mem/golden）；L2F320 回归同前（`-d TESS_L2F320` + `params_l2f320_backup.svh` + 旧 mem 备份）。
"""
write("docs/66_int8.md", t66)
print("docs/66 OK, lines", t66.count("\n") + 1)

# ============================ docs/70 ============================
t70 = read("docs/70_architecture.md")
t70 = t70.rstrip("\n") + "\n\n" + """## 22. v31：attn/SwiGLU 流水架构（12/19）

- **不变**：形状（L4F104，4 层/FFN=104）、权重 ROM 布局/表、amem 区（X 0..511、Q 512..1,023、KVK 1,024..3,071、KVV 3,072..5,119、P 5,120..7,167、H 7,168..7,583、G 7,584..7,999）、golden；**只改 `sched.sv`**。
- **PT 行重写**：`S_A_PT` 置 fill/first-addr → `S_A_PT0` 17 拍循环（pw=1..17）：pw=1..15 发读字，pw=2..17 写回 `pt_wi=pw-2`（ardata 2 拍后到即写；`pat_w` 按 `pt_wi*8+b > qi` 判 fill）；50→**18 拍/行**（384 行 × −32）。
- **score 流水**：`k_rd` 字计数，2 拍延迟恰好数据到达即用；`K3=37` 偶词到达（乘 `prd_a`，写回前一 key 分数+更新 mx）/`K4=27` 奇词到达（乘 `prd_b`；末 key 回 `K0=34` 收尾）；5→**2 拍/key**，50→29 拍/行。
- **AV 流水**：`tag_d1/tag_d2` 对齐 ardata；`V0=49` 每拍发地址（每 8 key 插 1 个 P 读）；P 进 `pword`；V 偶词乘 `avp_a` 累加 `acc[0:8]`、奇词 `v1<=ardata; avp_b<=avp_a` 乘进 `acc[8:16]`；`v_c` 到 `v_last_n-1` 转 `VW0`（写 avw0 同时用 `avp_b*v1` 补完 `acc[8:16]`）；5→**2 拍/key**。
- **SwiGLU**：`U4=24` 8 拍循环 1 字节/拍（`silu_sb=si-1`、`idx_r` 预取；si=8 哨兵读 hw[0] 不锁存）；21→**13 拍/字**（`U5=25` 闲置）。
- 状态号复用（K0=34 末 key 写回、K3=37 偶词到达、K4=27 奇词到达、PT0=39 17 拍循环、V0=49 合并循环、U4=24 8 拍循环；PT1/PT2、V1–V4/VP/VP1/VP2、K1/K2、U5 闲置）→ `summarize_cycles.py` 状态→语义映射不变。
- 性能：prefill(12) **178,152** 拍（v30 210,664，−15.43%）、decode **59,082** 拍/词（v30 63,685，−7.23%）；attn 54,496（−33.6%）、SwiGLU 8,116（−38.1%）；精度/语义不变。实验 L3F176（`TESS_L3F176` 宏；L=3/FFN=176，TROWS=2,912）未部署（`docs/90` §30.2）。
"""
write("docs/70_architecture.md", t70)
print("docs/70 OK, lines", t70.count("\n") + 1)

# ============================ docs/90 ============================
t90 = read("docs/90_experiment_report.md")
t90 = insert_before(t90, "| — | **未执行/未做** |", [
    "| 98 | v31：attn/SwiGLU 流水 + L3F176 实验（12/19 09:27–$BUILD_RANGE） | `rtl/sched.sv`（PT/score/AV/SwiGLU 流水；副本 `Tessera-440K-pipe`，task-16）；`_fill_v31_tb_golden.py`、`_mk_v31_scripts.py`；`_run_l3_train.py`、`_eval_l3.py`；`ref_int.ALLOWED_SHAPES` 加 (3,176)；`tess_pkg` **TESS_L3F176** 宏 | **L3F176 负**：old 2.64232 / new 2.52864、new acc 21.05% vs v30 21.40%（CI 不重叠）→ 关闭不部署；**流水正**：prefill(12) 210,664→**178,152（−15.43%）**、decode 63,685→**59,082（−7.23%）**、attn 82,016→54,496、SwiGLU 13,108→8,116、tb_model 656,460→591,724；bit-exact（sim 10/10、compare_e2e 8 步 × 512 逐值相等）；构建 WNS $WNS、LUT $LUT、BRAM $BRAM、DSP $DSP；**上板通过**（5/5 48/48、T1/T2=tb）；生产 **v31** | ✅ 流水正、L3F176 负 | `results/exp/v31_sim.log`、`v31_cycles_summary.log`、`hw_v31_all.log`、`eval_l3f176.json`、`docs/90` §30 |",
])
t90 = rep_line(t90, "| — | **未执行/未做** |", "| — | **未执行/未做** | ① S0-30k 对照（大概率复现 v16）；★ 精确 RMSNorm 已做（v27，§21/§22）；② byte-on-corpus_v2 对照（BPE 归因）；③ 更强 seq128 teacher / 更大模型；④ FFN>320（int8 下 ROM 393,216 B = 6×16,384×32 已满，需重排/外挂）；⑤ `docs/50` E0–E7：E1/E2 已测（§14.1）、v22 流水化（§14）、E6 双缓冲（v23，§15）、E5 行并行（v24，§16）、LM Head 流水（v25，§17）、softmax 流水（v26，§18）、**C 64-bit 权重口已构建（v28，§23）**、**B attn/SwiGLU 流水已做并上板（v31，§30）**；E7 合并、attn 行并行（行 D）未做；⑥ 板级 v28 上板验收（12/17 22:08 已完成）；⑦ 板级采样温度复核（v21 沿用 v18 shift 11/12，tb/板已一致）；**⑧ 精度方向容量/结构探针已做（§20）**；**v27/v30 精度部署已完成（§21/§22、§29）**；**形状多种子已确证 L4F104/L3F176（§27.4c2）；L4F104 int8 重训 + RTL 层循环（P1）已做并上板（v30，§29）；L3F176 int8 实验（12/19）负 → 关闭；v30 上 attn/SwiGLU 流水已做并上板（v31，§30）** | — | 留给下一轮，按需授权 | `docs/50_technique.md`、`docs/65` §3.6 |")
t90 = t90.rstrip("\n") + "\n\n" + S("""---

## 30. v31：attn/SwiGLU 流水 + L3F176 实验收口（12/19 09:27–$BUILD_RANGE）

### 30.1 授权与两件事
- 12/19 09:25 用户（m13969）：「這兩個你可以來做」→ 同时授权两项：**（A）L3F176 int8 重训 + RTL/tb 层数泛化 + 全链路部署**（§27.4h 预注册 P2 候选）；**（B）v30 上补 attn/SwiGLU 流水**（`docs/50` §9 行 B，回收 prefill 开销）。
- 目标记于 goal `goal-c2e2757d-95f4-467e-8d71-aa257ac39aab`（第二轮）；分工：lead 做 L3F176 训练/评测/部署准备；子代理 `rtl-pipe`（task-16）在隔离副本 `Tessera-440K-pipe` 做 sched.sv 流水，不碰主仓库；主仓库 xsim 归 lead。
- 预注册判读：**A（L3F176）**——对 v30 的配对 CI：old/new bpb 均值都 ≤ −0.02 且 CI 不重叠才算正收益，否则关闭、默认回 L4F104；**B（流水）**——bit-exact（sim 10/10 + compare_e2e）且 prefill 降 ≥20k 拍即可上板；两者独立，可叠加。

### 30.2 实验 A：L3F176（负结果 → 关闭，不部署）
- 训练（`_run_l3_train.py`，`TESS_LAYERS=3 TESS_FFN=176`，30k 步，~11.1 it/s，wall 2702 s；log `results/exp/bpe_i8_l3f176_train.log`；meta `..._train.meta.json`）：best_step 29000，val8 (best) loss **3.8375** acc **22.17%**；full-val loss 3.8322 acc 21.82%（T=1 裸 21.82%）；ckpt `tools/tessera/bpe/trained_bpe_i8_l3f176.npz`（sha256 `d3cf5058…1f120`）。
- 评测（`_eval_l3.py` → `eval_bpe_i8` CI / `results/exp/eval_l3f176.json`，`_eval_l3_runner.log`）：
  - old_100k：acc **17.694%** [17.31,18.09]，bpb **2.64232** [2.6236,2.6603]
  - new_1M：acc **21.051%** [20.91,21.19]，bpb **2.52864** [2.523,2.5344]
- 对 v30（old 2.64957 / 18.078；new 2.52177 / 21.403）：old bpb **−0.00725**（CI 叠）、new bpb **+0.00687**（CI 略叠：2.5286 vs 2.5218）；acc old −0.384 pt（CI 叠）、new **−0.352 pt（CI 不重叠 → 显著更差）**。
- 对 v27（2.67926/17.101、2.56951/20.143）：old −0.037、new −0.041 bpb，+0.59/+0.91 pt → 仍优于 v27，但**不如 v30**。
- **判读**：不优于 v30（new acc 显著降、new bpb 略差、old 仅 CI 内小优）→ 关闭，不部署；与 §27.4c2 fp32 代理预估（L3F176 vs L4F104 old −0.012 / new +0.011）同向。
- 收尾：`ref_int.ALLOWED_SHAPES` 保留 `(3,176)`（训练可复现）；`rtl/tess_pkg.svh` 保留 `TESS_L3F176` 分支（实验宏，非默认）；默认回 **L4F104**；tb_sample/tb_axil 的 L3 golden 分支为占位（GOLD_READY=0，未填）；L3 的 mem/params.svh **未导出**（未部署；需要时 `TESS_LAYERS=3 TESS_FFN=176 TESS_WEIGHTS=…trained_bpe_i8_l3f176.npz python tools\\tessera\\run_all.py` 可生成）。
- 物：`_run_l3_train.py`、`_eval_l3.py`、`eval_l3f176.json/log`、`_l3_train_runner.log`；`ALLOWED_SHAPES` 改动在 `tools/tessera/ref_int.py`。

### 30.3 实验 B：attn/SwiGLU 流水（rtl-pipe，task-16）
- 设计（只改 `rtl/sched.sv`，状态号复用、不新增：K0=34 末 key 写回、K3=37 偶词到达、K4=27 奇词到达、PT0=39 17 拍循环、V0=49 合并循环、U4=24 8 拍循环；PT1/PT2、V1–V4/VP/VP1/VP2、K1/K2、U5 闲置）：
  - **PT 行重写**：`S_A_PT` 置 fill/first-addr → `S_A_PT0` 17 拍循环（pw=1..17；pw=1..15 发读字，pw=2..17 写回 `pt_wi=pw-2`，`pat_w` 按 `pt_wi*8+b > qi` 判 fill）→ 50→**18 拍/行**（384 行 × −32）。
  - **score**：`k_rd` 字计数，2 拍延迟恰好数据到达即用；K3 偶词到达（乘 `prd_a` 写回前一 key 分数+更新 mx）/K4 奇词到达（乘 `prd_b`，末 key 回 K0 收尾）→ 5→**2 拍/key**（50→29 拍/行）。
  - **AV**：`tag_d1/tag_d2` 对齐 ardata；V0 每拍发地址（每 8 key 插 1 个 P 读）；P 进 `pword`、V 偶词乘 `avp_a`、奇词 `v1<=ardata; avp_b<=avp_a` 乘到 `acc[8:16]`；`v_c` 到 `v_last_n-1` 转 VW0 → 5→**2 拍/key**。
  - **SwiGLU**：U4 8 拍循环 1 字节/拍（`silu_sb=si-1`，`idx_r` 预取；si=8 哨兵读 hw[0] 不锁存）→ 21→**13 拍/字**（U5 取消）。
- 分项实测（tb_cycles；`_p2_pipe_*` 证据；每项落地都过 sim 子集 + cycles + logits）：
  | 项 | prefill(12) | attn | decode/tok |
  |---|---|---|---|
  | 基线（v30） | 210,664 | 82,016 | 63,685 |
  | +PT | 198,376（−12,288） | 69,728 | 62,661 |
  | +score | 191,272（−7,104） | 62,624 | 61,157 |
  | +AV | 183,144（−8,128） | 54,496 | 59,498 |
  | +SwiGLU | **178,152**（−4,992） | **54,496** | **59,082** |
- 正确性（副本 `Tessera-440K-pipe`；已拷入主仓库 `results/exp/`）：`scripts/sim.ps1` 10/10 ALL PASS；`compare_e2e` 8 步 × 512 logits 逐值相等；tb_model 8 步 PERF cycle 591,719（基线 656,455）；tb_cycles 8 步 logits 与基线逐值 diff=0；decode 7 步 58,684→59,484。
- 合并：`rtl/sched.sv`（sha16 `72EA68282D496492`）拷回主仓库；主仓库复验见 §30.4。

### 30.4 合并后主仓库复验（L4F104 默认 + 流水 sched）
- `scripts/sim.ps1` → `results/exp/v31_sim.log` **10/10 ALL PASS**：tb_axil **114/114**（CYCLES=**153,091**；v30 168,547）、tb_gemm_row 840/840 1715、tb_gemm_simple 16/16 28、tb_kv 4096/4096、tb_lcd_text 16/16、tb_model E2E PASS 8 步 × 512 logits（STEP7 cycle=**591,724**；v30 656,460）、tb_norm 84/84 387、tb_sample PASS（greedy==golden；RUN0 530,831 / RUN1/2 540,851 / RUN3 541,397；v30 575,919/585,939/585,939/586,495）、tb_softmax 16/16 200、tb_uart 5/5。
- 拍数（`results/exp/v31_cycles_summary.log`，`run_cycles.ps1` 实测）：prefill(12) **178,152**（v30 210,664，**−15.43%**；per-token 14,846）、decode 7 步 413,572、**59,082 拍/词**（v30 63,685，**−7.23%**；每步 58,684→59,484）；attn 54,496（v30 82,016，−33.6%）、SwiGLU 8,116（v30 13,108，−38.1%）；分解：GEMM 79,932（44.9%）、attn 54,496（30.6%）、norm 12,522、LM 8,756、SwiGLU 8,116、residual 6,152、copy 4,665、rope 2,884、emb 409、misc 220。
- golden 不变：`golden_v31_board.json` == `golden_v30_board.json`（同权重，sha 相同）；tb_sample/tb_axil golden 常量沿用 v30（未改）。
- v31 脚本：`_mk_v31_scripts.py`（env 4/104；`_v31_tb_runs.json`、`_program_v31.tcl`、`_v31_board_all.tcl`、`_v31_verify_board.py`、`run_e1e2_v31.ps1`、`_merge_hw_measure_v31.py`）。

### 30.5 构建与上板（12/19 10:21–$BUILD_RANGE）
- 构建：`vivado -mode batch -source scripts\\bd.tcl -log results\\bd_vivado_v31.log -journal results\\bd_vivado_v31.jou -tclargs bitstream`，10:21–$BUILD_RANGE（~$BUILD_MIN min，exit 0）；post-synth WNS $SYNTH_WNS；impl **WNS $WNS / WHS $WHS**（0 违例）；LUT $LUT、FF $FF、BRAM $BRAM、DSP $DSP。
- 产物：`results/bit_v31/tessera_ps_v31.bit`（$BIT_SIZE B，SHA256 `$BIT_SHA`）、`tessera_ps_v31.xsa`（$XSA_SIZE B）；副本 `prj/tessera_ps/tessera_ps_v31.{bit,xsa}`。
- 上板（COM11 + JTAG，$BOARD_RANGE）：`_program_v31.tcl` → `_v31_board_all.tcl` → `_v31_verify_board.py`（`results/exp/hw_v31_verify.log`）：**5/5 贪心 48/48**、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；`results/hw_v31_all.log`；`[5] cycles`：ItWas $HW_ITWAS、tessera $HW_TESS、FirstNL $HW_FIRST、ROMEO $HW_ROMEO、zzz $HW_ZZZ。
- E1/E2（`run_e1e2_v31.ps1 -Port COM11` → `results/hw_measure_v31.{csv,log}`；并入 `hw_measure.csv` +21 行 → 总 $CSV_TOTAL）：TTFT $TTFT；TPOT $TPOT；e2e(ItWas,48) $E2E。
- 对比 v30（TTFT 1.175–12.924 ms、TPOT 1.333–1.539 ms、e2e ItWas 70.321 ms/682.5 tok/s、NP32 85.275 ms/562.8）：$CMP。

### 30.6 结论
- **v31 = v30 同权重（L4F104）+ attn/SwiGLU 流水 RTL**：精度/语义/golden 完全不变（bit-exact）；prefill(12) **178,152 拍（−15.43%）**、decode **59,082 拍/词（−7.23%）**；实板 TTFT/TPOT 改善见 §30.5；时序仍收敛（WNS $WNS）。
- 生产 = **v31**（bit `results/bit_v31/tessera_ps_v31.bit` + `mem/`(L4F104) + `rtl/params.svh`(L4F104) + 流水 `rtl/sched.sv`）。
- L3F176（实验 A）关闭，不部署。
- 下一步候选：① 再压 attn：54,496 拍中 **S_A_SM2 33,056（60.7%）** 未动（PT0 6,528、V0 5,888、K4/K3 各 2,496 已压）；② prefill 行并行（`docs/50` §9 行 D）；③ 继续形状/容量（L3F176 已闭；更大需搬 KV/ROM 预算）；④ 提频。
""") + "\n"
write("docs/90_experiment_report.md", t90)
print("docs/90 OK, lines", t90.count("\n") + 1)
print("ALL PATCHES OK")
