# -*- coding: utf-8 -*-
"""v28 docs patch（64-bit 权重口）：README / docs/90 / docs/20 / docs/30 / docs/50 / docs/66 / docs/70 / CONTRACT。12/17"""
import json
from pathlib import Path

T = Path(__file__).resolve().parents[2]
F = json.loads((T / "results/exp/_v28_facts.json").read_text(encoding="utf-8"))
assert F.get("wns_impl", "TBD") != "TBD", "先填 results/exp/_v28_facts.json"


def rep(rel, pairs):
    p = T / rel
    s = p.read_text(encoding="utf-8")
    n = 0
    for a, b in pairs:
        if a in s:
            s = s.replace(a, b, 1)
            n += 1
        else:
            print(f"  MISS {rel}: {a[:70]!r}")
    p.write_text(s, encoding="utf-8")
    print(f"{rel}: {n}/{len(pairs)}")


# ============================== README §0 ==============================
p = T / "README.md"
s = p.read_text(encoding="utf-8")
i0 = s.index("## 0. 当前状态")
i1 = s.index("## 1. 模型")
new0 = f"""## 0. 当前状态（2026-12-17，v28 = v27 + 64-bit 权重口：仿真+构建通过；**上板待板卡重连**；decode **58.4k 拍/token（1.85×）**、prefill(12) **234,292 拍（−4.5%）**）

| 项 | 状态 |
|---|---|
| **v28（12/17 12:14–{F['build_end']}，64-bit 权重口）** | 权重 ROM 改 **6×16,384×32 同址读 + 2 位组 mux 拼 64-bit 字**（96 RAMB36，与 v27 相同；`probe4` 实测）；`waddr[15:0]/wdata[63:0]` 贯通 `tess_axil`/`tess_top`/`sched`/`gemm_row`；`make_hexmem` 出 `w0..w5.mem`；`gemm_row` 1 字/拍载入（E=klen/8 拍/行，公式 `4E+(nq−1)·max(4E,nt·(E+4))+nt·(E+4)`，nt=1 特例 `4E·nq+E+4`）；LM Head 1 拍/切片（18 拍/行）；emb 16 字/token。仿真 **10/10 ALL PASS**（tb_model 8 步总拍 **643,427**，v27 1,002,549 → **−35.8%**）；构建 post-synth WNS **+{F['wns_synth']}**、impl **+{F['wns_impl']} / +{F['whs_impl']}**（TNS/THS 0、0 违例）；LUT **{F['lut_total']}**、FF {F['ff']}、BRAM **{F['bram']}/140**、DSP **{F['dsp']}**。 |
| **板上逐 token 对拍** | ⏳ **待板卡连接**（12:45/12:57 检查：本机无 COM 端口、无 CH340/FTDI 设备、`xsdb` 无目标）。bit 已归档 `results/bit_v28/tessera_ps_v28.bit`（SHA256 `{F['bit_sha']}`，4,045,674 B）。连上后：`xsdb.bat results\\_program_v28.tcl` → `xsdb.bat results\\_v28_board_all.tcl` → `python results\\_v28_verify_board.py` → 重跑 `_program_v28.tcl` → `pwsh -File results\\exp\\run_e1e2_v28.ps1 -Port COM11` |
| 默认 prompt `It was the best of times, it was`（12 BPE token） | 贪心 48 token = golden **48/48**（v28 与 v27 权重/语义相同、golden 未变；仿真 tb_model/tb_sample 已验） |
| `zzzzzzzz` / `First:\\n\\n` / `ROMEO:` / `tessera!` | 贪心 48 token = golden 48/48（仿真已验；上板待重连） |
| **采样** | T=1 两次逐位一致；T1/T2 前 8 = `[65,15,0,39,93,83,222,121]` / `[109,62,174,104,207,73,167,105]`（与 v27 相同；仿真 tb_sample 已验） |
| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb：tb_axil **118/118**、tb_gemm_row 144/144 **cycles=772**、tb_gemm_simple 16/16 **cycles=32**、tb_kv 2048/2048、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等 **cycle=643,427**、tb_norm 84/84 cycles=387、tb_sample PASS、tb_softmax 16/16 200、tb_uart 5/5） |
| 时序/资源（v28） | 实现后 **WNS +{F['wns_impl']} ns / WHS +{F['whs_impl']} ns**（post-synth +{F['wns_synth']}；TNS/THS 0，0 违例）；Slice LUT **{F['lut_total']}**、FF {F['ff']}、BRAM **{F['bram']}/140**（{F['ramb36']} RAMB36 + {F['ramb18']} RAMB18）、DSP **{F['dsp']}** |
| **v28 改了什么** | ① ROM 6×16,384×32 数组 + 同址读 + 2 位组 mux → 64-bit 权重口（`mem/hex/w0..w5.mem`）；② `gemm_row` 64-bit：1 字/拍载入（E 拍/行）、`wbase/waddr` 16-bit、新载入公式；③ LM Head 1 拍/切片（16×S_M4 + S_M4B + S_M3；首行 S_M2 共 19 拍/行）；④ emb 16 字/token（`S_E1/S_E2/S_E3`，2 拍/字）；⑤ `sched` 基址 = `A_*/8`、`wb_*`/`c_waddr`/`gemm_waddr` 16-bit、`wb_gate_ch = wb + gch*2048`；⑥ `make_hexmem.py`/`run_all.py` 自检/`export_mem.py`/`ref_int.py`（N_ARRAYS=6, ARRAY_DEPTH=16,384）、`scripts/bd.tcl`、6 个 tb 的权重模型；`probe4` 证实 6×16,384×32 = 96 RAMB36（同 v27）。 |
| **v27 历史（12/17 00:45，精确 RMSNorm + 重训 BPE-int8，bpb −0.137/−0.167）** | 已被 v28 取代（权重/语义不变）；bit `results/bit_v27/tessera_ps_v27.bit`（SHA256 `BBB5FF7C…27EFC9`）；`docs/90` §21–§22 |
| **v26/v25/v24/v23/v22/v21/v20 历史** | 见 `docs/90` §12–§18；bit 存档 `results/bit_v2x/`（v16–v23 当时误删，v23 可由 `106a9cc` 重建） |
| **已知限制（仍在）** | ① 吞吐：v28 decode **58,449 拍/token** = 权重流（64-bit 口下限 **49,216** 拍）的 **84%**（GEMM 41.5k + LM 8.8k ≈ 98% 流下限）+ attn 5.1k + SwiGLU 1.7k + 其余 ~2.2k；再提速需更宽权重口（BRAM 无空间）或提频/多 bank；prefill 19,524 拍/token（GEMM 12.6k 64% + attn 3.4k 18% + SwiGLU 1.7k 9% + LM 0.7k 4% + 其余 5%）；② 规模 393,728 参数（int8 ROM 393,216 B = 6×16,384×32 已满）；③ 精度：BPE-int8 只到"局部通顺的碎片"（v27 2.57 bpb）；结构主因（精确 RMSNorm）已落地，容量（L3/F384）与温度已排除（`docs/90` §20–§21） |

**复现**：
1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb）
2. 出 bit：`vivado -mode batch -source scripts\\bd.tcl -tclargs bitstream` → `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps/tessera_ps.xsa`
3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v28.tcl` → `xsdb.bat results\\_v28_board_all.tcl` → `python results\\_v28_verify_board.py` → 重跑 `_program_v28.tcl` → `pwsh -File results\\exp\\run_e1e2_v28.ps1 -Port COM11`
4. 调试与账：`docs/90_experiment_report.md`（v28 见 §23、v27 见 §21–§22、v26 见 §18、v25 见 §17、v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §17、`docs/30_build.md` §18
5. 回退 v27：v28 与 v27 权重/语义/golden 相同，**只换 bit**（`results/bit_v27/tessera_ps_v27.bit`；v27 源码 = `git checkout 4a96d39 -- rtl/ tb/ tools/ mem/ results/vectors` 后 `run_all` + 重建）。

"""
s = s[:i0] + new0 + s[i1:]
p.write_text(s, encoding="utf-8")
print("README §0 replaced")

rep("README.md", [
    ("`[PASS] 144/144`（cycles=1412）", "`[PASS] 144/144`（cycles=772）"),
    ("`[PASS] 16/16`（cycles=44）", "`[PASS] 16/16`（cycles=32）"),
    ("总拍 1,002,549）", "总拍 643,427）"),
    ("自检（v27：`results/exp/deploy_v27_run_all.log`，exit 0）：",
     "自检（v28：`results/exp/deploy_v28_run_all.log`，exit 0）："),
    ("1. **流水化到瓶颈即止**：v22 后 gemm_row 每 8 MAC 1 拍（峰值 8 MAC/cycle）；v23 双缓冲后 K=128 行 load 32 拍 = run 32 拍；v25 后 LM Head 2 拍/切片；v26 后 softmax 流水。v27 decode 109.6k 拍/token ≈ GEMM 76% + LM Head 15% + attn 6%；GEMM 已到 32-bit 权重口下限（98,432 拍）的 90%，再上台阶要 64-bit 权重口（C）。换来的是每个模块都能被逐字节验证。",
     "1. **流水化到瓶颈即止**：v22 后 gemm_row 每 8 MAC 1 拍；v23 双缓冲；v25 LM Head 2 拍/切片；v26 softmax 流水；**v28 64-bit 权重口（6×16,384×32 同址读拼 64-bit 字）**：decode **58,449 拍/token** = 权重流下限 49,216 拍的 **84%**（GEMM+LM 50.2k ≈ 98% 流下限）、prefill(12) **234,292 拍**；GEMM prefill 已到 4 行×8 MAC 的激活读口上限、decode 已近 64-bit 权重流下限（再快需更宽口/提频）。换来的是每个模块都能被逐字节验证。"),
    ("6. **FFN 未扩容**：生产 FFN=320；`tess_pkg.FFN` 可配，但 int8 下 3×32-bit ROM 每组 32,768 字已用满",
     "6. **FFN 未扩容**：生产 FFN=320；`tess_pkg.FFN` 可配，但 int8 下 ROM 393,216 B（6×16,384×32）已满"),
    ("8. **吞吐仍可再上台阶**：v27 decode 109.6k 拍/token（2.19 ms @50 MHz，实测 456 tok/s）、prefill(12) 245.4k 拍（4.91 ms）、prefill(32) 13.44 ms（较 v21 提速 decode 2.6×、prefill 8.9×）；E6 双缓冲/LM Head 流水/softmax 流水已做均已做（§0），剩余候选 C（64-bit 权重口，decode 1.57×）/ B（attn 流水，prefill −2.2%）/ D（attn 行并行）；16-lane 在 int8 口径下不适用；见 `docs/50_technique.md` §9。",
     "8. **吞吐仍可再上台阶**：v28 仿真 decode **58.4k 拍/token**（2.17→1.17 ms 当量）、prefill(12) **234.3k 拍**；相对 v21（283k / 1.47M 拍、decode 197 tok/s）累计 decode **~4.8×**、prefill **~6.2×**。已做：E6 双缓冲、LM Head 流水、softmax 流水、E5 行并行、C 64-bit 权重口（§0）；剩余候选 B（attn 流水，prefill −2.2%）、D（attn 行并行 ~1.5%）、E7 合并；16-lane 在 int8 口径下不适用；见 `docs/50_technique.md` §9。"),
])

# ============================== docs/90 §23 + ledger ==============================
p = T / "docs/90_experiment_report.md"
s = p.read_text(encoding="utf-8")
sec23 = f"""

## 23. v28：64-bit 权重口（12/17 12:14–{F['build_end']}；结构改动，权重/语义/golden 不变）

> 目标：按 `docs/50_technique.md` §9 候选 **C**，把权重口从 32 bit/拍 提到 64 bit/拍，突破 decode "每拍 4 字节权重"的 load 下限（98,432 拍 → 49,216 拍）。

### 23.1 方案：为什么是 6×16,384×32 而不是 1×49,152×64

- 需求：393,216 B 权重 → 49,152 个 64-bit 字；每拍读 1 个 64-bit 字。
- Vivian 探针（`results/synth_int8rom4/`，`scripts/int8rom_probe4`）：**6 个 16,384×32 数组（同址读 + 2 位组 mux 拼 64-bit 字）→ 96 RAMB36**；单 49,152×64 数组按 Vivado 映射（`tile = 位宽 × ceil(深度/32768)`，深 >32,768 拆）为 **128 块**（v27 的 3×32,768×32 也是 96 块）→ 选 6×16,384×32（与 v27 同 96 块，BRAM 不增）。
- 布局：64-bit 字下标 k（0..49,151）→ `pair = k>>14`（0..2）、`off = k&0x3FFF`；数组 `2p` 存低 32 位、`2p+1` 存高 32 位；`waddr = {{pair[1:0], off[13:0]}}`，`wdata = {{wm[2p+1][off], wm[2p][off]}}`（2 拍读延迟，与原 32-bit 相同）。
- 与权重/语义/golden **完全无关**：`w.mem` 字节序不变，只有内存打包/读法/拍数变。

### 23.2 工具链改动

- `tools/tessera/make_hexmem.py`：w.mem → `mem/hex/w0..w5.mem`（6 数组 × 16,384 行 × 8 hex 小端），自检还原字节流 == w.mem；`gram/detok/prompt` 不变。
- `tools/tessera/export_mem.py`：notes 改 64-bit 权重口；`params.json` 的 `n_arrays=6, array_depth=16,384`。
- `tools/tessera/ref_int.py`：`N_ARRAYS=6, WROM_DEPTH=ARRAY_DEPTH=16,384`。
- `tools/tessera/run_all.py`：hexmem 自检/数组边界断言改 6 数组（自检项：6×16,384=98,304；w0..w5 还原 == w.mem）。结果：**exit 0 全部通过**（`results/exp/deploy_v28_run_all.log`；权重/golden/自检数字与 v27 相同——确定性 md5 `6fe6eb4b0c2f`、fp32 余弦 0.9990/0.9986、argmax 10/12、Torch 对拍 0 不等）。
- `scripts/bd.tcl`：`$readmem` 文件列表 → `{{w0..w5,gram,detok}}.mem`。
- 踩坑：`run_all.py` 的 hexmem 自检最初按旧 3×32,768 检查（w0 16384 行报"格式错"）→ 改 6 数组后通过；另一处 `buf.tobytes()` 因 `buf` 是 int64 数组要先 `np.asarray(buf, np.uint8)`。

### 23.3 RTL 改动

- `rtl/tess_axil.sv` / `rtl/tess_top.sv`：`wm0..wm5` 各 `[0:16383]`、`$readmemh("mem/hex/w0..w5.mem")`；读口 `wq0..wq5` + `wsel_r=waddr[15:14]` + 2 位组 mux；`f_wmem(input [15:0])` 返回 64-bit 字（DBG 用）；`dbg_waddr_d[15:0]`、DBG slot `{{waddr[15:0], wdata[15:0]}}` 形状不变。
- `rtl/gemm_row.sv`：`wbase/waddr` 16-bit、`wdata` 64-bit；载入 1 个 64-bit 字/拍（原 2 拍/行 → 1 拍/行，`E=klen/8` 拍/行）；`wrow` 直接写 64-bit；载入/运行公式 `4E+(nq−1)·max(4E, nt·(E+4))+nt·(E+4)`，nt=1 特例 `4E·nq+E+4`。
- `rtl/sched.sv`：基址 `A_*/8`（`AEW=0, BWQ0=8192, BWK0=10240, BWV0=10752, BWO0=11264, BGA0=13312, BUP0=18432, BDN0=23552, …`）；`c_waddr/g_wbase/gemm_waddr/wb_*` 16-bit；`wb_gate_ch = wb + {{3'b0,gch,11'd0}}`；emb 改 16 字/token（`S_E1/S_E2/S_E3`，2 拍/字，`c_waddr=AEW+etok*16+ew`、`c_wrdata=wdata`、`c_wrsel=FF`）；LM Head 改 1 拍/切片：`S_M2`→`S_M3`→16×`S_M4`→`S_M4B`（`msum=Σmp[0..7]` 单 20-bit；`S_M4` 捕获 `mp[i]=xl[mk][i]×wdata[i]` 并 `macc+=msum`；总 18 拍/行，首行 19），`S_M4C` 删除。
- `tb/`（子代理 `tbc` 改，后由 lead 复核）：`tb_gemm_row`（WW=16384、wbase=16376 跨 pair、6 数组 + 64-bit 读、`wrd64`、新公式）、`tb_gemm_simple`（`nt=2, nrows=8, klen=16` → 32 拍）、`tb_model/tb_sample/tb_cycles`（6 数组 64-bit 载入）、`tb_axil`（DBG ROM slot `{{waddr[15:0], wdata[15:0]}}`、拍数上界 100k–2M、emb 槽 `36*16`）。
- `results/exp/tb_cycles.sv`：周期直方图 tb 同步改 64-bit 权重模型。

### 23.4 仿真（`results/exp/deploy_v28_sim.log`，12:43:10–12:46:56）

**10/10 ALL PASS**：tb_axil **118/118**；tb_gemm_row 144/144 **cycles=772**（v27 1412）；tb_gemm_simple 16/16 **cycles=32**（v27 44）；tb_kv 2048/2048；tb_lcd_text 16/16；tb_model E2E 8 步 × 512 logits **逐值相等**，总拍 **643,427**（v27 1,002,549 → **−35.8%**；step0 prefill(12) **234,292**）；tb_norm 84/84 cycles=387；tb_sample PASS（greedy `[61,98,121,73,109,163,108,79]`；T1 `[65,15,0,39,93,83,222,121]`；T2 `[109,62,174,104,207,73,167,105]`，与 v27 逐位相同 → 数值等价成立）；tb_softmax 16/16 200；tb_uart 5/5。

### 23.5 周期拆解（`results/exp/cycles_summary_v28.txt`）

- prefill(12) **234,292**（v27 244,506 → −4.2%）：GEMM 150,614（64.3%；WQ 15,490、WK 3,970、WV 3,970、WO 15,490、GATE 38,790、UP 38,790、DOWN 34,114）+ attn 41,008（17.5%）+ SwiGLU 20,162（8.6%）+ LM 8,756（3.7%）+ norm 6,326 + rope 1,442 + emb 409 + residual 3,076 + copy 2,357 + misc 142。
- decode **58,449 拍/token**（v27 108,089 → **1.85×**）：GEMM 41,470（70.9%：WQ 4,138、WK 1,066、WV 1,066、WO 4,138、GATE 10,366、UP 10,366、DOWN 10,330）+ LM 8,756（15.0%）+ attn 5,093（8.7%）+ SwiGLU 1,682（2.9%）+ norm 650 + rope 122 + emb 35 + residual 260 + copy 245 + misc ~136。
- 对照流下限：权重 393,728 B ÷ 8 B/拍 = **49,216 拍**；GEMM+LM = 50,226 拍 ≈ 98% 流下限；decode 总拍 = 49,216/58,449 = **84%**。→ decode 已到 64-bit 权重口的下限附近；再快只能换更宽权重口（BRAM 无空间）、提频或多 bank；prefill 每 token 19,524 拍（GEMM 12.6k + attn 3.4k + SwiGLU 1.7k + …）。

### 23.6 构建（`results/bd_vivado_v28.log`，{F['build_start']}–{F['build_end']}，{F['impl_min']} min，exit 0）

- post-synth WNS **+{F['wns_synth']}**；post-impl **WNS +{F['wns_impl']} / WHS +{F['whs_impl']}**（TNS/THS 0、0 失败端点；50 MHz 满足）；Slice LUT **{F['lut_total']}**（{F['lut_logic']} logic + {F['lut_mem']} mem）、FF **{F['ff']}**、BRAM **{F['bram']}/140**（{F['ramb36']} RAMB36 + {F['ramb18']} RAMB18）、DSP **{F['dsp']}**。（v27：LUT 16,266、FF 6,286、BRAM 116.5、DSP 66、WNS +2.381/0.058。）
- 产物：`results/bit_v28/tessera_ps_v28.bit`（4,045,674 B，SHA256 `{F['bit_sha']}`）、`tessera_ps_v28.xsa`（{F['xsa_bytes']} B，`{F['xsa_sha']}`）；报告 `results/exp/int8_v28_synth/`；副本 `prj/tessera_ps/tessera_ps_v28.{{bit,xsa}}`。
- 构建注意：`prj/tessera_ps` 已清空重建（保留 v27 的 impl 通过增量规则失效 → 干净重建）；BD 仍为同一 `tessera_ps`（tess_axil 模块端口不变）。

### 23.7 上板：待板卡重连

- 12:45–12:57 检查：`[System.IO.Ports.SerialPort]::GetPortNames()` = `[]`；`Get-PnpDevice -PresentOnly` 无 CH340/FTDI；`xsdb connect; targets` 无目标 → 本机无板卡 USB → v28 **未上板**（权重/语义/golden 与 v27 相同，仿真 tb_model/tb_sample 已逐值验证；板级验收待重连）。
- 重连后脚本已备好（由 v27 脚本复制生成）：`_program_v28.tcl`、`_v28_board_all.tcl`、`_v28_verify_board.py`、`run_e1e2_v28.ps1`、`_merge_hw_measure_v28.py`。预期：5/5 贪心 48/48；板级 `[5]` 拍数 ≈ v27 × 0.54（`ItWas` 5,485,549 → ~2.9M）；TTFT(12) ≈ 5.24→**~2.9 ms**、TPOT ≈ 2.193→**~1.18 ms**（~850 tok/s）、48-token e2e ≈ 107→**~58 ms**。

### 23.8 结论

64-bit 权重口（6×16,384×32 同址读拼字）在 **BRAM 不增（116.5/140）** 的前提下把 decode 从 108,089 压到 **58,449 拍/token（1.85×）**、prefill(12) 244,506→234,292（−4.2%）；全量 10 tb ALL PASS 且 logits/采样与 v27 逐位一致；构建时序通过（WNS +{F['wns_impl']}）。**上板验收待板卡重连**（权重/语义/golden 不变，只需换 bit）。下一步候选见 `docs/50` §9：B（attn 流水，prefill −2.2%）、D（attn 行并行）、E7 合并；decode 已近 64-bit 权重流下限（84%），继续提速需更宽权重口或提频。
"""
s = s.rstrip("\n") + "\n" + sec23
# ledger rows 76..80
row75 = "| 75 | v27 上板 + E1/E2（00:46–00:55） |"
idx = s.index(row75)
end = s.index("\n", idx)
rows = """
| 76 | v28 方案与 ROM 组织（12/17 12:14–12:20） | `docs/50` §9 候选 C；`int8rom_probe4`（6×16,384×32 = 96 RAMB36；单 49,152×64 = 128 块 → 不选）；写 `results/exp/C_spec.md` | 方案定稿：6 数组同址读拼 64-bit 字；`probe4` 实测 96 块 ✓ |
| 77 | v28 工具链（12:20–12:25） | `make_hexmem.py` 6 数组（`w0..w5.mem`，自检还原）、`bd.tcl` 列表、`export_mem.py`/`ref_int.py`（N_ARRAYS=6/ARRAY_DEPTH=16384）、`run_all.py` hexmem 自检改 6 数组 | `run_all` exit 0 全部通过（`deploy_v28_run_all.log`；自检数字同 v27）；踩坑：旧 3×32,768 自检 + `buf` int64 需转 uint8 |
| 78 | v28 RTL + tb（12:22–12:43） | `gemm_row.sv`/`tess_axil.sv`/`tess_top.sv`/`sched.sv` 64-bit；`tbc` 子代理改 6 个 tb（tb_gemm_row/simple/model/sample/cycles/axil）；`run_all` → `sim.ps1` | xvlog 0 error；tb 单跑 PASS（772/32/118）；全量 sim 10/10 ALL PASS（tb_model 总拍 **643,427**，−35.8%）；`tb_sample` 与 v27 逐位相同 |
| 79 | v28 周期拆解（12:37–12:43） | `tb_cycles.sv`（64-bit 权重模型）→ `cycles_summary_v28.txt` | prefill(12) **234,292**（−4.2%）；decode **58,449 拍/token**（1.85×；GEMM 41,470 + LM 8,756 ≈ 98% 流下限；总拍 84% 流下限） |
| 80 | v28 构建（12:43–13:0x） | `bd.tcl` 干净重建；`_mk_v28_scripts.py` 生成 board/E1E2 脚本与 golden | post-synth +{F['wns_synth']}、impl **+{F['wns_impl']}**/{F['whs_impl']}；LUT {F['lut_total']}、FF {F['ff']}、BRAM {F['bram']}/140、DSP {F['dsp']}；bit SHA `{F['bit_sha']}`；**上板待板卡重连**（本机无 COM/FTDI/xsdb 目标） |
"""
s = s[:end] + rows + s[end:]
s = s.replace(
    "| — | **未执行/未做** | ① S0-30k 对照（大概率复现 v16）；★ 精确 RMSNorm 已做（v27，§21/§22）；② byte-on-corpus_v2 对照（BPE 归因）；③ 更强 seq128 teacher / 更大模型；④ FFN>320（int8 下 3×32-bit 已用满 32,768 字，需重排 ROM/外挂存储）；⑤ `docs/50` E0–E7：E1/E2 已测（§14.1）、v22 流水化已做（§14.3）、**E6 双缓冲已做（v23，§15）**；**E5 已做（v24 行并行 4 行/拍，§16）**；**LM Head 流水已做并构建（v25，§17；上板待板卡重连）**；E7 合并、attn 行并行未做；16-lane int4 在 int8 口径下不适用；⑦ 板级采样温度复核（v21 沿用 v18 shift 11/12，tb/板已一致）；**⑧ 精度方向容量/结构探针已做（§20）** | — | 留给下一轮，按需授权 | `docs/50_technique.md`、`docs/65` §3.6 |",
    "| — | **未执行/未做** | ① S0-30k 对照（大概率复现 v16）；★ 精确 RMSNorm 已做（v27，§21/§22）；② byte-on-corpus_v2 对照（BPE 归因）；③ 更强 seq128 teacher / 更大模型；④ FFN>320（int8 下 ROM 393,216 B = 6×16,384×32 已满，需重排/外挂）；⑤ `docs/50` E0–E7：E1/E2 已测（§14.1）、v22 流水化（§14）、E6 双缓冲（v23，§15）、E5 行并行（v24，§16）、LM Head 流水（v25，§17）、softmax 流水（v26，§18）、**C 64-bit 权重口已构建（v28，§23；上板待板卡重连）**；E7 合并、attn 行并行、B（attn 流水）未做；⑥ 板级 v28 上板验收（等板卡重连）；⑦ 板级采样温度复核（v21 沿用 v18 shift 11/12，tb/板已一致）；**⑧ 精度方向容量/结构探针已做（§20）**；**v27 精度部署已完成（§21/§22）** | — | 留给下一轮，按需授权 | `docs/50_technique.md`、`docs/65` §3.6 |",
    1,
)
p.write_text(s, encoding="utf-8")
print("docs/90 §23 + ledger rows 76-80 + 未执行 row updated")

# ============================== docs/20 §17 ==============================
d20 = f"""

## 17. v28（64-bit 权重口）仿真 + 构建 + 周期（12/17 12:14–{F['build_end']}；**上板待板卡重连**）

- 改动：ROM 改 **6×16,384×32 数组同址读 + 2 位组 mux 拼 64-bit 字**（96 RAMB36 不变；`probe4`）；`tess_axil`/`tess_top` 读口、`sched` 基址 `A_*/8` + `c_waddr/gemm_waddr/wb_*` 16-bit + emb 16 字/token + LM Head 18 拍/行、`gemm_row` 1 字/拍载入（`wdata[63:0]`，公式 `4E+(nq−1)·max(4E,nt(E+4))+nt(E+4)`，nt=1 → `4E·nq+E+4`）。权重/语义/golden 不变。
- 仿真（`results/exp/deploy_v28_sim.log`，**10/10 ALL PASS**）：tb_axil 118/118；tb_gemm_row 144/144 **cycles=772**（v27 1412）；tb_gemm_simple 16/16 **cycles=32**（v27 44）；tb_kv 2048/2048；tb_lcd_text 16/16；tb_model E2E 8 步 × 512 logits 逐值相等（**cycle=643,427**，v27 1,002,549 → **−35.8%**；step0 234,292）；tb_norm 84/84 cycles=387；tb_sample 贪心 `[61,98,121,73,109,163,108,79]`、T1 `[65,15,0,39,93,83,222,121]`、T2 `[109,62,174,104,207,73,167,105]`（与 v27 逐位相同）；tb_softmax 16/16 200；tb_uart 5/5。
- 周期（`results/exp/cycles_summary_v28.txt`）：prefill(12) **234,292**（v27 244,506 → −4.2%）；decode **58,449 拍/token**（v27 108,089 → **1.85×**）；GEMM+LM=50,226 ≈ 64-bit 权重流下限 49,216 的 98%；总拍 = 下限的 84%。
- 构建（`results/bd_vivado_v28.log`，{F['build_start']}–{F['build_end']}，{F['impl_min']} min，exit 0）：post-synth WNS **+{F['wns_synth']} ns**；impl **WNS +{F['wns_impl']} / WHS +{F['whs_impl']}**（TNS/THS 0、0 失败端点）；LUT **{F['lut_total']}**（{F['lut_logic']} + {F['lut_mem']}）、FF **{F['ff']}**、BRAM **{F['bram']}/140**（{F['ramb36']}+{F['ramb18']}）、DSP **{F['dsp']}**。报告 `results/exp/int8_v28_synth/`。
- 产物：`results/bit_v28/tessera_ps_v28.bit`（4,045,674 B，SHA256 `{F['bit_sha']}`）、`tessera_ps_v28.xsa`（{F['xsa_bytes']} B，`{F['xsa_sha']}`）；副本 `prj/tessera_ps/`。
- **上板：未做**（12:45–12:57 本机无 COM/CH340/FTDI、`xsdb no targets`）。重连后：`_program_v28.tcl` → `_v28_board_all.tcl` → `_v28_verify_board.py` → `_program_v28.tcl` → `run_e1e2_v28.ps1 -Port COM11`；预期 TTFT(12) ≈ 2.9 ms、TPOT ≈ 1.18 ms、e2e(ItWas) ≈ 58 ms（~850 tok/s）。
"""
p20 = T / "docs/20_verify.md"
s20 = p20.read_text(encoding="utf-8").rstrip("\n") + d20
p20.write_text(s20, encoding="utf-8")
print("docs/20 §17 appended")

# ============================== docs/30 §18 ==============================
d30 = f"""

## 18. v28（64-bit 权重口）构建与上板（12/17 12:14–{F['build_end']}）

- 前置：改 RTL/工具/tb（`docs/20` §17）；`run_all.py` exit 0 全部通过（`results/exp/deploy_v28_run_all.log`）；`pwsh -File scripts\\sim.ps1` 10/10 ALL PASS。
- 出 bit：`vivado -mode batch -source scripts\\bd.tcl -log results\\bd_vivado_v28.log -journal results\\bd_vivado_v28.jou -tclargs bitstream` → {F['impl_min']} min、exit 0、0 error；`$readmem` 文件列表已换 `{{w0..w5,gram,detok}}.mem`；BD 干净重建（`prj/tessera_ps` 重建）。
- 归档：`results/bit_v28/tessera_ps_v28.bit`（`{F['bit_sha']}`）、`tessera_ps_v28.xsa`（`{F['xsa_sha']}`）、`results/exp/int8_v28_synth/`；`prj/tessera_ps/tessera_ps_v28.{{bit,xsa}}` 副本。
- 烧录（待板卡重连）：`xsdb.bat results\\_program_v28.tcl`（`fpga -file results\\bit_v28\\tessera_ps_v28.bit` + `dow prj/vitis_gui/tess_app/Debug/tess_app.elf`，BOOT MODE=JTAG）。
- JTAG 复核：`xsdb.bat results\\_v28_board_all.tcl` → `python results\\_v28_verify_board.py`（期望 5/5 贪心 48/48 + 采样 T1/T2 = tb RUN1/RUN3；golden 与 v27 相同）。
- 串口 E1/E2（COM11）：先 `_program_v28.tcl`（board_all 结尾 ARM 停）再 `pwsh -File results\\exp\\run_e1e2_v28.ps1 -Port COM11` → `results/hw_measure_v28.{{csv,log}}` → `python results\\exp\\_merge_hw_measure_v28.py` 并入 `hw_measure.csv`。
- 现状（12/17 {F['build_end']}）：**构建完成、上板待板卡重连**（本机无 COM/CH340/FTDI；`xsdb no targets`）；权重/语义/golden 与 v27 相同 → 回退只换 bit（`results/bit_v27/tessera_ps_v27.bit`）。
"""
p30 = T / "docs/30_build.md"
s30 = p30.read_text(encoding="utf-8").rstrip("\n") + d30
p30.write_text(s30, encoding="utf-8")
print("docs/30 §18 appended")

# ============================== docs/50 ==============================
rep("docs/50_technique.md", [
    ("1. **吞吐**：v26 后 prefill 每 token **20,376** 拍（GEMM 12,685 + attn **3,417** + LM Head 1,455 + SwiGLU 1,680 + 其余 ~1,140；GEMM 已到“每拍 4 行 × 8 MAC”的激活读口上限）、decode **108,089** 拍/token（GEMM 76.3% + LM Head 16.2% + attn 4.7% + 其余 ~3.8%）；decode 仍是 load-bound 固定成本，比 systolic 阵列低一个数量级。",
     "1. **吞吐**：v28 后 prefill 每 token **19,524** 拍（GEMM 12,551 64.3% + attn 3,417 17.5% + SwiGLU 1,680 8.6% + LM 730 3.7% + 其余 3.7%）、decode **58,449** 拍/token（GEMM 41,470 70.9% + LM 8,756 15.0% + attn 5,093 8.7% + SwiGLU 1,682 2.9% + 其余 ~2.6%）；decode = 64-bit 权重流下限（49,216 拍）的 **84%**，GEMM+LM ≈ 98% 流下限——再快需更宽权重口/提频/多 bank；比 systolic 阵列仍低一个数量级。"),
    ("3. **规模**：229,888 B 权重 ≈ 22 万参数，真实的 284B 模型差 10⁶ 倍——本项目是\"数据流教学平台\"，不是推理产品。",
     "3. **规模**：393,728 B 权重 ≈ 39 万参数（int8；emb 65,536 + 2×163,840 + γ 512；v28 起 ROM 6×16,384×32 已满），真实的 284B 模型差 10⁶ 倍——本项目是\"数据流教学平台\"，不是推理产品。"),
    ("4. **时序余量**：v27 实现后 **WNS +2.381 ns / WHS +0.058 ns**（post-synth +5.987 ns；见 docs/20_verify.md §16 与 `results/bd_vivado_v27.log`；v26 为 +2.719 / +0.052）。",
     f"4. **时序余量**：v28 实现后 **WNS +{F['wns_impl']} ns / WHS +{F['whs_impl']} ns**（post-synth +{F['wns_synth']} ns；见 docs/20_verify.md §17 与 `results/bd_vivado_v28.log`；v27 为 +2.381 / +0.058）。"),
    ("**LM Head 流水已做**（v25：2 拍/切片，decode −8,191 拍/token = −6.9%，已被 v26 取代）；**softmax 流水已做**（v26：prefill −6.6% / decode −1.3%，**已上板**：TTFT(12) 4.890 ms、TPOT 2.191–2.294 ms、48-token e2e 105–121 ms）；剩余：attn 行并行、E7 合并。",
     "**LM Head 流水已做**（v25：2 拍/切片，decode −8,191 拍/token = −6.9%，已被 v26 取代）；**softmax 流水已做**（v26：prefill −6.6% / decode −1.3%，**已上板**：TTFT(12) 4.890 ms、TPOT 2.191–2.294 ms、48-token e2e 105–121 ms）；**C 64-bit 权重口已做（v28）**：decode 108,089→**58,449**（1.85×）、prefill(12) 244,506→**234,292**（−4.2%）、仿真 10/10 + 构建通过（WNS +2.159）；**上板待板卡重连**；剩余：B（attn 流水，prefill −2.2%）、D（attn 行并行）、E7 合并。"),
    ("> **12/17 更新**：**C 未做**；但**精度方向已改道并落地 v27**（结构消融 → 精确 RMSNorm，`docs/90` §21–§22：−0.137/−0.167 bpb、+0.08% 拍数）。",
     "> **12/17 更新**：**C 已做 = v28**（64-bit 权重口；`docs/90` §23：decode 108,089→**58,449**（1.85×）、prefill 244,506→**234,292**；构建通过、上板待板卡重连）；**精度方向已落地 v27**（精确 RMSNorm，`docs/90` §21–§22：−0.137/−0.167 bpb、+0.08% 拍数）。"),
    ("| **C. 64-bit 权重口（w.mem 重排）** | **decode** |",
     "| ~~C. 64-bit 权重口（w.mem 重排）~~ **已做（v28）** | **decode** |"),
    ("| **C. 64-bit 权重口（w.mem 重排）** | **decode** | decode 109,529 = 权重流下限 98,432（393,728 B ÷ 4 B/拍）的 **90%**；GEMM 82,430 + LM 17,459 几乎全是\"每拍读 32-bit 权重\"的扫描 | 每拍 2 词 → 下限 49,216：GEMM ≈41,000、LM ≈9,300 → decode ≈**70k 拍/token（1.57×）**（2.19→1.40 ms，~714 tok/s）；e2e(NP12) 119→**~71 ms**；prefill −3%（LM 17.5k→~9.3k） | 中：`export_mem`/`make_hexmem` 打包 w64（**49,152×64 bit = 96 RAMB36，BRAM 不变**，与现 3×32,768×32 同为 96 块；w64[k] = {下一 32-bit 字, 当前 32-bit 字}）；`tess_top`/`tess_axil` 改单 64-bit ROM；`gemm_row` wdata 64-bit；LM Head 2 切片/拍；`sched` 的 wbase/waddr 按 64-bit 字重算；tb 权重模型；约 3–4 h |",
     "| ~~A. softmax_row 流水~~ **已做（v26）** | prefill | 见 `docs/90` §18：prefill attn 58,288→**41,008**、decode attn 6,533→**5,093** | **实测**：每行 176→86 拍（2.05×）、tb_softmax 272→200；prefill **−17,280（−6.6%）**、decode **−1,440/tok（−1.3%）** | 已完成并上板（12/16 14:09–14:44 + 15:17–15:35；仿真 10/10、构建 WNS +2.719、板级 −8.0~8.1%；`docs/90` §18.4） |"),
])
# 上面第 7 条把 C 行整行换成 A 行（原 A 行已存在 → 重复）——改为精确替换 C 行内容
p = T / "docs/50_technique.md"
s = p.read_text(encoding="utf-8")
old_c = "| ~~C. 64-bit 权重口（w.mem 重排）~~ **已做（v28）** | **decode** | decode 109,529 = 权重流下限 98,432（393,728 B ÷ 4 B/拍）的 **90%**；GEMM 82,430 + LM 17,459 几乎全是\"每拍读 32-bit 权重\"的扫描 | 每拍 2 词 → 下限 49,216：GEMM ≈41,000、LM ≈9,300 → decode ≈**70k 拍/token（1.57×）**（2.19→1.40 ms，~714 tok/s）；e2e(NP12) 119→**~71 ms**；prefill −3%（LM 17.5k→~9.3k） | 中：`export_mem`/`make_hexmem` 打包 w64（**49,152×64 bit = 96 RAMB36，BRAM 不变**，与现 3×32,768×32 同为 96 块；w64[k] = {下一 32-bit 字, 当前 32-bit 字}）；`tess_top`/`tess_axil` 改单 64-bit ROM；`gemm_row` wdata 64-bit；LM Head 2 切片/拍；`sched` 的 wbase/waddr 按 64-bit 字重算；tb 权重模型；约 3–4 h |"
new_c = "| ~~C. 64-bit 权重口~~ **已做（v28）** | decode + prefill | 见 `docs/90` §23：6×16,384×32 同址读拼 64-bit 字（96 RAMB36 不变；`probe4`；单 49,152×64 数组 = 128 块，不选）；`gemm_row` 1 字/拍、LM Head 18 拍/行、emb 16 字/token | **实测**：decode 108,089→**58,449 拍/token（1.85×）**、prefill 244,506→**234,292（−4.2%）**；tb_model 8 步总拍 1,002,549→**643,427**（−35.8%）；波形/采样与 v27 逐位相同 | 已完成并构建（12/17 12:14–13:0x；仿真 10/10、构建 WNS +2.159、LUT 16,187、BRAM 116.5/140、DSP 66）；**上板待板卡重连** |"
if old_c in s:
    s = s.replace(old_c, new_c, 1)
    print("docs/50 C row replaced")
else:
    print("  MISS docs/50 C row (check manual)")
# 若刚才误插入重复 A 行，删掉第二个 A 行
a_row = "| ~~A. softmax_row 流水~~ **已做（v26）** |"
first = s.index(a_row)
second = s.find(a_row, first + 1)
if second != -1:
    eol = s.index("\n", second)
    s = s[:second] + s[eol + 3:] if s[second:second + 400].count("|") >= 5 else s
    s = s.replace(a_row + " prefill | 见 `docs/90` §18：prefill attn 58,288→**41,008**、decode attn 6,533→**5,093** | **实测**：每行 176→86 拍（2.05×）、tb_softmax 272→200；prefill **−17,280（−6.6%）**、decode **−1,440/tok（−1.3%）** | 已完成并上板（12/16 14:09–14:44 + 15:17–15:35；仿真 10/10、构建 WNS +2.719、板级 −8.0~8.1%；`docs/90` §18.4） |\n", "", 1)
p.write_text(s, encoding="utf-8")

rep("docs/50_technique.md", [
    ("建议：**下一步 C（decode 1.57×，最大单项）**；A 已做（v26，prefill −6.6%）；可随后叠加 B（prefill −2.2%）。",
     "建议：C 已做（v28，decode 1.85×，上板待板卡重连）；随后可叠加 **B（attn 流水，prefill −2.2%）** 或先完成 v28 上板验收。"),
])

# ============================== docs/66 ==============================
rep("docs/66_int8.md", [
    ("- **3 个 32-bit 数组 × 32,768 深（= 98,304 字 = 393,216 B，恰为 emb+linears）→ 3×32 = 96 块 ✓**",
     "- **3 个 32-bit 数组 × 32,768 深（= 98,304 字 = 393,216 B，恰为 emb+linears）→ 3×32 = 96 块 ✓**（v20–v27 方案；**v28 起改为 6×16,384×32 同址读拼 64-bit 字，仍 96 块**，`probe4` 实测；见 §16）"),
    ("**3 个数组**（`mem/hex/w0.mem`, `w1.mem`, `w2.mem`，各 32,768 行、8 位十六进制）：数组 `a = k >> 15`（0/1/2），地址 `k[14:0]`。即连续 3 段。",
     "**6 个数组（v28 起）**（`mem/hex/w0..w5.mem`，各 16,384 行、8 位十六进制）：64-bit 字下标 k → `pair = k >> 14`（0/1/2）、`off = k & 0x3FFF`；数组 `2p` = 低 32 位、`2p+1` = 高 32 位（同址读拼 64-bit 字）。v20–v27 为 3 个 32,768 字数组（`a = k>>15`、`addr = k[14:0]`）。"),
    ("`tess_top.sv` / `tess_axil.sv`：`wmem` 改为 3 个 `logic [31:0] wm0/wm1/wm2 [0:32767]`，`$readmemh(\"mem/hex/w0.mem\", wm0)` 等；读：`waddr[16:0]` → `sel=waddr[16",
     "`tess_top.sv` / `tess_axil.sv`（v28 起）：`wmem` 为 6 个 `logic [31:0] wm0..wm5 [0:16383]`，`$readmemh(\"mem/hex/w0..w5.mem\")`；读：`waddr[15:0]` → `pair=waddr[15:14]`、`off=waddr[13:0]`，同址读 `wm[2p]/wm[2p+1]` 拼 64-bit `wdata`。历史（v20–v27）：3 个 `wm0/wm1/wm2 [0:32767]`，`waddr[16:0]` → `sel=waddr[16"),
    ("- `make_hexmem.py`：`w.mem`→`w0/w1/w2.mem`（32-bit 4 字节小端，32,768 行/个），gamma→`gram.mem`（64×64-bit 小端）；其余（rope/silu/prompt/embed 等）不变。",
     "- `make_hexmem.py`（v28 起）：`w.mem`→`w0..w5.mem`（6 个 16,384×32 数组，32-bit 4 字节小端），gamma→`gram.mem`（64×64-bit 小端）；其余不变。历史：`w0/w1/w2` 各 32,768 行。"),
])
p66 = T / "docs/66_int8.md"
s66 = p66.read_text(encoding="utf-8").rstrip("\n") + """

## 16. v28：64-bit 权重口（6×16,384×32 同址读拼字）

- ROM：`w0..w5.mem`（各 16,384 行×8 hex）+ `gram.mem` + `detok.mem`；96 RAMB36（不变）；`waddr[15:0]={pair[1:0],off[13:0]}`，`wdata[63:0]={wm[2p+1][off], wm[2p][off]}`。
- 工具：`make_hexmem.py`/`export_mem.py`/`ref_int.py`（N_ARRAYS=6, ARRAY_DEPTH=16,384）/`run_all.py` 自检改 6 数组；`params.json` `n_arrays=6, array_depth=16384`。
- RTL：`gemm_row` 1 字/拍载入（E 拍/行）、LM Head 18 拍/行、emb 16 字/token、`sched` 基址 `A_*/8` 与 16-bit 地址；`tess_axil`/`tess_top` 同址读 mux。
- 仿真 10/10 ALL PASS（tb_model 总拍 643,427，−35.8%；tb_gemm_row 772、tb_gemm_simple 32）；prefill(12) 234,292、decode 58,449 拍/token（1.85×）；构建 WNS +2.159 / WHS +0.058，LUT 16,187、FF 6,236、BRAM 116.5/140、DSP 66（`docs/20` §17、`docs/90` §23）。**上板待板卡重连**。
"""
p66.write_text(s66, encoding="utf-8")
print("docs/66 §16 appended")

# ============================== docs/70 ==============================
rep("docs/70_architecture.md", [
    ("| 权重 ROM | **393,728 B**（`w.mem` 393,216 B = 3×32,768 个 32 位字；γ 512 B 走 64×64 位 gram） | `params.json:wmem_words` |",
     "| 权重 ROM | **393,728 B**（v28：`w.mem` 393,216 B = **6×16,384×32 同址拼 64-bit 字**（49,152 个 64-bit 字）；γ 512 B 走 64×64 位 gram） | `params.json:wmem_words` |"),
    ("线序 4 字节/字 → 32 位字地址 = 字节 ÷ 4；`w0/w1/w2` 三个 32,768 字数组按 `waddr[16:15]` 分片）：",
     "线序 8 字节/拍（v28 起）：64-bit 字地址 = 字节 ÷ 8；`w0..w5` 六个 16,384×32 数组同址读拼 64-bit 字（`pair=waddr[15:14]`、`off=waddr[13:0]`）："),
    ("把权重固化进 3×32,768×32 位 BRAM ROM、用 8 路并行点积在一个 50 MHz 的小 FPGA 上跑完整 prefill+decode",
     "把权重固化进 6×16,384×32 位 BRAM ROM（v28 起 64-bit 权重口）、用 8 路并行点积在一个 50 MHz 的小 FPGA 上跑完整 prefill+decode"),
    ("量化已经不是瓶颈——**目前的质量上限来自模型容量（44 万参数）和架构近似（Pow2-RMSNorm、int8 激活）**。",
     "量化已经不是瓶颈——**目前的质量上限来自模型容量（44 万参数）**（v27 起数值结构主因已修：精确整数 RMSNorm，见 `docs/90` §21）。"),
])

# ============================== CONTRACT ==============================
rep("CONTRACT.md", [
    ("`.mem` 存储与 RTL 为 3×32-bit ROM + gram LUT + `detok.mem`",
     "`.mem` 存储与 RTL 为 6×32-bit ROM 同址拼 64-bit 权重口（v28 起；v20–v27 为 3×32-bit）+ gram LUT + `detok.mem`"),
    ("> 数学语义（BFP、Pow2-RMSNorm、exp LUT、per-row `MUL/SH` 重量化）自 v20 起不变；v20 及以前为 8-bit 字节协议（EOS=0x02）+",
     "> 数学语义（BFP、exp LUT、per-row `MUL/SH` 重量化）自 v20 起不变；**RMSNorm 自 v27 起为精确整数 rsqrt（§4 下方注）；v28 起权重口 64-bit（存储布局不变，仅打包/读取变）**；v20 及以前为 8-bit 字节协议（EOS=0x02）+"),
    ("4. **Pow2-RMSNorm**（硬件简化版，文档须注明）：",
     "4. **Pow2-RMSNorm**（历史：v2–v26；**v27 起改为精确整数 RMSNorm：`y=sat8((x·γ·T+2^16)>>17)`，`T=⌊2^17·√128/√ss⌋` 由 256 项 LUT 给出，见 `docs/66_int8.md` §15 与 `docs/90` §21**；以下为历史记录）："),
    ("| `norm_pow2.sv` | 平方和 + bitlen + 归一 |",
     "| `norm_rms.sv` | 精确 RMSNorm：平方和 + `f_rms_T` LUT + `f_norm8`（v27 起；历史 `norm_pow2.sv` 已删） |"),
    ("  mem/         w.mem  gamma.mem  hex/{w0,w1,w2,gram,prompt,detok}.mem  rope LUT  exp/silu LUT  mul/sh  font.mem  prompt.mem",
     "  mem/         w.mem  gamma.mem  hex/{w0..w5,gram,prompt,detok}.mem  rope LUT  exp/silu LUT  mul/sh  font.mem  prompt.mem"),
    ("`mem/hex/{w0,w1,w2,gram,prompt,detok}.mem`",
     "`mem/hex/{w0..w5,gram,prompt,detok}.mem`（v28 起 6 数组；历史 3 数组）"),
])
print("DONE")
