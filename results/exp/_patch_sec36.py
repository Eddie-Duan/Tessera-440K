# -*- coding: utf-8 -*-
"""12/26：v35（v34 权重 + EMA 0.997 影子权重）部署回填：README + docs/90 §36/ledger 106 + docs/20/30/66/70/50。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRY = "--dry" in sys.argv


def load(p):
    return (ROOT / p).read_text(encoding="utf-8")


def save(p, t):
    if not DRY:
        (ROOT / p).write_text(t, encoding="utf-8")


def rep(t, old, new, cnt=1, label=""):
    n = t.count(old)
    if n != cnt:
        raise AssertionError(f"rep[{label}]: expect {cnt} got {n}: {old[:70]!r}")
    return t.replace(old, new)


def find_line(lines, prefix, label=""):
    idx = [i for i, s in enumerate(lines) if s.startswith(prefix)]
    if len(idx) != 1:
        raise AssertionError(f"find_line[{label}]: expect 1 got {len(idx)} for {prefix[:60]!r}")
    return idx[0]


# ============================================================ README
t = load("README.md")
lines = t.split("\n")

# 1) 标题行
i = find_line(lines, "## 0. 当前状态（2026-12-26，", "heading")
lines[i] = ("## 0. 当前状态（2026-12-26，**v35 = v34 权重 + EMA 0.997 影子权重（L4F104，部署）**：4 层 / FFN=104、390,144 参数；"
            "精度 old **2.58117**（−0.0087 vs v34）、new **2.45150**（−0.0144）bpb、acc 20.46/23.73%（v34 2.58984/2.46594、"
            "20.55/23.53% → new acc **+0.20 pp**，配对 CI 显著）；拍数/时序/资源同 v34（prefill(12) **158,568 拍**、decode **58,506 拍/词**、"
            "WNS **+1.002**@54.545 MHz、LUT 26,084）；仿真 10/10 ALL PASS；**v35 上板待板卡接入**（12/26 19:40 起 COM11 缺席））")

V35_ROW = ("| **v35（12/26 19:27–19:54，v34 权重 + EMA 0.997 影子权重，部署）** | "
           "**只换权重、无 RTL/语义/形状改动**：`trained_bpe_i8_v35ema_997.npz` → `trained.npz`/`trained_distill.npz`（sha256 `22D9BE45…`）；"
           "`run_all.py` 默认（TESS_Q15=1、TESS_CALIB_LONG=1）裸跑 exit 0、15.01 s、11/11 PASS（`deploy_v35_run_all.log`）；"
           "`golden_v35_board.json` + tb golden 重填（`_fill_v35_tb_golden.py`）；**精度**：old **2.58117** [2.5623,2.5991] / acc 20.459% [20.03,20.91]、"
           "new **2.45150** [2.4459,2.4572] / acc 23.728% [23.58,23.87]；配对 vs v34：Δold **−0.00866** [−0.01041,−0.00694]、"
           "Δnew **−0.01444** [−0.01504,−0.01386]、new acc **+0.202 pp** [+0.126,+0.279]（均显著）；sim **10/10 ALL PASS**（`v35_sim.log`）；"
           "构建（隔离工程 `tessera_ps_v35`）post-synth WNS **+3.307**、impl **+1.002 / +0.060**（TNS/THS 0，0 违例）、LUT **26,084**（49.03%）、"
           "FF 10,165（9.55%）、BRAM 116.5（83.21%）、DSP 74（33.64%）；bit `results/bit_v35/tessera_ps_v35.bit`（SHA256 `AB3E00F3…EB249`，4,045,674 B）；"
           "`docs/90` §36 |")
V35_BOARD_ROW = ("| **v35 上板（待板卡接入）** | ⏳ 板卡 12/26 19:14 后断电（19:40/19:55 `GetPortNames()` 空、COM11 缺席）；"
                 "`results/exp/run_v35_board.ps1` 5 步流程（烧写 → 5/5 贪心 48/48 + T1/T2 → 校验 → 重烧 + E1/E2 → 合并 hw_measure）已就绪，板回电即跑 |")
V35_CHG = ("| **v35 改了什么** | 无 RTL/语义/形状改动：① 权重换 EMA 0.997 影子（`trained_bpe_i8_v35ema_997.npz` → `trained.npz`/`trained_distill.npz`）；"
           "② `mem/`（w.mem/emb/gamma 数值、mul 16-bit 表值）、`rtl/params.svh`、`results/vectors/` 重导；③ tb golden 换 v35（`_fill_v35_tb_golden.py`："
           "`GOLD_G0..7=69,179,107,121,73,100,232,149`、`GOLD_FIRST0/1=39,117`、`GOLD_ROMEO0/1=2,39`）；④ `scripts/bd_v35.tcl`/`bd_v35_impl.tcl`"
           "（隔离工程 `tessera_ps_v35`）、`_mk_v35_scripts.py` 生成 `ps7_init_v35.tcl` 与全套上板脚本 |")

i = find_line(lines, "| **v34（12/22 15:00–19:40", "v34row")
lines[i:i] = [V35_ROW, V35_BOARD_ROW]
i = find_line(lines, "| **v35ema 候选", "emarow")
del lines[i]
i = find_line(lines, "| **v34 改了什么** |", "v34chg")
lines[i:i] = [V35_CHG]
t = "\n".join(lines)

t = rep(t, "（v32 起；v33/v34 相同）", "（v32 起；v33–v35 相同）", 1, "lim1")
t = rep(t, "生产 = **v34**（q15 + 长标定权重 + v31 流水 + P1/P2 + P3）", "生产 = **v35**（EMA 0.997 影子权重 + q15 + 长标定 + v31 流水 + P1/P2 + P3）", 1, "lim2")

lines = t.split("\n")
i = find_line(lines, "1. 仿真：", "repro1")
lines[i] = "1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb；默认 L4F104 + v35 权重 + v34 RTL）"
i = find_line(lines, "2. 出 bit：", "repro2")
lines[i] = ("2. 出 bit：`vivado -mode batch -source scripts\\bd_v35.tcl -log results\\bd_v35_synth.log -tclargs synth`（11m41s，post-synth WNS +3.307）"
            " → `vivado -mode batch -source scripts\\bd_v35_impl.tcl -log results\\bd_v35_impl.log`（13m29s，impl +1.002/+0.060，出 bit + xsa）→ "
            "`prj/tessera_ps_v35/tessera_ps_v35.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps_v35/tessera_ps_v35.xsa`（另拷 `results/bit_v35/`）")
i = find_line(lines, "3. 上板", "repro3")
lines[i] = ("3. 上板（BOOT MODE=JTAG）：`pwsh -File results\\exp\\run_v35_board.ps1`（或逐步：`xsdb.bat results\\_program_v35.tcl` → `xsdb.bat results\\_v35_board_all.tcl` → "
            "`python results\\_v35_verify_board.py` → 重跑 `_program_v35.tcl` → `pwsh -File results\\exp\\run_e1e2_v35.ps1 -Port COM11` → "
            "`python results\\exp\\_merge_hw_measure_v35.py`）；`_program_v35.tcl` 会 source `results\\exp\\ps7_init_v35.tcl`")
i = find_line(lines, "4. 调试与账", "repro4")
lines[i] = ("4. 调试与账：`docs/90_experiment_report.md`（v35 见 §36、v35ema/夜实验见 §35、v34 见 §34、v33 见 §32、v32 见 §31、v31 见 §30、v30 见 §29、v29 见 §28、v28 见 §23、v27 见 §21–§22）、"
            "`docs/20_verify.md` §24、`docs/30_build.md` §25、`docs/66` §22、`docs/70` §26")
i = find_line(lines, "5. 回退：", "repro5")
lines[i] = ("5. 回退：v35→v34：RTL 相同，只权重/表/golden 换了 → `git checkout 57d03ba -- mem rtl/params.svh tb/tb_sample.sv tb/tb_axil.sv tools/tessera/trained.npz tools/tessera/trained_distill.npz results/vectors` + `python -X utf8 tools\\tessera\\make_hexmem.py`"
            "（或直接烧 `results/bit_v34/tessera_ps_v34.bit` 配 v34 的 mem/golden）；v34→v33 权重/表/RTL 都变了：`git checkout 6b4059b -- rtl mem tb tools results/vectors scripts` + `make_hexmem.py`（或烧 `results/bit_v33/tessera_ps_v33.bit`）；"
            "v33→v32 只换 bit（同时 `_program_v32.tcl` 用旧 ps7_init 50 MHz）；v32→v31、v31→v30 只换 bit（同权重/golden，`results/bit_v3x/`）。")
t = "\n".join(lines)
save("README.md", t)
print("README OK", len(t.split("\n")), "lines")

# ============================================================ docs/90
t = load("docs/90_experiment_report.md")
lines = t.split("\n")
i = find_line(lines, "| — | **未执行/未做** |", "unexec_row")
row106 = ("| 106 | v35：v34 权重 + EMA 0.997 影子权重部署（12/26 19:27–19:54；重导 + sim + 构建） | "
          "`trained_bpe_i8_v35ema_997.npz`、`results/exp/deploy_v35_run_all.log`、`golden_v35_board.json`、`_fill_v35_tb_golden.py`、"
          "`results/exp/v35_sim.log`、`results/exp/bd_v35_synth_console.log`、`results/exp/bd_v35_impl_console.log`、"
          "`results/bit_v35/tessera_ps_v35.{bit,xsa}`、`scripts/bd_v35.tcl`、`scripts/bd_v35_impl.tcl`、`results/exp/_mk_v35_scripts.py`、"
          "`_mk_v35_gen.py`、`_patch_sec36.py` | 精度沿用 §35.4（old 2.58117 / new 2.45150；配对 Δ −0.00866/−0.01444 显著）；run_all 裸跑 15.01 s 11/11 PASS；"
          "sim 10/10 ALL PASS；构建 post-synth **+3.307**、impl **WNS +1.002 / WHS +0.060**、LUT 26,084（49.03%）、FF 10,165、BRAM 116.5、DSP 74；"
          "bit SHA256 `AB3E00F313E72AAF1F2A55AB0DA985D52F89648540F2845F55052F79D16EB249`（4,045,674 B）；xsa `8130C8F7…8940`；**上板待板卡接入** | "
          "`docs/90` §36 | 12/26 19:56 |")
lines[i:i] = [row106]
t = "\n".join(lines)
t = rep(t, "**v34 上板已验证（12/26 19:10：5/5 48/48 + E1/E2）；v35 部署候选待授权**",
        "**v35 已部署（12/26 19:27–19:54；EMA 影子权重，sim 10/10 + 构建完）；v35 上板待板卡接入**", 1, "unexec")

SEC36 = """

## 36. v35：v34 权重 + EMA 0.997 影子权重部署（12/26 19:27–19:54；构建/仿真完，上板待板卡接入）

### 36.1 来源与改动清单
- 来源：§35.4 —— 12/22 夜 B 组 EMA 消融显示 decay 0.997 在 30k 级仍显著为正（old −0.0087 / new −0.0144 bpb，new acc +0.20 pp）→ 12/26 用户上电后授权/决定部署 v35。
- 权重：`tools/tessera/bpe/trained_bpe_i8_v35ema_997.npz` → `tools/tessera/trained.npz` 与 `trained_distill.npz`（sha256 `22D9BE45B021B152CCDB481D54E359A112B325589EF416CEF984701C5F2749E8`）。
- 工具链/默认：`run_all.py` 默认 `TESS_Q15=1`、`TESS_CALIB_LONG=1` 不变；裸 `python tools\\tessera\\run_all.py` 即以 v35 权重重导全部 mem/golden（`results/exp/deploy_v35_run_all.log`：exit 0、15.01 s、11/11 PASS；标定 prompt=calib_long_128）。
- 无 RTL/语义/形状改动：`rtl/`、`rtl/params.svh` 布局、`mem/` 位宽同 v34；仅权重数值与表值变化（mul 16-bit 表、SH 同 v34）。
- golden/仿真：`results/vectors/golden_v35_board.json`（`_mk_v35_scripts.py --golden-only`）；tb_sample/tb_axil 已填（`_fill_v35_tb_golden.py`：`GOLD_G0..7=69,179,107,121,73,100,232,149`；`GOLD_FIRST0/1=39,117`、`GOLD_ROMEO0/1=2,39`）；tb_sample T1 first8 [150,94,149,66,135,80,137,121]、T2 first8 [157,69,389,78,129,90,143,111]。
- 构建脚本：`scripts/bd_v35.tcl` / `scripts/bd_v35_impl.tcl`（复制 v34 版，`proj_name tessera_ps_v35`，隔离工程 `prj/tessera_ps_v35`）；`_mk_v35_scripts.py` 从 `_mk_v35_gen.py` 生成，解出 `ps7_init_v35.tcl`（XSA 中 FCLK 54545456 不变）并生成 `_program_v35.tcl`、`_v35_board_all.tcl`、`_v35_verify_board.py`、`run_e1e2_v35.ps1`、`run_v35_board.ps1`、`_merge_hw_measure_v35.py`。

### 36.2 默认复现（`run_all.py`）
- 裸跑：`python -X utf8 tools\\tessera\\run_all.py` → exit 0，15.01 s，全部通过（`results/exp/deploy_v35_run_all.log`）；`trained.npz` = `trained_distill.npz` = `_997` 权重。
- 8 步 argmax golden：`[98,248,121,62,114,227,2,190]`；board golden（`golden_v35_board.json`）：`zzzzzzzz` [69,179,107,121,73,100,232,149]、`First:\\n\\n` [39,117,61,345,121,62,114,227]、`ROMEO:` [2,39,74,111,79,330,73,100]、`tessera!` [4,0,4,39,93,162,198,165]、`ItWas...` [98,248,121,62,114,227,2,190]。

### 36.3 仿真（xsim，`results/exp/v35_sim.log`）
- `pwsh -NoProfile -File scripts/sim.ps1` → **ALL PASS 10/10**：tb_axil 117/117、tb_gemm_row 840/840 cycles=1715、tb_gemm_simple 16/16 cycles=28、tb_kv 4096/4096、tb_lcd_text 16/16、tb_model E2E PASS（8 步 × 512 logits 逐值相等）、tb_norm 84/84 cycles=387、tb_sample PASS（greedy == golden zzzzzzzz[0..7]）、tb_softmax phase1 16/16 cycles=86、tb_uart 5/5。

### 36.4 构建（隔离工程 `tessera_ps_v35`）
- synth：19:28:04–19:39:45（`scripts/bd_v35.tcl -tclargs synth`，post-synth WNS **+3.307**，`$readmem check PASSED`）；impl：19:40:10–19:53:39（`scripts/bd_v35_impl.tcl`）→ **WNS +1.002 / WHS +0.060**（TNS/THS 0，42,763 endpoints；clk_fpga_0 18.333 ns = 54.546 MHz）。
- 资源：LUT **26,084**（49.03%；v34 26,047）、FF **10,165**（9.55%）、BRAM **116.5**（83.21%，RAMB36 116 + RAMB18 1）、DSP **74**（33.64%）。
- 产物：`results/bit_v35/tessera_ps_v35.bit`（4,045,674 B，SHA256 `AB3E00F313E72AAF1F2A55AB0DA985D52F89648540F2845F55052F79D16EB249`）、`results/bit_v35/tessera_ps_v35.xsa`（1,511,878 B，SHA256 `8130C8F77CA2906CE9B6266AF1CF8E1AEC46128716534E1AC9B53F021F368940`）；`prj/tessera_ps/` 副本。

### 36.5 上板验收：⏳ 待板卡
- 12/26 19:14 v34 上板验收完成后板卡断电（19:40 / 19:55 两次检查 COM11 缺席、`GetPortNames()` 空）；`run_v35_board.ps1`（5 步：烧写 → 5 greedy 48/48 + T1/T2 → 校验 → 重烧 + E1/E2 → 合并 hw_measure）已就绪，板回电即跑。
- 待回填：5/5 贪心 48/48、T1/T2 对拍、`hw_measure.csv` v35 行、板级 cycles。

### 36.6 结论
- v35 = v34 + EMA 0.997 影子权重：精度 old 2.58117 / new 2.45150 bpb、acc 20.459/23.728%（v34 2.58984/2.46594、20.546/23.526%；配对 old −0.00866、new −0.01444 bpb、new acc +0.202 pp 均显著）；拍数/时序/资源同 v34；上板待板卡。
"""
t2 = t.rstrip("\n") + "\n" + SEC36
save("docs/90_experiment_report.md", t2)
print("docs/90 OK", len(t2.split("\n")), "lines")

# ============================================================ docs/20 / 30 / 66 / 70 / 50
t = load("docs/20_verify.md")
t = t.rstrip("\n") + "\n\n" + """## 24. v35（v34 权重 + EMA 0.997 影子权重）仿真 + 构建（12/26 19:27–19:54；上板待板卡接入）
- 权重/工具链：`trained_bpe_i8_v35ema_997.npz` → `trained.npz`/`trained_distill.npz`（sha256 `22D9BE45…`）；裸 `run_all.py`（TESS_Q15=1、TESS_CALIB_LONG=1）exit 0（`results/exp/deploy_v35_run_all.log`，15.01 s、11/11 PASS）；golden `golden_v35_board.json`；tb_sample/tb_axil 已填（`_fill_v35_tb_golden.py`）。
- 仿真：`pwsh -File scripts/sim.ps1` → **ALL PASS**（10/10，`results/exp/v35_sim.log`）；tb_axil 117/117、tb_model 8 步 E2E PASS、tb_sample PASS（T1 first8 [150,94,149,66,135,80,137,121]、T2 [157,69,389,78,129,90,143,111]）。
- 构建（`scripts/bd_v35.tcl` 隔离工程 `tessera_ps_v35` + `bd_v35_impl.tcl`）：post-synth **+3.307**；impl **WNS +1.002 / WHS +0.060**（0 违例）；LUT **26,084**（49.03%）、FF 10,165、BRAM 116.5、DSP 74；bit `results/bit_v35/tessera_ps_v35.bit`（SHA256 `AB3E00F3…EB249`，4,045,674 B）。
- 上板：⏳ 待板卡接入（19:40/19:55 COM11 缺席；`run_v35_board.ps1` 就绪）。
"""
save("docs/20_verify.md", t)
print("docs/20 OK", len(t.split("\n")), "lines")

t = load("docs/30_build.md")
t = t.rstrip("\n") + "\n\n" + """## 25. v35（v34 权重 + EMA 0.997 影子权重）构建与上板（12/26 19:27–19:54；上板待板卡）
- `scripts/bd_v35.tcl` / `scripts/bd_v35_impl.tcl`（复制 v34 版，`proj_name tessera_ps_v35`）→ synth 19:28:04–19:39:45（post-synth WNS +3.307）、impl 19:40:10–19:53:39（`BD_V35_IMPL_EXIT=0`）。
- impl **WNS +1.002 / WHS +0.060**（0 违例；42,763 endpoints）；LUT 26,084（49.03%）、FF 10,165（9.55%）、BRAM 116.5、DSP 74；bit `results/bit_v35/tessera_ps_v35.bit`（SHA256 `AB3E00F313E72AAF1F2A55AB0DA985D52F89648540F2845F55052F79D16EB249`，4,045,674 B）、xsa `results/bit_v35/tessera_ps_v35.xsa`（1,511,878 B）；`prj/tessera_ps/` 副本。
- 上板（待板卡）：`run_v35_board.ps1`（`_program_v35.tcl` source `results\\exp\\ps7_init_v35.tcl` → `_v35_board_all.tcl` → `_v35_verify_board.py` → 重烧 → `run_e1e2_v35.ps1` → `_merge_hw_measure_v35.py`）。
"""
save("docs/30_build.md", t)
print("docs/30 OK", len(t.split("\n")), "lines")

t = load("docs/66_int8.md")
t = t.rstrip("\n") + "\n\n" + """## 22. v35：v34 权重 + EMA 0.997 影子权重（12/26；int8 语义/形状/布局均不变）
- 无量化/语义改动：q15（MUL 16-bit）+ 长标定（128-token 自然窗）同 v34；仅权重换 `trained_bpe_i8_v35ema_997.npz`（EMA 0.997 影子；best-val ckpt 与 v34 逐位相同）。
- 重导 `mem/`（w.mem/emb/gamma 数值变、表 16-bit 同形）、`rtl/params.svh`、`results/vectors/`；`trained.npz`/`trained_distill.npz` = `_997` 权重（sha256 `22D9BE45…`）。
- 结果：old 2.58117 / new 2.45150（−0.0087/−0.0144 vs v34，配对 CI 显著）；sim 10/10 ALL PASS；构建 WNS +1.002（v34 +0.831）；上板待板卡。`docs/90` §36。
"""
save("docs/66_int8.md", t)
print("docs/66 OK", len(t.split("\n")), "lines")

t = load("docs/70_architecture.md")
t = t.rstrip("\n") + "\n\n" + """## 26. v35：v34 权重 + EMA 0.997 影子权重（12/26）
- 架构与 v34 完全相同（L4F104、q15 16-bit 重量化、长标定、v31 流水、P1/P2、P3 54.545 MHz）；无 RTL/状态机/布局改动。
- 只有权重集换了（EMA 0.997 影子：`trained_bpe_i8_v35ema_997.npz` → `trained.npz`）→ `mem/`、`rtl/params.svh`、golden 重导；拍数同 v34（prefill 158,568、decode 58,506 拍/词）；WNS +1.002 @54.545 MHz（v34 +0.831）；LUT 26,084、FF 10,165、BRAM 116.5、DSP 74。见 `docs/90` §36。
"""
save("docs/70_architecture.md", t)
print("docs/70 OK", len(t.split("\n")), "lines")

t = load("docs/50_technique.md")
old_upd = "> **12/22 更新**：**v34 = q15 重量化尾数 + 128-token 自然窗标定（L4F104 30k 重训）**"
new_upd = ("> **12/26 更新**：**v35 = v34 权重 + EMA 0.997 影子权重**（`docs/90` §36）：精度 old **2.58117** / new **2.45150** bpb、"
           "acc 20.46/23.73%（v34 2.58984/2.46594、20.55/23.53% → 配对 −0.0087/−0.0144 bpb、new acc +0.20 pp，CI 显著）；"
           "RTL/语义/形状/布局同 v34（拍数 prefill 158,568 / decode 58,506、54.545 MHz）；构建 WNS +1.002 / WHS +0.060、LUT 26,084；sim 10/10；上板待板卡。\n"
           "> **12/22 更新**：**v34 = q15 重量化尾数 + 128-token 自然窗标定（L4F104 30k 重训）**")
t = rep(t, old_upd, new_upd, 1, "50upd")
t = rep(t, "；v30 为 +2.464 / +0.024）。", "；v30 为 +2.464 / +0.024；v34 +0.831 / +0.053；v35 **+1.002 / +0.060**）。", 1, "50tm")
save("docs/50_technique.md", t)
print("docs/50 OK", len(t.split("\n")), "lines")
print("PATCH_OK" + (" (DRY)" if DRY else ""))
