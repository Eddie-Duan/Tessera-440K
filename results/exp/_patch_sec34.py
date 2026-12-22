# -*- coding: utf-8 -*-
"""v34（q15 重量化尾数 + 长标定 128-token 窗）文档回填：README / docs/90 §34 / docs/20 §23 /
docs/30 §24 / docs/66 §21 / docs/70 §25 / docs/50。
用法：python -X utf8 results\exp\_patch_sec34.py
占位符 M 来自 results/exp/_sec34_M.json（build/board 数字）。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "results" / "exp"
M = json.loads((EXP / "_sec34_M.json").read_text(encoding="utf-8"))


def fill(s):
    for k, v in M.items():
        s = s.replace("@@" + k + "@@", str(v))
    assert "@@" not in s, "unfilled placeholder: " + s[s.find("@@"):s.find("@@") + 40]
    return s


def load(p):
    return p.read_text(encoding="utf-8")


def save(p, t):
    p.write_text(t, encoding="utf-8")


def rep(t, old, new, cnt=1):
    assert old in t, "not found: " + old[:70]
    return t.replace(old, new, cnt)


def setline(t, prefix, newline):
    lines = t.split("\n")
    hits = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    assert len(hits) == 1, ("setline hits", prefix, len(hits))
    lines[hits[0]] = newline
    return "\n".join(lines)


def ins_before(t, prefix, block):
    lines = t.split("\n")
    hits = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    assert len(hits) == 1, ("ins hits", prefix, len(hits))
    lines[hits[0]:hits[0]] = block.split("\n")
    return "\n".join(lines)


# ============================================================ README
p = ROOT / "README.md"
t = load(p)

t = setline(t, "## 0. 当前状态", fill(
    "## 0. 当前状态（2026-12-22，**v34 = L4F104 权重 + q15 重量化尾数（16-bit MUL）+ 长标定 128-token 窗**：4 层 / FFN=104、"
    "390,144 参数；精度 **old 2.58984（−0.060 vs v33）/ new 2.46594（−0.056）bpb**（acc 20.546 / 23.526%）；"
    "拍数同 v32/v33（prefill(12) 158,568、decode 58,506 拍/token）；54.545456 MHz；上板 5/5 贪心 48/48；"
    "**v34 是一组新权重（`trained_bpe_i8_q15clong.npz`：q15 表 + 长标定 30k 重训）**，见 §1 版本表与 `docs/90` §34）"))

row_v34 = fill(
    "| **v34（12/22 16:45–21:0x，q15 重量化尾数 + 长标定 128-token 窗，生产）** | **新权重 = `trained_bpe_i8_q15clong.npz`（L4F104 30k，seed 20261210，长标定 128 token + q15 表）**："
    "① `quantize.row_tables` 支持 `TESS_Q15=1`：MUL **16-bit**（`round(127·2^(15+SH7)/M)` clamp [1,65535]、SH 返回 `SH7+8`）→ 语义 `y_q=sat8(rs(y32·MUL, 15+SH7))`，`ref_int`/`train` 的 `7+shq` 公式不变；"
    "② RTL/表链：`tess_pkg.f_rshmul`（48-bit 积）、`gemm_row` 表 8→16 bit（`mulrom/mul_b`）、`export_mem`/`make_hexmem`/`run_all` 的 `TESS_Q15`/`TESS_CALIB_LONG`（标定 token 数泛化）；"
    "③ 评测（`eval_bpe_i8`，hard）：**old 2.58984 [2.5717,2.6075] / new 2.46594 [2.4604,2.4716] bpb**（vs v33 显著 −0.0597/−0.0558；acc +2.47/+2.12 pt）；同配方只加长标定的 `clong` 2.65797/2.53350 → 不部署；"
    "④ `run_all.py` 顶部 setdefault `TESS_Q15=1`/`TESS_CALIB_LONG=1`（默认切 v34；回退 v33/v27 显式设 0，见 §5）；详 `docs/90` §34 |")
row_v34b = fill(
    "| **v34 上板（12/22 @@BOARD_RANGE@@）** | ✅ **5/5 贪心 48/48（无 RETRY）**、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；"
    "E1/E2（COM11，20 次全确定）：TTFT **@@TTFT_SHORT@@ ms**、TPOT **@@TPOT_SHORT@@**、e2e ItWas **@@ITWAS_E2E@@**、NP32 **@@NP32_E2E@@**；"
    "板级 `[5] cycles` ItWas(NP=12) @@ITWAS_CYC@@（tessera @@TESS_CYC@@ / FirstNL @@FIRST_CYC@@ / ROMEO @@ROMEO_CYC@@ / zzz @@ZZZ_CYC@@）；"
    "`hw_measure.csv` 共 @@CSV_TOTAL@@ 行（v34 +21）；详 `docs/20` §23 / `docs/30` §24 / `docs/90` §34 |")
t = ins_before(t, "| **v33（12/21 21:26–21:58", row_v34 + "\n" + row_v34b)

t = setline(t, "| **仿真** |", fill(
    "| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb，v34 重跑（q15 16-bit 表 + 长标定权重；`results/exp/v34_sim.log`）："
    "tb_axil **117/117**（CYCLES=143,299；TOKCNT/TOKDROP/FIFOCNT 检查）、tb_gemm_row 840/840（cycles=1,715；16-bit 表 + 饱和定向通过）、"
    "tb_gemm_simple 16/16（cycles=28）、tb_kv 4096/4096、tb_lcd_text 16/16、tb_model E2E 8 步×512 logits 逐位（cycle=568,103）、"
    "tb_norm 84/84（cycles=387）、tb_sample PASS（greedy==golden；T1/T2 与 `_v34_tb_runs.json` 一致）、tb_softmax 16/16（cycles=200）、tb_uart 5/5） |"))

t = setline(t, "| 时序/资源（v33，54.545 MHz）", fill(
    "| 时序/资源（v34，54.545 MHz） | 实现后 **WNS +@@WNS@@ ns / WHS +@@WHS@@ ns**（TNS/THS 0，0 违例；post-synth +@@SYNTH_WNS@@）；"
    "Slice LUT **@@LUT@@**（@@LUT_PCT@@%）、FF **@@FF@@**（@@FF_PCT@@%）、BRAM **@@BRAM@@**（@@BRAM_PCT@@%）、DSP **@@DSP@@**（@@DSP_PCT@@%）；"
    "（v33 为 +1.256/+0.067、LUT 24,739、BRAM 116.5、DSP 74） |"))

t = ins_before(t, "| **v33 改了什么** |", fill(
    "| **v34 改了什么** | ① `rtl/tess_pkg.svh`：新 `f_rshmul(prod48, sh)`（48-bit 积 + 舍入算术右移）；"
    "② `rtl/gemm_row.sv`：`mulrom/mul_b` 8→16 bit、重量化 `acc×MUL` 48-bit 积 → `f_rshmul(·, 15+SH)`；"
    "③ `tb/tb_gemm_row.sv`：`tmul` 16-bit、期望值改 `f_rshmul`、表宽定向检查；`tb/tb_gemm_simple.sv` 127→`16'd127`；"
    "④ `tools/tessera/{quantize,export_mem,make_hexmem,gen_vectors,run_all}.py`：`TESS_Q15` / `TESS_CALIB_LONG`（长标定窗 `calib_long_128`）；"
    "⑤ 新权重 `trained_bpe_i8_q15clong.npz`（= `trained.npz`/`trained_distill.npz`，v34 生产） |"))

t = rep(t, "① 吞吐（v32）：", "① 吞吐（v34）：")
t = rep(t, "（10 tb；默认 L4F104 + v33 RTL）", "（10 tb；默认 L4F104 + v34 RTL/q15 权重）")
t = setline(t, "2. 出 bit：", fill(
    "2. 出 bit：`vivado -mode batch -source scripts\\bd_v34.tcl -tclargs bitstream`（~24 min；日志 `results\\bd_vivado_v34.log`；"
    "v34 构建时 `prj/tessera_ps` 被 Vivado GUI 占用 → 用隔离工程 `scripts\\bd_v34.tcl`（`tessera_ps_v34`），产物同名）→ "
    "`prj/tessera_ps_v34/tessera_ps_v34.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps_v34/tessera_ps_v34.xsa`"
    "（已归档 `results/bit_v34/tessera_ps_v34.{bit,xsa}`）"))
t = setline(t, "3. 上板（BOOT MODE=JTAG）：", fill(
    "3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v34.tcl` → `xsdb.bat results\\_v34_board_all.tcl` → "
    "`python results\\_v34_verify_board.py` → 重跑 `_program_v34.tcl` → `pwsh -File results\\exp\\run_e1e2_v34.ps1 -Port COM11`"
    "（`_program_v34.tcl` 会 source 新 XSA 解出的 `results\\exp\\ps7_init_v34.tcl`；也可一键 `pwsh -File results\\exp\\run_v34_board.ps1`）"))
t = setline(t, "4. 调试与账：", fill(
    "4. 调试与账：`docs/90_experiment_report.md`（v34 见 §34、v33 见 §32、v32 见 §31、v31 见 §30、v30 见 §29、v29 见 §28、v28 见 §23、"
    "v27 见 §21–§22、v26 见 §18、v25 见 §17、v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、"
    "`docs/20_verify.md` §23、`docs/30_build.md` §24、`docs/66` §21、`docs/70` §25"))
t = setline(t, "5. 回退：", fill(
    "5. 回退：**v34→v33** = 换 bit + 换回 v33 权重/表/golden（`git checkout dbeb2fc -- mem rtl/params.svh results/vectors/`，"
    "`TESS_Q15=0 TESS_CALIB_LONG=0 TESS_WEIGHTS=tools\\tessera\\bpe\\trained_bpe_i8_l4f104.npz` 重导；bit `results/bit_v33/tessera_ps_v33.bit` + `_program_v33.tcl`/"
    "`ps7_init_v33`（同为 54.545 MHz））；v33→v32 只换 bit（同权重/golden：`results/bit_v32/tessera_ps_v32.bit`，同时 `_program_v32.tcl` 用旧 ps7_init 50 MHz——回退 bit 必须配回旧 ps7_init）；"
    "v32→v31 只换 bit（同权重/golden：`results/bit_v31/tessera_ps_v31.bit`）；v31→v30 只换 bit（同权重/golden：`results/bit_v30/tessera_ps_v30.bit`）；"
    "v30 与 v29 权重/golden 不同（L4F104 vs L2F320）→ 回退需 `git checkout 4c9b4b5 -- mem rtl/params.svh results/vectors/` 并 `TESS_Q15=0 TESS_CALIB_LONG=0` 重导"))
t = setline(t, "| 精度 |", "| 精度 | 权重 **int8**（per-channel 重量化 **q15 尾数**：16-bit MUL、SH∈[8,23]，v34 起；v27–v33 为 Q7 7-bit MUL、SH∈[0,15]；qmax=127；emb 也 int8）、激活 int8（块浮点 BFP）、累加 int32 |")
t = rep(t, "生产权重 `trained_bpe_i8_l4f104.npz`）", "生产权重 `trained_bpe_i8_q15clong.npz`（v34）+ `trained_bpe_i8_l4f104.npz`（v30–v33 回退））")
t = rep(t, "· trained.npz（生产 int8-BPE 权重 = v30 L4F104 ckpt，sha256 `7A322713…`；L2F320 回归权重见 §5 步骤 1）",
           "· trained.npz = trained_distill.npz（**v34 生产权重 = `trained_bpe_i8_q15clong.npz`**，sha256 `15F83DDF…`；v30–v33 回退 = `trained_bpe_i8_l4f104.npz`，sha256 `7A322713…`）")
t = rep(t, "**默认形状 = L4F104（v30–v33）**，权重 = tools\\tessera\\trained.npz）",
           "**默认形状 = L4F104（v30–v34）**，权重 = tools\\tessera\\trained.npz；**v34 默认 q15 + 长标定（run_all 顶部 setdefault；回退见下）**）")
t = setline(t, "#    再 $env:TESS_LAYERS=2; $env:TESS_FFN=320; $env:TESS_WEIGHTS=",
            "#    再 $env:TESS_LAYERS=2; $env:TESS_FFN=320; $env:TESS_Q15=0; $env:TESS_CALIB_LONG=0; $env:TESS_WEIGHTS=\"tools\\tessera\\trained_v27.npz\"（v27 是 Q7+5-token 口径，必须显式关 q15/长标定）")
t = rep(t, "**吞吐仍可再上台阶**：v32 仿真 decode", "**吞吐仍可再上台阶**：v34 拍数同 v32/v33（q15 不改时序）：decode")
t = rep(t, "v31 为 59,082 / 178,152；", "54.545 MHz 墙钟 ×0.9166；v31 为 59,082 / 178,152；")
save(p, t)
print("README OK", len(t.split("\n")), "lines")

# ============================================================ docs/90 §34
p = ROOT / "docs" / "90_experiment_report.md"
t = load(p)
sec = fill("""

## 34. v34：q15 重量化尾数（16-bit MUL）+ 长标定 128-token 窗（12/22 16:45–21:0x）

**结论**：**部署 v34 = `trained_bpe_i8_q15clong.npz`**（L4F104 30k，seed 20261210，长标定 128 token + q15 表）：
- eval（`eval_abc_q15clong.json`，`eval_bpe_i8` hard）：**old 2.58984 [2.5717, 2.6075] acc 20.546% [20.09, 21.01]；new 2.46594 [2.4604, 2.4716] acc 23.526% [23.38, 23.68]**。
- **vs v33**（old 2.64957 [2.6307, 2.6676] 18.078 / new 2.52177 [2.5162, 2.5273] 21.403）：**old −0.0597 / new −0.0558 bpb，CI 均不重叠（显著更好）；acc +2.47 / +2.12 pt** → 12/17 精度第二轮（§24）以来第一次显著正收益。
- 同配方只加长标定、不加 q15（`clong`，`eval_abc_clong.json`）：old 2.65797 [2.6393, 2.6761] 18.067 / new 2.53350 [2.5278, 2.5394] 21.137 → old +0.0084（CI 重叠）、new +0.0117（CI 不重叠，显著更差）→ **单独长标定在 30k 上不成立**；q15 效应（vs clong，同长标定）−0.068 / −0.068。

### 34.1 动机与前置
- §27 归因：定点税 ≈ 0.21/0.27 bpb（相对 fp32 对照）；§33 细项消融（15k，L4F104，`abl_fp_*.json`）：**q15 表（MUL 7→15 bit）old −0.0148 [−0.0176, −0.0123] / new −0.0261 [−0.0271, −0.0253]（CI 显著正）**；exp8 +0.0037/+0.0029、rope17 +0.0450/+0.0552（负，弃）；calib_long（L2F320 15k，`eval_abl_calib_long.json`）old 2.67497 / new 2.54738（对 norm_exact −0.047/−0.078）。
- 用户 12/22 16:45「ABC你来做吧」→ (A) q15 / 长标定 30k 重训；(B) train-b ema/wd/dropout；(C) arch-probe qknorm/softcap/resscale。

### 34.2 设计
- **q15 表**：`row_tables` 新增 q15 分支：`M=max|y32|`（行 max，≥1）、`SH7=max(0,bitlen(M)−8)`、`MUL=round(127·2^(15+SH7)/M)` clamp [1,65535]、返回 `SH=SH7+8`（8..23）；语义 `y_q=sat8(rs(y32·MUL, 15+SH7))`（与旧 Q7 的 `rs(y32·MUL7, 7+SH)` 形状一致 → `ref_int`/`train` 的 `7+shq` 不动）；16-bit MUL → `mul_*.mem` 4 hex/行（`make_hexmem`）、RTL `f_rshmul`（48-bit 积）+ `gemm_row` 表宽 16 bit。
- **长标定 128-token 窗**：`calib_long_128` = 自然文本窗 = 训练语料原始字节 `[100000:100128]`（解码 `' was really because he knew fairies.\\nWendy had lived...'`；与 `abl_calib_long` 同窗，`tools/tessera/bpe/calib_long_128.npy`）；`TESS_CALIB_LONG=1` 时 `quantize.CALIB_TEXT` 及 `export_mem`/`gen_vectors`/`run_all` 的标定断言都用它（prompt token 数任意）；`_run_abc_train.py` 训练时 `pin_calib(long_toks)` → 训练期 recal 与 eval 都用长窗。
- 训练配置：L4F104，30k 步，seed 20261210，lr 3e-4、warmup 500、α 0.5、T 1.0（与 v30 同配方），`_run_abc_train.py clong|q15clong`。

### 34.3 训练与崩溃
- r1（18:22 起）因 GPU 内存压力崩溃（clong 6.6k OOM / q15clong）；r2/r3/r4 重启；r3 clong 遇 `WinError 1455`（页面文件小）；最终 **clong r4（20:04 完，wall 5530 s，best val 3.8083/21.89%）**、**q15clong r3（20:22 完，wall 5432 s，best val 3.7493/24.00%）**。
- 崩溃排查：旧崩溃 ckpt 留档 `results/exp/_crash_{clong_6600,q15clong_6600}.npz`；僵尸 python（0 MB WS 但占 GPU/commit）用 `Get-CimInstance Win32_Process | Invoke-CimMethod -MethodName Terminate` 清掉（`taskkill` 无效）；期间让 B/C 组暂离 GPU（GPU 竞争时 5.4 it/s，独占 8–10 it/s）。

### 34.4 结果
| 项（`eval_bpe_i8`，hard） | old 100k | new 1M | acc old/new | vs v33 |
|---|---|---|---|---|
| v33（v30 权重，Q7+5-token） | 2.64957 [2.6307,2.6676] | 2.52177 [2.5162,2.5273] | 18.078 / 21.403 | — |
| clong（长标定，Q7） | 2.65797 [2.6393,2.6761] | 2.53350 [2.5278,2.5394] | 18.067 / 21.137 | +0.0084 / +0.0117（new 显著差） |
| **q15clong（q15+长标定）** | **2.58984 [2.5717,2.6075]** | **2.46594 [2.4604,2.4716]** | **20.546 / 23.526** | **−0.0597 / −0.0558（CI 不重叠）** |

### 34.5 部署链（v34）
- 工具：`quantize.row_tables` q15 分支（`TESS_Q15=1`）、`write_svh` 注释、`export_mem` q15 表、`make_hexmem` 4-hex、`run_all` setdefault `TESS_Q15=1`/`TESS_CALIB_LONG=1`（默认切 v34；回退 v33/v27 显式设 0）；`trained.npz`/`trained_distill.npz` ← `trained_bpe_i8_q15clong.npz`（sha `15F83DDF…`）。
- 导出：显式 env 与**裸跑 `run_all.py`** 均 exit 0、11/11 PASS（裸跑 19.3 s，`_default_runall_v34.log`）；`mem/w.mem` sha `94396193…`、`params.json` `2AAC896C…`、`golden.json` `C80AF293…` 逐字节同（`rtl/params.svh` 仅权重注释行不同）；golden 8 步 argmax [98,248,121,73,486,73,100,91]；board golden：zzz [69,179,107,79,120,118,1,121]、First [39,119,201,226,79,120,118,111]、ROMEO [2,39,74,111,79,330,73,75]、tessera [0,39,93,162,198,165,66,61]、ItWas [98,248,121,73,486,73,100,91]。
- RTL：`tess_pkg.f_rshmul`（48-bit 积 + 舍入）；`gemm_row` `mulrom/mul_b` 16-bit + `f_rshmul(acc·MUL, 15+SH)`；`tb_gemm_row` `tmul` 16-bit/期望值/饱和定向；`tb_gemm_simple` 127→`16'd127`；形状/层数逻辑不动。
- 仿真：`pwsh scripts/sim.ps1` → **ALL PASS 10/10**（`results/exp/v34_sim.log`；tb_axil 117/117、tb_gemm_row 840/840 cycles=1715、tb_gemm_simple 16/16 28、tb_kv 4096/4096、tb_lcd_text 16/16、tb_model E2E 8×512 cycle=568,103、tb_norm 84/84 387、tb_sample PASS（T1 [75,98,248,121,73,109,71,94]、T2 [144,76,215,94,169,72,176,85]）、tb_softmax PASS、tb_uart 5/5）。
- 构建：`scripts\\bd_v34.tcl`（隔离工程 `tessera_ps_v34`，因 `prj/tessera_ps` 被用户 Vivado GUI 占用）：post-synth WNS +@@SYNTH_WNS@@；impl **WNS +@@WNS@@ / WHS +@@WHS@@**（0 违例）；Slice LUT **@@LUT@@**（@@LUT_PCT@@%）、FF **@@FF@@**（@@FF_PCT@@%）、BRAM **@@BRAM@@**（@@BRAM_PCT@@%）、DSP **@@DSP@@**（@@DSP_PCT@@%）；bit sha `@@BIT_SHA@@`（4,045,674 B）、xsa @@XSA_SIZE@@ B；构建 ~@@BUILD_MIN@@ min（日志 `results/bd_v34_vivado.log`）。
- 上板（12/22 @@BOARD_RANGE@@，`run_v34_board.ps1` 5 步）：**5/5 贪心 48/48、无 RETRY**；T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；E1/E2（20 次确定）：TTFT @@TTFT_SHORT@@ ms、TPOT @@TPOT_SHORT@@、e2e ItWas @@ITWAS_E2E@@、NP32 @@NP32_E2E@@；板级 `[5] cycles` ItWas(NP=12) @@ITWAS_CYC@@（tessera @@TESS_CYC@@ / FirstNL @@FIRST_CYC@@ / ROMEO @@ROMEO_CYC@@ / zzz @@ZZZ_CYC@@）；`hw_measure.csv` 共 @@CSV_TOTAL@@ 行（v34 +21）。

### 34.6 判读与遗留
- 收益来自 q15（与长标定协同）：§33 的 15k 消融方向一致且 30k 幅度更大（−0.015/−0.026 → −0.060/−0.056）；长标定单独在 15k 是 −0.047/−0.078、在 30k 单独不成立（+0.008/+0.012）→ 二者有交互/对训练动态敏感。
- 未做/待做：q15 单因素 30k 对照（拆开 q15 与长标定）；exp8/rope17 30k（15k 已负）；B 组（ema/wd/dropout）与 C 组（qknorm/softcap/resscale）结果稍后并入；更远见 §27.5。
- 教训：训练进程崩溃后僵尸会长时间占 GPU/commit，重启前用 CIM Terminate 清；GPU 竞争拖慢 30k 训练（5.4 vs 10 it/s）；`prj/` 被 Vivado GUI 占用时用隔离工程副本（`bd_v34.tcl`）而不是杀用户进程。

### 34.7 产物
- 权重：`tools/tessera/bpe/trained_bpe_i8_q15clong.npz`（= `trained.npz`/`trained_distill.npz`）、`trained_bpe_i8_clong.npz`（对照）；训练日志 `results/exp/abc_train_{clong_r4,q15clong_r3}.log`、`abc_train_{clong,q15clong}.json`。
- 评测：`results/exp/eval_abc_{clong,q15clong}.json`（+log）。
- 部署：`results/exp/_run_abc_train.py`、`_eval_abc.py`、`_mk_v34_scripts.py`、`_fill_v34_tb_golden.py`、`_fill_v34_tb_axil.py`、`results/exp/deploy_v34_run_all.log`、`_default_runall_v34.log`、`results/exp/v34_sim.log`、`scripts/bd_v34.tcl`、`results/bit_v34/tessera_ps_v34.{bit,xsa}`、`results/exp/run_v34_board.ps1`、`results/exp/_v34_tb_runs.json`、`results/vectors/golden_v34_board.json`、`results/exp/ps7_init_v34.tcl`、`_program_v34.tcl`、`_v34_board_all.tcl`、`_v34_verify_board.py`、`run_e1e2_v34.ps1`、`_merge_hw_measure_v34.py`、`hw_measure_v34.{csv,log}`、`results/hw_v34_all.log`、`results/exp/hw_v34_verify.log`。
""")
t = t.rstrip("\n") + "\n" + sec + "\n"
ledger = fill(
    "| 103 | v34 部署（q15 重量化尾数 + 长标定 128-token 窗，12/22 16:45–21:0x） | `trained_bpe_i8_q15clong.npz`（L4F104 30k，q15+长标定）、`_run_abc_train.py`、`eval_abc_*.json`、`_mk_v34_scripts.py`、`scripts/bd_v34.tcl`、`results/bit_v34/`、`hw_measure.csv` | **old 2.58984 / new 2.46594**（vs v33 −0.0597/−0.0558，CI 不重叠；acc +2.47/+2.12 pt）；clong 2.65797/2.53350 不部署；上板 5/5 48/48（无 RETRY）；sim ALL PASS 10/10；**采纳（部署为 v34）** | 见 §34 |\n")
lines = t.split("\n")
hits = [i for i, l in enumerate(lines) if l.startswith("| — | **未执行/未做** |")]
assert len(hits) == 1, hits
lines[hits[0]:hits[0]] = ledger.rstrip("\n").split("\n")
t = "\n".join(lines)
# 未执行行：追加 v34 之后待做
old_tail = "更远见 §27.5。"
if old_tail in t:
    t = rep(t, old_tail, old_tail + " **v34 后**：q15 单因素 30k 对照；exp8/rope17 30k；B/C 组结果并账。")
save(p, t)
print("docs/90 OK", len(t.split("\n")), "lines")

# ============================================================ docs/20 §23
p = ROOT / "docs" / "20_verify.md"
t = load(p)
t = t.rstrip("\n") + "\n" + fill("""

## 23. v34（q15 重量化尾数 + 长标定 128-token 窗）仿真 + 周期 + 构建 + 上板（12/22 16:45–21:0x）

- 权重：`trained_bpe_i8_q15clong.npz`（L4F104 30k，seed 20261210，长标定 128 + q15）；`trained.npz`/`trained_distill.npz` 已切到它。
- 评测（`eval_abc_q15clong.json`，`eval_bpe_i8` hard）：**old 2.58984 [2.5717,2.6075] acc 20.546% / new 2.46594 [2.4604,2.4716] acc 23.526%**；vs v33（2.64957/2.52177）显著 −0.0597/−0.0558；`clong`（无 q15）2.65797/2.53350 → 不部署。
- 导出：`TESS_Q15=1 TESS_CALIB_LONG=1` 与**默认切 v34 后的裸 `run_all.py`** 均 exit 0、11/11 PASS（裸跑 19.3 s）；`mem/w.mem` sha `94396193…`、`params.json` `2AAC896C…`；golden 8 步 argmax [98,248,121,73,486,73,100,91]。
- 仿真（`results/exp/v34_sim.log`）：**ALL PASS 10/10**；tb_axil 117/117（CYCLES=143,299）、tb_gemm_row 840/840（cycles=1,715；16-bit 表 + 饱和定向通过）、tb_gemm_simple 16/16（28）、tb_kv 4096/4096、tb_lcd_text 16/16、tb_model E2E 8 步×512 逐位 PASS（cycle=568,103）、tb_norm 84/84（387）、tb_sample PASS（greedy==golden；T1 [75,98,248,121,73,109,71,94]；T2 [144,76,215,94,169,72,176,85]；greedy 514,127 / sample 524,129）、tb_softmax 16/16（200）、tb_uart 5/5。
- 周期：q15 不改拍数（`cycles_summary_v33.txt` 仍成立：prefill(12) 158,568、decode 58,506/tok、54.545 MHz 墙钟 ×0.9166）。
- 构建（`scripts\\bd_v34.tcl`，隔离工程 `tessera_ps_v34`）：post-synth +@@SYNTH_WNS@@ → impl **WNS +@@WNS@@ / WHS +@@WHS@@**（0 违例）；LUT @@LUT@@（@@LUT_PCT@@%）、FF @@FF@@（@@FF_PCT@@%）、BRAM @@BRAM@@（@@BRAM_PCT@@%）、DSP @@DSP@@（@@DSP_PCT@@%）；bit `results/bit_v34/tessera_ps_v34.bit`（sha `@@BIT_SHA@@`）。
- 上板（12/22 @@BOARD_RANGE@@）：`run_v34_board.ps1` 5 步：`_program_v34.tcl` → `_v34_board_all.tcl` → `_v34_verify_board.py` **5/5 贪心 48/48（无 RETRY）**、T1/T2 逐位一致 → 重烧 → `run_e1e2_v34.ps1`（TTFT @@TTFT_SHORT@@ ms、TPOT @@TPOT_SHORT@@、e2e ItWas @@ITWAS_E2E@@、NP32 @@NP32_E2E@@）→ merge（`hw_measure.csv` @@CSV_TOTAL@@ 行）。""")
save(p, t)
print("docs/20 OK", len(t.split("\n")), "lines")

# ============================================================ docs/30 §24
p = ROOT / "docs" / "30_build.md"
t = load(p)
t = t.rstrip("\n") + "\n" + fill("""

## 24. v34（q15 重量化尾数 + 长标定 128-token 窗）构建与上板（12/22 16:45–21:0x）

- 隔离工程：`scripts/bd_v34.tcl`（只把 `set proj_name` 改为 `tessera_ps_v34`；`prj/tessera_ps` 当时被用户 Vivado GUI 占用，避免杀用户进程）→ `prj/tessera_ps_v34/tessera_ps_v34.runs/impl_1/system_wrapper.bit` + `tessera_ps_v34.xsa`，归档 `results/bit_v34/`。
- 构建：~@@BUILD_MIN@@ min（`results/bd_v34_vivado.log`）；post-synth WNS +@@SYNTH_WNS@@；impl **WNS +@@WNS@@ / WHS +@@WHS@@**（0 违例）；LUT @@LUT@@（@@LUT_PCT@@%）、FF @@FF@@（@@FF_PCT@@%）、BRAM @@BRAM@@（@@BRAM_PCT@@%）、DSP @@DSP@@（@@DSP_PCT@@%）；bit 4,045,674 B sha `@@BIT_SHA@@`；xsa @@XSA_SIZE@@ B sha `@@XSA_SHA@@`。
- 上板：`_program_v34.tcl`（source `results\\exp\\ps7_init_v34.tcl`）→ `_v34_board_all.tcl` → `_v34_verify_board.py`：**5/5 贪心 48/48**（无 RETRY）、T1 两次逐位一致、T1/T2=tb RUN1/RUN3；重烧后 `run_e1e2_v34.ps1`：TTFT @@TTFT_SHORT@@ ms、TPOT @@TPOT_SHORT@@、e2e ItWas @@ITWAS_E2E@@、NP32 @@NP32_E2E@@；`_merge_hw_measure_v34.py` → `hw_measure.csv` @@CSV_TOTAL@@ 行。
- 一键脚本 `results/exp/run_v34_board.ps1`（5 步）与生成器 `_mk_v34_scripts.py`（golden 由新 mem 重算、校验脚本不再硬编码 token、ps7_init 从 XSA 解出并断言 FCLK 0x00102100）。""")
save(p, t)
print("docs/30 OK", len(t.split("\n")), "lines")

# ============================================================ docs/66 §21
p = ROOT / "docs" / "66_int8.md"
t = load(p)
t = t.rstrip("\n") + "\n" + fill("""

## 21. v34：q15 重量化尾数 + 长标定 128-token 窗（12/22；语义 y_q=sat8(rs(y32·MUL, 15+SH7))，Q7→16-bit 表）

- **表宽**：per-row MUL 由 7-bit Q7（clamp [64,127]）改为 **16-bit**：`MUL=round(127·2^(15+SH7)/M)` clamp [1,65535]，`SH=SH7+8`（8..23）；语义 `y_q=sat8(rs(y32·MUL, 15+SH7))`，对 `ref_int`/`train` 仍是 `rs(y32·MUL, 7+shq)`（shq 已含 +8）；sanity：`row_tables == _q15_row_tables` True、gain·M p50 126.999。
- **表链**：`mem/mul_*.mem`、`mem/sh_*.mem`、`mem/hex/mul.mem`（4 hex/行）、`sh.mem` 不变；`params.svh` 头注明 `TESS_Q15=1` 与 `TESS_CALIB_LONG=1`。
- **长标定**：`TESS_CALIB_LONG=1` → `CALIB_TEXT='calib_long_128: natural-text 128-token window (train corpus bytes [100000:100128])'`；`quantize.calibrate` 的 token 数断言、`export_mem`/`gen_vectors` 的 prompt 字段检查、`run_all` 的标定 prompt 断言全部泛化（prompt token 数任意）。
- **RTL**：`tess_pkg.f_rshmul(prod48, sh)`（48-bit 积 + 舍入算术右移）；`gemm_row` `mulrom/mul_b` 8→16 bit、`qb[j]=sat8(f_rshmul(acc[j]*MUL, 15+SH))`；`tb_gemm_row` `tmul` 16-bit + 期望值 + 表宽定向检查；`tb_gemm_simple` 127→`16'd127`。
- **结果**：eval **old 2.58984 / new 2.46594**（vs v33 −0.0597/−0.0558，CI 不重叠；acc +2.47/+2.12 pt）；`clong`（无 q15）2.65797/2.53350 不部署。
- 上板 5/5 贪心 48/48（无 RETRY）；`results/exp/v34_sim.log` ALL PASS；`docs/90` §34。""")
save(p, t)
print("docs/66 OK", len(t.split("\n")), "lines")

# ============================================================ docs/70 §25
p = ROOT / "docs" / "70_architecture.md"
t = load(p)
t = t.rstrip("\n") + "\n" + fill("""

## 25. v34：q15 表宽（8→16 bit）+ 长标定架构（12/22）

- **重量化出口加宽**：`gemm_row` 行尾 `qb[j] = sat8(f_rshmul(acc[j] * MUL16, 15+SH))` — 32-bit 累加 × 16-bit MUL = 48-bit 积（`f_rshmul` 里 `sat8` 前不截断），SH 8..23；比 Q7 多 ~8 bit 有效精度，定点税（§27）的主要来源之一被回收；DSP 用量由 32×8→2 个 32×16（每行 2 DSP，不变），资源基本不变（LUT +@@LUT_DELTA@@）。
- **长标定窗**：标定 prompt 由 5-token `'tessera!'` 改为自然文本 128-token 窗（`calib_long_128`，语料字节 `[100000:100128]`），per-row 饱和/表覆盖真实长序列幅值；工具链全部由 `TESS_CALIB_LONG` 开关驱动（prompt 断言泛化）。
- **默认切换**：`run_all.py` 顶部 setdefault `TESS_Q15=1`/`TESS_CALIB_LONG=1`（只影响部署入口；训练/实验脚本仍由 env 显式控制）；`trained.npz`/`trained_distill.npz` ← `trained_bpe_i8_q15clong.npz`。回退：显式 `TESS_Q15=0 TESS_CALIB_LONG=0` + 旧权重。
- **拍数/时序不变**（q15 不改状态机/流水；WNS +@@WNS@@ @54.545 MHz，v33 为 +1.256）。见 `docs/90` §34。""")
save(p, t)
print("docs/70 OK", len(t.split("\n")), "lines")

# ============================================================ docs/50
p = ROOT / "docs" / "50_technique.md"
t = load(p)
t = rep(t, "**v33 拍数同 v32**：prefill(12) 158,568", "**v33/v34 拍数同 v32**：prefill(12) 158,568")
t = rep(t, "> **12/21 更新**：**v33 = v32 逻辑 + P3 提频", fill(
    "> **12/22 更新**：**v34 = v33 逻辑/拍数 + q15 重量化尾数（16-bit MUL）+ 长标定 128-token 窗**（`docs/90` §34）："
    "eval **old 2.58984 / new 2.46594**（vs v33 −0.0597/−0.0558，CI 不重叠；acc +2.47/+2.12 pt）；`clong`（无 q15）2.65797/2.53350 不部署；"
    "WNS +@@WNS@@ @54.545 MHz；已上板（5/5 贪心 48/48、无 RETRY）。\n"
    "> **12/21 更新**：**v33 = v32 逻辑 + P3 提频"))
t = rep(t, "**P3 已做（v33：50→54.545 MHz，墙钟 −8.3%，WNS +1.256；已上板）**；", fill(
    "**P3 已做（v33：50→54.545 MHz，墙钟 −8.3%，WNS +1.256；已上板）**；**q15+长标定已做（v34：old −0.0597 / new −0.0558 bpb，CI 不重叠；acc +2.47/+2.12 pt；WNS +@@WNS@@；已上板 5/5 48/48 无 RETRY）**；"))
save(p, t)
print("docs/50 OK", len(t.split("\n")), "lines")
print("PATCH_OK")
