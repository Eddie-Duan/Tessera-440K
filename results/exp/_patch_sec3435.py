# -*- coding: utf-8 -*-
"""docs 回填 12/22：README v34 行 / §34（v34）+ §35（夜实验 B/C/own-σ/v35ema）+ docs/20 §23 + docs/30 §24 + docs/66 §21 + docs/70 §25 + docs/50 更新 + ledger 103/104。
用法：python -X utf8 results/exp/_patch_sec3435.py [--dry]"""
import sys, io, os, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRY = "--dry" in sys.argv


def load(p):
    return (ROOT / p).read_text(encoding="utf-8")


def save(p, t):
    if DRY:
        return
    (ROOT / p).write_text(t, encoding="utf-8")


def rep(t, old, new, cnt=1, label=""):
    n = t.count(old)
    if n != cnt:
        raise AssertionError(f"rep[{label}]: expect {cnt} got {n}: {old[:60]!r}")
    return t.replace(old, new)


def setline(t, prefix, newline, label=""):
    lines = t.split("\n")
    hits = [i for i, s in enumerate(lines) if s.startswith(prefix)]
    if len(hits) != 1:
        raise AssertionError(f"setline[{label}]: expect 1 got {len(hits)} for {prefix[:50]!r}")
    lines[hits[0]] = newline
    return "\n".join(lines)


def ins_before(t, prefix, block, label=""):
    lines = t.split("\n")
    hits = [i for i, s in enumerate(lines) if s.startswith(prefix)]
    if len(hits) != 1:
        raise AssertionError(f"ins_before[{label}]: expect 1 got {len(hits)} for {prefix[:50]!r}")
    lines[hits[0]:hits[0]] = block.split("\n")
    return "\n".join(lines)


# ============================================================ README
t = load("README.md")

HEAD = ("## 0. 当前状态（2026-12-22，**v34 = q15 重量化尾数 + 128-token 自然窗标定（L4F104 权重，30k 重训）**："
        "4 层 / FFN=104、390,144 参数；精度 old **2.58984**（−0.060）、new **2.46594**（−0.056）bpb、"
        "acc 20.55/23.53%（v33 2.64957/2.52177、18.08/21.40% → **+2.47/+2.12 pt**，CI 均不重叠）；"
        "拍数同 v33（prefill(12) **158,568 拍**、decode **58,506 拍/词**）；仿真 10/10 ALL PASS；"
        "构建 WNS +0.831@54.545 MHz、LUT 26,047 完成；**上板待板卡接入**（12/22 21:30 起 COM11 缺席））")
t = setline(t, "## 0. 当前状态（2026-12-21，", HEAD, "readme-head")

ROW_V34 = (
    "| **v34（12/22 15:00–19:40，q15 重量化 + 128-token 自然窗标定，生产）** | "
    "**精度改动**：① `gemm_row` 重量化出口 16-bit MUL（`mulrom/mul_b` 7→16 bit，`f_rshmul` 32×16→48-bit 积，"
    "`sat8(f_rshmul(acc[j], MUL, 7+SH))`，SH 绝对值 +8 → `15+shq`）；② `quantize.row_tables` 在 `TESS_Q15=1` 时 MUL 取 15-bit（[1,65535]）、"
    "SH=shq+8（Q7 旧路径 `TESS_Q15=0` 保留）；`export_mem`/`make_hexmem` 按表宽写（mul 4 hex/16-bit 或 2 hex/8-bit）；"
    "③ 长标定：`quantize.CALIB_LONG=1` 用自然文本 128-token 窗（`tools/tessera/bpe/calib_long_128.npy`），"
    "`quantize/export_mem/gen_vectors/run_all` 的标定 prompt 文案随 `CALIB_TEXT`；"
    "④ `run_all.py` 默认开 `TESS_Q15=1`、`TESS_CALIB_LONG=1`；`trained.npz`/`trained_distill.npz` = `trained_bpe_i8_q15clong.npz`（sha256 `15F83DDF…`）；"
    "⑤ RTL 无新宏（16-bit 表对 8-bit 表向后兼容）。训练 30k（clong 对照 best 3.8083/21.89% 显著更差；q15clong best 3.7493/24.00%）；"
    "**评测 CI**：old **2.58984** [2.5717,2.6075] / acc **20.546%** [20.09,21.01]、new **2.46594** [2.4604,2.4716] / acc **23.526%** [23.38,23.68]"
    "（v33 2.64957/2.52177 → **−0.0597 / −0.0558 bpb，+2.47 / +2.12 pt**，CI 不重叠）；固定温度审计（τ 全网格 v34 更好，Δ −0.044~−0.064）→ 增益非 σ 协议效应；"
    "sim **10/10 ALL PASS**（`results/exp/v34_sim.log`：tb_axil 117/117、tb_model 8 步 568,103 拍、tb_sample PASS、golden 换 v34）；"
    "构建 post-synth WNS **+3.307**、impl **+0.831 / +0.053**（0 违例）、LUT **26,047**（48.96%）、FF 10,164（9.55%）、BRAM 116.5（83.21%）、DSP 74（33.64%）；"
    "bit `results/bit_v34/tessera_ps_v34.bit`（SHA256 `73D31193…3035`，4,045,674 B）；`docs/90` §34 |"
)
ROW_V34_BOARD = (
    "| **v34 上板（待板卡接入）** | ⏳ **未完成**：12/22 21:30–22:52 多次轮询 COM11 不在、PnP 无 CH340/FT2232（板卡未接/未上电）；"
    "脚本已就绪：`run_v34_board.ps1`（`_program_v34.tcl` → `_v34_board_all.tcl` → `_v34_verify_board.py` → 重烧 → `run_e1e2_v34.ps1` → `_merge_hw_measure_v34.py`）；"
    "板上预期 cycles 同 v33（q15 不改拍数）。接入后填 `_sec34_M.json` 并更新 `docs/90` §34.7 |"
)
t = ins_before(t, "| **v33（12/21 21:26–21:58，P3 提频：请求 55 → 实际 54.545456 MHz，生产）** |",
               ROW_V34 + "\n" + ROW_V34_BOARD, "readme-v34-row")

SIM_ROW = (
    "| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb，v34 重跑 `results/exp/v34_sim.log`："
    "tb_axil **117/117**（CYCLES=143,299）、tb_gemm_row 840/840 **cycles=1715**、tb_gemm_simple 16/16 **cycles=28**、"
    "tb_kv **4096/4096**、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等 **cycle=568,103**（v34 同 v33）、"
    "tb_norm 84/84 cycles=387、tb_sample PASS（golden v34：`GOLD_G` 69,179,107,79,120,118,1,121；T1 first8 [75,98,248,121,73,109,71,94]、"
    "T2 [144,76,215,94,169,72,176,85]）、tb_softmax PASS、tb_uart 5/5；golden `golden_v34_board.json`（`_mk_v34_scripts.py --golden-only` 重算）；"
    "L2F320 回归 `-d TESS_L2F320` 另跑；L3F176 实验分支 `TESS_L3F176` 保留） |"
)
t = setline(t, "| **仿真** |", SIM_ROW, "readme-sim")

TIMING_ROW = (
    "| 时序/资源（v34，54.545 MHz） | 实现后 **WNS +0.831 ns / WHS +0.053 ns**（TNS/THS 0，0 违例；post-synth +3.307；v33 为 +1.256/+0.067）；"
    "Slice LUT **26047**（48.96%，v33 24739 → +1,308）、FF **10164**（9.55%）、BRAM **116.5**（83.21%）、DSP **74**（33.64%）（q15 16-bit 重量化乘法 + 表加宽所致） |"
)
t = setline(t, "| 时序/资源（v33，54.545 MHz） |", TIMING_ROW, "readme-timing")

ROW_V34_CHG = (
    "| **v34 改了什么** | ① `rtl/gemm_row.sv`：表口 7→16 bit（`mulrom/mul_b`），重量化 `f_sat8(f_rshmul(acc[j], mul_b[..], 7+shn_b[..]))`；"
    "`rtl/tess_pkg.svh` 加 `f_rshmul`（32×16→48 bit 截断）；② `rtl/params.svh` + `mem/` 重导出（表 3,136 行 mul 16-bit；SH 绝对值 +8）；"
    "③ `tools/tessera/quantize.py`（`TESS_Q15` 15-bit `row_tables`、`TESS_CALIB_LONG`/`CALIB_LONG`/`CALIB_TEXT`）、`export_mem.py`、`make_hexmem.py`、"
    "`gen_vectors.py`、`run_all.py`（默认 `TESS_Q15=1`、`TESS_CALIB_LONG=1`；直接跑即复现 v34）；"
    "④ `tools/tessera/train.py`/`train_distill.py` 加 EMA/SWA/WD/dropout 候选（B 组 12/22 夜实验，默认路径不变）；"
    "⑤ tb golden 换 v34（`_fill_v34_tb_golden.py`、`_fill_v34_tb_axil.py`）；`_mk_v34_scripts.py` 生成全套 v34 脚本 |"
)
t = ins_before(t, "| **v33 改了什么** |", ROW_V34_CHG, "readme-v34-chg")

# 已知限制行（L43）：生产/精度字样更新
t = rep(t, "生产 = **v32**（v30 权重 + v31 流水 + P1/P2）", "生产 = **v34**（q15 + 长标定权重 + v31 流水 + P1/P2 + P3）", 1, "readme-lim-prod")
t = rep(t, "BPE-int8 只到\"局部通顺的碎片\"（v30–v32 2.52 bpb）", "BPE-int8 只到\"局部通顺的碎片\"（v30–v32 2.52；v33 2.65/2.52；v34 2.59/2.47 bpb）", 1, "readme-lim-acc")
t = rep(t, "① 吞吐（v32）：decode **58,506 拍/token**", "① 吞吐（v32 起；v33/v34 相同）：decode **58,506 拍/token**", 1, "readme-lim-thru")

# 复现块（5 行）
R1 = "1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb；默认 L4F104 + v34 RTL/权重）"
R2 = ("2. 出 bit：`vivado -mode batch -source scripts\\bd_v34.tcl -tclargs bitstream`（隔离工程 `tessera_ps_v34`，~24–49 min；"
      "本次 synth 20:39→20:55、批处理卡 `wait_on_run` 后手动 `bd_v34_impl.tcl` 21:17:39→21:28:38 出 bit；日志 `results/bd_vivado_v34.log`、`results/bd_v34_impl.log`）"
      "→ `prj/tessera_ps_v34/tessera_ps_v34.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps_v34/tessera_ps_v34.xsa`（另拷到 `results/bit_v34/`）")
R3 = ("3. 上板（BOOT MODE=JTAG）：`pwsh -File results\\exp\\run_v34_board.ps1`（或逐步：`xsdb.bat results\\_program_v34.tcl` → `xsdb.bat results\\_v34_board_all.tcl` → "
      "`python results\\_v34_verify_board.py` → 重跑 `_program_v34.tcl` → `pwsh -File results\\exp\\run_e1e2_v34.ps1 -Port COM11` → "
      "`python results\\exp\\_merge_hw_measure_v34.py`）；`_program_v34.tcl` 会 source `results\\exp\\ps7_init_v34.tcl`")
R4 = ("4. 调试与账：`docs/90_experiment_report.md`（v34 见 §34、夜实验见 §35、v33 见 §32、v32 见 §31、v31 见 §30、v30 见 §29、v29 见 §28、v28 见 §23、v27 见 §21–§22）、"
      "`docs/20_verify.md` §23、`docs/30_build.md` §24、`docs/66` §21、`docs/70` §25")
R5 = ("5. 回退：v34→v33 权重/表/RTL 都变了：`git checkout 6b4059b -- rtl mem tb tools results/vectors scripts` + `make_hexmem.py`"
      "（或直接烧 `results/bit_v33/tessera_ps_v33.bit` 配 v33 的 mem/golden），不能只换 bit；v33→v32 只换 bit（同时 `_program_v32.tcl` 用旧 ps7_init 50 MHz）；"
      "v32→v31、v31→v30 只换 bit（同权重/golden，`results/bit_v3x/`）；v30 与 v29 权重/golden 不同 → 回退需 `git checkout 4c9b4b5 -- rtl/ tb/ mem/ tools/ results/vectors/` 并重建/烧 `results/bit_v29/tessera_ps_v29.bit`。")
t = setline(t, "1. 仿真：", R1, "readme-r1")
t = setline(t, "2. 出 bit：", R2, "readme-r2")
t = setline(t, "3. 上板（BOOT MODE=JTAG）：", R3, "readme-r3")
t = setline(t, "4. 调试与账：", R4, "readme-r4")
t = setline(t, "5. 回退：", R5, "readme-r5")

# 目录
t = rep(t, "生产权重 `trained_bpe_i8_l4f104.npz`", "生产权重 `trained_bpe_i8_q15clong.npz`", 1, "readme-dir-ckpt")
t = rep(t, "· trained.npz（生产 int8-BPE 权重 = v30 L4F104 ckpt，sha256 `7A322713…`；L2F320 回归权重见 §5 步骤 1）",
        "· trained.npz（生产 int8-BPE 权重 = v34 q15clong ckpt，sha256 `15F83DDF…`；v30–v33 权重 `bpe/trained_bpe_i8_l4f104.npz`；L2F320 回归权重见 §5 步骤 1）", 1, "readme-dir-trained")
t = rep(t, "· mul/sh 表（3,136 行）·", "· mul 表 16-bit（Q15）/ sh 表（3,136 行）·", 1, "readme-dir-mul")

# §5 跑起来
t = rep(t, "**默认形状 = L4F104（v30–v33）**", "**默认形状 = L4F104（v30–v34）**", 1, "readme-s5-shape")
t = rep(t, "再 $env:TESS_LAYERS=2; $env:TESS_FFN=320; $env:TESS_WEIGHTS=\"tools\\tessera\\trained_v27.npz\"",
        "再 $env:TESS_LAYERS=2; $env:TESS_FFN=320; $env:TESS_Q15=0; $env:TESS_CALIB_LONG=0; $env:TESS_WEIGHTS=\"tools\\tessera\\trained_v27.npz\"", 1, "readme-s5-l2f320")
t = rep(t, "# 3) 综合出 bit（~24 分钟；日志 results\\bd_vivado_v33.log）\nD:\\Xilinx\\Vivado\\2020.2\\bin\\vivado.bat -mode batch -source scripts\\bd.tcl -tclargs bitstream",
        "# 3) 综合出 bit（~24–49 分钟；日志 results\\bd_vivado_v34.log；隔离工程 scripts\\bd_v34.tcl）\nD:\\Xilinx\\Vivado\\2020.2\\bin\\vivado.bat -mode batch -source scripts\\bd_v34.tcl -tclargs bitstream", 1, "readme-s5-build")
t = rep(t, "# 4) 上板（BOOT MODE=JTAG）：烧 v33 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v33.tcl\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v33_board_all.tcl",
        "# 4) 上板（BOOT MODE=JTAG）：烧 v34 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v34.tcl\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v34_board_all.tcl", 1, "readme-s5-board")

# 已知限制 item 8
t = rep(t, "8. **吞吐仍可再上台阶**：v32 仿真 decode **58,506 拍/词**、prefill(12) **158,568 拍**；",
        "8. **吞吐仍可再上台阶**：v34（同 v33）仿真 decode **58,506 拍/词**、prefill(12) **158,568 拍**；", 1, "readme-lim8")

save("README.md", t)
print("README OK", len(t.split("\n")), "lines")

# ============================================================ docs/90 §34 + §35 + ledger
t = load("docs/90_experiment_report.md")

SEC34 = r"""
## 34. v34：q15 重量化尾数 + 128-token 自然窗标定 + 30k 重训（12/22 15:00–19:40；构建/仿真完，上板待板卡接入）

### 34.1 候选来源与实验设计
- §33 的 **q15** 消融（L4F104 15k 软路径：配对 Δold −0.0148 / new −0.0261 bpb，显著正）与 §27 的 **calib_long**（15k L2F320 消融，对 norm_exact −0.047/−0.078；§27.4g 判种子复现不稳健）→ 12/22 把两者与 30k 全量重训结合验证：
  - **clong** = L4F104 + 30k + 长标定（128-token 自然文本窗）单独；
  - **q15clong** = clong + q15（15-bit MUL 重量化）。
- 训练配方同 v30：L4F104、lr 3e-4→3e-5 cosine、warmup 500、alpha 0.5、T 1.0、recal 250、val_every 500、seed 20261210、batch 32、seq 128；长标定 token = `tools/tessera/bpe/calib_long_128.npy`（训练语料字节 `[100000:100128]` 的自然文本窗，与 `abl_calib_long` 同源）。
- 耗时：clong r4 5,580.6 s；q15clong r3 5,432 s（30k 步；两 run 因 GPU/commit 事故各重启多次，见 §35.4/事故记录）。

### 34.2 训练与评测（`eval_bpe_i8`，hard=True 部署口径；CI = paired bootstrap 2000）
| run | best val8 | old bpb [95% CI] | old acc% | new bpb [95% CI] | new acc% |
|---|---|---|---|---|---|
| v33（生产基线） | — | 2.64957 [2.6307,2.6676] | 18.078 | 2.52177 [2.5162,2.5273] | 21.403 |
| clong（30k 长标定） | 3.8083 / 21.89% | 2.65797 [2.6393,2.6761] | 18.067 [17.70,18.45] | 2.53350 [2.5278,2.5394] | 21.137 [21.00,21.27] |
| **q15clong（30k 长标定 + q15）** | **3.7493 / 24.00%** | **2.58984 [2.5717,2.6075]** | **20.546 [20.09,21.01]** | **2.46594 [2.4604,2.4716]** | **23.526 [23.38,23.68]** |

- **clong 单独：显著更差**（old +0.0084 / new +0.0117 vs v33，CI 不重叠）→ 关（长标定单独 30k 无益）。
- **q15clong：四项全显著更好**（vs v33：Δold **−0.05973**、Δnew **−0.05583** bpb；acc **+2.468 / +2.123 pt**；CI 均不重叠）。σ_own：v33 38106.7/37951.1；clong 38425.0/38213.7；q15clong 36803.9/36752.9。
- q15 在长标定下的增益（对同形状 clong：−0.0681/−0.0676）大于 5-token 标定下（§33：−0.0148/−0.0261）→ 长标定放大了 Q7 MUL 的舍入损失，q15 补回。

### 34.3 固定温度 / own-σ 审计（`_audit_temp.py`、`audit_temp.json`；τ 网格 0.70–3.00，old/new；τ=σ_own/t）
| τ | v33 old | v34 old | Δold | v33 new | v34 new | Δnew |
|---|---|---|---|---|---|---|
| 1.00（own-σ 口径） | 2.64957 | 2.58984 | −0.05973 | 2.52177 | 2.46594 | −0.05583 |
| 1.70（old 最优） | 2.39937 | 2.33200 | **−0.06737** | — | — | — |
| 1.80（new 最优） | — | — | — | 2.20622 | 2.14565 | **−0.06057** |

- **全 τ 网格 v34 更好**（Δold −0.0445~−0.0686、Δnew −0.0415~−0.0635）→ 增益不是 σ_own 协议效应；acc 增益为 argmax 口径，不受温度影响。
- 附带结论（§35.3）：own-σ bpb 对 logit 标度敏感（纯标度变形可造 −0.05~−0.13 bpb 表面收益）→ 今后 bpb 结论须补报固定/最优温度与 acc。

### 34.4 工具链 / RTL 改动（q15 通路 + 长标定）
- `rtl/gemm_row.sv`：`mulrom`/`mul_b` 7→16 bit；重量化 `qb[j] = f_sat8(f_rshmul(acc[j], mul_b[..], 7+shn_b[..]))`。
- `rtl/tess_pkg.svh`：新增 `f_rshmul`（32×16→48-bit 积、右移饱和）；`rtl/params.svh` 重导（SH 绝对值 +8）；`mem/` 全量重导（mul 16-bit 表；w.mem/emb/gamma 同形）。
- `tools/tessera/quantize.py`：`TESS_Q15=1` 时 `row_tables` 用 15-bit MUL（[1,65535]）、`shq+8`；`TESS_CALIB_LONG=1` 时 `CALIB_TEXT`=长窗、`quantize` 用 `calib_long_128.npy` 作标定 token（`TESS_Q15=0`/`TESS_CALIB_LONG=0` 保留旧 Q7/5-token 路径）；`write_svh`。
- `export_mem.py`/`make_hexmem.py`/`gen_vectors.py` 表宽与文案；`run_all.py` 默认 `TESS_Q15=1`、`TESS_CALIB_LONG=1`、`TESS_WEIGHTS` 默认 `tools/tessera/trained.npz`（= q15clong ckpt，sha `15F83DDF…`；`trained_distill.npz` 同名同内容）。
- 默认复现：裸 `python tools\tessera\run_all.py` → exit 0、19.29 s、11/11 PASS（`results/exp/_default_runall_v34.log`）；产物与 v34 部署字节一致（golden 8 步 argmax [98,248,121,73,486,73,100,91]）。
- L2F320 回归：`TESS_LAYERS=2 TESS_FFN=320 TESS_Q15=0 TESS_CALIB_LONG=0` + v27 权重（`git show 4c9b4b5:tools/tessera/trained.npz`）。

### 34.5 仿真（xsim）
- `pwsh -File scripts/sim.ps1` → 10/10 ALL PASS（`results/exp/v34_sim.log`）：tb_axil 117/117（CYCLES=143,299）、tb_gemm_row 840/840 cycles=1715、tb_gemm_simple 16/16 cycles=28、tb_kv 4096/4096、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等（cycle=568,103，同 v33）、tb_norm 84/84 cycles=387、tb_sample PASS（golden zzz 前 8 = 69,179,107,79,120,118,1,121；T1 first8 [75,98,248,121,73,109,71,94]、T2 [144,76,215,94,169,72,176,85]）、tb_softmax PASS、tb_uart 5/5。
- golden：`golden_v34_board.json`（`_mk_v34_scripts.py --golden-only`）：zzz [69,179,107,79,120,118,1,121]、First [39,119,201,226,79,120,118,111]、ROMEO [2,39,74,111,79,330,73,75]、tessera [0,39,93,162,198,165,66,61]、ItWas [98,248,121,73,486,73,100,91]；tb_sample/tb_axil 已填（`_fill_v34_tb_golden.py`、`_fill_v34_tb_axil.py`）。

### 34.6 构建（`scripts/bd_v34.tcl`，隔离工程 `tessera_ps_v34`）
- 因 `prj/tessera_ps` 被用户 Vivado GUI 占用（`FIFO.xpr`，`[Project 1-161]` 无法删 runs 目录）→ 复制 `bd.tcl` 为 `scripts/bd_v34.tcl`（`proj_name tessera_ps_v34`）。
- 实际流程：20:39 起 synth；20:54:5x synth 完（post-synth WNS **+3.307**；dcp 落盘）；批处理卡在 `wait_on_run impl_1`（21:17:0x 手动杀掉 43920/54964）→ `scripts/bd_v34_impl.tcl`（open_checkpoint → opt/place/route → write_bitstream → write_xsa）21:17:39 → 21:27:15 → 21:28:38。
- 结果：impl **WNS +0.831 / WHS +0.053**（TNS/THS 0，42,757 endpoints；时钟 `clk_fpga_0` 18.333 ns = 54.546 MHz）；LUT **26,047**（48.96%，v33 24,739 → +1,308）、FF **10,164**（9.55%，+145）、BRAM **116.5**（83.21%，同）、DSP **74**（33.64%，同）。
- 产物：`results/bit_v34/tessera_ps_v34.bit`（4,045,674 B，SHA256 `73D31193AED153AF07EB7568422C54566C5E64AA2203A33E83E53B3D8A313035`）、`results/bit_v34/tessera_ps_v34.xsa`（1,517,296 B，SHA256 `C5067143D7136D1F00BC032CDB84B1074E5D7C40C869394CD7D162C63DDABCA5`）；`prj/tessera_ps_v34/` 副本。

### 34.7 上板：⏳ 待板卡接入
- 12/22 21:30–22:52 多次轮询：`COM11` 不在（`ports=[]`）、PnP present 无 CH340/FT2232（板卡未接/未上电）。
- 脚本就绪（`run_v34_board.ps1` 5 步）：`_program_v34.tcl`（source `results/exp/ps7_init_v34.tcl`）→ `_v34_board_all.tcl` → `_v34_verify_board.py` → 重烧 → `run_e1e2_v34.ps1 -Port COM11` → `_merge_hw_measure_v34.py`；`_v34_tb_runs.json` 已从 v34 sim 生成；golden_v34 的 5 prompt/采样 token 已供校验脚本。
- 板卡接入后：跑 `run_v34_board.ps1` → 填 `_sec34_M.json` 的 board/cycles/E1E2/CSV/board_range 字段 → 重跑本 patch 或等价更新 §34.7/README 行/docs20/docs30 + `docs/90` ledger 103。
"""

SEC35 = r"""
## 35. 12/22 夜：B 组 EMA/SWA/WD、C 组结构探针、own-σ 审计、v35ema 30k（12/22 21:00–23:xx）

### 35.1 B 组：EMA / SWA / WD / dropout（15k L4F104 软路径，seed 20261210；`abl_b_*.json`、`abl_b_REPORT.md`、`abl_b_summary.md`）
| 变体 | old bpb | Δold bpb [95% CI] | old acc% | Δold acc pp | new bpb | Δnew bpb [CI] | new acc% | Δnew acc pp | 判定 old/new |
|---|---|---|---|---|---|---|---|---|---|
| base | 2.66522 | — | 17.959 | — | 2.54962 | — | 20.828 | — | — |
| **ema:0.997** | **2.64219** | **−0.02303 [−0.02504,−0.02112]** | 18.358 | **+0.399 [+0.156,+0.627]** | **2.52521** | **−0.02442 [−0.02506,−0.02380]** | 21.374 | **+0.546 [+0.459,+0.626]** | ✅ 显著更好 / ✅ 显著更好 |
| ema:0.999 | 2.66640 | +0.00118（ns） | 17.551 | −0.408 | 2.55172 | +0.00209 | 20.640 | −0.188 | 无差异 / 显著更差 |
| ema swa:1500 | 2.65679 | −0.00842 [−0.01073,−0.00626] | 17.738 | −0.222（ns） | 2.53934 | −0.01029 [−0.01095,−0.00960] | 20.998 | +0.170 | 显著更好 / 显著更好 |
| ema swa:3000 | 2.65541 | −0.00981 [−0.01192,−0.00770] | 17.838 | −0.121（ns） | 2.54349 | −0.00614 [−0.00680,−0.00548] | 20.967 | +0.139 | 显著更好 / 显著更好 |
| ema last（末步） | 2.67307 | +0.00785 | 17.505 | −0.455 | 2.55714 | +0.00751 | 20.507 | −0.321 | 显著更差 / 显著更差 |
| wd=0.01 | 2.66271 | −0.00251（ns） | 17.418 | **−0.541 [−0.816,−0.266]** | 2.54323 | −0.00639 [−0.00733,−0.00551] | 20.898 | +0.070（ns） | 无差异 / 显著更好（acc 不一致） |

- 校验：ema run 的 best-val ckpt 与 base ckpt **逐位相同**（`main_equals_base_ckpt=true`，Δmain=0）→ EMA/SWA 不改训练轨迹；ema best val 3.8310/21.44%（3104 s）、wd 3.8469/21.31%（3060 s）。
- 结论：**EMA 0.997 是唯一明确、稳定、零推理成本赢家**（四项 CI 全显著同向）；SWA 1500/3000 小赢（约 1/3–1/2）；wd=0.01 不一致；ema 0.999/last 反而差；dropout 只做 300 步 smoke（old bpb 4.37102 vs base 4.35108，仅验证流程）→ **上 30k 验证**（§35.4）。

### 35.2 C 组：结构探针（L4F104 fp32 代理 15k，seed 20261210；`arch_*.json`、`arch_REPORT.md`）
| 变体 | old bpb [CI] | old acc% | new bpb [CI] | new acc% | Δold（配对 vs control） | Δnew | 判定 |
|---|---|---|---|---|---|---|---|
| control | 2.48292 [2.4655,2.5027] | 23.615* | 2.30937 [2.3043,2.3146] | 28.678* | 0 | 0 | — |
| qknorm（QK 后加 RMSNorm+γ） | 2.51369 [2.4936,2.5305] | 22.621 | 2.34070 [2.3338,2.3482] | 27.512 | +0.03077 [+0.02834,+0.03319] | +0.03132 | ❌ 负（acc −0.99/−1.17 pt） |
| softcap10（logits tanh 10 软帽） | 2.46220 [2.4436,2.4807] | 23.661 | 2.28511 [2.2798,2.2905] | 28.528 | −0.02072 [−0.02222,−0.01924] | −0.02426 | ⚠ bpb 正 / acc −0.15 pt；见 35.3 |
| softcap30 | 2.48293 [2.4642,2.5012] | 23.526 | 2.30962 [2.3044,2.3150] | 28.620 | +0.00001（ns） | +0.00025 | 无（raw 幅值>30 占 0% → 数学近恒等） |
| resscale（残差流可学习 α，每层 2 标量） | 2.48101 [2.4623,2.4994] | 23.626 | 2.30707 [2.3018,2.3124] | 28.716 | −0.00191 [−0.00327,−0.00059] | −0.00231 | ≈0（acc 无提升） |

- \* control 的 acc 为 C 组新窗口口径（23.615/28.678）；12/18 probe 口径为 24.627/29.949（bpb 两套一致，acc 为另一套窗口）；各变体 Δacc 为配对比较。
- 学到的 resscale α：L0_a 0.6365 / L0_f 1.0800 / L1_a 0.7040 / L1_f 1.2683 / L2_a 0.8147 / L2_f 1.5120 / L3_a 0.9979 / L3_f 1.6462（越深残差放大）；**可等效折进 wo/down 输出行**（`x+α_a·(o·Wo) ≡ x+o·(α_a·Wo)`）→ 不增表达力（只改变优化动力学），折叠后与基线同构：0 行 RTL、0 新参数。
- **C 组全灭**：qknorm 显著负；softcap10/30 无净益；resscale 收益 ~0.08%（acc 无提升，部署需 ~20–50 行 RTL + 8 常数）→ 均不部署。

### 35.3 own-σ 审计：bpb 协议对 logit 标度敏感（`_audit_temp.py`、`audit_temp.json`、`arch_posthoc.py`）
- 事后变形（control 权重，不重训）：identity old bpb 2.48292（σ 1.3013）；tanh10+shift−2.33 → 2.43703（−0.046）；shift−5.0 → 2.35165（−0.131，σ→1.000）；zscore_token → 2.43422（−0.049）；cap10 无 shift → +0.0437 更差；shift δ=−5/−6 → −0.1313/−0.0834。→ **own-σ bpb 的收益可被"纯标度变形"制造（量级 5–8× 重训 softcap10 的 −0.021）**。
- 固定温度 t（绝对温度）对照：control old t=1.0 2.28161（own-σ 2.48292）、t=0.8 2.18718、t*=0.75 2.17842；softcap10 old t=1.0 2.27983（−0.0018）、t=0.8 2.18619（−0.0010）；new t=1.0 2.07270 vs 2.07338（−0.0007）、t=0.8 1.94672 vs 1.94626 → 固定温度下 softcap10 ≈ control → **softcap10 的 own-σ "收益"来自 σ_own 1.3013→1.2724 的协议效应**。
- **v33 vs v34 审计**（τ 网格 0.70–3.00；τ=1.0 即 own-σ）：全网格 v34 更好（Δold −0.0445~−0.0686、Δnew −0.0415~−0.0635）；最优 τ（old 1.70 / new 1.80 → 即最优 per-token logit std ≈1.74/1.85、`T* ≈ 0.54–0.58×σ_own`）：v33 2.39937/2.20622 vs v34 2.33200/2.14565（−0.0674/−0.0606）。→ **v34 的增益不是 σ 协议效应**（且 acc +2.47/+2.12 pt 为 argmax 口径）；今后 bpb 结论应补报固定/最优温度与 acc。

### 35.4 v35ema：q15clong + EMA 0.997 30k（12/22 22:44 起，进行中）
- 命令：`_run_abc_train.py --mode q15clong --tag v35ema --ema 0.997 --steps 30000`（`TESS_LAYERS=4 TESS_FFN=104 TESS_Q15=1 TESS_CALIB_LONG=1`；`--tag/--ema/--swa-last/--save-last` 为 12/22 夜新增）；ckpt `tools/tessera/bpe/trained_bpe_i8_v35ema.npz` + 影子 `trained_bpe_i8_v35ema_997.npz`；日志 `results/exp/abc_train_v35ema.log`。
- 22:56 步 4,000 @5.8 it/s；**结果待补**（见 35.5 / ledger 105）。

### 35.5 事故记录（12/22 晚，GPU/commit 资源）
- clong/q15clong 首轮 18:19 前后崩（CUDA OOM / CUBLAS_STATUS_EXECUTION_FAILED）；根因：GPU 争用 + 僵尸进程占 commit（WMI Terminate 清掉 34628/8760/48796/56796，commit free 5.21→12.72 GB）。
- 18:22 重启（clong r2 OOM、q15clong r2 跑）；18:31 clong r4 起；20:04 clong 完、20:22 q15clong 完。
- B 组 ema+wd 20:26:41 卡死（commit 耗尽；白跑 1100 步）；21:41 重起 ema、21:51 起 wd，均成功。
- 教训：训练前查 `FreeVirtualMemory`/残留 python；用 WMI `Terminate` 杀僵尸；Vivado build 与训练别同跑（build ~7 GB commit）。
"""

t = t.rstrip("\n") + "\n" + SEC34 + SEC35
t = t.rstrip("\n") + "\n"

LEDGER_ROWS = (
    "| 103 | v34：q15 重量化尾数 + 128-token 自然窗标定（30k 重训 + RTL/工具链 + 构建 + sim；**上板待板卡**）（12/22 15:00–21:28） | "
    "`rtl/gemm_row.sv`、`rtl/tess_pkg.svh`、`rtl/params.svh`、`mem/`、`tools/tessera/{quantize,export_mem,make_hexmem,gen_vectors,run_all}.py`、"
    "`_run_abc_train.py`、`_eval_abc.py`、`_audit_temp.py`、`_mk_v34_scripts.py`、`_fill_v34_tb_golden.py`、`_fill_v34_tb_axil.py`、`scripts/bd_v34.tcl`、`scripts/bd_v34_impl.tcl`、"
    "`results/bit_v34/`、`results/vectors/golden_v34_board.json`、`results/exp/v34_sim.log`、`_default_runall_v34.log`、`eval_abc_{clong,q15clong}.json`、`audit_temp.json` | "
    "clong 30k 负（2.65797/2.53350）；**q15clong 30k：old 2.58984 / new 2.46594（−0.0597/−0.0558 vs v33，CI 不重叠；acc +2.47/+2.12 pt）**；固定温度审计全网格胜；sim 10/10；构建 WNS +0.831@54.545 MHz、LUT 26,047；**上板待板卡（COM11 缺席）** | `docs/90` §34 | 12/22 22:58 | \n"
    "| 104 | 12/22 夜实验：B 组 EMA/SWA/WD（15k）+ C 组 qknorm/softcap/resscale（fp32 代理 15k）+ own-σ 审计 | "
    "`results/exp/abl_b_*.json`、`_run_b_train.py`、`abl_b_REPORT.md`、`arch_*.json`、`_probe_arch.py`、`arch_REPORT.md`、`_audit_temp.py`、`arch_posthoc.py`、`audit_temp.json` | "
    "B：**EMA 0.997 唯一明确赢**（old −0.0230 / new −0.0244 bpb，acc +0.40/+0.55 pt，CI 全显著；SWA 小赢；wd 不一致；ema0.999/last 差）；C：qknorm 负、softcap10/30 无净益、resscale ≈0 → 全灭；own-σ bpb 受 logit 标度影响（协议效应）；v34 审计全 τ 胜 | `docs/90` §35 | 12/22 22:58 | \n"
    "| 105 | kk | kk | kk | kk | kk |\n"
)
# 去掉占位行 105（等 EMA 结果再补）
LEDGER_ROWS = "\n".join(l for l in LEDGER_ROWS.split("\n") if "| 105 |" not in l) + "\n"

lines = t.split("\n")
idx = [i for i, s in enumerate(lines) if s.startswith("| — | **未执行/未做** |")]
assert len(idx) == 1, f"ledger 未执行行命中 {len(idx)}"
lines[idx[0]:idx[0]] = LEDGER_ROWS.rstrip("\n").split("\n")
t = "\n".join(lines)
# 更新未执行行尾
t = rep(t, "；**int4 大形状 fp32 代理扫描 + 定点税细项消融（q15 正、exp8/rope17 负）已完成（§33，int4 实训练证/q15 部署未做）** |",
        "；**int4 大形状 fp32 代理扫描 + 定点税细项消融（q15 正、exp8/rope17 负）已完成（§33，int4 实训练证/q15 部署未做）**；**q15+长标定已部署 v34（§34）；12/22 夜 B/C 消融 + own-σ 审计已完成（§35）；v35ema（EMA 0.997 30k）运行中；v34 上板待板卡接入** |",
        1, "ledger-unexec")
save("docs/90_experiment_report.md", t)
print("docs/90 OK", len(t.split("\n")), "lines")

# ============================================================ docs/20 §23
t = load("docs/20_verify.md").rstrip("\n") + "\n"
SEC20 = r"""
## 23. v34（q15 重量化 + 128-token 自然窗标定）仿真 + 构建（12/22 15:00–21:28；上板待板卡接入）
- 训练/评测：clong 30k 负（old 2.65797 / new 2.53350）；**q15clong 30k**：old **2.58984** [2.5717,2.6075] acc 20.546%、new **2.46594** [2.4604,2.4716] acc 23.526% → 对 v33（2.64957/2.52177）**−0.0597 / −0.0558 bpb、+2.47 / +2.12 pt**，CI 不重叠；固定温度审计亦胜（`docs/90` §34.3）。
- 工具链/默认：`TESS_Q15=1`（15-bit MUL）、`TESS_CALIB_LONG=1`（`calib_long_128.npy`）设成 `run_all.py` 默认；裸 `run_all.py` exit 0（`results/exp/_default_runall_v34.log`，11/11 PASS）；`trained.npz`/`trained_distill.npz` = q15clong ckpt。
- 仿真：`pwsh -File scripts/sim.ps1` → **ALL PASS**（10/10，`results/exp/v34_sim.log`）；golden `golden_v34_board.json`；tb_axil 117/117、tb_model 8 步 568,103 拍（不变）；tb_sample golden 换 v34。
- 构建（`scripts/bd_v34.tcl` 隔离工程 `tessera_ps_v34`，因 `prj/tessera_ps` 被 Vivado GUI 占用）：post-synth **+3.307**；impl **WNS +0.831 / WHS +0.053**（0 违例）；LUT 26,047（48.96%）、FF 10,164、BRAM 116.5、DSP 74；bit `results/bit_v34/tessera_ps_v34.bit`（SHA256 `73D31193…3035`，4,045,674 B）。
- 上板：⏳ 待板卡接入（12/22 21:30 起 COM11 缺席；`run_v34_board.ps1` 就绪）。
"""
save("docs/20_verify.md", t + SEC20)

# ============================================================ docs/30 §24
t = load("docs/30_build.md").rstrip("\n") + "\n"
SEC30 = r"""
## 24. v34（q15 重量化 + 长标定）构建与上板（12/22 15:00–21:28；上板待板卡）
- `scripts/bd_v34.tcl`（复制 `bd.tcl`，`proj_name tessera_ps_v34`；因 `prj/tessera_ps` 被 Vivado GUI 占用导致 `[Project 1-161]` 无法删 runs 目录）。
- 实际：20:39 synth；20:54 synth 完（post-synth WNS +3.307，dcp 落盘）；批处理卡 `wait_on_run` 至 21:17 手动重启 → `scripts/bd_v34_impl.tcl`（open_checkpoint → opt/place/route → write_bitstream → write_xsa）21:17:39 → 21:27:15 → 21:28:38。
- impl **WNS +0.831 / WHS +0.053**（0 违例）；LUT 26,047（48.96%）、FF 10,164（9.55%）、BRAM 116.5、DSP 74；bit `results/bit_v34/tessera_ps_v34.bit`（SHA256 `73D31193…`）；xsa 1,517,296 B（SHA256 `C5067143…`）。
- 上板（待板卡）：`_program_v34.tcl`（source `results\exp\ps7_init_v34.tcl`，从新 XSA 解出）→ `_v34_board_all.tcl` → `_v34_verify_board.py` → 重烧 → `run_e1e2_v34.ps1 -Port COM11` → `_merge_hw_measure_v34.py`；一键 `run_v34_board.ps1`。
"""
save("docs/30_build.md", t + SEC30)

# ============================================================ docs/66 §21
t = load("docs/66_int8.md").rstrip("\n") + "\n"
SEC66 = r"""
## 21. v34：q15 重量化（MUL 16-bit）与长标定（12/22；int8 语义微调）
- 重量化公式不变：`y_q[n] = sat8(rs(y32[n]·MUL[n], 7+SH[n]))`；q15 下 MUL 由 Q7（[64,127]）改为 **Q15**（[1,65535]，`SH` 绝对值 +8）：`MUL=round(127·2^(15+SH)/M)`，`SH=max(0,bitlen(M)−16)`；`shq=SH−8`，所以 `7+SH = 15+shq`。
- RTL：`gemm_row` 表 16-bit（`mulrom/mul_b`），`f_rshmul` 32×16→48 bit 积，右移 `7+shn_b`；`f_rsh` 保留给旧路径；Q7 表（8-bit）对 16-bit 通路向后兼容（零扩展、SH=shq）。
- 标定：`TESS_CALIB_LONG=1` 用自然文本 128-token 窗（`calib_long_128.npy`）作标定 → 以 `TESS_Q15=1` 部署；`TESS_Q15=0`/`TESS_CALIB_LONG=0` 回旧 Q7/5-token。
- 结果：q15clong 30k old 2.58984 / new 2.46594（−0.0597/−0.0558 vs v33）；固定温度审计亦胜；sim 10/10 ALL PASS；构建 WNS +0.831；上板待板卡。`docs/90` §34。
"""
save("docs/66_int8.md", t + SEC66)

# ============================================================ docs/70 §25
t = load("docs/70_architecture.md").rstrip("\n") + "\n"
SEC70 = r"""
## 25. v34：q15 重量化通路与长标定（12/22）
- 数据通路：`gemm_row` 行尾 `qb[j] = sat8(f_rshmul(acc[j], MUL16, 15+SH))` — 32-bit 累加 × 16-bit MUL = 48-bit 积（`f_rshmul`）；`mul_b/shn_b` 16-bit；`mulrom/mul_b` 7→16 bit；`shrom` 仍 8-bit。
- 表：`mul_*.mem` 16-bit（Q15，3,136 行），`sh_*.mem` = SH 绝对值（shq+8）；`mem/` 重导（w.mem/emb/gamma 同形；ROM 容量不变）。
- 拍数/流水不变（q15 不改状态机/流水）：prefill 158,568、decode 58,506 拍/词；WNS +0.831 @54.545 MHz（v33 为 +1.256）；LUT +1,308（16-bit 表/乘法器）。见 `docs/90` §34。
"""
save("docs/70_architecture.md", t + SEC70)

# ============================================================ docs/50 更新
t = load("docs/50_technique.md")
UPD = ("> **12/22 更新**：**v34 = q15 重量化尾数 + 128-token 自然窗标定（L4F104 30k 重训）**（`docs/90` §34）：old **2.58984** / new **2.46594** bpb"
       "（−0.0597/−0.0558 vs v33，CI 不重叠；acc +2.47/+2.12 pt）；固定温度审计全网格胜；拍数不变、WNS +0.831@54.545 MHz、LUT 26,047；sim 10/10；**上板待板卡**。"
       "12/22 夜：B 组 EMA 0.997 唯一明确赢（−0.023/−0.024 bpb）、SWA 小赢、wd 不一致；C 组 qknorm/softcap/resscale 全灭；own-σ bpb 协议对 logit 标度敏感（§35）。")
t = ins_before(t, "> **12/21 更新**：**v33 = v32 逻辑 + P3 提频", UPD, "docs50-update")
t = rep(t, "**P3 已做（v33：50→54.545 MHz，墙钟 −8.3%，WNS +1.256；已上板）**",
        "**P3 已做（v33：50→54.545 MHz，墙钟 −8.3%，WNS +1.256；已上板）**；**q15+长标定已做（v34：old −0.0597 / new −0.0558 bpb、acc +2.47/+2.12 pt、WNS +0.831、LUT 26,047；sim 10/10；上板待板卡）**",
        1, "docs50-advice")
save("docs/50_technique.md", t)
print("docs 20/30/66/70/50 OK")

print("PATCH_OK" + (" (DRY)" if DRY else ""))
