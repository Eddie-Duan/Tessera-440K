# -*- coding: utf-8 -*-
"""v27 docs patch part 2: README §0, docs/90 §22 + ledger, docs/20 §16, docs/30 §17, docs/50, docs/60, docs/66. (12/17 01:00)"""
from pathlib import Path
T = Path(__file__).resolve().parents[2]
def rd(p): return (T/p).read_text(encoding="utf-8")
def wr(p, s): (T/p).write_text(s, encoding="utf-8")

# ---------------- README ----------------
s = rd("README.md")
a = s.index("## 0. 当前状态")
b = s.index("## 1. 模型")
new0 = """## 0. 当前状态（2026-12-17，v27 = v26 + 精确 RMSNorm + 重训 BPE-int8：仿真+构建+**上板**全部通过；精度 old **17.113% / 2.6793 bpb**、new **20.143% / 2.5695 bpb**；板级 decode **456 tok/s**、prefill(12) **4.907 ms**、48-token e2e **109.7 ms**（ItWas））

| 项 | 状态 |
|---|---|
| **v27（12/17 00:45，精确 RMSNorm + 重训 BPE-int8）** | 数值语义：精确整数 RMSNorm（`rtl/norm_rms.sv`，256 项 T LUT；`docs/90` §21–§22）；重训 30k 步（best_step=27000，val8 3.8528/20.52%）；评测 old **17.113% / 2.6793 bpb**、new **20.143% / 2.5695 bpb**（v21 部署 14.347/2.8165、16.233/2.7364 → **−0.137 / −0.167 bpb**）；仿真 **10/10 ALL PASS**（tb_model 8 步总拍 **1,002,549**，v26 1,001,121 → +1,428 = +85 拍/token）；构建 post-synth WNS **+5.987**、impl **+2.381 / +0.058**；LUT 16,266、FF 6,286、BRAM 116.5/140、DSP 66。 |
| **板上逐 token 对拍** | ✅ **通过**（v27：`results/bit_v27/tessera_ps_v27.bit`，4,045,674 B，SHA256 `BBB5FF7C…27EFC9`；greedy 5/5 48/48 + 采样 T1/T2 + E1/E2，`results/hw_v27_all.log`、`hw_measure_v27.*`、`run_e1e2_v27.ps1`） |
| 默认 prompt `It was the best of times, it was`（12 BPE token） | 贪心 48 token = golden **48/48** |
| `zzzzzzzz` / `First:\\n\\n` / `ROMEO:` / `tessera!` | 贪心 48 token = golden **48/48**（`tessera!` 贪心首 token=EOS：JTAG 读满 48、串口固件早停） |
| **采样** | T=1 两次 48 token 逐位一致；T=1/T=2 前 8 = `[65,15,0,39,93,83,222,121]` / `[109,62,174,104,207,73,167,105]` = `tb_sample` RUN1/RUN3 |
| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb：tb_axil **118/118**、tb_gemm_row 144/144 cycles=1412、tb_gemm_simple 16/16 cycles=44、tb_kv 2048/2048、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等、tb_norm **84/84** cycles=387、tb_sample PASS、tb_softmax 16/16 200、tb_uart 5/5） |
| 时序/资源（v27） | 实现后 **WNS +2.381 ns / WHS +0.058 ns**（post-synth +5.987；TNS/THS 0，0 违例）；Slice LUT **16,266（30.58%）**、FF 6,286、BRAM **116.5/140**、DSP **66** |
| **v27 改了什么** | ① 数值语义：`norm_pow2` → `norm_rms`（精确整数 rsqrt；`tess_pkg` 加 `f_rms_T`/新 `f_norm8`、`norm_lut.svh` 256×22b）；`tools/tessera/norm_exact.py`（新）+ `ref_int.py`/`train.py` 同配方；② 重训 BPE-int8 30k（best_step=27000）；③ 修 `train.py` hard 软区 float32 取整陷阱（`2^30/S` 改整数 floor 除，`docs/90` §21.6）；④ tb_norm/tb_axil/tb_sample/tb_gemm_row 更新（tb_axil DBG slot48 改为 T）。 |
| **v26 历史（12/16 14:44，softmax_row 三遍流水）** | 已被 v27 取代；bit `results/bit_v26/tessera_ps_v26.bit`；`docs/90` §18 |
| **v25/v24/v23/v22/v21/v20 历史** | 见 `docs/90` §13–§17；bit 存档 `results/bit_v2x/`（v16–v23 当时误删，v23 可由 `106a9cc` 重建） |
| **已知限制（仍在）** | ① 吞吐：decode 109.6k 拍/token ≈ GEMM 76% + LM Head 15% + attn 6%；GEMM 已到 32-bit 权重口下限（98,432 拍）的 90%，下一台阶是 **C 64-bit 权重口**（decode ~70k，1.57×）与 **E7 合并**；② 规模 393,728 参数（int8 ROM 393,216 B 已到 3×32K 字上限，FFN>320 需重排 ROM/LUTRAM 外挂）；③ 精度：BPE-int8 只到"局部通顺的碎片"；结构消融已把主因定位到数值结构（精确 RMSNorm −0.11 bpb），容量（L3/F384）与温度已排除（`docs/90` §20–§21） |

**复现**：
1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb）
2. 出 bit：`vivado -mode batch -source scripts\\bd.tcl -tclargs bitstream` → `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps/tessera_ps.xsa`
3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v27.tcl` → `xsdb.bat results\\_v27_board_all.tcl` → `python results\\_v27_verify_board.py` → 重跑 `_program_v27.tcl` → `pwsh -File results\\exp\\run_e1e2_v27.ps1 -Port COM11`
4. 调试与账：`docs/90_experiment_report.md`（v27 见 §22、精度主因与精确 norm 见 §21、v26 见 §18、v25 见 §17、v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §16、`docs/30_build.md` §17
5. 回退 v26：v27 换了数值语义与权重，**不能只换 bit** → `git checkout 3073587 -- rtl/ tb/ tools/tessera/ results/vectors`，用 v21 权重（`tools/tessera/bpe/trained_bpe_i8.npz`，sha `A0BC6359…`）重跑 `python tools\\tessera\\run_all.py` 重建 `mem/`，再烧 `results/bit_v26/tessera_ps_v26.bit`。

"""
s = s[:a] + new0 + s[b:]
s = s.replace("| 归一化 | Pow2-RMSNorm（`k = max(0, bitlen(Σx²) − 7)`，无 sqrt，硬件友好） |",
              "| 归一化 | 精确整数 RMSNorm（v27 起：`T=⌊2^17·√128/√ss⌋` 256 项 LUT，`y=sat8((x·γ·T+2^16)>>17)`；v2–v26 为 Pow2 近似，历史） |", 1)
s = s.replace("│  │ gemm_row │ │ norm_pow2│ │ softmax_row│ │ rope │ │ silu/残差│          │",
              "│  │ gemm_row │ │ norm_rms │ │ softmax_row│ │ rope │ │ silu/残差│          │", 1)
s = s.replace("| `tb_norm` | Pow2-RMSNorm（3 token × 128 维） | `[PASS] 71/71` |",
              "| `tb_norm` | 归一化（v27 精确 RMSNorm，3 token × 128 维 + 13 个 T 边界） | `[PASS] 84/84` |", 1)
s = s.replace("rtl/                 tess_pkg.svh（公共整数函数）· gemm_row · norm_pow2 · softmax_row",
              "rtl/                 tess_pkg.svh（公共整数函数）· gemm_row · norm_rms · softmax_row", 1)
s = s.replace("2. **Pow2-RMSNorm 无 sqrt**：把 1/rms 近似成 2 的幂，误差约 1 LSB 量级，为的是让 Python 与 RTL 严格可对拍。",
              "2. **精确整数 RMSNorm（v27）**：`1/rms` 用 256 项 LUT + 移位做到相对误差 ≤0.24%，与 Python 参考逐位一致（旧 Pow2 近似只作历史；改它可拿回 −0.11 bpb，见 `docs/90` §21）。", 1)
wr("README.md", s)
print("README updated")

# ---------------- docs/90: §22 + ledger ----------------
p = "docs/90_experiment_report.md"
s = rd(p)
if "## 22. v27" not in s:
    s = s.rstrip() + """

## 22. v27：精确 RMSNorm 重训 + 部署（12/16 23:52–12/17 00:55；生产）

> 依据 §21 消融（`norm_exact` 单变体 hard 2.7096/2.6070 vs base 2.8167/2.7365 → −0.080/−0.092 bpb）→ 把精确 RMSNorm 做进训练/参考/RTL 全链并重训。

### 22.1 重训（30k 步，23:52–00:20）
- 命令：`python -u tools\\tessera\\bpe\\exp_bpe_i8.py --out tools\\tessera\\bpe\\trained_bpe_i8_v27.npz --meta results\\exp\\bpe_i8_v27_train.meta.json --steps 30000`（`results/exp/bpe_i8_v27_train.log`）
- best_step=**27000**：val8(best) loss **3.8528** acc **20.52%**；full-val loss **3.8451** acc **20.58%**；30,000 步 / **1660.3 s**（14.2 it/s）；sha256 `EDD0AFA2…B338CC7`。
- 训练侧：`train.py` TessNet.norm（hard: `NX.norm_exact_int`+STE；soft: 真实 RMSNorm）；`ref_int.py` `_norm` 同配方；`norm_exact.py` 新增。

### 22.2 评测（v27 vs v21 部署；`eval_bpe_i8.py`，seq128）
| 格 | v21 部署 | v27 | Δ |
|---|---|---|---|
| old_100k BPE | 14.347% / 2.8165 | **17.113% / 2.6793** | +2.77 pt / **−0.1372** |
| new_1M BPE | 16.233% / 2.7364 | **20.143% / 2.5695** | +3.91 pt / **−0.1669** |

byte 基线（v27 权重）old 40.995% / 3.7653、new 41.279% / 3.7203（与 v21 同口径基本不变）；`results/exp/bpe_i8_eval_v27b.json`。

### 22.3 部署口径对拍（00:26–00:29）
`run_all.py`（v27 权重）exit 0「全部通过」：参数量 393,728；BFP 1.076%；确定性 md5 `6fe6eb4b0c2f`；fp32 余弦 0.9990/0.9986、argmax 10/12；golden 8 步 argmax `[98,121,73,109,163,108,79,343]`；SH_ADD=1；新 SH 表（WQ_L0=11、WK_L0=11、WV_L0=11、WO_L0=13、GATE_L0=11、UP_L0=13、DOWN_L0=0、WQ_L1=13、WK_L1=12、WV_L1=12、WO_L1=12…）。Torch 对拍 FAIL 的根因与修见 §21.6。

### 22.4 仿真（00:29–00:31）
`results/exp/deploy_v27_sim.log` **10/10 ALL PASS**：tb_axil **118/118**（DBG slot48 改为 T）、tb_gemm_row 144/144 cycles=1412、tb_gemm_simple 16/16 cycles=44、tb_kv 2048/2048、tb_lcd_text 16/16、tb_model E2E PASS（`results/xsim_tb_model.log`：步数=8 logits=4096 **cycle=1,002,549**、权重读字节 3,150,848、MAC 6,762,368；v26 1,001,121 → +1,428 = +833 prefill(12) + 7×85 decode）、tb_norm **84/84 cycles=387**（含 13 个 T 边界）、tb_sample PASS（greedy `[61,98,121,73,109,163,108,79]`；T1 `[65,15,0,39,93,83,222,121]`；T2 `[109,62,174,104,207,73,167,105]`）、tb_softmax 16/16 200、tb_uart 5/5。拍数增量与 §21.4 的 +85 拍/token 预言一致。

### 22.5 构建（00:30:35–00:45:04，14.5 min；`results/bd_vivado_v27.log` exit 0）
- post-synth WNS **+5.987**；post-place 1.831；impl **WNS +2.381 / WHS +0.058**（TNS/THS 0、0 失败端点）。
- Slice LUT **16,266**（30.58%；logic 15,072 + mem 1,194）、F7 977、FF **6,286**、BRAM **116.5/140**（116 RAMB36 + 1 RAMB18）、DSP **66**（v26 42 → +24，精确 norm 的 16×18 乘法）。
- 产物：`results/bit_v27/tessera_ps_v27.bit`（4,045,674 B，SHA256 `BBB5FF7C9061F4319F66D95D60DB6644913E4729BFDD8BA30D8AB6D48D27EFC9`）、`tessera_ps_v27.xsa`（1,250,808 B，`4F29EDA4…80FE31`）；报告 `results/exp/int8_v27_synth/`；副本 `prj/tessera_ps/tessera_ps_v27.{bit,xsa}`。

### 22.6 上板（00:46–00:50）
`_program_v27.tcl` → `_v27_board_all.tcl` → `_v27_verify_board.py` **ALL OK**：greedy 5/5 48/48；T1 两次 48 token 逐位一致；T1/T2 前 8 = `tb_sample` RUN1/RUN3；T1/T2 ≠ greedy；token 全在 0..511。
拍数（`results/hw_v27_all.log`）：`tessera!`(5)+48 = **5,316,353**（v26 5,312,001，+4,352 = **+0.082%**）；`First:\\n\\n`/`ROMEO:`(6) = **5,330,821**；`zzzzzzzz`(8) = **5,376,941**；`It was…`(12) = **5,485,549**；采样 T1 5,437,799（×2 同）、T2 5,439,369。

### 22.7 E1/E2（COM11 安静固件；`results/hw_measure_v27.csv/.log`，10 prompt × 2 遍逐位一致，48 tok，无 EOS）
TTFT(ms)：NP1 **2.114**、NP2 2.235、NP3 2.358、NP6 2.748、NP8 3.358、NP11 4.515、NP12 **4.907**、NP21 8.583、NP32 **13.440**；TPOT **2.193–2.296 ms**；48-tok e2e 105.204 ms（456.2 tok/s, NP1）→ 121.367 ms（395.4 tok/s, NP32）。
对比 v26：TTFT(12) 4.890→4.907（+0.35%）、TTFT(32) 13.397→13.440（+0.32%）、TPOT(NP1) 2.191→2.193（+0.09%）、e2e(NP1) 105.122→105.203 ms、e2e(NP32) 114.68→121.37（注：v26 NP32 121.244 ms / 395.8）。代价与预言一致：**+85 拍/token ≈ +0.08%**。

### 22.8 结论
精确 RMSNorm 把 int8 BPE 模型 bpb 压下 **−0.137 / −0.167**（acc +2.8/+3.9 pt），代价只有 **+0.08% 拍数**、+24 DSP（66/220）、LUT −544、BRAM 不变；v27 = 生产（README §0）；`hw_measure.csv` 86 行（v27 +21）。
"""
    s = s.replace("| — | **未执行/未做** | ① S0-30k 对照",
                  "| 71 | v27 重训（12/16 23:52–12/17 00:20） | `exp_bpe_i8.py --steps 30000`（训练侧精确 RMSNorm） | best_step=27000，val8 3.8528/20.52%，full-val 3.8451/20.58%，1660.3 s，sha `EDD0AFA2…`；`tools/tessera/bpe/trained_bpe_i8_v27.npz` | 完成 | `results/exp/bpe_i8_v27_train.log`、`bpe_i8_v27_train.meta.json` |\n"
                  "| 72 | v27 评测（12/17 00:21） | `eval_bpe_i8.py --bpe-ckpt trained_bpe_i8_v27.npz --out bpe_i8_eval_v27.json` | old 17.113%/2.6793、new 20.143%/2.5695（较 v21 部署 −0.1372/−0.1669 bpb） | 完成 | `results/exp/bpe_i8_eval_v27.json`、§22.2 |\n"
                  "| 73 | 部署口径对拍 FAIL → Torch float32 softmax 修（00:20–00:29） | `_diag_torch_vs_ref.py`/`_diag_softmax.py`；修 `train.py:273-279` 为整数 floor 除 | 首分歧 L0.attn 11/1536（max 1）；根因 float32 `2^30/S` 得 6100806（应 6100805）；修后 `check_i8_torch` PASS（max|diff|=0）、`run_all` exit 0 | 完成 | `results/exp/_diag_softmax.py`、§21.6 |\n"
                  "| 74 | v27 仿真 + 构建（00:29–00:45） | 改 tb golden → `run_all` → `sim.ps1` → `bd.tcl` | sim 10/10 ALL PASS（tb_model 1,002,549 拍，+1,428）；构建 exit 0；post-synth WNS **+5.987**、impl **+2.381/+0.058**；LUT 16,266、FF 6,286、BRAM 116.5/140、DSP 66；bit `BBB5FF7C…27EFC9` | 完成 | `results/bd_vivado_v27.log`、`results/bit_v27/`、§22.4–22.5 |\n"
                  "| 75 | v27 上板 + E1/E2（00:46–00:55） | `_program_v27.tcl` → `_v27_board_all.tcl` → `_v27_verify_board.py` → `run_e1e2_v27.ps1` | 5/5 贪心 48/48、T1/T2=tb RUN1/RUN3；拍数 +0.08%（5,316,353）；TTFT(12) 4.907、TTFT(32) 13.440、TPOT 2.193–2.296；e2e 456.2→395.4 tok/s | ✅ 生产 | `results/hw_v27_all.log`、`hw_measure_v27.*`、§22.6–22.7 |\n"
                  "| — | **未执行/未做** | ① S0-30k 对照", 1)
    s = s.replace("| — | **未执行/未做** | ① S0-30k 对照（大概率复现 v16）",
                  "| — | **未执行/未做** | ① S0-30k 对照（大概率复现 v16）；★ 精确 RMSNorm 已做（v27，§21/§22）", 1)
    wr(p, s)
    print("docs/90 §22 + ledger rows 71-75")

# ---------------- docs/20 §16 + tb_norm row ----------------
p = "docs/20_verify.md"
s = rd(p)
if "## 16. v27" not in s:
    s = s.rstrip() + """

## 16. v27（精确 RMSNorm + 重训 BPE-int8）构建 + 上板验收（12/17 00:29–00:55；生产）

- 仿真（`results/exp/deploy_v27_sim.log`）：**10/10 ALL PASS**；tb_model E2E 8 步 × 512 logits 逐值相等，总拍 **1,002,549**（v26 1,001,121 → +1,428 = +833 prefill(12) + 7×85 decode）；tb_norm **84/84** cycles=387（含 13 个 T 边界）；tb_axil **118/118**（DBG slot48 改为 `{10'd0,T[21:0]}`）；tb_sample golden `[61,98,121,73,109,163,108,79]`。
- 构建（`results/bd_vivado_v27.log`，00:30:35–00:45:04，exit 0）：post-synth WNS **+5.987**；impl **WNS +2.381 / WHS +0.058**（TNS/THS 0、0 失败端点）；LUT **16,266（30.58%；logic 15,072 + mem 1,194）**、F7 977、FF **6,286**、BRAM **116.5/140**（116 RAMB36 + 1 RAMB18）、DSP **66**。
- 产物：`results/bit_v27/tessera_ps_v27.bit`（4,045,674 B，SHA256 `BBB5FF7C9061F4319F66D95D60DB6644913E4729BFDD8BA30D8AB6D48D27EFC9`）、`tessera_ps_v27.xsa`（1,250,808 B，`4F29EDA4…80FE31`）；报告 `results/exp/int8_v27_synth/`。
- **上板 ✅**（12/17 00:46–00:50）：`_program_v27.tcl` → `_v27_board_all.tcl` → `_v27_verify_board.py` **ALL OK**（5/5 贪心 48/48；T1 两次逐位一致；T1/T2 = `tb_sample` RUN1/RUN3；T1/T2 ≠ greedy；tokens 0..511）。
- 拍数：`tessera!`(5)+48 = **5,316,353**（v26 5,312,001，**+0.082%**）、`First:\\n\\n`/`ROMEO:`(6) = 5,330,821、`zzzzzzzz`(8) = 5,376,941、`ItWas`(12) = 5,485,549；采样 T1 5,437,799（×2 同）、T2 5,439,369。
- E1/E2（COM11 安静固件，`results/hw_measure_v27.{csv,log}`）：TTFT(12) **4.907 ms**、TTFT(32) **13.440 ms**、TPOT **2.193–2.296 ms**、e2e 456.2 tok/s（NP1）→ 395.4 tok/s（NP32）；相对 v26 prefill +0.3%、decode +0.09%（与 +85 拍/token 一致）。
- 精度：old **17.113% / 2.6793 bpb**、new **20.143% / 2.5695 bpb**（v21 部署 14.347/2.8165、16.233/2.7364 → −0.137/−0.167 bpb）；详见 `docs/90` §21–§22。
- **v26 起 debug slot 48/49 语义**：48 = `{10'd0,T[21:0]}`、49 = `ss[20:0]`（旧为 `ksh`）。
"""
    s = s.replace("| `tb_norm` | 3 token × 128 维 Pow2-RMSNorm（含 γ 与 bitlen） | `[PASS] 71/71`，336 拍 |",
                  "| `tb_norm` | 归一化（v27 精确 RMSNorm：3 token × 128 维 + 13 个 T 边界；旧 Pow2 71/71 已废） | `[PASS] 84/84`，387 拍 |", 1)
    wr(p, s)
    print("docs/20 §16 + row updated")

# ---------------- docs/30 §17 ----------------
p = "docs/30_build.md"
s = rd(p)
if "## 17. v27" not in s:
    s = s.rstrip() + """

## 17. v27（精确 RMSNorm + 重训 BPE-int8）构建与上板（12/17 00:29–00:55）

- 前置：`run_all.py`（v27 权重）exit 0 → `mem/`、`mem/hex/`、`rtl/params.svh`、`results/vectors/*` 为 v27；`pwsh -File scripts\\sim.ps1` 10/10 ALL PASS。
- 出 bit：`vivado -mode batch -source scripts\\bd.tcl -log results\\bd_vivado_v27.log -journal results\\bd_vivado_v27.jou -tclargs bitstream` → 14.5 min、exit 0；`$readmem` 硬检查通过（w.mem 393,216 行、gamma 512、detok 等）。
- 归档：`results/bit_v27/tessera_ps_v27.bit`（`BBB5FF7C…27EFC9`）、`results/bit_v27/tessera_ps_v27.xsa`（`4F29EDA4…80FE31`）、`results/exp/int8_v27_synth/{timing_impl.rpt,utilization_impl.rpt,utilization_synth.rpt}`；`prj/tessera_ps/tessera_ps_v27.{bit,xsa}` 副本。
- 烧录：`xsdb.bat results\\_program_v27.tcl`（`fpga -file results\\bit_v27\\tessera_ps_v27.bit` + 下 `prj/vitis_gui/tess_app/Debug/tess_app.elf`，BOOT MODE=JTAG）。
- JTAG 复核：`xsdb.bat results\\_v27_board_all.tcl` → `python results\\_v27_verify_board.py`（期望 5/5 贪心 48/48 + 采样 T1/T2 = tb RUN1/RUN3；`results/exp/_v27_tb_runs.json` 提供 tb 值）。
- 串口 E1/E2（COM11）：先 `_program_v27.tcl`（board_all 结尾 ARM 停）再 `pwsh -File results\\exp\\run_e1e2_v27.ps1 -Port COM11` → `results/hw_measure_v27.{csv,log}` → `python results\\exp\\_merge_hw_measure_v27.py` 并入 `hw_measure.csv`。
- 现状（12/17 00:55）：**上板完成**（5/5 48/48；拍数 +0.08%；E1/E2 已并入 hw_measure.csv）；生产 = v27。
- 回退 v26 见 README §0「复现」第 5 条（`git checkout 3073587 -- rtl/ tb/ tools/tessera/ results/vectors` + v21 权重重跑 run_all + 烧 `results/bit_v26/tessera_ps_v26.bit`）。
"""
    wr(p, s)
    print("docs/30 §17 appended")

# ---------------- docs/50, 60, 66 small notes ----------------
p = "docs/50_technique.md"
s = rd(p)
s = s.replace("### 2.4 Pow2-RMSNorm（无平方根）", "### 2.4 Pow2-RMSNorm（无平方根；v27 起改为精确整数 rsqrt，见 `docs/90` §21）", 1)
s = s.replace("## 9. 下一轮候选（v27+，设计 + 实测预估，尚未实施；v26 已实施 A）",
              "## 9. 下一轮候选（v27+，设计 + 实测预估）\n\n> **12/17 更新**：**C 未做**；但**精度方向已改道并落地 v27**（结构消融 → 精确 RMSNorm，`docs/90` §21–§22：−0.137/−0.167 bpb、+0.08% 拍数）。", 1)
s = s.replace("4. **时序余量**：v26 实现后 **WNS +2.719 ns / WHS +0.052 ns**（post-synth +6.185 ns；见 docs/20_verify.md §15 与 `results/bd_vivado_v26.log`；v25 为 +1.822 / +5.057",
              "4. **时序余量**：v27 实现后 **WNS +2.381 ns / WHS +0.058 ns**（post-synth +5.987 ns；见 docs/20_verify.md §16 与 `results/bd_vivado_v27.log`；v26 为 +2.719 / +0.052", 1)
wr(p, s)

p = "docs/60_train.md"
s = rd(p)
s = s.replace("## 7.2 Pow2-RMSNorm 指数取半（已实施）",
              "## 7.2 Pow2-RMSNorm 指数取半（已实施；v2–v26 历史；v27 起改为精确 RMSNorm，见 `docs/90` §21）", 1)
wr(p, s)

p = "docs/66_int8.md"
s = rd(p)
s = s.replace("- 重训后权重 = `tools/tessera/bpe/trained_bpe_i8_v27.npz`",
              "- 构建实测（v27，12/17 00:45）：post-synth WNS +5.987、impl +2.381/+0.058；LUT 16,266、FF 6,286、BRAM 116.5/140、DSP 66（+24）。\n- 重训后权重 = `tools/tessera/bpe/trained_bpe_i8_v27.npz`", 1)
wr(p, s)
print("docs/50/60/66 notes")
