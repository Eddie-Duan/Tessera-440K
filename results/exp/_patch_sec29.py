# -*- coding: utf-8 -*-
"""v30（L4F104 深窄形）文档回填：docs/90 §29 + 台账行 95/96 + 未执行行 + README + docs/20 §19 + docs/30 §20 + docs/50 + docs/66 §17 + docs/70 §21。"""
import io, sys, os
ROOT = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"
def rd(p):
    with io.open(os.path.join(ROOT, p), "r", encoding="utf-8") as f: return f.read()
def wr(p, s):
    with io.open(os.path.join(ROOT, p), "w", encoding="utf-8", newline="\n") as f: f.write(s)
def rep(s, old, new, tag=""):
    n = s.count(old)
    assert n == 1, "MISS[%s] n=%d: %r" % (tag, n, old[:80])
    return s.replace(old, new)

# ============ docs/90 ============
p = "docs/90_experiment_report.md"
s = rd(p)
sec29 = r'''

## 29. v30：L4F104 深窄形部署（12/18 22:16–23:52；形状改动：层循环 + 4 层 KV + 新权重布局）

### 29.1 授权与目标
- 12/18 22:16 用户（m13215）：「好的，你来做吧」→ 执行 §27.4h 预注册的 **P1**：**L4F104 int8 重训 + RTL 层循环 + 部署全链路**；目标是把 §27.4c2 的 fp32 代理正收益（old −0.024 / new −0.036 bpb，3/3 种子同向）在 int8 全链路兑现。
- 规格 `results/exp/_p1_spec.md`（形状/容量账/BRAM 预算/RTL 改动/任务拆分）。分工：T0=lead（训练/评测/导出/仿真门/构建/上板/文档）；T1=tools（形状参数化，task-14）；T2=rtl-l4（RTL 泛化 + 仿真，task-15）；日志 `results/exp/_p1_tools_log.md`、`_p1_rtl_log.md`。

### 29.2 形状与容量账（L4F104）
| 项 | L2F320（v27–v29 生产） | **L4F104（v30）** |
|---|---|---|
| 层数 / FFN | 2 / 320 | **4 / 104** |
| 权重参数 | 393,216 B（emb 65,536 + 2×163,840） | **389,120 B**（emb 65,536 + 4×80,896） |
| γ | 512 B（2 层 × 2 × 128） | **1,024 B**（4 × 2 × 128） |
| 参数总量 | 393,728 B | **390,144 B** |
| ROM 容量/布局 | 6×16,384×32 = 393,216 B | 同容量；`w.mem` 尾补 **4,096 B 零**；每层步长 **80,896 B / 10,112 字** |
| per-channel 表行 | 2,688 | **3,136**（每层 656：wq@0/wk@128/wv@160/wo@192/gate@320/up@424/down@528；LM@2,624） |
| gram | 64×64 | **128×64**（8 行 γ × 16 字） |
| KV / amem | KVK+KVV 各 512 字；amem 7,680 字 | **每层 512 字**（`KVL15=TMAX*4`）→ KVK 1,024..3,071、KVV 3,072..5,119、P 5,120..7,167、H 7,168..7,583、G 7,584..7,999（**amem 8,000 字**） |
| 权重偏移 | A_L0_WQ=65,536、A_L1_WQ=131,200 | **A_L0_WQ=65,536、A_L1_WQ=146,432、A_L2_WQ=227,328、A_L3_WQ=308,224、A_L3_DOWN=375,808**（层内相对字偏移：wq 0/wk 2,048/wv 2,560/wo 3,072/gate 5,120/up 6,784/down 8,448） |
| BRAM | 116.5/140 | **116.5/140**（实测同 v29：KV/amem 增长被原分配吸收） |

### 29.3 工具链形状参数化（task-14）
- `ref_int.py`：`TESS_LAYERS`/`TESS_FFN`（默认 2/320；只允许 `(2,320)` 与 `(4,104)`，其他 `ValueError`）+ `configure_shape()`；LAYOUT 37 张量（29 权重 + 8 γ）、SH 36 键 + 别名；`WMEM_CAPACITY_BYTES=393,216`；L4 键值：WEIGHT_PARAMS=389,120、GAMMA_PARAMS=1,024、TOTAL_PARAMS=390,144、WMEM_PAD_BYTES=4,096、LAYER_STRIDE_BYTES=80,896、LAYER_STRIDE_WORDS=10,112、T_LM=2,624、T_TOTAL=3,136、T_L0_GATE=320、T_L1_WQ=656。
- `quantize / export_mem / make_hexmem / run_all / train / train_distill / exp_bpe_i8` 全按 `R.*` / `range(R.L)` 动态化；L4 输出 128 个 localparam + 36 `SH_*`；`w.mem` = 389,120 数据 + 4,096 零；`gram.mem` 128 行；`mul_*/sh_*` 3,136 行；`params.json` 增 `layers/ffn/total_params/wmem_*/layer_stride_*/layout_version="p1"` 字段。
- 验证（`_p1_tools_log.md`）：**默认 (2,320) 逐字节回归**——12 文件 sha256 全同（`rtl/params.svh 2C6B47A9…FE10B`、`mem/w.mem 36483128…3C1C`、`gram 26E52C10…B41A`、`mul 1895AC54…24F3`、`sh A73FC1E9…F079`、`gamma 91C2D101…C76A` 等），`run_all.py` exit 0 / **11/11 PASS**；L4 虚拟 ckpt 冒烟 **10/11**（唯一 FAIL = 随机权重 fp32 余弦，预期；**Torch int8 对拍 10,240 logits 逐位一致**）；训练入口 20 步 OK（meta `layers=4, ffn=104, total_params=390144`）；`TESS_LAYERS=4 TESS_FFN=320` 被 `ValueError` 拒。备份 `results/exp/_p1_tools_bak_tools/`、`_p1_tools_l4_dummy.npz`。

### 29.4 RTL 泛化（task-15，rtl-l4）
- `tess_pkg.svh`：默认 L4F104（`NLAYER=4`、`FFN=104`、`GRAM_W=128`、`WROM_BYTES=393,216`、`WBYTES=394,240`、`WW32=98,304`）；`TESS_L2F320` 宏保留 L2F320 回归构建。
- `sched.sv`：`layer` 2-bit（`LAST_LAYER=NLAYER−1`）；KV 按层 `kkb_l=KKB+layer*KVL15`、`kvb_l=KVB+layer*KVL15`（`KVL15=TMAX*4=512` 字）；`Q_R2` 在 `layer<LAST_LAYER` 回 `Q_CP1`（循环 4 层）；`Q_LN` 用末层 γ（`BG_LAST2`）；`gaddr` 7-bit；trow 表按层；amem 区域（KB=1,024、KVB=KKB+NLAYER*TMAX*4、PB、HB、GB）按 NLAYER 推导。
- `gemm_row.sv`：`TROWS = 512 + NLAYER*(448 + 2*FFN)`（L4F104 **3,136**；L2F320 2,688 不变）、`KMAXW=64`、`mulrom/shrom [0:TROWS−1]`。
- `tess_top.sv`：`gram[0:127]`、`AW` 推导（8,000）。
- 仿真：L4 版 `results/exp/_p1_rtl_sim_l4` 全绿（tb_gemm_row 456/456 cycles=1403（FFN104 段）、tb_gemm_simple 16/16 28、tb_kv 4096/4096、tb_norm 84/84 387、tb_softmax 16/16 200）；L2F320 回归 `_p1_rtl_sim_l2` 全绿（含 tb_model compare_e2e PASS；需 `-d TESS_L2F320` + 清 `xsim.dir\work`；`scripts/sim.ps1` 默认 L4F104）。
- rtl-l4 期间的 `rtl/params.svh` 为临时占位（后由 29.7 导出覆盖）；`results/exp/_p1_rtl_log.md` 有全量改动清单。

### 29.5 训练（L4F104 int8，30k 步，同 v27 配方）
- 命令：`TESS_LAYERS=4 TESS_FFN=104 python -X utf8 tools\tessera\bpe\exp_bpe_i8.py --steps 30000 --alpha 0.5 --T 1.0 --out tools\tessera\bpe\trained_bpe_i8_l4f104.npz --meta results\exp\bpe_i8_l4f104_train.meta.json`；22:33:26–23:19:52，wall **2,785 s ≈ 46.4 min**，10.5 it/s；日志 `results/exp/bpe_i8_l4f104_train.log`。
- 结果：**best_step 28,500**；val8(best) **3.8041 / 22.41%**；full-val **3.799 / 22.26%**；sha256 `7a322713…80c67bd`。对照 v27（3.8451/20.58%、val8 3.8528）→ val loss **−0.046**、acc **+1.68 pt**。
- 中段：@13,000 最好 3.9464/19.57%（v27 同时刻 3.9529/19.40%）；中途快照（~9.5k）评测 old 2.73007/15.835、new 2.61855/19.138（`eval_l4f104_preview.json`）。

### 29.6 评测（`eval_bpe_i8 --bpe-ckpt trained_bpe_i8_l4f104.npz`，CI 2000 次 bootstrap）
| 指标 | v27（原生产） | **v30 L4F104** | Δ |
|---|---|---|---|
| old acc | 17.101% [16.73,17.48] | **18.078%** [17.68,18.46] | **+0.98 pt** |
| old bpb | 2.67926 [2.6606,2.6985] | **2.64957** [2.6307,2.6676] | **−0.02969** |
| new acc | 20.143% [20.01,20.28] | **21.403%** [21.27,21.54] | **+1.26 pt** |
| new bpb | 2.56951 [2.5639,2.5752] | **2.52177** [2.5162,2.5273] | **−0.04774** |
- **CI 均不重叠**；与 §27.4c2 fp32 代理预测（−0.024/−0.036）方向一致、幅度更大（int8 全链路兑现）。
- bpe seq 细分（old/new）：128 2.64957/2.52177；64 2.65179/2.51900；56 2.65096/2.51972；28 2.66334/2.52786（`eval_l4f104.json`；sigma 38,106.7 / 37,951.1）。
- 判定：**正收益成立 → 部署（P1）**。

### 29.7 导出与 Python 自检（`results/exp/deploy_v30_run_all.log`，8.30 s，exit 0，**11/11 PASS**）
- 命令：`$env:TESS_LAYERS=4; $env:TESS_FFN=104; $env:TESS_WEIGHTS="tools\tessera\bpe\trained_bpe_i8_l4f104.npz"; python -X utf8 tools\tessera\run_all.py`。
- 产物：`mem/w.mem` 393,216 B（389,120 数据 + 4,096 零填充）、`mem/gamma.mem` 1,024 B、37 个张量 `.mem`、`mul_*/sh_*` 3,136 行、`gram.mem` 128 行、`hex/w0..w5` 各 16,384 行、`params.json`（`layers=4, ffn=104, total_params=390144, layout_version="p1"`）、`rtl/params.svh`（L4F104 导出值、36 SH 键）、`results/vectors/golden.json`（8 步 argmax `[98,121,73,486,79,120,237,106]`）、`golden_board_prompts.json`。
- 自检要点：参数量 **390,144** ✓；BFP 往返 1.076% ✓；确定性（md5 `0614cacf6d52`）✓；**fp32 余弦 0.9977 / 0.9981**（阈值 0.98；逐位 min 0.9977、argmax 11/12）✓；prefill/decode 等价 ✓；int32 上界 1,155,570 ✓；mem 回读一致 ✓；int8 数据契约（w.mem 393,216 / γ 1,024 / AN 98,304 / 6×16,384）✓；golden 重算 ✓；BPE 9-bit ✓；**Torch int8 对拍 10,240 logits 逐位一致（max|diff|=0）** ✓；board 三 prompt 48-token ✓。
- 备注：本版 `SH_ADD=2`（残差 rms 56.4、饱和 0.7%、末位余弦 0.9977）；对比 SH_ADD=0（rms 87.1、饱和 24.6%、余弦 0.9354）。

### 29.8 仿真（`results/exp/v30_sim.log`，**10/10 ALL PASS**）
- tb_axil **114/114**（CYCLES=168,547）；tb_gemm_row **840/840 cycles=1715**；tb_gemm_simple **16/16 cycles=28**；tb_kv **4096/4096**（4 层 KV）；tb_lcd_text 16/16；tb_model E2E **PASS**（8 步 × 512 logits 逐值相等；cycle=**656,455**、wbytes=3,122,176、MAC=6,694,272）；tb_norm 84/84 cycles=387；tb_sample **PASS**（greedy==golden；greedy cycles=575,919、sample cycles=585,939）；tb_softmax 16/16 200；tb_uart 5/5。
- 拍数：prefill(12) **210,664**（v29 161,396，**+30.5%**）；decode 每步 62,684 → 64,700（均值 **~63,685 拍/词**；v29 58,449，**+9.0%**）；8 步总拍 **656,455**（v29 523,789，**+25.3%**）。原因：层数 2→4 使逐层固定开销（attn/softmax/norm/swiglu 等）翻倍；权重字节 389,120 vs 393,216 基本相同 → GEMM 不变慢。换来的正是 29.6 的精度收益。
- golden：`tessera!` first8 [0,31,2,66,61,220,98,39]；`First:\n\n` [39,117,61,345,121,73,486,79]；`ROMEO:` [2,39,93,162,165,66,61,220]；`ItWas` [98,121,73,486,79,120,237,106]；`zzzzzzzz` [90,107,79,120,237,66,109,2]。tb_axil 采样 golden：T1 `[90,68,187,92,121,68,178,94]`、T2 `[113,2,200,66,359,180,108,143]`（`_fill_v30_tb_golden.py` 填入；`GOLD_READY=1`）。

### 29.9 构建（`results/bd_vivado_v30.log`，23:28–23:44:56，~17 min，exit 0）
- post-synth WNS **+6.339 ns**；impl **WNS +2.464 ns / WHS +0.024 ns**（TNS/THS 0、0 违例、33,349 端点）。
- 资源：LUT **21,038**（39.55%）、FF **7,006**（6.58%）、BRAM **116.5/140**（83.21%，与 v29 相同）、DSP **74**（33.64%）。
- 产物：`results/bit_v30/tessera_ps_v30.bit`（4,045,674 B，SHA256 `ADC2D2608E4A07CF646994093407F68E022B8D73EDEF0C39A4CFF19D8453CA2B`）、`tessera_ps_v30.xsa`（1,399,741 B）；副本 `prj/tessera_ps/tessera_ps_v30.{bit,xsa}`。

### 29.10 上板（12/18 23:46–23:48，COM11 + JTAG；BOOT MODE=JTAG）
- `_program_v30.tcl`：HALTED EARLY / PS7 INIT OK / BIT OK / ELF OK / RUN（安静固件 `TESS_TOK_LOG=0`）。
- `_v30_board_all.tcl` → `results/hw_v30_all.log` → `_v30_verify_board.py`（`results/exp/hw_v30_verify.log`）：**5/5 贪心 48/48**、T1 两次逐位一致、T1==tb RUN1、T2==tb RUN3、T1/T2≠greedy、tokens 0..511 → 全部通过。
- 板上 `[5] cycles`：tessera 3,293,513（v29 2,929,305，+12.4%）；FirstNL/ROMEO 3,319,595（2,943,711，+12.8%）；zzzzzzzz 3,382,319（2,981,003，+13.5%）；**ItWas（NP=12）3,515,975**（3,064,531，**+451,444 = +14.7%**）。
- E1/E2（`run_e1e2_v30.ps1 -Port COM11`，20 次全确定；`results/hw_measure_v30.{csv,log}` → `hw_measure.csv` +21 行，总 149 行；E0 行 note 已改 v30 文案）：TTFT **1.175/1.175/1.359/1.549/2.158/2.787/4.213/3.847/7.805/12.924 ms**（NP 1/1/2/3/6/8/12/11/21/32）；TPOT **1.333–1.539 ms**；e2e(ItWas,48 tok) **70.321 ms（682.5 tok/s）**、NP32 85.275 ms（562.8）、NP1 63.849 ms（751.7）。对比 v29：TTFT NP1 +4.9%、NP12 3.228→4.213 ms（+30.5%）、NP32 9.254→12.924 ms（+39.7%）；TPOT 1.198→1.333（NP1，+11.3%）、1.301→1.539（NP32，+18.3%）；e2e(ItWas) 61.292→70.321 ms（+14.7%）、NP32 70.439→85.275（+21.1%）、NP1 57.467→63.849（+11.1%）。

### 29.11 结论与权衡
- **v30 = L4F104 部署**：old **−0.030 bpb / +0.98 pt**、new **−0.048 bpb / +1.26 pt**（CI 均不重叠）——本项目**首次由结构改动带来、并在 int8 全链路（重训→导出→仿真→构建→上板）兑现的精度正收益**（此前 QAT/int4/定点税/容量方向均为负或落在种子噪声内，§20–§27）。
- 代价（吞吐）：prefill(12) 161,396→210,664（+30.5%）、decode 58,449→~63,685 拍/词（+9.0%）；实测 TTFT(12) 3.228→4.213 ms、TPOT 1.235→1.406 ms（NP12）、e2e(ItWas,48) 61.29→70.32 ms（783→682 tok/s）。原因：层数翻倍使每层固定开销 ×2（权重流基本不变）。
- 生产切到 **v30**：bit `results/bit_v30/tessera_ps_v30.bit` + 权重 `tools/tessera/bpe/trained_bpe_i8_l4f104.npz` + `mem/`（L4F104）+ `rtl/params.svh`（L4F104）。回退到 v29：`git checkout 4c9b4b5 -- rtl/ tb/ mem/ tools/ results/vectors/` 并重建（L2F320 mem 备份在 `results/exp/_p1_tools_bak/`、`_p1_tools_bak_tools/`）；v29 bit 存档 `results/bit_v29/`。
- 下一步候选：① **L3F176**（fp32 代理 −0.018/−0.027、3/3 同向；L=3，吞吐介于 v29/v30；ROM 391,936 B 装得下；估 3–4 h）；② v30 上做 attn/SwiGLU 流水或预取（prefill +30.5% 的大头）；③ 更大模型/teacher（需改 ROM 容量或外挂）。
'''
assert s.rstrip().endswith("- 剩余 prefill 大头：attn 41,008（25.4%）、GATE/UP/DOWN 55k（34%）、swiglu 20k（12.5%）。"), "tail mismatch"
s = s.rstrip() + "\n" + sec29 + "\n"

# 台账：插入行 95/96 + 更新未执行行
row95 = "| 95 | v30：L4F104 深窄形部署（12/18 22:16–23:52） | `results/exp/_p1_spec.md`、`_p1_tools_log.md`、`_p1_rtl_log.md`；`_run_l4_train.py`、`_eval_l4.py`、`_fill_v30_tb_golden.py`、`_mk_v30_scripts.py`、`_program_v30.tcl`、`_v30_board_all.tcl`、`_v30_verify_board.py`、`run_e1e2_v30.ps1`、`_merge_hw_measure_v30.py`；`deploy_v30_run_all.log`、`v30_sim.log`、`bd_vivado_v30.log`、`hw_v30_all.log`、`hw_measure_v30.{csv,log}` | 形状 4 层/FFN=104（390,144 B；w.mem 389,120+4,096 零；表 3,136 行；gram 128 行；KV 4 层/amem 8,000 字）；30k 训练 best 3.8041/22.41%；**CI：old 2.64957 [2.6307,2.6676] / 18.078%、new 2.52177 [2.5162,2.5273] / 21.403% → 对 v27 −0.02969/−0.04774 bpb、+0.98/+1.26 pt（不重叠）**；仿真 10/10（tb_model 8 步 656,455；prefill(12) 210,664；decode ~63,685）；构建 post-synth 6.339 / impl **+2.464/+0.024**、LUT 21,038、FF 7,006、BRAM 116.5/140、DSP 74；**上板 5/5 贪心 48/48**、T1/T2=tb；E1/E2 TTFT 1.175–12.924 ms、TPOT 1.333–1.539 ms、e2e ItWas 70.32 ms（682.5 tok/s）；bit SHA `ADC2D260…CA2B` | **正收益成立 → 生产切 v30**（`results/bit_v30/tessera_ps_v30.bit`）；吞吐代价 prefill +30.5% / decode +9.0%（层数×2） | `docs/90` §29、`docs/20` §19、`docs/30` §20、`docs/66` §17、`docs/70` §21、`docs/50` |\n"
row96 = "| 96 | 工具链/RTL 形状参数化（task-14/15，12/18 22:23–23:38） | `tools/tessera/` 8 文件（ref_int/quantize/export_mem/make_hexmem/run_all/train/train_distill/exp_bpe_i8）+ `rtl/`（tess_pkg/sched/gemm_row/tess_top/params）+ `tb/`（tb_axil/tb_sample/tb_model 等） | 默认 (2,320) 逐字节回归 12 文件 sha 相同、run_all 11/11；L4 dummy 冒烟 10/11（预期 fp32 余弦）、Torch int8 对拍 10,240 logits 逐位一致；`TESS_LAYERS/TESS_FFN` + `configure_shape`（只允许 (2,320)/(4,104)）；sched layer 2-bit、KV 按层 +512 字、γ 8 行、gaddr 7-bit、TROWS=3,136；L2F320 回归 `-d TESS_L2F320` 全绿 | 完成（备份 `_p1_tools_bak/`、`_p1_tools_bak_tools/`） | `_p1_tools_log.md`、`_p1_rtl_log.md` |\n"
anchor = "| — | **未执行/未做** |"
assert s.count(anchor) == 1
s = s.replace(anchor, row95 + row96 + anchor)
s = rep(s, "**形状多种子已确证 L4F104/L3F176（§27.4c2）；L4F104 int8 重训 + RTL 层循环（P1）未做**",
        "**形状多种子已确证 L4F104/L3F176（§27.4c2）；L4F104 int8 重训 + RTL 层循环（P1）已做并上板（v30，§29）；L3F176 未做；v30 上 attn/SwiGLU 流水未做**", "ledger-unexec")
wr(p, s)
print("[docs/90] lines=", s.count("\n"))

# ============ README ============
p = "README.md"
s = rd(p)
s = rep(s, "## 0. 当前状态（2026-12-18，v29 = v28 + 8 行并行 GEMM：仿真+构建+**上板通过**；prefill(12) **161,396 拍（−31.1%）**、TTFT **1.12–9.25 ms**（NP≥6 降 27–31%）、TPOT **1.20–1.30 ms** 不变（COM11 实测）；权重/语义/golden 不变）",
        "## 0. 当前状态（2026-12-18，**v30 = L4F104 深窄形**：4 层 / FFN=104、390,144 参数，int8 重训 + RTL 层循环 + 4 层 KV；仿真+构建+**上板通过**；精度 old **2.64957**（−0.030）/ new **2.52177**（−0.048）bpb；prefill(12) **210,664 拍**、decode **~63,685 拍/词**、TTFT **1.18–12.92 ms**、TPOT **1.33–1.54 ms**（COM11 实测））",
        "readme-h0")
hrow = "| 项 | 状态 |\n|---|---|\n| **v30（12/18 22:16–23:48，L4F104 深窄形，生产）** | **形状改动**：L=4、FFN=104（参数量 390,144 B = weights 389,120 + γ 1,024；emb 65,536 + 4×80,896）；`w.mem` 尾补 4,096 B 零（ROM 仍 6×16,384×32 = 393,216 B）；表 3,136 行；`gram` 128×64（8 行 γ）；KV 4 层（KVK 1,024..3,071、KVV 3,072..5,119、amem 8,000 字）；`tess_pkg` L4F104 默认 + `TESS_L2F320` 回归宏；`sched` 层循环（layer 2-bit / KV 按层 / γ 8 行 / gaddr 7-bit / trow 4 层）；`gemm_row` `TROWS=512+NLAYER*(448+2*FFN)`；工具链 `TESS_LAYERS/TESS_FFN` + `configure_shape`（LAYOUT 37 张量、SH 36 键）。训练 30k（best 3.8041/22.41%）；**评测 CI**：old bpb **2.64957** [2.6307,2.6676] / acc **18.078%**、new **2.52177** [2.5162,2.5273] / acc **21.403%**（v27 2.67926/17.101%、2.56951/20.143% → **−0.0297 / −0.0477 bpb，+0.98 / +1.26 pt**，CI 均不重叠）；仿真 **10/10 ALL PASS**（tb_model 8 步总拍 **656,455**；prefill(12) **210,664**、decode ~63,685 拍/词；tb_axil 114/114）；构建 post-synth WNS +6.339、impl **+2.464 / +0.024**、LUT **21,038**、FF 7,006、BRAM **116.5/140**、DSP **74**；bit `results/bit_v30/tessera_ps_v30.bit`（SHA256 `ADC2D2608E4A07CF646994093407F68E022B8D73EDEF0C39A4CFF19D8453CA2B`，4,045,674 B）；**上板通过**（5/5 贪心 48/48、T1 两次一致、T1/T2=tb RUN1/RUN3；`results/hw_v30_all.log`、`results/exp/hw_v30_verify.log`）；E1/E2 TTFT **1.175/1.175/1.359/1.549/2.158/2.787/4.213/3.847/7.805/12.924 ms**、TPOT **1.333–1.539 ms**、e2e(ItWas,48) **70.32 ms（682.5 tok/s）** |\n| **v30 上板（12/18 23:46–23:48）** | ✅ 5/5 贪心 48/48、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；板上 `[5] cycles` ItWas(NP=12) **3,515,975**（v29 3,064,531，+14.7%）；`hw_measure.csv` +21 行（149 行） |\n"
s = rep(s, "| 项 | 状态 |\n|---|---|\n", hrow, "readme-table")
s = rep(s, "| **v28（12/17 12:14–13:02，64-bit 权重口）** |", "| **v28（历史，12/17 12:14–13:02，64-bit 权重口）** |", "readme-v28")
s = rep(s, "| **v29（12/18 19:27–20:12，8 行并行 GEMM）** |", "| **v29（历史，12/18 19:27–20:12，8 行并行 GEMM）** |", "readme-v29")
s = rep(s, "| **v29 上板（12/18 20:08–20:10）** |", "| **v29 上板（历史，12/18 20:08–20:10）** |", "readme-v29b")
s = rep(s, "| **板上逐 token 对拍** |", "| **板上逐 token 对拍（v28 起）** |", "readme-pair")
s = rep(s, "| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb：tb_axil **118/118**、tb_gemm_row 144/144 **cycles=772**、tb_gemm_simple 16/16 **cycles=28**（v28 32）、tb_kv 2048/2048、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等 **cycle=523,789**（v28 643,427）、tb_norm 84/84 cycles=387、tb_sample PASS、tb_softmax 16/16 200、tb_uart 5/5） |",
        "| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb，v30：tb_axil **114/114**（CYCLES=168,547）、tb_gemm_row 840/840 **cycles=1715**、tb_gemm_simple 16/16 **cycles=28**、tb_kv **4096/4096**、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等 **cycle=656,455**（v29 523,789）、tb_norm 84/84 cycles=387、tb_sample PASS、tb_softmax 16/16 200、tb_uart 5/5；L2F320 回归 `-d TESS_L2F320` 另跑） |",
        "readme-sim")
s = rep(s, "| 时序/资源（v29） | 实现后 **WNS +2.852 ns / WHS +0.080 ns**（TNS/THS 0，0 违例；v28 为 +3.039/+0.048）；Slice LUT **20,931**（39.3%）、FF **6,983**、BRAM **116.5/140**（116 RAMB36 + 1 RAMB18）、DSP **74**（v28：16630 / 6210 / 116.5 / 66） |",
        "| 时序/资源（v30） | 实现后 **WNS +2.464 ns / WHS +0.024 ns**（TNS/THS 0，0 违例；v29 为 +2.852/+0.080）；Slice LUT **21,038**（39.55%）、FF **7,006**（6.58%）、BRAM **116.5/140**（83.21%）、DSP **74**（33.64%） |",
        "readme-timing")
s = rep(s, "| **v28 改了什么** |", "| **v30 改了什么** | ① 形状：L=4、FFN=104（表 3,136 行、gram 128 行、KV 4 层、amem 8,000 字）；② `ref_int.py`：`TESS_LAYERS/TESS_FFN` + `configure_shape`（LAYOUT 37 张量、SH 36 键；只允许 (2,320)/(4,104)）；③ `quantize/export_mem/make_hexmem/run_all/train/train_distill/exp_bpe_i8` 按形状动态化；`w.mem` 389,120 + 4,096 零填充；④ `sched.sv`：layer 2-bit、KV/γ/trow/amem 按层派生、`Q_R2` 循环、末层 γ；`tess_pkg` L4F104 默认 + `TESS_L2F320` 回归宏；`gemm_row` TROWS 公式；`tess_top` gram[0:127]/AW；⑤ tb golden 换 L4F104（`_fill_v30_tb_golden.py`）；`_mk_v30_scripts.py` 生成全套 v30 脚本 |\n| **v28 改了什么** |", "readme-what")
s = rep(s, "定点税方向无稳健正收益，维持 v27 权重 + **v29** bit（§28）；`docs/90` §27",
        "定点税方向无稳健正收益，维持 v27 权重 + **v29** bit（§28）；**12/18 22:16 后 P1 落地：v30 = L4F104 深窄形（§29），生产切 v30**；`docs/90` §27", "readme-acc")
s = rep(s, "② 规模 393,728 参数（int8 ROM 393,216 B = 6×16,384×32 已满）",
        "② 规模 390,144 参数（v30；int8 ROM 容量 393,216 B = 6×16,384×32 已满，`w.mem` 留 4,096 B 零）", "readme-limit2")
s = rep(s, "唯一可行正收益为 L3F176-int8（≤−0.02 bpb，未实施；§25–§26） |",
        "唯一可行正收益为 L3F176-int8（≤−0.02 bpb，未实施；§25–§26）；**12/18 22:16 后 P1 落地**：L4F104 深窄形（v30）兑现 old −0.0297 / new −0.0477 bpb（CI 不重叠），生产切 v30（§29）；L3F176 为下一候选 |", "readme-limit3")
# 复现
s = rep(s, "1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb）",
        "1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb；默认 L4F104）", "readme-repro1")
s = rep(s, "2. 出 bit：`vivado -mode batch -source scripts\\bd.tcl -tclargs bitstream` → `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps/tessera_ps.xsa`",
        "2. 出 bit：`vivado -mode batch -source scripts\\bd.tcl -tclargs bitstream`（~17 min；日志 `results\\bd_vivado_v30.log`）→ `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps/tessera_ps.xsa`（形状参数：`$env:TESS_LAYERS=4; $env:TESS_FFN=104` 为默认导出）", "readme-repro2")
s = rep(s, "3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v29.tcl` → `xsdb.bat results\\_v29_board_all.tcl` → `python results\\_v29_verify_board.py` → 重跑 `_program_v29.tcl` → `pwsh -File results\\exp\\run_e1e2_v29.ps1 -Port COM11`",
        "3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\\_program_v30.tcl` → `xsdb.bat results\\_v30_board_all.tcl` → `python results\\_v30_verify_board.py` → 重跑 `_program_v30.tcl` → `pwsh -File results\\exp\\run_e1e2_v30.ps1 -Port COM11`", "readme-repro3")
s = rep(s, "4. 调试与账：`docs/90_experiment_report.md`（v29 见 §28、v28 见 §23、v27 见 §21–§22、v26 见 §18、v25 见 §17、v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §18、`docs/30_build.md` §19",
        "4. 调试与账：`docs/90_experiment_report.md`（v30 见 §29、v29 见 §28、v28 见 §23、v27 见 §21–§22、v26 见 §18、v25 见 §17、v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §19、`docs/30_build.md` §20、`docs/66` §17、`docs/70` §21", "readme-repro4")
s = rep(s, "5. 回退：v29/v28/v27 权重/语义/golden 相同，**只换 bit**（v28 `results/bit_v28/tessera_ps_v28.bit`、v27 `results/bit_v27/tessera_ps_v27.bit`；v28 源码 = `git checkout 1f4f5a2 -- rtl/ tb/` 后重建）。",
        "5. 回退：v30 与 v29 权重/golden 不同（L4F104 vs L2F320）→ 回退需 `git checkout 4c9b4b5 -- rtl/ tb/ mem/ tools/ results/vectors/` 并重建/烧 `results/bit_v29/tessera_ps_v29.bit`；v29/v28/v27 权重/语义/golden 相同，**只换 bit**（`results/bit_v28/`、`results/bit_v27/`）。", "readme-repro5")
# §1
s = rep(s, "| d_model / 层数 | 128 / 2 |", "| d_model / 层数 | 128 / **4**（v30 起；v27–v29 为 2，历史） |", "readme-m1")
s = rep(s, "| FFN | 320，SwiGLU |", "| FFN | **104**，SwiGLU（v30 起；v27–v29 为 320） |", "readme-m2")
s = rep(s, "| 参数 | **393,728 B**（emb 65,536 int8 + 2×163,840 int8 + 512 γ） |",
        "| 参数 | **390,144 B**（emb 65,536 int8 + 4×80,896 int8 + 1,024 γ；v27–v29 为 393,728 B） |", "readme-m3")
# §2 diagram
s = rep(s, "│  X(128×16字) Q(128×16) KVK/KVV(各512字) P(128×16) H/G(各128×40)          │",
        "│  X(128×16字) Q(128×16) KVK/KVV(各4×512=2048字) P(128×16) H/G(各128×40)   │", "readme-d1")
s = rep(s, "│  权重 ROM 393,728 B（int8-BPE，3×32-bit 数组 + gram）· detok 512×64 · 激活/缓存 61,440 B · LUT 4 KB │",
        "│  权重 ROM 393,216 B（int8，6×16,384×32 + gram 128×64）· detok 512×64 · 激活/缓存 64,000 B · LUT 4 KB │", "readme-d2")
# §3 tb rows
s = rep(s, "| `tb_gemm_row` | 确定性 + 随机行 × 多种 klen/nt | `[PASS] 144/144`（cycles=772） |",
        "| `tb_gemm_row` | 确定性 + 随机行 × 多种 klen/nt | `[PASS] 840/840`（cycles=1715） |", "readme-t1")
s = rep(s, "| `tb_gemm_simple` | 单行直读对拍 | `[PASS] 16/16`（cycles=32） |",
        "| `tb_gemm_simple` | 单行直读对拍 | `[PASS] 16/16`（cycles=28） |", "readme-t2")
s = rep(s, "| `tb_kv` | KV cache 写入/读取（K/V 各 8 头 × 16 维） | `[PASS] 2048/2048` |",
        "| `tb_kv` | KV cache 写入/读取（K/V 各 8 头 × 16 维；4 层） | `[PASS] 4096/4096` |", "readme-t3")
s = rep(s, "| `tb_model` | 整模型 E2E 8 步 × 512 logits vs Python | `[PASS]`（8 步×512 逐值相等；BPE 9-bit 口径；总拍 643,427） |",
        "| `tb_model` | 整模型 E2E 8 步 × 512 logits vs Python | `[PASS]`（8 步×512 逐值相等；BPE 9-bit 口径；总拍 656,455） |", "readme-t4")
s = rep(s, "| `tb_axil` | AXI-Lite 寄存器/FIFO/LCD/采样路径/9-bit 协议/去 token 化/DBG T 槽 | `[PASS] 118/118` |",
        "| `tb_axil` | AXI-Lite 寄存器/FIFO/LCD/采样路径/9-bit 协议/去 token 化/DBG T 槽 | `[PASS] 114/114` |", "readme-t5")
# self-check block
s = rep(s, "Python 位精确参考模型（`tools/tessera/ref_int.py`）自检（v28：`results/exp/deploy_v28_run_all.log`，exit 0）：",
        "Python 位精确参考模型（`tools/tessera/ref_int.py`）自检（v30：`results/exp/deploy_v30_run_all.log`，exit 0，11/11 PASS）：", "readme-sc0")
s = rep(s, "- 参数量 **393,728** ✓（FFN=320）", "- 参数量 **390,144** ✓（L4F104；v27–v29 为 393,728）", "readme-sc1")
s = rep(s, "- 确定性：两次运行 logits md5 一致（`6fe6eb4b0c2f`）✓", "- 确定性：两次运行 logits md5 一致（`0614cacf6d52`）✓", "readme-sc2")
s = rep(s, "- 与 fp32 模型余弦 **0.9990 / 0.9986（同网格）**、末步 argmax 一致 **10/12** ✓（v27 BPE-int8 权重 `trained.npz`）",
        "- 与 fp32 模型余弦 **0.9977 / 0.9981（同网格）**、末步 argmax 一致 **11/12** ✓（L4F104 权重 `trained_bpe_i8_l4f104.npz`）", "readme-sc3")
# §4
s = rep(s, "mem/                 w.mem（393,216 字节，3×32,768 字）· 张量 · exp/silu/rope LUT · mul/sh 表 · detok · font · prompt",
        "mem/                 w.mem（393,216 字节 = 389,120 数据 + 4,096 零；6×16,384×32）· 张量（37）· exp/silu/rope LUT · mul/sh 表（3,136 行）· gram（128 行）· detok · font · prompt", "readme-memline")
s = rep(s, "                     · train.py / train_distill.py / eval_v2.py / ffn_probe.py · bpe/（BPE 词表/训练/评测）",
        "                     · train.py / train_distill.py / eval_v2.py / ffn_probe.py · bpe/（BPE 词表/训练/评测；生产权重 `trained_bpe_i8_l4f104.npz`）", "readme-toolsline")
# §5
s = rep(s, "# 1) 重新生成权重/表/golden/hex（可选，产物已在仓库里）\npython tools\\tessera\\run_all.py",
        "# 1) 重新生成权重/表/golden/hex（可选，产物已在仓库里；v30 = L4F104 默认）\n$env:TESS_LAYERS=4; $env:TESS_FFN=104; $env:TESS_WEIGHTS=\"tools\\tessera\\bpe\\trained_bpe_i8_l4f104.npz\"\npython tools\\tessera\\run_all.py", "readme-run1")
s = rep(s, "# 3) 综合出 bit（~15 分钟；日志 results\\bd_vivado_v23.log）", "# 3) 综合出 bit（~17 分钟；日志 results\\bd_vivado_v30.log）", "readme-run3")
s = rep(s, "# 4) 上板（BOOT MODE=JTAG）：烧 v23 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v23.tcl\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v23_board_all.tcl",
        "# 4) 上板（BOOT MODE=JTAG）：烧 v30 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v30.tcl\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v30_board_all.tcl", "readme-run4")
# §6 limits
s = rep(s, "**v28 64-bit 权重口（6×16,384×32 同址读拼 64-bit 字）**：decode **58,449 拍/token** = 权重流下限 49,216 拍的 **84%**（GEMM+LM 50.2k ≈ 98% 流下限）、prefill(12) **234,292 拍**；GEMM prefill 已到 4 行×8 MAC 的激活读口上限、decode 已近 64-bit 权重流下限（再快需更宽口/提频）。",
        "**v28 64-bit 权重口 + v29 8 行并行**：v29 decode **58,449 拍/token**（权重流下限 49,216 的 84%）、prefill(12) **161,396 拍**；**v30（L4F104）**：prefill(12) **210,664 拍**、decode **~63,685 拍/词**（层数×2 的固定开销；换来精度 −0.030/−0.048 bpb）。再快需更宽口/提频或 attn 流水。", "readme-limit1")
s = rep(s, "5. **BRAM 占用**：权重 ROM 393,728 B（int8；3×32-bit 数组各 32,768 字 = 96 块 RAMB36 + gram 1 块）\n   + 激活 amem 61,440 B（7,680×64 bit，部分映射 LUTRAM）+ detok 512×64（1 块）→ **116.5/140 块 BRAM（83.2%）**，余 23.5 块；",
        "5. **BRAM 占用**：权重 ROM 393,216 B 容量（L4F104 数据 389,120 B；6×16,384×32 = 96 块 RAMB36 + gram 1 块）\n   + 激活 amem 64,000 B（8,000×64 bit，部分映射 LUTRAM）+ detok 512×64（1 块）→ **116.5/140 块 BRAM（83.2%）**，余 23.5 块；", "readme-limit5")
old6 = """6. **FFN 未扩容**：生产 FFN=320；`tess_pkg.FFN` 可配，但 int8 下 ROM 393,216 B（6×16,384×32）已满
   （加宽即 96→128 块，超 BRAM）；int4 下 FFN=448 会超出位平面 ROM 的 32,768 字悬崖，FFN=384 精度
   低于 v16 → 未采用（`docs/90_experiment_report.md` §10）。
   **12/16 容量探针复核**（§20）：FFN=384 Δbpb +0.002/−0.009（加宽无效）；L=3 为 −0.041/−0.064 但 int8 装不下；L3F176（同参数深窄）−0.011/−0.024 需 RTL 层循环 → 暂不做。
   **12/17 补测**（§25–§26）：QAT 10k（new 2.5842 vs 2.5695）与 int4-per-row+QAT 6k（2.6350 vs 2.5695）均负 → int4 格点代价 > L3F320 容量收益，L3F320-int4 判负；L3F176-int8 仍装得下（391,936 B），是唯一可行正收益路线（≤−0.02 bpb，估 3–4 h RTL，未实施）。**12/18 晚多种子复现（§27.4c2）**：L4F104 −0.024/−0.036、L3F176 −0.018/−0.027（3/3 种子同向，fp32 代理）；L4F104 ROM 390,144 B 装得下（≈96 块），需 RTL 层循环 + KV 4 层（+16 KB → BRAM ≈ 120.5/140）→ **P1**。"""
new6 = """6. **形状（v30 起 = L4F104）**：生产 = 4 层 / FFN=104（390,144 参数；int8 ROM 容量 393,216 B 已满，`w.mem` 留 4,096 B 零填充）；`tess_pkg` 只支持 `(2,320)` / `(4,104)` 两种形状（L2F320 用 `-d TESS_L2F320` 回归）。历史：FFN 加宽（F384）无效；L3 装不下（int8 136 块 > 容量）；int4 代价 > 收益；**12/18 多种子复现（§27.4c2）**：L4F104 −0.024/−0.036、L3F176 −0.018/−0.027（3/3 同向，fp32 代理）→ P1 已落地为 **v30**（int8 实测 −0.030/−0.048）；L3F176（−0.018/−0.027）为下一候选。"""
s = rep(s, old6, new6, "readme-limit6")
s = rep(s, "8. **吞吐仍可再上台阶**：v28 仿真 decode **58.4k 拍/token**（2.17→1.17 ms 当量）、prefill(12) **234.3k 拍**；相对 v21（283k / 1.47M 拍、decode 197 tok/s）累计 decode **~4.8×**、prefill **~6.2×**。已做：E6 双缓冲、LM Head 流水、softmax 流水、E5 行并行、C 64-bit 权重口（§0）；剩余候选 B（attn 流水，prefill −2.2%）、D（attn 行并行 ~1.5%）、E7 合并；16-lane 在 int8 口径下不适用；见 `docs/50_technique.md` §9。",
        "8. **吞吐仍可再上台阶**：v30（L4F104）仿真 decode **~63.7k 拍/词**、prefill(12) **210.7k 拍**；v29（L2F320）为 58.4k / 161.4k。相对 v21（283k / 1.47M 拍、decode 197 tok/s）v30 累计 decode **~4.4×**、prefill **~7.0×**。已做：E6 双缓冲、LM Head 流水、softmax 流水、E5 行并行、C 64-bit 权重口、8 行并行、深窄形 L4F104（§0）；剩余候选 attn 流水（prefill）、L3F176 部署、E7 合并；见 `docs/50_technique.md` §9。", "readme-limit8")
wr(p, s)
print("[README] lines=", s.count("\n"))

# ============ docs/20 ============
p = "docs/20_verify.md"; s = rd(p)
s = s.rstrip() + r'''

## 19. v30（L4F104 深窄形）仿真 + 构建 + 周期 + 上板（12/18 22:16–23:48）

- 形状/改法：L=4、FFN=104（390,144 B；`w.mem` 389,120 + 4,096 零；表 3,136 行；gram 128 行；KV 4 层、amem 8,000 字）；`tess_pkg`/`sched`/`gemm_row`/`tess_top` 泛化（layer 2-bit、KV 按层 +512 字/层、γ 8 行、trow 4 层、gaddr 7-bit、TROWS=3,136）；工具链 `TESS_LAYERS/TESS_FFN`；权重/golden 换 L4F104（`docs/90` §29；`docs/66` §17、`docs/70` §21）。
- 仿真（`results/exp/v30_sim.log`，**10/10 ALL PASS**）：tb_axil 114/114（CYCLES=168,547）；tb_gemm_row 840/840 **1715**；tb_gemm_simple 16/16 **28**；tb_kv **4096/4096**；tb_lcd_text 16/16；tb_model E2E 8 步总拍 **656,455**（v29 523,789，+25.3%）；tb_norm 84/84 387；tb_sample PASS；tb_softmax 16/16 200；tb_uart 5/5；L2F320 回归（`-d TESS_L2F320`）全绿。
- 拍数：prefill(12) **210,664**（v29 161,396，+30.5%）；decode **~63,685 拍/词**（v29 58,449，+9.0%；每步 62,684→64,700）。
- 构建（`results/bd_vivado_v30.log`，23:28–23:44:56，~17 min，exit 0）：post-synth WNS +6.339；impl **WNS +2.464 / WHS +0.024**（0 违例）；LUT **21,038**、FF **7,006**、BRAM **116.5/140**、DSP **74**。
- 产物：`results/bit_v30/tessera_ps_v30.bit`（4,045,674 B，SHA256 `ADC2D2608E4A07CF646994093407F68E022B8D73EDEF0C39A4CFF19D8453CA2B`）、`tessera_ps_v30.xsa`（1,399,741 B）；副本 `prj/tessera_ps/`。
- 上板（23:46–23:48，COM11+JTAG）：`_program_v30.tcl` → `_v30_board_all.tcl` → `_v30_verify_board.py`（`results/exp/hw_v30_verify.log`）：**5/5 贪心 48/48**、T1 两次逐位一致、T1/T2=tb RUN1/RUN3；`results/hw_v30_all.log`；E1/E2：`run_e1e2_v30.ps1 -Port COM11` → `results/hw_measure_v30.{csv,log}`（并入 `hw_measure.csv`，总 149 行）：TTFT 1.175/1.175/1.359/1.549/2.158/2.787/4.213/3.847/7.805/12.924 ms、TPOT 1.333–1.539 ms、e2e(ItWas,48) 70.321 ms（682.5 tok/s）。
- 精度（`eval_bpe_i8` CI）：old **2.64957** [2.6307,2.6676] / 18.078%、new **2.52177** [2.5162,2.5273] / 21.403% → 对 v27 **−0.02969 / −0.04774 bpb**、+0.98 / +1.26 pt（CI 不重叠）→ **v30 为生产**。
'''
wr(p, s); print("[docs/20] ok")

# ============ docs/30 ============
p = "docs/30_build.md"; s = rd(p)
s = s.rstrip() + r'''

## 20. v30（L4F104 深窄形）构建与上板（12/18 22:16–23:48）
- 前置：形状/RTL/tb 泛化（`docs/20` §19）；`TESS_LAYERS=4 TESS_FFN=104 TESS_WEIGHTS=… python tools\tessera\run_all.py` exit 0 / 11/11（`results/exp/deploy_v30_run_all.log`）；`pwsh -File scripts\sim.ps1` 10/10 ALL PASS（`results/exp/v30_sim.log`）。
- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v30.log -journal results\bd_vivado_v30.jou -tclargs bitstream`（23:28–23:44:56，~17 min，exit 0）。
- 归档：`results/bit_v30/tessera_ps_v30.bit`（`ADC2D2608E4A07CF646994093407F68E022B8D73EDEF0C39A4CFF19D8453CA2B`）、`tessera_ps_v30.xsa`（1,399,741 B）；`prj/tessera_ps/tessera_ps_v30.{bit,xsa}` 副本。
- 烧录：`xsdb.bat results\_program_v30.tcl`（bit `results/bit_v30/tessera_ps_v30.bit` + 安静固件 ELF `prj/vitis_gui/tess_app/Debug/tess_app.elf`）。JTAG 复核：`xsdb.bat results\_v30_board_all.tcl` → `python results\_v30_verify_board.py`。串口 E1/E2（COM11）：board_all 结尾 ARM 停 → 重跑 `_program_v30.tcl` → `pwsh -File results\exp\run_e1e2_v30.ps1 -Port COM11` → `python results\exp\_merge_hw_measure_v30.py`。
- 结果（23:46–23:48）：**上板通过**；5/5 贪心 48/48、T1/T2=tb RUN1/RUN3；TTFT 1.175–12.924 ms、TPOT 1.333–1.539 ms、e2e(ItWas,48) 70.321 ms（682.5 tok/s）；`hw_measure.csv` +21 行（总 149）。
- 回退：v29 = `git checkout 4c9b4b5 -- rtl/ tb/ mem/ tools/ results/vectors/` + 重建/烧 `results/bit_v29/tessera_ps_v29.bit`；L2F320 mem 备份见 `results/exp/_p1_tools_bak/`。
'''
wr(p, s); print("[docs/30] ok")

# ============ docs/50 ============
p = "docs/50_technique.md"; s = rd(p)
s = rep(s, "1. **吞吐**：v29 后 prefill 每 token **13,450** 拍（v28 19,524；GEMM 6,310 47% + attn 3,417 25.4% + SwiGLU 1,680 12.5% + LM 730 5.4% + 其余）、decode **58,449** 拍/token（GEMM 41,470 70.9% + LM 8,756 15.0% + attn 5,093 8.7% + SwiGLU 1,682 2.9% + 其余 ~2.6%）；decode = 64-bit 权重流下限（49,216 拍）的 **84%**，GEMM+LM ≈ 98% 流下限——再快需更宽权重口/提频/多 bank；比 systolic 阵列仍低一个数量级。",
        "1. **吞吐**：v29 后 prefill 每 token **13,450** 拍（v28 19,524；GEMM 6,310 47% + attn 3,417 25.4% + SwiGLU 1,680 12.5% + LM 730 5.4% + 其余）、decode **58,449** 拍/token（GEMM 41,470 70.9% + LM 8,756 15.0% + attn 5,093 8.7% + SwiGLU 1,682 2.9% + 其余 ~2.6%）；decode = 64-bit 权重流下限（49,216 拍）的 **84%**，GEMM+LM ≈ 98% 流下限——再快需更宽权重口/提频/多 bank；比 systolic 阵列仍低一个数量级。**v30 L4F104**：prefill(12) 161,396→**210,664** 拍、decode 58,449→**~63,685** 拍/词——层数×2 的固定开销换来 old −0.030 / new −0.048 bpb（`docs/90` §29）。", "d50-7-1")
s = rep(s, "2. **灵活性**：模型形状写死在 FSM 里，换模型要重写调度。",
        "2. **灵活性**：`ref_int` 只支持 (2,320)/(4,104) 两种形状、`tess_pkg` 以宏（`TESS_L2F320`）切换；换别的形状仍要改 FSM/工具链。", "d50-7-2")
s = rep(s, "3. **规模**：393,728 B 权重 ≈ 39 万参数（int8；emb 65,536 + 2×163,840 + γ 512；v28 起 ROM 6×16,384×32 已满），真实的 284B 模型差 10⁶ 倍——本项目是\"数据流教学平台\"，不是推理产品。",
        "3. **规模**：390,144 B 权重（v30 L4F104；v29 393,728）≈ 39 万参数（int8；emb 65,536 + 4×80,896 + γ 1,024；ROM 6×16,384×32 容量 393,216 B 已满），真实的 284B 模型差 10⁶ 倍——本项目是\"数据流教学平台\"，不是推理产品。", "d50-7-3")
s = rep(s, "4. **时序余量**：v28 实现后 **WNS +3.039 ns / WHS +0.048 ns**（post-synth +6.117 ns；见 docs/20_verify.md §17 与 `results/bd_vivado_v28.log`；v27 为 +2.381 / +0.058）。",
        "4. **时序余量**：v30 实现后 **WNS +2.464 ns / WHS +0.024 ns**（post-synth +6.339 ns；`results/bd_vivado_v30.log`；v29 为 +2.852 / +0.080）。", "d50-7-4")
s = rep(s, "> **12/17 更新**：**C 已做 = v28**",
        "> **12/18 更新**：**深窄形 L4F104 已落地 = v30**（`docs/90` §29）：4 层/FFN=104（390,144 B）→ old **2.64957**（−0.02969）/ new **2.52177**（−0.04774）bpb、acc +0.98/+1.26 pt（CI 不重叠）；仿真 10/10、构建 WNS +2.464、上板 5/5 48/48；prefill(12) 161,396→210,664（+30.5%）、decode 58,449→~63,685（+9.0%）。下一候选 **L3F176**（fp32 代理 −0.018/−0.027，3/3 同向；需再训 + L=3 层循环）。\n\n> **12/17 更新**：**C 已做 = v28**", "d50-9")
wr(p, s); print("[docs/50] ok")

# ============ docs/66 ============
p = "docs/66_int8.md"; s = rd(p)
s = s.rstrip() + r'''

## 17. v30：L4F104 深窄形（12/18；形状/布局改动，int8 语义不变）

- 形状：V=512, d=128, **L=4**, H=8×16, KVH=2, **FFN=104**, TMAX=128；参数 **390,144 B**（weights 389,120 + γ 1,024；emb 65,536 + 4×80,896）。
- **整数语义 / per-channel 重量化 / emb int8 / BFP / 精确 RMSNorm 全部不变**（同一 `quantize.py`/`ref_int.py`，只变形状与布局）：`TESS_LAYERS/TESS_FFN` + `configure_shape`（只允许 (2,320)/(4,104)）。
- 权重 ROM：仍 6×16,384×32 = 393,216 B；`w.mem` = 389,120 数据 + **4,096 零填充**；每层步长 80,896 B（10,112 字）；偏移 A_L0_WQ=65,536、A_L1_WQ=146,432、A_L2_WQ=227,328、A_L3_WQ=308,224、A_L3_DOWN=375,808；层内相对字偏移：wq 0 / wk 2,048 / wv 2,560 / wo 3,072 / gate 5,120 / up 6,784 / down 8,448。
- 表：`mul_*/sh_*` 3,136 行 = 4×656（wq 128 / wk 32 / wv 32 / wo 128 / gate 104 @320 / up 104 @424 / down 128 @528，每层 +656）+ LM 512（T_LM=2,624）；SH 键 36 个；`gram.mem` 128 行（8 γ 行 × 16 字）。
- KV/amem：每层 KV 512 字（`KVL15=TMAX*4`）→ KVK 1,024..3,071、KVV 3,072..5,119、P 5,120..7,167、H 7,168..7,583、G 7,584..7,999（amem 8,000 字）。
- 产物：`w.mem` 393,216 B、`gamma.mem` 1,024 B、37 个张量 `.mem`、`params.json`（`layers=4, ffn=104, total_params=390144, layout_version="p1"`）；`run_all.py` 11/11 PASS、Torch int8 对拍 10,240 logits 逐位一致；评测 old **2.64957** / new **2.52177** bpb（v27：2.67926 / 2.56951）。详见 `docs/90` §29。
- 回退 L2F320：`-d TESS_L2F320`（RTL 宏，清 `xsim.dir\work`）+ 旧 mem（备份 `results/exp/_p1_tools_bak/`）。
'''
wr(p, s); print("[docs/66] ok")

# ============ docs/70 ============
p = "docs/70_architecture.md"; s = rd(p)
s = rep(s, "> ver2026-12-16（v21：BPE 512 词表 + 9-bit token；int8 权重；FFN=320；v20 及以前的字节级描述见 §2 历史注记与 git 历史）",
        "> ver2026-12-18（v30：L4F104 深窄形，见 §21；v21：BPE 512 词表 + 9-bit token；int8 权重；v20 及以前的字节级描述见 §2 历史注记与 git 历史）", "d70-head")
s = s.rstrip() + r'''

## 21. v30：L4F104 深窄形架构（12/18）

- **形状**：d_model 128、**层数 4**、8 头 × 16 维、KVH=2（GQA）、**FFN=104**、V=512、TMAX=128；参数 **390,144 B**（weights 389,120 + γ 1,024；emb 65,536 + 4×80,896）。
- **层循环**：`sched` 用 `layer`（2-bit，0..3）外循环：norm1 → Q → attn → 残差 → norm2 → FFN → 残差；`Q_R2` 在 `layer<LAST_LAYER` 回 `Q_CP1`，末层进 `Q_LN`（用末层 γ：`BG_LAST2`）；KV 按层 `kkb_l=KKB+layer*KVL15`、`kvb_l=KVB+layer*KVL15`（`KVL15=512` 字）；trow 表按层（每层 656 行）；γ 行 `2*l`（g1）/`2*l+1`（g2）；gram 128×64、gaddr 7-bit。
- **权重布局**：`A_L{l}_*`：L0 起始 65,536，层步长 80,896 B；层内相对字偏移 wq 0 / wk 2,048 / wv 2,560 / wo 3,072 / gate 5,120 / up 6,784 / down 8,448（每层 10,112 字）。
- **amem**：X 0..511、Q 512..1,023、KVK 1,024..3,071（4 层×512）、KVV 3,072..5,119、P 5,120..7,167、H 7,168..7,583（NPM×FFN/8）、G 7,584..7,999；AW=8,000。
- **表**：mul/sh 3,136 行（4×656 + LM 512）；SH 键 36 个。
- **回归/存储**：`TESS_L2F320` 宏可回 L2F320 回归（`-d TESS_L2F320`，清 `xsim.dir\work`）；`scripts/sim.ps1` 默认 L4F104。
- **性能**：prefill(12) 210,664 拍、decode ~63,685 拍/词（v29：161,396 / 58,449）；精度 old 2.64957 / new 2.52177 bpb（v27：2.67926 / 2.56951）→ 生产 v30（§0 表、docs/90 §29）。
'''
wr(p, s); print("[docs/70] ok")
print("PATCH_OK")
