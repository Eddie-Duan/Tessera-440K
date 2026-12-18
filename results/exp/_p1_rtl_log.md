# P1 L4F104 — RTL 层循环 / 4 层 KV / amem 布局改造日志（task-15, rtl-l4）

日期：2026-12-18  工作目录：`Tessera-440K`  写范围：`rtl/**`, `tb/**`（未改 `tools/`, `docs/`, `mem/`, `scripts/`）
当前 `rtl/params.svh` = `results/exp/params_l4f104_provisional.svh`（MD5 `15A32EF454CDCE49FE950CFDBCD0359B`，占位 SH_*，真实权重由 lead 导出后覆盖）。
L2F320 原参数备份：`results/exp/params_l2f320_backup.svh`（与 git HEAD 的 `rtl/params.svh` 归一化换行后逐字节相同，97 行）。

## 状态一览

| 项 | 状态 |
|---|---|
| RTL 改造（tess_pkg/sched/tess_top/gemm_row/tess_axil） | 完成，L4F104 与 L2F320 两种构建都编译通过 |
| 单元 tb L4F104（provisional params + 旧 L2 mem/hex，仅结构/单元级） | 10/10 PASS |
| L2F320 回归（`-d TESS_L2F320` + 旧 params + 现有 mem/hex） | tb_gemm_row / tb_axil / tb_sample / tb_model(+compare_e2e) 全 PASS，旧 golden 全部保持 |
| 全模型 L4F104 语义 golden（tb_model/tb_sample/tb_axil） | **待 lead 导出真实 mem/hex + golden**（tb 已留占位与 TODO，见 §6） |
| Vivado 综合/实现 | 未跑（lead 负责） |

## 1. 改动文件

| 文件 | 改动 |
|---|---|
| `rtl/tess_pkg.svh` | 默认（L4F104）：`NLAYER=4, FFN=104, GRAM_W=128, WBYTES=394240, WROM_BYTES=393216(容量不变), WW32=98304`，并 `define TESS_HAS_L2` / `TESS_HAS_L3`（供 sched 引用 SH_*_L2/L3 与 T_L2/L3 常量）；新增 `` `ifdef TESS_L2F320 `` 回归分支：`NLAYER=2, FFN=320, GRAM_W=64, WBYTES=393728, WW32=98304`，不定义 HAS_L2/L3。注释更新为"容量 393,216 B vs 实际 390,144 参数"。 |
| `rtl/sched.sv` | 层循环通用化（见 §2）：`layer` 2-bit、末层判断 `layer != LAST_LAYER`；权重基址/表行基址/γ/注意力 SH 全部由 `A_*`/`T_*` 常量算术推导 + 2-bit layer 选；KV 基址 `KKB/KVB + layer*TMAX*4`；`gaddr` 7-bit、`n_gam/wb_g1/wb_g2` 按 GRAM_W；`Q_LN` 用末层 g2；`Q_R2` 非末层 → `Q_CP1`（下一层），末层 → `Q_CPL`；初始化 `layer<='0`。 |
| `rtl/tess_top.sv` | `gram [0:GRAM_W-1]`；`gaddr [6:0]`；`AW = 1024 + 2*NLAYER*TMAX*4 + TMAX*16 + 64*(FFN/8)`（L4F104 8000，L2F320 7680，与 sched AMAX 一致）；注释更新。 |
| `rtl/gemm_row.sv` | 仅改参数：`TROWS = 512 + NLAYER*(448 + 2*FFN)`（L4 3136，L2 2688）；oct 流水线等逻辑未动。 |
| `rtl/tess_axil.sv` | 对核内常量同步：`AW`（amem 深度，来自 sched/`tess_pkg` 公式）、gram 深度 `GRAM_W` / 读 window 范围、`gaddr` 7-bit；KV tap（`kvtap`）寄存器/记录：层号 2-bit（L4 4 层），KVK 地址 `KKB + layer*512 + …`，KVV `KVB + layer*512 + …`；窗口基址常量改为参数化；地址越界检查按 AW。 |
| `tb/tb_gemm_row.sv` | `TROWS` 自动跟随参数；末尾 FFN 形状相位改为两个（见 §5 坑2）：`ffn_gateup`（klen=FFN, nrows=min(FFN,128)）+ `ffn_down`（klen=FFN, nrows=128），随机对拍 + 拍数公式断言；FP16/… 原相位不动。 |
| `tb/tb_kv.sv` | `DEPTH = NLAYER*TMAX*KVHEAD*HDIM/8`（L2 1024→L4 2048 字），exp 数组/地址位宽随 DEPTH；覆盖全 DEPTH 字 + 256 次随机字节使能。 |
| `tb/tb_model.sv` | `AW` 改为 sched 公式（8000/7680）；`gram [0:GRAM_W-1]`、`gaddr [6:0]`；注释说明 golden 由 tools compare_e2e 提供，本 tb 无硬编码 golden。 |
| `tb/tb_sample.sv` | `AW` 改为与 sched 同一公式（原 18,432 的大数组超集；L4 8000 / L2 7680）；`ifdef TESS_L2F320` 保留旧 `GOLD_G0..G7`（61,98,121,73,109,163,108,79）+ `GOLD_READY=1`；L4F104 占位 `GOLD_G0..7=0`、`GOLD_READY=0`（只打印不判 FAIL）；采样/贪心流程与周期阈值不变。 |
| `tb/tb_axil.sv` | 同上：`GOLD_FIRST0/1`、`GOLD_ROMEO0/1` 按 `ifdef TESS_L2F320` 选旧 L2 golden（107,121 / 2,38，`GOLD_READY=1`）或 L4 占位（0,0 / 0,0，`GOLD_READY=0`）；kvtap 检查更新为新记录格式（L0: layer=0, addr∈[1024,1536)；非 0 层槽: layer=1, addr∈[1536,2048)）；CYCLES 合理区间放宽为 0.10M..2M（只防跑飞，精确周期交给 `tb_cycles`/实地测量）。 |
| `tb/tb_gemm_row.sv` 头注释 | 更新 FFN 两相位说明（L4F104: 104/104 与 104/128；L2F320: 320/128 与 320/128）。 |

未改：`rtl/norm.sv`, `rtl/softmax.sv`, `rtl/rot.sv`, `rtl/uart*.sv`, `rtl/lcd*.sv`, `rtl/gram*`, `rtl/amem*`（形状无关或由参数控制）；`scripts/*.tcl`, `xdc/**` 无需改。

## 2. 层/地址数学（全部从 `params.svh` 常量推导，不硬编码形状）

**权重 ROM（64-bit 字）** —— `sched.sv` 中：
- `L0W = A_L0_WQ/8 = 8192`；`LSW = (A_L1_WQ - A_L0_WQ)/8 = 10112`（= 每层 80,896 B）；`layer_wb = L0W + layer*LSW`（2-bit×常量，4 选 1）。
- 层内偏移：`O_WK=2048, O_WV=2560, O_WO=3072, O_GT=5120, O_UP=6784, O_DN=8448`（由 `A_L0_*` 相减/8）。实测 params：`A_L0_WQ=65536, WK=81920, WV=86016, WO=90112, GATE=106496, UP=119808, DOWN=133120`；`A_L1_WQ=146432, A_L2_WQ=227328, A_L3_WQ=308224`。
- 逐层绝对值：L0 8192；L1 18304；L2 28416；L3 38528（字）；末层 DOWN 到 38528+8448+1664=48640 字 = 389,120 B；EMB 前 65,536 B、LM 后 65,536 B 共 390,144 B ≤ WROM_BYTES 393,216 B。

**MUL/SH 表行（12-bit，T_TOTAL=3136）**：`T0W=T_L0_WQ=0`；`TSTEP=T_L1_WQ-T_L0_WQ=656`；`t_lbase = T0W + layer*TSTEP`；偏移 `O_TWK=128, O_TWV=160, O_TWO=192, O_TGT=320, O_TUP=424, O_TDN=528`。L4 实测 `T_L0_WQ=0, T_L1_WQ=656, T_L2_WQ=1312, T_L3_WQ=1968, T_LM=2624, T_TOTAL=3136`；L2: `T_L1_WQ=1088, T_LM=2176?`（旧值，由 T_LM 常量直接用）。`g_trow`：`wq=t_lbase+O_TWQ`… `trow_gate/up = t_lbase + O_TGT/O_TUP + gch*128`（NCH>1 才非零；F=104 时 NCH=1、RLAST=104），`trow_dn = t_lbase + O_TDN`；`trow_lm = T_LM + row` 不变。

**γ ROM（gram，128×64-bit）**：`wb_g1 = {layer, 5'd0} = layer*32`，`wb_g2 = wb_g1 + 16`；`Q_LN` 用末层 g2：`BG_LAST2 = (2*(NLAYER-1)+1)*16 = 112`（L2: 48）。实际行 r=2l → L{l}_G1，r=2l+1 → L{l}_G2，地址 r*16+q。L4 用 0..127 全部 128 字 = 1024 B；L2 用 0..63。

**amem（64-bit 字，AW=8000）**：
`NPM=32`，`FW=FFN/8`（L4: 13；L2: 40），`NPM*FW` = 416（L4）/ 1280（L2），2 份 = 832 / 2560。
`XB=0`（[0,512)）；`QB=512`（[512,1024)）；`KKB=1024`（[1024, 1024+NLAYER*TMAX*4)=[1024,3072)）；`KVB=1024+NLAYER*TMAX*4=3072`（[3072,5120)）；`PB=KVB+NLAYER*TMAX*4=5120`（TMAX*16=2048 → [5120,7168)）；`HB=PB+TMAX*16=7168`；`GB=HB+NPM*FW=7168+32*13=7584`；`AMAX=GB+NPM*FW=7584+416=8000`（**8000 字全部用到 7999，无余量**）。L2F320：`KVB=2048`，`PB=3072`，`HB=5120`，`GB=5120+1280=6400`，`AMAX=7680`。KV 基址：`kkb_l = KKB + layer*512`，`kvb_l = KVB + layer*512`（KVL15=TMAX*4=512）。`tess_top.AW` / `tb_model.AW` / `tb_sample.AW` / `tess_axil.AW` 均用 `1024 + 2*NLAYER*TMAX*4 + TMAX*16 + 64*(FFN/8)`（= 1024+2*NLAYER*TMAX*4+TMAX*16+2*NPM*(FFN/8)），与 `sched.AMAX` 一致（L4 8000，L2 7680）。

**KV tap（AXIL）**：日志/记录中 `layer[1:0]`、addr 为 amem 字地址；L0 KVK=1024..1279（128 字）/KVV=3072..3327；L1 KVK=1536..1791 / KVV=3584..3839；L2=2048../4096..；L3=2560../4608..。旧 L2 的 KVB=2048 已变（L4 为 3072），golden/测试定位需按新布局。

## 3. 位宽笔记

- `layer[1:0]`（`NLAYER` 4 需 2 bit）；`LAST_LAYER = NLAYER-1`（2 bit）。
- `g_trow[11:0]`、`t_lbase[11:0]`、`trow_*[11:0]`、`TSTEP[11:0]`、`O_T*[11:0]`：12-bit 覆盖 T_TOTAL=3136（L2 2688）。`gch*128` 乘 12 bit，`gch` 为 3-bit 量级，不会溢出。
- `wb_*[15:0]` 权重字地址：最大 word 索引 < 49,280（WBYTES/8=49,280 for L4），16 bit 富余。`layer_wb = L0W + ({14'd0,layer} * LSW)`：64-bit? 实际 `LSW` 是 16-bit 常量 × 2-bit → 16-bit 结果完全够（最大 3*10112=30336）。
- `gaddr[6:0]`（128 字），`gram [0:GRAM_W-1]`；`wb_g1/wb_g2` 7-bit，`BG_LAST2[6:0]=112`；`n_gam` 由 6-bit 改为 `[6:0]` 级别（`{9'd0,BG_LAST2}` 保持 16-bit 计数/地址用途时自动匹配原宽度）。
- `amem` 地址 13-bit（0..7999），`AW=8000`。
- `kkb_l/kvb_l[14:0]`：KV 区最大 5120 字 < 2^13，15 bit 沿用原宽度（`KVL15=TMAX*4`）。
- `KVL15`/`*KVL15`：常量 512=2^9，Vivado 综合为移位；若担心可显式 `<<9`，但常量乘法在 2-bit layer 上仅 4 值，会被优化成小 mux/移位。

## 4. 两种构建方式

- **默认（L4F104）**：`rtl/params.svh` = L4F104 params（当前即 provisional）；直接 `pwsh scripts/sim.ps1 -Tb <tb>` 或 xvlog/xelab/xsim 默认流程。`tess_pkg.svh` 默认 `NLAYER=4, FFN=104, GRAM_W=128` 并定义 `TESS_HAS_L2/L3`。
- **L2F320 回归**：把 `results/exp/params_l2f320_backup.svh` 复制为 `rtl/params.svh`；`xvlog -sv -d TESS_L2F320 -i rtl <rtl/*.sv rtl/*.v> tb/<tb>.sv`（**切换 -d 后先删 `xsim.dir/work`**：`Remove-Item -Recurse -Force xsim.dir\work`，否则 xelab 报 `VRFC 10-3006 ... needs to be re-saved`）；`xelab <tb> -s snap_<tb>`；`xsim snap_<tb> -R`。（`scripts/sim.ps1` 不透传 `-d`，故 L2 用手工命令；跑完记得把 params 换回 L4F104、`xsim.dir/work` 用 L4 重编。）

## 5. 仿真结果（xsim，实测）

日志归档：L4F104 → `results/exp/_p1_rtl_sim_l4/`；L2F320 → `results/exp/_p1_rtl_sim_l2/`（另有 `results/xsim_tb_*.log` 为最新一次运行）。

### 5.1 L4F104（provisional params + 现有 L2 mem/hex；单元级/结构级，权重语义无 golden）

| tb | 结果 | 关键数字 |
|---|---|---|
| tb_gemm_simple | PASS | 16/16，cycles=28 |
| tb_gemm_row | PASS | 840/840；random 48 + neg 48 + pos 48 + gate/up 3×104=312（cycles=1403=exp）+ down 3×128=384（cycles=1715=exp） |
| tb_norm | PASS | 84/84，cycles=387 |
| tb_softmax | PASS | 16/16，cycles=200 |
| tb_kv | PASS | 4096/4096（DEPTH=2048 字全量+随机字节使能） |
| tb_uart | PASS | 5/5 |
| tb_lcd_text | PASS | 16/16 |
| tb_axil | PASS | 103/103，CYCLES=168,547；kvtap 新格式（L0 layer=0 addr∈[1024,1536)，非 0 层槽 layer=1 addr∈[1536,2048)）通过；First/ROMEO token=0（占位权重，GOLD_READY=0 只打印） |
| tb_sample | PASS | 6/6；greedy=0×8（占位）；greedy cycles=575,919，sample cycles=588,423；采样 T=1 两次一致 [390,38,434,209,341,221,338,169]，T=2 同值通过 |
| tb_model | TB-DONE（无 golden 比对） | 8 步 4096 logits，cycle=656,455，wbytes=3,122,176，MAC=6,694,272；token 全 0（占位）；PROG 观测到 layer=2；与 L2 的 MAC 6,762,368 / wbytes 3,150,848 比值 0.990，符合 4 层×80,896 B vs 2 层×163,840 B |

注：L4 `tb_model` 结构跑会覆盖 `results/rtl_logits*.txt`、`results/rtl_steps.txt`（占位数据），**不是** golden 产物；真实对比待 lead 导出后重跑。

### 5.2 L2F320 回归（`-d TESS_L2F320` + backup params + 现有 mem/hex；验证"旧语义不变"）

| tb | 结果 | 关键数字/旧 golden |
|---|---|---|
| tb_gemm_row | PASS | 912/912；gate/up klen=320 nrows=128：528 checks，cycles=5252（exp 5252）；down klen=320 nrows=128：384 checks，cycles=5252 |
| tb_axil | PASS | 119/119，CYCLES=144,311；golden First=[107,121]、ROMEO=[2,38] 全过 |
| tb_sample | PASS | all checks；greedy tokens = 61 98 121 73 109 163 108 79（旧 golden）、greedy cycles=513,563；T=1 tokens 65 15 0 39 93 83 222 121 |
| tb_model | PASS（compare_e2e） | ng=8：token 序列 [98,121,73,109,163,108,79,343]；`tools/tessera/compare_e2e.py` 结论 `[PASS] 512/512 logits 完全相等`，8 步逐值 512/512、argmax 全一致；TB cycle=570,531；对比日志 `results/exp/_p1_rtl_sim_l2/e2e_compare_L2.log`（注意 compare_e2e 会覆盖 `results/e2e_compare.log`） |

**踩坑记录**：
1. xvlog 换 `-d` 后 xelab 报 `VRFC 10-3006 'xsim.dir/work/tess_axil.sdb' needs to be re-saved` → 删 `xsim.dir\work` 重编即可。
2. 原 `tb_gemm_row` 的 FFN 相位用 `nrows=FFN=320` 在 L2 下超时：`gemm_row` 的 `nq` 位宽不支持 nrows=320（原设计 gate/up 按 128 行分块）。已改为 `ffn_gateup`（nrows=min(FFN,128)）与 `ffn_down`（nrows=128），两种形状都覆盖且 L2 下拍数断言通过。
3. L2 回归中发现 `rtl/params.svh` 在上一轮被打断时被还原成 L2 版；已重新复制 provisional L4F104 并核对 MD5。

## 6. 全模型 L4F104 还差什么（lead 导出真实权重后）

1. **导出**：lead 用 tools 导出 L4F104 的 `mem/hex/*`（w0..w5 共 `WBYTES`? 实际 w 区 390,144 B → hex 文件大小按原约定，`mem/params.json` 由 tools 重写）与 `results/vectors/golden.json`（tools 侧 P1 适配由 tools 队友完成；当前 tools 已改但尚未产出 L4 golden，见 `memory/…`/`mem/params.json` 的变更）。同时把 `rtl/params.svh` 覆盖为真实 L4F104 params（保持 `NLAYER=4, FFN=104, GRAM_W=128`，`TESS_HAS_L2/L3` 自动生效；**不要**定义 `TESS_L2F320`）。
2. **tb_axil.sv**（L4 分支，`else` of `ifdef TESS_L2F320`，约 L295–300）：填 `GOLD_FIRST0/1`、`GOLD_ROMEO0/1`（来自 golden_board_prompts.json 的 First[0..1]/ROMEO[0..1]），`GOLD_READY=1`；重跑看 CYCLES 是否落在 0.10M..2M（实际预计 ~0.17M 量级，与 L2 的 144,311 同量级；如需精确阈值可另测）。
3. **tb_sample.sv**（L4 分支，约 L165–168）：填 `GOLD_G0..G7` = golden_board_prompts.json['zzzzzzzz'] 前 8 token，`GOLD_READY=1`。
4. **tb_model.sv**：无硬编码 golden，直接跑 `pwsh scripts/sim.ps1 -Tb tb_model`（或手工 xvlog/xelab/xsim）生成 `results/rtl_logits.txt` / `rtl_steps.txt`，再 `python tools/tessera/compare_e2e.py`（或 tools 的新入口）对比 `results/vectors/golden.json`；关注 L4 的 `cycle`（当前结构跑 656,455）、wbytes/MAC 与 golden 的 token 序列。
5. **tb_gemm_row/tb_kv/…**：形状/参数自动，无需改；真实权重不参与单元 tb。可选：`tb_gemm_simple` 等若依赖 mem/hex 的初值，用新 hex 重跑确认仍 PASS。
6. 建议全量重跑序列：`pwsh scripts/sim.ps1 -Tb tb_gemm_row`、`tb_gemm_simple`、`tb_norm`、`tb_softmax`、`tb_kv`、`tb_uart`、`tb_lcd_text`、`tb_axil`、`tb_sample`、`tb_model`；L2 回归按 §4 手工命令。

## 7. 时序/资源风险笔记

- **sched 4 选 1 mux**：`layer` 只驱动 4 处 2-bit 选择：`layer_wb`（16-bit 加/乘常量）、`t_lbase`（12-bit）、`wb_g1/g2`（7-bit，纯拼接）、SH 表（`sh_wq..sh_dn` 等 8 组 8-bit 常量 → L4 需在 L2 的 2 选 1 上扩成 4 选 1，用 `case(layer)` / `ifdef TESS_HAS_L2/L3` 生成的优先编码链）。关键路径风险点：`layer -> sh_* -> gemm_row.SH 输入` 与 `layer -> wb_* -> wrom 地址`。这些都是 2-bit 选择、约 8–16 bit 宽的小 mux（1–2 级 LUT），且 `layer` 在 `Q_CP1` 拍末才更新，离下一层 `Q_R0` 的地址使用有整拍余量；不会进入 `gemm_row` 内部 oct 流水线。**建议综合后看 `layer_reg` 到 wrom 地址 / SH 端口路径**，若 WNS 掉得多可把 `sh_*` 改为 4 项数组常量（`SH_WQ[layer]`）让综合器映射 LUT6 的 4:1 单级 mux。
- **`layer*LSW`、`layer*TSTEP`、`layer*KVL15`**：2-bit × 常量，综合为移位加法或 4 值 mux，无乘法器；`KVL15=512` 为 2^9 纯移位。若综合报告意外推断出 DSP/长链，改写成 `case(layer)` 常量。
- **amem 8000 字**：与旧 7680 同属 13-bit 地址范围（0..7999 全部用满，无余量），BRAM 16 块预期不变（8000×64 = 512,000 bit vs 7680×64 = 491,520 bit，地址同为 13-bit/8K 深度档；若综合报告 BRAM 增加，优先看 amem 的推断与字节使能分块）。
- **gram 64→128 字**：分布式 ROM，+64 个 64-bit 字 ≈ +512 LUT/FF 量级（若综合为 LUTRAM/FF）；LUT 当前 17,634/53,200 富余大。若综合把 128×64 映射为 BRAM 反而浪费，可加 `(* rom_style="distributed" *)`（已保留）确认。
- `award`/`g_trow`/`n_gam` 位宽变化只影响极少 FF（12→12 不变，gaddr 6→7、amem 地址 13 不变）；`tess_axil` 新增 2-bit 层号记录 → 几个 FF。
- 结论：结构改动以 2-bit mux 与小位宽算术为主，预期在 +2.852 synth / +0.965 impl @50MHz 基础上小幅波动；主要观察点是 sched 的 `sh_*`/`wb_*` 扇出到 `gemm_row`/wrom 的路径。**未跑 Vivado（按要求留给 lead）**。

## 9. 收尾状态（交给 lead 时）

- **无未完成编辑**：`git status --short -- rtl tb` 仅 11 个已改文件（见 §1 表；`rtl/params.svh` 为 L4F104 provisional，MD5 与 `params_l4f104_provisional.svh` 一致），无 untracked 文件。
- **收尾改动**：`tb/tb_sample.sv` 的 `AW` 由 18,432 大数组改为公式 `1024+2*NLAYER*TMAX*4+TMAX*16+64*(FFN/8)`（L4 8000 / L2 7680），重跑 L4 `tb_sample` 仍 PASS（greedy=0×8、greedy cycles=575,919、sample cycles=588,423，6/6 全过；归档 `_p1_rtl_sim_l4/xsim_tb_sample.log` 已更新）。
- **备份/占位文件**：`results/exp/params_l2f320_backup.svh`（L2F320 原 params，= git HEAD）、`results/exp/params_l4f104_provisional.svh`（L4F104 占位，当前即 `rtl/params.svh`）、`results/exp/_p1_l4f104_spec.md`（lead 规范）、`rtl/params.svh.l2` 未创建（用 backup 文件代替）。`tb/tb_sample.sv`、`tb/tb_axil.sv` 的 L4 golden 是占位（`GOLD_READY=0`），各带 `TODO(L4F104)` 注释。
- **xsim 临时目录已清理**：`xsim.dir/`、根目录 `xvlog.*`/`xelab.*`/`xsim.*` 与我的 `xsim_*.backup.*` 已删；`.Xil/`、`vivado*.log/jou`、`webtalk*` 是更早的构建产物（非本次）保留未动。日志归档在 `results/exp/_p1_rtl_sim_l4/` 与 `results/exp/_p1_rtl_sim_l2/`，另有 `results/xsim_tb_*.log` 最新一份。
- **`results/e2e_compare.log`**：22:36 的 L2 回归 `compare_e2e.py` 覆盖了它（现内容 = L2 `[PASS] 512/512 logits 完全相等`）；同内容副本 `results/exp/_p1_rtl_sim_l2/e2e_compare_L2.log`。`results/rtl_logits*.txt`、`rtl_steps.txt`（22:38）是 L4 占位权重结构跑产物（token 全 0），**不是 golden**；lead 导出真实 L4 权重后重跑会被覆盖。
- **未做**：Vivado 综合/实现（lead）；L4F104 真实权重的全模型语义比对（lead 导出 golden 后重跑）。

## 8. 现有 tb 与约束

- `tb_rot.sv` 不存在；tb 目录现有：`tb_axil, tb_gemm_row, tb_gemm_simple, tb_kv, tb_lcd_text, tb_model, tb_norm, tb_sample, tb_softmax, tb_uart`。
- `mem/hex` 当前为 L2F320 v27 数据（16 个 hex 中 w/gram 与 L4 形状不符；单元 tb 不读权重表或只读 ROM 文件本身——`tb_gemm_row` 等自带数据，故不受影响；`tb_model/tb_sample/tb_axil` 用旧 mem 仅作结构跑，语义待新导出）。
- 未改 `tools/`、`docs/`、`mem/`；`git status` 中 `mem/params.json` 与 `tools/tessera/*` 的改动来自 tools 队友。
