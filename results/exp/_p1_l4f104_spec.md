# P1 · L4F104 形状规范（2026-12-18，lead 定；tools / rtl 共用）

目标：在现有 6×16,384×32-bit 权重 ROM（容量 393,216 B）内把模型从 L2F320（393,728 参数）
改为 **L4F104**（4 层，FFN=104），其余维度不变：D=128, H=8, HD=16, KVH=2, QPG=4, V=512,
TMAX=128, NPM=32。fp32 代理多种子实测：L4F104 Δbpb old −0.0241 / new −0.0362（t=−4.77/−11.41），
3/3 同向（docs/90 §27.4c2）。部署口径 int8（v27 语义：int8 权重、精确 RMSNorm、per-row 表、
长/短标定按最终实验定，默认 5-token CALIB=[80,388,96,61,3]）。

## 形状参数接口（Python）
- 环境变量：`TESS_LAYERS`（默认 `2`）、`TESS_FFN`（默认 `320`；已有）。
- `ref_int.L` ＝ `TESS_LAYERS`；`ref_int.FFN = F` ＝ `TESS_FFN`。
  允许组合：`(2,320)`（现状，必须逐位不变）与 `(4,104)`（本 P1）。其它组合报 ValueError。
- 进程内切换：`ref_int.configure_shape(layers=None, ffn=None)`（或保留 `configure_ffn` 兼容，
  内部转调）；`configure_shape()` 无参时按当前 env 重算。切换后必须同步更新：
  `L/FFN/F/LAYOUT/TOTAL_PARAMS/I8_TENSORS/WEIGHT_PARAMS/GAMMA_PARAMS/WMEM_BYTES/WROM_BYTES/
   WMEM_WORDS/GAMMA_BYTES/GAMMA_WORDS/AN_TOTAL/G_TOTAL/GN_TOTAL/MAT_SH/SH_KEYS/SH_ALIAS/TABLE_TOTAL`。

## LAYOUT（顺序固定，RTL 依赖）
`emb(512×128)` → 每层 `l=0..L-1`：`L{l}.wq(128×128), .wk(32×128), .wv(32×128), .wo(128×128),
.gate(F×128), .up(F×128), .down(128×F)` → γ：`L0.g1, L0.g2, L1.g1, L1.g2, ...`（各 1×128）。

L4F104 派生量：
- 总参数 **390,144**；权重（emb+linears）**389,120 B**；γ **1,024 B**（8 行）。
- 每层字节步长 **80,896**（= 40,960 + 3×13,312）；64-bit 字（÷8）步长 **10,112**。
- w.mem：**补零到容量 393,216 B**（尾部 4,096 B 全 0；64-bit 字 48,640 个有用，余 512 字为 0）。
  6 个数组仍各 16,384 行 → w.mem/hex 输出行数不变（w0..w5 各 16,384 行）。
- 权重字节偏移 A_*（= 64-bit 字偏移×8）与 64-bit 字偏移（RTL 用 A/8）：
  - emb: A=0，字 0..8,191
  - L0: wq A=65,536 字 8,192；wk A=81,920 字 10,240；wv A=86,016 字 10,752；wo A=90,112 字 11,264；
        gate A=106,496 字 13,312；up A=119,808 字 14,976；down A=133,120 字 16,640
  - L1: +80,896 B / +10,112 字（wq A=146,432 字 18,304 …）
  - L2: wq A=227,328 字 28,416；L3: wq A=308,224 字 38,528；L3.down 字 46,976..48,639
- γ：`gamma.mem` 1,024 行（L0.g1 0..127, L0.g2 128..255, L1.g1 256.., L2.g1 512.., L3.g1 768.., L3.g2 896..1023）；
  `gram` 8 行×16 字 = **128 个 64-bit 字**，行 r=2l 为 g1、r=2l+1 为 g2（基址 = r*16）。

## per-channel 表行（MUL/SH）
每层 656 行：wq 128 @0, wk 32 @128, wv 32 @160, wo 128 @192, gate F=104 @320, up 104 @424, down 128 @528；
层步长 656；LM 512 行 @**2,624**；`T_TOTAL = 3,136`（mul.mem/sh.mem 各 3,136 行，0..3135；尾部按表生成）。
命名：`T_L{l}_WQ` = 656·l + 0；`T_L{l}_WK` = +128；`_WV` = +160；`_WO` = +192；`_GATE` = +320；`_UP` = +424；`_DOWN` = +528；`T_LM` = 2624；`T_TOTAL` = 3136。

## SH 键（params.svh）
`SH_WQ_L{l}, SH_WK_L{l}, SH_WV_L{l}, SH_WO_L{l}, SH_GATE_L{l}, SH_UP_L{l}, SH_DOWN_L{l}`（l=0..L-1）；
`SH_AV_L{l}`；`SH_ADD_L{l}`；别名 `SH_G_L{l}=SH_GATE_L{l}`, `SH_U_L{l}=SH_UP_L{l}`, `SH_DN_L{l}=SH_DOWN_L{l}`。
（默认 2 层时与现有 2 层名字集合完全一致，导出文件必须逐字节不变。）

## amem 布局（64-bit 字；sched/tess_top 必须一致）
`XB=0`；`QB=NPM*16=512`；`KKB=1024`；`KVB=KKB+L*TMAX*4`；`PB=KVB+L*TMAX*4`；`HB=PB+TMAX*16`；
`GB=HB+NPM*(F/8)`；`AW=GB+NPM*(F/8)`。
- L2F320：5120 + 64·40 = **7,680**（现状）。
- L4F104：FW=13 → KVB=1024+2048=3072；PB=5120；HB=7168；GB=7584；**AW=8,000**（< 8192，地址口 15 bit 仍够；BRAM 预算不增：amem 块数仍 16）。
- 每层 KV 512 字（TMAX*4）：KVK 层 l 基址 1024+512·l；KVV 层 l 基址 KVB+512·l（L4：1024..3071 / 3072..5119）。

## RTL 常量（tess_pkg.svh）
`NLAYER=4`、`FFN=104`、`TMAX=128`；`WROM_BYTES=393216`（**ROM 容量，w.mem 已补零到容量**）；
`WBYTES=394240`（= 容量 + γ 1,024，仅信息）；`GRAM_W=128`；`WW32=98304`（容量 32-bit 字数，不变）；
实际参数字节 390,144 由工具输出/文档记录。gemm_row `TROWS = 512 + NLAYER*(448 + 2*FFN)`（L4F104 → 3136；L2F320 → 2688 不变）。

## RTL 改造点（rtl/）
1. `rtl/params.svh`：由 quantize.write_svh 按新形状生成（**不要手改最终版**；开发期可用 provisional）。
2. `tess_pkg.svh`：NLAYER/FFN/GRAM_W/WBYTES 等 + 注释。
3. `sched.sv`：`layer` 改 2-bit（0..L-1）；所有 `layer ? X1 : X0` 改按层索引（权重基址 = 层步长算术/查表，SH 4 路，γ 基址 g1=layer*32、g2=layer*32+16，trow 层基址 + 层步长 656 且按 A_*/T_* 派生，不要写死）；KV 基址 +512·layer（2 位宽足够）；`Q_R2`：`if (layer != NLAYER-1) begin layer<=layer+1; seq<=Q_CP1; end else seq<=Q_CPL;`；`Q_LN` γ 用末层 g2（行 2*(L-1)+1=7 → 基址 112）；`gaddr` 7-bit；`trow` 位宽按 T_TOTAL（3136 < 4096 仍 12-bit 够）；`gch` 逻辑按 NCH/RLAST 自动（F=104 → NCH=1, RLAST=104，无分块）。`hb_ch/gb_ch` 的 gch*16 仅 F>128 才会用，保留。
4. `float/tess_top.sv`：`gram[0:GRAM_W-1]`、`gaddr[6:0]`；`AW` 按上式（或 localparam 引用）；注释更新。
5. `gemm_row.sv`：`TROWS = 512 + NLAYER*(448 + 2*FFN)`；其余不动（klen=104 合法：8 的倍数；nrows=104；nq=13）。
6. `tb/`：golden/期望按新形状重生成（tb_model / tb_sample / tb_axil 的 GOLD_* 与 tb_axil 的 T 周期检查阈值、tb_gemm_row/tb_gemm_simple 仅当 TROWS 默认变化需检查）；`kv_cache.sv` 的 NL 默认 NLAYER 会把 tb_kv 变成 4 层——确认 tb_kv 参数化正确或显式 NL=4 适配。
7. `mem/hex/*`（工具生成）：w0..w5.mem（16,384 行/个，L4F104 数据+补零）、gram.mem（128 行）、mul.mem/sh.mem（3,136 行）、exp/silu/rope/prompt/detok/font 不变。

## 分工与写域
- **tools agent**：`tools/tessera/*.py`、`tools/tessera/bpe/*.py`；可写 `results/exp/_p1_tools_log.md`。不改 rtl/ tb/ docs/ mem/（除为冒烟临时备份恢复）。
- **rtl agent**：`rtl/*`、`tb/*`、`scripts/*.tcl`、`xdc/*`；不改 tools/ docs/ mem/。开发期 params.svh 用 `results/exp/params_l4f104_provisional.svh` 覆盖到 rtl/params.svh；真正导出后由 lead 换成工具生成版并跑全量 sim。
- **lead**：训练（GPU）、eval、export/vectors、构建、上板、docs、commit/push。

## 训练/评测口径
- 训练：`exp_bpe_i8.py`（或等价）`--steps 30000 --seq 128 --batch 32 --lr 3e-4 --warmup 500 --recal 250 --val-every 500 --init "" --out trained_bpe_i8_l4f104.npz --meta results/exp/bpe_i8_l4f104_train.meta.json`，标定先按默认 5-token（CALIB）。若想再测 calib_long：另起 `--calib-tokens <128 token>`。
- eval：`eval_bpe_i8.py --bpe-ckpt tools/tessera/bpe/trained_bpe_i8_l4f104.npz --evals old,new --n-boot 2000`（与 v27 基线 2.67926/2.56951 比 CI；硬目标：不差于 v27，最好 old/new 均优）。
- 部署门槛：eval CI 显示 L4F104 不劣于 v27（old/new bpb 至少一项显著优、另一项不劣），且 sim ALL PASS + 构建时序收敛 + 上板 5/5 一致；否则如实记录不部署。
