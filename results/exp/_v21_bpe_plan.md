# v21：BPE 分词集成计划（12/16，用户授权「下一步的这些都可以做，修改与发现的问题一定要记录好」）

状态：**完成**（12/16 09:05）。全部落地：BPE-int8 权重重训+集成、9-bit 协议、`tok_detok`、固件 BPE、10 tb ALL PASS、v21 bit 构建（WNS +2.260 / BRAM 118.5/140）、上板验收（贪心 5/5×48/48、采样一致、串口 3 组+EOS、拍数同 v20）、文档与提交。账见 `docs/90_experiment_report.md` §13 + §11 台账 29–35。

## 0. 一句话
把「字节级 token（256 字节）」换成「BPE token（V=512：0=EOS，1..89 基础字节，90..511 合并串）」并完成
权重（int8 格点重训）→ 量化/导出/golden → RTL 9-bit 外壳 + PL detokenizer → 固件 tokenizer →
Vivado v21 → 上板 48/48 验证 → 文档 + commit/push。

## 1. 为什么 BPE（回答用户问题 m06170）
- 现有编码是「字节级」：每 token=1 个 ASCII 字节，embedding 512 行里只用 256 行（`the` 是 3 个 token）。
- 「把常用字组当一个整体」就是 BPE/子词分词。上一轮已做实验（`results/bpe/report.md`）：
  同一 0.39M 学生，BPE bpb 2.79–2.88 vs 字节 3.56–3.67（8/8 对照全胜，Δ +0.74~+0.82 bpb；
  归因对照显示净 BPE 效应 ~+0.07~+0.17 bpb，其余是 corpus_v2 合并效应）。
- 当时未集成：需改 9-bit 传输外壳 + PL detokenizer + 固件 tokenizer + golden/tb/量化重做（~1–1.5 人日）。

## 2. 权重：BPE-int8 学生必须按 int8 格点重训（关键）
- 旧 `tools/tessera/bpe/trained_bpe.npz` 是 int4 格点（`W_QMAX=7`）训的；v20 部署是 int8（`W_QMAX=127`）。
  历史教训：把 int4 格点训出的 ckpt 直接换 int8 格点导出会掉到 ~37–39%（diag_float/diag_i8）。
- 做法：仿 `tools/tessera/diag_i8.py`（`Q.W_QMAX=127` + `T.q_ste` 下界 -8→-127），
  用 `tools/tessera/bpe/exp_bpe.py distill`（BPE token 载入 + teacher_bpe.npz）重训 30k：
  新脚本 `tools/tessera/bpe/exp_bpe_i8.py`（或给 exp_bpe.py 加 `--wqmax`，默认仍 7 保旧复现）。
- 产出：`tools/tessera/bpe/trained_bpe_i8.npz`；日志 `results/exp/bpe_i8_train.log`；
  bpb 评测 `results/exp/bpe_i8_eval.json`（BPE-int8 vs 字节-int8=`trained_i8.npz` 基线，同一评测尺）。
- 部署：`trained_bpe_i8.npz` → `tools/tessera/trained.npz` / `trained_distill.npz`（先备份 v20 = `tools/tessera/trained_i8.npz` 已有）。
- 形状不变：FFN=320、393,728 参数、int8 ROM 393,728 B（49,216 行 / w0,w1,w2 三 bank 32,768 字）→ 可直接复用 v20 导出布局。

## 3. 协议契约 v21（tools / RTL / tb / fw 四方必须一致）
- token id：9-bit，0..511；0=EOS（detokenize 为 0 字节）；tokenizer=`tools/tessera/bpe/tokenizer.json`、
  `tools/tessera/bpe/bpe.py`（encode/decode）。
- 默认 prompt：`"It was the best of times, it was"` → **12 token** `[39,93,162,121,62,409,149,287,355,170,83,135]`。
  其它：`"tessera!"`→[80,388,96,61,3]；`"First:\n\n"`→[36,152,155,27,1,1]；`"ROMEO:"`→[48,45,43,35,45,27]；
  `"zzzzzzzz"`→[86,86,86,86,86,86,86,86]；`"the "`→[121]。
- PROMPT 寄存器（0x08）写：`w_data[9:0] == 10'h200` → 清指针（旧 0x100 与 token 256 冲突，作废）；
  其它写 → 存 `w_data[8:0]`（9-bit token），指针 0..31 回卷；`NP`（0x04）1..32；`PROMPT` 读=指针。
- TOKEN 寄存器（0x10）读：`{22'd0, fifo_empty, tok_head[8:0]}` → **bit9=空**，bits[8:0]=token（旧 bit8=空 作废）。
  FIFO 深度 16 × 9-bit。
- `mem/hex/prompt.mem`：9-bit token，一行一个（默认 prompt；tess_top/tb_model 用）。
- 量化标定 prompt：`quantize.CALIB_PROMPT` = BPE id `[80,388,96,61,3]`（保持 `"tessera!"` 语义，与 BPE ckpt recal 对齐）。

## 4. PL detokenizer（RTL）
- `mem/hex/detok.mem`：512 行 × 64-bit hex（由 `tools/tessera/bpe/emit_rtl_tables.py` 从 tokenizer.json 生成）：
  `word = {b6,b5,b4,b3,b2,b1,b0,len}`：len=bits[7:0]（0..7），byte i=bits[8*(i+1)+:8]；id 0 → len=0。
- 新模块 `rtl/tok_detok.sv`：`input start, [8:0] tok` → 输出 `out_byte[7:0]`/`out_valid`（每字节 1 拍，按序）/
  `busy`；内部 ROM `$readmemh("mem/hex/detok.mem", ...)`（512×64 → 约 +1 RAMB36，BRAM 117.5→~118.5/140 可容）。
- `rtl/tess_axil.sv`：LCD 第 1 行 prompt 回显与第 2 行起 token 文本都经 detok 逐字节输出
  （`txt_sanitize` 仍：0x0A 换行、非打印→'.'）；标题、LCDTXT 影子、FIFO、CTRL/NP 语义不变。
- `rtl/tess_top.sv`：token→LCD/UART 文本经 detok（PL-only 演示/sim 也正确显示多字节 token）。
- `rtl/sched.sv:746`：`etok <= (gen_cnt==0) ? pdata : tok_cur`（去掉 `{1'b0, pdata[7:0]}` 截断）；
  验证 emb 寻址支持 9-bit token（0..511）；`lfsr ^ pdata` 已 9-bit。

## 5. 固件（`sw/`）
- `tools/tessera/bpe/emit_fw_tables.py` → `sw/tess_tok.h`：512 条 decode 表（8 B 槽+len，或 512×7B+len）、
  422 条 merge 对（rank 顺序）、base 表（90 字节→id）、EOS=0。
- `sw/tess_main.c`：UART 输入行 → BPE 编码 → 写 NP + PROMPT（9-bit id，清=0x200）→ CTRL.start；
  TOKEN 读：`v & 0x200` 判空，`id = v & 0x1FF`；id==0 或生成满 48 停；decode 表拼字节输出（`[tok]` 打 id/文本，
  `[out]` 打完整文本，性能行格式不变）；空回车默认 prompt 12 token；编码表覆盖不到的字节降级为空格并提示。
- 单测：`sw/tess_tok_selftest.c`（或 Python 侧用同一表对拍 encode/decode 与 `bpe.py`）。

## 6. 工具 / golden / tb
- `tools/tessera/`：`quantize.py`（CALIB_PROMPT 改 5 token）、`gen_vectors.py`（PROMPT=默认 12 token，
  golden.json 9-bit prompt）、`gen_board_prompts.py`（三 prompt 用 BPE 编码；golden token 9-bit）、
  `make_hexmem.py`（prompt/detok）、`check_i8_torch.py`（PROMPT 用 BPE；W_QMAX=127；对照 `trained_bpe_i8.npz`）、
  `run_all.py`（参数/形状断言不变；golden 校验改 BPE 口径）。
- `tb/`：`tb_model.sv`（prompt.mem 12 token / compare_e2e 9-bit）、`tb_sample.sv`（zzzzzzzz → 8×86；贪心 golden 更新）、
  `tb_axil.sv`（PROMPT 9-bit/清 0x200、TOKEN bit9 空、LCD prompt/token 文本经 detok、FIFO 深度、NP 1..32、LCDTXT 影子不变）、
  `tb_gemm_row/tb_norm/...` 依赖重导的 `mem/hex/mul|sh` 与权重，自动随 run_all 重导。
- `results/vectors/golden.json`、`golden_board_prompts.json`；`scripts/sim.ps1` 10 tb 全 PASS。

## 7. 集成与验收（lead）
1. BPE-int8 ckpt 落盘 + bpb 评测 → 定权重；
2. `run_all.py`（TESS_FFN=320）全部通过 → `mem/`、`rtl/params.svh`、`mem/hex/*`、golden、prompt.mem、detok.mem 重导；
3. `sim.ps1` 10 tb ALL PASS；`tb_gemm_row` 等按自动生成表过；
4. Vivado v21（`scripts/bd.tcl -force bitstream`，~13 min）→ 归档 `prj/tessera_ps/tessera_ps_v21.bit/.xsa`
   （BRAM 预算 ~118.5/140、WNS 记入 docs/20 §10）；
5. Vitis 侧：`sw/tess_main.c` + `sw/tess_tok.h` 重编 ELF（Vitis 2020.2 GUI 或已知路径；记录实际流程）；
6. 上板（JTAG 烧 v21 bit + 新 ELF，BOOT MODE=JTAG；COM11）：默认 prompt 12 token → 48 token 文本/`[perf]`/LCD；
   + 三 prompt（zzzz/ROMEO/First）48/48 对 golden；record script `results/_v21_tokens.tcl`；
7. 文档：`README`（状态/BPE/协议）、`CONTRACT`（v21 注记）、`docs/66_int8.md`（v21 节：detok/9-bit/权重/BPE 评测）、
   `docs/20_verify.md` §10（v21 构建+上板）、`docs/30_build.md`（v21 烧录+固件编译+9-bit 协议）、
   `docs/65_distill.md` §10、`docs/70_architecture.md`（tokenizer/detok）、`docs/90` §11 台账 + §13 章；
8. commit + push（main + recover-v5 按现状）；给用户结论汇报（含问题清单）。

## 8. 分工（写作用域）
- `bpe-*`：`tools/tessera/bpe/**`、`results/exp/bpe_i8_*`（训练+评测）
- `py`：`tools/tessera/{quantize,gen_vectors,gen_board_prompts,check_i8_torch,run_all,make_hexmem,export_mem}.py`、
  `tools/tessera/bpe/emit_rtl_tables.py`、`mem/**`、`rtl/params.svh`、`results/vectors/**`、`tools/tessera/trained*.npz`
- `rtl`：`rtl/tess_axil.sv`、`rtl/tess_top.sv`、`rtl/sched.sv`、`rtl/tok_detok.sv`
- `tb`：`tb/**`
- `fw`：`sw/**`、`tools/tessera/bpe/emit_fw_tables.py`
- `lead`：`scripts/**`、`docs/**`、`README.md`、`CONTRACT.md`、`results/exp/_v21_*`、Vivado/Vitis/上板/提交

## 9. 风险/回退
- 回退：HEAD=`283758a`（v20 生产）；备份 `results/exp/trained_v16.npz`、`tools/tessera/trained_i8.npz`（v20 源）、
  `results/mem_v16_backup/`、v18/v20 bit+xsa 均在 `prj/tessera_ps/` 与 `results/exp/`。
- 若 BPE-int8 训练 30k 后 bpb/生成明显不如预期：仍可先完成协议/工具链（用 `trained_bpe` 旧 ckpt 只做演示不可上板），
  或回退保持 v20 并把结论写进 docs/90。上板前必须 `run_all` + `sim` 全过。

**状态（12/16 08:45，bpe）**：实现+仿真完成（`results/exp/deploy_v21_sim.log` ALL PASS，08:43）；**12/16 09:05 回填：v21 构建成功并已上板验收（见 `docs/90` §13.8）**。权重与同尺 bpb 见 `docs/65_distill.md` §10、`results/exp/bpe_i8_eval.md`。
