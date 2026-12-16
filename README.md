# Tessera-440K

Zynq-7020 上的一个 44 万参数 Transformer 推理加速器：**用真实硬件走一遍 prefill / decode / KV cache 的数据流**，
并把 P0 里那些账（FLOPs、访存、算术强度、PPA）变成自己测出来的数。

> 目标板：**ZYNQ MicroSYS V1.3（xc7z020clg400-2）** + 4.3" 800×480 RGB LCD（ATK-4384，AWM 排线）
> 结论先行：**不需要 PS。** LCD 只是输出设备，不是主机；整套设计做成了纯 PL 独立运行
> （片上调度器 + UART 输入 + LCD 显示），上电即跑，不依赖 ARM 和 Vitis。

---

## 0. 当前状态（2026-12-16，v21 = BPE 9-bit 词表 + int8 权重 + PL 去 token 化）

| 项 | 状态 |
|---|---|
| **板上逐 token 对拍** | ✅ **通过**（v21：`prj/tessera_ps/tessera_ps_v21.bit`，SHA256 `59498DAF…A519`；旧 v20 `tessera_ps_v20.bit`、v18/v16 存档） |
| 默认 prompt `It was the best of times, it was`（12 BPE token） | 贪心 48 token = 预期 **48/48**（`[out] , the most most side of fave the mooccertained and side the mootty of so me.  It was a days `） |
| `zzzzzzzz` / `First:\n\n` / `ROMEO:` | 贪心 48 token = golden **48/48**（`zzzzzzzz` → `"ed in\nthe marge of his heard of so me.  It was not not not …"`；`First:\n\n` → `"I see the fave the fief to about the friends of so me.  It was the moother of so more made the f"`；`ROMEO:` → `" IIII         Marknion, I see the fave the fave the moother of so me.  It was "`）；`tessera!` 贪心首 token=EOS（JTAG 读满 48、串口固件早停） |
| **采样** | T=1 两次 48 token 逐位一致；T=1/T=2 前 8 = `[108,95,207,68,187,92,149,66]` / `[135,27,2,39,119,201,226,79]` = `tb_sample` RUN1/RUN3；v18 标定 shift 11/12 沿用 |
| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb：tb_axil **113/113**、tb_gemm_row 144/144、tb_model E2E 8 步 × 512 logits **逐值相等**、tb_sample 7/7、…；`results/exp/deploy_v21_sim.log`） |
| 时序/资源（v21） | 实现后 **WNS +2.260 ns / WHS +0.065 ns**（post-synth +6.123；50 MHz 满足，0 违例）；Slice LUT **13,095（24.61%）**、FF 5,516、BRAM **118.5/140（84.64%）**、DSP 36（`results/bd_vivado_v21.log`） |
| **v21 改了什么** | BPE 512 词表（base 90 + 422 merges，id0=EOS）：**9-bit token 协议**（PROMPT 写 0x200 清指针 / 9-bit token；TOKEN 读 `{空,tok[8:0]}`；FIFO 16×9；NP 默认 12）、**PL 去 token 化** `rtl/tok_detok.sv`（512×64 ROM `mem/hex/detok.mem`，LCD 第 2 行 + UART 逐字节文本）、固件 BPE encode/decode（`sw/tess_tok.h`）；权重 = BPE-int8 重训（qmax=127、calib pin `[80,388,96,61,3]`、best_step 27500）；工具链/量化/golden/mem/tb 全切 BPE。`docs/90` §13、`docs/66` §13、`docs/70` §18 |
| **BPE 集成收益（评测尺）** | 同尺 bpb：old100k **3.6349→2.8165**（Δ **+0.8184**，−22.5%）、new1m **3.5983→2.7364**（Δ **+0.8619**，−24.0%）；8/8 配对对照 CI 不含 0、跨 σ/两格点一致；同参 393,728、FFN=320；`results/exp/bpe_i8_eval.md` |
| **无头固件构建** | 无需 Vitis GUI：`make clean && make all` → `tess_app.elf` **286,244 B**、sha256 `48FE74B1…AF145`；COM11 实测默认 prompt/T=1：`TTFT=43.839ms TPOT=5.731ms decode=174.4 tok/s e2e=153.2 tok/s`（`results/hw_v21_fw_uart.log`、`docs/30` §12） |
| 拍数（50 MHz） | `ROMEO:`(6)+48 = **14,568,873**、`zzzzzzzz`(8)+48 = **14,932,089** = 与 v20 **逐拍相同**（9-bit/去 token 化 0 拍开销）；decode ≈ 285.9k 拍（5.72 ms → 174.9 tok/s） |
| **评测尺（eval_v2）** | v20 字节-int8 四格 **45.199 / 44.254 / 44.949 / 44.029**（vs v16 **+1.34 / +1.47 / +0.66 / +0.77**，CI 不含 0）；v16 = 43.859 / 42.784 / 44.289 / 43.264；`results/eval_v2/leaderboard.md`（458 行，含 B.3 BPE 跨 tokenizer 章） |
| **v20 历史（12/15，int8 字节模型）** | 上板 48/48×3；FFN=320；已被 v21 取代（权重/协议不兼容）；`docs/90` §12 |
| **历史：v16/v18/v19** | v16（int4 权重 43.859/42.784/44.289/43.264）；v18（采样路径 shift 11/12）；v19（FFN=448 int4，BRAM 144.5/140 未出 bit，§10）；BPE 词表实验（int4 格点，bpb +0.74~+0.82，本轮已真上线 §13） |
| **已知限制（仍在）** | 吞吐未优化：decode 285.9k 拍/token（5.72 ms，174.9 tok/s），顺序执行/无多 token/仅宽 8 lane（`docs/50` E0–E7 未跑）；FFN 仍 320（int8 3×32-bit ROM 每组 32,768 字已满，加宽即 96→128 块）；生成文本弱/循环（44 万参数上限）；byte-on-corpus_v2 归因对照未做 |

**复现**：
1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb）
2. 出 bit：`vivado -mode batch -source scripts/bd.tcl -tclargs bitstream` → 归档 `prj/tessera_ps/tessera_ps_v21.bit`（旧版 v20/v18/v16 在 `prj/tessera_ps/`）
3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\_program_v21.tcl`（烧 v21 bit + v21 ELF）→ `results/_v21_board_all.tcl`（5 prompt 贪心 48 + T=1 两次 + T=2；自动校验 `results/_v21_verify_board.py`）→ 对 `results/vectors/golden_board_prompts.json`/`results/fw/v21_report.md`；串口 COM11 采集 `results/hw_v21_fw_uart.log`（`_v21_verify_fw_uart.py`）
4. 调试与账：`docs/90_experiment_report.md`（v21 见 §13）、`docs/20_verify.md` §10、`docs/30_build.md` §12、`results/fw/v21_report.md`、`results/exp/bpe_i8_eval.md`、`results/eval_v2/leaderboard.md`、`results/exp/_v21_bpe_plan.md`
5. 回退：v20 = `tessera_ps_v20.bit` + `results/fw/_tess_main_v20_backup.c`（重编 ELF）+ `tools/tessera/trained_i8.npz`/`trained_v20.npz`（重跑 `run_all` 重建 v20 mem）；v16 = `trained_v16.npz` + `results/mem_v16_backup/mem/`

## 1. 模型

| 项 | 值 |
|---|---|
| 词表 / 上下文 | **512 BPE**（base 90 + 422 merges，id0=EOS）/ 128 |
| d_model / 层数 | 128 / 2 |
| 注意力 | 8 头 × 16 维；KV 头 2（GQA，h→h//4）；RoPE（Q15 查表） |
| FFN | 320，SwiGLU |
| 归一化 | Pow2-RMSNorm（`k = max(0, bitlen(Σx²) − 7)`，无 sqrt，硬件友好） |
| 精度 | 权重 **int8**（per-channel 重量化：Q7 mul + shift、qmax=127；emb 也 int8）、激活 int8（块浮点 BFP）、累加 int32 |
| 参数 | **393,728 B**（emb 65,536 int8 + 2×163,840 int8 + 512 γ） |
| 采样 | 默认 argmax（`CTRL[2]=0`，确定性便于位精确对拍）；`CTRL[2]=1` 时 LFSR 平方取比按温度采样（`CTRL[3]` 选 T=2，否则 T=1）；温度 shift 标定 11/12（v18 起沿用），见 `docs/65` §6、`docs/90` §13 |

## 2. 硬件结构

```
        ┌──────────── sched（微码状态机，prefill/decode 共用同一条通路）────────────┐
        │  X(128×16字) Q(128×16) KVK/KVV(各512字) P(128×16) H/G(各128×40)          │
        │  ┌──────────┐ ┌──────────┐ ┌────────────┐ ┌──────┐ ┌──────────┐          │
        │  │ gemm_row │ │ norm_pow2│ │ softmax_row│ │ rope │ │ silu/残差│          │
        │  │ 8 路 int8│ │ 平方和+  │ │ max/exp LUT│ │ Q15  │ │ 小 FSM   │          │
        │  │ 行缓冲   │ │ bitlen   │ │ 2^30/S 除法│ │ 查表 │ │          │          │
        │  └──────────┘ └──────────┘ └────────────┘ └──────┘ └──────────┘          │
        │  权重 ROM 393,728 B（int8-BPE，3×32-bit 数组 + gram）· detok 512×64 · 激活/缓存 61,440 B · LUT 4 KB │
        └───────────────────────────────┬──────────────────────────────────────────┘
                                        │ token
                          ┌─────────────┴─────────────┐
                          │  tok_detok → lcd_text      │  tok_detok → uart_tx
                          │  800×480 @25MHz           │
                          └───────────────────────────┘
```

- **prefill 与 decode 是同一条通路**，只有“一次喂几个 token”不同（T = P 或 1）。
  这样 prefill 的摊销（同一份权重喂给多个 token）是真实测出来的，不是估的。
- 权重在 BRAM 里由 `.mem` 固化——这是 ASIC 里“权重刻进 ROM”在 FPGA 上的对应物。
- token 协议是 **9-bit**（BPE 512 词表）：PROMPT 写 `0x200` 清指针、再写 9-bit token；TOKEN 读 `{空,tok[8:0]}`。
  `rtl/tok_detok.sv` 在 PL 侧把 token 去成字节文本（LCD 第 2 行 + UART 逐字节），token 契约见 `docs/66_int8.md` §13、`docs/70_architecture.md` §18。

## 3. 已验证的东西（xsim 实测，日志在 `results/`）

| 模块 | 测试 | 结果 |
|---|---|---|
| `tb_gemm_row` | 确定性 + 随机行 × 多种 klen/nt | `[PASS] 144/144` |
| `tb_gemm_simple` | 单行直读对拍 | `[PASS] 16/16` |
| `tb_norm` | Pow2-RMSNorm（3 token × 128 维） | `[PASS] 71/71` |
| `tb_softmax` | softmax 行 | `[PASS] 16/16` |
| `tb_kv` | KV cache 写入/读取（K/V 各 8 头 × 16 维） | `[PASS] 2048/2048` |
| `tb_lcd_text` | 一帧时序 + 字模像素 | `[PASS] 16/16`（行 1056 拍、帧 554400 拍、DE 384000 像素） |
| `tb_uart` | 自发自收 6 字节 | `[PASS] 5/5`（434 拍/位 = 115207 bps） |
| `tb_model` | 整模型 E2E 8 步 × 512 logits vs Python | `[PASS]`（8 步×512 逐值相等；BPE 9-bit 口径） |
| `tb_sample` | 贪心（BPE golden）+ T=1/T=2 采样（7/7） | `[PASS]` |
| `tb_axil` | AXI-Lite 寄存器/FIFO/LCD/采样路径/9-bit 协议/去 token 化 | `[PASS] 113/113` |

Python 位精确参考模型（`tools/tessera/ref_int.py`）自检（`results/_run_all_v21_lead.log`，exit 0）：

- 参数量 **393,728** ✓（FFN=320）
- BFP 量化往返误差 **1.076%** ✓
- 确定性：两次运行 logits md5 一致（`baaadab5e89a`）✓
- 与 fp32 模型余弦 **0.9997 / 0.9998（同网格）**、末步 argmax 一致 **11/12** ✓（BPE-int8 权重 `trained.npz`）
- prefill(12) 与 prefill(4)+decode×8 **完全一致** ✓（KV/位置编码正确）
- 训练流程与数据见 [docs/60_train.md](docs/60_train.md)、[docs/65_distill.md](docs/65_distill.md)

## 4. 目录

```
CONTRACT.md          实现契约（模型 + 整数语义，Python 与 RTL 的唯一真值）
rtl/                 tess_pkg.svh（公共整数函数）· gemm_row · norm_pow2 · softmax_row
                     · rope · kv_cache · sched · tok_detok · lcd_text · uart_tx/rx · tess_top
                     · params.svh（Python 生成的 SH 与权重偏移）
tb/                  自检 testbench（每个都能单独跑）
tools/tessera/       ref_int.py（位精确参考）· quantize.py · export_mem.py
                     · gen_vectors.py · make_font.py · run_all.py · make_hexmem.py
                     · train.py / train_distill.py / eval_v2.py / ffn_probe.py · bpe/（BPE 词表/训练/评测）
                     · trained.npz（生产 int8-BPE 权重）· trained_i8.npz（v20 回退）· trained_v16.npz（v16 回退）
                     · data/tinyshakespeare.txt（1.06 MiB 英文语料）
mem/                 w.mem（393,216 字节，3×32,768 字）· 张量 · exp/silu/rope LUT · mul/sh 表 · detok · font · prompt
mem/hex/             64-bit/32-bit 字打包（make_hexmem.py 生成，bd.tcl 校验）
scripts/             仿真与综合脚本
results/             仿真日志、golden、评测榜（eval_v2/）、实验账（exp/）、固件报告（fw/）
sw/                  固件源码 tess_main.c + BPE 表 tess_tok.h（tess_tok_selftest.*；无头构建见 docs/30 §12）
docs/                设计说明与验收报告（20_verify / 30_build / 50_technique / 65_distill / 66_int8 / 70_architecture / 90_experiment_report）
```

## 5. 跑起来

```powershell
# 1) 重新生成权重/表/golden/hex（可选，产物已在仓库里）
python tools\tessera\run_all.py

# 2) 单元仿真（10 个 tb，ALL PASS）
pwsh -File scripts\sim.ps1

# 3) 综合出 bit（~14 分钟；日志 results\bd_vivado_v21.log）
D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -source scripts\bd.tcl -tclargs bitstream

# 4) 上板（BOOT MODE=JTAG）：烧 v21 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验
D:\Xilinx\Vivado\2020.2\bin\xsdb.bat results\_program_v21.tcl
D:\Xilinx\Vivado\2020.2\bin\xsdb.bat results\_v21_board_all.tcl
```

## 6. 已知限制（诚实清单）

1. **顺序执行、非流水**：每 8 个 MAC 花 3 拍（BRAM 同步读的 1 拍延迟），peak 只有 2.67 MAC/cycle；
   换来的是每个模块都能被逐字节验证。
2. **Pow2-RMSNorm 无 sqrt**：把 1/rms 近似成 2 的幂，误差约 1 LSB 量级，为的是让 Python 与 RTL 严格可对拍。
3. **softmax 的 exp 只覆盖 d ≤ 32**（d = max − s），d 更大直接记 0；分数经过 `>>2` 后 90% 被 sat8 压缩。
   这是随机权重模型的产物，真实训练过的权重不会这样。
4. **PS 只做控制面**：推理全在 PL；ARM 跑 bare-metal 固件（AXI-Lite 寄存器 + BPE 编解码 + UART 文本 + LCD 文本），不做 DMA/中断。
5. **BRAM 占用**：权重 ROM 393,728 B（int8；3×32-bit 数组各 32,768 字 = 96 块 RAMB36 + gram 1 块）
   + 激活 amem 61,440 B（7,680×64 bit，部分映射 LUTRAM）+ detok 512×64（1 块）→ **118.5/140 块 BRAM（84.6%）**，余 21.5 块；
   加 ILA 需减 TMAX（`docs/20_verify.md` §4）。
6. **FFN 未扩容**：生产 FFN=320；`tess_pkg.FFN` 可配，但 int8 下 3×32-bit ROM 每组 32,768 字已用满
   （加宽即 96→128 块，超 BRAM）；int4 下 FFN=448 会超出位平面 ROM 的 32,768 字悬崖，FFN=384 精度
   低于 v16 → 未采用（`docs/90_experiment_report.md` §10）。

7. **生成文本弱**：44 万参数 + 512 BPE 词表，贪心/采样文本时常循环或不成句（bpb 已明显变好，但语言质量仍远低于人写；
   这是规模上限而非 bug，下一轮方向见 `docs/90_experiment_report.md` §13.9）。
8. **吞吐未优化**：decode ≈ 285.9k 拍/token（5.72 ms @50 MHz，174.9 tok/s）；无多 token/双缓冲/16-lane 并行，
   `docs/50_technique.md` 的 E0–E7 板级测量仍未跑。
