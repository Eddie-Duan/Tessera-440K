# Tessera-440K

Zynq-7020 上的一个 44 万参数 Transformer 推理加速器：**用真实硬件走一遍 prefill / decode / KV cache 的数据流**，
并把 P0 里那些账（FLOPs、访存、算术强度、PPA）变成自己测出来的数。

> 目标板：**ZYNQ MicroSYS V1.3（xc7z020clg400-2）** + 4.3" 800×480 RGB LCD（ATK-4384，AWM 排线）
> 结论先行：**不需要 PS。** LCD 只是输出设备，不是主机；整套设计做成了纯 PL 独立运行
> （片上调度器 + UART 输入 + LCD 显示），上电即跑，不依赖 ARM 和 Vitis。

---

## 0. 当前状态（2026-12-16，v26 = v25 + softmax_row 三遍流水：仿真+构建+**上板**全部通过；板级 v26：decode **456 tok/s**、prefill(12) **4.89 ms**、48-token e2e(ItWas) **109.6 ms / 437.8 tok/s**；固件默认安静模式 `TESS_TOK_LOG=0`）

| 项 | 状态 |
|---|---|
| **v26（12/16 14:44，softmax_row 三遍流水）** | 仿真 **10/10 ALL PASS**（tb_model 8 步总拍 **1,001,121**，v25 1,028,481 → −2.7%，logits 逐值不变；tb_softmax 16/16 **cycles=200**（v25 272））；构建 post-synth WNS **+6.185**、impl **WNS +2.719 / WHS +0.052**（0 违例）、LUT 16810、FF 6262、BRAM 116.5/140、DSP 42；bit `results/bit_v26/tessera_ps_v26.bit`（4045674 B，SHA256 `FB0C296D…281CE1F3`）；**上板 ✅**（15:17 重连；5/5 贪心 48/48、T1 两次一致、T1/T2=`tb_sample` RUN1/RUN3；`results/hw_v26_all.log`、`_v26_verify_board.py` ALL OK）；拍数 5.31–6.06M（v24 的 −8.0~8.1%）；TTFT(12) **4.890 ms**、TPOT **2.191–2.294 ms**、48-token e2e **105.1–121.2 ms**（456.6–395.8 tok/s，`results/hw_measure_v26.*`）；**固件默认安静**（`TESS_TOK_LOG 0`，新 ELF 286,232 B `ACC60341…AB17`，旧 `results/fw/_tess_app_v21.elf`）；`docs/90` §18.4/§18.6、`docs/20` §15、`docs/30` §16、`results/fw/v26_quiet_report.md` |
| **v25（12/16 13:57，LM Head 2 拍/切片）** | 已被 v26 取代（仅 softmax_row 差异；协议/权重/固件/golden 相同）；仿真 10/10、tb_model 1,028,481、prefill 261,786 / decode 109,529 拍/token；bit `results/bit_v25/tessera_ps_v25.bit`（SHA256 `89C74C33…19893F`）；**未上板**（板卡 USB 断开）；`docs/90` §17 |
| **板上逐 token 对拍** | ✅ **通过**（v26：`results/bit_v26/tessera_ps_v26.bit`，4,045,674 B，SHA256 `FB0C296D…281CE1F3`；greedy 5/5 48/48 + 采样 + E1/E2，`results/hw_v26_all.log`；v24 对照 `results/hw_v24_all.log`。v21–v26 权重/协议/固件/golden 完全相同，回退只换 bit。**注意**：v16–v23 的 bit/xsa 在 12/16 12:32 重建 `prj/tessera_ps` 时被误删（gitignore 无备份），v24 起统一归档 `results/bit_vN/`，v23 可由 commit `106a9cc` 的 RTL 重建；详见 `docs/90` §16.4） |
| 默认 prompt `It was the best of times, it was`（12 BPE token） | 贪心 48 token = 预期 **48/48**（`[out] , the most most side of fave the mooccertained and side the mootty of so me.  It was a days `） |
| `zzzzzzzz` / `First:\n\n` / `ROMEO:` / `tessera!` | 贪心 48 token = golden **48/48**（`tessera!` 贪心首 token=EOS：JTAG 读满 48、串口固件早停）；`results/hw_v24_all.log` 对 `results/vectors/golden_board_prompts.json` |
| **采样** | T=1 连跑 3 次 48 token 逐位一致；T=1/T=2 前 8 = `[108,95,207,68,187,92,149,66]` / `[135,27,2,39,119,201,226,79]` = `tb_sample` RUN1/RUN3；v18 标定 shift 11/12 沿用 |
| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb：tb_axil **113/113**、tb_gemm_row 144/144 **cycles=1412**、tb_gemm_simple 16/16 **cycles=44**、tb_model E2E 8 步 × 512 logits **逐值相等**（总拍 **1,001,121**，v25 1,028,481）、tb_softmax 16/16 **cycles=200**、tb_sample 7/7；`results/exp/deploy_v26_sim.log`） |
| 时序/资源（v26） | 实现后 **WNS +2.719 ns / WHS +0.052 ns**（post-synth WNS +6.185；TNS/THS 0，0 违例；50 MHz 满足）；Slice LUT **16810（31.60%）**、FF 6262、BRAM **116.5/140（83.21%）**、DSP 42（`results/bd_vivado_v26.log`；报告副本 `results/exp/int8_v26_synth/`、`results/fw/v26_quiet_report.md`、`results/hw_measure_v26.*`） |
| **v26 改了什么** | 只改 `rtl/softmax_row.sv`（108→约 160 行）：三遍（max / 写回 e / 写回 p）由"每词 3 拍"改为**连续发地址流水**（`iss` 发地址、`q1/q2` 对齐 2 拍读延迟、`prc` 按序处理）；DIV 32 拍不变；每行 176→**86 拍**（2.05×）；整数语义/协议/权重/固件/golden 全不变（v21 ELF 继续用）。`docs/90` §18、`docs/20` §15 |
| **v24 改了什么** | 只改 `rtl/gemm_row.sv` + `rtl/sched.sv` 写口：E5 **行并行 4 行/拍**（quad = n..n+3；4 组 8 路乘积 + 加法树 + int32 累加；4×2 组行缓冲 128×64 bit 分布式 RAM；单拍写 4 字节 `wrdata` 64-bit + `wrsel` 半字节）；K=128 行 32→9 拍/token、K=320 行 80→14 拍/token；整数语义/协议/权重/固件/golden 全不变（v21 ELF 继续用）。`docs/90` §16、`docs/20` §13 |
| **吞吐实测（v26，50 MHz，安静固件）** | E1/E2（COM11，10 prompt×2，两遍逐位一致）：NP=12：TTFT **4.890 ms**（v24 5.400；v21 43.838 的 **8.96×**）、TPOT **2.228 ms**、48-token e2e **109.616 ms / 437.8 tok/s**；NP=32：TTFT 13.397、TPOT 2.294、e2e 121.244 ms / 395.8；NP=1：TTFT 2.112、TPOT 2.191（decode 456.2 tok/s）、e2e 105.122 ms / 456.6；拟合：**TTFT ≈ 0.425 ms×NP − 0.21 ms**、**TPOT ≈ 2.19 ms + 3.3 µs×NP**（NP≥8）；e2e ≈ `[5] cycles`/50 MHz（差 <0.01 ms）。旧打印口径留 `results/hw_measure_v26_verbose.*`（`[tok]` 打印 2.3–2.6 ms/token 曾是 v26 墙钟瓶颈，`docs/90` §18.6） |
| 拍数（50 MHz，v26） | `tessera!`(5)+48 = **5,312,001**、`First:\n\n`/`ROMEO:`(6)+48 = **5,326,401**、`zzzzzzzz`(8)+48 = **5,372,385**、`It was…`(12)+48 = **5,480,721**（v24 的 0.920–0.924×）；采样 T1 = 5,433,229 / T2 = 5,432,865；prefill 每 token **20,376 拍**、decode ≈ **108.1k 拍/token**（2.16 ms）；v24 对照：prefill 22,498 拍/token、decode 117,720 拍/token |
| **v23 历史（12/16 12:10，双缓冲生产）** | 已被 v24 取代（仅 gemm_row 行并行差异；协议/权重/固件/golden 相同）；bit 已误删（可 `106a9cc` 重建）；`docs/90` §15 |
| **v22 历史（12/16 09:45，流水化生产）** | 已被 v24 取代；`docs/90` §14 |
| **v21 历史（12/16 08:45，BPE 生产）** | 已被 v24 取代；`docs/90` §13 |
| **v20 历史（12/15，int8 字节模型）** | 上板 48/48×3；FFN=320；已被 v21 取代（权重/协议不兼容）；`docs/90` §12 |
| **历史：v16/v18/v19** | v16（int4 权重 43.859/42.784/44.289/43.264）；v18（采样路径 shift 11/12）；v19（FFN=448 int4，BRAM 144.5/140 未出 bit，§10）；BPE 词表实验（int4 格点，bpb +0.74~+0.82，已真上线 §13） |
| **已知限制（仍在）** | ① 吞吐：decode 108.1k 拍/token = GEMM 76.3% + LM Head 16.2% + attn 4.7% + 其余 3.8%；GEMM 已到 32-bit 权重口下限 98,432 的 90%，下一台阶是 **C 64-bit 权重口**（decode 1.57×，`docs/50` §9）；prefill 每 token 20,376 拍（GEMM 12,685 + attn 3,417 + LM 1,455 + SwiGLU 1,680 + 其余 ~1,140）；② FFN 仍 320（int8 3×32-bit ROM 每组 32,768 字已满，加宽即 96→128 块）；③ 生成文本弱/循环（44 万参数上限）；④ byte-on-corpus_v2 归因对照未做；⑤ v16–v23 bit 存档误删（见上）；⑥ 串口逐 token `[tok]` 打印默认关（`TESS_TOK_LOG 0`），要取证时改 1 重编 |

**复现**：
1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb）
2. 出 bit：`vivado -mode batch -source scripts\bd.tcl -tclargs bitstream` → 出 `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit` 与 `prj/tessera_ps/tessera_ps.xsa` 后**手动归档**到 `results/bit_vN/`（v24/v25/v26 在各自 `results/bit_vN/`；旧版仅余 `results/bit_v1/`）
3. 上板（BOOT MODE=JTAG）：`xsdb.bat results\_program_v26.tcl`（烧 `results/bit_v26/tessera_ps_v26.bit` + `prj/vitis_gui/tess_app/Debug/tess_app.elf`）→ `xsdb.bat results\_v26_board_all.tcl`（5 prompt 贪心 48 + T=1 两次 + T=2；`python results\_v26_verify_board.py` 校验）→ 对 `results/vectors/golden_board_prompts.json`/`results/fw/v21_report.md`；串口 COM11：`pwsh -File results\exp\run_e1e2_v26.ps1 -Port COM11`（**先确保固件在跑**：`_vNN_board_all.tcl` 结尾 ARM 是停的，测串口前重跑 `_program_vNN.tcl`）；固件重编（改 `sw/tess_main.c` 后）：先拷到 `prj/vitis_gui/tess_app/src/`，PATH 加 Vitis gcc+make（见 `sw/tess_main.c` 顶部注释）→ `cd prj\vitis_gui\tess_app\Debug; make all`（日志 `results/fw/build_v26_quiet.log`）
4. 调试与账：`docs/90_experiment_report.md`（v26 见 §18、v25 见 §17、v24 见 §16、v23 见 §15、v22 见 §14、v21 见 §13、v20 见 §12）、`docs/20_verify.md` §15、`docs/30_build.md` §16、`docs/50_technique.md`、`results/hw_measure_v24.*`、`results/exp/deploy_v26_sim.log`、`results/exp/cycles_summary_v26.txt`、`results/exp/int8_v26_synth/`
5. 回退：v21–v26 权重、协议、固件、golden 全相同 → **回退只换 bit**（旧 bit 已误删，v23 可用 `git` 的 `106a9cc` RTL 重建，15 min）；v20 = `results/fw/_tess_main_v20_backup.c`（重编 ELF）+ `trained_i8.npz` 重导 mem；v16 = `trained_v16.npz` + `results/mem_v16_backup/mem/`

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
| `tb_gemm_row` | 确定性 + 随机行 × 多种 klen/nt | `[PASS] 144/144`（cycles=2192） |
| `tb_gemm_simple` | 单行直读对拍 | `[PASS] 16/16`（cycles=100） |
| `tb_norm` | Pow2-RMSNorm（3 token × 128 维） | `[PASS] 71/71` |
| `tb_softmax` | softmax 行 | `[PASS] 16/16` |
| `tb_kv` | KV cache 写入/读取（K/V 各 8 头 × 16 维） | `[PASS] 2048/2048` |
| `tb_lcd_text` | 一帧时序 + 字模像素 | `[PASS] 16/16`（行 1056 拍、帧 554400 拍、DE 384000 像素） |
| `tb_uart` | 自发自收 6 字节 | `[PASS] 5/5`（434 拍/位 = 115207 bps） |
| `tb_model` | 整模型 E2E 8 步 × 512 logits vs Python | `[PASS]`（8 步×512 逐值相等；BPE 9-bit 口径；总拍 1,538,585） |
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

# 3) 综合出 bit（~15 分钟；日志 results\bd_vivado_v23.log）
D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -source scripts\bd.tcl -tclargs bitstream

# 4) 上板（BOOT MODE=JTAG）：烧 v23 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验
D:\Xilinx\Vivado\2020.2\bin\xsdb.bat results\_program_v23.tcl
D:\Xilinx\Vivado\2020.2\bin\xsdb.bat results\_v23_board_all.tcl
```

## 6. 已知限制（诚实清单）

1. **流水化到 load/run 对齐即止**：v22 后 gemm_row 每 8 MAC 1 拍（峰值 8 MAC/cycle）；v23 双缓冲后 K=128 行 load 32 拍 = run 32 拍；只剩 LM Head 仍 3 拍/组未流水。换来的是每个模块都能被逐字节验证。
2. **Pow2-RMSNorm 无 sqrt**：把 1/rms 近似成 2 的幂，误差约 1 LSB 量级，为的是让 Python 与 RTL 严格可对拍。
3. **softmax 的 exp 只覆盖 d ≤ 32**（d = max − s），d 更大直接记 0；分数经过 `>>2` 后 90% 被 sat8 压缩。
   这是随机权重模型的产物，真实训练过的权重不会这样。
4. **PS 只做控制面**：推理全在 PL；ARM 跑 bare-metal 固件（AXI-Lite 寄存器 + BPE 编解码 + UART 文本 + LCD 文本），不做 DMA/中断。
5. **BRAM 占用**：权重 ROM 393,728 B（int8；3×32-bit 数组各 32,768 字 = 96 块 RAMB36 + gram 1 块）
   + 激活 amem 61,440 B（7,680×64 bit，部分映射 LUTRAM）+ detok 512×64（1 块）→ **116.5/140 块 BRAM（83.2%）**，余 23.5 块；
   加 ILA 需减 TMAX（`docs/20_verify.md` §4）。
6. **FFN 未扩容**：生产 FFN=320；`tess_pkg.FFN` 可配，但 int8 下 3×32-bit ROM 每组 32,768 字已用满
   （加宽即 96→128 块，超 BRAM）；int4 下 FFN=448 会超出位平面 ROM 的 32,768 字悬崖，FFN=384 精度
   低于 v16 → 未采用（`docs/90_experiment_report.md` §10）。
   **12/16 容量探针复核**（§20）：FFN=384 Δbpb +0.002/−0.009（加宽无效）；L=3 为 −0.041/−0.064 但 int8 装不下；L3F176（同参数深窄）−0.011/−0.024 需 RTL 层循环 → 暂不做。

7. **生成文本弱**：44 万参数 + 512 BPE 词表，贪心/采样文本时常循环或不成句（bpb 已明显变好，但语言质量仍远低于人写；
   这是规模上限而非 bug，下一轮方向见 `docs/90_experiment_report.md` §13.9 / §20）。
8. **吞吐仍可再上台阶**：v26 decode 108.1k 拍/token（2.16 ms @50 MHz，实测 456 tok/s）、prefill(12) 244.5k 拍（4.89 ms）、prefill(32) 13.4 ms；E6 双缓冲/LM Head 流水/softmax 流水均已做（§0），剩余候选 C（64-bit 权重口，decode 1.57×）/ B（attn 流水，prefill −2.2%）/ D（attn 行并行）；16-lane 在 int8 口径下不适用；见 `docs/50_technique.md` §9。
