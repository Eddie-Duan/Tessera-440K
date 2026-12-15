# Tessera-440K

Zynq-7020 上的一个 44 万参数 Transformer 推理加速器：**用真实硬件走一遍 prefill / decode / KV cache 的数据流**，
并把 P0 里那些账（FLOPs、访存、算术强度、PPA）变成自己测出来的数。

> 目标板：**ZYNQ MicroSYS V1.3（xc7z020clg400-2）** + 4.3" 800×480 RGB LCD（ATK-4384，AWM 排线）
> 结论先行：**不需要 PS。** LCD 只是输出设备，不是主机；整套设计做成了纯 PL 独立运行
> （片上调度器 + UART 输入 + LCD 显示），上电即跑，不依赖 ARM 和 Vitis。

---

## 0. 当前状态（2026-12-15）

| 项 | 状态 |
|---|---|
| **板上逐 token 对拍** | ✅ **通过**（v16，`prj/tessera_ps/tessera_ps_v16.bit`；tag **`board-v16-fixed`**） |
| `zzzzzzzz` | 48 token = Python golden **48/48**（首 token **101**；`"e and the say the seemether the seemered the see"`） |
| `ROMEO:` | 48 token = Python golden **48/48**（`" I she seemether the see the seemether the say t"`） |
| `First:\n\n` | 48×32（golden 前 8 步 32×8） |
| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（9 个 tb：tb_gemm_row 144/144、tb_norm 71/71、tb_axil 83/83、tb_model E2E 8 步 × 512 logits …） |
| 时序/资源 | 实现后 WNS **+2.084 ns**（50 MHz 满足）；Slice LUT 24.28%（12,918） |
| 最新修复 | **`f_sat8` 负向饱和在综合后失效**（上一版板上"稀疏维符号翻转"的真凶：仿真 −127 饱和 → 板上回绕成 +68/+118/…）；`f_sat8` 改位级饱和，commit `fd6d87c` |
| **采样（v18）** | ✅ `prj/tessera_ps/tessera_ps_v18.bit`：贪心 48/48 = v16 金标；`CTRL[2]=1` 时 T=1/T=2 采样可读（`"e the se…"` / `"e the re…"`）、固定种子同 prompt 逐字节可复现、与 xsim `tb_sample` 逐位一致；温度标定 shift=11/12（原 13/14 必乱码，模型 logit std≈35k） |
| **教师 v2 / 学生 v2（12/15）** | 教师 27.5M 参数 / 8 层 → 57.9%；学生 fresh 同配方 30k 步 24-batch **43.88% / 42.55%**（旧 44.06 / 42.74），loss 更低（2.51→2.43）→ **未超基线，生产保留 v16 的 44.06% 权重**；详见 `docs/65_distill.md` §2.1 / §3.5 |
| **新评测尺 eval_v2（12/15 晚）** | 全量 4 格（old100k / new1m × seq64 / seq128，hard=True，bootstrap 95% CI）+ 配对差 CI：v16 = **43.859 / 42.784 / 44.289 / 43.264**（bpb_cal 3.6219 / 3.6689 / 3.5608 / 3.6152）；旧 44.06 与 old64 43.859 差 −0.20 pt（不显著）→ 旧数字没虚高。`tools/tessera/eval_v2.py`、`results/eval_v2/leaderboard.md` |
| **改进轮 v17 候选（12/15 晚）** | 8k 筛选 S0–S3 + 语料 v2（67.6 MB）：S3（seq128×b32+v2）最好；但 30k 满跑 `best_S3_30k` **四格全部低于 v16**（−0.39~−1.85 pt，CI 不含 0）→ **v17=否、v16 继续生产**；根因 teacher.npz 真 seq128 仅 47.8%。完整账 `docs/90_experiment_report.md` §9、`results/exp/train_log.md`、`results/eval_v2/leaderboard.md` |
| **部署事故与回退** | 18:34 误把 `best_S3_30k` 写入生产 `trained*.npz`/`mem/`；18:41 复评结果出来后立即回退 v16（权重/`mem/`/`params.svh`/meta/golden 全部复原，`mem/` 与 `results/mem_v16_backup` 逐文件 sha 0 差异；**未建 v19 bit、未烧板**）；陷阱：`git checkout -- mem/` 会翻出 12-11 的 v7 旧 mem，只能用 `results/mem_v16_backup/` |
| **BPE 词表实验（12/15 晚）** | V=512 BPE，同参数 student：bpb 2.79–2.88 vs 字节 3.56–3.67（Δbpb +0.74~+0.82，8/8 对照）；但需改 9-bit 传输外壳（PROMPT/FIFO/TOKEN/LCD）+ 固件编解码（估 1–1.5 人日）→ **值得集成、本轮未集成**；`tools/tessera/bpe/`、`results/bpe/report.md` |
| **固件演示（12/15 晚）** | 删逐字节回显、日志纯 ASCII、`[tick]` 限开机 30 s、`[out]` 文本行、默认 prompt 32 B 散文、默认采样 T=1；修丢尾 token 竞态（48→47）→ 连续 4 次 48 token 逐位一致；新 ELF 已在板（`results/fw/report.md`） |
| **FFN 容量实验（12/15 晚）** | FFN=448：同 8k 比 S0 高 +1.7~+2.0 pt，但 30k 与 v16 **判平**（old 略正、new 略负）；FFN=384 可装但 < v16；**FFN=448 超出位平面 ROM 的 32,768 字悬崖（BRAM 144.5/140，place_design DRC UTLZ-1，未出 bit）** → **不采用，生产保持 FFN=320 / v16**；RTL 已参数化（`TESS_FFN`）；完整账 `docs/90_experiment_report.md` §10 |

**复现**：
1. 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS
2. 出 bit：`vivado -mode batch -source scripts/bd.tcl` → `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit`（已存档 `prj/tessera_ps/tessera_ps_v16.bit`）
3. 上板：JTAG 下 `tessera_ps_v16.bit` → `results/_v16_tokens.tcl`（`zzzzzzzz` / `First:\n\n` 边跑边抽 FIFO）/ `results/_v16_tokens_romeo.tcl`（`ROMEO:`）→ 对 `results/vectors/golden_board_prompts.json`；采样版 `tessera_ps_v18.bit` → `results/_v18_board_all.tcl`（贪心 + T=1/T=2 + 确定性，真值见 `results/hw_v18_all.log`）
4. 调试全程：`results/_board_vs_sim.md`；问题总表与根因：`docs/90_experiment_report.md`（改进轮/回退见 §9）
5. 改进轮产物：`results/eval_v2/leaderboard.md`（评测榜）、`results/exp/train_log.md`（训练筛选+回退配方）、`results/bpe/report.md`、`results/fw/report.md`、`results/corpus_v2/summary.md`

---

## 1. 模型

| 项 | 值 |
|---|---|
| 词表 / 上下文 | 512 / 128 |
| d_model / 层数 | 128 / 2 |
| 注意力 | 8 头 × 16 维；KV 头 2（GQA，h→h//4）；RoPE（Q15 查表） |
| FFN | 320，SwiGLU |
| 归一化 | Pow2-RMSNorm（`k = max(0, bitlen(Σx²) − 7)`，无 sqrt，硬件友好） |
| 精度 | 权重 int8、激活 int8（块浮点 BFP）、累加 int32 |
| 参数 | **393,728 B**（emb 65,536 + 2×163,840 + 4×128 γ） |
| 采样 | 默认 argmax（`CTRL[2]=0`，确定性便于位精确对拍）；`CTRL[2]=1` 时 LFSR 平方取比按温度采样（`CTRL[3]` 选 T=2，否则 T=1），见 `docs/65_distill.md` §6 第 7 条 |

## 2. 硬件结构

```
        ┌──────────── sched（微码状态机，prefill/decode 共用同一条通路）────────────┐
        │  X(128×16字) Q(128×16) KVK/KVV(各512字) P(128×16) H/G(各128×40)          │
        │  ┌──────────┐ ┌──────────┐ ┌────────────┐ ┌──────┐ ┌──────────┐          │
        │  │ gemm_row │ │ norm_pow2│ │ softmax_row│ │ rope │ │ silu/残差│          │
        │  │ 8 路 int8│ │ 平方和+  │ │ max/exp LUT│ │ Q15  │ │ 小 FSM   │          │
        │  │ 行缓冲   │ │ bitlen   │ │ 2^30/S 除法│ │ 查表 │ │          │          │
        │  └──────────┘ └──────────┘ └────────────┘ └──────┘ └──────────┘          │
        │  权重 BRAM 384 KB（.mem 固化） · 激活/缓存 144 KB · LUT 4 KB               │
        └───────────────────────────────┬──────────────────────────────────────────┘
                                        │ token
                          ┌─────────────┴─────────────┐
                          │  lcd_text（100×30 字符）   │  uart_tx（115200）
                          │  800×480 @25MHz           │
                          └───────────────────────────┘
```

- **prefill 与 decode 是同一条通路**，只有“一次喂几个 token”不同（T = P 或 1）。
  这样 prefill 的摊销（同一份权重喂给多个 token）是真实测出来的，不是估的。
- 权重在 BRAM 里由 `.mem` 固化——这是 ASIC 里“权重刻进 ROM”在 FPGA 上的对应物。

## 3. 已验证的东西（xsim 实测，日志在 `results/`）

| 模块 | 测试 | 结果 |
|---|---|---|
| `gemm_row` | 确定性用例（权重全 1） | `[PASS] 16/16`，160 拍 |
| `gemm_row` | 随机对拍（3 token × 16 行 × K=32） | `[PASS] 48/48`，816 拍 |
| `norm_pow2` | 3 token × 128 维 | `[PASS] 48/48`，288 拍 |
| `softmax_row` | 4 行 × 32 元素 | `[PASS] 16/16`，272 拍 |
| `lcd_text` | 一帧时序 + 字模像素 | `[PASS] 16/16`（行 1056 拍、帧 554400 拍、DE 384000 像素） |
| `uart_tx/rx` | 自发自收 6 字节 | `[PASS] 5/5`（434 拍/位 = 115207 bps） |

Python 位精确参考模型（`tools/tessera/ref_int.py`）自检：

- 参数量 **393,728** ✓
- BFP 量化往返误差 **1.08%** ✓
- 确定性：两次运行 logits md5 一致 ✓
- 与 fp32 模型余弦 **1.0000**、8 步 argmax **8/8** 一致 ✓（权重来自 `trained.npz`）
- prefill(8) 与 prefill(4)+decode×4 **完全一致** ✓（KV/位置编码正确）
- 训练流程与数据见 [docs/60_train.md](docs/60_train.md)

## 4. 目录

```
CONTRACT.md          实现契约（模型 + 整数语义，Python 与 RTL 的唯一真值）
rtl/                 tess_pkg.svh（公共整数函数）· gemm_row · norm_pow2 · softmax_row
                     · rope · kv_cache · sched · lcd_text · uart_tx/rx · tess_top
                     · params.svh（Python 生成的 SH 与权重偏移）
tb/                  自检 testbench（每个都能单独跑）
tools/tessera/       ref_int.py（位精确参考）· quantize.py · export_mem.py
                     · gen_vectors.py · make_font.py · run_all.py
                     · train.py（字节级训练）· trained.npz（训练后的权重）
                     · data/tinyshakespeare.txt（1.06 MiB 英文语料）
mem/                 w.mem（393,728 行）· 19 个张量 · exp/silu/rope LUT · font.mem · prompt.mem
scripts/             仿真与综合脚本
results/             仿真日志、golden.json、自检报告
docs/                设计说明与验收报告
```

## 5. 跑起来

```powershell
# 1) 重新生成权重与 golden（可选，产物已在仓库里）
Start-Process -FilePath <python> -ArgumentList 'tools\tessera\run_all.py' -Wait

# 2) 单元仿真
pwsh -File scripts\sim.ps1

# 3) 综合
D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -source scripts\build.tcl
```

## 6. 已知限制（诚实清单）

1. **顺序执行、非流水**：每 8 个 MAC 花 3 拍（BRAM 同步读的 1 拍延迟），peak 只有 2.67 MAC/cycle；
   换来的是每个模块都能被逐字节验证。
2. **Pow2-RMSNorm 无 sqrt**：把 1/rms 近似成 2 的幂，误差约 1 LSB 量级，为的是让 Python 与 RTL 严格可对拍。
3. **softmax 的 exp 只覆盖 d ≤ 32**（d = max − s），d 更大直接记 0；分数经过 `>>2` 后 90% 被 sat8 压缩。
   这是随机权重模型的产物，真实训练过的权重不会这样。
4. **没有 PS**：不做 DMA/中断，输入靠 `mem/prompt.mem` 与 UART，输出靠 LCD 与 UART。
5. **BRAM 占用**：权重 ROM 229,888 B（int4 打包，28,736×64 bit）+ 激活 amem 61,440 B（7,680×64 bit）
   → 85.5/140 块 BRAM（61%）；加 ILA 需减 TMAX（`docs/20_verify.md` §4）。
6. **FFN 未扩容**：生产 FFN=320；`tess_pkg.FFN` 可配，但 FFN=448 会超出位平面 ROM 的 32,768 字
   悬崖（BRAM 超限，装不下），FFN=384 精度低于 v16 → 未采用（`docs/90_experiment_report.md` §10）。
   `w.mem` 字数 = (107,008 + 384·FFN)/8，上限 32,768 字 ⇔ FFN ≤ 404。
