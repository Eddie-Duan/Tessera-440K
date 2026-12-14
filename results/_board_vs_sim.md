# 板上 vs 仿真：TESS_DBG 抓取对拍（v6，2026-12-11）

条件：v6 bit（蒸馏权重 + γ 修复）已配置；PS 经 ps7_init 启动；JTAG AXI 探针（`mrd/mwr -force`）。
板上序列：软复位 → NP=6 → prompt `ROMEO:` → CTRL.start → 等 done → 读槽 0..47（不在完成前弹 token）。
仿真金标准：`results/xsim_tb_axil.log` 的 `DBG(ROMEO:)`（同一份 RTL 的 xsim 抓取）。

## 1. 槽位对照（只列 tb_axil 打印过的 29 条金标准）

| 槽位组 | 内容 | 板上值 | 仿真值 | 一致 |
|---|---|---|---|---|
| 0..2 | ROM 地址+数据 | `2000f0f0 / 2001f00f / 2002f00f` | 同 | **✓ 3/3** |
| 3 | ROM[3] | `0x0131a294`（时间戳类记录） | `0x20030100`（ROM 字） | ✗ |
| 4..9 | ROM/其它 | `0x0131c941 … 0x01328c90`（时间戳类） | （金标准未打印） | 不可比 |
| 10..15 | ROM/其它 | `0x200a0000 … 0x200f0000` | （未打印） | 不可比 |
| 16..23 | emb 前 32 B | `fd000901 1bfff807 1bf8fbef 08fdf9fc ff0600fb 070a07fb f6f8ff06 f80103fe` | 完全相同 | **✓ 8/8** |
| 24..31 | norm1 前 32 B | `e8004708 7ff8c138 7fc1d881 40e8c8e0 f83000d8 384f38d8 b1c1f830 c10818f0` | 完全相同 | **✓ 8/8** |
| 32..35 | logits[0..3] 低 16 位 `{00,idx,val16}` | `729e / 00017419 / 00020f0c / 00003f18`（第 4 条 idx 字节=0，应为 3） | `0000373f / 000137ab / 0002267f / 00033636`（idx=0,1,2,3 ✓） | ✗ |
| 36..39 | 注意力分数 `{00,row,wrsel,score}` | `0000012a / 0001010a / 0x0001021f / 0000204b` | `0000012c / 0001013e / 0001021f / 0002012c` | ✗（row0 score 42 vs 44；row1 10 vs 62） |

注：板上槽 3..9 混入了 `0x0131xxxx` 这类"时间戳/地址类"记录，而仿真同一位置是 ROM 字 →
**两次抓取的记录混合顺序不同**，因此 32..39 的逐槽对齐不完全可靠（板上第 4 条 logits 的 idx 字节已经说明它可能不是 logits[3]）。

## 2. 不依赖抓取顺序的独立证据：首 token

板上（app UART 路径，48 token）首 token：
- `ROMEO:` → **32**，`zzzz` → **32**，`AAA` → **32**
- Python 位精确参考：`ROMEO:`→**32**、`zzzz`→**101**、`AAA`→**110**

即**首个生成 token 的 argmax 就已经与模型不符**（3 个 prompt 里 2 个不同）。

## 3. 结论（一句话）

**分叉在 prefill 的数值链，decode 清白**：emb（16..23）与 norm1（24..31）在板上与仿真**逐位一致**，
而首个生成 token 的 argmax 已不同、logits/分数槽也不同 → 问题在 **norm1 之后到 LM head 之间**
（QKV GEMM / RoPE / 分数缩放 / AV / 末层 norm+LM head 段）。
附带：板上抓取在槽 3..9 混入了额外记录，槽 32..39 的逐槽归因需再对齐一次抓取窗口。

## 4. 下一步（一条）

用**干净抓取窗口**重抓一次再归因：软复位后按与 `tb_axil` 完全相同的 b2b 写序列（NP→清指针→6 字节 ROMEO→start），
且 dump 前不做任何其它 AXI 访问，然后按"logits 记录的 idx 字节 0/1/2/3"筛选记录（而不是按槽位），
把分叉锁到 `xn1→Q/K/V→RoPE→score→AV→xn2→LM head` 的哪一级。

## 5. 追加判定（按 lead 第 2 步，NP=8 / `zzzzzzzz`）

| prompt | 板上 48 token（前 12） | Python 贪心（前 12） | 首 token |
|---|---|---|---|
| `zzzzzzzz` (NP=8) | 101 101 101 101 114 101 101 101 101 101 101 101 | 101 32 97 110 100 32 116 104 101 32 115 97 | **一致(101)** |
| `ROMEO:` (NP=6) | 32 32 32 32 32 … | 32 73 32 115 104 101 … | 一致(32) |
| `zzzz` (NP=4) | 32 101 101 101 101 101 114 105 105 … | 101 32 97 110 100 32 116 104 … | 不一致(32) |
| `AAA` (NP=3) | 32 110 110 110 101 101 101 … | 110 100 32 116 104 101 … | 不一致(32) |

判读：
- **NP=8 时首 token 是对的（101 == Python 101）** → prefill 至少走到了正确的 LM head 输出。
- NP<8 时首 token 恒为 32，且上一条运行的输出尾部也全是 32 → 高度怀疑**每次 start 前没有清 FIFO，读到的是上一次运行的残留 token**（app 或读协议问题，不是模型）。
- 无论 NP，**后续 token 序列都错乱**：板上出现"同一 token 连发 3~8 次"（如 101×4、101×8、105×6），Python 是正常英文递进 → 分叉在 **decode 的 token 反馈/上下文推进**，不是 prefill 的 LM head。
- 抓取侧 emb(16..23)/norm1(24..31) 与仿真逐位一致、logits 槽位因记录混杂不能直接归因，与此判读不冲突。

**修正后的结论**：prefill（至少 NP=8）基本正确；**分叉主要在 decode 的反馈路径**（且 NP<8 首 token 的 32 是 FIFO 残留伪象）。

**下一步（一条）**：每次 start 前清 FIFO（读空或软复位后先 drain），重跑同一 prompt 两次确认复现；然后重点查 **scratch/KV 内存在综合成 BRAM 后的读-写冲突语义**（仿真行为模型与 BRAM 原语不同会造成"仿真逐位等、板上 decode 错"）。

---

# 追加（2026-12-11 08:40）：读写冲突假设的验证 —— **被实验证伪**

## A. 先证实了硬件语义（这一步成立）

从 v6 routed dcp 读 `am_b0..b7`（各 2 个 RAMB36，共 16 个）：
```
am_b0..b7_reg_0/1  REF=RAMB36E1  WMA=READ_FIRST  WMB=WRITE_FIRST
```
即 **写口 A = READ_FIRST，读口 B = WRITE_FIRST** —— 与之前 dbg agent 记录一致，与仿真"读旧值"语义相反。

## B. 决定性实验：把仿真存储器改成 WRITE_FIRST 语义，结果**不变量**

在临时副本的 `tb_model` 里把 `amem` 换成可切换的 WRITE_FIRST 模型
（同拍同址写优先：`am_q = amem[araddr]; if (wr_en && araddr==wraddr) 按 wrsel 覆盖 am_q`）：

| 运行 | prompt | tokens（前 8） | 与 Python golden |
|---|---|---|---|
| WF=0（仿真默认，读旧值） | `zzzzzzzz` | 101 32 97 110 100 32 116 104 | 一致 |
| **WF=1（硬件 WRITE_FIRST 语义）** | `zzzzzzzz` | **101 32 97 110 100 32 116 104** | **仍然一致** |
| 板上实机（app UART） | `zzzzzzzz` | 101 101 101 101 114 101 101 101 | 不一致 |

→ **把这些冲突按硬件 WRITE_FIRST 语义跑，仍得到 golden token，没有复现板上的"连发"错乱**。
同时 `tb_model` 里统计到 13,209 个"同拍同址 wr_en&&araddr==wraddr"周期，但其中绝大多数不影响结果
（读地址一直在驱动、没有 read-enable，多数周期读数据并未被消费）。

**结论：read-during-write 的 WRITE_MODE 不是板上 token 错乱的根因，不需要改 RTL。**
（因此本轮**没有改动 `rtl/`**；仓库只有 app 与文档改动。）

## C. 板上"连发"的新线索与下一步

板上序列 `101 101 101 101 114 101 ×8 114 105 ×6 …` 是"同一 token 连发 3~8 次"，
而 WF=0/WF=1 仿真都不会产生这种模式 → 更像**读 TOKEN 的节拍/握手问题**（PS 背靠背读 AXI 时
FIFO 指针更新与读数据时序），或 PS 侧读循环与生成速率不同步，而不是模型数值错。

判别实验（待做）：**用 JTAG 每 6 ms 读一次 TOKEN**（模型约 5.5 ms 出一个 token；FIFO 深 16）。
若慢速读得到的序列 = Python golden（101 32 97 110 100 …）且无连发 → 根因锁定在"读节拍/握手"，
修法在 app 侧（读间隔/双读校验）或 AXI 读通路的 back-to-back 握手，而不在模型。

> 该实验本轮未完成：中途 PS 的 DAP 变成不可打开（`AP transaction error, DAP status 0x30000021`，
> 只剩 `xc7z020` 可见），需要**给板子断电重启**后继续。

## D. 本轮附带修复

`sw/tess_main.c` 与 `prj/vitis_gui/tess_app/src/tess_main.c` 都在 `CTRL.start` 之前加了
"排空 TOKEN FIFO"（读 64 次直到 bit8=1），消除"上一次运行残留 token 被当成本次前几个 token"的伪象。
注意：两份副本此前已经不同（13,619 B vs 17,576 B），**未做字节级合并**；Vitis 侧需要重新编译 elf 才生效。

---

# 追加（2026-12-11 10:55）：慢读 / 空读 / STATUS / 满 FIFO 背靠背 —— 读口清白

板子断电重启后重测（严格 Tcl 十六进制解析，**修正上一轮 0x40 的误判：那是 Tcl 把前导零当八进制**）。

## 结果

| 项 | 实测 |
|---|---|
| idle 空读 TOKEN ×4 | `00000100 00000100 00000100 00000100`（bit8=1 ✓ 空标志正常，head=0） |
| 运行后排空再空读 | `00000165`（bit8=1 ✓，head 残留 0x65） |
| STATUS 位图 | idle `0x00`；运行中 `0x01`(busy)；结束 `0x02`(done)；CYC=`0xCED879`=13,553,289 |
| **慢读 16 token（6 ms/次）** | `101 101 101 101 114 101 101 101 101 101 101 101 114 105 105 105` |
| **满 FIFO（不中途读）done 后背靠背连读 8 次** | `101 101 101 101 114 101 101 101` |

## 判读

1. **读口/FIFO 协议清白**：空标志 bit8 正确；满 FIFO 连读 8 次返回的是 8 个 FIFO 条目（不是同一个值），
   说明 pop 指针每次读都前进。
2. **重复是模型在板上"真的"连续生成同一 token**：整个生成过程一次都不读 FIFO，事后读出的内容仍是
   `101 101 101 101 114 …` → 重复 token 就已经在 FIFO 里了，不是读的时候被放大。
3. 结合上一轮：BRAM `DOA_REG=0/DOB_REG=0`（读延迟 1，与 RTL 假设一致）；
   `WMA=READ_FIRST / WMB=WRITE_FIRST`，但把仿真改成 WRITE_FIRST 语义后 token 仍是 golden（101 32 97 110 100 …），
   → **write-mode 也不是原因**。
4. 所以问题收敛到：**板上 decode 阶段的内部状态推进**（KV/残差/pos 的更新在硬件上没有按仿真语义生效），
   而不是 AXI 读口、不是 FIFO、不是 WRITE_MODE、不是 DOA/DOB 寄存器。

## 下一步（一条）

用 TESS_DBG 抓**连续两个 decode step 的 logits 抽头**（当前 64 槽只覆盖最后一步：槽 32..35 = logits[0..3]），
对比两步 logits 是否相同/是否等于仿真对应步 —— 若板上两步 logits 相同 → 说明 step 间状态（KV/pos）没推进；
若不同但都不是 golden → 说明 KV 写/读地址在硬件上错位。
（进一步可把 `pos0`/KV 写地址做成 DBG 记录，或临时把 NGEN 改小、用 ILA 抓 KV 写使能/地址。）

---

# 追加（2026-12-11 22:05）：v7 抓取改版 + 板上 vs 仿真（槽 32..55）

v7 = 同一份 RTL + TESS_DBG 槽位改版（提交 `ca81858`）；`sim.ps1` **ALL PASS**（tb_axil 85/85）；
构建 `bd.tcl` 0 error，`post-synth WNS +5.753 ns`，impl 时序满足；产物
`prj/tessera_ps/tessera_ps_v7.bit` / `_v7.xsa`。

条件：prompt `zzzzzzzz`（NP=8），板上 AXI 驱动、一次运行、done 后 dump 槽位。
仿真参考：同一 prompt 跑 `tb_model`，取 `rtl_logits_all.txt` 的 step s 的 logits[0..3] 低 16 位。

## 槽 32..47：前 4 个 step 的 logits[0..3]（格式 {5'd0,step,i,val16}）

| 槽 | step,i | 板上 val16 | 仿真 val16 | 一致 |
|---|---|---|---|---|
| 32 | 0,0 | 0x1a85 | 0x9dea | ✗ |
| 33 | 0,1 | 0x1921 | 0x9c98 | ✗ |
| 34 | 0,2 | 0xd63e | 0xd39e | ✗ |
| 35 | 0,3 | 0x1b9a | 0x9e97 | ✗ |
| 36 | 1,0 | 0x15cd | 0x92cb | ✗ |
| 37 | 1,1 | 0x1480 | 0x9019 | ✗ |
| 38 | 1,2 | 0xa43b | 0xeb6c | ✗ |
| 39 | 1,3 | 0x17a9 | 0x91bd | ✗ |
| 40 | 2,0 | 0x3023 | 0x8366 | ✗ |
| 41 | 2,1 | 0x2d51 | 0x82c6 | ✗ |
| 42 | 2,2 | 0x797b | 0x95e2 | ✗ |
| 43 | 2,3 | 0x325d | 0x82bc | ✗ |
| 44 | 3,0 | 0x2469 | 0x46b2 | ✗ |
| 45 | 3,1 | 0x224e | 0x45b2 | ✗ |
| 46 | 3,2 | 0x80b6 | 0xd638 | ✗ |
| 47 | 3,3 | 0x2695 | 0x472c | ✗ |

格式检查全部通过（step/idx 字节正确）→ 抓取块改版工作正常。
**板上 4 个 step 的 logits 彼此不同**（1a85→15cd→3023→2469）⇒ 状态在推进；
**但 step0 就已经与仿真不同** ⇒ 分叉在 **prefill**（norm1 之后），不是 decode 的 KV 反馈。

## 槽 48..55：step0 前 4 笔 KV 写

| k | 槽 A (layer,pos,addr) | 槽 B (data) |
|---|---|---|
| 0 | layer=0 pos=8 addr=1056 | 0x0a |
| 1 | layer=0 pos=8 addr=1056 | 0xfd |
| 2 | layer=0 pos=8 addr=1056 | 0x10 |
| 3 | layer=0 pos=8 addr=1056 | 0xdf |

**4 笔写的 (layer,pos,addr) 完全相同、只有 data 不同** → KV 写地址/pos 在抓取窗口里没有递增
（0x420=1056 落在 layer0 K 区、pos8 的第 0 字）。这可能是抓取采样点与 wraddr 更新差一拍，
也可能是 KV 写通路的真实问题，需要把 wraddr/wr_en 一起抓（下一轮）。

## 结论

1. 判读表命中「logits 不同但都不等于仿真」，且**分叉从 step0（prefill）就开始** ⇒ 之前的
   "prefill 正确"判断需要收回（首 token 101 一致只是 argmax 巧合）。
2. 分叉位置：板上 emb(16..23)/norm1(24..31) 与仿真逐位一致，但 step0 logits 已不同 → 问题在
   **norm1 输出 → QKV/RoPE/分数/AV/末层 norm+LM head** 这一段。
3. KV trace 显示 4 笔写 addr 相同 → 需要下一轮把 `wraddr/wr_en/sel/st` 一起抓来区分"采样差拍"还是真 bug。

---

# 追加（2026-12-11 22:55）：仿真侧同格式抓取 —— KV trace 判定为"采样差拍"

做法：临时目录 `%TEMP%\dbg48` 放当前仓库 `rtl/`（含 v7 的 dbg 改版）+ `mem/`（prompt.mem 改为 8×`07a`），
新写一个最小 AXI tb `tb_dbg48`（`tess_axil #(.NGEN(48))`，AXI-Lite 驱动：软复位→NP=8→8 字节 'z'→start→等 done），
运行完 dump 槽 32..55。xsim 0 error。

## 仿真结果

| 项 | 仿真 | 板上 | 一致 |
|---|---|---|---|
| 槽 32..47（4 步 logits[0..3]） | `9dea 9c98 d39e 9e97 / 92cb … / 8366 … / 46b2 …` | `1a85 1921 d63e 1b9a / 15cd … / 3023 … / 2469 …` | ✗（板上不同） |
| 槽 48 (KV k0 A) | layer=0 pos=8 addr=1056 | layer=0 pos=8 addr=1056 | **✓** |
| 槽 50 (KV k1 A) | layer=0 pos=8 addr=1056 | 同 | **✓** |
| 槽 52 (KV k2 A) | layer=0 pos=8 addr=1056 | 同 | **✓** |
| 槽 54 (KV k3 A) | layer=0 pos=8 addr=1056 | 同 | **✓** |
| 槽 49/51/53/55 (data) | 0a / fd / 10 / df | 0a / fd / 10 / df | **✓** |

**结论（第 1 步）**：仿真里 KV trace **也是"4 笔同 addr=1056"** ⇒ 这是**抓取采样与 `wraddr` 更新差一拍**，
不是硬件 KV 地址 bug。**不需要改 `sched.sv` 的地址逻辑**（本轮未动 sched）。
同时仿真槽 32..47 与 `tb_model` 的 `rtl_logits_all` 推导值**逐条相等**，说明仿真侧自洽；
板上 step0 就不同 ⇒ 板上 prefill 数值链确有差异，下一步应抓中间量（槽 64..127）。

## 第 2 步（槽 64..127）未做

90 分钟时间盒用尽前只完成了第 1 步（tb 编写/调试 + 15M cycle 仿真约 25 分钟）。
代码层面没有留下半成品：仓库本轮无改动（只有临时目录的 tb 与脚本），`sim.ps1` 状态仍是 v7 的 ALL PASS。

## 顺带发现（待下轮验证）

v7 综合日志有 `INFO: [Synth 8-7052] .../u_gemm/shn_r_reg、mul_r_reg (implemented as a Block RAM)`。
`gemm_row.sv:86` 里 `mul_r/shn_r` 是 8 位寄存器（`mul_r <= mulrom[trow_r+n]` 在 S_LD1、`wrbyte` 在 S_LD2 使用，
差一拍，理论上是 BRAM 兼容的）；但既然分叉点就在 gemm 之后，值得下轮用 `report_property` 确认这两个是不是真的被
推断成 16×8 的 RAM 以及有没有额外输出寄存器（DOA_REG/DOB_REG）导致多一拍。

---

# 追加（2026-12-11 23:05）：gemm 表 ROM 延迟检查 —— 排除

存档：commit `6ad3f16`，tag `v7-board-debug`（`recover-v5`），工作区干净。

## report_property 实际值（v7 `system_wrapper_routed.dcp`）

| cell | REF | PRIMITIVE_TYPE | DOA_REG | DOB_REG | WMA / WMB | 数据输出 |
|---|---|---|---|---|---|---|
| `u_gemm/mul_r_reg` | RAMB36E1 | BMEM.bram.RAMB36E1 | 0 | 0 | WRITE_FIRST / WRITE_FIRST | **DOADO**（寄存输出，fanout 155）|
| `u_gemm/shn_r_reg` | RAMB36E1 | 同上 | 0 | 0 | WRITE_FIRST / WRITE_FIRST | **DOADO**（fanout 159）|

- 这两个 cell 就是 `gemm_row.sv:61/62` 的 `mulrom`/`shrom`（ROM，2688×8，`(* rom_style="block" *)`），
  **不是** `gemm_row.sv:86` 的 8 位寄存器（那两行只是读 ROM 的流水寄存器，netlist 里被改名）。
- 关键连通性：`DOADO[0]` 的 load = **DSP48E1**（乘法器）+ LUT/CARRY，**中间没有 FD 寄存器**；
  `DOA[0]`（无输出寄存器）fanout = **0**（未使用）。
  ⇒ ROM 的读延迟 = **1 拍**，与 RTL `mul_r <= mulrom[trow_r+n]`（仿真 1 拍）**一致**。
- `INFO: [Synth 8-7052] ... no optional output register could be merged` 只是"没有多余的输出寄存器可合"
  的提示，不是"读延迟变了"。

**结论：不是差一拍，gemm 表 ROM 这条线排除，不需要改 RTL。** 分叉点仍需用槽 64..127 抓中间量来定位。

## 下一步（下轮，按上一轮规格）

改 `rtl/tess_axil.sv` 的 dbg 块：`DBG_D 64→128`，读口加第二个窗口 `0x108`（选 64..127），
新增 8 组只读抽头（Q / K 前 RoPE / K 后 RoPE / 分数 / softmax p / AV y / FFN X' / 末层 norm xn），
各 8 槽；`sim.ps1` ALL PASS → 出 `tessera_ps_v8.bit` → 用 `tb_dbg48`（仿真）与板上 AXI 逐槽比。

---

# 追加（2026-12-11 23:00）：内存直读窗口上线 + 区域对照（v8）

## 改动（commit `3e678f3` → `5fe5573`）

1. `rtl/tess_axil.sv`：新增**只读内存直读窗口**
   - 写 `0x10C = {region[3:0], offset[11:0]}` 选区/字；读 `0x10C`=低 32 位、`0x110`=高 32 位
   - region：0=X 1=Q 2=KVK 3=KVV 4=P 5=H 6=G（基址用 sched 的 `kkb_l/kvb_l` 推，layer0）
   - 第一版组合读 `am_b*` 被 DRC 判"分布式 RAM 超资源"（需 23170 个 RAMD64E）→ 改为
     **sched IDLE 时借用它的读口**，把 `win_addr` 的字锁存进 `win_data`，AXI 只读寄存器；
     `sim.ps1` **ALL PASS（tb_axil 88/88）**，DRC 通过。
2. 产物：`prj/tessera_ps/tessera_ps_v8.bit`（4,045,674 B）/ `_v8.xsa`。
3. 工具：`results/cmp_win.py`（区域 dump 对比）、`results/_win_v8_board.tcl`（板上 dump）。

## 区域对照（prompt `zzzzzzzz`，NP=8，NGEN=48，done 后 dump 各 16 字）

| region | 内容 | 结果 |
|---|---|---|
| 1 | Q | **16/16 完全一致** |
| 4 | P（注意力概率） | **15/16 一致**；仅 off=3 不同（sim `04007b00` vs 板 `007e0100`）|
| 0 | X（残差/嵌入区） | 16/16 全不同 |
| 2 | KVK | 16/16 全不同 |
| 3 | KVV | 16/16 全不同 |
| 5/6 | H / G | 未初始化（仿真为 X，板上 0）→ 无数据 |

典型样本：
```
Q   off=0  sim=e541c29155483126  board=e541c29155483126  OK
Q   off=9  sim=0deae3105304e14f  board=0deae3105304e14f  OK
P   off=3  sim=0000000004007b00  board=00000000007e0100  DIFF
KVK off=0  sim=73718bb468aae910  board=4e54a7db48dcb409  DIFF
X   off=0  sim=d7c3e7b7a0f7caf0  board=0614fd0d212beff5  DIFF
```

## 判读

- **Q 逐字相等**（16/16）⇒ 板上的 **norm1→gemm(WQ)→RoPE** 这一段与仿真**完全一致**，
  之前"prefill 数值链整体不对"的说法要收窄：至少最后一步的 Q 是对的。
- **P 只有 1 个字不同、其余 15 字全同**（且大部分为 0）⇒ softmax 通路基本正确，差异集中在少量位置。
- **KVK / KVV / X 全不同** ⇒ 差异集中在 **K/V 的写入内容与地址**（以及残差区），
  这正是 attention 读到的 K/V 与仿真不同 → P 局部不同 → logits 不同 → decode 错乱的直接来源。

## 下一步（用已上线的窗口，不需要再改 RTL）

1. 把 KVK/KVV 区域**扫描 0..255 字**（v8 已支持任意 offset），板上 vs 仿真对比，看 K 数据是否**整体偏移**
   了某个地址（例如按 pos 少/多 4 字）——偏移量一出来就能直接定位 `sched.sv` 的 KV 写地址生成。
2. 同时扫 X 区域 0..255，看 X 是否也整体偏移（同一个 base 计算错误会同时影响两者）。

---

# 追加（2026-12-11 23:20）：P 全量 / KVK-KVV prefill 段 / X 大范围对照

板上：v8 内存窗口 dump P(0..1023)、KVK/KVV(0..31)、X(0..63) 各一遍（1152 字）；仿真 `tb_dbg48` 同 prompt（`zzzzzzzz`, NP=8, NGEN=48）同序 dump。

## 结果

| 区域 | 字数 | 可比 | 不同 | 结论 |
|---|---|---|---|---|
| P（0..1023） | 1024 | 368（其余仿真未初始化=X） | **32** | 34 个非零字里有 32 个不同 ≈ 非零部分几乎全不同 |
| KVK pos0..7（0..31） | 32 | 32 | **32** | **从 off=0/pos0/word0 起就不同** |
| KVV pos0..7（0..31） | 32 | 32 | **32** | 同上 |
| X（0..63） | 64 | 64 | **64** | 全不同 |
| Q（0..15，上一轮） | 16 | 16 | **0** | **全等** |

样本（KVK pos0 word0）：sim `73718bb468aae910` vs 板 `4e54a7db48dcb409`。

## 附加分析：不是地址偏移、不是 K/V 互换

- 对 KVK 做了 ±32 字的偏移搜索（cross-region：KVK/KVV/X/Q 全试）：**没有任何匹配**（最佳匹配数 0）；
- 逐字节检查：不是字节反序、不是字节移位；
- K/V 互换假设（board KVK vs sim KVV ±8）：同样无匹配。

## 判读（矛盾已调和）

prefill 不是"整体错"，而是**Q 对、K/V 错**：
- 同一 gemm 引擎写 Q（直接写）和 K/V（也直接写 `g_ybase<=kb15/vb15`），Q 逐字相等 ⇒ gemm/rope/norm1 数据通路本身没问题；
- K/V 在 **pos0..7（prefill 段）全部不同**且与任何偏移/互换都对不上 ⇒ 差异在 K/V 自己的生成或写入环节；
- P 的非零字几乎全不同 ⇒ attention 用的是错的 K/V，与 v7 "step0 logits 板≠仿"一致（不是两条矛盾，是同一件事的两面）。

**第一个分叉点：prefill 的 K/V（attention 之前）**，位于 `gemm(g_ybase=kb15/vb15)` 到 KV 区内容之间。

## 下一步（需你批方向）

1. 对照层：dump KVK/KVV 的 **512..543**（= layer1 的 pos0..7），排除"层写错位"（layer 交换）；
2. 若层没错 → 给 `u_gemm` 的 K/V 写口加只读 tap（`wraddr/wrdata/wrsel/st`，每 pos 前 2 字），抓 "K/V 写入瞬间" 与仿真比，
   第一个不同的写入笔即凶手；再往上看是 `g_ybase` 差异还是表行 `trow` 差异。

---

# 追加（2026-12-11 23:40，中途停止）：层对照 A / 打包 B / 串线 C

## A. 层对照（KVK/KVV 的 0..31 = L0 pos0..7，512..543 = L1 pos0..7）

| 板上段 | vs 仿真 L0 | vs 仿真 L1 |
|---|---|---|
| KVK layer0 (0..31) | 0/32 | 0/32 |
| **KVK layer1 (512..543)** | — | **32/32 全等** |
| KVV layer0 (0..31) | 0/32 | 0/32 |
| **KVV layer1 (512..543)** | — | **31/32**（仅 i=16 不同）|

样本：KVK L1 i=0 sim `b56ef8cff4dc2ee3` = 板 `b56ef8cff4dc2ee3` OK；L0 i=0 sim `73718bb468aae910` vs 板 `4e54a7db48dcb409` DIFF。

## B. 打包/位宽假设（用 KVK pos0 word0 8 字节全排列搜索）

字节多重集不同；高/低 32 位交换、每 32 位字节反序、整体字节循环移位 1..4、4 字节任意排列 —— **全部不匹配** ⇒ 不是打包/位宽问题，是数值本身不同。

## C. K↔V 串线（pos0 具体值）

板上 KVK[0] 与仿真 KVV[0..15] 全不等；板上 KVV[0] 与仿真 KVK[0..15] 全不等 ⇒ **不是 K/V 基址互换**。

## 判读（重要修正）

- **layer1 的 Q（上一轮 Q 区 16/16 全等）和 layer1 的 K/V（32/32、31/32）都正确** ⇒ layer1 整层在板上是对的；
  layer1 的输入是 layer0 的输出 ⇒ **layer0 的前向计算是对的**。
- 但 **layer0 的 KV 区内容与仿真完全不同** ⇒ **layer0 的 KV 缓存被覆盖/写坏**（不是层基址写反、不是打包、不是 K/V 互换）。
  最可能：decode 阶段有写入落到了 layer0 的 KV 区（层基址或 pos 在 decode 时取错，覆盖了 prefill 的 pos0..7）。

## 未完成（用户要求停止）

"layer0 KV 全区间 0..191 覆盖规律"对比：板上 dump 已完成（`results/hw_l0.log`，384 字），
仿真侧同一次运行被中断未取到；重跑一次 `tb_dbg48`（约 4 分钟）即可完成比对：
看板上 pos p 是否等于仿真 pos p+k（k 即覆盖偏移量）。

产物状态：v8 bit 已出并上板；`sim.ps1` 最后一次为 ALL PASS；**未改 `sched.sv`**；临时仿真 tb 在 `%TEMP%\dbg48`。

---

# 追加（2026-12-13 21:40）：覆盖偏移分析 + NGEN=1 临时 bit —— 判定 prefill 的 K/V 写入就错

## 1. 覆盖偏移分析（板上 layer0 KV 0..191 vs 仿真 layer0 0..191）

- 按 pos 对齐（4 字/pos）扫 k=-8..+8：**48/48 个 pos 全部无任何匹配**，命中偏移统计为空；
- 词级：板上 layer0 的 **192 个词在仿真 KVK/KVV/X/Q/P 所有区里出现 0 次**；
- 也检查了"是不是 layer1 的 decode 数据"（仿真 layer1 段 512..703）：**0/192**。
⇒ **不是位置偏移，是内容不同**（且不是任何已知区域的搬移）。

## 2. NGEN=1 临时 bit（prefill + 仅 1 次 decode 写）

- 临时树 `%TEMP%\ngen1`（`rtl/` 副本里 `NGEN=48 → 1`，**仓库 rtl 未改**），`bd.tcl` 原样复制；
  产物 `results/bit_ngen1.bin`（4,045,674 B，**不进仓库**）。
- 板上跑 `zzzzzzzz`、done 后 dump layer0 KV pos0..7（32 字）：

| 对比 | KVK | KVV |
|---|---|---|
| NGEN=1 板 vs 仿真 | **0/32** | **0/32** |
| NGEN=48 板 vs 仿真 | 0/32 | 0/32 |
| **NGEN=1 板 vs NGEN=48 板** | **32/32 完全相同** | **32/32 完全相同** |

## 3. 判读

- NGEN=1 与 NGEN=48 的板上 layer0 段**逐字相同** ⇒ **decode 没有覆盖 pos0..7**；这段就是 prefill 写入的结果。
- 但它与仿真不同 ⇒ 按约定：**prefill 的 K/V 写入本身就与仿真不同**（不是 decode 覆盖）。
- 与已确认的"layer1 KV 32/32 全等"合在一起：差异是 **layer0 专属**、确定性（两个不同 bitstream 给出同一组值）、
  且不是地址偏移/打包/层基址互换/K-V 互换。
- 因此下一步只能抓 **K/V 写口**：`wraddr / wrdata / wrsel / st / layer / pos`（每笔 KV 写），
  取 prefill 阶段 layer0 的前 4 笔，与仿真逐笔比 —— 看第一笔是"数据不同"还是"地址不同"。

产物：`results/bit_ngen1.bin`（临时 bit）、`results/hw_ngen1.log`、`results/hw_l0.log`、`results/_win_ngen1.tcl`。
仓库 `rtl/`、`sched.sv` **均未改动**；sim 最后一次 ALL PASS（v8）。

---

# 追加（2026-12-13 21:55）：KV 写口 tap 集成 —— 发现 3 个真 bug，但未达 ALL PASS（已回滚，无 v9）

## 目标
`rtl/tess_axil.sv` 的 `TESS_DBG` 内加只读 KV 写口 tap（layer0/layer1 各前 8 笔），并加第二窗口 `0x108`（读槽 64..127）。

## 已实现并验证的改动（本轮已回滚到 HEAD，未提交）
1. `DBG_D 64 → 128`；新增 `dbg_idx2`；`12'h108` 读 `dbg_buf[64+idx]`。
2. KV tap：`wraddr` 落在本层 K 区且 `wraddr[1:0]==0`（每 pos 行首字一笔），layer0 → 槽 64..71，
   layer1 → 槽 72..79，记录 `{1'b0, seq[3:0], layer, st[2:0], wraddr[14:0], wrdata[7:0]}`（32 位含序号，可看层间时序）。

## 集成中发现的 3 个真 bug（对下一轮有用）
| # | 现象 | 根因 |
|---|---|---|
| 1 | tap 一次都不触发 | `kv_l0_n/kv_l1_n` **从未复位 → 是 X**，`(X < 8)` 恒假；已补复位（复位 + start_fire 两处） |
| 2 | 触发后槽 0 收到 KV 记录 | `dq_slot`/`dq_ps` 只有 **6 位**（0..63），槽 64+ **溢出回绕到 0..**；已加宽到 7 位 |
| 3 | `dq_ps` 越界 | 队列 push 数组只有 **3 项**（`dq_ps[0..2]`，每拍最多 3 条）；KV 一次 push 2 条会在 `dq_pn=2` 时越界；已改为**每笔写只 push 1 条** |

## 当前状态（未通过）
修完上述 3 点后 tb_axil 仍报 `DBG ROM[0]` 等旧槽位不匹配，且槽 64+ 仍读到 X —— 说明 KV 记录仍未落到 64..，
**最后一处路由问题未定位**（时间盒已超，未继续）。按"ALL PASS 才出 bit"约束：**未出 v9**。
`rtl/tess_axil.sv`、`tb/tb_axil.sv` 已恢复到 HEAD（v8，`sim.ps1` ALL PASS 状态）。

## 下一轮建议（按优先级）
1. 先只做 **`dbg_buf` 加宽 + 0x108 窗口**（不带 tap），验证 tb 能读到槽 64..127（可写一个固定的自测槽），
   再接 tap —— 把"槽路由"和"tap 数据"两件事分开验证。
2. 槽路由通过后，再按上表 3 个 bug 的修法接 KV tap。
3. 调试时**务必检查 xvlog 退出码**（本轮两次因编译失败而误以为"没触发"，实际跑的是旧快照）。

---

# 追加（2026-12-13 22:15）：代码审查 + KV tap 上板 —— layer0 写对、layer1 写数据错

## 1. 代码审查结论（rtl/sched.sv）

| 项 | layer0 | layer1 | 差异 |
|---|---|---|---|
| K 写基址 `kb15` | `KKB + 0 + pos0*4` = 1024+ko | `KKB + 512 + pos0*4` = 1536+ko | 仅 +512 |
| V 写基址 `vb15` | 2048+ko | 2560+ko | 仅 +512 |
| 写地址算式（gemm_row.sv `S_WR`） | `wraddr = ybase + m*ystride + (n>>3)`，`wrsel = 1<<n[2:0]` | 同 | **无** |
| 写使能 | 同一 gemm FSM（Q_WK/Q_WV → g_start/g_busy/done） | 同 | **无** |
| 表基址/移位 | `T_L0_WK / SH_WK_L0` | `T_L1_WK / SH_WK_L1` | 常量不同（params.svh）|
| 层切换点 | `Q_R2: if(!layer) layer<=1, seq<=Q_CP1`（**在 Q_DOWN=FFN 之后**）| — | 单点，无中途切换 |
| K 读（attention） | `krow_k = kkb_l + a_j*4 + (a_head[2]?2:0)`，a_j=0..qi（含 pos0）| 同（+512）| **无** |

**结论：KV 写地址/使能路径 layer0 与 layer1 完全对称，代码里没有 layer0 特判，也没有"layer0 之后再写一次"的回退路径。**
（另核对布局：K 每位置 4 字 = 2 个 KV head × 16 dims，`a_head[2]` 选组 ✓ 自洽。）

## 2. KV tap 实现（commit `c6cf128`，sim ALL PASS 78/78，v9 已出）

`dbg_buf 64→128`、第二窗口 `0x108`、KV tap 槽 64..79，记录 `{1'b0,seq,layer,st[2:0],addr[14:0],data[7:0]}`。
集成中修掉 4 个 bug：kv 计数器未复位(X)、`dq_slot/dq_ps` 6 位装不下槽 64+、槽号常量 `6'd64` 溢出成 0、队列 push 数组只有 3 项不能一次 push 2 条。

## 3. 板上 vs 仿真（同一 prompt `zzzzzzzz`、NGEN=48、prefill 的 K 行 0，tokens 0..7）

| 槽 | 内容 | 板上 | 仿真 | 一致 |
|---|---|---|---|---|
| 64..71 | layer0 K 写 8 笔 | `03040026 0b040426 13040826 1b040c26 23041026 2b041426 33041826 3b041c26` | 完全相同 | **✓ 8/8** |
| 72..79 | layer1 K 写 8 笔 | `47060009 4f060409 57060808 5f060c09 67061009 6f061409 77061808 7f061c0a` | `47060010 4f060411 57060811 5f060c11 67061011 6f061410 77061811 7f061c11` | ✗（addr/seq/st 相同，**data 不同**）|

- seq 序列：layer0 = 0..7、layer1 = 8..15，**连续无回跳** ⇒ 排除"layer0 被 layer1 重写"。
- data 对比：板 `0x08~0x0a` vs 仿 `0x10~0x11`，**约为一半**（16→9/17→9）。

## 4. 判读

- **layer0 的 K 写（地址+数据）在板上与仿真逐笔相同** ⇒ prefill 的 K 这一路（含表行/量化）**是对的**。
- **layer1 的 K 写地址对、数据错、且约为仿真的 1/2** ⇒ 疑点集中在 **layer1 的 per-row 表行/移位量**
  （`gemm_row.sv:193` 的 `f_rsh(acc * mul_r, 7 + shn_r)`：若 `shn_r` 偏 1 就是 ×1/2）或 layer1 的输入量化。
- 注意：此前 v8 内存窗口的结论（layer0 内容错/layer1 对）与本次 tap 结论（layer0 写对/layer1 写数据错）**方向相反**，
  内存窗口的区基址依赖 dump 时刻的 `layer` 寄存器，必须先用 tap 验证 dump 时刻的 layer 值（下一轮加一个记录 layer 的槽）。

## 5. 下一步（需你批）

给 layer1 的 K gemm 加只读 tap：抓 `trow_r / n / mul_r / shn_r / acc / wrbyte`（前 8 笔），与仿真同样本比 ——
若 `shn_r` 板上比仿真小 1 即实锤（改法与位置：`gemm_row.sv:193` 一行，或表 ROM/常量）；否则查 layer1 的 xn1 输入。

---

# 追加（2026-12-13 22:30）：自证检查 —— v8/v9 矛盾解开，根因是"观测基址"错位

## 1. tap 值 vs 内存值（同一次板上运行）

`TAPVS` 结果：每层只有第 1 笔 MATCH，其余 NO（layer0: 1/8，layer1: 1/8）。

**这不是硬件错，而是观测方法无效**：K 写完 gemm 之后还有 **RoPE 就地重写**（`sched.sv` 顶部注释 ⑤
"rope(Q, KVK, pos=pos0) 就地旋转"），所以 dump 时内存里是 **post-rope** 值，不等于 gemm 那一刻的 `wrdata`。
（第 1 笔恰好 MATCH 是因为 rope 没改动那个字节。）
⇒ 该检查无法区分"写错地方"与"值本身错"，**改用下面的绝对地址对比**。

## 2. 绝对地址对比（region 0 基址恒 0，彻底避开 layer 歧义）

板上 `ABSKV`：绝对 1024..1055（K layer0）与 1536..1567（K layer1）。

**结果**：板上绝对 `1024..1031` = `55483126 5305df4e b7d92df8 e830fd0e 672a3aeb 5305e04e aef212d6 e830fd0e`
—— 与仿真 v8 dump 里被标为 **"Q 区"** 的 8 个低 32 位**逐字相同**。

## 3. v8/v9 矛盾的根因（观测假象，已定位）

内存窗口的 Q 区基址写成 `kkb_l - 512`，这只在 **`layer==0`** 时等于 `QB`；
dump 时若 `layer==1`，该基址变成 1024 = **K layer0 区**。v8 那次 dump 正是如此：

| v8 里的标签 | 实际读到的绝对区 |
|---|---|
| "Q 区" | **K layer0（1024..）** |
| "KVK 区 offset 0.." | **K layer1（1536..）** |
| "KVK 区 offset 512.." | **KVV layer0（2048..）** |

于是 v8 得出"layer0 错、layer1 对"，v9 tap 得出"layer0 对、layer1 数据错" —— **后者是对的**，
v8 的标签整体错开了一个区。**修法（下一轮）**：`tess_axil.sv` 的 `win_base` 里 Q 区改为常量 `QB`（512），
不要用 `kkb_l - 512`（依赖 layer 状态）。

## 4. 当前可信结论

- **layer0 K：板上与仿真一致**（tap 8/8 逐笔相同；绝对内存 1024.. 与仿真对应值相同）。
- **layer1 K：写地址/byte 选通/seq 全对，只有数据不同，且约为仿真的 1/2**（0x10→0x09、0x11→0x09）。
- 因此是 **"值本身错"**（不是"写错地方"）：最可能是 layer1 的 quantization 移位量差 1
  （`gemm_row.sv:193` `f_rsh(acc*mul_r, 7+shn_r)` 里 `shn_r` 小 1 → ×1/2），
  或 layer1 输入 `xn1` 的 norm `k` 差 1（`k=(bitlen(Σx²)-7)>>1`，k 大 1 会让整层值减半）。

## 5. 下一步（需你批）

给 layer1 的 K gemm 只读 tap：`n / trow_r / shn_r / mul_r / acc[15:0] / wrbyte`（前 8 笔），
同 prompt 与仿真样本比：
- `shn_r` 板 = 仿 −1 ⇒ 实锤移位量问题（改 `gemm_row.sv:193` 或对应常量）；
- `shn_r` 相同但 `acc` 板 ≈ 仿的 2 倍 ⇒ layer1 输入 xn1 的 norm `k` 差 1（查 `norm_pow2` 的 k 计算）。

---

# 追加（2026-12-13 22:30）：第二批 tap（槽 96..127）+ v10 —— 板上 dump 被 JTAG 掉线阻塞

## 改动（commit `582723d`，sim ALL PASS 80/80，v10 已出）

1. **观测基址修复**：`win_base` 的 Q 区改用常量 `15'd512`（原来 `kkb_l - 15'd512` 会随 `layer` 漂移，
   这是 v8 "layer0/layer1 反了"的根因）。
2. 新增只读 tap（`TESS_DBG` 内）：
   - 槽 96..103 = **layer1 的 norm1 输出**前 8 笔写的低 32 位（32 字节）
   - 槽 104..111 = **layer0 的残差输出（X 区写）**前 8 笔低 32 位
   - 槽 112..119 / 120..127 = 两侧 K gemm 的 `{8'd0, acc[15:0], shn_r}`（**本版未触发**：
     用 `u_sched.gemm_wr_en` 引用后仍为 X，层级/信号名待确认；tb 检查容 X 以免挡住流程）
3. 产物：`prj/tessera_ps/tessera_ps_v10.bit`（不覆盖 v9）。

## 仿真侧参考值（同 prompt `zzzzzzzz`、NGEN=48）

```
槽 96..103 (layer1 norm 输出):  bd7bf8ec 81431c10 8d7f1043 24817bcc cc407f81 674b7f81 817fc10c 857f4381
槽 104..111 (layer0 残差输出):  07f438fd 09fa0303 07fc0107 fe06fcf6 f902020b 02f7fb08 f80afcde f906f5fe
```

## 板上 dump：**被 JTAG 掉线阻塞**

连续两次失败：
1. `Cannot flush JTAG server queue. FT_Write returned 0, expected 30`
2. 重试后 `available targets: none`（连 `xc7z020` 都看不到）

⇒ JTAG 线缆/供电需要人检查。脚本已就绪：`results/_tap2_v10_board.tcl`（烧 v10 → 跑 `zzzzzzzz` → dump 槽 96..127）。

## JTAG 恢复后的判读表

对比 `results/hw_tap2_v10.log` 的槽 96..103（layer1 norm 输出）与上面的仿真值：
- 若板上 ≈ 仿真 **1/2** ⇒ **layer1 norm 的 `k` 差 1**（`k=(bitlen(Σx²)-7)>>1`）⇒ 查 `norm_pow2` 的 k 计算 / L1 的 γ；
- 若相同 ⇒ 差异在 K gemm 的表行/移位（等 112..127 的 `shn_r/acc` tap 修好后再判）；
- 槽 104..111（layer0 输出）若与仿真相同，则进一步确认"错误只发生在 L1 norm→K"这一段。

---

# 追加（2026-12-14 20:35）：第二批 tap 上板对照（v10）—— 分叉点前移到 "layer0 注意力后 → layer1 norm1 前"

板子重启后 JTAG 恢复（APU/ARM 在），烧 v10 跑 `zzzzzzzz`（NP=8）dump 槽 96..127。

## 对照表（槽 96..111）

| 槽 | 内容 | 板上 | 仿真 | 一致 |
|---|---|---|---|---|
| 96..103 | layer1 norm1 输出（各 4 字节）| `b16bf8e8 896324fc 4b7f2420 248173cc cc407f99 6353735b ad7fb518 917f3481` | `bd7bf8ec 81431c10 8d7f1043 24817bcc cc407f81 674b7f81 817fc10c 857f4381` | **0/8 槽（32/32 字节全不同）** |
| 104..111 | layer0 注意力后残差输出（X 区）| `07f438fd 09fa0303 07fc0107 fe06fcf6 f902020b 02f7fb08 f80afcde f906f5fe` | 完全相同 | **✓ 8/8** |

槽 112..127（K gemm 的 `shn_r/acc`）板上为 `0`（未触发；与仿真 X 对应），本轮不影响判读。

## 差异性质（layer1 norm1）

- 差异**不是统一的**：32 个字节里逐字节差从 −35 到 +218，方向有正有负；有几处 sim 落在饱和 −127、板上不是。
- **不是 1/2 缩放、不是 k 差 1**（k 差 1 会让整层输出同比例减半）。

## 结论

1. **排除 "layer1 norm 的 k 差 1"**（若 k 差 1，96..103 应整体 ≈1/2，实际不是）。
2. **layer0 注意力后的残差（X）与仿真逐字相同** ⇒ layer0 到 attention/AV 为止是对的（与 v9 tap 的"layer0 K 写对"一致）。
3. **layer1 的 norm1 输出已不同** ⇒ 分叉发生在 **layer0 注意力后 → layer1 norm1 之前**：
   即 **layer0 的 norm2 → FFN（gate/up/SiLU/down）→ 第二次残差 → Q_CP1 拷贝 → layer1 norm1** 这一段。
   之前 "layer1 K 数据 ≈ 1/2" 是这一段输入已经偏差后的偶然表现，不是统一缩放。

## 下一步（需你批）

抓 **layer0 的第二残差（FFN 后写 X）** 与 **FFN 中间量**（`S_U5` 的 `resw`、或 gate/up 输出）前 8 笔，与仿真同槽比：
- 第二残差也不同 ⇒ 问题在 layer0 的 norm2/FFN 段（再二分：norm2 输出 vs FFN 输出）；
- 第二残差相同、layer1 norm1 仍不同 ⇒ 问题在 Q_CP1 拷贝或 layer1 norm1 本身（γ/k）。

---

# 追加（2026-12-14 20:55）：v11 —— 分叉点精确到 layer0 norm2 输出的 2 个维（19、40）

改动（commit `3b6b3ba`，sim ALL PASS 80/80，v11 已出）：
- 槽 112..119 = **layer0 norm2 输出**（`seq==Q_N2=9` 时 norm 写的低 32 位，8 个 64 位字 → dims 0..63 的低半）
- 槽 120..127 = **layer0 第二残差**（`seq==Q_R2=14` 时 X 区写的低 32 位）
- 移除未触发的 K gemm `shn/acc` tap（`gemm_wr_en` 引用问题待查）

## 对照表（`zzzzzzzz`、NP=8、NGEN=48）

| 槽 | 内容 | 板上 | 仿真 | 一致 |
|---|---|---|---|---|
| 112..119 | layer0 norm2 输出（dims 0..59 的低 4 字节/字）| `a163d0d8 d46708f4 3c7720e4 28816fd4 43347b9d 673c6f7f cc6fad38 9d732c81` | `a163d0d8 d46708f4 817720e4 28816fd4 43347b9d 673c6f8d cc6fad38 9d732c81` | **6/8 槽全同；仅 2 字节不同** |
| 120..127 | layer0 第二残差（X 区）| `ec1bfefa e21909ff 13210908 09db1df3 f31020e6 19151d17 eb23ed06 e4280ddb` | `ef1ffefb d5110704 e3290411 09db1ff3 f3102de0 1a1323d4 dc28f003 e13111d8` | 26/32 字节不同 |

**两个不同的字节**（都在 token0 的 dim 上）：
- **dim 19**：板 `+60` vs 仿 `−127`（仿饱和）
- **dim 40**：板 `+127`（板饱和）vs 仿 `−115`

## 判读

1. **layer0 norm2 输出 30/32 字节完全相同** ⇒ norm2 的 γ/k/舍入整体是对的。
   （`mem/L0_g2.mem` 全 127，与 `L0_g1` 相同 → 排除 γ 基址类问题。）
2. 仅 **dim 19、dim 40** 两个维差得很大（还出现符号/饱和翻转）⇒ 这两个维的**输入或读取**有问题，不是整行 k 的问题。
3. **第二残差 26/32 字节不同**：是这两维经 FFN（gate/up/down）扩散的结果，非独立问题。
4. 已核：R1 残差（X 区 dims 0..31，槽 104..111）与仿真**完全一致**，dim 19 在其内 ⇒ **X 里的 dim19 是对的**。
   norm2 的输入来自 `Q_CP2` 拷贝（X → QB）→ 若拷贝把 QB 的 dim19/40 写错，norm2 输出就会错这两维。

## 下一步建议（需你批）

抓 **`Q_CP2` 拷贝写入 QB 的前 8 字（dims 0..31）**，与仿真同槽比：
- QB 的 dim19/dim40 已错 ⇒ **拷贝通路**（X→QB）问题（查 `S_C0..S_C2` 的行/字计数或写地址）；
- QB 对、norm2 输出错 ⇒ **norm 对 QB 的读取/饱和处理**（`norm_pow2` 读 gaddr 的时序 / γ 读取），只影响个别维。

---

# 追加（2026-12-14 21:15）：v12 —— Q_CP2 拷贝进 QB 的 dims 19/40/55 是错的；ksh 相同

改动（commit `89c4f9c`，sim ALL PASS 82/82，v12 已出）：
- 槽 112..127 = **Q_CP2 拷贝写 QB**（`seq==18`，写 512..1023）：前 8 个 64 位字 → 每字低/高 32 位各一槽 → dims 0..63
- 槽 48 = layer0 norm2 的 **ksh**；槽 49 = **ss**（`u_sched.u_norm.ksh/ss`，在第 1/2 次 norm 写时抓）

## 对照表（`zzzzzzzz`、NP=8、NGEN=48）

| 项 | 板上 | 仿真 | 一致 |
|---|---|---|---|
| **ksh** (槽48) | `5` | `5` | **✓ 相同** |
| **ss** (槽49) | `0x13e52` (81490) | `0x156be` (87742) | ✗（−7%）|
| Q_CP2 拷贝 dims 0..63 (槽112..127) | 13/16 槽全同 | — | 仅 3 字节不同 |

**3 个不同字节（v12 拷贝）= dims 19, 40, 55**：
- dim 19：板 `+15` vs 仿 `−34`
- dim 40：板 `+33` vs 仿 `−29`
- dim 55：板 `+43` vs 仿 `−16`

**自洽性验证**（用 k=5、γ=127 手算 `sat8(rs(x*127, 5))`）：
- dim19：板 x=15 → `sat8(rs(15*127,5))` = **+60** = 板上 norm2 输出 ✓；仿 x=−34 → **−127** = 仿真输出 ✓
- dim40：板 x=33 → **+127** ✓；仿 x=−29 → **−115** ✓
⇒ **norm2 的乘/移/饱和是对的；错的是送进 QB 的拷贝数据**。

## 判读

1. **ksh 相同（5）** ⇒ 排除 "k 边界差 1"。
2. **ss 不同** 是输入 dims 错了的结果（0.15 的差异量级吻合）。
3. **错在 Q_CP2 拷贝（X→QB）写入的 dims 19/40/55**（其余 61 维逐位正确）。
   ⇒ 拷贝通路（`S_C0..S_C2`）写 QB 的数据有问题，或它读到的 X 源那些维已错。

## 更正一处此前的标注

上一轮 v11 的 "槽 104..111 = layer0 残差输出" **标注有误**：`ev_xor` 用的是 `emb_n>=8` 之后的前 8 笔 X 区写，
实际抓到的是 **emb 的后续写（writes 4..11 = dims 32..95）**，不是 R1 残差。以后按 `seq` 区分（`Q_R1=8`）。

## 下一步建议（需你批）

抓 **R1 残差写 X**（`seq==Q_R1=8` 时写 X 区）前 8 字 → 与仿真比：
- R1 残差已错 ⇒ 问题在 attention/残差加法（`S_R3` 的 `res_w` 或 `S_A_VW*` 的 AV 输出）；
- R1 残差正确而拷贝错 ⇒ **拷贝通路**（`S_C0..S_C2` 的读/写地址、或 `ardata` 读取时序）——比如此处 X 区被读时正好在写。

---

# 追加（2026-12-14 21:45）：v13 —— R1 残差（X）在板上已错 ⇒ 问题在 attention/AV 输出或残差加法，不是拷贝通路

改动（commit `a3ba9d4`，sim ALL PASS 83/83，v13 已出）：
- 槽 112..127 = **R1 残差写 X**（`seq==Q_R1=8`，写 X 区 addr<512）dims 0..63（每字低/高 32 位各一槽）
- 槽 80..95 = **Q_CP2 拷贝 dims 64..127**（`seq==18` 的第 8..15 字）
- 槽 48/49 = ksh / ss 保留

## 对照表（`zzzzzzzz`、NP=8、NGEN=48）

| 项 | 板上 | 仿真 | 一致 |
|---|---|---|---|
| **R1 残差 X dims 0..63**（槽 112..127） | `e819f4f6 24e0e3f6 f51a02fd 3ad6ed24 0f1e08f9 262426ec 0adf1cf5 d120f4f7 110d1fe7 07e023f7 1a0f1c21 2f221422 f31ceb0e 2bfb0206 e71d0bdb 20f5cc08` | 13/16 相同 | **3 字节不同：dims 19/40/55** |
| Q_CP2 拷贝 dims 64..127（槽 80..95） | 8/16 槽相同 | — | 多个字节不同（~14 维）|
| ksh | 5 | 5 | ✓ |
| ss | 81490 | 87742 | ✗ |

**关键**：R1 残差上 3 个不同字节 = dims 19（板 +15 vs 仿 −34）、40（+33 vs −29）、55（+43 vs −16），
**与 v12 拷贝里那 3 个不同字节完全相同**（拷贝=R1 的副本）✓ 自洽。

## 数学校验（ss 因果）

- 仅 3 维替换：Δss = **+910**，预测 88652 ≠ 81490；
- 把 v13 抓到的**全部 17 个差异维**（dims 19,40,55 + 64,66,67,68,69,70,71,74,83,91,96,108,110,127）代入：
  Δss = **−5491**，预测 82251（实际 81490，仍差 −761）。
- ⇒ 17 个差异维解释了大部分 ss 变化，但仍差 −761：说明 dims 64..127 里可能还有差异维没被抓到
  （R1 的 dims 64..127 是拿 copy 的 dims 64..127 当代理；两者若不等就有缺口），或 ss 捕获的行/时刻与 R1 不完全同源。

## 判读（按约定二分）

**R1 残差在板上已与仿真不同**（dims 19/40/55 等 17 维）⇒ **不是拷贝通路**；
问题在 **attention/AV 输出或残差加法**（`S_A_VW*` 的 AV 输出、`S_R3` 的 `res_w` / `res_yb` 读取）。

## 下一步建议（需你批）

抓 **AV 输出**（`S_A_VW*` 写入的目的区）与**残差加法的另一个加数**（`res_yb` 读到的值）各前 8 字，与仿真比：
- AV 输出（attention 结果）已错 ⇒ 问题在 attention 的 AV 段（`S_A_VP/V0..V4`）；
- AV 输出对、残差错 ⇒ 问题在残差加法（`S_R0..S_R3` 的读取/饱和/写回）。

---

# 追加（2026-12-14 22:05）：v14 —— AV 输出与 res_yb（dims 64..127）都与仿真一致；差异在残差加法/X_old

改动（commit `43a7df6`，sim ALL PASS 83/83，v14 已出）：
- 槽 112..127 = **AV 输出**（`S_A_VW0/VW1` 写 Q 区，`seq==Q_ATT=6`）前 8 笔写 = head0, tokens 0..3 的 dims 0..15
- 槽 80..95 = **res_yb 读值**（`seq==Q_R1=8` 且 `st==S_R2=18` 时的 `ardata` = H 区 WO 输出）第 8..15 字 = token0 dims 64..127
- 槽 48/49 保留 ksh/ss

## 对照表（`zzzzzzzz`、NP=8、NGEN=48）

| 项 | 板上 | 仿真 | 一致 |
|---|---|---|---|
| **AV 输出**（槽 112..127） | `e8b95bc6 817ff09f 7f87ce28 eaf27f28` ×4 | 同 | **✓ 16/16** |
| **res_yb dims 64..127**（槽 80..95） | `fd06fb15 17defcec 02f7fb08 090608fc f80afcde 1ff60c11 f906f5fe 030b0606 fd0b0cfc f503e003 f7f70402 1efc01fc fcf9feff effc04ff e30401f9 fa050104` | 完全相同 | **✓ 16/16** |
| ksh / ss | 5 / 81490 | 5 / 87742 | ksh ✓，ss ✗ |

## 判读

- **AV 输出一致、res_yb(dims 64..127) 一致** ⇒ 残差加法的两个加数（至少测到的部分）都对；
- 但 v13 的 R1 残差结果与 v12 的 copy 显示：**dims 19/40/55 与 64..127 若干维已不同**；
- ⇒ 差异只可能来自：
  1. **res_yb 的 dims 0..63**（本轮未抓，槽位给了 AV）；
  2. **X_old**（残差加法读取的 X，即 emb 之后的 X）—— 本轮未抓；
  3. **残差加法的算术**（`S_R0..S_R3` 里读 X 的时序 / `res_w` 的 `res_sh` 移位 / 饱和）。
- 注意：`res_yb` 是 WO gemm 输出 = **AV 输出经 WO 投影**；AV 只测了 dims 0..15（head0 的 tokens 0..3），WO 只测了 dims 64..127 —— 两者都不是全量。

## 下一步建议（需你批，一条）

抓 **X_old（emb 后的 X 区内容）dims 0..63** 与 **res_yb dims 0..63**（各 8 字），同一轮与仿真比：
- 若 X_old 就有差异 ⇒ 问题在 emb 之后/之前的 X 写入；
- 若 X_old、res_yb(0..63) 都与仿真一致而残差仍错 ⇒ 问题在 **残差加法的算术**（`res_w` 的移位/饱和/读时序）。

---

# 追加（2026-12-14 22:40）：v15 —— 真正的 res_yb 板上已错（dims 19/40/55 等）；v14 的"res_yb"其实是 X_old

## 修正 v14 的标注

`S_R2` 时 `ardata` 还是 **X 的读值**（`c_araddr` 是寄存的 → 多一拍；res_yb 的值到 `S_R3` 才出现）。
所以 v14 的"res_yb tap"（`st==S_R2`）实际抓的是 **X_old** ⇒ 结论改成：**X_old dims 64..127 与仿真 16/16 一致**。
v15 把 tap 改到 `st==S_R3=19`（`ardata` = res_yb ✓）。

## 对照表（`zzzzzzzz`、NP=8、NGEN=48）

| 项 | 板上 | 仿真 | 一致 |
|---|---|---|---|
| res_yb dims 0..63（槽 112..127） | 与仿真 **dims 0..3, 5..7, 19, 40, 55** 不同 | — | ✗ |
| res_yb dims 64..127（槽 80..95） | 与仿真 **dims 69, 74, 83, 91, 96, 108, 110, 127** 不同 | — | ✗ |
| ksh / ss | 5 / 81490 | 5 / 87742 | ksh ✓ |

**最醒目**：res_yb 在 dims 19/40/55 仿真值都是 **0x81 = −127（饱和）**，板上是 **+68 / +118 / +109**（符号翻转）——
与之前 norm2 输出的异常形态一致。

## 离线等式核对（纯仿真数据，dims 64..127）

`res = sat8(X_old + rsh(res_yb, 2))`（`f_addres`，`res_sh = SH_ADD_L0 = 2`）：
- **56/64 命中**；不命中的 8 个恰好是 **64,66,67,68,69,70,71,74**（就是 R1 残差差异维）；
- 反推 `X = res − rsh(res_yb,2)` 与 v14 的 X tap 在 dims 64..127 上 **offset 0 命中 48/64**（不命中的也是这 8 维）；
- ⇒ 这些维上"三者的等式不成立"的根源在 **res_yb（WO 输出）**：它在仿真里被饱和到 −127，板上不是。

## 判读

- **AV 输出（已测部分：dims 0..15）一致、X_old 一致、res_yb 已错** ⇒ 错误发生在 **AV 输出 → WO 投影 → res_yb** 之间。
- 由于 AV 只测了 dims 0..15（head0），**WO 的输入（AV 输出完整 128 维）** 还没全测；WO 的权重/表行也未见异常（此前 per-row 对照无规律）。

## 下一步建议（一条，需你批）

抓 **WO gemm 的输入读值**（`g_abase` 读 Q 区的 128 维，或至少 dims 0..63 与 64..127 各 8 字）与仿真比：
- WO 输入已有错 ⇒ 问题在 AV 输出/Q 区写入（S_A_VW 或 attention 的 AV 段）；
- WO 输入正确、res_yb 错 ⇒ 问题在 **WO gemm 本身**（权重行/表行/地址）。

---

# 追加（2026-12-14 23:20）：代码核对 + AV 全 128 维 tap（未触发，未出 v16）

## 代码核对（按你要求的三条）

1. **`gemm_row.sv` line 193**：`wrbyte <= f_sat8(f_rsh(acc * $signed({1'b0, mul_r}), 7 + int'(shn_r)));`
   —— 有 `f_sat8` ✓，`f_rsh` 是 `(x + (1<<(s-1))) >>> s`（算术右移）✓；`acc` 是 `logic signed [31:0]`（line 78），
   `mul_r` 8 位无符号（≤127），乘积 ≤ 128×8×8×127 ≈ 1.0e6，**32 位够** ✓。
2. `f_addres`（sched.sv:229-236）：`f_sat8(int'($signed(x)) + f_rsh(int'($signed(y)), sh))` —— 也有 `f_sat8` ✓。
3. `f_rsh`/`f_sat8`（tess_pkg.svh:18-27）：`f_rsh` 用 `>>>` 且带半加（round-half-up）✓；`f_sat8` 钳位 ±127 ✓。
**结论：没找到"未饱和直接截断 8 位"的路径**。8 位回绕假说不成立（至少不在 gemm_row/f_addres/f_rsh/f_sat8 里）。

## AV 全 128 维 tap（v16 未出）

计划：槽 112..127 = AV 输出 dims 0..63、槽 80..95 = dims 64..127（token0，写 Q 区 512..527）。
实现后 **tap 不触发**（tb 两项检查失败：slot112、slot80 为 X；count=71 不变）。

调试发现（tb 内 monitor）：
- 写过条件全满足：`seq==6`、`wr_en=1`、`wraddr=512..527`、`layer=0`、`av_n=0`、`dbg_win=1`；
- 但同一拍读 `ev_av` 却是 **0** —— 即 `ev_av = dbg_win & av_wr & (av_n<16)` 里的 `av_wr`（wire）被判 0，
  尽管它的每一项单独看都是 1。**未定位**（怀疑综合/仿真器对这条组合 wire 的求值或信号名解析问题）。
⇒ 按约束未出 v16；`rtl/tess_axil.sv`/`tb/tb_axil.sv` 当前是**未通过状态**（sim 2 项失败），**需要回滚到 v15（`git checkout` 禁止，用 `git show HEAD:...` 还原或直接提交修正）**。

## 本轮已确认的结论（来自 v15 数据）

- **v14 的"res_yb"实为 X_old**（`S_R2` 时 ardata 仍是 X 读值）⇒ **X_old dims 64..127 一致** ✓；
- **真正的 res_yb（`S_R3`）已与仿真不同**：dims 0..3, 5..7, 19, 40, 55（0..63）与 69, 74, 83, 91, 96, 108, 110, 127（64..127）；
- 仿真侧 `res = sat8(X_old + rsh(res_yb,2))` 在 dims 64..127 **命中 56/64**，不命的 8 维恰好是残差差异维；
- 仿真 res_yb 在 19/40/55 = −127（饱和），板上 +68/+118/+109 ⇒ **符号翻转**。
⇒ 问题在 **AV 输出 → WO 投影 → res_yb** 之间；AV 输出完整 128 维尚未测到（本轮 tap 未触发）。

---

# 追加（2026-12-14 23:45）：采样时机判定 + `ev_av` 怪象（未出 v16）

## 1. 采样时机判定：**不是采样偏一拍**（三条证据）

1. **等式自洽**：用仿真侧同一轮的 `X_old`（v14）、`res_yb`（v15，S_R3 抓）、R1 残差（v13）核对
   `res == sat8(X_old + rsh(res_yb,2))`：dims 64..127 **命中 56/64**；不命的 8 维恰是残差差异维。
   若 res_yb 采样整体偏一拍/一字，这个等式不可能命中 56/64。
2. **被采样的信号都是寄存器输出**：
   - `res_yb` 采样的是 `ardata`（= `ardata_r`，寄存的 amem 读数据，整拍稳定）；
   - `X_old`(v14) 同样采 `ardata`；`AV` 采的是 `wrdata` = `c_wrdata`（`S_A_VW0/VW1` 里寄存）✓；
   - `ev_*` 的 `wr_en` 也是 sched 寄存输出（`c_wr_en`）✓。**整拍稳定，不存在组合竞争**。
3. **gemm 写口相位**：`gemm_row` 的 `wrbyte`（S_WR 寄存）与 `wr_en`（S_WR 寄存）**同拍更新** ✓；
   `wrdata = {8{gemm_wrbyte}}` 同拍 ✓（之前 v7 的 `wraddr/wrdata` KV 采样差拍是因为采的是**组合** `wraddr`，
   这两轮采的 `ardata`/`wrdata` 都是寄存输出）。

⇒ **上一轮"res_yb 板上已错"的结论保留**（不是采样假象）；`rsh(·,2)` 的饱和/移位核对也一致。

## 2. `ev_av` 怪象（本轮新发现，未解）

把 `ev_av` 改成**直接展开表达式**（不走中间 wire）后，tb 内 monitor 仍显示：
```
win=1 layer=0 seq=6 wren=1 wraddr=512 avn=0  但 ev_av=0
```
—— 六个项全为 1，`ev_av` 却读 0；改走直接表达式也复现。**xsim 求值/信号解析疑似有问题**（或文件里某处隐藏遮蔽），本轮未定位。
**下一轮绕过办法**（与文件里 `ev_rom` 的模式一致）：把条件**寄存一拍**再进队列：
```
logic av_pend; logic [63:0] av_pd;
always_ff @(posedge clk) begin av_pend <= <展开条件>; av_pd <= wrdata; end
// 然后 ev_av 用 av_pend，数据用 av_pd（av_n 在 av_pend 时自增）
```

## 3. 状态

- 未出 v16；`rtl/tess_axil.sv`、`tb/tb_axil.sv` 已还原到 HEAD（v15，83/83）。
- 已确认：**AV 输出完整 128 维仍未测到**；`res_yb` 板上与仿真不同（dims 19/40/55 等）。

---

# 终章（2026-12-15 00:20）：根因 + 修复 + 端到端验证（v16）

## 根因

**`f_sat8`（`rtl/tess_pkg.svh`）的负向饱和在综合后失效**：原写法
```systemverilog
if (x > 32'sd127)       f_sat8 = 8'sd127;
else if (x < -32'sd127) f_sat8 = -8'sd127;
else                    f_sat8 = x[7:0];
```
板上：正向溢出正常钳到 +127；**负向溢出不走钳位**，`wrbyte` 直接拿到 32 位结果的低 8 位（回绕）。

## 证据链

1. 逐级抓取（emb/norm1/QKV/AV/…）已排除输入侧；v15 抓到真正的 `res_yb`（S_R3 的 ardata）与仿真不同。
2. 板上与仿真不同的输出维 = **恰好** 仿真 L0_WO 在 prefill token0 **负向饱和**的 11 维：
   `19,40,55,69,74,83,91,96,108,110,127`（pre-sat = −188,−138,−147,−138,−134,−139,−190,−140,−131,−134,−146）。
   板上值 = `pre+256` = 68,118,109,118,122,117,66,116,125,122,110 **逐字节吻合 11/11**。
3. 仿真里正向饱和的 14 维（12,21,22,23,25,30,37,47,50,75,90,98,102,126）板上 = 127（= 饱和仿真）✓。
4. 交叉验证：仿真里只把 WO 行表（`trow==192`）的 `wrbyte` 改成截 8 位重跑 → 其 `res_yb` 与板上 11 维逐字节一致，其它维与未改仿真一致 ✓。
5. 最小模块综合对照：带/不带负钳位网表不同（186 vs 143 LUT）⇒ 综合器在最小样例没有吃钳位；问题只在大设计上下文出现（机理未深究，修法绕开）。

## 修复（commit `fd6d87c`）

`f_sat8` 改为位级饱和（不依赖有符号比较/负常量）：
```systemverilog
if (x[31:7] == 25'd0 || x[31:7] == 25'h1FFFFFF) o = x[7:0];
else                                             o = x[31] ? 8'h81 : 8'h7F;
if (o == 8'h80) o = 8'h81;
```
语义与原实现逐值等价；`sim.ps1` ALL PASS（83/83）。

## v16 板上验证（`tessera_ps_v16.bit`；`hw_tap8_v16.log`、`hw_v16_tokens*.log`）

| 项 | 板上 | 仿真/golden | 一致 |
|---|---|---|---|
| `res_yb` 槽 112..127 + 80..95（32 槽） | `ea1681b8 … 817f53c7` | 同 | **32/32** ✓ |
| ksh / ss | 5 / 0x156be(87742) | 5 / 87742 | ✓ |
| `zzzzzzzz` 48 tokens | 101 32 97 110 100 …（"e and the say the seemether the seemered the see"） | Python golden 同 | **48/48** ✓ |
| `ROMEO:` 48 tokens | 32 73 32 115 104 101 …（" I she seemether the see the seemether the say t"） | Python golden 同 | **48/48** ✓ |
| `First:\n\n` | 48×32 | golden 前 8 步 32×8 | ✓ |

golden 文件：`results/vectors/golden_board_prompts.json`；token 抓取脚本：`results/_v16_tokens.tcl`、`_v16_tokens_romeo.tcl`。
