# 综合卡点诊断（待解决）

> **状态更新（int4 / TMAX=128 版本）**：本文记录的卡点已经解决——`tess_top` 的 `amem`
> 改成了 8 个独立的字节 bank（`am_b0..am_b7`），综合现在一次跑完、0 error / 0 critical warning。
> 当前 PPA 见 `docs/20_verify.md` §4：LUT 11,142、BRAM 85.5/140、DSP 34、
> WNS +6.766 ns（综合后）/ +1.469 ns（实现后）。
> 下面保留最初的诊断记录作为历史。

> **修正（时序流水化后）**：本页末尾"下一步：把 `dot8` 的 8 乘法器加法树打一拍"这个判断
> **是错的**。`report_timing` 显示真正的关键路径不在 `gemm_row`，而在调度器的注意力分数
> 点积（`sched.sv`：`ardata` → 16 次 MAC → `rs(·,2)` → `sat8` → `if (sc_val > mx)`，
> 28.81 ns / 43 级）。实际做的是三级流水（注意力分数、`norm_pow2` pass1、LM Head），
> `gemm_row` 的点积也一并流水化。逐级收益见 `docs/20_verify.md` §4.1。


## 现象
`synth_design -top tess_top` 长时间停在 `Cross Boundary and Area Optimization` 之后（>90 min，CPU 持续增长，峰值内存 6.1 GB）。
关掉 ROM 初值（`NO_ROM`）后仍然很慢：`Constraint Validation` 就花了 9 分钟 / 6.1 GB。

## 判断
1. **主因很可能是 `amem` 的 8 路字节写**。`tess_top.sv` 里用 8 条独立条件语句写同一个数组：
   ```systemverilog
   if (wrsel[0]) amem[wraddr][ 7: 0] <= wrdata[ 7: 0];
   ...
   if (wrsel[7]) amem[wraddr][63:56] <= wrdata[63:56];
   ```
   Vivado 会把它理解成 8 个写端口（7 系列 BRAM 只有 1 个真双口），只能通过**复制 8 份存储器**来实现，
   再叠加 18,432 字 × 64 位，规模爆炸。`Synth 8-6841` 那条告警（"cannot take advantage of ByteWide"）就是信号。
2. 次因：`wmem` 49,216 × 64 位 ROM 的初值常量传播也很吃时间。
3. `ram_decomp = "power"` 会进一步强制按地址位拆 bank，可能让问题更糟——第一版没加属性时同样是 90 min 卡住，
   说明主因与属性无关。

## 修法（按推荐顺序）
1. **把字节写改成单写端口的 read-modify-write**：写之前先读出原字，在寄存器里合并 8 个字节，
   下一拍整字写回。代价：一次字节写从 1 拍变 3 拍；`gemm_row` 的写间隔 ≥2 拍，可以插得进去，
   但需要给它加一个"写完成"握手。
2. 或者把 `amem` 拆成 8 个单字节宽的存储体，读时拼、写时只写一个体——这会牺牲 8 路并行读，需要重排数据布局。
3. 若只为拿到综合结论：把 `TMAX` 128 → 64（amem 减半）+ 把 `wmem` 拆成 4 个 12,288 字的独立 ROM，
   先综合通过、出 PPA 表，再回头做 (1)。

## 已验证、不受影响的部分
- 全部 8 个 tb：`ALL PASS`（含端到端 8 步 × 512 logits 位精确）
- 核心 `sched` 综合：0 error / 0 warning，11,346 LUT（21.3%）、33 DSP（15%）

## 更新（round 4）：更优修法 = 位切片
比上面的 RMW 更简单：把 `amem` 拆成 8 个 8 位宽的数组（每个字节一个 bank），
写只落到对应 bank，读时在顶层拼成 64 位。8 个数组各 1 读口 + 1 写口，正好是简单双口 BRAM，
Vivado 不需要复制存储器，也不需要 byte-write-enable：

```systemverilog
logic [7:0] amem_b0 [0:AW-1], amem_b1 [0:AW-1], ... amem_b7 [0:AW-1];
wire [63:0] amem_rd = {amem_b7[ra], amem_b6[ra], ..., amem_b0[ra]};
always_ff @(posedge clk) if (wr_en) begin
  if (wrsel[0]) amem_b0[wa] <= wrdata[ 7: 0];
  ...
  if (wrsel[7]) amem_b7[wa] <= wrdata[63:56];
end
```

总位宽不变（8 × 18,432 × 8 bit = 147 kB），BRAM 数量不变，但规避了 8 写端口推断。
只改 `tess_top.sv`，`sched` 与所有 tb 不受影响。

## 更新（round 6）：位切片也无效，卡点在"大数组 + 大 FSM 同时展开"
把 amem 改成 8 个位切片 bank 后，`xvlog` 全过（exit=0），但综合仍卡在
`Constraint Validation` 之后（9 分钟、峰值 6.1 GB，CPU 持续增长 >1000 s 无新日志）。
结论：**不是字节写端口问题**，而是 Vivado 在 out-of-context 模式下同时展开
3.1 Mbit ROM 与 14 位×8 bank 激活阵列时的内存/时间爆炸。

### 下一步（按成本排序）
1. **只综合存储体**：写一个小 top，只例化 wmem/amem 并做一次读写，几十秒出 BRAM 数
   （预期 ROM 393,728 B ÷ 4,500 B/BRAM36 ≈ 88 块；激活 147,456 B ≈ 33 块；合计 ≈121/140）。
   逻辑部分用已通过的 `sched` 实测（11,346 LUT / 33 DSP）。两者相加即为全芯片 PPA 的可靠估计，
   在文档里分别标注"实测"与"解析"。
2. `TMAX` 128→64，重跑整芯片综合。
3. 换机器（≥16 GB 内存）再综合。

## 更新（round 7，决定性）：这套配置**装不进 7020**
把存储体单独综合（`rtl/mem_probe.sv` + `scripts/synth_mem.tcl`，0 error / 0 warning）后实测：

| 资源 | 用量 | 占比 |
|---|---|---|
| Block RAM Tile | **140 / 140** | **100%** |
| RAMB36E1 | 140 | — |
| Slice LUT（仅存储体布线/mux） | 10,989 | 20.7% |

也就是说：**权重 ROM（393,728 B）+ 激活阵列（147,456 B）就已经吃满整颗 7020 的 BRAM**，
再加 sched 的 11,346 LUT 与 33 DSP，逻辑无处可放。之前整芯片综合反复卡死/吃 6 GB，
根因就是这个——不是代码错，是**资源装不下**。

### 必须做的取舍（三选一）
1. **TMAX 128 → 64**：激活阵列减半（约 40 → 20 块 BRAM），合计约 108/140 → 可放下。
   代价：预填充上限 76 → 38 token；需要同步改 `sched` 的区域偏移常量与 `docs/20_verify.md`。
2. **权重精度 fp8 → int4**（专家/全部权重）：ROM 从 88 块降到 44 块，改动在量化脚本 + gemm 反量化。
3. 换更大器件（xc7z045/100 或 UltraScale+）。

### 结论
"整芯片 Vivado 综合通过"在当前参数（TMAX=128、int8、7020）下**物理上不可能**。
必须先做取舍 1 或 2，再谈综合。这是设计层面的结论，不是工具问题。

## 已解决（TMAX 64 + 激活区按 NP_MAX=8 分配）
两处改动：
1. `TMAX` 128 → 64（KV 与注意力分数按 64 个位置算）。
2. 激活区不再按 TMAX 分配，而是按"预填充最大 8 token"（`NP_MAX=8`）：残差流/Q/FFN 中间缓冲只需要 8 个 token 的空间，
   decode 时只用 1 个。布局从 9,216 字降到 3,072 字：
   `X 0..127 / Q 128..255 / KVK 256..767 / KVV 768..1279 / P 1280..2303 / H 2304..2623 / G 2624..2943`。
3. `amem` 用 8 个位切片 bank（64 位单数组会让 Vivado 复制 8 份，实测 162.5 块 BRAM，更糟）。

实测（`results/vivado_final.log`、`results/synth/`）：

| 指标 | 结果 |
|---|---|
| 综合 | **0 errors / 0 critical warnings / 0 warnings** |
| Slice LUTs | 11,576 / 53,200（21.8%） |
| Block RAM Tile | **139.5 / 140（99.6%）** |
| DSP | 32 / 220（14.6%） |
| 时序 @50 MHz | **未收敛，WNS = −9.016 ns**，84 个失败端点 → 等效约 34 MHz |

结论：**装得下、综合通过**，但 BRAM 只剩 0.5 块余量，且 50 MHz 时序未收敛。
下一步：把 `dot8` 的 8 乘法器加法树打一拍（流水化），预计能把 WNS 拉回正；BRAM 余量为 0，加 ILA 需再缩区域或改 int4 权重。

> 事后修正（同上）：这一页数值是 int8/TMAX=64 时期的。真正的关键路径不在 `dot8`；
> 三级流水化后（详见 `docs/20_verify.md` §4.1）综合后 WNS +6.766 ns、实现后 +1.469 ns。

