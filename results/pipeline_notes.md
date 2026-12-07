# 50 MHz 时序收敛 · 流水化记录

目标：xc7z020clg400-2，sys_clk = 50 MHz（20 ns），原 WNS −9.016 ns（等效 ≈34 MHz）。
结果：**综合后 WNS +6.766 ns**、**实现后 WNS +1.469 ns**（0 条违例），功能逐值不变。

## 1. 取证（不是猜的）

`scripts/timing_probe.tcl` / `scripts/timing_map.tcl`（打开 `results/synth/post_synth.dcp`）：
`report_timing -max_paths 20 -nworst 20` + 按目的引脚聚合。

原始关键路径（`results/timing_paths.rpt`，WNS = −9.016 ns）：

```
Source:      am_b0_reg_0/CLKBWRCLK        (amem BRAM 输出寄存器)
Destination: u_sched/mx_reg[0]/CE
Data Path:   28.806 ns (logic 14.333 / route 14.473)，43 级 (CARRY4×25)
```

即 `sched.sv` 的注意力分数：
`ardata/q0/q1/k0 → 16 次 int8×int8 MAC（串行加）→ rs(·,2) → sat8 → if (sc_val > mx)`。
84 个违例端点全部在这一个锥形域上（`mx_reg[*]/CE`、`c_wrdata[63:0]`、`c_wrsel` 等）。
**`gemm_row` 的乘法加法树不是最差路径**（这一点与事先判断不同，以报告为准）。

## 2. 三级改动（接口不变、整数语义不变）

| 文件 | 改动 | 周期代价 |
|---|---|---|
| `rtl/sched.sv` | 注意力分数点积两级流水：`S_A_K3` 寄存 16 个乘积（新增状态 `S_A_K4=27`），`S_A_K4` 做平衡加法树 + `rs(·,2)` + `sat8` + max 比较与写分数 | 每分数 4→5 拍 |
| `rtl/gemm_row.sv` | 点积两级流水：`S_RUN3` 寄存 8 个 int8×int4 乘积（新增 `S_RUN4=9`），`S_RUN4` 做树 + 累加进 `acc` | 每激活字 3→4 拍 |
| `rtl/norm_pow2.sv` | pass1 平方和两级流水：`S_P1C` 寄存 8 个平方（新增 `S_P1D=8`），`S_P1D` 做树 + `ss` 累加 + `bitlen`→`ksh` | 每字 3→4 拍 |
| `rtl/sched.sv` | LM Head 点积两级流水：`S_M4` 寄存 8 个乘积 + 发下一字地址，新增 `S_M4B=66` 做树 + `macc` + argmax | 每 logit 33→34 拍（≈0，用原有等待拍） |

## 3. 逐级收益（每轮 `scripts/build.tcl` → `results/synth/timing_synth.rpt`）

| 轮次 | 新的最差路径 | 数据路径 | 级数 | WNS | 收益 |
|---|---|---|---|---|---|
| 原状 | `amem`→`mx_reg[0]/CE` | 28.81 ns | 43 | −9.016 | — |
| ① 注意力+gemm | `amem`→`u_norm/ksh_reg[3]/D` | 22.40 ns | 32 | −2.403 | +6.61 |
| ② norm pass1 | `wmem`→`best_n_reg[0]/CE` | 18.49 ns | 27 | +1.524 | +3.93 |
| ③ LM Head | `gemm/mul_r`→`wrbyte_reg[0]/D` | 13.23 ns | 15 | **+6.766** | +5.24 |

残差最差路径是 per-channel 重缩放 `acc*MUL`（13.23 ns，15 级，含 2 个 DSP48），
所以**没有**加 `S_RQ`——它已经留了 6.8 ns。

## 4. 实现后（`scripts/bd.tcl`，PS 工程，上板真实值）

- `results/synth_ps/timing_impl.rpt`：**WNS +1.469 ns**，WHS +0.080 ns，0 违例、TNS 0。
- 实现后最差路径：`wmem` wdata → `u_sched/u_norm/wrdata_reg[26]/D`，18.08 ns
  （其中布线 11.25 ns，62%），23 级。
- `results/synth_ps/utilization_impl.rpt`：LUT 11,459 / FF 4,778 / BRAM 85.5 / DSP 34。
- 比特流：`prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit`（4,045,674 B，重建成功）。

## 5. 功能与周期

- `pwsh -File scripts/sim.ps1` → `ALL PASS`，`tb_model` 仍 **E2E PASS（8 步 × 512 logits）**，
  逐步 argmax `[33,33,33,33,33,33,33,33]` = golden（`results/e2e_compare.log`）。
- 周期：prefill 8 token 1,136,612 → **1,465,912**（+29.0%）；
  decode/token 212,171 → **253,435**（+19.4%）；
  8 步 2,621,809 → **3,243,313**（+23.7%）。总代价远小于"翻倍"上限。

## 6. 复现命令

```
pwsh -File scripts/sim.ps1
D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -source scripts\build.tcl
D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -source scripts\bd.tcl -tclargs bitstream
D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -source scripts\timing_probe.tcl   # 只读 dcp 看路径
```
