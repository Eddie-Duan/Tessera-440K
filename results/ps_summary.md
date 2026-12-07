# PS 侧（AXI-Lite + Vitis 裸机）交付与实测证据

日期：2026-12-07　　工程：`C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K`
板卡：ZYNQ MicroSYS V1.3 / xc7z020clg400-2

PL 计算语义（gemm_row / norm_pow2 / softmax_row / rope / sched）没有改动一行：
`tess_top.sv`、`sched.sv`、`gemm_row.sv`、`rope.sv`、`norm_pow2.sv`、`softmax_row.sv`、
`params.svh` 的修改时间都早于本次改动，全部沿用。

---

## 1. 新增 / 修改的文件

| 文件 | 状态 | 说明 |
|---|---|---|
| `rtl/tess_axil.sv` | 新增 | **实现**（模块名 `tess_axil_core`）：AXI4-Lite 从机 + 32×8 prompt 存储 + 16 深 token FIFO + LCD 线性写窗口 + 复用 `sched`/`lcd_text` |
| `rtl/tess_axil.v` | 新增 | Verilog 薄壳（模块名 `tess_axil`），带 `X_INTERFACE_INFO`，供 BD `create_bd_cell -type module -reference` 引用 |
| `tb/tb_axil.sv` | 新增 | 最小 AXI4-Lite master 模型，25 条检查 |
| `scripts/bd.tcl` | 新增 | BD 构建 + 综合 + 实现 + 比特流 + 导出 .xsa |
| `xdc/tessera_ps.xdc` | 新增 | 只保留 LCD 引脚；删掉 `sys_clk`/`sys_rst_n` 引脚约束（改由 PS 提供） |
| `sw/tess_main.c` | 新增 | Vitis 裸机程序（UART1 115200 → prompt → start → 轮询 → 收 token → 上屏） |
| `sw/README.md` | 新增 | 上板步骤 |
| `scripts/sim.ps1` | 修改 | 编译列表加上 `rtl\*.v`（否则 `tb_axil` 例化的薄壳找不到）。其余逻辑未动 |
| `xdc/tessera.xdc` | 未动 | PL-only 流程继续用 |
| `rtl/tess_top.sv` 等 | 未动 | 「无 PS」顶层保留给原仿真 |

> 为什么有 `.v` 薄壳：Vivado 2020.2 的 `create_bd_cell -type module -reference`
> 不接受 SystemVerilog 文件作为引用的顶层文件（`ERROR: [filemgmt 56-195] ...
> This type is not allowed as the top file in the reference`）。所以实现在 .sv
> （`tess_axil_core`），BD 引用的 `tess_axil` 是 .v 里同端口同参数的壳。
> 仿真和综合走的是同一份端口，不存在两份真值。

### 寄存器映射（实现即规范）

| 偏移 | 名称 | 行为 |
|---|---|---|
| 0x00 | CTRL | bit0=start（单拍触发 sched.start；busy 时忽略）；bit1=soft_reset（清 NP/指针/done，复位 sched 与 LCD） |
| 0x04 | NP | 1..32，写 0 钳到 1，写 >32 钳到 32，复位默认 8 |
| 0x08 | PROMPT | 写低 8 位 = 一个字节，指针自增（到 31 停）；写 0x100 清指针；读 = 指针 |
| 0x0C | STATUS | bit0=busy（直接来自 sched），bit1=done（sticky，写 start 清） |
| 0x10 | TOKEN | 读弹出 FIFO 头（低 8 位）；空时 bit8=1 |
| 0x14/0x18 | CYCLES | `sched.perf_cycle` 低/高 16 位 |
| 0x40..0x7FF | LCDTXT | 写字符进 `lcd_text` 的线性字符缓冲（0x40 → 行0列0） |

时钟域：AXI 与 PL 都是 PS 的 `FCLK_CLK0`（50 MHz），**单时钟域，无 CDC**。

---

## 2. `tb_axil` 实测

```
results/xsim_tb_axil.log:
[TB] tess_axil AXI-Lite slave test start
[ CHK] STATUS after reset: busy=0 done=0                        OK
[ CHK] NP default = 8                                           OK
[ CHK] TOKEN on empty FIFO: bit8=1                              OK
[ CHK] write NP=4, read back 4                                  OK
[ CHK] write NP=0 clamps to 1                                   OK
[ CHK] write NP=33 clamps to 32                                 OK
[ CHK] write 0x100 resets pointer to 0                          OK
[ CHK] write 4 prompt bytes -> pointer = 4                      OK
[ CHK] prompt_ram[0..3] == 'test'                               OK
[ CHK] write 8 prompt bytes -> pointer = 8                      OK
[ CHK] prompt_ram[4..7] == 'era!'                               OK
[ CHK] LCDTXT[100] -> char_mem[100] == 'T'                      OK
[ CHK] LCDTXT[101] -> char_mem[101] == 'X'                      OK
[ CHK] after CTRL.start: STATUS.busy = 1                        OK
[ CHK] polled STATUS.done = 1 (no timeout)                      OK
[TB] CYCLES = 1136612 (perf_cycle=1136612)
[ CHK] CYCLES lo/hi == sched.perf_cycle                          OK
[ CHK] CYCLES in sane range (0.5M..4M)                          OK
[ CHK] sched produced 1 token in AXI version                    OK
[TB] TOKEN = 0x021  low8 = '!'  sched.token_out=33
[ CHK] TOKEN not empty (bit8=0)                                 OK
[ CHK] TOKEN value == sched.token_out                           OK
[ CHK] TOKEN == 33 (prefill first token verified by tb_model)   OK
[ CHK] read TOKEN again -> empty (bit8=1)                       OK
[ CHK] after soft_reset: STATUS.done = 0                        OK
[ CHK] after soft_reset: NP back to default 8                   OK
[ CHK] after soft_reset: prompt pointer = 0                     OK
[TB] 25/25 checks passed
[PASS] 25/25
```

**PASS 数：25/25。** 两个关键交叉验证：

* `CYCLES = 1136612`，`tb_model` 里同一 prompt 的首步是 `1136616`（差 4 拍是启动/复位相位）——
  说明 AXI 写入的 prompt 走的是和 ROM 完全相同的计算通路。
* `TOKEN = 33 ('!')`，与 `results/rtl_steps.txt` 里 `tb_model` 对拍过的首 token 一致
  （E2E 已与 `results/vectors/golden.json` 逐值比对过）。

tb 用 `#(.NGEN(1))` 只产生 1 个 token，所以一次 prefill 就 done，仿真约 28 s。

---

## 3. 现有仿真回归（未被破坏）

`pwsh -File scripts\sim.ps1`（日志 `results/sim_after_ps.log`）：

```
tb_axil : [PASS] 25/25
tb_gemm_row : [PASS] 48/48 cycles=720
tb_gemm_simple : [PASS] 16/16 cycles=136
tb_kv : [PASS] 2048/2048（DEPTH 字全量 + 256 次随机字节使能）
tb_lcd_text : [PASS] 16/16
tb_model : E2E PASS（8 步 × 512 logits）
tb_norm : [PASS] 48/48 cycles=288
tb_softmax : [PASS] 16/16 cycles=272
tb_uart : [PASS] 5/5
ALL PASS
```

---

## 4. BD 流程跑到哪一步

```
=== validate_bd_design PASSED ===
=== address seg: /tess_axil_0/S_AXI/reg0 ===        （0x43C0_0000, 4 KB）
=== synth_1 progress: 100% status: synth_design Complete! ===
=== $readmem check PASSED (all runs) ===
=== post-synth WNS = -9.234 ns ===
=== impl_1 progress: 100% status: write_bitstream Complete! ===
=== post-impl WNS = -9.003 ns ===
=== BITSTREAM: prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit ===
=== BD FLOW DONE (bitstream) ===
```

* BD：`processing_system7`（FCLK_CLK0=50 MHz、UART1 MIO48/49 115200、M_AXI_GP0）
  → `axi_interconnect`（1 SI/1 MI，Vivado 自动插了一个 `auto_pc` 做 AXI3→AXI4-Lite）
  → `tess_axil`。`proc_sys_reset` 由 FCLK_CLK0 + FCLK_RESET0_N 产生 `peripheral_aresetn`。
* 综合：**0 error**（日志 `results/bd_vivado.log`，`264 Infos, 27 Warnings, 2 Critical
  Warnings and 0 Errors`）。2 条 Critical Warning 都是同一条
  `IP_Flow 19-4751 Bus Interface 'lcd_clk': FREQ_HZ bus parameter is missing`
  ——BD 把外部端口名 `lcd_clk` 自动识别成时钟接口但没给 FREQ_HZ，不影响功能。
* 实现 + 比特流：完成，`system_wrapper.bit` 4,045,674 bytes；
  `tessera_ps.xsa` 915,377 bytes（含比特流，可直接给 Vitis）。
* DRC：`write_bitstream` 前 `0 Errors, 85 Warnings`（都是 DSP48 PREG/MREG 未流水线
  的性能建议，PL 版同样存在）。

### 综合资源（`results/synth_ps/utilization.rpt`）

| 资源 | 本次（含 PS/AXI） | PL-only 基线 | 可用 |
|---|---|---|---|
| Slice LUTs | 11,773（Logic 11,609 + Memory 164） | 11,317 | 53,200 |
| Slice Registers | 4,171 | 3,672 | 106,400 |
| Block RAM Tile | **85.5** | 85.5 | 140 |
| DSPs | **34** | 34 | 220 |
| Bonded IOB | 30 | 30 | 125 |

实现后：LUT 11,692 / FF 4,185 / BRAM 85.5 / DSP 34。WNS −9.003 ns @50 MHz
（PL-only 基线是 −9.016 ns）——**时序本来就是负的，和加 PS 无关**。

---

## 5. Vitis 裸机：真的编出了 ELF

用 `xsct` + 真 BSP 跑了完整流程（`results/_vitis3.tcl`）：

```
platform create -name tess_plat -hw prj/tessera_ps/tessera_ps.xsa -proc ps7_cortexa9_0 -os standalone
platform generate
app create -name tess_app -platform tess_plat ...
app build -name tess_app
```

结果：`prj/vitis_ws/tess_app/Debug/tess_app.elf`（265,244 bytes，已拷到
`results/elf/tess_app.elf`），`size`：

```
   text    data     bss     dec     hex filename
  28176    1176   22648   52000    cb20 tess_app.elf
```

编译/链接 **0 error**。生成的 `xparameters.h` 里实际是

```c
#define XPAR_TESS_AXIL_0_BASEADDR 0x43C00000
#define XPAR_XUARTPS_1_DEVICE_ID  XPAR_PS7_UART_1_DEVICE_ID
```

（`tess_main.c` 里对 `XPAR_TESS_AXIL_0_*_BASEADDR` 做了三档兼容，命中的是第二档。）

BSP 默认 `stdin/stdout = ps7_uart_0`，而程序要 UART1。为此 `tess_main.c` 自己定义
`outbyte()`（BSP 弱符号），把 `xil_printf` 的字符直接写到 `TESS_CONSOLE_UART`
指定的那一路 —— 所以**不用改 BSP 设置**，收发永远在同一路串口上。

---

## 6. 过程中踩到的两个 Vivado 坑（脚本里已规避）

1. **`create_bd_cell -type module -reference` 不收 SystemVerilog 顶层** →
   用 `.v` 薄壳（见 §1）。
2. **`$readmemh("mem/hex/*.mem")` 在工程模式的 CWD 是 run 目录**。
   module reference 会被拆成独立的 OOC 综合 run（`<bd>_<cell>_0_synth_1`），
   那里没有 `mem/`，于是综合 **0 error 但 ROM 全空、比特流里权重全是 0**。
   规避：给 BD 设 `set_property synth_checkpoint_mode None`（整个 BD 在 `synth_1`
   里一起综合），并把 `mem/` 铺到每个综合 run 目录；bd.tcl 里还加了
   `$readmem` 硬检查，一旦有任何 run 读不到就 `error` 退出。

另外这台机器上 Vivado 2020.2 的 rsb/design-assist/IP-GUI 加载器会随机报
`couldn't read file <安装目录>/...tcl: no such file or directory`（文件其实存在，
PowerShell 连读 2000 次都不失败，是工具内部多线程读安装目录的偶发问题）。
`bd.tcl` 里对 `create_bd_design` / `create_bd_cell` / `validate_bd_design` 都做了重试；
Bash 侧再失败就整脚本重跑一次即可（工程是 `-force` 重建的）。

---

## 7. 上板要用户做的几步

见 `sw/README.md`，摘要：

1. 串口：`115200-8-N-1`，无流控。默认按 **UART1（MIO48/49）**；
   若板上 USB-UART 其实接 MIO14/15，把 `sw/tess_main.c` 的
   `TESS_CONSOLE_UART` 改成 0 重新 Build。
2. 下载：
   ```
   xsct
   connect
   targets -set -filter {name =~ "APU*"}
   rst -system
   fpga -file system_wrapper.bit
   dow tess_app.elf
   con
   ```
   （或 Vitis：Program FPGA → Run As → Launch on Hardware）
3. 终端里敲 prompt（≤32 字符）→ 回车；程序打印 `<n> 'c' (十进制)` 并同步写 LCD。
4. 电位器/跳线：无。LCD 引脚沿用 `xdc/tessera_ps.xdc`，时钟与复位由 PS 给。
