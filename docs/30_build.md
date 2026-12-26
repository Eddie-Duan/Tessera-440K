# 上板与综合

## 1. 板子与显示

| 项 | 值 |
|---|---|
| 器件 | `xc7z020clg400-2`（ZYNQ MicroSYS V1.3） |
| 系统时钟 | 50 MHz（U18） |
| 复位 | J15（低有效） |
| LCD | ATK-4384，4.3" 800×480，24 位 RGB + DE |
| 像素时钟 | 25 MHz = 50 MHz ÷ 2 |
| LCD 初始化 | **不需要 I2C**：该面板为 DE-only 并行 RGB，上电只需 `lcd_rst` 低脉冲 + 背光 |
| PS | **不使用**。整套设计纯 PL 运行 |

> 时序：H 128/88/800/40（总 1056），V 2/33/480/10（总 525），已在 `tb_lcd_text` 里逐项验证。

## 2. 生成 ROM 初始化文件

`mem/*.mem` 是十进制文本（给人看、给 Python 读），`$readmemh` 只认十六进制：

```powershell
Start-Process -FilePath <python> -ArgumentList 'tools\tessera\make_hexmem.py' -Wait
# 产物：mem/hex/w.mem、rope_cos.mem、rope_sin.mem、silu_lut.mem、prompt.mem
```

## 3. 仿真

```powershell
pwsh -File scripts\sim.ps1          # 全部自检 + 端到端对拍
pwsh -File scripts\sim.ps1 -Tb tb_model
```

期望输出：8 个 tb 全 `[PASS]`，最后 `ALL PASS`。

## 4. 综合

```powershell
D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -source scripts\build.tcl
```

产物在 `results/synth/`：`utilization_synth.rpt`、`timing_synth.rpt`、`power_synth.rpt`、`post_synth.dcp`。

`build.tcl` 的关键点：
- `read_verilog -sv` + `set_property include_dirs`（Vivado 没有 `-include_dirs` 选项）
- 非工程模式（`synth_design -mode out_of_context`），不跑实现
- ROM 靠 RTL 里的 `$readmemh("mem/hex/*.mem")`，所以**必须在仓库根目录运行**

## 5. 已知综合侧问题

1. `amem` 想用字节写使能，但地址位宽 15 > 阈值 12，Vivado 报 `Synth 8-6841` 后退化成整字写使能。
   功能不受影响（RTL 里每个字节写都是独立的 8 个条件赋值），但会多耗一点逻辑。
2. 权重 ROM 197 KB（int4 打包后 24,640 行十六进制字；比 int8 版的 49,216 行少一半），
   `readmemh` 仍然要几秒。
3. int4 后 BRAM 用到 83.5/140（TMAX=128），还余约 56 块，可以直接塞 ILA/VIO，
   不必再为了腾 BRAM 降 TMAX。

## 6. UART

板子的 XDC 里没有 PL 侧 UART 引脚（PS 的 UART 走 MIO）。`uart_tx/rx` 已通过自发自收测试
（`[PASS] 5/5`，434 拍/位 = 115207 bps），要用的话先查《系统板原理图.pdf》确认引脚，再取消
`xdc/tessera.xdc` 里两行注释。**LCD 输出不依赖 UART。**

### 6.1 裸机控制台为什么是 UART0（MIO14/15）

| 项 | 值 |
|---|---|
| 板载 USB-UART | CH340，物理接 PS **UART0**（MIO14/15） |
| UART1（MIO48/49） | BD 里仍使能，但这块板没有引出到任何接插件 |
| 帧格式 | 115200 8N1 |

这根线是这块板上唯一连到 PC 的串口，所以裸机控制台只能走 UART0：`scripts/bd.tcl` 里 PS7 同时置
`PCW_UART0_PERIPHERAL_ENABLE {1}` / `PCW_UART0_UART0_IO {MIO 14 .. 15}`（UART1 的两项保留）；
`sw/tess_main.c` 里 `#define TESS_CONSOLE_UART 0` 选中 UART0 的 `XUartPs` 实例，Vitis BSP 的
stdin/stdout 也选 `ps7_uart_0`（Vitis 默认值）。

反例（实测）：之前只使能 UART1 时，裸机一进 `outbyte()` 就卡在 `while (XIsTransmitFull)`——
JTAG 读到 CPU Running、PC 固定 `0x0010244C`、AXI 仍可读写、UART CTRL=0。原因是 MIO48/49 没有
物理引脚，发送 FIFO 永远腾不空，程序就死在轮询里。

**"UART0 是 Linux 控制台"的顾虑**：这块板的 Linux 控制台确实在 UART0/MIO14-15 上，但本项目是
**裸机 standalone + Vitis 经 JTAG 下载/抢核**，板上没有 Linux 在跑，UART0 处于空闲，串口直接
连到 PC。真要跑 Linux 时两者才需要二选一。

**SD 卡不受影响**：BD 里没有使能任何 SD 控制器（SD 的 MIO 组与 UART0 的 MIO14/15 不重叠），
启动方式由 BOOT_MODE 拨码 + BootROM 决定，不在 BD 配置里；本次改动不写 SD 卡、不跑
`program_flash`。对 SD 启动流程唯一的可见变化是 FSBL 的调试输出从"没引出的 UART1"换成了
"引出了的 UART0"。

## 7. AXI-Lite 地址窗口（PS 裸机侧）

`tess_axil` 在 BD 里占 **4 KB @ `0x43C0_0000`**（`assign_bd_address -range 4K`），从机只看
地址低 12 位。PS 侧用的偏移：

| 偏移 | 名称 | 行为 |
|---|---|---|
| `0x000` | CTRL | bit0=start，bit1=soft_reset |
| `0x004` | NP | prompt 长度（1..32，越界钳位） |
| `0x008` | PROMPT | 写低 8 位，指针自增；写 `0x100` 清指针；读回指针 |
| `0x00C` | STATUS | bit0=busy，bit1=done |
| `0x010` | TOKEN | 读弹出 FIFO 头；空时 bit8=1 |
| `0x014` / `0x018` | CYCLES | 最近一次推理周期数低/高 16 位 |
| **`0x040..0xC7F`** | **LCDTXT** | **3072 B 线性字符窗口（100×30 = 3000 字符缓冲，偏移按 3000 取模）** |
| `0xC80..0xFFF` | 未映射 | 读回 0、写忽略，但 `rvalid`/`bvalid` 必须照常返回 |

LCDTXT 的两条硬约束（`rtl/tess_axil.sv`）：

1. 窗口必须 **≥ 3000 B**。早期版本是 `0x40..0x7FF`（1984 B），PS 清满 3000 个字符时
   第 1985 个起就落在窗口外，字符被丢弃（屏幕后 10 行画不出来）。现在窗口 3072 B，
   并且线性地址 `idx % 3000`——写 `+3000..+3135` 回卷到字符 `0..135`
   （例如 `+3072 -> 72`），不会写到缓冲外。
2. 落在这个 4 KB 地址窗口里的**任何**访问都必须有响应。早期实现的写响应只有一个
   `bvalid` 标志，PS 背靠背连写时下一笔的响应会被合并，主设备只收到 1 个 B 就永远
   等第二笔——这正是板上 `[2] axi probe ok` 之后挂死的原因。现在写响应走 pending 计数
   （`b_pend`）：上一笔的 `BREADY` 还没来，下一笔的 `bvalid` 也排队保留，每笔事务一个 B。

## 8. PS UART 时钟必须显式配置，否则 TX FIFO 永不排空

### 8.1 症状与最初的判断

2026-12-08：旧比特流（23:17）COM11 正常打印 banner，`scripts/bd.tcl` 重建 BD 后（23:44）
变成零字节输出。停机读 PS UART0（基址 `0xE000_0000`）：

| 寄存器 | 读回 | 判读 |
|---|---|---|
| CR `0x00` | `0x114` | TXEN/RXEN 已开 |
| MR `0x04` | `0x20` | 8N1 |
| BAUDGEN `0x18` | `0x7C` | 与旧版完全相同 |
| FIFO `0x30` | `0x0000` | **当时被当成 "SR=0 / TXEMPTY=0"** |

最初的结论是"配置全对、FIFO 有数据却发不出去 → UART 输入时钟没在跑，CPU 卡在
`while(TXFIFO full)`"。这个结论**不成立**，理由见 8.3 / 8.4。

### 8.2 取证一：`bd.tcl` 里原先没有任何 UART 时钟属性

`git show HEAD:scripts/bd.tcl` 的 PS7 属性里，与时钟有关的只有 `PCW_FPGA0_PERIPHERAL_FREQMHZ {50}`；
UART 参考频率 / 时钟源 / 波特率全部靠 IP 默认值。重建后 XSA 的 `system.hwh` 里能看到 IP 反算结果：

| hwh 参数 | 值 |
|---|---|
| `PCW_UART_PERIPHERAL_FREQMHZ` | 100 |
| `PCW_UART_PERIPHERAL_CLKSRC` | IO PLL |
| `PCW_UART_PERIPHERAL_DIVISOR0` | 18 |
| `PCW_ACT_UART_PERIPHERAL_FREQMHZ` | 100.000000 |
| `PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ` | 50.000000 |

也就是说"100 MHz + IO PLL"只是**碰巧等于默认值**，脚本里没有任何一行保证它。

### 8.3 取证二：`ps7_init.tcl` 里 UART 时钟寄存器到底写了什么

XSA 是 zip，解出来的 `ps7_init.tcl`（JTAG 连接时写 SLCR 的就是它）：

```
mask_write 0XF8000118 0x003FFFF0 0x000FA240   ; IO_PLL_CFG
mask_write 0XF8000108 0x0007F000 0x00036000   ; IO_PLL_CTRL: FBDIV=0x36=54 -> 33.333 x 54 = 1800 MHz
mask_write 0XF8000108 0x00000010 0x00000010   ; PWRDWN=1
mask_write 0XF8000108 0x00000001 0x00000001   ; RESET=1
mask_write 0XF8000108 0x00000001 0x00000000   ; RESET=0
mask_poll  0XF800010C 0x00000004              ; 等 IO PLL LOCK
mask_write 0XF8000108 0x00000010 0x00000000   ; PWRDWN=0（上电）
mask_write 0XF8000154 0x00003F33 0x00001203   ; UART_CLK_CTRL
```

`0xF800_0154` 的位域（XSA 里 `ps7_init.html` 逐字段列出）：bit0 `CLKACT0=1`、bit1 `CLKACT1=1`、
bit5:4 `SRCSEL=00`（IO PLL）、bit13:8 `DIVISOR=0x12=18` → **1800 / 18 = 100 MHz，时钟是开的**。
没有哪个寄存器被写成 0，也没有被关断。

### 8.4 三条交叉验证（结论：时钟本来就在跑）

1. **两版 `ps7_init.tcl` 完全一样。** 12-07 19:17 的旧 XSA 与 23:44 的新 XSA，解出来的
   `ps7_init.tcl` 都是 661 行、逐行 diff 为 0 差异，`0xF800_0154` 都写 `0x1203`。
   PS 的时钟 / MIO 配置根本不在比特流里（是 ps7_init 写 SLCR 的），所以"重建 BD 把 UART
   时钟关掉"在机制上不成立。
2. **波特率反算。** 硬件波特率 = 100 MHz / (`BAUDGEN` × (`BAUDDIV`+1)) = 100e6/(124 × 7) = 115207
   （误差 0.006%）。串口能打出干净 ASCII，本身就反证参考时钟是 100 MHz 在跑。
3. **寄存器地址更正。** BSP 头 `xuartps_hw.h` 里 `SR=0x2C`、`FIFO=0x30`、`BAUDDIV=0x34`。
   `results/_regs2.tcl` 读的 `0xE000_0030` 是 **FIFO**（读一次弹一个字，读到 0 很正常），
   `0xE000_0034` 读回 6 才是 BAUDDIV；**SR 从来没被读过**。所以"SR=0x0000 / TXEMPTY=0"
   这条证据不成立——`results/trace3.log`（12-09 08:14）里也照样收到了 `[1] uart init ok` +
   banner + `[2] axi probe ok`。

真正的挂死点在 `[2]` 之后，也就是 §7 第 2 条的 AXI 写响应（`b_pend`），不是 UART 时钟。

### 8.5 本次修改（`scripts/bd.tcl`）

显式锁死 UART 参考时钟（`FCLK_CLK0` 仍是 50 MHz，PL 时序按 50 MHz 收敛，不能动）：

```tcl
CONFIG.PCW_UART_PERIPHERAL_FREQMHZ {100}
CONFIG.PCW_UART_PERIPHERAL_CLKSRC {IO PLL}
CONFIG.PCW_UART0_BAUD_RATE {115200}
```

设完立刻回读并打进 build log（`results/bd_vivado.log`）：

```
=== UART ref clk locked: 100 MHz / IO PLL / UART0 115200 ===
=== PS7 PCW_ACT_UART_PERIPHERAL_FREQMHZ = 100.000000 ===
=== PS7 PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ = 50.000000 ===
```

### 8.6 以后别猜，直接读这五个地址

| 地址 | 名称 | 健康值 |
|---|---|---|
| `0xE000_002C` | UART0 SR | 空闲 `0x0000_0009`（RXEMPTY 与 TXEMPTY 都置位）；TXEMPTY 长期为 0 才是真没时钟 |
| `0xE000_0030` | UART0 FIFO | 读它会**弹出**一个字节，别拿它当状态寄存器用 |
| `0xF800_0154` | UART_CLK_CTRL | `0x0000_1203`（CLKACT0/1=1、SRCSEL=IO PLL、DIVISOR=18） |
| `0xF800_0108` | IO_PLL_CTRL | `0x0003_6000`（FBDIV=54 → 1800 MHz） |
| `0xF800_010C` | PLL_STATUS | bit2=1 表示 IO PLL LOCK |

## 9. FFN 可配（`TESS_FFN`）与 v19 构建尝试

- `tess_pkg.FFN` 默认 320；Python 侧 `TESS_FFN=<n>` 覆盖（`ref_int`/`run_all`/`gen_vectors`/
  `gen_board_prompts`/`export_mem`/`ffn_probe` 自动跟随）；RTL 的 wmem 字数、表行数
  `TROWS=1408+4*FFN`、amem 偏移由 FFN 推导（FFN=320 时与 v18 逐位一致，`sim.ps1` 10 tb ALL PASS）。
- 切 FFN 流程：`$env:TESS_FFN='384'; python tools\tessera\run_all.py; python tools\tessera\gen_board_prompts.py;
  python tools\tessera\make_hexmem.py; pwsh -File scripts\sim.ps1`，再
  `vivado.bat -mode batch -source scripts\bd.tcl -log results\bd_vivado.log -tclargs bitstream`。
- **FFN=448 不可上板**：w.mem 34,880 字越 32,768 字悬崖 → BRAM 144.5/140，`place_design`
  DRC UTLZ-1（`docs/20_verify.md` §8、`docs/90_experiment_report.md` §10）；上限 **FFN ≤ 404**。

## 10. 烧录与启动模式：BOOT MODE = JTAG（12/15 21:20 复烧记录）

**一句话**：烧 v18 bit + ELF 用 JTAG 启动模式（`BOOT MODE` 跳线拨到 JTAG，不动 SD 卡）。非 JTAG 模式下 PS 的 DAP 可能进入死状态：`rst -system` / `dow` / `mrd` 全报 `AP transaction error, DAP status 0x30000021`（或 `APB Memory access port is disabled`），而 `fpga -file` 仍能成功 → 断电重启 + JTAG 跳线即恢复（12/11 `results/_board_vs_sim.md` 同症）。

1. **BOOT MODE 跳线拨到 JTAG**（BootROM 直接等 JTAG，DAP 必开；SD 内容不动）。
2. 上电后 `xsdb` 跑（脚本 `results/_program_v18.tcl`）：`connect → targets -set {APU*} → rst -system → targets -set {ARM*#0} → stop → source prj\vitis_ws\tess_plat\hw\ps7_init.tcl → ps7_init → ps7_post_config → fpga -file prj\tessera_ps\tessera_ps_v18.bit → dow prj\vitis_gui\tess_app\Debug\tess_app.elf → con`。注意 `rst -system` 后要立刻 `stop`（否则 SD 镜像可能抢 MMU）。
3. **不占串口的验证**（`results/_jtag_verify.tcl`）：直接写 PROMPT/NP/CTRL=1(贪心) 读 FIFO。21:20 实测 `ROMEO:` 前 16 token = `32 73 32 115 104 101 32 115 101 101 109 101 116 104 101 114`，与 `results/vectors/golden_board_prompts.json` 一致；`CYCLES=13,192,617`；ARM `Running`、PC 在固件段。
4. 串口 = 板载 CH340（本次 **COM11**；COM14 是外接 USB-TTL，空闲输出 NUL）。固件起来后空回车 = 默认 prompt（采样 T=1），或 `ROMEO:` + 回车看 `[out]`。
5. **注意**：BOOT MODE=JTAG 时下次断电会停在 BootROM 等 JTAG——要重新 `dow+con`；用 SD 启动盘跑另一个项目前把跳线拨回 SD。

## 11. v20（INT8 权重）构建与烧录（12/15 23:06）

- 出 bit：`vivado.bat -mode batch -source scripts\bd.tcl -log results\bd_vivado_v20b.log -journal results\bd_vivado_v20b.jou -tclargs bitstream`
  （972 s，0 error）。`bd.tcl` 的 `$readmemh` 校验预期 `mem/hex/{w0,w1,w2,gram}.mem`（`mem/hex/w.mem` 已废弃；
  `make_hexmem.py` 删旧文件并生成 `w0/w1/w2` 32,768 行 × 32-bit + `gram.mem` 64 行 × 64-bit）。
  ROM = `WROM_BYTES=393,216`（三组 32,768 字）+ γ 512 B 走 gram 分布式 LUT；产物 `prj/tessera_ps/tessera_ps_v20.bit/.xsa`。
- 构建坑：三条 32K×32 同步读直接写成 `wdata <= wm0[..] + …` 会被 Vivado 推成 LUT（v20a：LUT 131%、BRAM 21.5、place DRC UTLZ-1）；
  必须每数组独立寄存器读 + 寄存选择位做 3:1 mux（v20b：BRAM 117.5、LUT 13,483）。
- 上板（BOOT MODE=JTAG，流程同 §10，脚本 `results/_v20_board_all.tcl`）：烧 v20 bit 后不走 ELF，直接 AXI 写 prompt / 读 FIFO：
  贪心 48×3 prompt 对 int8 golden、采样 T=1 两次 + T=2 与 `tb_sample` 对拍；拍数用 `results/_v20_cycles.tcl`（0x14 低 16 位 + 0x18 高 16 位）。
- 回退：v16 权重 `tools/tessera/trained_v16.npz` + `results/mem_v16_backup/mem/` + `rtl/params.svh` 备份；v16/v18 bit 在 `prj/tessera_ps/`。
- 串口/LCD 演示路径（v20 bit + 现有固件 ELF）：`xsdb.bat results\_program_v20.tcl`（= §10 流程，仅 bit 换 v20；固件在 COM11 起来后空回车 = 默认 prompt 采样输出，或 `ROMEO:` + 回车）。

## 12. v21（BPE 9-bit + int8-BPE 权重）构建 / 烧录 / 无头固件（12/16）

- **权重与 ROM**：`trained_bpe_i8.npz`（sha256 `a0bc6359…`，FFN=320、393,728 参数、int8 格点 qmax=127、
  calib pin `[80,388,96,61,3]`、best_step=27500）→ `run_all.py` → `mem/` + `rtl/params.svh`；
  ROM 布局与 v20 **完全相同**（`mem/hex/{w0,w1,w2}.mem` 32,768 行 × 32-bit + `gram.mem` 64 行 × 64-bit，
  `WROM_BYTES=393,216`）。`bd.tcl` 的 `$readmemh` 校验额外检查 `detok.mem`（512×64-bit 去 token 化 ROM）。
- **出 bit**：`vivado.bat -mode batch -source scripts\bd.tcl -log results\bd_vivado_v21.log -journal results\bd_vivado_v21.jou -tclargs bitstream`
  （与 v20 同流程；`$readmem`s 校验见 log 的 `$readmem check PASSED`）。产物归档为
  `prj/tessera_ps/tessera_ps_v21.bit` / `tessera_ps_v21.xsa`。
- **9-bit 协议**（详见 `docs/70` §18）：`PROMPT` 写 `0x200` 清指针、否则 9-bit token；`TOKEN` 读 `{22'd0,fifo_empty,tok_head[8:0]}`；
  FIFO 16×9；`NP` 1..32（默认 12）；`CTRL`：1=贪心 / 5=T1 / 13=T2 / 2=软复位。`tess_axil` 的 LCD 与 `tok_detok.sv` 把 token 变成字节文本
  （第 2 行起；`> ` 前缀）；`tess_top` 把每 token 文本同时发 UART——v21 的 UART/LCD 是**文本**而不是 v20 的单字节 token。
- **无头固件构建（不需要 Vitis GUI）**：`prj/vitis_gui/tess_app/src/` 里 `tess_main.c`、`tess_tok.h` 与 `sw/` 逐字节同步（拷贝，非软链），
  把 Vitis 的 gnu 工具链目录加进 PATH 后 `make clean && make all`（日志 `results/fw/build_v21.log`，0 warning）→
  `prj/vitis_gui/tess_app/Debug/tess_app.elf` **286,244 B**（sha256 `48FE74B1…AF145`）。细节与自测见 `results/fw/v21_report.md` §4/§7。
- **上板**（BOOT MODE=JTAG，流程同 §10，脚本 `results/_program_v21.tcl`；注意：v21 的 ELF 与 v20/v18 的 8-bit 协议不兼容，不能混跑）：
  烧 v21 bit + v21 ELF（`_program_v21.tcl` 自动 `dow` 当前 ELF）→ 不占串口的 JTAG 对拍 `results/_v21_board_all.tcl`
  （`It was the best of times, it was` / `zzzzzzzz` / `First:\n\n` / `ROMEO:` / `tessera!` 贪心 48 token 对 golden + 采样 T=1/T=2）；
  → 串口 COM11 采集默认 prompt 与 `ROMEO:`（`results/hw_v21_fw_uart.log`，期望行 `results/fw/v21_expected_lines.log`）。
  注意 `tessera!` 贪心首 token = EOS（id 0）：串口固件按 EOS 早停，JTAG 仍读满 48 token。
- **回退**：v20 = `prj/tessera_ps/tessera_ps_v20.bit` + `results/fw/_tess_main_v20_backup.c`（拷回 `sw/`+`src/` 重编）+ `tools/tessera/trained_i8.npz`；
  v16 = `trained_v16.npz` + `results/mem_v16_backup/mem/` + v16 备份的 `params.svh`/tb（见 §10）。

## 13. v22（gemm_row 流水化）构建 / 烧录 / E1-E2 复测（12/16 09:29–09:45）

- 只需改 `rtl/gemm_row.sv`（+ tb 期望公式）；工具链/权重/固件均不动。
- 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb，`results/exp/deploy_v22_pipe_sim.log`）。
- 出 bit：`vivado -mode batch -source scripts/bd.tcl -log results\bd_vivado_v22.log -journal results\bd_vivado_v22.jou -tclargs bitstream`（约 760 s）→ 归档 `prj/tessera_ps/tessera_ps_v22.bit`（`9668D38A…7B34`）、`tessera_ps_v22.xsa`；实测后 **WNS +3.063 / WHS +0.073**、LUT 13,228、BRAM 118.5/140。
- 烧录：`xsdb.bat results\_program_v22.tcl`（`fpga -file` v22 bit + 下 v21 ELF + `con`）。
- JTAG 复核：`xsdb.bat results\_v22_board_all.tcl` → `python results\_v22_verify_board.py`（`results/hw_v22_all.log`：5/5 greedy 48/48 + 采样 T1/T2）。
- 串口 E1/E2（COM11）：**先确认固件在跑**——`_v22_board_all.tcl` 以 `rst -system` 开场只 `fpga`+`ps7_init`，不 `dow`/`con`，跑完 ARM 停在复位态；须先 `xsdb.bat results\_program_v22.tcl` 再 `pwsh -File results\exp\run_e1e2_v22.ps1 -Port COM11` → `results/hw_measure_v22.{csv,log}`。
- 实测：`ROMEO:`+48 8,402,217 拍（v21 14,568,873）；TTFT(12) 15.914 ms、TPOT(12) 3.404 ms、decode 293.7 tok/s、e2e 175.925 ms（272.8 tok/s）。
- 回退：v21 = `tessera_ps_v21.bit` + 同一 ELF。


## 14. v23（gemm_row 双缓冲）构建 / 烧录 / E1-E2 复测（12/16 11:48–12:10）

- 只需改 `rtl/gemm_row.sv`（+ tb 期望公式）；工具链/权重/固件均不动。
- 仿真：`pwsh -File scripts/sim.ps1` → ALL PASS（10 tb，`results/exp/deploy_v23_sim.log`）。
- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v23.log -journal results\bd_vivado_v23.jou -tclargs bitstream`（15m07s，12/16 11:48:37→12:03:44）→ 归档 `prj/tessera_ps/tessera_ps_v23.bit`（`A3B3BEAE…AC76`）、`tessera_ps_v23.xsa`；实测 **WNS +2.691 / WHS +0.058**、LUT 14,197、BRAM 116.5/140。
- 烧录：`xsdb.bat results\_program_v23.tcl`（`fpga -file` v23 bit + 下 v21 ELF + `con`）。
- JTAG 复核：`xsdb.bat results\_v23_board_all.tcl` → `python results\_v23_verify_board.py`（`results/hw_v23_all.log`：5/5 greedy 48/48 + 采样 T1/T2）；采样异常排查见 `results\_v23_sample_retest.tcl`（`results/exp/v23_sample_retest.log`）。
- 串口 E1/E2（COM11）：先 `xsdb.bat results\_program_v23.tcl` 再 `pwsh -File results\exp\run_e1e2_v23.ps1 -Port COM11` → `results/hw_measure_v23.{csv,log}`（两遍逐位一致）。
- 实测：`ROMEO:`+48 6,009,825 拍（v22 8,402,217）；TTFT(12) 14.291 ms、TPOT(12) 2.420 ms、decode 413.0 tok/s、e2e 128.077 ms（374.7 tok/s）；NP32 TTFT 38.273 ms、TPOT 2.487 ms（decode 402.0 tok/s）。
- 回退：v22 = `tessera_ps_v22.bit` + 同一 ELF；v21 = `tessera_ps_v21.bit` + 同一 ELF。

---

## 14. v24（E5 行并行 4 行/拍）构建 / 烧录 / 复核

- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v24.log -journal results\bd_vivado_v24.jou -tclargs bitstream`（12:32:57→12:54:21，exit 0；删 `prj/tessera_ps` 后干净重建 21m24s）→ 手动归档 `results/bit_v24/tessera_ps_v24.bit`（`B997415E…AF5790AE`）/`tessera_ps.xsa`；实测 **WNS +2.406 / WHS +0.069**、post-synth +6.236、LUT 16,770、BRAM 116.5/140、DSP 42。
- 烧录：`xsdb.bat results\_program_v24.tcl`（`fpga -file results\bit_v24\tessera_ps_v24.bit` + 下 `prj/vitis_gui/tess_app/Debug/tess_app.elf` + `con`）。
- JTAG 复核：`xsdb.bat results\_v24_board_all.tcl` → `python results\_v24_verify_board.py`（`results/hw_v24_all.log`：5/5 greedy 48/48 + 采样 T1/T2）。
- 串口 E1/E2（COM11）：先 `_program_v24.tcl`（board_all 结尾 ARM 停）再 `pwsh -File results\exp\run_e1e2_v24.ps1 -Port COM11` → `results/hw_measure_v24.{csv,log}`；`ROMEO:`+48 5,795,889 拍（v23 6,009,825）；TTFT(12) 5.400 ms、TPOT(12) 2.420 ms、e2e 119.186 ms（402.7 tok/s）；NP32 TTFT 14.482 ms、TPOT 2.487 ms。
- 注意：`.bit`/`.xsa` 被 gitignore，且 12/16 12:32 重建时误删了 `prj/tessera_ps/tessera_ps_v16…v23.*`；v24 起产物归档 `results/bit_vN/`（本次之前仅 v1 有归档）。

## 15. v25（LM Head 2 拍/切片流水）构建（12/16 13:38–13:57）

- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v25.log -journal results\bd_vivado_v25.jou -tclargs bitstream`（13:38→13:57，exit 0；增量构建 ~19 min；post-synth WNS +5.057、impl WNS **+1.822**/WHS +0.049、LUT 17,209、BRAM 116.5/140、DSP 42）→ 归档 `results/bit_v25/tessera_ps_v25.bit`（SHA256 `89C74C33…19893F`）+ 副本 `prj/tessera_ps/tessera_ps_v25.bit`。
- 烧录（**板卡重连后**）：`xsdb.bat results\_program_v25.tcl`（`fpga -file results\bit_v25\tessera_ps_v25.bit` + 下 `prj/vitis_gui/tess_app/Debug/tess_app.elf` + `con`）。
- JTAG 复核：`xsdb.bat results\_v25_board_all.tcl` → `python results\_v25_verify_board.py`（期望 5/5 贪心 48/48 + 采样 T1/T2 同 v24，`hw_v25_all.log`）。
- 串口 E1/E2（COM11）：先 `_program_v25.tcl`（board_all 结尾 ARM 停）再 `pwsh -File results\exp\run_e1e2_v25.ps1 -Port COM11` → `results/hw_measure_v25.{csv,log}`；预期 TTFT(12)≈5.24 ms、TPOT(12)≈2.19 ms、e2e(NP12)≈109.7 ms/437 tok/s。
- 现状：**上板未做**（板卡 USB 断开、`xsdb` `no targets`）；v25 bit/xsa 已归档待烧；板仍 v24。

## 16. v26（softmax_row 三遍流水）构建（12/16 14:14–14:44）

- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v26.log -journal results\bd_vivado_v26.jou -tclargs bitstream`（14:14→14:44，exit 0；增量构建；post-synth WNS +6.185、impl WNS **+2.719**/WHS +0.052、LUT 16810、BRAM 116.5/140、DSP 42）→ 归档 `results/bit_v26/tessera_ps_v26.bit`（SHA256 `FB0C296DE6BC79700684FA3878F80D71D26923586C368A33CBEC2C60E0E14BE3`）+ 副本 `prj/tessera_ps/tessera_ps_v26.bit`；报告 `results/exp/int8_v26_synth/`。
- 烧录（**板卡重连后**）：`xsdb.bat results\_program_v26.tcl`（`fpga -file results\bit_v26\tessera_ps_v26.bit` + 下 `prj/vitis_gui/tess_app/Debug/tess_app.elf` + `con`）。
- JTAG 复核：`xsdb.bat results\_v26_board_all.tcl` → `python results\_v26_verify_board.py`（期望 5/5 贪心 48/48 + 采样 T1/T2 同 v24，`hw_v26_all.log`）。
- 串口 E1/E2（COM11）：先 `_program_v26.tcl`（board_all 结尾 ARM 停）再 `pwsh -File results\exp\run_e1e2_v26.ps1 -Port COM11` → `results/hw_measure_v26.{csv,log}`。
- 现状（12/16 15:35）：**上板完成**（`_program_v26.tcl` → `_v26_board_all.tcl` → `_v26_verify_board.py` ALL OK；拍数 −8.0~8.1%；E1/E2 见 `docs/20` §15 / `docs/90` §18.4）；固件升级为**安静模式**（`TESS_TOK_LOG 0`）：改 `sw/tess_main.c` → 拷到 `prj/vitis_gui/tess_app/src/` → PATH 加 `D:\Xilinx\Vitis\2020.2\gnu\aarch32\nt\gcc-arm-none-eabi\bin;D:\Xilinx\Vitis\2020.2\gnuwin\bin` → `cd prj\vitis_gui\tess_app\Debug; make all`（log `results/fw/build_v26_quiet.log`，0 error；新 ELF 286,232 B `ACC60341…AB17`）→ 重烧 `_program_v26.tcl` → `run_e1e2_v26.ps1 -Port COM11`。

## 17. v27（精确 RMSNorm + 重训 BPE-int8）构建与上板（12/17 00:29–00:55）

- 前置：`run_all.py`（v27 权重）exit 0 → `mem/`、`mem/hex/`、`rtl/params.svh`、`results/vectors/*` 为 v27；`pwsh -File scripts\sim.ps1` 10/10 ALL PASS。
- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v27.log -journal results\bd_vivado_v27.jou -tclargs bitstream` → 14.5 min、exit 0；`$readmem` 硬检查通过（w.mem 393,216 行、gamma 512、detok 等）。
- 归档：`results/bit_v27/tessera_ps_v27.bit`（`BBB5FF7C…27EFC9`）、`results/bit_v27/tessera_ps_v27.xsa`（`4F29EDA4…80FE31`）、`results/exp/int8_v27_synth/{timing_impl.rpt,utilization_impl.rpt,utilization_synth.rpt}`；`prj/tessera_ps/tessera_ps_v27.{bit,xsa}` 副本。
- 烧录：`xsdb.bat results\_program_v27.tcl`（`fpga -file results\bit_v27\tessera_ps_v27.bit` + 下 `prj/vitis_gui/tess_app/Debug/tess_app.elf`，BOOT MODE=JTAG）。
- JTAG 复核：`xsdb.bat results\_v27_board_all.tcl` → `python results\_v27_verify_board.py`（期望 5/5 贪心 48/48 + 采样 T1/T2 = tb RUN1/RUN3；`results/exp/_v27_tb_runs.json` 提供 tb 值）。
- 串口 E1/E2（COM11）：先 `_program_v27.tcl`（board_all 结尾 ARM 停）再 `pwsh -File results\exp\run_e1e2_v27.ps1 -Port COM11` → `results/hw_measure_v27.{csv,log}` → `python results\exp\_merge_hw_measure_v27.py` 并入 `hw_measure.csv`。
- 现状（12/17 00:55）：**上板完成**（5/5 48/48；拍数 +0.08%；E1/E2 已并入 hw_measure.csv）；生产 = v27。
- 回退 v26 见 README §0「复现」第 5 条（`git checkout 3073587 -- rtl/ tb/ tools/tessera/ results/vectors` + v21 权重重跑 run_all + 烧 `results/bit_v26/tessera_ps_v26.bit`）。

## 18. v28（64-bit 权重口）构建与上板（12/17 12:14–13:02）

- 前置：改 RTL/工具/tb（`docs/20` §17）；`run_all.py` exit 0 全部通过（`results/exp/deploy_v28_run_all.log`）；`pwsh -File scripts\sim.ps1` 10/10 ALL PASS。
- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v28.log -journal results\bd_vivado_v28.jou -tclargs bitstream` → 7.4 min、exit 0、0 error；`$readmem` 文件列表已换 `{w0..w5,gram,detok}.mem`；BD 干净重建（`prj/tessera_ps` 重建）。
- 归档：`results/bit_v28/tessera_ps_v28.bit`（`EF75A5F36D36B794E5CB7BE3B04CBC5556D3DDC237C05F81211BC617C536A3FA`）、`tessera_ps_v28.xsa`（`F940B6442948E317428E5BF5CDD4CD9AB8BD5BFD95ABFD2235933479D351E173`）、`results/exp/int8_v28_synth/`；`prj/tessera_ps/tessera_ps_v28.{bit,xsa}` 副本。
- 烧录（12/17 22:07 上板）：`xsdb.bat results\_program_v28.tcl`（`fpga -file results\bit_v28\tessera_ps_v28.bit` + `dow prj/vitis_gui/tess_app/Debug/tess_app.elf`，BOOT MODE=JTAG）。
- JTAG 复核：`xsdb.bat results\_v28_board_all.tcl` → `python results\_v28_verify_board.py`（期望 5/5 贪心 48/48 + 采样 T1/T2 = tb RUN1/RUN3；golden 与 v27 相同）。
- 串口 E1/E2（COM11）：先 `_program_v28.tcl`（board_all 结尾 ARM 停）再 `pwsh -File results\exp\run_e1e2_v28.ps1 -Port COM11` → `results/hw_measure_v28.{csv,log}` → `python results\exp\_merge_hw_measure_v28.py` 并入 `hw_measure.csv`。
- 结果（12/17 22:08–22:10）：**上板通过**——5/5 贪心 48/48（`results/hw_v28_all.log`）、T1 两次逐位一致、T1/T2 前 8 = tb RUN1/RUN3；E1/E2：TTFT 1.12–13.19 ms（NP 1→32）、TPOT 1.198–1.301 ms、e2e 57.5 ms（835 tok/s, NP1）→ 74.4 ms（645 tok/s, NP32）；`_program_v28.tcl` 两次 BIT/ELF/RUN OK。权重/语义/golden 与 v27 相同 → 回退只换 bit（`results/bit_v27/tessera_ps_v27.bit`）。

## 19. v29（8 行并行 GEMM）构建与上板（12/18 19:27–20:12）
- 前置：改 `rtl/gemm_row.sv` + 2 个 tb 公式（`docs/20` §18）；`pwsh -File scripts\sim.ps1` 10/10 ALL PASS（`results/exp/v29_sim.log`）。
- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v29.log -journal results\bd_vivado_v29.jou -tclargs bitstream`（19:46:50–20:05:53，19.1 min，exit 0）。
- 归档：`results/bit_v29/tessera_ps_v29.bit`（`C052ACF8A8A8AED1FEAE64E24A61E1EFEC2896BBD58EF993CA757FBF86161F1B`）、`tessera_ps_v29.xsa`；`prj/tessera_ps/tessera_ps_v29.{bit,xsa}`。
- 烧录：`xsdb.bat results\_program_v29.tcl`（bit `results/bit_v29/tessera_ps_v29.bit` + 安静固件 ELF `prj/vitis_gui/tess_app/Debug/tess_app.elf`）。
- JTAG 复核：`xsdb.bat results\_v29_board_all.tcl` → `python results\_v29_verify_board.py`（5/5 贪心 48/48 + T1/T2 = tb RUN1/RUN3；`results/hw_v29_all.log`、`results/exp/hw_v29_verify.log`）。
- 串口 E1/E2（COM11）：board_all 结尾 ARM 停 → 重跑 `_program_v29.tcl` 再 `pwsh -File results\exp\run_e1e2_v29.ps1 -Port COM11` → `results/hw_measure_v29.{csv,log}` → `python results\exp\_merge_hw_measure_v29.py`。
- 结果（20:08–20:10）：**上板通过**；5/5 贪心 48/48；TTFT 1.12–9.25 ms（NP≥6 较 v28 −27~−31%）、TPOT 1.198–1.301 不变；e2e(ItWas,48) 61.29 ms（783 tok/s）。

## 20. v30（L4F104 深窄形）构建与上板（12/18 22:16–23:48）
- 前置：形状/RTL/tb 泛化（`docs/20` §19）；`TESS_LAYERS=4 TESS_FFN=104 TESS_WEIGHTS=… python tools\tessera\run_all.py` exit 0 / 11/11（`results/exp/deploy_v30_run_all.log`）；`pwsh -File scripts\sim.ps1` 10/10 ALL PASS（`results/exp/v30_sim.log`）。
- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v30.log -journal results\bd_vivado_v30.jou -tclargs bitstream`（23:28–23:44:56，~17 min，exit 0）。
- 归档：`results/bit_v30/tessera_ps_v30.bit`（`ADC2D2608E4A07CF646994093407F68E022B8D73EDEF0C39A4CFF19D8453CA2B`）、`tessera_ps_v30.xsa`（1,399,741 B）；`prj/tessera_ps/tessera_ps_v30.{bit,xsa}` 副本。
- 烧录：`xsdb.bat results\_program_v30.tcl`（bit `results/bit_v30/tessera_ps_v30.bit` + 安静固件 ELF `prj/vitis_gui/tess_app/Debug/tess_app.elf`）。JTAG 复核：`xsdb.bat results\_v30_board_all.tcl` → `python results\_v30_verify_board.py`。串口 E1/E2（COM11）：board_all 结尾 ARM 停 → 重跑 `_program_v30.tcl` → `pwsh -File results\exp\run_e1e2_v30.ps1 -Port COM11` → `python results\exp\_merge_hw_measure_v30.py`。
- 结果（23:46–23:48）：**上板通过**；5/5 贪心 48/48、T1/T2=tb RUN1/RUN3；TTFT 1.175–12.924 ms、TPOT 1.333–1.539 ms、e2e(ItWas,48) 70.321 ms（682.5 tok/s）；`hw_measure.csv` +21 行（总 149）。
- 回退：v29 = `git checkout 4c9b4b5 -- rtl/ tb/ mem/ tools/ results/vectors/` + 重建/烧 `results/bit_v29/tessera_ps_v29.bit`；L2F320 mem 备份见 `results/exp/_p1_tools_bak/`。

## 21. v31（L4F104 + attn/SwiGLU 流水）构建与上板（12/19 10:21–10:37）
- 前置：流水 sched.sv 合并（`rtl/sched.sv` sha16 `72EA68282D496492`；`_p2_pipe_*` 证据在 `results/exp/`）；`scripts/sim.ps1` 10/10 ALL PASS（`results/exp/v31_sim.log`）；`_mk_v31_scripts.py` 生成全套 v31 脚本（golden `golden_v31_board.json` 与 v30 相同）。
- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v31.log -journal results\bd_vivado_v31.jou -tclargs bitstream`（10:21–10:37，~16 min，exit 0）。
- 归档：`results/bit_v31/tessera_ps_v31.bit`（`CE88C1324E3352BDAA02740CBAB8A29D157680D2AF4FC6D663E82E3E20DA87E8`，4045674 B）、`tessera_ps_v31.xsa`（1393993 B）；`prj/tessera_ps/tessera_ps_v31.{bit,xsa}` 副本。
- 烧录：`xsdb.bat results\_program_v31.tcl`（bit `results/bit_v31/tessera_ps_v31.bit` + 安静固件 ELF `prj/vitis_gui/tess_app/Debug/tess_app.elf`）。JTAG 复核：`xsdb.bat results\_v31_board_all.tcl` → `python results\_v31_verify_board.py`。串口 E1/E2（COM11）：重跑 `_program_v31.tcl` → `pwsh -File results\exp\run_e1e2_v31.ps1 -Port COM11`。
- 结果（17:02–17:08）：**上板通过**；5/5 贪心 48/48、T1/T2=tb RUN1/RUN3；TTFT 1.143–9.914 ms（NP 1→32）、TPOT 1.205–1.287 ms/tok、e2e(ItWas,48) 61.583 ms / 779.4 tok/s；`hw_measure.csv` +21 行（总 170）。
- 回退：v31→v30 只换 bit（同权重/golden）：`results/bit_v30/tessera_ps_v30.bit`；v30→v29 需 `git checkout 4c9b4b5 -- rtl/ tb/ mem/ tools/ results/vectors/` 并重建/烧 `results/bit_v29/tessera_ps_v29.bit`（L2F320 mem 备份在 `results/exp/_p1_tools_bak/`）。

## 22. v32（softmax_row 流水 + FIFO 反压）构建与上板（12/21 20:24–21:20）

- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v32.log -journal results\bd_vivado_v32.jou -tclargs bitstream`（20:52–21:12，约 20 min，exit 0；控制台 `results/exp/bd_v32_console.log`）。
- 时序/资源（`results/synth_ps/timing_impl.rpt`、`utilization_impl.rpt`）：post-synth WNS +5.862；impl **WNS +2.643 / WHS +0.064**（TNS/THS 0，0 违例）；Slice LUT **24,737**（46.50%）、FF **10,019**（9.42%）、BRAM **116.5/140**（83.21%）、DSP **74**（33.64%）。
- 归档：`results/bit_v32/tessera_ps_v32.bit`（SHA256 `5738AE6B345588C0270BC7F9DF376A891A4C6651578F28D896234E3B6D010A82`，4045674 B）、`tessera_ps_v32.xsa`（1460051 B，SHA256 `E9AE04A7…0F060214D`）；已拷 `prj/tessera_ps/tessera_ps_v32.{bit,xsa}`。
- 脚本：`results/exp/_mk_v32_scripts.py`（生成 `_program_v32.tcl`、`_v32_board_all.tcl`、`_v32_verify_board.py`、`exp/run_e1e2_v32.ps1`、`exp/_merge_hw_measure_v32.py`、`vectors/golden_v32_board.json`、`exp/_v32_tb_runs.json`）；`results/exp/run_v32_board.ps1` 一键 5 步。
- 烧录：`xsdb.bat results\_program_v32.tcl`（bit `results/bit_v32/tessera_ps_v32.bit` + 安静固件 ELF `prj/vitis_gui/tess_app/Debug/tess_app.elf`）。
- 结果（21:15–21:17）：**上板通过**；5/5 贪心 48/48（FirstNL 48/48，无 RETRY）、T1/T2 = tb RUN1/RUN3；TTFT 1.131–8.831 ms（NP 1→32）、TPOT 1.193–1.275 ms/tok、e2e(ItWas,48) 60.650 ms / 791.4 tok/s；`hw_measure.csv` 191 行。
- 回退：v32→v31 只换 bit（同权重/golden）：`results/bit_v31/tessera_ps_v31.bit`；v31→v30 只换 bit：`results/bit_v30/tessera_ps_v30.bit`。

## 23. v33（P3 提频 54.545456 MHz）构建与上板（12/21 21:26–21:59）
- 改 `scripts/bd.tcl` 的 `PCW_FPGA0_PERIPHERAL_FREQMHZ` 50→55（PS7 反算 54.545456 MHz）；`rtl/tess_axil.sv`/`.v` 的 `FREQ_HZ` 改 54545456（否则 `[BD 41-238]` validate 失败）；`_mk_v33_scripts.py` 从新 XSA 解 `ps7_init_v33.tcl` 生成全套脚本。
- 构建（~24 min，`results/bd_vivado_v33.log`）：post-synth WNS +4.220；impl **WNS +1.256 / WHS +0.067**；LUT 24,739（46.50%）、FF 10,019、BRAM 116.5、DSP 74；bit `results/bit_v33/tessera_ps_v33.bit`（4,045,674 B，SHA256 `AA7B0860…2DDAEF`）；xsa 1,472,467 B。
- 上板：`_program_v33.tcl`（source `results\exp\ps7_init_v33.tcl`，旧 ps7_init 会把 FCLK 配回 50 MHz）→ `_v33_board_all.tcl` → `_v33_verify_board.py` → 重烧 → `run_e1e2_v33.ps1 -Port COM11` → `_merge_hw_measure_v33.py`；`hw_measure.csv` +21 → 212 行。

## 24. v34（q15 重量化 + 长标定）构建与上板（12/22 15:00–21:28；**上板已验 12/26 19:10–19:13**）
- `scripts/bd_v34.tcl`（复制 `bd.tcl`，`proj_name tessera_ps_v34`；因 `prj/tessera_ps` 被 Vivado GUI 占用导致 `[Project 1-161]` 无法删 runs 目录）。
- 实际：20:39 synth；20:54 synth 完（post-synth WNS +3.307，dcp 落盘）；批处理卡 `wait_on_run` 至 21:17 手动重启 → `scripts/bd_v34_impl.tcl`（open_checkpoint → opt/place/route → write_bitstream → write_xsa）21:17:39 → 21:27:15 → 21:28:38。
- impl **WNS +0.831 / WHS +0.053**（0 违例）；LUT 26,047（48.96%）、FF 10,164（9.55%）、BRAM 116.5、DSP 74；bit `results/bit_v34/tessera_ps_v34.bit`（SHA256 `73D31193…`）；xsa 1,517,296 B（SHA256 `C5067143…`）。
- 上板（**已验 12/26 19:10–19:13**；先修 `_v34_board_all.tcl` 的 bit 路径：v34 用隔离工程 `tessera_ps_v34`，须指 `results/bit_v34/tessera_ps_v34.bit` 并同步 `_mk_v34_scripts.py`）：`_program_v34.tcl`（source `results\exp\ps7_init_v34.tcl`）→ `_v34_board_all.tcl` → `_v34_verify_board.py` → 重烧 → `run_e1e2_v34.ps1 -Port COM11` → `_merge_hw_measure_v34.py`；**5/5 贪心 48/48**、T1/T2 与 tb 一致、E1/E2 与 v33 逐项一致（TTFT 1.037–8.095 ms、TPOT 1.094–1.169 ms/tok）；`hw_measure.csv` +21 → 233 行；结果见 docs/20 §23 与 docs/90 §34.7。

## 25. v35（v34 权重 + EMA 0.997 影子权重）构建与上板（12/26 19:27–19:54；**上板已验 12/26 20:00–20:02**）
- `scripts/bd_v35.tcl` / `scripts/bd_v35_impl.tcl`（复制 v34 版，`proj_name tessera_ps_v35`）→ synth 19:28:04–19:39:45（post-synth WNS +3.307）、impl 19:40:10–19:53:39（`BD_V35_IMPL_EXIT=0`）。
- impl **WNS +1.002 / WHS +0.060**（0 违例；42,763 endpoints）；LUT 26,084（49.03%）、FF 10,165（9.55%）、BRAM 116.5、DSP 74；bit `results/bit_v35/tessera_ps_v35.bit`（SHA256 `AB3E00F313E72AAF1F2A55AB0DA985D52F89648540F2845F55052F79D16EB249`，4,045,674 B）、xsa `results/bit_v35/tessera_ps_v35.xsa`（1,511,878 B）；`prj/tessera_ps/` 副本。
- 上板（**已验 12/26 20:00–20:02**）：`run_v35_board.ps1`（`_program_v35.tcl` source `results\exp\ps7_init_v35.tcl` → `_v35_board_all.tcl` → `_v35_verify_board.py` → 重烧 → `run_e1e2_v35.ps1` → `_merge_hw_measure_v35.py`）；**5/5 贪心 48/48**、T1/T2 与 tb 一致、E1/E2 与 v34 逐项一致；`hw_measure.csv` +21 → 254 行；结果见 docs/20 §24 与 docs/90 §36.5。
