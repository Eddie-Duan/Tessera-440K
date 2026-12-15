# Tessera-440K · PS 侧（Vitis 裸机）上板说明

## 一、硬件平台（已生成好，可直接用）

仓库里已经跑完全流程（BD → 综合 → 实现 → 比特流），产物：

| 文件 | 说明 |
|---|---|
| `prj/tessera_ps/tessera_ps.xpr` | Vivado 工程 |
| `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit` | 比特流（4,045,674 bytes） |
| `prj/tessera_ps/tessera_ps_v18.bit` | 板子当前验证用的 v18 比特流（v18 起支持采样 CTRL bit2/3） |
| `prj/tessera_ps/tessera_ps.xsa` | 给 Vitis 的硬件平台（含比特流） |
| `results/synth_ps/utilization.rpt`、`utilization_impl.rpt` | 资源报告 |

要重建（从零）：

```
D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -log results\bd_vivado.log ^
    -journal results\bd_vivado.jou -source scripts\bd.tcl -tclargs bitstream
```

注意：`-log/-journal` 要写在 `-tclargs` **前面**（`-tclargs` 会吞掉后面所有参数）。
只想验证 BD 连通性可以 `-tclargs bd`（约 1 分钟）。

## 二、Vitis 工程与源码位置

仓库里已有的 Vitis 工程在 `prj/vitis_gui/`（platform 工程 `tess_plat`，app 工程 `tess_app`）。

- **实际参与编译的源文件是 `prj/vitis_gui/tess_app/src/tess_main.c`**；
  `sw/tess_main.c` 是它的逐字节副本。改代码后两份要同步（`Copy-Item` 即可），
  仓库要求两份逐字节一致。
- 重建 ELF（**不需要打开 Vitis GUI**；`xsct` 对 `prj/vitis_ws` 那套旧工程用过，
  对 `prj/vitis_gui` 的 `app clean/build` 实测静默无效，不要用）：

  ```
  $env:PATH="D:\Xilinx\Vitis\2020.2\gnu\aarch32\nt\gcc-arm-none-eabi\bin;D:\Xilinx\Vitis\2020.2\bin;$env:PATH"
  cd prj\vitis_gui\tess_app\Debug
  & 'D:\Xilinx\Vitis\2020.2\data\emulation\qemu_win\unified_qemu_v5_0\make.exe' tess_app.elf
  ```

  产物 `prj/vitis_gui/tess_app/Debug/tess_app.elf`（约 268 KB）。
  编译/链接参数由 `Debug/src/subdir.mk` 与 `Debug/makefile` 给出：`arm-none-eabi-gcc
  -Wall -O0 -g3 -mcpu=cortex-a9 -mfpu=vfpv3 -mfloat-abi=hard`，链接 `Xilinx.spec`、
  `../src/lscript.ld` 与 BSP 的 `bsplib/lib`（`-lxil -lgcc -lc`）。
  本机 `make.exe` 来自 Vitis 的 qemu 目录（`data\emulation\qemu_win\unified_qemu_v5_0\make.exe`）。
  该流程已在 2026-12-15 实测通过（见 `results/fw/build.log`）。
- **BSP 的 stdin/stdout 不用改**：`tess_main.c` 自己定义了 `outbyte()`，
  `xil_printf` 的输出被钉在 `TESS_CONSOLE_UART` 指定的那一路串口上。

## 三、上板

1. 接电源 + JTAG 下载器 + USB-UART 线；串口工具设 **115200-8-N-1**、无流控。
   本板板载 CH340 枚举为 COM11（随插拔可能变号，以设备管理器为准）。
2. 下载 PL（v18）并初始化 PS：`results/_v18_board_all.tcl`（`connect` → `rst -system` →
   `fpga -file prj/tessera_ps/tessera_ps_v18.bit` → `ps7_init` → `ps7_post_config`）。
3. 下载固件并运行：`results/fw/_run_fw2.tcl`（`connect` → `targets ARM*#0` → `stop` →
   `dow prj/vitis_gui/tess_app/Debug/tess_app.elf` → `con`）。PL 已是 v18 时无需重烧 bit。

   ```
   D:\Xilinx\Vivado\2020.2\bin\xsdb.bat -eval "source results\_v18_board_all.tcl"
   D:\Xilinx\Vivado\2020.2\bin\xsdb.bat -eval "source results\fw\_run_fw2.tcl"
   ```

   或者 Vitis 里：Xilinx → Program FPGA，然后 Run As → Launch on Hardware。
4. 终端里会看到（`[tick]` 只在空闲且开机 30 s 内出现，每 10 s 一行，共 3 行）：

   ```
   [1] uart init ok
   [2] axi probe ok, STATUS=0x00000002
   ========================================
    Tessera-440K  (PL: 2 layer INT4 transformer)
    AXI-Lite base 0x43c00000
   ========================================
   prompt (<= 32 chars, Enter to run):
   > 
   [tick] 10 s alive
   > 
   ```

   敲字符（例如 `ROME0:`）→ **回车**。空回车用默认 prompt `It was the best of times, it was`
   （32 字节，恰好占满 `NP_MAX`）。PL 跑一次 prefill（NP 个 token）+ 生成 48 个 token（`TESS_NGEN`）；
   终端输出纯 ASCII，便于脚本采集/演示：

   ```
   ROME0:
   [3] enter pressed, n=6
   [4] start, CTRL=0x00000005 mode=sample T=1
   [tok] 1 ' ' (32)
   ...
   [tok] 48 'e' (101)
   [5] done, cycles=13250569 (265.011 ms @50MHz)
   [perf] TTFT=22.389ms TPOT=5.162ms decode=193.7 tok/s e2e=181.1 tok/s (48 tok, 265.018ms)
   [out]  And so every the say so the seemered in the see
   [tok] 48 token(s) popped, FIFO now empty

   prompt (<= 32 chars, Enter to run):
   > 
   ```

   说明：
   - 默认生成模式是**采样 T=1**（`CTRL=0x5`，bit2=1）：v16 权重在贪心（`CTRL=0x1`）下会塌缩成
     `"the seemether the say ..."`，采样 T=1 才读得像英文；LFSR 种子固定 → 同一 prompt 逐位可复现。
     要回到贪心把 `tess_main.c` 里的 `TESS_GEN_CTRL` 改成 `CTRL_START` 即可。
   - 空回车默认 prompt 的输出：`[out]  and the state of the sear the light and the see`。
   - 每个 token 一行 `[tok] i 'c' (十进制)`（非可打印打十六进制）；遇到 EOS（低 8 位 = 0x02）
     打 `[eos] ...` 提前结束，EOS 不写进 `[out]`（某些 token 低 8 位恰为 0x02，属误触发）。
   - `[perf]`：TTFT（首个 token 时刻 − 启动时刻）、TPOT（相邻 token 间隔均值）、
     decode（TPOT 倒数）、e2e（总时长倒数）；均为纯 ASCII。
   - 输入只回显用户敲的可打印字符，支持退格（`\b \b` 擦除）；超过 32 字节的输入忽略；
     CRLF 的 LF 会被吃掉，不会当成第二次空回车。
5. 想连续输入就继续敲下一行 prompt，程序会一直循环。

## 四、寄存器（与 `rtl/tess_axil.sv` 一致）

| 偏移 | 名称 | 说明 |
|---|---|---|
| 0x00 | CTRL | bit0=start，bit1=soft_reset，bit2=采样使能（1=采样，0=贪心），bit3=采样温度（1=T≈2，0=T=1） |
| 0x04 | NP | prompt 长度 1..32 |
| 0x08 | PROMPT | 写：低 8 位一个字节，指针自增；写 0x100 清指针；读=指针 |
| 0x0C | STATUS | bit0=busy，bit1=done（sticky，写 start 时清除） |
| 0x10 | TOKEN | 读：弹出 FIFO 头（低 8 位）；空时 bit8=1 |
| 0x14/0x18 | CYCLES | 最近一次推理周期数低/高 16 位 |
| 0x40..0xC7F | LCDTXT | 兼容窗口：PS 只写影子寄存器（读回 0）；PL 自己画 LCD |

基地址 `0x43C0_0000`（4 KB）。Vitis 生成的 `xparameters.h` 里是
`XPAR_TESS_AXIL_0_BASEADDR`（代码里对三种可能的名字都做了兼容）。

**LCD**：由 PL 自己画，PS 侧不再整屏刷屏。写 NP 时 PL 把 `> prompt` 画到第 1 行，
之后每出一个 token 追加到第 2 行起；第 0 行是 PL 自己写的标题 `TESSERA-440K`。
`tess_main.c` 里的 `lcd_put()`/`lcd_clear_body()` 只写 LCDTXT 兼容影子寄存器，保留不动。

## 五、串口没输出时的排查顺序

1. 换 `TESS_CONSOLE_UART` 0/1（0=UART0/MIO14-15，1=UART1/MIO48-49），重新 Build；
2. 确认下载的是这一版比特流（PS 供时钟/复位，`sys_clk`/`sys_rst_n` 引脚已不再使用）；
3. Program FPGA 之后必须重新 Run，否则跑的是旧 ELF；
4. `STATUS` 一直 busy 不 done → PL 没收到时钟：确认 BD 里 FCLK_CLK0 = 50 MHz；
5. 确认没有别的进程（串口助手/上一个采集脚本）占着 COM 口，并先 `DiscardInBuffer` 再读。
