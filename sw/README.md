# Tessera-440K · PS 侧（Vitis 裸机）上板说明

## 一、硬件平台（已生成好，可直接用）

仓库里已经跑完全流程（BD → 综合 → 实现 → 比特流），产物：

| 文件 | 说明 |
|---|---|
| `prj/tessera_ps/tessera_ps.xpr` | Vivado 工程 |
| `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit` | 比特流（4,045,674 bytes） |
| `prj/tessera_ps/tessera_ps.xsa` | 给 Vitis 的硬件平台（含比特流） |
| `results/synth_ps/utilization.rpt`、`utilization_impl.rpt` | 资源报告 |

要重建（从零）：

```
D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -log results\bd_vivado.log ^
    -journal results\bd_vivado.jou -source scripts\bd.tcl -tclargs bitstream
```

注意：`-log/-journal` 要写在 `-tclargs` **前面**（`-tclargs` 会吞掉后面所有参数）。
只想验证 BD 连通性可以 `-tclargs bd`（约 1 分钟）。

## 二、Vitis 建 PS 工程

1. File → New → Platform Project，选 `prj/tessera_ps/tessera_ps.xsa`，
   处理器 `ps7_cortexa9_0`，OS `standalone`，然后 Build。
   （命令行等价写法见 `results/_vitis3.tcl`；本机已经这样建过一遍并通过。）
2. Application Project（模板选 Empty Application），把 `sw/tess_main.c` 拷进 `src/`。
3. Build → 得到 `.elf`。
   **BSP 的 stdin/stdout 不用改**：`tess_main.c` 自己定义了 `outbyte()`，
   `xil_printf` 的输出被钉在 `TESS_CONSOLE_UART` 指定的那一路串口上。

## 三、上板

1. 接电源 + JTAG 下载器 + USB-UART 线；串口工具设 **115200-8-N-1**、无流控。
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

   或者 Vitis 里：Xilinx → Program FPGA，然后 Run As → Launch on Hardware。

3. 终端里会看到：

   ```
   ========================================
    Tessera-440K  (PL: 2 layer INT4 transformer)
    AXI-Lite base 0x43c00000
   ========================================
   prompt (<= 32 chars, Enter to run):
   >
   ```

   敲字符（例如 `tessera!`）→ **回车**。空回车用默认 prompt `tessera!`。
   PL 跑一次 prefill（NP 个 token）+ 生成 16 个 token；
   终端逐个打印 `[n] 'c' (十进制)`，LCD 第 1 行显示 prompt、第 2 行起显示输出。
   LCD 第 0 行是 PL 自己写的标题 `TESSERA-440K`。

4. 想连续输入就继续敲下一行 prompt，程序会一直循环。

## 四、寄存器（与 `rtl/tess_axil.sv` 一致）

| 偏移 | 名称 | 说明 |
|---|---|---|
| 0x00 | CTRL | bit0=start，bit1=soft_reset |
| 0x04 | NP | prompt 长度 1..32 |
| 0x08 | PROMPT | 写：低 8 位一个字节，指针自增；写 0x100 清指针；读=指针 |
| 0x0C | STATUS | bit0=busy，bit1=done（sticky，写 start 时清除） |
| 0x10 | TOKEN | 读：弹出 FIFO 头（低 8 位）；空时 bit8=1 |
| 0x14/0x18 | CYCLES | 最近一次推理周期数低/高 16 位 |
| 0x40..0xC7F | LCDTXT | 写字符到 LCD 线性字符缓冲（行*100+列，0x40 → 行0列0；3072 B） |

基地址 `0x43C0_0000`（4 KB）。Vitis 生成的 `xparameters.h` 里是
`XPAR_TESS_AXIL_0_BASEADDR`（代码里对三种可能的名字都做了兼容）。

LCDTXT 窗口 0x40..0xC7F = 3072 字节，覆盖 100×30 = 3000 个字符；字符索引按 3000
取模（写 +3000..+3071 回卷到 0..71），所以 30 行可以整屏写，`LCD_ROWS_AXI` = 30。
窗口外（0xC80..0xFFF）的访问读回 0、写忽略，但 AXI 从机仍会正常返回 `bvalid`/`rvalid`。

## 五、串口没输出时的排查顺序

1. 换 `TESS_CONSOLE_UART` 0/1（0=UART0/MIO14-15，1=UART1/MIO48-49），重新 Build；
2. 确认下载的是这一版比特流（PS 供时钟/复位，`sys_clk`/`sys_rst_n` 引脚已不再使用）；
3. Program FPGA 之后必须重新 Run，否则跑的是旧 ELF；
4. `STATUS` 一直 busy 不 done → PL 没收到时钟：确认 BD 里 FCLK_CLK0 = 50 MHz。
