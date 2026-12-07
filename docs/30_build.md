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
