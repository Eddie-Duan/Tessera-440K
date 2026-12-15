# fw-ui 任务报告（task-5）

日期：2026-12-15 ｜ 范围：`sw/`、`prj/vitis_gui/tess_app/`（源码 + 构建产物）、`results/fw/`
未改 `rtl/`、`mem/`、`tools/`；未写 SD 卡；PL 仍为 v18，未重烧 bit。

## 结论（TL;DR）

- **固件改完并重建成功**：2 份源码逐字节一致（SHA256 `F0E7E547…F5DC49`），新 ELF
  `prj/vitis_gui/tess_app/Debug/tess_app.elf` 由无 GUI 的 `make` 构建（17:23:55，267,900 B），
  已用 JTAG `dow + con` 下载并在 COM11 实测通过。
- **串口输出已干净**：逐字节 `got byte` 回显删除；`[perf]`/`[eos]`/`[tok]`/`[tick]` 全纯 ASCII；
  `[tick]` 改为空闲时每 10 s 一行且仅开机前 30 s（3 行）；新增 `[out]` 一行生成文本；
  默认 prompt 改为 32 B 散文句；默认生成模式改为**采样 T=1**（贪心在 v16 权重下塌缩）。
- **顺手修了一个丢尾 token 的固件竞态**：原实现偶发 48 个 token 只收到 47 个（最后一个留在 FIFO
  被下一轮预排空丢掉）；改为"看到 `STATUS.done` 后再排空一次 FIFO"后，同一 prompt 连续 4 次
  均 48 token、逐位一致。
- 默认 prompt 实测：`It was the best of times, it was` →
  `[out]  and the state of the sear the light and the see`（48 token）。
- 板子现在跑的就是新 ELF（prompt 循环中）。

## 1. 改了什么（`prj/vitis_gui/tess_app/src/tess_main.c` = `sw/tess_main.c`，506 行）

关键位置均指 `prj/vitis_gui/tess_app/src/tess_main.c`：

| 项 | 改动 | 位置 |
|---|---|---|
| 逐字节回显 | 删掉旧 `[5] got byte ...`；只回显用户键入的可打印字符，退格用 `"\b \b"` 擦除；超过 32 B 忽略；CRLF 的 LF 被 `skip_lf` 吃掉，不会误触发第二次空回车 | 330–385 行 |
| `[tick]` 心跳 | 1 s → **10 s**；且只在开机前 30 s 打 3 行（`TESS_TICK_S=10`、`TESS_TICK_N=3`），仅空闲（`np==0`）时打，避免打断推理输出；行末重打 `> ` | 79–80、224–238 行 |
| 阶段调试行 | 删掉 `[5]`/`[6]` 逐字节与旧 `[7]`/`[8]` 刷屏；保留 `[1] uart init ok`、`[2] axi probe ok`、`[3] enter pressed, n=N`、`[4] start, CTRL=0x.. mode=..`、`[5] done, cycles=.. (X ms @50MHz)` | 307–322、370–395、445–465 行 |
| `[perf]` | 纯 ASCII：`[perf] TTFT=..ms TPOT=..ms decode=..tok/s e2e=..tok/s (N tok, X ms)`；中文括号/单位全去掉；仅 1 token 或无 token 的边界分支也纯 ASCII | 470–500 行 |
| 默认 prompt | `"tessera!"` → `"It was the best of times, it was"`（32 B，占满 `NP_MAX`）；空回车时先回显该 prompt 再跑 | 294 行、378–382 行 |
| 默认生成模式 | `TESS_GEN_CTRL = CTRL_START \| CTRL_SAMPLE`（CTRL=0x5，采样 T=1）；`TESS_GEN_MODE` 字符串随之变 `sample T=1`；改回贪心只需 `TESS_GEN_CTRL` 改 `CTRL_START` | 102–122 行 |
| `[out]` 汇总行 | 新增：只收集可打印 token 拼成一行，跑完后打印，便于阅读/采集（EOS 不写入） | 241–288 行、500 行 |
| 丢尾 token 竞态 | 新增 `tok_drain()`；主循环在 `STATUS.done` 后再排空一次 FIFO（`done_sticky` 一定在最后一个 token 入队后才置位） | 241–288、423–441 行 |
| `[tok]` 行 | 保留每 token 一行 `[tok] i 'c' (d)`（非可打印打十六进制）；EOS 打 `[eos] 0x02 at token i` 并提前停 | 259–281 行 |
| LCD | **未改 RTL、未改 PL 行为**：LCD 仍由 PL 自己画（写 NP 画 `> prompt` 到第 1 行、token 追加到第 2 行起、第 0 行是 PL 标题）。PS 侧本来就没写屏（`LCD_ROWS_AXI=1` 下 `lcd_put` 只写 LCDTXT 兼容影子寄存器），保持不动；字符与旧版一致（token 的 ASCII 仍经 `lcd_put` 调一次，行为不变） | 28–30、457 行注释 |

说明：`prj/vitis_gui/tess_app/src/tess_main.c` 是**实际编译**的源；`sw/tess_main.c` 此前是旧副本
（16 token 时代），已 `Copy-Item` 同步为逐字节一致，并更新 `sw/README.md`（输出格式、默认 prompt、
48 token、采样模式、寄存器 CTRL bit2/3、无 GUI 构建命令、上板流程）。

## 2. 默认 prompt / 模式的选择依据（先离线、再上板）

- 离线 harness `tools/tessera/train.py`（`load_net_from_npz(..., hard=True)` + `generate`）与板上贪心结果逐字节一致。
- **贪心（CTRL=0x1）在 v16 权重下塌缩**：所有候选 prompt 都变成 `the seemether the say the say ...` 一类循环。
- 于是做了一轮板上采样扫描（`results/fw/_try_board_sampling*.tcl/.log`，CTRL=0x5，n=48；采样 T=1，LFSR 固定种子 → 可复现）：
  - p1 `The sun rose over the quiet town` → ` and the state of the sear the light and the see`（与 q9 同输出）
  - q9 `It was the best of times, it was` → ` and the state of the sear the light and the see` ← **选中**
  - q8 `The sun was setting behind the ` → ` and the state on the sear the he had prites the`
  - q4 `He walked into the room and saw` → ` at the for the was the are so the comming the s`
  - `ROME0:` → ` And so every the say so the seemered in the see`
  - 17 个候选里 q9/p1 的英文最像样且 48 token 无 EOS。
- 选 q9：长度正好 32 B（占满 `NP_MAX`，顺带验证边界），输出流畅、无 EOS、可复现。
- 注：之前扫描里的 p16 用的是 `"ROMEO:"`（字母 O），而固件/lead 用的是 `"ROME0:"`（数字 0）；
  `rtl/sched.sv` 的 LFSR 种子是 `0xA5C35A3C ^ XOR(prompt bytes)`，两者 prompt 不同，输出不同属正常，不是 bug。

## 3. 源码关系与 ELF 构建方式

- **app 源码位置**：`prj/vitis_gui/tess_app/src/tess_main.c`（平台工程 `prj/vitis_gui/tess_plat`）。
  `sw/tess_main.c` 是副本，非链接。已同步并核对 SHA256 相同。
- **构建方式**：**不需要 Vitis GUI，也不需要 xsct/vitis CLI**（`vitis_ws` 旧工程的 `app clean/build` 静默无效的坑已绕过）。
  `Debug/makefile` 是自包含的，直接用 Vitis 自带的 `arm-none-eabi-gcc` 与 qemu 目录里的 GNU make：

  ```powershell
  $env:PATH="D:\Xilinx\Vitis\2020.2\gnu\aarch32\nt\gcc-arm-none-eabi\bin;D:\Xilinx\Vitis\2020.2\bin;$env:PATH"
  cd prj\vitis_gui\tess_app\Debug
  & 'D:\Xilinx\Vitis\2020.2\data\emulation\qemu_win\unified_qemu_v5_0\make.exe' tess_app.elf
  ```

  实测：exit 0，仅 `xtime_l.h` 的 pragma note，无 warning；`text=31272 data=1176 bss=22672`；
  完整日志 `results/fw/build.log`。产出的 `tess_app.elf` 267,900 B（17:23:55）。
  命令 `make tess_app.elf` 是特意绕开 `size` 目标里依赖 `tee` 的写法；增量编译只重编了 `tess_main.c` 并重链。
- 上板：`results/fw/_run_fw2.tcl`（`connect → targets ARM*#0 → stop → dow <elf> → con`，PL v18 不动）；
  验收抓取脚本 `results/fw/_capture2.ps1`（开 COM11 → 调 xsdb dow+con → 空闲 34 s → 依次发空回车、
  `ROME0:`×2、退格、CRLF）。原始输出 `results/fw/uart_after.log`（315 行，7306 B）。

## 4. 串口实测（COM11，115200-8-N-1；`results/fw/uart_after.log`）

**启动 + tick**（17:24:16 dow+con 后，空闲 34 s）：

```
[1] uart init ok
[2] axi probe ok, STATUS=0x00000002
...
prompt (<= 32 chars, Enter to run):
> 
[tick] 10 s alive
> 
[tick] 20 s alive
> 
[tick] 30 s alive
> 
```
→ 10/20/30 s 各一行，40 s 后不再打印（后面空闲窗口无 tick）。无逐字节回显。

**空回车（默认 prompt）**：

```
It was the best of times, it was
[3] enter pressed, n=32
[4] start, CTRL=0x00000005 mode=sample T=1
...
[tok] 48 'e' (101)
[5] done, cycles=18024425 (360.488 ms @50MHz)
[perf] TTFT=113.809ms TPOT=5.248ms decode=190.5 tok/s e2e=133.1 tok/s (48 tok, 360.495ms)
[out]  and the state of the sear the light and the see
[tok] 48 token(s) popped, FIFO now empty
```

**`ROME0:` 连续 2 次（确定性；与扫描 q 无关，prompt 用数字 0）**：

```
ROME0:
[3] enter pressed, n=6
[4] start, CTRL=0x00000005 mode=sample T=1
...
[tok] 48 'e' (101)
[5] done, cycles=13250569 (265.011 ms @50MHz)
[perf] TTFT=22.389ms TPOT=5.162ms decode=193.7 tok/s e2e=181.1 tok/s (48 tok, 265.018ms)
[out]  And so every the say so the seemered in the see
[tok] 48 token(s) popped, FIFO now empty
```
第 2 次：cycles、perf（TTFT 22.388 ms）、48 token、`[out]` 完全相同。

**退格**（`ROME0X` + 0x08 + `:` + 回车）：`n=6`，输出同 `ROME0:`（回显 `ROME0X` 后 `\b \b` 擦掉 X）。
**CRLF**（`ROME0:` + `\r\n`）：只产生一次 `[3] enter pressed, n=6`，LF 被吃掉，未触发空回车。

**竞态修复前后**：修复前同 prompt 第 2 次只收到 47 token（`[out]` 少结尾 `e`，cycles 相同、无 EOS）；
修复后 4 次运行均 48 token。根因：`rtl/sched.sv` 的 `S_FIN` 先把最后一个 token 压入 FIFO、约 2 拍后
`S_DONE` 才置 `done`，而 `TOKEN` 与 `STATUS` 是两次独立 AXI 读，可能一前一后落在入队两侧 →
看到 FIFO 空 + done 就退出，尾 token 留在 FIFO，被下一轮开跑前的预排空丢掉。

## 5. 剩余问题 / 未做

- 贪心模式（CTRL=0x1）在 v16 权重下仍塌缩（权重/训练问题，非固件问题）；固件默认已切采样 T=1，
  想切回贪心改 `TESS_GEN_CTRL` 一行即可。
- TTFT 随 prompt 长度增长（prefill 约 3 ms/token）：32 B 默认 prompt TTFT≈113.8 ms、ROME0:(6 B)≈22.4 ms；
  decode 段稳定 ≈190–194 tok/s。与 docs/90 记录的旧值（TTFT 22.37 ms / TPOT 5.14 ms / 194.6 tok/s，ROME0:）量级一致。
- EOS 判据是"token 低 8 位 == 0x02"：v16 的 BPE 词表里存在低 8 位为 0x02 的普通 token，可能误触发提前结束
  （扫描里 p6 在第 40 个 token 触发过一次）；属既有设计，未改 RTL/权重。
- LCD：未改 RTL，仍由 PL 画（第 1 行 prompt、第 2 行起 token；PS 不刷屏）。PS 侧仍对每个 token 调一次
  `lcd_put`，在 `LCD_ROWS_AXI=1` 下只写兼容影子寄存器，与改前行为一致。
- `[tok]` 每 token 一行使一次推理在串口上约 2 s（115200），是"保留 token 输出"的直接结果；如需更紧凑可后续加开关。
- 根目录 `README.md` 里旧的 `tessera!`/16 token/`[n] 'c'` 描述未动（不在本任务写范围）；`sw/README.md` 已更新。
- 板上当前运行新 ELF（PL v18）；未写 SD 卡；未改比特流。
