# Tessera-440K · PS 侧（Vitis 裸机）上板说明（v21：BPE 词表 + 9-bit token）

## 一、硬件平台

仓库里已经跑完全流程（BD → 综合 → 实现 → 比特流），产物：

| 文件 | 说明 |
|---|---|
| `prj/tessera_ps/tessera_ps.xpr` | Vivado 工程 |
| `prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit` | 比特流（4,045,674 bytes） |
| `prj/tessera_ps/tessera_ps_v21.bit` | **v21 上板比特流**（BPE 9-bit 协议 + int8 权重 + PL detokenizer）——由 `scripts/bd.tcl -force bitstream` 生成（约 13 min），若文件尚未出现见 docs/30_build.md 的 v21 流程 |
| `prj/tessera_ps/tessera_ps_v20.bit` / `tessera_ps_v18.bit` | 旧版（v20 字节 int8 / v18 字节 int4），仅供回退；**与 v21 固件协议不兼容，不能混用** |
| `prj/tessera_ps/tessera_ps.xsa` | 给 Vitis 的硬件平台（含比特流） |
| `results/synth_ps/utilization.rpt`、`utilization_impl.rpt` | 资源报告 |

**版本对应关系（重要）**：v21 固件写 9-bit prompt token、按 `bit9` 判 TOKEN FIFO 空；v20/v18 的 PL 是 8-bit 字节协议（bit8=空、清指针 0x100）。因此 v21 ELF 只能配 v21 bit 跑，旧 bit 上会读错/跑飞。

v21 的 PL 自带 detokenizer：写 NP 时 PL 把 prompt（9-bit token → `mem/hex/detok.mem` 文本）画到 LCD 第 1 行，之后每出一个 token 把解码文本追加到第 2 行起；PS 不写 LCDTXT。

要重建 bit（从零）：

```
D:\Xilinx\Vivado\2020.2\bin\vivado.bat -mode batch -log results\bd_vivado.log ^
    -journal results\bd_vivado.jou -source scripts\bd.tcl -tclargs bitstream
```

注意：`-log/-journal` 要写在 `-tclargs` **前面**（`-tclargs` 会吞掉后面所有参数）。
只想验证 BD 连通性可以 `-tclargs bd`（约 1 分钟）。

## 二、源码、表与构建

### 源文件

| 文件 | 说明 |
|---|---|
| `sw/tess_main.c` | 主程序：UART 收行 → BPE 编码 → 写 NP/PROMPT → CTRL.start → 收 token → decode → 打印 `[tok]`/`[perf]`/`[out]` |
| `sw/tess_tok.h` | BPE 表（由 `tools/tessera/bpe/emit_fw_tables.py` 从 `tokenizer.json` **生成**，勿手改）：512 条 decode（每条 ≤7 B + len，EOS id0=0 字节）、422 对 merge（rank 顺序，id=90+m）、base 字节→id 表（90 字节，表外→`TESS_TOK_BAD`） |
| `sw/tess_tok_selftest.c` | C 侧自测（主机 gcc 编译；含默认 prompt、`tessera!`、`First:\n\n`、`ROMEO:`、`zzzzzzzz`、decode 向量、随机/往返；`--batch` 给 Python 对拍用） |
| `sw/tess_tok_selftest.py` | Python 对拍：C 表 vs `tokenizer.json`；C encode/decode vs `bpe.py`（固定 + 随机向量） |
| `tools/tessera/bpe/emit_fw_tables.py` | 生成 `sw/tess_tok.h`（校验 tokenizer 不变量：512/90/422、EOS=0、无其他 id 含 0x02、merge 拼接一致、decode ≤7 B） |

重新生成表 / 跑自测（主机）：

```
python tools\tessera\bpe\emit_fw_tables.py
C:\msys64\mingw64\bin\gcc.exe -O2 -Wall -Wextra -o sw\tess_tok_selftest.exe sw\tess_tok_selftest.c
.\sw\tess_tok_selftest.exe
python sw\tess_tok_selftest.py
```

（2026-12-16 实测：C `24 passed, 0 failed`；Python `1133 passed, 0 failed`，日志 `results/fw/v21_selftest.log`。）

### 实际参与编译的源文件

- **实际参与编译的源文件是 `prj/vitis_gui/tess_app/src/tess_main.c` 与 `src/tess_tok.h`**；
  `sw/` 下是它们的逐字节副本。改 `sw/` 后两份要同步（`Copy-Item` 即可），仓库要求逐字节一致。
- 重建 ELF（**不需要打开 Vitis GUI**；`xsct` 对 `prj/vitis_ws` 那套旧工程用过，
  对 `prj/vitis_gui` 的 `app clean/build` 实测静默无效，不要用）：

  ```
  $env:PATH = "D:\Xilinx\Vitis\2020.2\gnu\aarch32\nt\gcc-arm-none-eabi\bin;D:\Xilinx\Vitis\2020.2\gnuwin\bin;D:\Xilinx\Vitis\2020.2\bin;" + $env:PATH
  cd prj\vitis_gui\tess_app\Debug
  & 'D:\Xilinx\Vitis\2020.2\gnuwin\bin\make.exe' clean
  & 'D:\Xilinx\Vitis\2020.2\gnuwin\bin\make.exe' all
  ```

  产物 `prj/vitis_gui/tess_app/Debug/tess_app.elf`（v21 约 286 KB）。
  编译/链接参数由 `Debug/src/subdir.mk` 与 `Debug/makefile` 给出：`arm-none-eabi-gcc
  -Wall -O0 -g3 -mcpu=cortex-a9 -mfpu=vfpv3 -mfloat-abi=hard`，链接 `Xilinx.spec`、
  `../src/lscript.ld` 与 BSP 的 `bsplib/lib`（`-lxil -lgcc -lc`）。
  （`gnuwin\bin\make.exe` 与 `data\emulation\qemu_win\unified_qemu_v5_0\make.exe` 均可；
  2026-12-16 实测日志见 `results/fw/build_v21.log`。）
  如果偏好 Vitis GUI：打开 `prj/vitis_gui` workspace → Project Explorer → `tess_app` →
  右键 **Build Project**（或先 Clean 再 Build），产物同上；改 `sw/` 后务必先把两个文件拷进 `src/`。
- **BSP 的 stdin/stdout 不用改**：`tess_main.c` 自己定义了 `outbyte()`，
  `xil_printf` 的输出被钉在 `TESS_CONSOLE_UART` 指定的那一路串口上。

## 三、上板

1. 接电源 + JTAG 下载器 + USB-UART 线；串口工具设 **115200-8-N-1**、无流控。
   本板板载 CH340 枚举为 COM11（随插拔可能变号，以设备管理器为准）。
2. 下载 PL（**v21**）并初始化 PS + 下载固件：用 `results/_program_v21.tcl`
   （`connect` → `rst -system` → `ps7_init` → `fpga -file prj/tessera_ps/tessera_ps_v21.bit`
   → `dow prj/vitis_gui/tess_app/Debug/tess_app.elf` → `con`）：

   ```
   D:\Xilinx\Vivado\2020.2\bin\xsdb.bat -eval "source results\_program_v21.tcl"
   ```

   或者分两步（PL 已是 v21 bit 时只需第二步，即 `results/fw/_run_fw2.tcl` 的 `stop` → `dow` → `con`；
   注意 `_v18_board_all.tcl` 是 v18 时代脚本，烧的是 v18 bit，别拿来配 v21 固件）：

   ```
   D:\Xilinx\Vivado\2020.2\bin\xsdb.bat -eval "source results\_v21_board_all.tcl"   # 只需其中 connect→fpga v21→ps7_init
   D:\Xilinx\Vivado\2020.2\bin\xsdb.bat -eval "source results\fw\_run_fw2.tcl"       # connect → ARM#0 stop → dow ELF → con
   ```

   或者 Vitis 里：Xilinx → Program FPGA，然后 Run As → Launch on Hardware。
3. 终端里会看到（`[tick]` 只在空闲且开机 30 s 内出现，每 10 s 一行，共 3 行）：

   ```
   [1] uart init ok
   [2] axi probe ok, STATUS=0x00000002
   ========================================
    Tessera-440K  (PL: 2 layer INT4 transformer)
    AXI-Lite base 0x43c00000  tokens: 9-bit BPE (0=EOS)
   ========================================
   prompt (<= 32 BPE tokens, Enter to run; \n = newline):
   > 
   [tick] 10 s alive
   > 
   ```

   敲 prompt → **回车**。空回车用默认 prompt `It was the best of times, it was`
   （32 字节，BPE 编码恰好 12 个 token）。终端输出纯 ASCII，便于脚本采集/演示：

   ```
   It was the best of times, it was
   [3] enter pressed, n=12 token(s), prompt=32 byte(s)
   [enc] ids=[39,93,162,121,62,409,149,287,355,170,83,135]
   [4] start, CTRL=0x00000001 mode=greedy
   [tok] 1 id=98 ', ' (2 B)
   [tok] 2 id=121 'the ' (4 B)
   [tok] 3 id=73 'm' (1 B)
   ...
   [tok] 48 id=94 's ' (2 B)
   [5] done, cycles=...
   [perf] TTFT=...ms TPOT=...ms decode=...tok/s e2e=...tok/s (48 tok, ...ms)
   [out] , the most most side of fave the mooccertained and side the mootty of so me.  It was a days 
   [tok] 48 token(s) popped, FIFO now empty

   prompt (<= 32 BPE tokens, Enter to run; \n = newline):
   > 
   ```

   （上面 `[tok]`/`[out]` 是按 **2026-12-16 08:37 冻结**的 `mem/` BPE-int8 权重离线算出的默认 prompt
   预期；`[out]` 首字符是 `, `、末尾有 1 个空格。重算：`python results\fw\_v21_freeze_expect.py`，
   结果在 `results/fw/v21_offline_expect.log`。）

   说明：
   - **默认生成模式是贪心**（`CTRL=0x1`），与板上 golden（`tools/tessera/gen_board_prompts.py`
     的贪心 48 token）及 `results/_v21_board_all.tcl` 的口径一致；v21 BPE 权重贪心输出已是成词文本。
     要改成采样 T=1（`CTRL=0x5`）或 T=2（`CTRL=0xD`）：把 `tess_main.c` 的 `TESS_GEN_CTRL`
     改成 `(CTRL_START | CTRL_SAMPLE)` 或 `(CTRL_START | CTRL_SAMPLE | CTRL_TEMP2)` 即可。
   - prompt 编码：UART 原文 → BPE 贪心编码（rank 优先，与 `bpe.py` 逐 token 一致）；输入里
     **`\n` 两个字符会展开成换行字节 0x0A**（方便直接敲 `First:\n\n`，与 golden 的 `First:\n\n` 同义）；
     编码结果打印在 `[enc] ids=[...]`，可用于和 Python/板上 golden 对 `[enc]` 核对。
   - 表外字节（可打印 ASCII 里 `# < > @ \ ^ ~` 以及控制/高位字节不在 90 字节 base 词表内）降级为
     空格并打印 `[warn] byte 0x.. not in tokenizer alphabet, mapped to space`（每个不同字节一次）；
     超过 32 个 token 时截断到前 32 个并提示 `[warn] ... truncated to first 32`。
   - 每个 token 一行 `[tok] i id=NNN 'text' (L B)`（文本里换行/回车/TAB 打成 `\n`/`\r`/`\t`，
     其他非可打印打 `\xNN`）；`[out]` 是生成文本的单行纯 ASCII 汇总（换行写两个字符 `\n`）。
   - 生成到 id 0（EOS）时打印 `[eos] id=0 at token i, generation stops` 并提前结束（不过 PL 仍会
     把本轮 48 个 token 跑完，固件会等它 done 再收下一行）；未遇 EOS 则 48 个 token 收满。
     *注意*：冻结 golden 的 3 组 prompt（`zzzzzzzz`/`First:\n\n`/`ROMEO:`）48 token 内都没有 id 0，
     所以串口 `[tok]`/`[out]` 与 golden 文本一致。含 id 0 的是 `tessera!`（不在 golden 里；JTAG
     `greedy_tessera` 用例）：第 1 个 token 就是 EOS，串口按任务书遇 EOS 即停 → `[eos] id=0 at
     token 1, generation stops` + `[out] `（空文本）；而 JTAG `results/_v21_board_all.tcl` 直接读
     FIFO 的 48 token 对拍仍是 `[0,39,93,...]`，不受影响。
   - `[perf]`：TTFT（首个 token 时刻 − START 时刻）、TPOT（相邻 token 间隔均值）、
     decode（TPOT 倒数）、e2e（总时长倒数）；纯 ASCII。
   - 输入只回显用户敲的可打印字符，支持退格（`\b \b` 擦除）；一行原文最多 128 字节，超出忽略；
     CRLF 的 LF 会被吃掉，不会当成第二次空回车。
4. 想连续输入就继续敲下一行 prompt，程序会一直循环。

## 四、寄存器（v21，与 `rtl/tess_axil.sv` 一致）

| 偏移 | 名称 | 说明 |
|---|---|---|
| 0x00 | CTRL | bit0=start，bit1=soft_reset，bit2=采样使能（1=采样，0=贪心），bit3=采样温度（1=T≈2，0=T=1） |
| 0x04 | NP | prompt token 数 1..32（v21 为 BPE token 数，不是字节数） |
| 0x08 | PROMPT | 写：`w_data[9:0]==0x200` 清指针；否则存 `w_data[8:0]` = 一个 9-bit token，指针自增（0..31 回卷）；读=指针 |
| 0x0C | STATUS | bit0=busy，bit1=done（sticky，写 start 时清除） |
| 0x10 | TOKEN | 读：弹出 FIFO 头；`bit9=1` 表示 FIFO 空，否则 `bits[8:0]` = token id（0=EOS） |
| 0x14/0x18 | CYCLES | 最近一次推理周期数低/高 16 位 |
| 0x40..0xC7F | LCDTXT | 兼容窗口（PS 不再写；v21 起 PL 自己画 LCD/prompt/token 文本） |

基地址 `0x43C0_0000`（4 KB）。Vitis 生成的 `xparameters.h` 里是
`XPAR_TESS_AXIL_0_BASEADDR`（代码里对三种可能的名字都做了兼容）。

**LCD**：由 PL 自己画，PS 侧完全不写 LCDTXT。写 NP 时 PL 用 detok 把 `> prompt` 画到第 1 行，
之后每出一个 token 用 detok 把文本追加到第 2 行起；第 0 行是 PL 自己写的标题 `TESSERA-440K`。

## 五、串口没输出时的排查顺序

1. 换 `TESS_CONSOLE_UART` 0/1（0=UART0/MIO14-15，1=UART1/MIO48-49），重新 Build；
2. 确认下载的是这一版比特流（**v21 固件必须配 v21 bit**；v20/v18 是 8-bit 协议，不兼容）；
3. Program FPGA 之后必须重新 Run，否则跑的是旧 ELF；
4. `STATUS` 一直 busy 不 done → PL 没收到时钟：确认 BD 里 FCLK_CLK0 = 50 MHz；
5. 确认没有别的进程（串口助手/上一个采集脚本）占着 COM 口，并先 `DiscardInBuffer` 再读。
