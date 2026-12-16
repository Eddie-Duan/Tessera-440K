# v21 固件侧报告（BPE tokenizer + 9-bit 协议）

日期：2026-12-16（08:07–08:18，08:38–08:42 冻结数据对齐复核）｜执行：fw｜任务：共享板 **task-13**（固件 BPE tokenizer + 9-bit 协议）
依据：`results/exp/_v21_bpe_plan.md` §3/§5/§7、lead 消息（08:07 任务、08:11 无头编译流程）、py 消息（08:38 v21 数据冻结）

## 0. 结论速览

| 项 | 结果 |
|---|---|
| `tools/tessera/bpe/emit_fw_tables.py` → `sw/tess_tok.h` | ✅ 已生成，`base=90 merges=422 vocab=512 eos_id=0 max_bytes=7`；与 tokenizer.json 逐项校验通过 |
| `sw/tess_main.c` 重写为 v21 | ✅ 9-bit 协议、BPE encode/decode、默认 prompt 12 token、`[enc]`/`[tok]`/`[out]`/`[perf]` 纯 ASCII、`[tick]` 保留（10 s、开机 30 s 内 3 行） |
| 自测（C + Python 对拍 `bpe.py`） | ✅ C `24 passed, 0 failed`；Python `1133 passed, 0 failed`（encode 410 + decode 712） |
| 新 ELF 无头编译 | ✅ **不需要 Vitis GUI**；`make clean; make all` exit 0，无 warning/error |
| ELF 产物 | `prj/vitis_gui/tess_app/Debug/tess_app.elf`，**286,244 B**，mtime 2026-12-16 08:15:00，sha256 `48FE74B1D93ABAF8D753CA7585A3C5F6D0DE234693241FDB15BBCD69C22AF145` |
| 源码同步 | ✅ `sw/{tess_main.c,tess_tok.h}` 与 `prj/vitis_gui/tess_app/src/` 两份 sha256 逐字节一致 |
| 上板串口验证 | ✅ **已做（12/16 09:02，lead）**：v21 bit 落盘后 `results/_program_v21.tcl` 烧 bit+本 ELF、COM11 采集 `results/hw_v21_fw_uart.log`，`_v21_verify_fw_uart.py` ALL OK（默认/ROMEO:/tessera! 三组 + EOS 早停 + perf + LCD 文本路径）；详见 §6.1、`docs/90` §13.8 | |
| 离线预期输出（默认 prompt，**冻结 mem 08:37**） | `[enc] ids=[39,93,162,121,62,409,149,287,355,170,83,135]`；48 token 无 EOS；`[out] , the most most side of fave the mooccertained and side the mootty of so me.  It was a days `（见 §5；已按冻结权重更新） |
| 冻结数据对齐（py 08:38 冻结；fw 08:39 复核） | ✅ `results/fw/v21_freeze_verify.log` **17/17 通过**：`detok.mem` sha16 `5DE857E639E18787`、`prompt.mem` sha16 `73771248280AF293` 与 tokenizer 推导一致；`tess_tok.h` 仍为 sha `8E23…`（**表/ELF 无需重建**）；`golden_board_prompts.json` 3 组 prompt 48 token+text 与冻结 `mem/` 贪心重算逐项一致 |

## 1. 改动文件

新增/修改（均在授权写作用域 `sw/**`、`tools/tessera/bpe/**`、`results/fw/**`、`prj/vitis_gui/tess_app/**`）：

| 文件 | 状态 | 大小/说明 |
|---|---|---|
| `tools/tessera/bpe/emit_fw_tables.py` | 新增 | 从 `tokenizer.json` 生成 `sw/tess_tok.h`；含 tokenizer 不变量校验（vocab 512、n_base 90、merges 422、EOS id0=0x02、无其他 id 含 0x02、merge 结果==拼接、decode ≤7 B、无重复字节串）；输出 `[ok] ... (34278 chars)` |
| `sw/tess_tok.h` | 新增（生成物） | 34,838 B，sha256 `8E232556B8930674F9965B3E0B0415AEEC358D17184BA1F446A18407BC3413B2`；`TESS_BYTE_TO_ID[256]`、`TESS_TOK_LEN[512]`、`TESS_TOK_BYTES[512][7]`、`TESS_MERGE_A/B[422]` + `tess_tok_byte_to_id` / `tess_tok_decode` / `tess_bpe_encode` |
| `sw/tess_main.c` | 重写（v20 → v21） | 22,139 → 26,529 B，sha256 `13F248DD3CDE543E461802BA379EC52EE3B7BCAEF2B44B3AFD5CA8E5C98D4721`；v20 旧文备份 `results/fw/_tess_main_v20_backup.c` |
| `sw/tess_tok_selftest.c` | 新增 | C 侧自测（内置向量 + 随机/往返；`--batch` 协议供 Python 对拍）；主机 gcc 编译（`gcc 15.2.0 -O2 -Wall -Wextra` 无 warning） |
| `sw/tess_tok_selftest.py` | 新增 | 表 vs `tokenizer.json` 逐项比对；C encode/decode vs `bpe.py` 对拍（固定 + 随机向量）；`--gcc` 可重编 exe |
| `sw/README.md` | 更新 | 改为 v21 说明（9-bit 协议、BPE prompt/`\n` 转义、无头编译、v21 bit 配套、`[enc]`/`[tok]`/`[out]` 输出、EOS 注意点、寄存器表、排查） |
| `sw/tess_tok_selftest.exe` | 构建物 | 主机自测用（非 Vitis 产物，276,796 B） |
| `prj/vitis_gui/tess_app/src/tess_main.c`、`src/tess_tok.h` | 同步 | 与 `sw/` 逐字节一致（当前 sha 同表） |
| `prj/vitis_gui/tess_app/Debug/tess_app.elf`（及 `.size`、`src/tess_main.o/.d`） | 重新构建 | 286,244 B；`tess_app.elf.size`: text 39,652 / data 1,176 / bss 22,672 |
| `results/fw/build_v21.log` | 新增 | `make clean; make all` 完整日志 |
| `results/fw/v21_selftest.log` | 新增 | 重新编译 C 自测 + C/Python 自测输出 |
| `results/fw/v21_offline_expect.log`、`_v21_freeze_expect.py`、`_v21_verify_freeze.py`、`_v21_expected_lines.py` | 新增/更新 | 冻结 `mem/`（08:37）下的离线预期：5 条 prompt 的 `[enc]`/48 token/`[out]`；`v21_freeze_verify.log`（17/17 对齐校验）、`v21_expected_lines.log`（默认 prompt 预期串口行） |
| `results/fw/v21_report.md` | 新增 | 本报告 |

未改：`rtl/**`、`tb/**`、`mem/**`、`tools/tessera/` 其他文件、`prj/tessera_ps/**`（未重烧/未写 SD 卡/未动 bit）。工作区里 task-10/task-9 等同时在改 `mem/`/`tools/`，与本报告无关。

## 2. 固件行为（v21 `sw/tess_main.c`）

协议映射（与 plan §3 一致）：
- PROMPT(0x08) 写：`w_data[9:0]==0x200` 清指针；否则存 `w_data[8:0]`（9-bit token）。TOKEN(0x10) 读：`bit9=1`=FIFO 空，否则 `bits[8:0]`=id；`id 0`=EOS。
- 默认 prompt `"It was the best of times, it was"` → 12 token；空回车使用（先回显到行上）。
- 默认生成模式 **贪心** `TESS_GEN_CTRL = CTRL_START`（`CTRL=0x1`，`[4] start, CTRL=... mode=greedy`），与板上 golden / `gen_board_prompts.py` / `_v21_board_all.tcl` 的贪心口径一致（v21 BPE 权重贪心已是成词文本）。要采样就改 `TESS_GEN_CTRL` 为 `CTRL_START|CTRL_SAMPLE`（T=1, 0x5）或再 `|CTRL_TEMP2`（T=2, 0xD），一处宏，`TESS_GEN_MODE` 自动跟着变。
- 输入：一行原文最多 128 B；支持退格；`\n` 两字符展开成换行字节 0x0A（可直接敲 `First:\n\n`）；表外字节降级空格并 `[warn] byte 0x.. not in tokenizer alphabet, mapped to space`（每个不同字节一次）；>32 token 截断并 `[warn] ... truncated to first 32`。
- BPE 编码：`tess_bpe_encode`（rank 优先、非重叠、左到右，与 `bpe.py` 一致）；编码结果 `[enc] ids=[...]`。
- 收 token：并发轮询 TOKEN FIFO（避免 16 深 FIFO 丢尾），`id==0` → `[eos] id=0 at token i, generation stops` 提前停；否则收满 48；看到 done 后再排空一次（v20 修过的尾 token 竞态保留）；遇到 EOS 后等 PL done 再回 prompt。
- 输出（纯 ASCII）：`[tok] i id=NNN 'text' (L B)`（`\n`/`\r`/`\t`/`\xNN` 转义）、`[perf] TTFT=..ms TPOT=..ms decode=..tok/s e2e=..tok/s (N tok, X ms)`（与 v20 同格式）、`[out] <单行文本>`（换行写 `\n` 两字符）、`[tok] N token(s) popped, FIFO now empty`。
- LCD：PS **不再写** LCDTXT（v20 的 `lcd_wr/lcd_put/lcd_clear_body` 已删）；prompt/token 文本由 PL detok 显示（plan §4）。
- 保留：`[1] uart init ok`、`[2] axi probe ok`、banner 加 `tokens: 9-bit BPE (0=EOS)`、`[5] done, cycles=...`、`[tick]` 每 10 s 一行仅开机前 30 s（3 行）后静默、`[3] enter pressed, n=.. token(s), prompt=.. byte(s)`。

## 3. 自测证据

日志：`results/fw/v21_selftest.log`。命令与结果：

```
C:\msys64\mingw64\bin\gcc.exe -O2 -Wall -Wextra -o sw\tess_tok_selftest.exe sw\tess_tok_selftest.c
.\sw\tess_tok_selftest.exe                 → [selftest] 24 passed, 0 failed
python sw\tess_tok_selftest.py             → [selftest.py] 1133 passed, 0 failed (encode cases 410, decode cases 712)
```

覆盖：
- C 内置向量：默认 prompt（12 id 精确 `[39,93,162,121,62,409,149,287,355,170,83,135]`）、`tessera!`、`First:\n\n`、`ROMEO:`、`zzzzzzzz`、`the `、`Hello world!`；decode 向量与往返；可打印单字节覆盖；EOS 0 字节；越界 id；`#` 降级空格；空输入。
- Python：解析 `sw/tess_tok.h` 的 C 数组与 `tokenizer.json` 全量比对；C exe `--batch` 对 `bpe.py`（`encode` 的"表外→空格"降级规则一致）逐 token 比对：410 组 encode（含固定向量、300 随机可打印串、100 随机字节串）+ 712 组 decode（512 单 id + 200 随机 id 序列）。
- 生成表可复现：`python tools\tessera\bpe\emit_fw_tables.py` 重跑后 `sw/tess_tok.h` sha256 不变（`8E232556…`）。

## 4. ELF 构建（无头，未用 GUI）

按 lead 08:11 流程（实测可行；`xsct` 对 `prj/vitis_gui` 的 `app clean/build` 无效，未使用）：

```powershell
cd C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K
# 1) 同步源文件（src 是拷贝不是软链）
Copy-Item -Force sw\tess_main.c, sw\tess_tok.h prj\vitis_gui\tess_app\src\
# 2) 构建
$env:PATH = "D:\Xilinx\Vitis\2020.2\gnu\aarch32\nt\gcc-arm-none-eabi\bin;D:\Xilinx\Vitis\2020.2\gnuwin\bin;D:\Xilinx\Vitis\2020.2\bin;" + $env:PATH
cd prj\vitis_gui\tess_app\Debug
& 'D:\Xilinx\Vitis\2020.2\gnuwin\bin\make.exe' clean
& 'D:\Xilinx\Vitis\2020.2\gnuwin\bin\make.exe' all
```

- 结果：`make all exit=0`；日志 `results/fw/build_v21.log`（只有 BSP `xtime_l.h` 的 `#pragma message` 提示，无 warning/error）。
- 产物：`prj/vitis_gui/tess_app/Debug/tess_app.elf`，**286,244 B**，mtime 2026-12-16 08:15:00，sha256 `48FE74B1D93ABAF8D753CA7585A3C5F6D0DE234693241FDB15BBCD69C22AF145`；`text=39652 data=1176 bss=22672`。
- 编译参数（`Debug/src/subdir.mk`）：`arm-none-eabi-gcc -Wall -O0 -g3 -mcpu=cortex-a9 -mfpu=vfpv3 -mfloat-abi=hard`，include 含 BSP（`tess_tok.h` 因与 `tess_main.c` 同目录被 `#include "tess_tok.h"` 找到），链接 `Xilinx.spec` + `../src/lscript.ld` + `bsplib/lib`（`-lxil -lgcc -lc`）。
- **若偏好 GUI**（不必要）：Vitis 2020.2 打开 workspace `prj/vitis_gui` → Project Explorer 里右键 `tess_app` → **Build Project**（或先 Clean 再 Build）→ 同一 ELF 路径。改 `sw/` 后必须先 `Copy-Item` 到 `prj/vitis_gui/tess_app/src/` 再 Build。
- 过程小插曲：写 `sw/tess_main.c` 时 write 工具一次 `ReplaceFileW EIO 1175`（文件并未被占用），改为写临时文件再 `Move-Item -Force` 成功；与内容无关。

## 5. 离线预期（上板对拍用；`mem/` 冻结快照 12/16 08:37:31-32）

> **冻结对齐（py 08:38 消息；fw 08:39 复核，日志 `results/fw/v21_freeze_verify.log`，17/17 通过）**
> - `mem/hex/detok.mem` sha16 `5DE857E639E18787` == `emit_rtl_tables.detok_words(tokenizer)` 512 行逐行一致；
> - `mem/hex/prompt.mem` sha16 `73771248280AF293` == 默认 prompt 12 token（`mem/prompt.mem`、`results/vectors/prompt.mem` 同值）；
> - `sw/tess_tok.h` 与 `tokenizer.json` 重新渲染逐字节一致（sha16 `8E232556B8930674`，08:15 建 ELF 所用，未变）→ 固件表/ELF 无需重建；
> - `golden_board_prompts.json`（08:37:32）3 组 prompt 的 48 token 与 text 与当前 `mem/` 贪心重算逐项一致；
> - 5 条 prompt 的 `[enc]` 与 py 冻结值一致（`sw/tess_tok_selftest.py` 1133 项 + C 24 项复跑通过）。

数据源：`results/fw/_v21_freeze_expect.py`（`m.reset(); m.forward(enc, n_steps=47)`，与 `gen_board_prompts.py` 同口径），日志 `results/fw/v21_offline_expect.log`；预期串口行 `_v21_expected_lines.py` → `results/fw/v21_expected_lines.log`。**`mem/` 已冻结（08:37:31-32，`w.mem` 1,698,966 B；权重 `trained_bpe_i8.npz` best_step 27500 / val acc 16.53%），以下为最终预期；`[enc]` 不随权重变。**

`[enc]`（BPE 词表固定，不随权重变）：默认 `It was the best of times, it was` = `[39,93,162,121,62,409,149,287,355,170,83,135]`（12）；`First:\n\n` = `[36,152,155,27,1,1]`（6）；`ROMEO:` = `[48,45,43,35,45,27]`（6）；`tessera!` = `[80,388,96,61,3]`（5）；`zzzzzzzz` = `[86]*8`。敲 `First:\n\n` 时输入 10 个字符 `F i r s t : \ n \ n`，`\n` 被固件展开成换行字节 → 与 golden 的 `First:\n\n`（6 token）一致；`ROMEO:` 用字母 O（不是数字 0；任务书/旧文里的 "ROME0:" 是笔误）。

### 5.1 默认 prompt（空回车，12 token）—— 串口预期
```
[3] enter pressed, n=12 token(s), prompt=32 byte(s)
[enc] ids=[39,93,162,121,62,409,149,287,355,170,83,135]
[4] start, CTRL=0x00000001 mode=greedy
[tok] 1 id=98 ', ' (2 B)
[tok] 2 id=121 'the ' (4 B)
[tok] 3 id=73 'm' (1 B)
[tok] 4 id=486 'ost ' (4 B)
[tok] 5 id=73 'm' (1 B)
[tok] 6 id=486 'ost ' (4 B)
[tok] 7 id=79 's' (1 B)
[tok] 8 id=193 'id' (2 B)
...（共 48 行，无 EOS）
[out] , the most most side of fave the mooccertained and side the mootty of so me.  It was a days 
[tok] 48 token(s) popped, FIFO now empty
```
48 个生成 token（贪心，冻结 mem）：`[98,121,73,486,73,486,79,193,90,149,66,61,166,121,73,75,75,63,63,96,80,215,108,107,79,193,90,121,73,75,75,80,80,103,106,117,75,130,65,113,2,39,93,162,165,64,202,94]`（无 EOS；`[out]` 开头是 `, `、结尾 1 个空格）。完整 `decode_display(prompt+gen)`：`It was the best of times, it was, the most most side of fave the mooccertained and side the mootty of so me.  It was a days `。

### 5.2 golden 三 prompt（`results/vectors/golden_board_prompts.json`，08:37:32；与重算逐项一致）

| prompt | `[enc]` | 48 token 首 8 | EOS | `[out]` |
|---|---|---|---|---|
| `zzzzzzzz` | `[86]*8` | `[108,95,1,121,73,109,67,90]` | 无 | `ed in\nthe marge of his heard of so me.  It was not not not ... not `（48 token = 前 23 个 + 25 个 `198`；全文见 `golden_board_prompts.json`/`v21_offline_expect.log`） |
| `First:\n\n` | `[36,152,155,27,1,1]` | `[39,117,65,90,121,66,61,166]` | 无 | `I see the fave the fief to about the friends of so me.  It was the moother of so more made the f` |
| `ROMEO:` | `[48,45,43,35,45,27]` | `[2,39,39,39,39,2,2,2]` | 无 | ` IIII         Marknion, I see the fave the fave the moother of so me.  It was ` |

（`First`/`ROMEO:` 的 48 token 全列与 3 组 `[out]` 原始文本见 `results/fw/v21_offline_expect.log`。）

### 5.3 `_v21_board_all.tcl` 另外两条 prompt（**不在 golden JSON 里**，JTAG 输出按本行对拍）

| JTAG 用例 | prompt | `[enc]` | 48 token 贪心 | 备注 |
|---|---|---|---|---|
| `greedy_tessera` | `tessera!` | `[80,388,96,61,3]` | **`[0,39,93,162,79,193,90,121,73,109,67,90,106,207,68,187,92,106,117,75,130,65,113,2,39,93,162,79,193,90,121,73,486,73,486,106,117,75,130,65,113,2,39,93,162,165,66,61]`** | 第 1 个 token 就是 **EOS id 0**；JTAG 脚本照读 48 token 应得该列 |
| `greedy_ItWas` | `It was the best of times, it was` | `[39,93,162,121,62,409,149,287,355,170,83,135]` | `[98,121,73,486,73,486,79,193,90,149,66,61,166,121,73,75,75,63,63,96,80,215,108,107,79,193,90,121,73,75,75,80,80,103,106,117,75,130,65,113,2,39,93,162,165,64,202,94]` | = 5.1 默认 prompt |

### 5.4 EOS 口径（对串口的影响，已按冻结数据更新）

- golden 的 `tokens` 是 48 个贪心 argmax（含 id 0 时不截断），`text` 是 48 token 全解（id 0 输出 0 字节、继续往后解）。
- **冻结 golden 的 3 组 prompt（`zzzzzzzz`/`First:\n\n`/`ROMEO:`）48 token 内都没有 id 0** → 串口 `[tok]`/`[out]` 与 golden 文本一致（`[out]` 把换行写成 `\n` 两字符、其余可打印原样）。
- **唯一含 id 0 的是 `tessera!`（不在 golden 里；JTAG `greedy_tessera` 用例）**：第 1 token 即 EOS。按任务书固件 `id==0(EOS)` 即停 → 串口敲 `tessera!` 会输出 `[eos] id=0 at token 1, generation stops` 然后 `[out] `（空文本）；而 JTAG 脚本直接读 FIFO 的 48 token 仍是 `[0,39,93,...]`，不受影响。若希望串口对 `tessera!` 也打全 48 token（id 0 当 0 字节、不早停），改 `tok_drain` EOS 分支约 3 行即可（告诉我）。

## 6. 上板状态与剩余步骤

- **未做串口/上板验证**：截至 08:41 复核时，`prj/tessera_ps/` 仍只有 `v20.bit`（12/15 23:05）与更早版本，**没有 `tessera_ps_v21.bit`**；PL 当前在线的是旧 bit（v18/v20 的 8-bit 协议），v21 ELF 不能在上面正确跑（写 PROMPT 0x200 清指针、TOKEN bit9 判空都不兼容），所以没烧 ELF、没动 JTAG/串口，也没有写 SD 卡。
- **冻结数据复核（08:39–08:41，`v21_freeze_verify.log` 17/17 + `v21_offline_expect.log` 重生成）**：py 08:38 冻结后，fw 复核了 `detok.mem`/`prompt.mem` sha16、`sw/tess_tok.h`==tokenizer、`golden_board_prompts.json` 3 prompt 与冻结 `mem/` 贪心逐项一致；5 条 prompt 的 `[enc]` 与 §5 的离线预期已按冻结权重更新。**固件表/ELF 未变（`tess_tok.h` sha `8E23…`，ELF `48FE74B1…`），无需重新构建。**
- v21 bit 落盘后（lead 的 §7.4，`scripts/bd.tcl -force bitstream`，~13 min）：
  1. `D:\Xilinx\Vivado\2020.2\bin\xsdb.bat -eval "source results\_program_v21.tcl"` —— 该脚本会烧 `tessera_ps_v21.bit` 并 `dow` **本报告的新 ELF**（同一路径 `prj/vitis_gui/tess_app/Debug/tess_app.elf`）再 `con`；
-  2. JTAG golden：`xsdb.bat -source results\_v21_board_all.tcl`（读 FIFO 48 token）：3 组 golden prompt 对 `results/vectors/golden_board_prompts.json`（08:37:32，与 §5.2 一致）；`greedy_tessera`/`greedy_ItWas` 不在 golden JSON 里，按 §5.3 的 48 token 对拍（`greedy_tessera` 首 token 即 EOS id 0）；
-  3. 串口（COM11 115200-8N1）：空回车 → 默认 prompt 按 §5.1 对（`[enc]` + 48 token + `[out]`）；再敲 `ROMEO:`、`First:\n\n`、`zzzzzzzz` 按 §5.2 对；`tessera!` 会 EOS 早停（见 §5.4，属按规格行为）。
-  - 如需要，我可以做 2/3（dow+con + COM11 采集，保存 `results/fw/v21_uart.log`），但需避开 lead 的 JTAG/串口占用。
- 运行时尚未在硬件上验证的点（诚实声明）：`tok_drain` 的 EOS 早停后等 done、DONE 后二次排空、9-bit FIFO 读法在 v21 硬件上的实际时序（逻辑沿用 v20 验证过的做法，协议按 plan §3 写）；`[4] start` 里 `tess_rd(TESS_CTRL)` 回读值仅显示用；`tess_bpe_encode` 已在主机对拍 410 组，ARM 上未单独跑（纯整数表查，无浮点/大端问题）。
- 权重/快照：`mem/` 已冻结为 08:37:31-32 的 BPE-int8 导出（`w.mem` 1,698,966 B；`trained_bpe_i8.npz` best_step 27500 / val acc 16.53%，已复制为 `trained.npz`/`trained_distill.npz`）；golden 08:37:32。§5 的 token/文本即最终预期（`[enc]` 本就不随权重变）。
- 未改 RTL/tb/mem；未动 `docs/`（lead 的 §7.7 文档由 lead 写；`sw/README.md` 已同步为 v21）。

## 7. 复现命令速查

```powershell
cd C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K
# 表 + 自测
python tools\tessera\bpe\emit_fw_tables.py
C:\msys64\mingw64\bin\gcc.exe -O2 -Wall -Wextra -o sw\tess_tok_selftest.exe sw\tess_tok_selftest.c
.\sw\tess_tok_selftest.exe
python sw\tess_tok_selftest.py
# 离线预期（默认 prompt）
python results\fw\_v21_offline_expect.py
# 冻结数据对齐复核（17 项）+ 5 prompt 最终预期
python results\fw\_v21_verify_freeze.py
python results\fw\_v21_freeze_expect.py
# 同步 + 构建 ELF
Copy-Item -Force sw\tess_main.c, sw\tess_tok.h prj\vitis_gui\tess_app\src\
$env:PATH = "D:\Xilinx\Vitis\2020.2\gnu\aarch32\nt\gcc-arm-none-eabi\bin;D:\Xilinx\Vitis\2020.2\gnuwin\bin;D:\Xilinx\Vitis\2020.2\bin;" + $env:PATH
Push-Location prj\vitis_gui\tess_app\Debug; & 'D:\Xilinx\Vitis\2020.2\gnuwin\bin\make.exe' clean; & 'D:\Xilinx\Vitis\2020.2\gnuwin\bin\make.exe' all; Pop-Location
Get-FileHash prj\vitis_gui\tess_app\Debug\tess_app.elf -Algorithm SHA256
```

## 6.1 上板实测结果（12/16 09:02，lead 执行；本节为事后回填）

- 烧录：`xsdb.bat results/_program_v21.tcl`（v21 bit + 本 ELF）→ `PS7 INIT OK / BIT OK / ELF OK / RUN`。
- JTAG golden：`results/_v21_board_all.tcl` → `results/hw_v21_all.log`；`_v21_verify_board.py` **ALL OK**：贪心 5/5 prompt × 48/48 token；T=1 两次逐位一致；T=1/T=2 前 8 = `tb_sample` RUN1/RUN3；token 全在 0..511。
- 串口 COM11（115200-8N1）：`results/hw_v21_fw_uart.log`（3999 chars）；`_v21_verify_fw_uart.py` **ALL OK**：
  - 空回车默认 prompt → `[enc] ids=[39,93,162,121,62,409,149,287,355,170,83,135]`、48×`[tok]` 全对、`[out] , the most most side of fave the mooccertained and side the mootty of so me.  It was a days `；
    `[perf] TTFT=43.839ms TPOT=5.731ms decode=174.4 tok/s e2e=153.2 tok/s (48 tok, 313.221ms)`；
  - `ROMEO:` → `[enc] ids=[48,45,43,35,45,27]`、`[out]  IIII         Marknion, I see the fave the fave the moother of so me.  It was `、`[perf] TTFT=22.940ms TPOT=5.711ms decode=175.0 tok/s e2e=164.7 tok/s`；
  - `tessera!` → `[enc] ids=[80,388,96,61,3]`、`[eos] id=0 at token 1, generation stops`（早停，符合 §5.4；EOS 后 done 与二次排空路径在硬件上验证通过）。
  - 三组 `[out]` 文本与 `docs/90` §13.8 / golden 文本逐字节一致（默认 92 chars、ROMEO 78 chars）。
- 拍数（0x14 低 16 + 0x18 高 16 拼接；JTAG）：tessera(5)+48=14,387,505、FirstNL(6)+48=14,568,873、ROMEO(6)+48=14,568,873、ItWas(12)+48=15,660,585、zzzzzzzz(8)+48=14,932,089 —— 与 v20 同 prompt 长度逐拍相同（9-bit/去 token 化 0 拍开销）。
