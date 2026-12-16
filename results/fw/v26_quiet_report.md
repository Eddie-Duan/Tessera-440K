# v26 固件「安静模式」+ 打印瓶颈记录（2026-12-16 15:25–15:35）

## 1. 现象（为什么改固件）

v26（softmax_row 三遍流水）在 12/16 15:17 上板后，用 **v21 版固件**（逐 token 打印 `[tok]` 行）测 E1/E2：

- 拍数（`[5] done` 的 PL 计数器）比 v24 降了 **8.0–8.1%**（ItWas：5,480,721 vs 5,958,849），但串口 `[perf]` 的 **TPOT 2.29–2.59 ms、e2e 111–128 ms，与 v24 几乎相同**；
- TTFT 也被压到 **3.47 ms 地板**（NP=1/2/3/6 全都是 3.47 ms）。

归因：

1. `tok_drain()` 每弹出一个 token 就打一行 `[tok] %u id=%u '…' (%d B)\r\n`（26–32 字符）。`xil_printf` 阻塞式写 UART（115200，8N1 → 86.8 µs/字符）≈ **2.3–2.6 ms/token**。
   - v24 时 打印(2.42 ms) ≈ 计算(2.35 ms)，临界、勉强跟上；
   - v26 起 计算(2.16 ms) < 打印 → **墙钟被打印限制**，计算收益被吃掉。
2. `[4] start, CTRL=.. mode=..` 的打印在 `XTime_GetTime(&t_start)` 之后 → 约 2 ms 的打印时间被算进 TTFT，NP≤6 时 prefill 小于它 → 3.47 ms 地板。
3. 旁证：v24 口径下 P1_a 与 P2_ab 同为 NP=1、同为 5,256,001 拍，e2e 却不同（117.6 vs 127.7 ms）——因为输出文本长度不同、打印时长不同；v26 ItWas 计算 e2e = 5,480,721/50k = 109.61 ms，打印口径实测 116.48 ms。

**可信指标**：`[5] done` 的 PL CYCLES（与仿真拍数逐拍一致）；TTFT 在 prefill 明显大于打印时长时也准。

## 2. 改动（`sw/tess_main.c`）

1. 新增开关（默认为 0）：
   ```c
   #define TESS_TOK_LOG 0
   ```
   `tok_drain()` 里逐 token 的 `[tok] …` 打印块用 `#if TESS_TOK_LOG … #endif` 包住；`[out]` 汇总行、`[tok] N token(s) popped` 汇总行、`[3]`/`[enc]` 行保留。
2. `[4] start, CTRL=.. mode=..` 打印移到 `XTime_GetTime(&t_start)` 之前（用 `TESS_GEN_CTRL` 常量），不再计入 TTFT。
3. 同步 `sw/tess_main.c` → `prj/vitis_gui/tess_app/src/tess_main.c`（逐字节一致，SHA256 前 16 位 `388CE98F…`）。

编译（无头，Vitis 2020.2 自带工具链）：

```powershell
$env:PATH = "D:\Xilinx\Vitis\2020.2\gnu\aarch32\nt\gcc-arm-none-eabi\bin;" +
            "D:\Xilinx\Vitis\2020.2\gnuwin\bin;D:\Xilinx\Vitis\2020.2\bin;" + $env:PATH
cd prj\vitis_gui\tess_app\Debug
make all      # 0 error；日志 results/fw/build_v26_quiet.log
```

产物：

- `prj/vitis_gui/tess_app/Debug/tess_app.elf`：**286,232 B**，SHA256 `ACC60341EFEA90E1877F23BF997A702B37D03EFD7A6F9C45858DF8B8E362AB17`（已同步 `results/elf/tess_app.elf`）
- 旧版（v21 打印口径，逐 token `[tok]`）：备份 `results/fw/_tess_app_v21.elf`，286,244 B，SHA256 `48FE74B1…AF145`
- 需要逐 token 取证时：把 `TESS_TOK_LOG` 改 1，重编即可（行为与 v21 固件一致）

## 3. 重测结果（`results/exp/run_e1e2_v26.ps1 -Port COM11`）

10 prompt × 2 遍，全部逐位一致、48 token、无 EOS；`[perf]` 为安静固件口径；`[5] cycles` 为 PL 计数器（与仿真逐拍一致）。

| prompt | NP | TTFT ms | TPOT ms | e2e ms (48 tok) | e2e tok/s | [5] cycles |
|---|---|---|---|---|---|---|
| a / ab | 1 | 2.112 / 2.113 | 2.191 | 105.122 | 456.6 | 5,256,001 |
| abc | 2 | 2.232 | 2.194 | 105.397 | 455.4 | 5,269,761 |
| abcd | 3 | 2.354 | 2.198 | 105.675 | 454.2 | 5,283,681 |
| ROMEO: | 6 | 2.740 | 2.208 | 106.530 | 450.5 | 5,326,401 |
| zzzzzzzz | 8 | 3.348 | 2.214 | 107.449 | 446.7 | 5,372,385 |
| the×10 | 11 | 4.500 | 2.224 | 109.069 | 440.0 | 5,453,385 |
| It was the best of times, it was | 12 | 4.890 | 2.228 | 109.616 | 437.8 | 5,480,721 |
| the×20 | 21 | 8.554 | 2.258 | 114.684 | 418.5 | 5,734,137 |
| the×32 | 32 | 13.397 | 2.294 | 121.244 | 395.8 | 6,062,097 |

- 现在 e2e ≈ `[5] cycles`/50 MHz（差 <0.01 ms）、TPOT ≈ cycles/47；TTFT(12) = 244,506/50k = **4.890 ms** 精确等于仿真 prefill。
- 旧口径日志保留：`results/hw_measure_v26_verbose.{csv,log}`；新口径：`results/hw_measure_v26.{csv,log}`；并入 `results/hw_measure.csv`（v26 行 21 条，total 65；v24 行加注「v21 固件口径，含打印开销」）。
- 文件：`results/hw_v26_all.log`（JTAG 5/5+采样）、`_v26_verify_board.py` ALL OK。

## 4. 同批次的 JTAG 复核（不依赖串口）

- `xsdb.bat results\_program_v26.tcl` → BIT OK / ELF OK / RUN（`fpga -file results/bit_v26/tessera_ps_v26.bit` + `dow` ELF + `con`）
- `xsdb.bat results\_v26_board_all.tcl` → `results/hw_v26_all.log`：
  - greedy 5/5 × 48 token 全部匹配 golden（tessera!、First:\n\n、ROMEO:、It was…、zzzzzzzz）
  - 采样 T=1 连跑两次逐位一致；T=1/T=2 前 8 = `[108,95,207,68,187,92,149,66]` / `[135,27,2,39,119,201,226,79]` = `tb_sample` RUN1/RUN3
  - 拍数：5,312,001 / 5,326,401 / 5,326,401 / 5,480,721 / 5,372,385 / T1 5,433,229 / T2 5,432,865

## 5. 复现

```powershell
# 1) 烧 v26 bit + 安静固件 ELF，进 prompt 循环
& 'D:\Xilinx\Vitis\2020.2\bin\xsdb.bat' results\_program_v26.tcl
# 2) JTAG 5 prompt + 采样复核（脚本结尾 ARM 停在 halt，不会回 prompt 循环）
& 'D:\Xilinx\Vitis\2020.2\bin\xsdb.bat' results\_v26_board_all.tcl
python results\_v26_verify_board.py
# 3) 重新 con 固件（COM11），再跑 E1/E2
& 'D:\Xilinx\Vitis\2020.2\bin\xsdb.bat' results\_program_v26.tcl
pwsh -NoProfile -File results\exp\run_e1e2_v26.ps1 -Port COM11
```

## 6. 结论

- **v26 真实吞吐**：decode **456 tok/s（NP=1）→ 396 tok/s（NP=32）**；48-token e2e(ItWas) **109.6 ms（437.8 tok/s）**；TTFT(12) 4.890 ms、TTFT(32) 13.397 ms；e2e 与 PL 拍数一致。
- 相对 v24：真实计算 e2e 117.7 ms → 109.6 ms（**~7%**），拍数 −8.0~8.1%。
- **墙钟瓶颈从计算变成了 UART 打印**；默认固件改为安静模式，需要逐 token 取证时 `TESS_TOK_LOG=1` 重编。
- 方法教训：串口测性能前先确认"打印时间 < 计算时间"，否则测到的是串口波特率；PL 计数器（`[5] cycles`）与仿真拍数是最可靠的交叉校验。
