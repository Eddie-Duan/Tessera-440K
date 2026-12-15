# prompt 写指针是否跨轮复位 —— 板上实测（JTAG/DAP 直写 AXI，不经 app）

日期：2026-12-10  板子：xc7z020 + ARM Cortex-A9，hw_server 在线（JTAG）
方法：xsct `stop` 停 CPU → `configparams force-mem-accesses 1` → `mwr/mrd 0x43C00000` 直驱 PL 寄存器 → 结束 `con` 恢复 app。

## 脚本与日志（均在 results/）
| 文件 | 用途 |
|---|---|
| `_ptr_fmt_probe.tcl` / `.log` | 先确认 `mrd` 输出格式（`43C00010:   0000013A`），修正旧脚本的十六进制/八进制解析 bug |
| `_ptr_reset_3run_strict.tcl` / `.log` / `.err` | **主实验**：严格按 CTRL=SOFT_RST → NP=6 → 6 字节 → START，跑 ROMEO:/JJJJJJ/ROMEO: |
| `_ptr_reset_3run.tcl` / `.log` | 同实验的加保险版（额外写 0x100 清指针），结论一致 |
| `_ptr_noreset_control.tcl` / `.log` | **对照组**：故意不软复位，验证指针确实是跨轮状态载体、本测试有灵敏度 |

## 主实验数据（`_ptr_reset_3run_strict.log`）

| | run1 ROMEO: | run2 JJJJJJ | run3 ROMEO: |
|---|---|---|---|
| ptr_before_rst | 0 | 6 | 6 |
| ptr_after_soft_rst (0x08) | **0** | **0** | **0** |
| ptr_after_6_bytes (0x08) | 6 | 6 | 6 |
| ptr_after_done (0x08) | 6 | 6 | 6 |
| NP 读回 | 6 | 6 | 6 |
| STATUS after rst / pre-start | 0x0 / 0x0 | 0x0 / 0x0 | 0x0 / 0x0 |
| STATUS post-done | 0x2 (busy=0,done=1) | 0x2 | 0x2 |
| CYCLES | 13192617 (0xC9_4DA9) | 13192617 | 13192617 |
| ntok | 48 | 48 | 48 |

token（十进制 / 字符）：
- run1 ROMEO:  → `58` ×48 → `::::::::::::::::::::::::::::::::::::::::::::::::`
- run2 JJJJJJ → `117 108 108 108` 然后 `32` ×44 → `ulll` + 44 空格
- run3 ROMEO:  → `58` ×48 → 同 run1，逐项相同

结论：**CASE B —— 写指针复位正常（run1==run3，run2 不同），问题不在指针复位。**

## 对照组（`_ptr_noreset_control.log`）
- A：软复位 → ptr=0 → 写 `ROMEO:` → ptr=6 → START → token = 58×48。
- B：**不软复位**（ptr 仍 6）→ NP=6 → 写 `JJJJJJ`（落到 prompt_ram[6..11]）→ ptr 读回 **12** → START
  → token 仍 = **58×48**（与 A 完全相同）。

说明：(1) 不软复位时指针确实跨轮累积（6→12），6 字节 prompt 写到错误槽位；
(2) NP=6 时模型只吃 prompt_ram[0..5]，所以 B 仍读到上一轮的 `ROMEO:`；
(3) 正常软复位把指针清 0 后，run1/run3 输出逐项一致 —— 指针复位链路（CTRL.bit1 → app_rst_n → prompt_ptr）工作正常。

## 附注
- `0x08` 读回是 **prompt 写指针本身**（RTL `rd_data = {27'd0, prompt_ptr}`），不是 prompt 数据；读它不改变状态。
- `CYCLES` 只随 NP 变（NP=6 → 13192617；历史 NP=8 → 13555833），与 prompt 内容/输出无关，不能用 CYCLES 区分不同 prompt。
- FIFO 深 16、token 间隔 ~5.5 ms；本次边跑边排空，三次都拿满 48 个（无溢出丢弃）。
- 旧日志（`_board_model_probe*.log`、`_board_probe4.log` 的解读）有解析 bug：`mrd` 返回 8 位十六进制串，旧 `rd()` 用 Tcl 默认转换，像 `00000075`/`00000120` 这类全 0–7 的串被当八进制（0x75 记成 61、0x120 记成 80），导致 token 值和 FIFO empty 位判断错误（多读出的 80/125 等是空 FIFO 的伪 token）。本目录新脚本一律 `expr "0x$last"` 按十六进制解析。
