# Tessera-440K 通宵日志（板 vs 仿真 调试）

时间线：2026-12-14 22:00 → 2026-12-15 早晨。goal：板上 `zzzzzzzz` 首 token=101 且与 Python golden 一致。

## 当前最佳结论（2026-12-15 00:05）

**根因（板上行为）= `gemm_row` 的 `wrbyte <= f_sat8(f_rsh(acc*MUL, 7+SH))` 在负向溢出时没有饱和、直接截成 8 位；正向溢出正常饱和到 +127。**

证据（全部来自 v13/v15 的板上 tap + 仿真对照）：
1. 板上 vs 仿真不同的输出维 **恰好** = 仿真里 WO（L0_WO, trow=192）在 prefill token0 发生**负向饱和**的维：
   `19, 40, 55, 69, 74, 83, 91, 96, 108, 110, 127`（11 维）。
   仿真 pre-sat 值：`−188, −138, −147, −138, −134, −139, −190, −140, −131, −134, −146`；
   板上值 = `pre + 256` = `68, 118, 109, 118, 122, 117, 66, 116, 125, 122, 110` ✓ **11/11 逐字节吻合**。
2. 仿真里 **正向饱和**的维（12, 21, 22, 23, 25, 30, 37, 47, 50, 75, 90, 98, 102, 126）在板上 = `127`（与饱和后的仿真一致）✓
   ⇒ 正向饱和正常，只有负向钳位失效。
3. 用"只在 WO 行表（trow==192）把 wrbyte 改成截 8 位"的仿真重跑：其 res_yb 与板上 **11 维逐字节一致**，
   其它维与未改仿真一致 ✓（两次独立仿真交叉验证）。
4. 代码核对：`f_sat8`（tess_pkg.svh:23-27）仿真语义正确；`f_rsh` 正确；`acc` 32 位；`f_addres` 有 sat8；
   `gemm_row.sv:193` 有 f_sat8。最小模块综合（`sat8test`）里带/不带负钳位网表不同（186 vs 143 LUT）
   ⇒ 综合器本身没有把最小样例的钳位吃掉，问题只在**大设计**里出现（机理待查，可能是综合/DSP 边界优化）。

## 已排除

- 采样时机（`ardata`/`wrdata` 都是寄存输出；等式 `res=sat8(X+rsh(res_yb,2))` 在仿真/板上均 56/64 吻合，不吻的 8 维正是"每轮第一个捕获字"的陈旧值）
- `ksh`（=5 两边同）；`X_old`（=emb 行，逐字节对）；`AV` 输出 head0 dims0..15 一致；`res_yb` 数据本身经 `f_addres` 等式验证。
- 8 位回绕 "acc 算错"：板上值 = 仿真 pre-sat 值低 8 位（不是独立错值）。
- per-row 表行/MUL/SH 分布无异常；`sh` 端口未用；`mul.mem`/`sh.mem`/`w.mem` 在 repo/临时树/构建区三处一致。

## 观察到的 tap 陷阱（后续注意）

- 每个 tap 的**第一个捕获样本**是陈旧值（`ardata`/`wrdata` 首字不可靠）：v14 的 X_old 首字（dims 64..71）与 v15 的 res_yb 首字（dims 0..7）都因此不可信。
- `ev_av` 组合 wire 在 xsim 里读 0（六项全 1 却 ev_av=0），条件寄存一拍后也未能复现 → 与 `av_wr` 有关的怪异现象未解；后续抓 AV 全 128 维需另找写法。

## 下一步

1. 把 `f_sat8` 改成**位级实现**（不依赖有符号比较），或把 `gemm_row` 的饱和显式化；sim ALL PASS → 出 v16 → 上板看 res_yb 是否全部与仿真一致（饱和到 −127）。
2. 若 v16 修好：验证 `zzzzzzzz` 首 token=101 与整体 golden、`ROMEO:` 与 golden；更新 `_board_vs_sim.md`/`docs/90_experiment_report.md` §5；tag `board-v16-fixed`。
3. 若 v16 未修好：抓 `gemm_row` 的 `acc` 与 `f_rsh` 输出（pre-sat）确认是饱和逻辑还是乘加路径；查综合网表中该处 LUT 是否含负钳位。

## 附：v13/v15 数据文件索引

- 板上 dump：`results/hw_tap5_v13.log`（R1 残差+copy64）、`results/hw_tap7_v15.log`（res_yb）
- 对照脚本：`%TEMP%\eq3.py`、`eq6.py`、`sat3.py`
- 仿真：`%TEMP%\dbg48`（v15 tap + zzzzzzzz/prompt、NGEN=48）

---

## 成功（2026-12-15 00:20）

v16（位级 f_sat8）修复成功：
- `res_yb` 32 槽与仿真逐位一致；ss=87742 ✓
- `zzzzzzzz` 48/48 = Python golden，首 token 101 ✓
- `ROMEO:` 48/48 = Python golden ✓
- `First:\n\n` = 32×48 ✓
提交：`fd6d87c`（fix）+ 报告/日志提交；tag `board-v16-fixed`。bit：`prj/tessera_ps/tessera_ps_v16.bit`。
