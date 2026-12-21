# -*- coding: utf-8 -*-
"""v33（P3 提频 54.545456 MHz）文档回填：README / docs/90 §32 + 台账行 100 /
docs/20 §22 / docs/30 §23 / docs/66 §20 / docs/70 §24 / docs/50。

幂等保护：README 已含 'v33（12/21 21:26' 时跳过 README 替换；docs/90 已含 '## 32. v33' 时跳过 append。
用法：python -X utf8 results/exp/_patch_sec32.py
"""
import io
import sys

REPO = r'C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K'


def read(p):
    return io.open(REPO + '\\' + p, encoding='utf-8').read()


def write(p, s):
    io.open(REPO + '\\' + p, 'w', encoding='utf-8', newline='').write(s)


def sub(text, old, new, label):
    if old not in text:
        print('MISS', label, '::', old[:60].replace('\n', '\\n'))
        return text, False
    if text.count(old) != 1:
        print('DUP', label, text.count(old), '::', old[:60].replace('\n', '\\n'))
        return text, False
    return text.replace(old, new, 1), True


def replace_line(text, startswith, newline, label):
    lines = text.split('\n')
    hits = [i for i, l in enumerate(lines) if l.startswith(startswith)]
    if len(hits) != 1:
        print('LINE MISS', label, startswith[:40], len(hits))
        return text, False
    lines[hits[0]] = newline
    return '\n'.join(lines), True


def insert_before(text, before_startswith, newlines, label):
    lines = text.split('\n')
    hits = [i for i, l in enumerate(lines) if l.startswith(before_startswith)]
    if len(hits) != 1:
        print('INS MISS', label, before_startswith[:40], len(hits))
        return text, False
    lines[hits[0]:hits[0]] = newlines
    return '\n'.join(lines), True


ok_all = True
# ============================================================ README
p = 'README.md'
t = read(p)
if 'v33（12/21 21:26' in t:
    print('README already patched; skip')
else:
    # 1) 标题行
    new12 = (
        '## 0. 当前状态（2026-12-21，**v33 = L4F104 权重 + P1/P2 + P3 提频（FCLK0 请求 55 → 实际 54.545456 MHz）**：'
        '4 层 / FFN=104、390,144 参数；精度与 v30–v32 相同 old **2.64957**（−0.030）、new **2.52177**（−0.048）bpb；'
        '拍数同 v32（prefill(12) **158,568 拍**、decode **58,506 拍/词**，周期 ×0.9166），**墙钟** TTFT **1.037–8.095 ms**、'
        'TPOT **1.094–1.169 ms/tok**、decode **913.7 tok/s**（COM11 实测，较 v32 ×0.9166）；仿真+构建（WNS +1.256）+**上板通过**）')
    t, ok = replace_line(t, '## 0. 当前状态（2026-12-21，**v32', new12, 'READMEmain'); ok_all &= ok

    row_v33 = (
        '| **v33（12/21 21:26–21:58，P3 提频：请求 55 → 实际 54.545456 MHz，生产）** | '
        '**只改时钟约束（RTL 逻辑/权重/语义/golden 全不变）**：① `scripts/bd.tcl` 的 `PCW_FPGA0_PERIPHERAL_FREQMHZ` 50→55'
        '（PS7 PLL 反算 **54.545456 MHz**，`PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ = 54.545456`）；'
        '② `rtl/tess_axil.sv`/`rtl/tess_axil.v` 的 `X_INTERFACE_PARAMETER` `FREQ_HZ` 50000000→**54545456**'
        '（否则 BD 校验报 `[BD 41-238] FREQ_HZ does not match`）；'
        '③ `_mk_v33_scripts.py` 从新 XSA 解出 `ps7_init_v33.tcl`（旧 ps7_init 会把 FCLK 配回 50 MHz；新表里 0xF8000170 = `0x00102100`）并生成全套 v33 脚本；'
        '**拍数同 v32**（prefill(12) 158,568、decode 58,506 拍/词）；构建 24 min，post-synth WNS **+4.220**、impl **+1.256 / +0.067**（TNS/THS 0、0 违例）、'
        'LUT **24,739**（46.50%）、FF **10,019**（9.42%）、BRAM **116.5**（83.21%）、DSP **74**（33.64%）；'
        'bit `results/bit_v33/tessera_ps_v33.bit`（SHA256 `AA7B08601471B6A43BA6D17323565ABA5451E9E586EC615C632D0D4A812DDAEF`，4,045,674 B）；'
        'sim 10/10 ALL PASS（`results/exp/v33_sim.log`）；`docs/90` §32 |')
    row_v33b = (
        '| **v33 上板（12/21 21:57–21:59）** | ✅ **5/5 贪心 48/48（FirstNL 48/48，无 RETRY、无缺 token）**、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；'
        'E1/E2（COM11，20 次全确定）：TTFT **1.037 / 1.140 / 1.246 / 1.577 / 1.985 / 2.907 / 2.673 / 5.122 / 8.095 ms**'
        '（NP 1/2/3/6/8/12/11/21/32）、TPOT **1.094–1.169 ms/tok**、e2e(ItWas,48) **55.596 ms / 863.3 tok/s**、'
        'e2e(NP1) 52.474 ms / 914.7 tok/s、e2e(NP32) 63.059 ms / 761.1 tok/s；'
        '较 v32 墙钟 **×0.9166**（TTFT 1.131–8.831→1.037–8.095；TPOT 1.193–1.275→1.094–1.169；e2e(ItWas) 60.650→55.596 ms，−8.3%；e2e(NP32) 68.791→63.059 ms，−8.3%）；'
        '`hw_measure.csv` +21 行（212 行）；注：固件 `[5] … (ms @50MHz)` 那行是旧 50 MHz 显示（仅显示；TTFT/TPOT/e2e 为 XTime 墙钟） |')
    t, ok = insert_before(t, '| **v32（12/21 20:24–21:20', [row_v33, row_v33b], 'READMErows'); ok_all &= ok

    # 2) 仿真行：标注 v33 重跑
    t, ok = sub(t, '（10 tb，v32：', '（10 tb，v33 重跑（RTL 逻辑同 v32，仅属性/时钟改；`results/exp/v33_sim.log`）：', 'READMEsim'); ok_all &= ok

    # 3) 时序/资源行
    new_tim = (
        '| 时序/资源（v33，54.545 MHz） | 实现后 **WNS +1.256 ns / WHS +0.067 ns**（TNS/THS 0，0 违例；post-synth +4.220；'
        'v32 为 +2.643/+0.064 @50 MHz）；Slice LUT **24739**（46.50%）、FF **10019**（9.42%）、BRAM **116.5**（83.21%）、DSP **74**（33.64%）'
        '（逻辑同 v32，资源几乎不变） |')
    t, ok = replace_line(t, '| 时序/资源（v32）', new_tim, 'READMEtim'); ok_all &= ok

    # 4) 新增 "v33 改了什么" 行（放在 v32 改了什么 之前）
    chg_row = (
        '| **v33 改了什么** | ① `scripts/bd.tcl`：`PCW_FPGA0_PERIPHERAL_FREQMHZ` 50→**55**（实际 **54.545456 MHz**）；'
        '② `rtl/tess_axil.sv`/`rtl/tess_axil.v`：`FREQ_HZ` 50000000→**54545456**（两个文件的 `X_INTERFACE_PARAMETER`）；'
        '③ `_mk_v33_scripts.py`（新脚本）：从新 XSA 解 `ps7_init_v33.tcl`、生成 `_program_v33.tcl`/`_v33_board_all.tcl`/`_v33_verify_board.py`/'
        '`run_e1e2_v33.ps1`/`run_v33_board.ps1`/`_merge_hw_measure_v33.py`（时钟系数 54545.45）；'
        '④ **无 RTL 逻辑改动、无权重/语义/golden 变化**（sim 全量、上板 5/5 48/48 验证） |')
    t, ok = insert_before(t, '| **v32 改了什么** |', [chg_row], 'READMEchg'); ok_all &= ok

    # 5) 复现步骤 / 回退 / §5 命令
    reps = [
        ('（10 tb；默认 L4F104 + v32 RTL）', '（10 tb；默认 L4F104 + v33 RTL）', 'README40'),
        ('（~20 min；日志 `results\\bd_vivado_v32.log`）', '（~24 min；日志 `results\\bd_vivado_v33.log`）', 'README41'),
        ('`xsdb.bat results\\_program_v32.tcl` → `xsdb.bat results\\_v32_board_all.tcl` → `python results\\_v32_verify_board.py` → 重跑 `_program_v32.tcl` → `pwsh -File results\\exp\\run_e1e2_v32.ps1 -Port COM11`',
         '`xsdb.bat results\\_program_v33.tcl` → `xsdb.bat results\\_v33_board_all.tcl` → `python results\\_v33_verify_board.py` → 重跑 `_program_v33.tcl` → `pwsh -File results\\exp\\run_e1e2_v33.ps1 -Port COM11`（`_program_v33.tcl` 会 source 新 XSA 解出的 `results\\exp\\ps7_init_v33.tcl`）',
         'README42'),
        ('（v32 见 §31、v31 见 §30、v30 见 §29', '（v33 见 §32、v32 见 §31、v31 见 §30、v30 见 §29', 'README43a'),
        ('`docs/20_verify.md` §21、`docs/30_build.md` §22、`docs/66` §19、`docs/70` §23',
         '`docs/20_verify.md` §22、`docs/30_build.md` §23、`docs/66` §20、`docs/70` §24', 'README43b'),
        ('5. 回退：v32→v31 只换 bit（同权重/golden：`results/bit_v31/tessera_ps_v31.bit`）；',
         '5. 回退：v33→v32 只换 bit（同权重/golden：`results/bit_v32/tessera_ps_v32.bit`，同时 `_program_v32.tcl` 用旧 ps7_init 50 MHz——回退 bit 必须配回旧 ps7_init）；v32→v31 只换 bit（同权重/golden：`results/bit_v31/tessera_ps_v31.bit`）；',
         'README44'),
        ('**默认形状 = L4F104（v30–v32）**', '**默认形状 = L4F104（v30–v33）**', 'README132'),
        ('~20 分钟；日志 results\\bd_vivado_v32.log', '~24 分钟；日志 results\\bd_vivado_v33.log', 'README140'),
        ('# 4) 上板（BOOT MODE=JTAG）：烧 v32 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v32.tcl\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v32_board_all.tcl',
         '# 4) 上板（BOOT MODE=JTAG）：烧 v33 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v33.tcl\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v33_board_all.tcl',
         'README45'),
    ]
    for old, new, lab in reps:
        t, ok = sub(t, old, new, lab); ok_all &= ok

    # 6) §6 限制 1 与 8：补 v33
    t, ok = sub(t, '**v32（+softmax_row P1 流水 + FIFO 反压 P2）**：prefill(12) **158,568**（−11.0%）、decode **58,506**（−1.0%）；再快需更宽口/提频。',
                '**v32（+softmax_row P1 流水 + FIFO 反压 P2）**：prefill(12) **158,568**（−11.0%）、decode **58,506**（−1.0%）；**v33（P3 提频 50→54.545 MHz，逻辑不变）**：拍数同 v32、墙钟 ×0.9166（prefill(12) 2.907 ms、decode 1.094–1.169 ms/tok）；再快需更宽口或 >57 MHz（WNS +1.256 @54.545）。',
                'README153'); ok_all &= ok
    t, ok = sub(t, '相对 v21（283k / 1.47M 拍、decode 197 tok/s）v32 累计 decode **~4.8×**、prefill **~9.3×**。',
                '相对 v21（283k / 1.47M 拍、decode 197 tok/s）v32 累计 decode **~4.8×**、prefill **~9.3×**；v33 再 ×1/0.9166（墙钟 decode ~1,000 tok/s 级 @NP1）。',
                'README165a'); ok_all &= ok
    t, ok = sub(t, '；剩余候选 prefill 行并行、提频、E7 合并；见 `docs/50_technique.md` §9。',
                '；已做 P3 提频（v33：50→54.545 MHz，墙钟 −8.3%）；剩余候选 prefill 行并行、E7 合并；见 `docs/50_technique.md` §9。',
                'README165b'); ok_all &= ok

    if ok_all:
        write(p, t)
        print('README OK', len(t.split('\n')), 'lines')
    else:
        print('README: some replacements failed — not written')
        sys.exit(1)

# ============================================================ docs/50
p = 'docs/50_technique.md'
t = read(p)
if '12/21 更新**：**v33' in t:
    print('docs/50 already patched')
else:
    old = '> **12/21 更新**：**v32 = v30 权重 + v31 流水 + P1 softmax_row 跨行流式 + P2 FIFO 反压/token 计数**'
    new = ('> **12/21 更新**：**v33 = v32 逻辑 + P3 提频（FCLK0 请求 55 → 实际 54.545456 MHz）**（`docs/90` §32）：只改 `scripts/bd.tcl` 的 `PCW_FPGA0_PERIPHERAL_FREQMHZ` 50→55 与 `rtl/tess_axil.{sv,v}` 的 `FREQ_HZ` 50000000→54545456；**拍数同 v32**（prefill(12) 158,568、decode 58,506 拍/词），墙钟 ×0.9166（TTFT 1.131–8.831→**1.037–8.095 ms**、TPOT 1.193–1.275→**1.094–1.169 ms**、e2e(ItWas,48) 60.650→**55.596 ms / 863.3 tok/s**）；WNS +1.256 @54.545 MHz（上限 ≈57.3 MHz）；上板 5/5 48/48 无缺 token；\n'
           '> **12/21 更新**：**v32 = v30 权重 + v31 流水 + P1 softmax_row 跨行流式 + P2 FIFO 反压/token 计数**')
    t, ok = sub(t, old, new, 'D50-update'); ok_all &= ok
    t, ok = sub(t, '建议：C 已做（v28）、B 已做（v31：prefill −15.4% / decode −7.2%）、P1/P2 已做（v32：prefill −11.0% / decode −1.0%；已上板 5/5 48/48）；剩余候选：提频（50→55 MHz 预计 −9% 墙钟，先做）、prefill 行并行（行 D）、E7 合并。',
                '建议：C 已做（v28）、B 已做（v31：prefill −15.4% / decode −7.2%）、P1/P2 已做（v32：prefill −11.0% / decode −1.0%；已上板 5/5 48/48）、**P3 已做（v33：50→54.545 MHz，墙钟 −8.3%，WNS +1.256；已上板）**；剩余候选：prefill 行并行（行 D）、E7 合并、再压 SM2 剩余（S_A_SM2 13,472 拍）。',
                'D50-advice'); ok_all &= ok
    # 追加 v33 吞吐/时序行到 §9 表格前（直接改 v31 行备注）
    t, ok = sub(t, '1. **吞吐**（v31 实测）：', '1. **吞吐**（v31 实测；**v33 拍数同 v32**：prefill(12) 158,568、decode 58,506 拍/词，54.545 MHz 墙钟 ×0.9166）：', 'D50-tp'); ok_all &= ok
    if ok_all and 'docs/50' not in ():
        write(p, t); print('docs/50 OK', len(t.split('\n')), 'lines')
    else:
        print('docs/50: replacements failed'); sys.exit(1)

# ============================================================ docs/90 §32 + 台账 100
p = 'docs/90_experiment_report.md'
t = read(p)
if '## 32. v33' in t:
    print('docs/90 §32 already present; skip append')
else:
    sec32 = '''
---

## 32. v33：P3 提频（FCLK0 请求 55 → 实际 54.545456 MHz）（12/21 21:26–21:59）

### 32.1 动机与改动
- 动机：v32 实现后 50 MHz 下 WNS **+2.643 ns**（关键路径 ≈17.36 ns → 上限 ≈57.6 MHz）；P3 = 提频到 55 MHz 请求（PS7 PLL 实际 **54.545456 MHz**；周期 18.333 ns，×0.9166 墙钟）。
- 改动（**无 RTL 逻辑改动、无权重/语义/golden 变化**）：
  - `scripts/bd.tcl`：`CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {50}` → `{55}`；PS7 反算实际 54.545456 MHz。
  - `rtl/tess_axil.sv` + `rtl/tess_axil.v`：`X_INTERFACE_PARAMETER` 的 `FREQ_HZ 50000000` → `54545456`（BD 必须与 FCLK 实际频率一致，否则 validate 报 `[BD 41-238] FREQ_HZ does not match`）。
  - `_mk_v33_scripts.py`（新）：从新 XSA 解 `ps7_init_v33.tcl` + 生成 `_program_v33.tcl`/`_v33_board_all.tcl`/`_v33_verify_board.py`/`run_e1e2_v33.ps1`/`run_v33_board.ps1`/`_merge_hw_measure_v33.py`（时钟系数 54545.45）；**关键**：旧 ps7_init 会把 FCLK 配回 50 MHz，上板必须 source 新 XSA 的解（新表 `0xF8000170 = 0x00102100`，旧表 `0x00600600`）。

### 32.2 构建（`results/bd_vivado_v33.log`、`results/exp/bd_v33_console.log`）
- **第一次构建失败（1 min）**：`BD_V33_EXIT=1`；`[BD 41-238] FREQ_HZ does not match between /tess_axil_0/sys_clk(50000000) and /processing_system7_0/FCLK_CLK0(54545456)` → 改 `FREQ_HZ` 后重跑。
- 第二次（21:29–21:51，**24 min**，`BD_V33_EXIT=0`）：
  - `=== PS7 PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ = 54.545456 ===`；post-synth WNS **+4.220 ns**；
  - impl **WNS +1.256 ns / WHS +0.067 ns**（TNS/THS 0，0 违例；路由 estimate WNS=1.257）；
  - 资源：Slice LUT **24,739**（46.50%）、FF **10,019**（9.42%）、BRAM **116.5**（83.21%）、DSP **74**（33.64%）—— 逻辑同 v32，几乎不变；
  - bit `results/bit_v33/tessera_ps_v33.bit`（4,045,674 B，SHA256 `AA7B08601471B6A43BA6D17323565ABA5451E9E586EC615C632D0D4A812DDAEF`）；
  - xsa `results/bit_v33/tessera_ps_v33.xsa`（1,472,467 B，SHA256 `E0DDC2AE196DEFAB4C5F6118653207E898FD59DF152BDCE3C9021E368AE21D2C`）；`prj/tessera_ps/tessera_ps_v33.{bit,xsa}` 副本。

### 32.3 仿真（v33 重跑，`results/exp/v33_sim.log`）
- `pwsh -File scripts/sim.ps1` → **ALL PASS**（10/10；RTL 逻辑同 v32）：tb_axil 117/117、tb_gemm_row 840/840（1715）、tb_gemm_simple 16/16（28）、tb_kv 4096/4096、tb_lcd_text 16/16、tb_model E2E PASS（8 步 × 512 logits）、tb_norm 84/84（387）、tb_sample PASS（greedy == golden）、tb_softmax PASS（phase1 16/16 86 + phase2 48/48 48）、tb_uart 5/5。
- golden：`golden_v33_board.json` 与 v32 逐位一致（`_mk_v33_scripts.py` 断言）。

### 32.4 上板验收（COM11 + JTAG，21:57–21:59；`results/hw_v33_all.log`、`results/exp/hw_v33_verify.log`）
- 烧写 `_program_v33.tcl`（source `results/exp/ps7_init_v33.tcl`）成功 → `_v33_board_all.tcl` → **无 RETRY、无缺 token**；`_v33_verify_board.py`：**5/5 贪心 48/48**（tessera/FirstNL/ROMEO/ItWas/zzz）、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3、tokens 0..511。
- 板上 `[5] cycles`：tessera 2,910,281 / FirstNL 2,922,635 / ROMEO 3,036,774 / ItWas 3,032,423 / zzz 3,990,150；sample1 3,017,697（两次同）、sample2 3,042,270。
  - 注：固件 `[5] done, cycles=… (ms @50MHz)` 里的 ms 是旧 50 MHz 换算（仅显示）；TTFT/TPOT/e2e 由 `XTime` 墙钟测，真值见下。

### 32.5 E1/E2（`results/hw_measure_v33.{csv,log}`；20 次全确定，并入 `hw_measure.csv` +21 → 212 行）
| NP | 1 | 1 | 2 | 3 | 6 | 8 | 12 | 11 | 21 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|
| TTFT v33 (ms) | 1.037 | 1.037 | 1.140 | 1.246 | 1.577 | 1.985 | 2.907 | 2.673 | 5.122 | 8.095 |
| TTFT v32 (ms) | 1.131 | 1.131 | 1.244 | 1.359 | 1.720 | 2.166 | 3.172 | 2.916 | 5.588 | 8.831 |
| TPOT v33 (ms) | 1.094 | 1.094 | 1.096 | 1.099 | 1.106 | 1.111 | 1.121 | 1.118 | 1.142 | 1.169 |
| TPOT v32 (ms) | 1.193 | 1.193 | 1.196 | 1.199 | 1.207 | 1.212 | 1.222 | 1.220 | 1.246 | 1.275 |
- e2e（48 tok）：NP1 **52.474 ms / 914.7 tok/s**（v32 57.245 ms / 838.5）；NP12(ItWas) **55.596 ms / 863.3 tok/s**（v32 60.650 ms / 791.4）；NP32 **63.059 ms / 761.1 tok/s**（v32 68.791 ms / 697.7）。TTFT/TPOT 相对 v32 比值 0.9166–0.917，与 50/54.545 = 0.9166 吻合。
- E0 行（merge 脚本）：cycles_prefill = TTFT × 54,545.45、cycles_avg_token = TPOT × 54,545.45 —— ItWas 的 TTFT 2.907 ms × 54,545.45 = 158,560 ≈ 仿真 prefill 158,568 ✓；TPOT 1.121 ms × 54,545.45 ≈ 61,150 拍/词（含固件/采集开销；纯仿真 decode 58,506 拍/词，v32 的 ×50,000 指标 61,100 同口径）。

### 32.6 结论与回退
- **P3 达成**：50 → 54.545 MHz（请求 55），WNS **+1.256 ns**（0 违例），上板 5/5 48/48、20 次确定性；墙钟 **−8.3%**（TTFT 1.131–8.831→1.037–8.095 ms；TPOT 1.193–1.275→1.094–1.169；e2e(ItWas) 60.650→55.596 ms；e2e(NP32) 68.791→63.059 ms）；无 RTL 逻辑/权重/语义/golden 变化。
- 余量：54.545 MHz 下 WNS +1.256 → 理论上限 ≈ **57.3 MHz**；再提需先压路径（如 SM2 剩余 13,472 拍 / 16-lane）。回退：v33→v32 只换 bit（`results/bit_v32/tessera_ps_v32.bit`）+ 旧 ps7_init（50 MHz）；v33 权重/golden 同 v30–v32。
- 产物：`results/bit_v33/`、`results/hw_v33_all.log`、`results/exp/hw_v33_verify.log`、`results/hw_measure_v33.{csv,log}`、`results/exp/v33_sim.log`、`results/exp/_mk_v33_scripts.py`、`results/exp/ps7_init_v33.tcl`、`_v33_*.tcl/py`、`run_e1e2_v33.ps1`、`run_v33_board.ps1`。
'''
    t = t.rstrip('\n') + '\n' + sec32
    write(p, t)
    print('docs/90 §32 appended')

# 台账行 100（在 99 行后插入；幂等）
t = read(p)
if '| 100 | v33：P3 提频' not in t:
    lines = t.split('\n')
    hits = [i for i, l in enumerate(lines) if l.startswith('| 99 |')]
    if len(hits) != 1:
        print('LEDGER MISS', len(hits)); sys.exit(1)
    row100 = ('| 100 | v33：P3 提频 50→54.545 MHz（12/21 21:26–21:59） | '
              '`scripts/bd.tcl`（`PCW_FPGA0_PERIPHERAL_FREQMHZ` 50→55）、`rtl/tess_axil.sv`/`.v`（`FREQ_HZ` 50000000→54545456）、'
              '`_mk_v33_scripts.py`、`ps7_init_v33.tcl`、`run_v33_board.ps1`、`_v33_*`、`run_e1e2_v33.ps1`、`_merge_hw_measure_v33.py`、'
              '`results/bit_v33/`、`results/hw_v33_all.log`、`results/hw_measure_v33.{csv,log}`、`results/exp/v33_sim.log` | '
              'PS7 实际 **54.545456 MHz**；`FREQ_HZ` 不匹配导致第一次构建失败（`[BD 41-238]`）→ 改 54545456 后 24 min 成功；'
              'impl **WNS +1.256 / WHS +0.067**（0 违例）、post-synth +4.220；LUT 24,739、FF 10,019、BRAM 116.5、DSP 74；'
              'bit `AA7B0860…2DDAEF`（4,045,674 B）、xsa `E0DDC2AE…21D2C`；sim 10/10 ALL PASS；'
              '上板 **5/5 48/48 无 RETRY**、T1/T2 逐位一致；E1/E2：TTFT 1.037–8.095 ms、TPOT 1.094–1.169 ms/tok、'
              'e2e(ItWas) 55.596 ms/863.3 tok/s、e2e(NP32) 63.059 ms/761.1 tok/s（较 v32 ×0.9166，−8.3%）；'
              '`hw_measure.csv` +21 → 212 行；**无 RTL 逻辑/权重/golden 变化** | '
              '正（墙钟 −8.3%）→ **v33 = 生产**；余量 ≈57.3 MHz；回退 v33→v32 换 bit+旧 ps7_init；`docs/90` §32 |')
    lines[hits[0] + 1:hits[0] + 1] = [row100]
    t = '\n'.join(lines)
    write(p, t)
    print('docs/90 ledger row 100 inserted')
else:
    print('docs/90 ledger row 100 already present')

# ============================================================ docs/20 §22
p = 'docs/20_verify.md'
t = read(p)
if '## 22. v33' not in t:
    sec = '''
## 22. v33（P3 提频 54.545456 MHz）仿真 + 上板（12/21 21:26–21:59）
- 仿真：`pwsh -File scripts/sim.ps1` → **ALL PASS**（10/10，RTL 逻辑同 v32；`results/exp/v33_sim.log`）；golden `golden_v33_board.json` 与 v32 逐位一致。
- 构建：`scripts/bd.tcl` 请求 55 MHz → PS7 实际 **54.545456 MHz**；impl **WNS +1.256 / WHS +0.067**（0 违例）；LUT 24,739、FF 10,019、BRAM 116.5、DSP 74；bit `results/bit_v33/tessera_ps_v33.bit`（SHA256 `AA7B0860…2DDAEF`）。
- 上板：`_program_v33.tcl`（source `ps7_init_v33.tcl`）→ `_v33_board_all.tcl` → `_v33_verify_board.py`：**5/5 贪心 48/48**、T1 两次一致、T1/T2 = tb RUN1/RUN3；E1/E2：TTFT **1.037–8.095 ms**、TPOT **1.094–1.169 ms/tok**、e2e(ItWas,48) **55.596 ms / 863.3 tok/s**（详见 `docs/90` §32）。
'''
    t = t.rstrip('\n') + '\n' + sec
    write(p, t); print('docs/20 §22 appended')

# ============================================================ docs/30 §23
p = 'docs/30_build.md'
t = read(p)
if '## 23. v33' not in t:
    sec = '''
## 23. v33（P3 提频 54.545456 MHz）构建与上板（12/21 21:26–21:59）
- 改 `scripts/bd.tcl` 的 `PCW_FPGA0_PERIPHERAL_FREQMHZ` 50→55（PS7 反算 54.545456 MHz）；`rtl/tess_axil.sv`/`.v` 的 `FREQ_HZ` 改 54545456（否则 `[BD 41-238]` validate 失败）；`_mk_v33_scripts.py` 从新 XSA 解 `ps7_init_v33.tcl` 生成全套脚本。
- 构建（~24 min，`results/bd_vivado_v33.log`）：post-synth WNS +4.220；impl **WNS +1.256 / WHS +0.067**；LUT 24,739（46.50%）、FF 10,019、BRAM 116.5、DSP 74；bit `results/bit_v33/tessera_ps_v33.bit`（4,045,674 B，SHA256 `AA7B0860…2DDAEF`）；xsa 1,472,467 B。
- 上板：`_program_v33.tcl`（source `results\\exp\\ps7_init_v33.tcl`，旧 ps7_init 会把 FCLK 配回 50 MHz）→ `_v33_board_all.tcl` → `_v33_verify_board.py` → 重烧 → `run_e1e2_v33.ps1 -Port COM11` → `_merge_hw_measure_v33.py`；`hw_measure.csv` +21 → 212 行。
'''
    t = t.rstrip('\n') + '\n' + sec
    write(p, t); print('docs/30 §23 appended')

# ============================================================ docs/66 §20
p = 'docs/66_int8.md'
t = read(p)
if '## 20. v33' not in t:
    sec = '''
## 20. v33：P3 提频（12/21；RTL 逻辑/语义/形状/布局均不变，仅时钟约束）
- `scripts/bd.tcl`：FCLK0 请求 55 → PS7 实际 54.545456 MHz；`rtl/tess_axil.{sv,v}` `FREQ_HZ` 50000000→54545456（BD 与 FCLK 实际频率必须一致）。
- 无 RTL 逻辑改动 → sig/语义/golden 不变（`golden_v33_board.json` == v32 逐位）；拍数同 v32（prefill(12) 158,568、decode 58,506），墙钟 ×0.9166。
- 上板：5/5 贪心 48/48、T1/T2 逐位一致；`results/exp/v33_sim.log` ALL PASS；`docs/90` §32。
'''
    t = t.rstrip('\n') + '\n' + sec
    write(p, t); print('docs/66 §20 appended')

# ============================================================ docs/70 §24
p = 'docs/70_architecture.md'
t = read(p)
if '## 24. v33' not in t:
    sec = '''
## 24. v33：P3 提频（12/21；时钟架构）
- 时钟树：PS7 FCLK_CLK0 → `tess_axil_0/sys_clk`（AXI-Lite 异步桥 `s00_couplers`）→ `tess_axil` → `tess_top`/`sched`/`lcd_text`；v33 把 FCLK0 由 50 → 54.545456 MHz（请求 55，PS7 PLL 反算）；LCD 像素时钟 = sys_clk/2 由此随之 → ~27.3 MHz（800×480 刷新率 ~42 Hz 仍满足）。
- BD 接口属性 `FREQ_HZ` 与 FCLK 实际值绑定：`tess_axil.{sv,v}` 改 54545456 才能过 validate；`ps7_init` 必须用新 XSA 那份（旧值把 FCLK0 分频写回 50 MHz）。
- 逻辑/时序路径不变：WNS +1.256 ns @54.545 MHz；见 `docs/90` §32。
'''
    t = t.rstrip('\n') + '\n' + sec
    write(p, t); print('docs/70 §24 appended')

print('PATCH_SEC32 done')
