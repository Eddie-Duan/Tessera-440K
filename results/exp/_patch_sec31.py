# -*- coding: utf-8 -*-
"""v32 文档回填：README / docs/90 §31 + 台账行 99 / docs/20 §21 / docs/30 §22 / docs/66 §19 / docs/70 §23 / docs/50。
用法：python -X utf8 results\\exp\\_patch_sec31.py
幂等保护：发现已打补丁（README 含 'v32（12/21'）则只补未完成项时报告。
"""
import io, sys, os

REPO = r'C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K'
os.chdir(REPO)

def read(p):
    return io.open(p, encoding='utf-8').read()

def write(p, s):
    io.open(p, 'w', encoding='utf-8', newline='\n').write(s)

def replace_line(text, startswith, newline, label):
    lines = text.split('\n')
    idx = [i for i, l in enumerate(lines) if l.startswith(startswith)]
    if len(idx) != 1:
        print(f'!! {label}: startswith={startswith[:40]!r} matches={len(idx)}'); return text, False
    lines[idx[0]] = newline
    return '\n'.join(lines), True

def insert_before(text, before_startswith, newlines, label):
    lines = text.split('\n')
    idx = [i for i, l in enumerate(lines) if l.startswith(before_startswith)]
    if len(idx) != 1:
        print(f'!! {label}: before={before_startswith[:40]!r} matches={len(idx)}'); return text, False
    i = idx[0]
    lines[i:i] = newlines
    return '\n'.join(lines), True

def sub(text, old, new, label):
    if old not in text:
        print(f'!! {label}: old not found: {old[:50]!r}'); return text, False
    if text.count(old) != 1:
        print(f'!! {label}: old occurs {text.count(old)}x'); return text, False
    return text.replace(old, new, 1), True

ok = True

# ============ README ============
p = 'README.md'
t = read(p)
new12 = ('## 0. 当前状态（2026-12-21，**v32 = L4F104 权重 + P1 softmax 流水 + P2 FIFO 反压/token 计数**：4 层 / FFN=104、390,144 参数；'
         '精度与 v30/v31 相同 old **2.64957**（−0.030）、new **2.52177**（−0.048）bpb；prefill(12) **158,568 拍**（v31 178,152，−11.0%；v30 210,664，−24.7%）、'
         'decode **58,506 拍/词**（v31 59,082，−1.0%）；TTFT **1.131–8.831 ms**、TPOT **1.193–1.275 ms/tok**（COM11 实测）；仿真+构建+**上板通过**）')
t, ok = replace_line(t, '## 0. 当前状态（2026-12-19，**v31', new12, 'READMEmain'); ok and None
row_v32 = ('| **v32（12/21 20:24–21:20，P1 softmax 流水 + P2 FIFO 反压，生产）** | **RTL 改动（权重/语义/golden 不变）**：'
           '① `rtl/softmax_row.sv` 重写（`prenorm` 模式：跳过 M 趟；E 流式 16·rows+2 拍、32 行并行 DIV 32 拍、P 流式 16·rows+2 拍 → 单次 32·rows+37 拍；'
           'rows=12 时 1,032→420 拍；sched 传 `prenorm=1\'b1`，旧通用路径保留给 tb phase1）；'
           '② P2 `sched` 新端口 `tok_ready`（`S_FIN` 在 `!tok_ready` 时停等，不再丢 token）、`tess_axil` 接 `~fifo_full` + 新寄存器 `0x20 TOKCNT / 0x24 TOKDROP / 0x28 FIFOCNT`；'
           '`tess_top`/tb 接 `1\'b1`；prefill(12) 178,152→**158,568 拍**（−11.0%）、decode 59,082→**58,506 拍/词**（−0.97%）；'
           'tb_axil 114→**117/117**（CYCLES=143,299）、tb_model 8 步 591,724→**568,103**；'
           '构建 post-synth WNS +5.862、impl **+2.643 / +0.064**、LUT **24,737**、FF **10,019**、BRAM **116.5**、DSP **74**；'
           'bit `results/bit_v32/tessera_ps_v32.bit`（SHA256 `5738AE6B345588C0270BC7F9DF376A891A4C6651578F28D896234E3B6D010A82`，4045674 B）；`docs/90` §31 |')
row_v32b = ('| **v32 上板（12/21 21:15–21:17）** | ✅ **5/5 贪心 48/48（FirstNL 48/48，无缺 token）**、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；'
            '板上 `[5] cycles` tessera 2,910,281 / FirstNL 2,922,635 / ROMEO 2,922,635 / ItWas 3,032,423 / zzz 3,331,666（v31 ItWas 3,079,079）；'
            'TTFT **1.131–8.831 ms**、TPOT **1.193–1.275 ms/tok**、e2e(ItWas,48) **60.650 ms / 791.4 tok/s**、e2e(NP1) 57.245 ms / 838.5 tok/s、e2e(NP32) 68.791 ms / 697.7 tok/s；'
            '`hw_measure.csv` +21 行（191 行） |')
t, ok = insert_before(t, '| **v31（12/19 10:21–10:37，L4F104 + attn/SwiGLU 流水，生产）**', [row_v32, row_v32b], 'READMErows'); ok and None
sim_row = ('| **仿真** | `pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb，v32：tb_axil **117/117**（CYCLES=143,299，新增 TOKCNT/TOKDROP/FIFOCNT 检查）、'
           'tb_gemm_row 840/840 **cycles=1715**、tb_gemm_simple 16/16 **cycles=28**、tb_kv **4096/4096**、tb_lcd_text 16/16、'
           'tb_model E2E 8 步 × 512 logits 逐值相等 **cycle=568,103**（v31 591,724）、tb_norm 84/84 cycles=387、tb_sample PASS、'
           'tb_softmax PASS（phase1 prenorm=0 16/16 cycles=86 + phase2 prenorm=1 48/48 cycles=48）、tb_uart 5/5；L2F320 回归 `-d TESS_L2F320` 另跑；L3F176 实验分支 `TESS_L3F176` 保留） |')
t, ok = replace_line(t, '| **仿真** | `pwsh -File scripts/sim.ps1`', sim_row, 'READMEsim'); ok and None
tim_row = ('| 时序/资源（v32） | 实现后 **WNS +2.643 ns / WHS +0.064 ns**（TNS/THS 0，0 违例；post-synth +5.862；v31 为 +2.944/+0.045）；'
           'Slice LUT **24737**（46.50%）、FF **10019**（9.42%）、BRAM **116.5**（83.21%）、DSP **74**（33.64%）（P1 的 32 行缓冲 + 并行除法使 LUT/FF 上升，仍余 53% LUT） |')
t, ok = replace_line(t, '| 时序/资源（v31）', tim_row, 'READMEtim'); ok and None
chg_row = ('| **v32 改了什么** | ① P1 `rtl/softmax_row.sv` 重写：跨行流式（E 遍读 rows·stride 字、写回 e；DIV 32 条 lane 并行 31 步长除、32 拍；P 遍读 e 写 p）+ `prenorm` 输入（PT 已把有效 lane 平移到最大 100 → 跳过 M 遍、mx 恒 100，数学等价）；'
           '`sched` 的 softmax 实例 `.prenorm(1\'b1)`；旧逐行三遍路径在 `prenorm=0` 下保留（tb_softmax phase1 逐位对照）；'
           '② P2 `sched` 新端口 `tok_ready`：`S_FIN` 仅 `tok_ready` 时发 token 并前进，否则保持（`token_valid` 不发）；`tess_axil` 接 `~fifo_full`；新计数器 `tok_cnt`/`tok_drop_cnt` + 读口 `0x20 TOKCNT / 0x24 TOKDROP / 0x28 FIFOCNT`；'
           '`tess_top`、tb_model/tb_sample/tb_cycles 接 `1\'b1`；tb_axil 新增 3 项计数检查；③ 权重/语义/golden 不变（`mem/`、`rtl/params.svh` 不动） |')
t, ok = insert_before(t, '| **v31 改了什么** |', [chg_row], 'READMEchg'); ok and None
limit_row = ('| **已知限制（仍在）** | ① 吞吐（v32）：decode **58,506 拍/token** = 权重流下限（64-bit 口 49,216 拍）的 **84%**（GEMM 41.0k + LM 8.8k + attn 5.4k + norm 1.2k + 其余 ~2.0k）；'
             'prefill(12) **158,568 拍**（per-token 13,214；GEMM 50.4% + attn 22.0% + norm 7.9% + LM 5.5% + SwiGLU 5.1% + 其余）；再提速需更宽权重口/提频/多 bank 或 prefill 行并行；'
             '② 规模 390,144 参数（v30–v32；int8 ROM 容量 393,216 B = 6×16,384×32 已满，`w.mem` 留 4,096 B 零）；③ 精度：BPE-int8 只到"局部通顺的碎片"（v30–v32 2.52 bpb）；'
             '容量/温度/结构已排查（`docs/90` §20–§21）；**L3F176 未部署**（12/19 实验 old 2.64232 / new 2.52864、new acc 21.05% vs v30 21.40% → 不优于 v30，关闭）；生产 = **v32**（v30 权重 + v31 流水 + P1/P2） |')
t, ok = replace_line(t, '| **已知限制（仍在）**', limit_row, 'READMElimit'); ok and None
for old, new, lbl in [
    ('（10 tb；默认 L4F104 + v31 RTL）', '（10 tb；默认 L4F104 + v32 RTL）', 'README40'),
    ('（~16 min；日志 `results\\bd_vivado_v31.log`）', '（~20 min；日志 `results\\bd_vivado_v32.log`）', 'README41'),
    ('`xsdb.bat results\\_program_v31.tcl` → `xsdb.bat results\\_v31_board_all.tcl` → `python results\\_v31_verify_board.py` → 重跑 `_program_v31.tcl` → `pwsh -File results\\exp\\run_e1e2_v31.ps1 -Port COM11`',
     '`xsdb.bat results\\_program_v32.tcl` → `xsdb.bat results\\_v32_board_all.tcl` → `python results\\_v32_verify_board.py` → 重跑 `_program_v32.tcl` → `pwsh -File results\\exp\\run_e1e2_v32.ps1 -Port COM11`', 'README42'),
    ('（v31 见 §30、v30 见 §29', '（v32 见 §31、v31 见 §30、v30 见 §29', 'README43a'),
    ('`docs/20_verify.md` §20、`docs/30_build.md` §21、`docs/66` §18、`docs/70` §22', '`docs/20_verify.md` §21、`docs/30_build.md` §22、`docs/66` §19、`docs/70` §23', 'README43b'),
    ('5. 回退：v31→v30 只换 bit（同权重/golden：`results/bit_v30/tessera_ps_v30.bit`）；',
     '5. 回退：v32→v31 只换 bit（同权重/golden：`results/bit_v31/tessera_ps_v31.bit`）；v31→v30 只换 bit（同权重/golden：`results/bit_v30/tessera_ps_v30.bit`）；', 'README44'),
    ('**默认形状 = L4F104（v30/v31）**', '**默认形状 = L4F104（v30–v32）**', 'README132'),
    ('~16 分钟；日志 results\\bd_vivado_v31.log', '~20 分钟；日志 results\\bd_vivado_v32.log', 'README140'),
    ('# 4) 上板（BOOT MODE=JTAG）：烧 v31 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v31.tcl\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v31_board_all.tcl',
     '# 4) 上板（BOOT MODE=JTAG）：烧 v32 bit+ELF → 自动 5 prompt 贪心 + 采样 + 校验\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_program_v32.tcl\nD:\\Xilinx\\Vivado\\2020.2\\bin\\xsdb.bat results\\_v32_board_all.tcl', 'README144'),
]:
    t, ok = sub(t, old, new, lbl); ok and None
new150 = ('1. **流水化到瓶颈即止**：v22 后 gemm_row 每 8 MAC 1 拍；v23 双缓冲；v25 LM Head 2 拍/切片；v26 softmax 流水；**v28 64-bit 权重口 + v29 8 行并行**：v29 decode **58,449 拍/token**（权重流下限 49,216 的 84%）；'
          '**v30（L4F104）**：prefill(12) 210,664 拍、decode ~63,685 拍/词；**v31（+attn/SwiGLU 流水）**：prefill(12) **178,152**（−15.4%）、decode **59,082**（−7.2%）；'
          '**v32（+softmax_row P1 流水 + FIFO 反压 P2）**：prefill(12) **158,568**（−11.0%）、decode **58,506**（−1.0%）；再快需更宽口/提频。换来的是每个模块都能被逐字节验证。')
t, ok = replace_line(t, '1. **流水化到瓶颈即止**', new150, 'README150'); ok and None
new162 = ('8. **吞吐仍可再上台阶**：v32 仿真 decode **58,506 拍/词**、prefill(12) **158,568 拍**；v31 为 59,082 / 178,152；v30 为 63,685 / 210,664；v29 为 58,449 / 161,396。'
          '相对 v21（283k / 1.47M 拍、decode 197 tok/s）v32 累计 decode **~4.8×**、prefill **~9.3×**。'
          '已做：E6 双缓冲、LM Head 流水、softmax 流水、E5 行并行、C 64-bit 权重口、8 行并行、深窄形 L4F104（v30）、attn/SwiGLU 流水（v31）、softmax_row 跨行流式（P1，v32）、FIFO 反压+token 计数（P2，v32）；剩余候选 prefill 行并行、提频、E7 合并；见 `docs/50_technique.md` §9。')
t, ok = replace_line(t, '8. **吞吐仍可再上台阶**', new162, 'README162'); ok and None
if ok:
    write(p, t); print('README OK', len(t.split('\n')), 'lines')
else:
    print('README: some replacements failed — not written'); sys.exit(1)

# ============ docs/90 append §31 ============
p = 'docs/90_experiment_report.md'
t = read(p)
if '## 31. v32' in t:
    print('docs/90 §31 already present; skip append')
else:
    sec = r'''

---

## 31. v32：P1 softmax_row 流水 + P2 FIFO 反压/token 计数（12/21 20:24–21:20）

### 31.1 授权与起点
- 用户 12/21 20:24「好的，按照你想法继续」授权按建议顺序做三项：(P1) SM2/softmax_row 流水压 prefill；(P2) FIFO 反压 + token 计数；(P3) 50→55–57 MHz 提频（若时间允许）。
- 起点 **v31**：prefill(12) **178,152 拍**（attn 54,496 = 30.6%，其中 softmax S_A_SM2 占 **33,056**）；decode **59,082 拍/词**；WNS +2.944（理论极限 ≈58.6 MHz）；权重/golden 同 v30（L4F104）。
- 12/19 上板复盘（§30.5）：FirstNL 曾 41/48（JTAG 轮询停顿 0.64 ms/次 × 1500 次 vs token 1.18 ms/个 → 16 深 FIFO 溢出丢 token）——P2 即为此治本。

### 31.2 P1：softmax_row 跨行流式 + 32 行并行除法 + prenorm
- **观察 1**：PT（`S_A_PT0`）已把行内有效 lane 平移到 `s' = sat8(s − mx + 100)`（最大 lane 恒 =100，未用 lane =77）：因此 softmax 的 M 趟（求行 max）结果恒为 100 —— **M 趟可省**。d' = 100−s'：当 s−mx ≥ −100 时 = mx−s；s−mx < −100 时 s'=−127 → d'=227→clamp 31（原 d>100→31 同 exp=0）；未用 lane 77 → d'=23 → e=0（原 PT 填 77 也是 23）→ **逐位等价**。
- **观察 2**：SM2 占 prefill 33,056 拍（18.6%）= 32 头 × rows(12) × 86 拍/行：其中 M 18 + E 18 + DIV 32 + P 18；逐行三遍，每次只处理一行 16 lane。
- **重写 `rtl/softmax_row.sv`**（v32）：
  - 接口加 `prenorm`（1=行 max 已知 100、跳过 M 趟；0=保留旧逐行三遍路径供自检）；
  - **跨行流式**：E 遍连续读全部 `rows·stride_w` 字（2 拍读延迟），每行写回 e；DIV 段 **32 条 lane 并行**（每行一条，`MAXR=32`）同时走 31 步长除（同一递推：rem 40 bit、rr 32 bit、31 步，32 拍覆盖全部行）；P 遍连续读 e、写 p；一次调用 **E(rows·stride+2) + DIV(32) + P(rows·stride+2)** 拍。rows=12,stride=16 → **420 拍**（v31 为 1,032 拍）。
  - 除法器递推与 v26 单行逐位一致；`R = floor(2^30/S)`，p = sat8((e·R)>>23)。
- `rtl/sched.sv`：softmax 实例 `.prenorm(1'b1)`；其余不变（PT 写回的字即为 prenorm 输入）。
- `tb/tb_softmax.sv`：phase1（`prenorm=0`，rows=4/stride=4）16/16 cycles=**86**（对照旧行为）；phase2（`prenorm=1`，rows=3/stride=2，随机输入按 PT 规则平移后与直接公式逐位比）48/48 cycles=**48**。
- 逐位验证：全量 sim 10/10 ALL PASS；tb_model 8 步 × 512 logits 与 golden 逐值相等（tb_model cycle 591,724→**568,103**）；compare_e2e PASS。

### 31.3 P2：FIFO 反压 + token 计数寄存器
- **根因**：`tess_axil` TOKEN FIFO 深 16，`tok_push = token_valid & ~fifo_full` 丢满时 token；JTAG 轮询（`mrd 0x43C00010` ~0.64 ms/次）比 token 产生（1.18 ms/个）慢且偶发停顿 → 偶发丢 token（12/19 FirstNL 41/48；12/21 调试 `results/exp/_dbg_v31_tok.tcl` 三次重复 att=1/2/3 得 48/48/46 证明是采集侧）。
- `rtl/sched.sv`：新端口 `input logic tok_ready`（"token_out 可被上游接收；0 时在 S_FIN 等"）；`S_FIN` 内 `if (tok_ready) begin token_out<=best_n; token_valid<=1; ... end`（否则保持 S_FIN、不发 token）。
- `rtl/tess_axil.sv`：sched 实例 `.tok_ready(~fifo_full)`；新计数器 `tok_cnt`（每次 start 清零；`tok_push` 时 +1）、`tok_drop_cnt`（`token_valid && fifo_full` 时 +1，反压后恒 0）；读口 `0x20 TOKCNT`、`0x24 TOKDROP`、`0x28 FIFOCNT`（5 位当前占用）。
- `rtl/tess_top.sv`（PL-only LCD 路径）：`.tok_ready(1'b1)`；`tb_model`/`tb_sample`/`tb_cycles` 同接 `1'b1`。
- `tb/tb_axil.sv`：新增 7b2 检查 —— `TOKCNT == 2`（本次 start 推入 2 个 token）、`TOKDROP == 0`（反压无丢）、`FIFOCNT == 0`（读空后）；总检查 114→**117/117**。

### 31.4 仿真与拍数（`results/exp/v32_sim.log`、`results/exp/cycles_summary_v32.txt`）
- 全量：`pwsh -File scripts/sim.ps1` → **ALL PASS**（10 tb；tb_axil 117/117 CYCLES=143,299；tb_gemm_row 840/840 1715；tb_gemm_simple 16/16 28；tb_kv 4096/4096；tb_lcd_text 16/16；tb_model 8 步 **568,103**；tb_norm 84/84 387；tb_sample PASS；tb_softmax PASS（86/48）；tb_uart 5/5）。
- 拍数（`_run_cycles_v32.log`、`cycles_summary_v32.txt`）：**prefill(12) 178,152→158,568（−19,584，−11.0%；per-token 14,846→13,214）**；**decode 59,082→58,506 拍/词（−576，−0.97%）**；tb_model 8 步 591,724→568,103（−4.0%）。
- v32 分解：prefill = GEMM 79,932（50.4%）+ attn **34,912**（22.0%；v31 54,496，其中 SM2 33,056→13,472）+ norm 12,522 + LM 8,756 + SwiGLU 8,116 + residual 6,152 + copy 4,665 + rope 2,884 + emb 409 + misc 220；decode = GEMM 41,024（70.1%）+ LM 8,756（15.0%）+ attn 5,422（9.3%）+ norm 1,170 + swiglu 680 + residual 520 + copy 441 + rope 244 + emb 35 + misc 214。
- 代价：LUT 21,163→**24,737**（+3,574；46.50%）、FF 7,003→**10,019**（+3,016）—— P1 的每行 e/S/R 缓冲（32 行 × 16 lane）+ 32 条并行除法 + P2 计数器；BRAM 116.5、DSP 74 不变。

### 31.5 构建与上板（20:52–21:17）
- 构建（`results/bd_vivado_v32.log`，20:52–21:12，约 20 min，exit 0）：post-synth WNS **+5.862**；impl **WNS +2.643 / WHS +0.064**（TNS/THS 0，0 违例）；LUT 24,737、FF 10,019、BRAM 116.5/140、DSP 74；bit `results/bit_v32/tessera_ps_v32.bit`（4,045,674 B，SHA256 `5738AE6B345588C0270BC7F9DF376A891A4C6651578F28D896234E3B6D010A82`）、`tessera_ps_v32.xsa`（1,460,051 B，SHA256 `E9AE04A7…0F060214D`）。
- 脚本：`_mk_v32_scripts.py` 生成 `_program_v32.tcl`、`_v32_board_all.tcl`、`_v32_verify_board.py`、`exp/run_e1e2_v32.ps1`、`exp/_merge_hw_measure_v32.py`、`vectors/golden_v32_board.json`；`run_v32_board.ps1` 一键 5 步（烧写→5 贪心+T1/T2→校验→重烧+E1/E2→合并）。
- 上板（21:15–21:17，COM11+JTAG）：`_program_v32.tcl` OK → `_v32_board_all.tcl` OK（无 RETRY）→ `_v32_verify_board.py`：**5/5 贪心 48/48**（FirstNL 48/48、ROMEO 48/48、zzzzzzzz 48/48、ItWas 48/48、tessera 48/48）、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3、T1/T2 与贪心不同、tokens 0..511；板上 cycles：tessera 2,910,281 / FirstNL 2,922,635 / ROMEO 2,922,635 / ItWas 3,032,423 / zzz 3,331,666。
- E1/E2（COM11 安静固件，20 次全确定，`results/hw_measure_v32.log`）：TTFT **1.131/1.131/1.244/1.359/1.720/2.166/3.172/2.916/5.588/8.831 ms**（NP 1/1/2/3/6/8/12/11/21/32）；TPOT **1.193–1.275 ms/tok**；e2e(ItWas,48) **60.650 ms / 791.4 tok/s**；e2e(NP1) 57.245 ms / 838.5 tok/s；e2e(NP32) 68.791 ms / 697.7 tok/s；`hw_measure.csv` +21 → **191 行**。
- 对比 v31：TTFT 1.143–9.914 → 1.131–8.831 ms；TPOT 1.205–1.287 → 1.193–1.275 ms；e2e(ItWas,48) 61.583→60.650 ms（−1.5%）；e2e(NP32) 70.416→68.791 ms（−2.3%）。

### 31.6 结论与回退
- **P1 达成**：prefill(12) −11.0%（超过预估的 ~−9% 目标区间下限；softmax 每调用 1,032→420 拍，SM2 33,056→13,472）；decode −1.0%；语义逐位不变（golden 不变）。
- **P2 达成**：FIFO 满时停等不再静默丢 token；`TOKCNT/TOKDROP/FIFOCNT` 可核对（tb 与上板均 TOKDROP=0）。12/19 的 FirstNL 缺 token 属采集侧，可去掉重试（v32 需 30 次重试上限的改法只在 v31 脚本；v32 脚本 `_v32_board_all.tcl` 保持 30 次重试上限以防 JTAG 抖动）。
- **v32 = 生产**（v30 权重 + v31 流水 + P1/P2）；回退 v32→v31 只换 bit（`results/bit_v31/tessera_ps_v31.bit`）。
- 下一步：**P3 提频 50→55 MHz**（WNS +2.643 → 理论 ≈56.4 MHz；55 MHz 留 ~1.6 ns 余量）——需改 `scripts/bd.tcl` 的 `PCW_FPGA0_PERIPHERAL_FREQMHZ`（line 117）并重建，XSA 重新导出 ps7_init.tcl；固件 `[5] ... @50MHz` 文本为旧常量（TTFT/TPOT 为 XTime 墙钟不受影响）。
'''
    t = t.rstrip('\n') + sec + '\n'
    # ledger row 99 before 未执行 row
    lines = t.split('\n')
    idx = [i for i, l in enumerate(lines) if l.startswith('| — | **未执行/未做** |')]
    assert len(idx) == 1, f'未执行 row matches={len(idx)}'
    row99 = ('| 99 | v32：P1 softmax_row 流水 + P2 FIFO 反压/token 计数（12/21 20:24–21:20） | `rtl/softmax_row.sv`（重写：E 流式/DIV 32 行并行/P 流式 + `prenorm`）、`rtl/sched.sv`（`prenorm=1\'b1`、`tok_ready` + S_FIN 门控）、`rtl/tess_axil.sv`（`~fifo_full`→tok_ready、`0x20 TOKCNT/0x24 TOKDROP/0x28 FIFOCNT`）、`rtl/tess_top.sv`/tb 接 `1\'b1`、`tb/tb_axil.sv`（+3 项）、`tb/tb_softmax.sv`（phase1/2）、`_mk_v32_scripts.py`、`_merge_hw_measure_v32.py`、`run_v32_board.ps1`、`_v32_tb_runs.json`、`_run_cycles_v32.log` | '
             'prefill(12) 178,152→**158,568**（−11.0%）；decode 59,082→**58,506**（−0.97%）；tb_axil 117/117（CYCLES=143,299）；tb_model 591,724→568,103；tb_softmax 86+48；构建 20:52–21:12（20 min）post-synth WNS +5.862、impl **+2.643/+0.064**、LUT 24,737、FF 10,019、BRAM 116.5、DSP 74；bit `5738AE6B…`；上板 21:15 **5/5 贪心 48/48（FirstNL 48/48）**、T1/T2 一致；E1/E2 TTFT 1.131–8.831 ms、TPOT 1.193–1.275 ms、e2e(ItWas,48) 60.650 ms/791.4 tok/s | v32 为生产；P1/P2 达成；P3 提频待评估 |')
    lines.insert(idx[0], row99)
    t = '\n'.join(lines)
    t, ok = sub(t, 'v30 上 attn/SwiGLU 流水已做并上板（v31，§30）**', 'v30 上 attn/SwiGLU 流水已做并上板（v31，§30）；**P1 softmax 流水 + P2 FIFO 反压/token 计数已做并上板（v32，§31）**', '未执行行')
    assert ok
    write(p, t); print('docs/90 OK', len(t.split('\n')), 'lines')

# ============ docs/20 §21 ============
p = 'docs/20_verify.md'
t = read(p)
if '## 21. v32' not in t:
    t = t.rstrip('\n') + r'''

## 21. v32（softmax_row 流水 + FIFO 反压）仿真 + 周期 + 构建 + 上板（12/21 20:24–21:20）

- 全量仿真 `scripts/sim.ps1` → **ALL PASS**（10 tb；`results/exp/v32_sim.log`）：tb_axil **117/117**（新增 TOKCNT/TOKDROP/FIFOCNT 检查；CYCLES=143,299）、tb_gemm_row 840/840 1715、tb_gemm_simple 16/16 28、tb_kv 4096/4096、tb_lcd_text 16/16、tb_model E2E 8 步 × 512 logits 逐值相等 **cycle=568,103**（v31 591,724；STEP0 158,568 = prefill(12)）、tb_norm 84/84 387、tb_sample PASS、tb_softmax PASS（phase1 prenorm=0 16/16 cycles=86；phase2 prenorm=1 48/48 cycles=48）、tb_uart 5/5。
- 周期（`results/exp/_run_cycles_v32.log`、`results/exp/cycles_summary_v32.txt`）：**prefill(12) 158,568 拍**（v31 178,152，−11.0%；per-token 13,214）；**decode 58,506 拍/词**（v31 59,082，−0.97%；总 409,540 / 7 步：58,108/58,236/58,364/58,492/58,652/58,780/58,908）；tb_cycles 总拍 568,103。
  分解（v32）：prefill = GEMM 79,932（50.4%）+ attn 34,912（22.0%）+ norm 12,522（7.9%）+ LM 8,756（5.5%）+ SwiGLU 8,116（5.1%）+ residual 6,152 + copy 4,665 + rope 2,884 + emb 409 + misc 220；decode = GEMM 41,024（70.1%）+ LM 8,756（15.0%）+ attn 5,422（9.3%）+ norm 1,170 + swiglu 680 + residual 520 + copy 441 + rope 244 + emb 35 + misc 214。
- 构建（`results/bd_vivado_v32.log`，20:52–21:12，约 20 min，exit 0）：post-synth WNS +5.862；impl **WNS +2.643 / WHS +0.064**（TNS/THS 0，0 违例）；LUT **24,737**（46.50%）、FF **10,019**（9.42%）、BRAM **116.5/140**（83.21%）、DSP **74**（33.64%）。
- 产物：`results/bit_v32/tessera_ps_v32.bit`（4045674 B，SHA256 `5738AE6B345588C0270BC7F9DF376A891A4C6651578F28D896234E3B6D010A82`）、`tessera_ps_v32.xsa`（1460051 B，SHA256 `E9AE04A7…0F060214D`）。
- 上板（21:15–21:17，COM11+JTAG，`run_v32_board.ps1`）：`_program_v32.tcl` → `_v32_board_all.tcl`（无 RETRY）→ `_v32_verify_board.py`（`results/exp/hw_v32_verify.log`）：**5/5 贪心 48/48**（FirstNL/ROMEO/zzzzzzzz/ItWas/tessera 全 48/48）、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3、T1/T2 ≠ 贪心、tokens 0..511。板上 cycles：tessera 2,910,281 / FirstNL 2,922,635 / ROMEO 2,922,635 / ItWas 3,032,423 / zzz 3,331,666。
- E1/E2（`results/hw_measure_v32.{csv,log}`，并入 `hw_measure.csv` +21 → 191 行）：TTFT **1.131/1.131/1.244/1.359/1.720/2.166/3.172/2.916/5.588/8.831 ms**（NP 1/1/2/3/6/8/12/11/21/32）；TPOT **1.193–1.275 ms/tok**；e2e(ItWas,48) **60.650 ms / 791.4 tok/s**、e2e(NP1) 57.245 ms / 838.5 tok/s、e2e(NP32) 68.791 ms / 697.7 tok/s。
- 精度：不变（v30/v31：old 2.64957 / new 2.52177 bpb）；**v32 为生产**。
'''
    write(p, t); print('docs/20 OK', len(t.split('\n')), 'lines')

# ============ docs/30 §22 ============
p = 'docs/30_build.md'
t = read(p)
if '## 22. v32' not in t:
    t = t.rstrip('\n') + r'''

## 22. v32（softmax_row 流水 + FIFO 反压）构建与上板（12/21 20:24–21:20）

- 出 bit：`vivado -mode batch -source scripts\bd.tcl -log results\bd_vivado_v32.log -journal results\bd_vivado_v32.jou -tclargs bitstream`（20:52–21:12，约 20 min，exit 0；控制台 `results/exp/bd_v32_console.log`）。
- 时序/资源（`results/synth_ps/timing_impl.rpt`、`utilization_impl.rpt`）：post-synth WNS +5.862；impl **WNS +2.643 / WHS +0.064**（TNS/THS 0，0 违例）；Slice LUT **24,737**（46.50%）、FF **10,019**（9.42%）、BRAM **116.5/140**（83.21%）、DSP **74**（33.64%）。
- 归档：`results/bit_v32/tessera_ps_v32.bit`（SHA256 `5738AE6B345588C0270BC7F9DF376A891A4C6651578F28D896234E3B6D010A82`，4045674 B）、`tessera_ps_v32.xsa`（1460051 B，SHA256 `E9AE04A7…0F060214D`）；已拷 `prj/tessera_ps/tessera_ps_v32.{bit,xsa}`。
- 脚本：`results/exp/_mk_v32_scripts.py`（生成 `_program_v32.tcl`、`_v32_board_all.tcl`、`_v32_verify_board.py`、`exp/run_e1e2_v32.ps1`、`exp/_merge_hw_measure_v32.py`、`vectors/golden_v32_board.json`、`exp/_v32_tb_runs.json`）；`results/exp/run_v32_board.ps1` 一键 5 步。
- 烧录：`xsdb.bat results\_program_v32.tcl`（bit `results/bit_v32/tessera_ps_v32.bit` + 安静固件 ELF `prj/vitis_gui/tess_app/Debug/tess_app.elf`）。
- 结果（21:15–21:17）：**上板通过**；5/5 贪心 48/48（FirstNL 48/48，无 RETRY）、T1/T2 = tb RUN1/RUN3；TTFT 1.131–8.831 ms（NP 1→32）、TPOT 1.193–1.275 ms/tok、e2e(ItWas,48) 60.650 ms / 791.4 tok/s；`hw_measure.csv` 191 行。
- 回退：v32→v31 只换 bit（同权重/golden）：`results/bit_v31/tessera_ps_v31.bit`；v31→v30 只换 bit：`results/bit_v30/tessera_ps_v30.bit`。
'''
    write(p, t); print('docs/30 OK', len(t.split('\n')), 'lines')

# ============ docs/66 §19 ============
p = 'docs/66_int8.md'
t = read(p)
if '## 19. v32' not in t:
    t = t.rstrip('\n') + r'''

## 19. v32：P1 softmax_row 流水 + P2 FIFO 反压（12/21；RTL 时序改动，int8 语义/形状/布局不变）

- **整数语义、per-channel 重量化、emb int8、BFP、精确 RMSNorm、权重布局、形状（L4F104）、golden 全部不变**：v32 只改 `rtl/softmax_row.sv` 的计算调度（跨行流式 + 32 行并行除法 + `prenorm` 跳过 M 趟；除法器递推与 v26 单行完全同一：rem 40 bit、rr 32 bit、31 步，`R=floor(2^30/S)`、`p=sat8((e·R)>>23)`）与 `rtl/sched.sv` 的 `prenorm=1`、`tok_ready` 门控、`rtl/tess_axil.sv` 保留 `~fifo_full` 反压与 3 个计数寄存器（`0x20 TOKCNT / 0x24 TOKDROP / 0x28 FIFOCNT`，纯观测，不改数据通路）。
- **prenorm 等价性**：PT 已把行内有效 lane 平移到 `s'=sat8(s−mx+100)`（最大 100），softmax 行 max 恒 100；`d'=100−s'`：s−mx≥−100 时 = mx−s；s−mx<−100 时 s'=−127→d'=227→clamp 31（原 d>100→31 同 e=0）；未用 lane 77→d'=23→e=0。故跳过 M 趟逐位等价（tb_softmax phase2 48/48 + tb_model/compare_e2e 逐值相等）。
- 依赖：v30/v31 的 `tools/tessera` 与 `mem/` 不变；**无需重导**（`w.mem` 80DD6518…、`gamma.mem` 7A8C8003…、`params.json` 933B392E…、`golden.json` C996D12D… 不变）。
- 复验：`pwsh -File scripts/sim.ps1` 10/10 ALL PASS（`results/exp/v32_sim.log`）；`run_all.py` 未重跑（无形状/权重改动）。
- 性能：prefill(12) 178,152→**158,568 拍**（−11.0%）、decode 59,082→**58,506**（−0.97%）；构建 WNS +2.643、上板 5/5 48/48；`docs/90` §31。
- 回退：v32→v31 只换 bit（同 mem/golden）：`results/bit_v31/tessera_ps_v31.bit`。
'''
    write(p, t); print('docs/66 OK', len(t.split('\n')), 'lines')

# ============ docs/70 §23 ============
p = 'docs/70_architecture.md'
t = read(p)
if '## 23. v32' not in t:
    t = t.rstrip('\n') + r'''

## 23. v32：softmax_row 跨行流式 + FIFO 反压架构（12/21）

- **softmax_row v2**（`rtl/softmax_row.sv`）：① `prenorm` 输入（1=行 max 已知 100）；② **跨行流式**：E 遍连续处理全部 `rows·stride_w` 字（每行写回 e），DIV 段 32 条 lane 并行（每行一条）31 步长除（32 拍），P 遍连续读 e 写 p；一次调用 `E(rows·stride+2) + DIV(32) + P(rows·stride+2)` 拍（rows=12,stride=16 → **420 拍**，v31 1,032 拍）；③ `prenorm=0` 保留旧逐行三遍路径（tb_softmax phase1 逐位对照）。
- **sched**：softmax 实例 `.prenorm(1'b1)`（PT 平移后行 max=100）；新增 `tok_ready` 端口，`S_FIN` 内 `if (tok_ready)` 才 `token_out<=best_n; token_valid<=1` 并推进，否则留在 S_FIN（FIFO 满时停等，不再静默丢 token）。
- **tess_axil**：`.tok_ready(~fifo_full)`；新计数器 `tok_cnt`（`tok_push` 时 +1，start 清零）、`tok_drop_cnt`（`token_valid && fifo_full`，反压后恒 0）；读口 `0x20 TOKCNT`、`0x24 TOKDROP`、`0x28 FIFOCNT`（当前占用 0..16）。`tess_top`/tb 接 `tok_ready=1'b1`。
- 性能：prefill(12) **158,568** 拍（v31 178,152，−11.0%；attn 54,496→34,912、SM2 33,056→13,472）、decode **58,506** 拍/词（v31 59,082，−1.0%）；LUT 21,163→24,737、FF 7,003→10,019（32 行缓冲 + 并行除法 + 计数器）；精度/语义/golden 不变（`docs/90` §31）。
'''
    write(p, t); print('docs/70 OK', len(t.split('\n')), 'lines')

# ============ docs/50 ============
p = 'docs/50_technique.md'
t = read(p)
if '12/21 更新' not in t:
    upd = ('> **12/21 更新**：**v32 = v30 权重 + v31 流水 + P1 softmax_row 跨行流式 + P2 FIFO 反压/token 计数**（`docs/90` §31）：'
           'softmax 一次调用 `32·rows+37` 拍（rows=12 → 420，v31 1,032；`prenorm` 跳过 M 趟）、`S_FIN` 在 `!tok_ready` 时停等、`TOKCNT/TOKDROP/FIFOCNT` 可核对 → '
           'prefill(12) 178,152→**158,568**（−11.0%）、decode 59,082→**58,506**（−1.0%）；全量 sim 10/10、tb_axil 117/117、tb_model 591,724→568,103；'
           '构建 post-synth WNS +5.862、impl **+2.643/+0.064**、LUT 24,737、FF 10,019；上板 5/5 贪心 48/48（FirstNL 48/48）、T1/T2 与 tb 一致；'
           'E1/E2 TTFT 1.131–8.831 ms、TPOT 1.193–1.275 ms/tok、e2e(ItWas,48) 60.650 ms/791.4 tok/s；精度/golden 不变。**P3 提频 50→55 MHz 待评估**（WNS +2.643 → 理论 ≈56.4 MHz）。\n\n')
    t, ok = sub(t, '> **12/19 更新**：', upd + '> **12/19 更新**：', 'docs50upd')
    assert ok
    row_p1 = ('| ~~P1. softmax_row 跨行流式 + 32 行并行除法~~ **已做（v32）** | prefill | 见 `docs/90` §31：`prenorm` 跳过 M 趟（PT 后行 max=100）；E/P 流式 + 32 lane 并行 DIV | '
              '**实测**：一次调用 1,032→420 拍（rows=12）；prefill(12) 178,152→**158,568（−11.0%）**、decode 59,082→**58,506（−1.0%）**；attn 54,496→34,912、SM2 33,056→13,472 | '
              '已完成并上板（12/21 20:24–21:20；sim 10/10、tb_axil 117/117、构建 WNS +2.643、上板 5/5 48/48；LUT +3,574/FF +3,016） |')
    row_p2 = ('| ~~P2. token FIFO 反压 + 计数~~ **已做（v32）** | 上板可靠性 | 见 `docs/90` §31.3：`S_FIN` 在 `!tok_ready` 停等；`tess_axil` 接 `~fifo_full`；`0x20 TOKCNT/0x24 TOKDROP/0x28 FIFOCNT` | '
              '**实测**：tb_axil 117/117（TOKDROP=0）；上板 FirstNL 48/48 无缺 token；FIFO 满不再丢 token | 已完成（12/21；`tb_axil` +3 检查） |')
    t, ok = sub(t, '| **D. attn 行并行（多行共享 K/V 读）**', row_p1 + '\n' + row_p2 + '\n| **D. attn 行并行（多行共享 K/V 读）**', 'docs50rows')
    assert ok
    old_rec = '建议：C 已做（v28）、B 已做（v31：prefill −15.4% / decode −7.2%，已上板 5/5 48/48）；剩余候选：prefill 行并行（行 D）、提频、E7 合并。'
    new_rec = '建议：C 已做（v28）、B 已做（v31：prefill −15.4% / decode −7.2%）、P1/P2 已做（v32：prefill −11.0% / decode −1.0%；已上板 5/5 48/48）；剩余候选：提频（50→55 MHz 预计 −9% 墙钟，先做）、prefill 行并行（行 D）、E7 合并。'
    t, ok = sub(t, old_rec, new_rec, 'docs50rec'); assert ok
    write(p, t); print('docs/50 OK', len(t.split('\n')), 'lines')
print('PATCH_OK')
