# -*- coding: utf-8 -*-
# 下一轮候选（v26+）设计+预估写入 docs/50 §9 与 docs/90 台账行 58
import io, os

def patch(path, pairs, append=None):
    s = io.open(path, encoding="utf-8").read()
    for old, new in pairs:
        if s.count(old) != 1:
            raise SystemExit("anchor count=%d in %s: %r" % (s.count(old), path, old[:100]))
        s = s.replace(old, new)
    if append:
        s = s.rstrip("\n") + "\n\n" + append.strip("\n") + "\n"
    tmp = path + ".tmp"
    io.open(tmp, "w", encoding="utf-8", newline="\n").write(s)
    os.replace(tmp, path)
    print("patched", path, len(s))

d50 = """## 9. 下一轮候选（v26+，设计 + 实测预估，尚未实施）

基于 v25 实测周期（`results/exp/cycles_summary_v25.txt`、`results/cycles_hist.log`）：prefill(12) 261,786 拍 = GEMM 152,214（58.1%）+ attn 58,288（22.3%）+ SwiGLU 20,162 + LM Head 17,459 + norm/rope/emb/res/copy/misc 13,663；decode 109,529 拍/token = GEMM 82,430（75.3%）+ LM Head 17,459（15.9%）+ attn 6,533（6.0%）+ 其余 ~3,100。

| 候选 | 目标 | 实测依据 | 预估收益 | 代价/风险 |
|---|---|---|---|---|
| **C. 64-bit 权重口（w.mem 重排）** | **decode** | decode 109,529 = 权重流下限 98,432（393,728 B ÷ 4 B/拍）的 **90%**；GEMM 82,430 + LM 17,459 几乎全是"每拍读 32-bit 权重"的扫描 | 每拍 2 词 → 下限 49,216：GEMM ≈41,000、LM ≈9,300 → decode ≈**70k 拍/token（1.57×）**（2.19→1.40 ms，~714 tok/s）；e2e(NP12) 119→**~71 ms**；prefill −3%（LM 17.5k→~9.3k） | 中：`export_mem`/`make_hexmem` 打包 w64（**49,152×64 bit = 96 RAMB36，BRAM 不变**，与现 3×32,768×32 同为 96 块；w64[k] = {下一 32-bit 字, 当前 32-bit 字}）；`tess_top`/`tess_axil` 改单 64-bit ROM；`gemm_row` wdata 64-bit；LM Head 2 切片/拍；`sched` 的 wbase/waddr 按 64-bit 字重算；tb 权重模型；约 3–4 h |
| **A. softmax_row 流水** | **prefill** | attn 58,288/12 = 4,857/token：softmax 等待（ST44）**2,832** = attn 的 43% / prefill 12.9%；`softmax_row` 实测 176 拍/行 = 3 遍×16 词×3 拍 + DIV 33 | 读地址/数据流水后每遍 16 词 ≈18 拍 → ~90 拍/行：prefill **−16.8k（−6.4%）**、decode −1.4k（−1.3%） | 低：只改 `rtl/softmax_row.sv`（108 行）+ tb_softmax 期望；约 1–2 h |
| **B. attn PT/分数/AV 流水** | prefill | PT（ST38-41）9,600 = 800/token（每行 50 拍 × 16 头层）；分数 520/token、AV 520/token（每 key 5 拍） | PT 50→~20 拍/行：**−5.7k（−2.2%）**；key 循环 5→3 拍：−1.0k | 低–中：改 `sched` 的 S_A_* 状态；tb 拍数断言同步 |
| **D. attn 行并行（多行共享 K/V 读）** | prefill | 分数+AV 合计 13,520/12 = 1,127/token（4.3% prefill）；因果掩码使各行 key 区间不同（row r 有 r+1 个 key），需按 key 外循环重排 | prefill −4k 量级（~1.5%）；decode 无收益 | 中：S_A_* 重排 + 多组 dot 树 |
| **E7. 合并/调度清理** | — | misc + 状态切换 | <1% | — |

建议：**先 C（decode 1.57×，最大单项）或 A（prefill −6.4%，最省事）**；可随后叠加（A+B+C → decode ~70k、prefill ~230k）。**前提纪律**：v25 先上板对拍（板卡重连后）；不变量是整数语义/权重/固件/golden 不变，回退只换 bit。
"""

d90_pairs = [
    ("| — | **未执行/未做** | ① S0-30k 对照",
     "| 58 | 下一轮候选分析（12/16 14:05–14:20） | 读 v25 周期 + `cycles_hist.log` + `softmax_row.sv`：decode 109,529 = 权重流 32-bit 下限 98,432 的 90%；attn 里 softmax 等待 2,832/token（prefill 58,288 的 58% 是 softmax） | 候选：C 64-bit 权重口 decode **1.57×**（BRAM 96 不变）；A softmax 流水 prefill **−6.4%**；B PT/分数 流水 prefill −2~3%；D attn 行并行 ~1.5% | 待用户定序（v25 上板后） | `docs/50` §9 |\n| — | **未执行/未做** | ① S0-30k 对照"),
    ("- 剩余大头：**attn 行并行**（prefill 22.3% / decode 6.0%）、GEMM K=128 行仍 load-bound（32 拍/token 已与 run 对齐）、64-bit 宽 ROM 构想（decode 权重流下限 49,216 拍 → 若改宽 ROM 约 2×，需先做 BRAM 探针）。",
     "- 剩余大头：**attn**（prefill 22.3% / decode 6.0%，其中 softmax 等待占 attn 的 43–58%）与 **decode 权重流**（109,529 拍 = 32-bit 端口下限 98,432 的 90%）。下一轮候选与实测预估见 `docs/50` §9：**C 64-bit 权重口（decode 1.57×，BRAM 96 不变、w64 49,152 字）**、A softmax 流水（prefill −6.4%）、B PT/分数流水（prefill −2~3%）。"),
]
patch("docs/90_experiment_report.md", d90_pairs)
patch("docs/50_technique.md", [], append=d50)
print("NEXT LEVERS DOCS PATCHED")
