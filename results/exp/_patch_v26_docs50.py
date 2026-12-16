# -*- coding: utf-8 -*-
"""v26 文档补丁（仅 docs/50）。"""
import io, os

ROOT = r"C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
os.chdir(ROOT)
p = "docs/50_technique.md"
s = io.open(p, encoding="utf-8").read()


def rep(old, new, tag):
    global s
    assert s.count(old) == 1, "anchor not unique/missing: " + tag
    s = s.replace(old, new)


rep("## 9. 下一轮候选（v26+，设计 + 实测预估，尚未实施）",
    "## 9. 下一轮候选（v27+，设计 + 实测预估，尚未实施；v26 已实施 A）", "h")

tail = "其余 ~3,100。\n"
add = ("\n> **12/16 更新**：**A 已实施 = v26**（`docs/90` §18）：prefill 261,786→**244,506**（−6.6%）、"
       "decode 109,529→**108,089**（−1.3%），仿真 10/10 + 构建通过（WNS +2.719），上板待板卡重连；"
       "下表 A 行改为已做记录，剩余候选按 **C → B → D** 排。v26 周期：prefill(12) 244,506 = GEMM 152,214（62.2%）"
       "+ attn **41,008**（16.8%，softmax 16,560）+ SwiGLU 20,162 + LM 17,459 + 其余 13,663；"
       "decode 108,089 = GEMM 82,430（76.3%）+ LM 17,459（16.2%）+ attn 5,093（4.7%）+ 其余 ~3,107。\n")
rep(tail, tail + add, "i")

oldA = [l for l in s.splitlines() if l.startswith("| **A. softmax_row 流水**")]
assert len(oldA) == 1, "A row"
newA = ("| ~~A. softmax_row 流水~~ **已做（v26）** | prefill | 见 `docs/90` §18：prefill attn 58,288→**41,008**、"
        "decode attn 6,533→**5,093** | **实测**：每行 176→86 拍（2.05×）、tb_softmax 272→200；"
        "prefill **−17,280（−6.6%）**、decode **−1,440/tok（−1.3%）** | 已完成（12/16 14:09–14:16；仿真 10/10 + 构建通过；上板待重连） |")
rep(oldA[0], newA, "A")

rep("建议：**先 C（decode 1.57×，最大单项）或 A（prefill −6.4%，最省事）**；可随后叠加（A+B+C → decode ~70k、prefill ~230k）。**前提纪律**：v25 先上板对拍（板卡重连后）；不变量是整数语义/权重/固件/golden 不变，回退只换 bit。",
    "建议：**下一步 C（decode 1.57×，最大单项）**；A 已做（v26，prefill −6.6%）；可随后叠加 B（prefill −2.2%）。**前提纪律**：v25/v26 先上板对拍（板卡重连后）；不变量是整数语义/权重/固件/golden 不变，回退只换 bit（v24→v26 仅 bit 不同）。", "rec")

rep("1. **吞吐**：v24 后 prefill 每 token 22,498 拍（GEMM 12,685 + attn 4,857 + LM Head 2,137 + SwiGLU 1,680 + 其余 ~960；GEMM 已到“每拍 4 行 × 8 MAC”的激活读口上限，下一台阶是 attn 行并行 4 行与 LM Head 流水）、decode 117.7k 拍/token（GEMM 70% + LM Head 21.8% + attn 5.5%）；decode 仍是 load-bound 固定成本，比 systolic 阵列低一个数量级。",
    "1. **吞吐**：v26 后 prefill 每 token **20,376** 拍（GEMM 12,685 + attn **3,417** + LM Head 1,455 + SwiGLU 1,680 + 其余 ~1,140；GEMM 已到“每拍 4 行 × 8 MAC”的激活读口上限）、decode **108,089** 拍/token（GEMM 76.3% + LM Head 16.2% + attn 4.7% + 其余 ~3.8%）；decode 仍是 load-bound 固定成本，比 systolic 阵列低一个数量级。", "7-1")

rep("4. **时序余量**：v24 实现后 **WNS +2.406 ns / WHS +0.069 ns**（post-synth +6.236 ns；见 docs/20_verify.md §13 与 `results/bd_vivado_v24.log`；v23 为 +2.691 / +5.819）。",
    "4. **时序余量**：v26 实现后 **WNS +2.719 ns / WHS +0.052 ns**（post-synth +6.185 ns；见 docs/20_verify.md §15 与 `results/bd_vivado_v26.log`；v25 为 +1.822 / +5.057）。", "7-4")

io.open(p, "w", encoding="utf-8", newline="").write(s)
print("docs/50 ok")
