# -*- coding: utf-8 -*-
import io, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRM = os.path.join(ROOT, "README.md")
s = io.open(PRM, encoding="utf-8").read()
def rep1(s, old, new, tag):
    assert s.count(old) == 1, "anchor %s count=%d" % (tag, s.count(old))
    return s.replace(old, new)
s = rep1(s,
    "③ 精度：BPE-int8 只到\"局部通顺的碎片\"（v27 2.57 bpb）；结构主因（精确 RMSNorm）已落地，容量（L3/F384）与温度已排除（`docs/90` §20–§21） |",
    "③ 精度：BPE-int8 只到\"局部通顺的碎片\"（v27 2.57 bpb）；结构主因（精确 RMSNorm）已落地，容量（L3/F384）与温度已排除（`docs/90` §20–§21）；**12/17 22:20 后补测**：QAT 10k 与 int4-per-row+QAT 6k 均负（new bpb +0.0147 / +0.0655），L3F320-int4 净收益 ≤0 判负，唯一可行正收益为 L3F176-int8（≤−0.02 bpb，未实施；§25–§26） |",
    "readme-limitation")
s = rep1(s,
    "   **12/16 容量探针复核**（§20）：FFN=384 Δbpb +0.002/−0.009（加宽无效）；L=3 为 −0.041/−0.064 但 int8 装不下；L3F176（同参数深窄）−0.011/−0.024 需 RTL 层循环 → 暂不做。",
    "   **12/16 容量探针复核**（§20）：FFN=384 Δbpb +0.002/−0.009（加宽无效）；L=3 为 −0.041/−0.064 但 int8 装不下；L3F176（同参数深窄）−0.011/−0.024 需 RTL 层循环 → 暂不做。\n   **12/17 补测**（§25–§26）：QAT 10k（new 2.5842 vs 2.5695）与 int4-per-row+QAT 6k（2.6350 vs 2.5695）均负 → int4 格点代价 > L3F320 容量收益，L3F320-int4 判负；L3F176-int8 仍装得下（391,936 B），是唯一可行正收益路线（≤−0.02 bpb，估 3–4 h RTL，未实施）。",
    "readme-ffn")
s = rep1(s,
    "| **v26/v25/v24/v23/v22/v21/v20 历史** | 见 `docs/90` §12–§18；bit 存档 `results/bit_v2x/`（v16–v23 当时误删，v23 可由 `106a9cc` 重建） |",
    "| **精度第三轮：QAT 与 int4 容量探针（12/17 22:20–23:20）** | STE 三处重写（`train.py`）→ QAT 10k 负（old 2.68625/new 2.58422；v27 2.67926/2.56951）；int4-per-row+QAT 6k 负（2.73691/2.63497）→ L3F320-int4 净收益 ≤0 判负；容量账：L3F176-int8 唯一可行（≤−0.02 bpb，未实施）；生产维持 **v27 权重 + v28 结构**；`docs/90` §25–§26 |\n| **v26/v25/v24/v23/v22/v21/v20 历史** | 见 `docs/90` §12–§18；bit 存档 `results/bit_v2x/`（v16–v23 当时误删，v23 可由 `106a9cc` 重建） |",
    "readme-row")
io.open(PRM, "w", encoding="utf-8", newline="\n").write(s)
print("README OK, lines=", s.count("\n") + 1)
