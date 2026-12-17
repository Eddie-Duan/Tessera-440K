# -*- coding: utf-8 -*-
import io, os
ROOT = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"
def load(rel): return io.open(os.path.join(ROOT, rel), encoding="utf-8").read()
def save(rel, s): io.open(os.path.join(ROOT, rel), "w", encoding="utf-8", newline="\n").write(s)

s = load("docs/50_technique.md")
a = "仿真 10/10 + 构建通过（WNS +2.159）；**上板待板卡重连**；剩余："
b = "仿真 10/10 + 构建通过（WNS +3.039）；**已上板（12/17 22:08：5/5 48/48、T1/T2 一致；E1/E2 TTFT 1.12–13.19 ms / TPOT 1.198–1.301 ms）**；剩余："
assert s.count(a) == 1; s = s.replace(a, b)
a = "构建 WNS +3.039、LUT 16,630、BRAM 116.5/140、DSP 66）；**上板待板卡重连** |"
b = "构建 post-synth WNS +6.117 / impl +3.039、LUT 16,630、BRAM 116.5/140、DSP 66）；**已上板验收（12/17 22:08：5/5 贪心 48/48、T1/T2 一致；E1/E2 实测）** |"
assert s.count(a) == 1; s = s.replace(a, b)
save("docs/50_technique.md", s)

s = load("docs/90_experiment_report.md")
a = "1. **生产维持 v27 权重**；v28 只是结构提速（逐位等价、golden 不变），**上板验收待板卡重连**（§23.7）。"
b = "1. **生产维持 v27 权重**；v28 只是结构提速（逐位等价、golden 不变），**上板验收已通过（12/17 22:08，§23.7）**。"
assert s.count(a) == 1; s = s.replace(a, b)
save("docs/90_experiment_report.md", s)
print("stale fixed")
