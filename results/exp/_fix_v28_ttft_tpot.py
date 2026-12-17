# -*- coding: utf-8 -*-
import io, os
ROOT = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"
def load(rel): return io.open(os.path.join(ROOT, rel), encoding="utf-8").read()
def save(rel, s): io.open(os.path.join(ROOT, rel), "w", encoding="utf-8", newline="\n").write(s)

s = load("docs/20_verify.md")
old = "TTFT **1.12/1.24/1.36/2.39/3.14/4.69/4.29/8.35/13.19 ms**（NP 1/2/3/6/8/12/11/21/32）；TPOT **1.198–1.301 ms**（NP1 1.198）；e2e(ItWas, 48 tok) **57.5 ms（835 tok/s, NP1）→ 74.4 ms（645 tok/s, NP32）**；`results/hw_measure_v28.{csv,log}` 已并入 `results/hw_measure.csv`（+21 行，含 E0 行）。与预估一致（TTFT(12) 4.69 ms ≈ 预估 2.9? 注：NP=12 TTFT=4.69 ms，v27 为 9.68 ms）。"
new = "TTFT **1.12/1.239/1.361/2.392/3.143/4.686/4.295/8.351/13.194 ms**（NP 1/2/3/6/8/12/11/21/32）；TPOT **1.198/1.202/1.205/1.215/1.222/1.235/1.232/1.265/1.301 ms**；e2e(ItWas, 48 tok) **57.5 ms（835 tok/s, NP1）→ 74.4 ms（645 tok/s, NP32）**；`results/hw_measure_v28.{csv,log}` 已并入 `results/hw_measure.csv`（+21 行，含 E0 行）。TTFT(12) 4.69 ms（v27 9.68 ms，−51.6%；与仿真 234,292 拍 = 4.69 ms 吻合）；TPOT(NP1) 1.198 ms（v27 2.196 ms，−45.4%）；e2e(ItWas) 57.5 ms（v27 107 ms，−46%）。"
assert s.count(old) == 1
save("docs/20_verify.md", s.replace(old, new))

s = load("docs/90_experiment_report.md")
old = "TTFT **1.12/1.24/1.36/2.39/3.14/4.69/4.29/8.35/13.19 ms**（NP 1/2/3/6/8/12/11/21/32）；TPOT **1.198/1.199/1.199/1.199/1.203/1.209/1.219/1.245/1.265/1.301 ms**（NP 1/2/3/4/6/8/11/12/21/32）"
new = "TTFT **1.12/1.239/1.361/2.392/3.143/4.686/4.295/8.351/13.194 ms**（NP 1/2/3/6/8/12/11/21/32）；TPOT **1.198/1.202/1.205/1.215/1.222/1.235/1.232/1.265/1.301 ms**（对应 NP 1/2/3/6/8/12/11/21/32）"
assert s.count(old) == 1
save("docs/90_experiment_report.md", s.replace(old, new))
print("fixed TTFT/TPOT text")
