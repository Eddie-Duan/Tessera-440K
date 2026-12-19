# -*- coding: utf-8 -*-
# rtl-pipe helper: fast exact-value check using tb_cycles outputs
# (_cyc_logits_all.txt / _cyc_steps.txt) vs results/vectors/golden.json
import json, sys, io
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
g = json.loads((ROOT / "results/vectors/golden.json").read_text(encoding="utf-8"))
gsteps = g["steps"]
vals = [int(x) for x in (ROOT / "results/exp/_cyc_logits_all.txt").read_text().split()]
toks = []
for ln in (ROOT / "results/exp/_cyc_steps.txt").read_text().splitlines():
    p = ln.split()
    if p and p[0] == "TOKEN":
        toks.append(int(p[2]))
n = min(len(gsteps), len(toks))
bad_tok = 0
bad_val = 0
for s in range(n):
    gl = gsteps[s]["logits"]
    rl = vals[s * 512:(s + 1) * 512]
    nb = sum(1 for i in range(512) if gl[i] != rl[i])
    if nb:
        bad_val += nb
        first = next(i for i in range(512) if gl[i] != rl[i])
        print("step %d: %d/512 logits differ (first idx=%d gold=%d rtl=%d)" % (s, nb, first, gl[first], rl[first]))
    ga = int(gsteps[s]["argmax"])
    if ga != toks[s]:
        bad_tok += 1
        print("step %d: argmax gold=%d rtl=%d" % (s, ga, toks[s]))
ok = (n == len(gsteps) == len(toks)) and bad_val == 0 and bad_tok == 0
print("CYC_E2E %s steps=%d/%d logits_diff=%d tok_diff=%d" % ("PASS" if ok else "FAIL", n, len(gsteps), bad_val, bad_tok))
sys.exit(0 if ok else 1)
