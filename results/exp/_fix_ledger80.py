# -*- coding: utf-8 -*-
import io

p = "docs/90_experiment_report.md"
s = io.open(p, encoding="utf-8", newline="").read()
rep = {
    "{F['wns_synth']}": "+6.117",
    "{F['wns_impl']}": "+3.039",
    "{F['whs_impl']}": "+0.048",
    "{F['lut_total']}": "16,630",
    "{F['ff']}": "6,210",
    "{F['bram']}": "116.5",
    "{F['dsp']}": "66",
    "{F['bit_sha']}": "EF75A5F3…C536A3FA",
}
n = 0
for k, v in rep.items():
    n += s.count(k)
    s = s.replace(k, v)
io.open(p, "w", encoding="utf-8", newline="").write(s)
print("replaced tokens:", n)
