# -*- coding: utf-8 -*-
import io
p = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\docs\90_experiment_report.md"
s = io.open(p, encoding="utf-8").read()
old = "**上板待板卡接入** | `docs/90` §36 | 12/26 19:56 |"
new = "**20:00 上板已验** | `docs/90` §36 | 12/26 20:02 |"
assert s.count(old) == 1, s.count(old)
io.open(p, "w", encoding="utf-8", newline="\n").write(s.replace(old, new))
print("LEDGER_OK")
