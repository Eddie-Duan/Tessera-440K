# -*- coding: utf-8 -*-
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
p = os.path.join(ROOT, "docs", "90_experiment_report.md")
s = open(p, encoding="utf-8").read()
old = "QW 相对 control 仅 **%+.4f / %+.4f bpb**（%.5f/%.5f vs %.5f/%.5f）→ **权重 int8 格点不是那 0.32/0.40 差距的来源**。"
new = "QW 相对 control 仅 **+0.0007 / +0.0012 bpb**（2.49763/2.34071 vs 2.49694/2.33951）→ **权重 int8 格点不是那 0.32/0.40 差距的来源**。"
if old in s:
    s = s.replace(old, new, 1)
    open(p + ".tmp", "w", encoding="utf-8", newline="\n").write(s)
    os.replace(p + ".tmp", p)
    print("fixed docs/90")
else:
    print("docs/90 anchor not found (already fixed?)")

p2 = os.path.join(ROOT, "results", "exp", "_patch_probe_docs.py")
t = open(p2, encoding="utf-8").read()
old2 = '''        qw_body = (
            "- **QW 归因（per-tensor int8 权重/emb STE，其余 fp32）**：QW 相对 control 仅 **%+.4f / %+.4f bpb**（%.5f/%.5f vs %.5f/%.5f）→ **权重 int8 格点不是那 0.32/0.40 差距的来源**。\\n"'''
new2 = '''        qw_body = (
            ("- **QW 归因（per-tensor int8 权重/emb STE，其余 fp32）**：QW 相对 control 仅 **%+.4f / %+.4f bpb**（%.5f/%.5f vs %.5f/%.5f）→ **权重 int8 格点不是那 0.32/0.40 差距的来源**。\\n" % (d_old, d_new, qwc["old"]["bpb"], qwc["new"]["bpb"], ctrl["old"]["bpb"], ctrl["new"]["bpb"])) +'''
if old2 in t:
    t = t.replace(old2, new2, 1)
    open(p2 + ".tmp", "w", encoding="utf-8", newline="\n").write(t)
    os.replace(p2 + ".tmp", p2)
    print("fixed script")
else:
    print("script anchor not found")
