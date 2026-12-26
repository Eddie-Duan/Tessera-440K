# -*- coding: utf-8 -*-
"""收尾：docs/50、docs/66、docs/90 台账中残留的"待板卡"改已验（v34/v35/v28）。"""
import io, os
REPO = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"
def rd(p): return io.open(os.path.join(REPO, p), encoding="utf-8").read()
def wr(p, s): io.open(os.path.join(REPO, p), "w", encoding="utf-8", newline="\n").write(s)

p = "docs/50_technique.md"; t = rd(p)
reps = [
 ("sim 10/10；上板待板卡。", "sim 10/10；上板已验 12/26 20:00（5/5 48/48、E1/E2 与 v34 一致）。"),
 ("sim 10/10；**上板待板卡**。", "sim 10/10；**上板已验 12/26 19:10**（5/5 48/48、E1/E2 与 v33 一致）。"),
 ("sim 10/10；上板待板卡）**", "sim 10/10；上板已验 12/26 19:10）**"),
]
for old, new in reps:
    assert t.count(old) == 1, (old, t.count(old)); t = t.replace(old, new)
wr(p, t)

p = "docs/66_int8.md"; t = rd(p)
reps = [
 ("构建 WNS +0.831；上板待板卡。", "构建 WNS +0.831；上板已验 12/26 19:10（5/5 贪心 48/48、T1/T2 与 tb 一致、E1/E2 与 v33 一致）。"),
 ("构建 WNS +1.002（v34 +0.831）；上板待板卡。", "构建 WNS +1.002（v34 +0.831）；上板已验 12/26 20:00（5/5 贪心 48/48、T1/T2 与 tb 一致、E1/E2 与 v34 一致）。"),
]
for old, new in reps:
    assert t.count(old) == 1, (old, t.count(old)); t = t.replace(old, new)
wr(p, t)

p = "docs/90_experiment_report.md"; t = rd(p)
reps = [
 ("**上板待板卡重连**（本机无 COM/FTDI/xsdb 目标）", "上板已验（12/17 22:08：5/5 贪心 48/48、T1/T2 与 tb 一致、E1/E2 已测）"),
 ("**v35 已部署（12/26 19:27–19:54；EMA 影子权重，sim 10/10 + 构建完）；v35 上板待板卡接入**", "**v35 已部署并上板已验（12/26 19:27–19:54 部署；20:00 上板 5/5 48/48、T1/T2 与 tb 一致、E1/E2 与 v34 一致）**"),
]
for old, new in reps:
    assert t.count(old) == 1, (old, t.count(old)); t = t.replace(old, new)
wr(p, t)

# 最终残留
for f in ["README.md"] + [os.path.join("docs", x) for x in os.listdir(os.path.join(REPO, "docs")) if x.endswith(".md")]:
    s = rd(f)
    hits = [(k + 1, l[:110]) for k, l in enumerate(s.split("\n")) if ("待板" in l or "待卡" in l)]
    if hits: print(f, "残留:", hits[:3])
print("PATCH3_OK")
