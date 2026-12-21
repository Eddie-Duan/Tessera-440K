# -*- coding: utf-8 -*-
"""_shapesC_summary.py — 汇总 probe_shapesC_<seed>_*.json（int4 / 扩 ROM 大形状扫描）。

对照：L4F104 seed 20261210（s10）老/新 bpb = 2.48292 / 2.30937（§27.4c2）。
打印表并写 results/exp/shapesC_summary.txt。
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = {"old": 2.48292, "new": 2.30937}

rows = []
for p in sorted(HERE.glob("probe_shapesC_*.json")):
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    for name, c in (d.get("configs") or {}).items():
        rows.append((name, p.name, c))

lines = []
hdr = (f"{'shape':8s} {'L':>2s} {'F':>4s} {'params':>8s} | {'old bpb':>8s} {'old acc':>8s} | "
       f"{'new bpb':>8s} {'new acc':>8s} | {'Δold':>8s} {'Δnew':>8s} | best_val")
lines.append(hdr)
lines.append("-" * len(hdr))
for name, fn, c in rows:
    o, n = c["old"], c["new"]
    do = o["bpb"] - BASE["old"]
    dn = n["bpb"] - BASE["new"]
    lines.append(
        f"{name:8s} {c['layers']:2d} {c['ffn']:4d} {c['params']:8d} | "
        f"{o['bpb']:8.5f} {o['acc_pct']:8.3f} | {n['bpb']:8.5f} {n['acc_pct']:8.3f} | "
        f"{do:+8.5f} {dn:+8.5f} | {c['best_val_loss']:.4f}")
lines.append("")
lines.append("对照 L4F104 s10 fp32 代理：2.48292 / 2.30937（int4 L4F104 2.5050/2.3388，int4 代价 ≈ +0.022/+0.029）。")
txt = "\n".join(lines)
print(txt)
(HERE / "shapesC_summary.txt").write_text(txt + "\n", encoding="utf-8")
