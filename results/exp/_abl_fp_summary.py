# -*- coding: utf-8 -*-
"""_abl_fp_summary.py — 汇总 abl_fp_*.json（q15/exp8/rope17 vs base），打印并写 abl_fp_summary.txt。"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ("base", "q15", "exp8", "rope17")

recs = {}
for v in ORDER:
    p = HERE / f"abl_fp_{v}.json"
    if p.exists():
        recs[v] = json.loads(p.read_text(encoding="utf-8"))

lines = []
base = recs.get("base")
if base is None:
    lines.append("base 结果缺失（abl_fp_base.json 不存在）")
else:
    lines.append("变体（seed=%s, steps=%s, 15k=?；对照 s10 base）" % (base.get("seed"), base.get("steps")))
    hdr = f"{'variant':8s} | {'old bpb':>8s} {'old CI':>17s} {'old acc':>8s} | {'new bpb':>8s} {'new CI':>17s} {'new acc':>8s} | {'Δold':>8s} {'Δnew':>8s} | val8"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for v in ORDER:
        if v not in recs:
            continue
        r = recs[v]
        e = r["eval"]
        o, n = e["old"], e["new"]
        meta = r.get("meta") or {}
        val8 = meta.get("val8_best_loss") or meta.get("val_loss") or float("nan")
        if v == "base":
            d_old = d_new = 0.0
        else:
            d_old = o["bpb"] - base["eval"]["old"]["bpb"]
            d_new = n["bpb"] - base["eval"]["new"]["bpb"]
        lines.append(
            f"{v:8s} | {o['bpb']:8.5f} [{o['bpb_ci'][0]:.4f},{o['bpb_ci'][1]:.4f}] {o['acc_pct']:8.3f} | "
            f"{n['bpb']:8.5f} [{n['bpb_ci'][0]:.4f},{n['bpb_ci'][1]:.4f}] {n['acc_pct']:8.3f} | "
            f"{d_old:+8.5f} {d_new:+8.5f} | {val8:.4f}")

lines.append("")
lines.append("注：base == _ablate_struct --variant norm_exact 同 seed 复现（s10 eval_bpe_i8 参考 2.72183/2.62566）。")
txt = "\n".join(lines)
print(txt)
(HERE / "abl_fp_summary.txt").write_text(txt + "\n", encoding="utf-8")
