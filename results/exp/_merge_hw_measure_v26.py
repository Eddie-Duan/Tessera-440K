# -*- coding: utf-8 -*-
"""v26 E1/E2 结果并入 results/hw_measure.csv（v26 行追加 + E0 行）。"""
import csv, io

path = "results/hw_measure.csv"
rows = list(csv.DictReader(io.open(path, encoding="utf-8-sig")))
if any(r.get("version") == "v26" for r in rows):
    print("hw_measure.csv 已有 v26 行，跳过")
    raise SystemExit

src = list(csv.DictReader(io.open("results/hw_measure_v26.csv", encoding="utf-8-sig")))
new = []
for r in src:
    tt = float(r["ttft_ms"]); tp = float(r["tpot_ms"]); np_ = int(r["np"])
    new.append({
        "exp": "E1", "version": "v26", "prompt": r["prompt"], "np": np_, "n_gen": int(r.get("n_gen", 48)),
        "cycles_prefill": int(round(tt * 50000)), "cycles_avg_token": int(round(tp * 50000)),
        "ttft_ms": r["ttft_ms"], "tpot_ms": r["tpot_ms"], "tok_s": r.get("tok_s", ""),
        "notes": "COM11 fw [perf] 平均 TTFT/TPOT（v26 softmax_row 三遍流水）",
    })
order = {"a": 1, "ab": 2, "abc": 3, "abcd": 4, "ROMEO:": 5, "zzzzzzzz": 6,
         "It was the best of times, it was": 7, "the x10": 8, "the x20": 9, "the x32": 10}
new.sort(key=lambda r: (r["np"], order.get(r["prompt"], 99)))
rows.extend(new)
rows.append({
    "exp": "E0", "version": "v26", "prompt": "It was the best of times, it was", "np": 12, "n_gen": 48,
    "cycles_prefill": 244506, "cycles_avg_token": 108089,
    "ttft_ms": "", "tpot_ms": "", "tok_s": "",
    "notes": "基线（v26 生产：softmax_row 三遍流水）；仿真拍数（prefill 12 token / decode 8 步平均）",
})
with io.open(path, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("hw_measure.csv: +%d v26 rows (total %d)" % (len(new) + 1, len(rows)))
