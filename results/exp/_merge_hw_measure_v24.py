# 把 results/hw_measure_v24.csv（COM11 实测）并入 results/hw_measure.csv（v24 行；与 v21–v23 同格式）
# 用法: python results/exp/_merge_hw_measure_v24.py
import csv, io, os

path = "results/hw_measure.csv"
rows = list(csv.DictReader(io.open(path, encoding="utf-8-sig")))
if any(r.get("version") == "v24" for r in rows):
    print("hw_measure.csv 已有 v24 行，跳过")
    raise SystemExit

MAP = {"P1_a": ("a", 1), "P2_ab": ("ab", 1), "P3_abc": ("abc", 2), "P4_abcd": ("abcd", 3),
       "P5_romeo": ("ROMEO:", 6), "P6_zzz": ("zzzzzzzz", 8),
       "P7_itwas": ("It was the best of times, it was", 12),
       "P8_the10": ("the x10", 11), "P9_the20": ("the x20", 21), "P10_the32": ("the x32", 32)}
src = list(csv.DictReader(io.open("results/hw_measure_v24.csv", encoding="utf-8-sig")))
seen = {}
for r in src:
    if int(r["rep"]) != 1:
        continue
    name, np_ = MAP[r["prompt"]]
    seen[name] = {"np": np_, "ttft": r["ttft_ms"], "tpot": r["tpot_ms"]}
new = []
for name, np_ in sorted(seen.items(), key=lambda kv: (kv[1]["np"], 0)):
    v = seen[name]
    new.append({
        "exp": "E1", "version": "v24", "prompt": name, "np": v["np"], "n_gen": 48,
        "cycles_prefill": int(round(float(v["ttft"]) * 50000)),
        "cycles_avg_token": int(round(float(v["tpot"]) * 50000)),
        "ttft_ms": v["ttft"], "tpot_ms": v["tpot"], "tok_s": "",
        "notes": "COM11 fw [perf]；两遍逐位一致；NP<=6 的 TTFT 被 ~3.47ms 固件串口打印地板封底",
    })
rows.extend(new)
rows.append({
    "exp": "E0", "version": "v24", "prompt": "It was the best of times, it was", "np": 12, "n_gen": 48,
    "cycles_prefill": 269977, "cycles_avg_token": 117720, "ttft_ms": "5.400", "tpot_ms": "2.420", "tok_s": "413.0",
    "notes": "基线（v24 生产：E5 行并行+E6 双缓冲）：tb_cycles prefill=269977 / decode 平均=117720；板级 TTFT(12)=5.400ms TPOT(12)=2.420ms",
})
cols = ["exp", "version", "prompt", "np", "n_gen", "cycles_prefill", "cycles_avg_token", "ttft_ms", "tpot_ms", "tok_s", "notes"]
with io.open(path, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in cols})
print("appended %d v24 E1 rows + 1 E0 row; total rows=%d" % (len(new), len(rows) + 1))
