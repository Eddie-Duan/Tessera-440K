# v25 E1/E2 结果并入 results/hw_measure.csv（v25 行追加；E0 追加）
import csv, io

path = "results/hw_measure.csv"
rows = list(csv.DictReader(io.open(path, encoding="utf-8-sig")))
if any(r.get("version") == "v25" for r in rows):
    print("hw_measure.csv 已有 v25 行，跳过")
    raise SystemExit

src = list(csv.DictReader(io.open("results/hw_measure_v25.csv", encoding="utf-8-sig")))
# csv 字段: prompt,np,n_gen,ttft_ms,tpot_ms,...
new = []
for r in src:
    tt = float(r["ttft_ms"]); tp = float(r["tpot_ms"]); np_ = int(r["np"])
    new.append({
        "exp": "E1", "version": "v25", "prompt": r["prompt"], "np": np_, "n_gen": int(r.get("n_gen", 48)),
        "cycles_prefill": int(round(tt * 50000)), "cycles_avg_token": int(round(tp * 50000)),
        "ttft_ms": r["ttft_ms"], "tpot_ms": r["tpot_ms"], "tok_s": r.get("tok_s", ""),
        "notes": "COM11 fw [perf] 平均 TTFT/TPOT（v25 LM Head 2拍/切片）",
    })
# 按 np 排序，与 v23/v24 行序一致（a,ab,abc,abcd,ROMEO,zzzzzzzz,ItWas,the10,the20,the32）
order = {"a": 1, "ab": 2, "abc": 3, "abcd": 4, "ROMEO:": 5, "zzzzzzzz": 6,
         "It was the best of times, it was": 7, "the x10": 8, "the x20": 9, "the x32": 10}
new.sort(key=lambda r: (r["np"], order.get(r["prompt"], 99)))
rows.extend(new)
# E0 row（prefill(12) 261,786 / decode 109,529，来自 cycles_summary_v25）
rows.append({
    "exp": "E0", "version": "v25", "prompt": "It was the best of times, it was", "np": 12, "n_gen": 48,
    "cycles_prefill": 261786, "cycles_avg_token": 109529,
    "ttft_ms": "", "tpot_ms": "", "tok_s": "", "notes": "基线（v25 生产：LM Head 2拍/切片）；decode 为 8 步 tb_cycles 平均",
})
cols = ["exp", "version", "prompt", "np", "n_gen", "cycles_prefill", "cycles_avg_token", "ttft_ms", "tpot_ms", "tok_s", "notes"]
with io.open(path, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in cols})
print("appended %d v25 E1 rows + 1 E0 row; total rows=%d" % (len(new), len(rows) + 1))
