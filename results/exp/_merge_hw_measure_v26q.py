# -*- coding: utf-8 -*-
"""v26 安静固件 E1/E2 并入 results/hw_measure.csv（替换旧的打印口径行）。"""
import csv, io, re

P = "results/hw_measure.csv"
rows = [r for r in csv.DictReader(io.open(P, encoding="utf-8-sig")) if r.get("version") != "v26"]

log = io.open("results/hw_measure_v26.log", encoding="utf-8", errors="replace").read()
cyc = [int(x) for x in re.findall(r"\[5\] done, cycles=(\d+)", log)]
perf = re.findall(r"\[perf\] TTFT=([\d.]+)ms TPOT=([\d.]+)ms decode=([\d.]+) tok/s e2e=([\d.]+) tok/s \(48 tok, ([\d.]+)ms\)", log)
assert len(cyc) == 20 and len(perf) == 20, (len(cyc), len(perf))

src = list(csv.DictReader(io.open("results/hw_measure_v26.csv", encoding="utf-8-sig")))
assert len(src) == 20
name = {"P1_a": "a", "P2_ab": "ab", "P3_abc": "abc", "P4_abcd": "abcd", "P5_romeo": "ROMEO:",
        "P6_zzz": "zzzzzzzz", "P7_itwas": "It was the best of times, it was",
        "P8_the10": "the x10", "P9_the20": "the x20", "P10_the32": "the x32"}
new = []
for i, (r, c, p) in enumerate(zip(src, cyc, perf)):
    assert abs(float(p[0]) - float(r["ttft_ms"])) < 0.002
    new.append({"exp": "E1", "version": "v26", "prompt": name[r["prompt"]], "np": int(r["np"]), "n_gen": 48,
                "cycles_prefill": int(round(float(r["ttft_ms"]) * 50000)),
                "cycles_avg_token": int(round(float(r["tpot_ms"]) * 50000)),
                "ttft_ms": r["ttft_ms"], "tpot_ms": r["tpot_ms"], "tok_s": p[3],
                "notes": "COM11 安静固件(TESS_TOK_LOG=0)；[perf] TTFT/TPOT，e2e=%s tok/s (48 tok, %s ms)；[5]cycles=%d" % (p[3], p[4], c)})
itw = [r for r in new if r["prompt"] == "It was the best of times, it was"][0]
new.append({"exp": "E0", "version": "v26", "prompt": "It was the best of times, it was", "np": 12, "n_gen": 48,
            "cycles_prefill": 244506, "cycles_avg_token": 108089,
            "ttft_ms": itw["ttft_ms"], "tpot_ms": itw["tpot_ms"], "tok_s": itw["tok_s"],
            "notes": "基线（v26 生产：softmax_row 三遍流水）；仿真 prefill=244506 / decode 平均=108089；板级安静固件实测"})

for r in rows:
    if r["version"] == "v24":
        if r["exp"] == "E0":
            r["notes"] = r["notes"] + "；TTFT/TPOT/e2e 为 v21 固件口径（逐 token [tok] 打印，含打印开销）；cycles_* 为拍数换算"
rows.extend(new)
with io.open(P, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("hw_measure.csv: v26 rows +%d (total %d)" % (len(new), len(rows)))
