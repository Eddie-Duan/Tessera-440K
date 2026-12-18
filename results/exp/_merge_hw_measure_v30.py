# -*- coding: utf-8 -*-
"""v30 安静固件 E1/E2 并入 results/hw_measure.csv（12/18 23:47）。"""
import csv, io, re

P = "results/hw_measure.csv"
rows = [r for r in csv.DictReader(io.open(P, encoding="utf-8-sig")) if r.get("version") != "v30"]
log = io.open("results/hw_measure_v30.log", encoding="utf-8", errors="replace").read()
cyc = [int(x) for x in re.findall(r"\[5\] done, cycles=(\d+)", log)]
perf = re.findall(r"\[perf\] TTFT=([\d.]+)ms TPOT=([\d.]+)ms decode=([\d.]+) tok/s e2e=([\d.]+) tok/s \(48 tok, ([\d.]+)ms\)", log)
assert len(cyc) == 20 and len(perf) == 20, (len(cyc), len(perf))

src = list(csv.DictReader(io.open("results/hw_measure_v30.csv", encoding="utf-8-sig")))
assert len(src) == 20
name = {"P1_a": "a", "P2_ab": "ab", "P3_abc": "abc", "P4_abcd": "abcd", "P5_romeo": "ROMEO:",
        "P6_zzz": "zzzzzzzz", "P7_itwas": "It was the best of times, it was",
        "P8_the10": "the x10", "P9_the20": "the x20", "P10_the32": "the x32"}
new = []
for i, (r, c, p) in enumerate(zip(src, cyc, perf)):
    assert abs(float(p[0]) - float(r["ttft_ms"])) < 0.002
    new.append({"exp": "E1", "version": "v30", "prompt": name[r["prompt"]], "np": int(r["np"]), "n_gen": 48,
                "cycles_prefill": int(round(float(r["ttft_ms"]) * 50000)),
                "cycles_avg_token": int(round(float(r["tpot_ms"]) * 50000)),
                "ttft_ms": r["ttft_ms"], "tpot_ms": r["tpot_ms"], "tok_s": p[3],
                "notes": "COM11 安静固件(TESS_TOK_LOG=0)；[perf] TTFT/TPOT，e2e=%s tok/s (48 tok, %s ms)；[5]cycles=%d" % (p[3], p[4], c)})
itw = [r for r in new if r["prompt"] == "It was the best of times, it was"][0]
new.append({"exp": "E0", "version": "v30", "prompt": "It was the best of times, it was", "np": 12, "n_gen": 48,
            "cycles_prefill": itw["cycles_prefill"], "cycles_avg_token": itw["cycles_avg_token"],
            "ttft_ms": itw["ttft_ms"], "tpot_ms": itw["tpot_ms"], "tok_s": itw["tok_s"],
            "notes": "v30 生产（L4F104，4 层 / FFN=104）权重同 v29（v27 权重）之外的新形状：prefill(12) 210,664 拍（tb_model STEP0；v29 161,396，+30.5%）；decode 均值 ~63,700 拍/词（v29 58,449，+9.0%）；TTFT(12) 3.228→4.213 ms、TPOT 1.235→1.406 ms；精度 old 2.67926→2.64957、new 2.56951→2.52177（v30 §29）"})

rows.extend(new)
with io.open(P, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("hw_measure.csv: v30 rows +%d (total %d)" % (len(new), len(rows)))
