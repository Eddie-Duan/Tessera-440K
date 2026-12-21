# -*- coding: utf-8 -*-
"""v33（54.545 MHz）安静固件 E1/E2 并入 results/hw_measure.csv（12/18 23:47）。"""
import csv, io, re

P = "results/hw_measure.csv"
rows = [r for r in csv.DictReader(io.open(P, encoding="utf-8-sig")) if r.get("version") != "v33"]
log = io.open("results/hw_measure_v33.log", encoding="utf-8", errors="replace").read()
cyc = [int(x) for x in re.findall(r"\[5\] done, cycles=(\d+)", log)]
perf = re.findall(r"\[perf\] TTFT=([\d.]+)ms TPOT=([\d.]+)ms decode=([\d.]+) tok/s e2e=([\d.]+) tok/s \(48 tok, ([\d.]+)ms\)", log)
assert len(cyc) == 20 and len(perf) == 20, (len(cyc), len(perf))

src = list(csv.DictReader(io.open("results/hw_measure_v33.csv", encoding="utf-8-sig")))
assert len(src) == 20
name = {"P1_a": "a", "P2_ab": "ab", "P3_abc": "abc", "P4_abcd": "abcd", "P5_romeo": "ROMEO:",
        "P6_zzz": "zzzzzzzz", "P7_itwas": "It was the best of times, it was",
        "P8_the10": "the x10", "P9_the20": "the x20", "P10_the32": "the x32"}
new = []
for i, (r, c, p) in enumerate(zip(src, cyc, perf)):
    assert abs(float(p[0]) - float(r["ttft_ms"])) < 0.002
    new.append({"exp": "E1", "version": "v33", "prompt": name[r["prompt"]], "np": int(r["np"]), "n_gen": 48,
                "cycles_prefill": int(round(float(r["ttft_ms"]) * 54545.45)),
                "cycles_avg_token": int(round(float(r["tpot_ms"]) * 54545.45)),
                "ttft_ms": r["ttft_ms"], "tpot_ms": r["tpot_ms"], "tok_s": p[3],
                "notes": "COM11 安静固件(TESS_TOK_LOG=0)；[perf] TTFT/TPOT，e2e=%s tok/s (48 tok, %s ms)；[5]cycles=%d" % (p[3], p[4], c)})
itw = [r for r in new if r["prompt"] == "It was the best of times, it was"][0]
new.append({"exp": "E0", "version": "v33", "prompt": "It was the best of times, it was", "np": 12, "n_gen": 48,
            "cycles_prefill": itw["cycles_prefill"], "cycles_avg_token": itw["cycles_avg_token"],
            "ttft_ms": itw["ttft_ms"], "tpot_ms": itw["tpot_ms"], "tok_s": itw["tok_s"],
            "notes": "v33 生产（L4F104 权重同 v30；RTL 同 v32：P1 softmax_row 流水 + P2 FIFO 反压/计数；**P3 提频：FCLK0 请求 55 → PS7 反算 54.545456 MHz**）：拍数同 v32（prefill(12) 158,568；decode 均值 58,506 拍/词）；墙钟 = 拍数 / 54.545 MHz（较 v32 ×0.9166）；精度同 v30（old 2.64957 / new 2.52177）"})

rows.extend(new)
with io.open(P, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("hw_measure.csv: v33 rows +%d (total %d)" % (len(new), len(rows)))
