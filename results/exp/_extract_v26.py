# -*- coding: utf-8 -*-
"""从 results/synth_ps 报告 + results/bit_v26 提取 v26 构建数字 → results/exp/_v26_build.json"""
import io, json, os, re, hashlib, glob

ROOT = r"C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
os.chdir(ROOT)


def timing(path):
    lines = io.open(path, encoding="utf-8", errors="ignore").read().splitlines()
    for i, l in enumerate(lines):
        if l.strip().startswith("WNS(ns)") and "Total Endpoints" in l:
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or not re.search(r"\d", lines[j])):
                j += 1
            f = lines[j].replace("|", " ").split()
            return float(f[0]), float(f[4])  # WNS, WHS
    raise SystemExit("timing not found: " + path)


def util(path):
    txt = io.open(path, encoding="utf-8", errors="ignore").read()
    out = {}

    def g(pat):
        m = re.search(pat, txt)
        return m.group(1).strip() if m else None

    out["LUT"] = g(r"\|\s*Slice LUTs\s*\|\s*(\d+)")
    out["LUTP"] = g(r"\|\s*Slice LUTs\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*([\d.]+)")
    out["LUTL"] = g(r"\|\s*LUT as Logic\s*\|\s*(\d+)")
    out["LUTM"] = g(r"\|\s*LUT as Memory\s*\|\s*(\d+)")
    out["F7"] = g(r"\|\s*F7 Muxes\s*\|\s*(\d+)")
    out["FF"] = g(r"\|\s*Slice Registers\s*\|\s*(\d+)")
    out["BRAM"] = g(r"\|\s*Block RAM Tile\s*\|\s*([\d.]+)")
    out["BRAMP"] = g(r"\|\s*Block RAM Tile\s*\|\s*[\d.]+\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*([\d.]+)")
    out["R36"] = g(r"\|\s*RAMB36/FIFO\*\s*\|\s*(\d+)")
    out["R18"] = g(r"\|\s*RAMB18\s*\|\s*(\d+)")
    out["DSP"] = g(r"\|\s*DSPs\s*\|\s*(\d+)")
    return out


syn_wns, _ = timing("results/synth_ps/timing_synth.rpt")
wns, whs = timing("results/synth_ps/timing_impl.rpt")
u = util("results/synth_ps/utilization_impl.rpt")
bit = "results/bit_v26/tessera_ps_v26.bit"
xsa = "results/bit_v26/tessera_ps_v26.xsa"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


import time

tend = time.strftime("%H:%M", time.localtime(os.path.getmtime(bit)))
B = {
    "TEND": tend,
    "SYN": f"{syn_wns:.3f}",
    "WNS": f"{wns:.3f}",
    "WHS": f"{whs:.3f}",
    "LUT": u["LUT"],
    "LUTP": u["LUTP"],
    "LUTL": u["LUTL"],
    "LUTM": u["LUTM"],
    "F7": u["F7"],
    "FF": u["FF"],
    "BRAM": u["BRAM"],
    "BRAMP": u["BRAMP"],
    "R36": u["R36"],
    "R18": u["R18"],
    "DSP": u["DSP"],
    "BITSZ": str(os.path.getsize(bit)),
    "BITSHA": sha(bit),
    "BITSHA8": sha(bit)[:8],
    "XSASZ": str(os.path.getsize(xsa)),
    "XSASHA": sha(xsa),
}
io.open("results/exp/_v26_build.json", "w", encoding="utf-8", newline="\n").write(
    json.dumps(B, ensure_ascii=False, indent=1)
)
print(json.dumps(B, ensure_ascii=False, indent=1))
