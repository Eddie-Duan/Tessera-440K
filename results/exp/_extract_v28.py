# -*- coding: utf-8 -*-
"""提取 v28 构建数字 → results/exp/_v28_facts.json（供 _patch_v28_docs.py 用）"""
import hashlib
import io
import json
import os
import re
import shutil
import time

ROOT = r"C:/Users/DUANboyang/Desktop/HNLPU/Tessera-440K"
os.chdir(ROOT)
os.makedirs("results/bit_v28", exist_ok=True)
os.makedirs("results/exp/int8_v28_synth", exist_ok=True)

bit_src = "prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper.bit"
xsa_src = "prj/tessera_ps/tessera_ps.xsa"
shutil.copyfile(bit_src, "results/bit_v28/tessera_ps_v28.bit")
shutil.copyfile(xsa_src, "results/bit_v28/tessera_ps_v28.xsa")
shutil.copyfile(bit_src, "prj/tessera_ps/tessera_ps_v28.bit")
shutil.copyfile(xsa_src, "prj/tessera_ps/tessera_ps_v28.xsa")
for s, d in [
    ("results/synth_ps/timing_impl.rpt", "results/exp/int8_v28_synth/timing_impl.rpt"),
    ("results/synth_ps/timing_synth.rpt", "results/exp/int8_v28_synth/timing_synth.rpt"),
    ("results/synth_ps/utilization_impl.rpt", "results/exp/int8_v28_synth/utilization_impl.rpt"),
    ("results/synth_ps/utilization.rpt", "results/exp/int8_v28_synth/utilization_synth.rpt"),
]:
    shutil.copyfile(s, d)


def timing(path):
    lines = io.open(path, encoding="utf-8", errors="ignore").read().splitlines()
    for i, l in enumerate(lines):
        if l.strip().startswith("WNS(ns)") and "Total Endpoints" in l:
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or not re.search(r"\d", lines[j])):
                j += 1
            f = lines[j].replace("|", " ").split()
            return float(f[0]), float(f[4])
    raise SystemExit("timing not found: " + path)


def util(path):
    txt = io.open(path, encoding="utf-8", errors="ignore").read()
    out = {}

    def g(pat):
        m = re.search(pat, txt)
        return m.group(1).strip() if m else None

    out["LUT"] = g(r"\|\s*Slice LUTs\s*\|\s*(\d+)")
    out["LUTL"] = g(r"\|\s*LUT as Logic\s*\|\s*(\d+)")
    out["LUTM"] = g(r"\|\s*LUT as Memory\s*\|\s*(\d+)")
    out["F7"] = g(r"\|\s*F7 Muxes\s*\|\s*(\d+)")
    out["FF"] = g(r"\|\s*Slice Registers\s*\|\s*(\d+)")
    out["BRAM"] = g(r"\|\s*Block RAM Tile\s*\|\s*([\d.]+)")
    out["R36"] = g(r"\|\s*RAMB36/FIFO\*\s*\|\s*(\d+)")
    out["R18"] = g(r"\|\s*RAMB18\s*\|\s*(\d+)")
    out["DSP"] = g(r"\|\s*DSPs\s*\|\s*(\d+)")
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


log = io.open("results/bd_vivado_v28.log", encoding="utf-8", errors="ignore").read()
m = re.search(r"post-synth WNS = ([-\d.]+) ns", log)
syn_wns = float(m.group(1)) if m else timing("results/synth_ps/timing_synth.rpt")[0]
wns, whs = timing("results/synth_ps/timing_impl.rpt")
u = util("results/synth_ps/utilization_impl.rpt")
bit = "results/bit_v28/tessera_ps_v28.bit"
xsa = "results/bit_v28/tessera_ps_v28.xsa"
tend = time.strftime("%H:%M", time.localtime(os.path.getmtime(bit)))
F = {
    "build_start": "12:43:35",
    "build_end": tend,
    "impl_min": "7.4",
    "wns_synth": f"{syn_wns:.3f}",
    "wns_impl": f"{wns:.3f}",
    "whs_impl": f"{whs:.3f}",
    "lut_total": u["LUT"],
    "lut_logic": u["LUTL"],
    "lut_mem": u["LUTM"],
    "f7": u["F7"],
    "ff": u["FF"],
    "bram": u["BRAM"],
    "ramb36": u["R36"],
    "ramb18": u["R18"],
    "dsp": u["DSP"],
    "bit_bytes": str(os.path.getsize(bit)),
    "bit_sha": sha(bit),
    "xsa_bytes": str(os.path.getsize(xsa)),
    "xsa_sha": sha(xsa),
}
io.open("results/exp/_v28_facts.json", "w", encoding="utf-8", newline="\n").write(
    json.dumps(F, ensure_ascii=False, indent=1)
)
print(json.dumps(F, ensure_ascii=False, indent=1))
