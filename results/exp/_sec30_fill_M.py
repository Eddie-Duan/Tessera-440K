# -*- coding: utf-8 -*-
"""12/19 v31：从构建/上板日志自动填 _patch_sec30.M 的占位字段，写 results/exp/_sec30_M.py。

用法：python -X utf8 results\\exp\\_sec30_fill_M.py
- 构建字段（SYNTH_WNS/WNS/WHS/LUT/...）随时可填；
- 上板字段（BOARD_RANGE/HW_*/TTFT/... ）需要 hw_v31_all.log、results/exp/hw_v31_verify.log、
  results/hw_measure_v31.{csv,log} 与已并入的 hw_measure.csv 存在；缺则报 MISSING 并保持 TBD。
"""
import io, os, re, sys, hashlib, csv
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def rp(p): return os.path.join(ROOT, p)
def rd(p): return io.open(rp(p), encoding="utf-8", errors="replace").read()
def ex(p): return os.path.exists(rp(p))

M = {}
missing = []
def put(k, v):
    if v is None or v == "":
        missing.append(k)
    else:
        M[k] = v

# ---------- 构建：时序 / 资源 ----------
log = rd("results/bd_vivado_v31.log")
m = re.search(r"=== post-synth WNS = ([\-\d.]+) ns ===", log)
put("SYNTH_WNS", ("+%.3f" % float(m.group(1))) if m else None)
m = re.search(r"=== post-impl WNS = ([\-\d.]+) ns ===", log)
put("WNS", ("+%.3f" % float(m.group(1))) if m else None)
_ws = re.findall(r"WNS=[\-\d.]+\s*\|\s*TNS=[\-\d.]+\s*\|\s*WHS=([\-\d.]+)\s*\|\s*THS=[\-\d.]+", log)
put("WHS", ("+%.3f" % float(_ws[-1])) if _ws else None)

rpt = rd("prj/tessera_ps/tessera_ps.runs/impl_1/system_wrapper_utilization_placed.rpt")
def util(label):
    for ln in rpt.split("\n"):
        if label in ln and ln.count("|") >= 5:
            f = [x.strip() for x in ln.split("|")]
            try:
                float(f[2]); float(f[5])
                return f[2], f[5]
            except Exception:
                continue
    return None
u = util("Slice LUTs")
put("LUT", u[0] if u else None); put("LUT_PCT", (u[1] + "%") if u else None)
u = util("Slice Registers")
put("FF", u[0] if u else None); put("FF_PCT", (u[1] + "%") if u else None)
u = util("Block RAM Tile")
put("BRAM", u[0] if u else None)
u = util("DSPs")
put("DSP", u[0] if u else None); put("DSP_PCT", (u[1] + "%") if u else None)

# ---------- 产物 ----------
bit = rp("results/bit_v31/tessera_ps_v31.bit")
xsa = rp("results/bit_v31/tessera_ps_v31.xsa")
if os.path.exists(bit):
    b = io.open(bit, "rb").read()
    put("BIT_SIZE", str(len(b)))
    put("BIT_SHA", hashlib.sha256(b).hexdigest().upper())
else:
    put("BIT_SIZE", None); put("BIT_SHA", None)
put("XSA_SIZE", str(os.path.getsize(xsa)) if os.path.exists(xsa) else None)

# ---------- 构建时间范围 ----------
if ex("results/bd_vivado_v31.jou") and ex("results/bd_vivado_v31.log"):
    t0 = datetime.fromtimestamp(os.path.getctime(rp("results/bd_vivado_v31.jou")))
    t1 = datetime.fromtimestamp(os.path.getmtime(rp("results/bd_vivado_v31.log")))
    put("BUILD_RANGE", "%s–%s" % (t0.strftime("%H:%M"), t1.strftime("%H:%M")))
    put("BUILD_MIN", str(int(round((t1 - t0).total_seconds() / 60))))
else:
    put("BUILD_RANGE", None); put("BUILD_MIN", None)

# ---------- 上板：需日志 ----------
alllog = "results/hw_v31_all.log"
vlog = "results/exp/hw_v31_verify.log"
if ex(alllog) and ex(vlog):
    t = rd(alllog)
    cyc = dict(re.findall(r"CYCLES greedy_(\w+) ctrl=1 = (\d+)", t))
    def c(name):
        return "{:,}".format(int(cyc[name])) if name in cyc else None
    put("HW_ITWAS", c("ItWas")); put("HW_TESS", c("tessera"))
    put("HW_FIRST", c("FirstNL")); put("HW_ROMEO", c("ROMEO")); put("HW_ZZZ", c("zzzzzzzz"))
    vtxt = rd(vlog)
    ok = ("5/5 -> ALL 48/48" in vtxt) and ("T1 == tb RUN1: True" in vtxt) and ("T2 == tb RUN3: True" in vtxt)
    if not ok:
        missing.append("VERIFY_NOT_OK")
    # 时间范围：烧写日志创建 → verify 日志最后写
    p0 = "results/exp/_prog_v31.log"
    if ex(p0):
        a = datetime.fromtimestamp(os.path.getctime(rp(p0)))
        b = datetime.fromtimestamp(os.path.getmtime(rp(vlog)))
        put("BOARD_RANGE", "%s–%s" % (a.strftime("%H:%M"), b.strftime("%H:%M")))
    else:
        put("BOARD_RANGE", None)
else:
    for k in ["HW_ITWAS", "HW_TESS", "HW_FIRST", "HW_ROMEO", "HW_ZZZ", "BOARD_RANGE"]:
        put(k, None)

# ---------- E1/E2：hw_measure_v31.csv + log + 合并后 hw_measure.csv ----------
if ex("results/hw_measure_v31.csv") and ex("results/hw_measure_v31.log") and ex("results/hw_measure.csv"):
    src = list(csv.DictReader(io.open(rp("results/hw_measure_v31.csv"), encoding="utf-8-sig")))
    tt = [float(r["ttft_ms"]) for r in src]; tp = [float(r["tpot_ms"]) for r in src]
    tt_lo, tt_hi = min(tt), max(tt); tp_lo, tp_hi = min(tp), max(tp)
    put("TTFT", "%.3f–%.3f ms（NP 1→32）" % (tt_lo, tt_hi))
    put("TTFT_SHORT", "%.3f–%.3f ms" % (tt_lo, tt_hi))
    put("TPOT", "%.3f–%.3f ms/tok" % (tp_lo, tp_hi))
    put("TPOT_SHORT", "%.3f–%.3f ms/tok" % (tp_lo, tp_hi))
    # E2E: [perf] 顺序 = 10 prompt × 2 rep；ItWas = P7_itwas = 第 7 个 → index 12
    perf = re.findall(r"\[perf\] TTFT=([\d.]+)ms TPOT=([\d.]+)ms decode=([\d.]+) tok/s e2e=([\d.]+) tok/s \(48 tok, ([\d.]+)ms\)", rd("results/hw_measure_v31.log"))
    if len(perf) == 20:
        p = perf[12]
        put("E2E", "%s ms / %s tok/s（ItWas，NP=12）" % (p[4], p[3]))
    else:
        put("E2E", None)
    # 合并后总行数
    rows = list(csv.DictReader(io.open(rp("results/hw_measure.csv"), encoding="utf-8-sig")))
    put("CSV_TOTAL", str(len(rows)))
    # CMP：v30 vs v31 E1 行
    def rng(ver):
        rr = [r for r in rows if r.get("version") == ver and r.get("exp") == "E1"]
        if not rr:
            return None
        a = [float(r["ttft_ms"]) for r in rr]; b = [float(r["tpot_ms"]) for r in rr]
        itw = [r for r in rr if r.get("prompt") == "It was the best of times, it was"]
        e2e = None
        if itw:
            mm = re.search(r"e2e=([\d.]+) tok/s \(48 tok, ([\d.]+) ms\)", itw[0].get("notes", ""))
            if mm:
                e2e = (mm.group(2), mm.group(1))
        return (min(a), max(a), min(b), max(b), e2e)
    a, b = rng("v30"), rng("v31")
    if a and b and a[4] and b[4]:
        put("CMP", "TTFT %.3f–%.3f→%.3f–%.3f ms；TPOT %.3f–%.3f→%.3f–%.3f ms；e2e(ItWas,48) %s→%s ms（%s→%s tok/s）" % (
            a[0], a[1], b[0], b[1], a[2], a[3], b[2], b[3], a[4][0], b[4][0], a[4][1], b[4][1]))
    else:
        put("CMP", None)
else:
    for k in ["TTFT", "TPOT", "E2E", "TTFT_SHORT", "TPOT_SHORT", "CSV_TOTAL", "CMP"]:
        put(k, None)

# ---------- 写 _sec30_M.py ----------
M["BOARD_RANGE_SHORT"] = M.get("BOARD_RANGE", "")
out = ["# -*- coding: utf-8 -*-", "# 自动生成：results/exp/_sec30_fill_M.py（12/19 v31）", "M = {"]
for k in sorted(M):
    out.append("    %r: %r," % (k, M[k]))
out.append("}")
io.open(rp("results/exp/_sec30_M.py"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print("filled:", len(M), "-> results/exp/_sec30_M.py")
print("MISSING:", ", ".join(sorted(set(missing))) if missing else "(none)")
for k in sorted(M):
    print("  %-16s = %s" % (k, M[k]))
