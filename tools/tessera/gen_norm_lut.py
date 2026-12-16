# -*- coding: utf-8 -*-
"""gen_norm_lut.py — 生成 rtl/norm_lut.svh（精确 RMSNorm 的 rsqrt 查找表，v27）。

LUT 与 tools/tessera/norm_exact.py 的 LUT0/LUT1 同源：
    LUT0[i] = round(2^26.5 / sqrt((2*(i+128)+1)*128))     (u 偶)
    LUT1[i] = round(2^26   / sqrt((2*(i+128)+1)*128))     (u 奇)
RTL 的 f_rsqrt_lut(par, idx) 按 {par, idx[6:0]} 取 21-bit 常数；
f_rms_T(ss) 组合它得到 T ≈ 2^17·√128/√ss（见 tess_pkg.svh / norm_rms.sv）。

用法：python tools/tessera/gen_norm_lut.py [--check]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import norm_exact as NX

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = REPO / "rtl" / "norm_lut.svh"


def gen() -> str:
    lines = []
    lines.append("// norm_lut.svh — 自动生成（tools/tessera/gen_norm_lut.py），勿手改。")
    lines.append("// 精确 RMSNorm（v27）的 rsqrt 表：m_c=(2·(idx+128)+1)·128，")
    lines.append("//   par=0: round(2^26.5/√m_c)   par=1: round(2^26/√m_c)")
    lines.append("`ifndef NORM_LUT_SVH")
    lines.append("`define NORM_LUT_SVH")
    lines.append("")
    lines.append("function automatic logic [20:0] f_rsqrt_lut(input logic par, input logic [6:0] idx);")
    lines.append("  logic [20:0] v;")
    lines.append("  if (par) begin")
    lines.append("    case (idx)")
    for i in range(128):
        lines.append(f"      7'd{i}: v = 21'd{int(NX.LUT1[i])};")
    lines.append("      default: v = 21'd0;")
    lines.append("    endcase")
    lines.append("  end else begin")
    lines.append("    case (idx)")
    for i in range(128):
        lines.append(f"      7'd{i}: v = 21'd{int(NX.LUT0[i])};")
    lines.append("      default: v = 21'd0;")
    lines.append("    endcase")
    lines.append("  end")
    lines.append("  return v;")
    lines.append("endfunction")
    lines.append("`endif")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只校验现有文件是否最新")
    a = ap.parse_args(argv)
    text = gen()
    if a.check:
        cur = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        ok = cur == text
        print(f"[gen_norm_lut] {'OK' if ok else 'STALE'} {OUT}")
        return 0 if ok else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"[gen_norm_lut] wrote {OUT} ({len(text)} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
