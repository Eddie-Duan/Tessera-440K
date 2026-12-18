# -*- coding: utf-8 -*-
"""v30：用 golden_v30_board.json 填 tb_sample / tb_axil 的 golden 常量（GOLD_READY=1）。

前置：已跑 _mk_v30_scripts.py（生成 golden_v30_board.json）。
用法：python results/exp/_fill_v30_tb_golden.py
"""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
G = json.loads((REPO / "results" / "vectors" / "golden_v30_board.json").read_text(encoding="utf-8"))
zz = G["zzzzzzzz"]["tokens"][:8]
fst = G["First:\n\n"]["tokens"][:2]
rom = G["ROMEO:"]["tokens"][:2]
print("[v30-tb] zzz first8 =", zz, "| First[0..1] =", fst, "| ROMEO[0..1] =", rom)

# ---- tb_sample.sv
p = REPO / "tb" / "tb_sample.sv"
s = p.read_text(encoding="utf-8")
old = (
    "`else\n"
    "  // TODO(L4F104): 真实权重导出后替换为 golden_board_prompts.json['zzzzzzzz'] 前 8 个 token，\n"
    "  //               并把 GOLD_READY 置 1。\n"
    "  localparam bit        GOLD_READY = 1'b0;\n"
    "  localparam logic [8:0] GOLD_G0 = 9'd0, GOLD_G1 = 9'd0, GOLD_G2 = 9'd0, GOLD_G3 = 9'd0;\n"
    "  localparam logic [8:0] GOLD_G4 = 9'd0, GOLD_G5 = 9'd0, GOLD_G6 = 9'd0, GOLD_G7 = 9'd0;\n"
    "`endif\n"
)
new = (
    "`else\n"
    "  // L4F104 真实权重（v30）：golden 来自 results/vectors/golden_v30_board.json['zzzzzzzz'] 前 8 token\n"
    "  localparam bit        GOLD_READY = 1'b1;\n"
    f"  localparam logic [8:0] GOLD_G0 = 9'd{zz[0]}, GOLD_G1 = 9'd{zz[1]}, GOLD_G2 = 9'd{zz[2]}, GOLD_G3 = 9'd{zz[3]};\n"
    f"  localparam logic [8:0] GOLD_G4 = 9'd{zz[4]}, GOLD_G5 = 9'd{zz[5]}, GOLD_G6 = 9'd{zz[6]}, GOLD_G7 = 9'd{zz[7]};\n"
    "`endif\n"
)
assert old in s, "tb_sample golden block not found"
p.write_text(s.replace(old, new), encoding="utf-8")
print("[v30-tb] tb_sample.sv filled")

# ---- tb_axil.sv
p = REPO / "tb" / "tb_axil.sv"
s = p.read_text(encoding="utf-8")
old = (
    "`else\n"
    "  // TODO(L4F104): 真实权重导出后填入 golden_board_prompts.json 的 First[0..1]/ROMEO[0..1]，GOLD_READY=1\n"
    "  localparam bit         GOLD_READY  = 1'b0;\n"
    "  localparam logic [8:0] GOLD_FIRST0 = 9'd0;\n"
    "  localparam logic [8:0] GOLD_FIRST1 = 9'd0;\n"
    "  localparam logic [8:0] GOLD_ROMEO0 = 9'd0;\n"
    "  localparam logic [8:0] GOLD_ROMEO1 = 9'd0;\n"
    "`endif\n"
)
new = (
    "`else\n"
    "  // L4F104 真实权重（v30）：golden 来自 results/vectors/golden_v30_board.json（2026-12-18 导出）\n"
    "  localparam bit         GOLD_READY  = 1'b1;\n"
    f"  localparam logic [8:0] GOLD_FIRST0 = 9'd{fst[0]};\n"
    f"  localparam logic [8:0] GOLD_FIRST1 = 9'd{fst[1]};\n"
    f"  localparam logic [8:0] GOLD_ROMEO0 = 9'd{rom[0]};\n"
    f"  localparam logic [8:0] GOLD_ROMEO1 = 9'd{rom[1]};\n"
    "`endif\n"
)
assert old in s, "tb_axil golden block not found"
p.write_text(s.replace(old, new), encoding="utf-8")
print("[v30-tb] tb_axil.sv filled")
