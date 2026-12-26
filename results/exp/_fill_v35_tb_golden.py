# -*- coding: utf-8 -*-
"""v35（EMA 0.997 影子权重 + q15 + 长标定）导出后，把 golden 填进 tb 的 L4F104 默认块。

输入：results/vectors/golden_v35_board.json（_mk_v35_scripts.py --golden-only 生成）
改动：tb/tb_sample.sv  `else 分支（GOLD_G0..G7）
      tb/tb_axil.sv   `else 分支（GOLD_FIRST0/1、GOLD_ROMEO0/1）
用法：python -X utf8 results/exp/_fill_v35_tb_golden.py
"""
import json
import re

REPO = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"
G = json.load(open(REPO + r"\results\vectors\golden_v35_board.json", encoding="utf-8"))
zz = G["zzzzzzzz"]["tokens"][:8]
f = G["First:\n\n"]["tokens"][:2]
r = G["ROMEO:"]["tokens"][:2]
print("zzz first8:", zz)
print("First[0:2]:", f, "ROMEO[0:2]:", r)

# ---- tb_sample.sv（else 分支 = L4F104 默认） ----
p = REPO + r"\tb\tb_sample.sv"
t = open(p, encoding="utf-8").read()
m = re.search(r"`else\n(?:  )?// L4F104 ", t)
assert m is not None, "tb_sample else block not found"
i = m.start()
j = t.find("`endif", i)
assert j >= 0
new = ("`else\n"
       "// L4F104 默认权重（v35：q15 尾数 + 长标定 + EMA 0.997 影子权重）：\n"
       "//   golden 来自 results/vectors/golden_v35_board.json['zzzzzzzz'] 前 8 token\n"
       "localparam bit        GOLD_READY = 1'b1;\n"
       "localparam logic [8:0] GOLD_G0 = 9'd%d, GOLD_G1 = 9'd%d, GOLD_G2 = 9'd%d, GOLD_G3 = 9'd%d;\n"
       "localparam logic [8:0] GOLD_G4 = 9'd%d, GOLD_G5 = 9'd%d, GOLD_G6 = 9'd%d, GOLD_G7 = 9'd%d;\n"
       % (zz[0], zz[1], zz[2], zz[3], zz[4], zz[5], zz[6], zz[7]))
t = t[:i] + new + t[j:]
open(p, "w", encoding="utf-8", newline="\n").write(t)
print("tb_sample.sv else block filled")

# ---- tb_axil.sv（else 分支 = L4F104 默认） ----
p = REPO + r"\tb\tb_axil.sv"
t = open(p, encoding="utf-8").read()
m = re.search(r"`else\n(?:  )?// L4F104 ", t)
assert m is not None, "tb_axil else block not found"
i = m.start()
j = t.find("`endif", i)
assert j >= 0
new = ("`else\n"
       "  // L4F104 默认权重（v35：q15 尾数 + 长标定 + EMA 0.997 影子权重）：golden 来自 results/vectors/golden_v35_board.json\n"
       "  localparam bit         GOLD_READY  = 1'b1;\n"
       "  localparam logic [8:0] GOLD_FIRST0 = 9'd%d;\n"
       "  localparam logic [8:0] GOLD_FIRST1 = 9'd%d;\n"
       "  localparam logic [8:0] GOLD_ROMEO0 = 9'd%d;\n"
       "  localparam logic [8:0] GOLD_ROMEO1 = 9'd%d;\n"
       % (f[0], f[1], r[0], r[1]))
t = t[:i] + new + t[j:]
open(p, "w", encoding="utf-8", newline="\n").write(t)
print("tb_axil.sv else block filled")
