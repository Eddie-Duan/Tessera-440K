# -*- coding: utf-8 -*-
"""v34：把 golden_v34_board.json 的 First/ROMEO 首 token 填进 tb_axil.sv 的 L4F104 `else 分支（幂等）。"""
import json

R = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"
G = json.load(open(R + r"\results\vectors\golden_v34_board.json", encoding="utf-8"))
f = G["First:\n\n"]["tokens"][:2]
r = G["ROMEO:"]["tokens"][:2]
print("First[0:2]:", f, "ROMEO[0:2]:", r)

p = R + r"\tb\tb_axil.sv"
t = open(p, encoding="utf-8").read()
i = t.find("`else\n  // L4F104 ")
assert i >= 0, "tb_axil else block not found"
j = t.find("`endif", i)
assert j >= 0
new = (
    "`else\n"
    "  // L4F104 默认权重（v34：q15 尾数 + 长标定）：golden 来自 results/vectors/golden_v34_board.json\n"
    "  localparam bit         GOLD_READY  = 1'b1;\n"
    f"  localparam logic [8:0] GOLD_FIRST0 = 9'd{f[0]};\n"
    f"  localparam logic [8:0] GOLD_FIRST1 = 9'd{f[1]};\n"
    f"  localparam logic [8:0] GOLD_ROMEO0 = 9'd{r[0]};\n"
    f"  localparam logic [8:0] GOLD_ROMEO1 = 9'd{r[1]};\n"
)
t = t[:i] + new + t[j:]
open(p, "w", encoding="utf-8", newline="\n").write(t)
print("tb_axil filled")
