# -*- coding: utf-8 -*-
"""v27 部署：按 golden_v27_board.json 更新 tb 里的硬编码 golden 常量。

  tb/tb_sample.sv  : greedy == golden zzzzzzzz[0..7]（8 个整数）
  tb/tb_axil.sv    : GOLD_FIRST0/1、GOLD_ROMEO0/1（First:/ROMEO: 的 tokens[0..1]）
并在注释里标注来源（golden_v27_board.json）。
"""
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
g = json.load(open(REPO / "results" / "vectors" / "golden_v27_board.json", encoding="utf-8"))

# ---- tb_sample.sv
p = REPO / "tb" / "tb_sample.sv"
s = p.read_text(encoding="utf-8")
zz = g["zzzzzzzz"]["tokens"][:8]
old_chain = re.search(r"greedy\[0\] == \d+ && greedy\[1\] == \d+ && greedy\[2\] == \d+ && greedy\[3\] == \d+ &&\n"
                      r"\s*greedy\[4\] == \d+ && greedy\[5\] == \d+ && greedy\[6\] == \d+ && greedy\[7\] == \d+;", s)
assert old_chain, "tb_sample greedy chain not found"
new_chain = (f"greedy[0] == {zz[0]} && greedy[1] == {zz[1]} && greedy[2] == {zz[2]} && greedy[3] == {zz[3]} &&\n"
             f"        greedy[4] == {zz[4]} && greedy[5] == {zz[5]} && greedy[6] == {zz[6]} && greedy[7] == {zz[7]};")
s = s.replace(old_chain.group(0), new_chain, 1)
s = re.sub(r"(//\s*v27 .*?golden )\[[0-9, ]+\]；\n(\s*//\s*重训新权重后再同步本常量。)",
           lambda m: f"{m.group(1)}{zz}；\n{m.group(2)}", s)
p.write_text(s, encoding="utf-8")
print("[tb_sample] greedy golden ->", zz)

# ---- tb_axil.sv
p = REPO / "tb" / "tb_axil.sv"
s = p.read_text(encoding="utf-8")
f0, f1 = g["First:\n\n"]["tokens"][:2]
r0, r1 = g["ROMEO:"]["tokens"][:2]
s = re.sub(r"localparam logic \[8:0\] GOLD_FIRST0 = 9'd\d+;", f"localparam logic [8:0] GOLD_FIRST0 = 9'd{f0};", s)
s = re.sub(r"localparam logic \[8:0\] GOLD_FIRST1 = 9'd\d+;", f"localparam logic [8:0] GOLD_FIRST1 = 9'd{f1};", s)
s = re.sub(r"localparam logic \[8:0\] GOLD_ROMEO0 = 9'd\d+;", f"localparam logic [8:0] GOLD_ROMEO0 = 9'd{r0};", s)
s = re.sub(r"localparam logic \[8:0\] GOLD_ROMEO1 = 9'd\d+;", f"localparam logic [8:0] GOLD_ROMEO1 = 9'd{r1};", s)
s = s.replace("First:\\n\\n tokens[0..1]=[39,117]、", f"First:\\n\\n tokens[0..1]=[{f0},{f1}]、")
s = s.replace("ROMEO: tokens[0..1]=[2,39]。", f"ROMEO: tokens[0..1]=[{r0},{r1}]。")
p.write_text(s, encoding="utf-8")
print(f"[tb_axil] First[0..1]=[{f0},{f1}] ROMEO[0..1]=[{r0},{r1}]")
