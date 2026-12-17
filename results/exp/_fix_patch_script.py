# -*- coding: utf-8 -*-
"""把 _patch_v28_docs.py 里 f-string 段的字面花括号转义（避免 f-string 解析错误）"""
from pathlib import Path

p = Path(__file__).resolve().parent / "_patch_v28_docs.py"
s = p.read_text(encoding="utf-8")


def esc(src, start_marker, end_marker):
    i = src.index(start_marker)
    j = src.index(end_marker, i)
    block = src[i:j]
    n0 = block.count("{{") + block.count("}}")
    for a, b in [
        ("{pair[1:0], off[13:0]}", "{{pair[1:0], off[13:0]}}"),
        ("{wm[2p+1][off], wm[2p][off]}", "{{wm[2p+1][off], wm[2p][off]}}"),
        ("{w0..w5,gram,detok}", "{{w0..w5,gram,detok}}"),
        ("{3'b0,gch,11'd0}", "{{3'b0,gch,11'd0}}"),
        ("{waddr[15:0], wdata[15:0]}", "{{waddr[15:0], wdata[15:0]}}"),
    ]:
        block = block.replace(a, b)
    return src[:i] + block + src[j:]


s = esc(s, 'sec23 = f"""', r's = s.rstrip("\n") + "\n" + sec23')
s = esc(s, 'd30 = f"""', 'p30 = T / "docs/30_build.md"')
s = esc(s, 'new0 = f"""', 's = s[:i0] + new0 + s[i1:]')
p.write_text(s, encoding="utf-8")
print("escaped ok")
