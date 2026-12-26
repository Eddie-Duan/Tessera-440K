# -*- coding: utf-8 -*-
"""从 _mk_v34_scripts.py 生成 _mk_v35_scripts.py（v35 部署脚本生成器）。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
p = ROOT / "results" / "exp" / "_mk_v34_scripts.py"
s = p.read_text(encoding="utf-8")

# 名字替换：v34->v35，v33->v34（模板引用改指 v34 文件）
s = s.replace("v34", "v35").replace("V34", "V35").replace("v33", "v34").replace("V33", "V34")
# sub() 里把模板内容 v34 -> v35（原为 v33->v34）
s = s.replace('b = b.replace(b"v33", b"v34").replace(b"V33", b"V34")',
              'b = b.replace(b"v34", b"v35").replace(b"V34", b"V35")')
s = s.replace('assert b"v33" not in b.lower(), f"{Path(dst).name} 里还有 v33"',
              'assert b"v34" not in b.lower(), f"{Path(dst).name} 里还有 v34"')
# xsa 路径：v35 隔离工程
s = s.replace('xsa = REPO / "prj" / "tessera_ps" / "tessera_ps.xsa"',
              'xsa = REPO / "prj" / "tessera_ps_v35" / "tessera_ps_v35.xsa"')
# E0 文案
s = s.replace("v35 生产（L4F104 新权重：q15 重量化尾数 + 长标定（自然文本 128-token 窗）；RTL/时钟同 v34（54.545 MHz））",
              "v35 生产（L4F104 新权重：q15 重量化尾数 + 长标定 + EMA 0.997 影子权重；RTL/时钟同 v34（54.545 MHz））")
s = s.replace("（见 docs/90 §35）", "（见 docs/90 §36）")
out = ROOT / "results" / "exp" / "_mk_v35_scripts.py"
out.write_text(s, encoding="utf-8")
print("written", out)
