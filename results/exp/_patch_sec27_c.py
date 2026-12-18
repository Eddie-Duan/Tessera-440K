# -*- coding: utf-8 -*-
"""docs/90 §27 补记：calib_long 的标定序列来源修正（12/18 12:20）。幂等。"""
import io
import pathlib

p = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\docs\90_experiment_report.md")
s = io.open(p, encoding="utf-8").read()
hdr = "#### (d) 训练消融（15k，`eval_bpe_i8` 口径，hard=True 整数语义）\n"
note = (
    "> **⚠ 标定序列来源（12/18 12:20 补记，重要）**：本轮 `calib_long` / `calib_long_closure` / v29 的"
    "“128-token 标定”序列取自 `TD.load_tokens()[100000:100128]` —— 该调用在未 `EX.install` 时读的是 "
    "`data/corpus_en.txt` **字节流**（21,501,242 B），因此这 128 个 id 实为 ASCII 字节值 "
    "`[32,119,97,…]`（按 BPE 解码为乱码 `b'B wan  Breenaned ed the B…'`），**并非自然文本 token 窗口**。"
    "本轮实测结论应表述为“标定序列 5 token `tessera!` → 128 个分散 id（乱码）”：收益为真（CI 不重叠），"
    "机制推测是 128 个分散 token 的激活范围更宽 → per-row rowmax/gain 更合理 → 饱和下降；"
    "自然 128-token 窗口（`train_tokens[100000:100128]`）对照见 27.4e（`_run_calib_nat.py`）。\n\n"
)
if "标定序列来源（12/18 12:20 补记" not in s:
    assert hdr in s, "§27.4d header not found"
    s = s.replace(hdr, hdr + note, 1)
    io.open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("patched")
else:
    print("already patched")
