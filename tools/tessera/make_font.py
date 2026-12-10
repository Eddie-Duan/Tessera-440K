#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_font.py —— 生成 8x16 点阵字模 mem/font.mem

格式（与 rtl/lcd_text.sv 的读法严格一致）：
  * 共 96 个字符：ASCII 0x20 .. 0x7F，对应字模索引 0 .. 95
  * 每个字符 16 行（行 = 字符单元自上而下），每行 1 个字节
  * 文件共 96*16 = 1536 行，每行 2 位十六进制大写，例如 "3C"
  * 行序：glyph*16 + y，y=0 是字符最上面一行
  * 位序：bit7 = 最左边的像素（MSB 在左），bit0 = 最右边的像素

用法（Windows / pwsh 管道受限，用 Start-Process 重定向）：
  Start-Process -FilePath "<python.exe>" -ArgumentList 'tools\\tessera\\make_font.py' `
      -RedirectStandardOutput "$PWD\\results\\_font.log" `
      -RedirectStandardError  "$PWD\\results\\_font_err.log" -NoNewWindow -Wait
"""

from __future__ import annotations

import os
import sys

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- 常量
CELL_W, CELL_H = 8, 16          # 字符单元大小
BASELINE = 13                   # 基线在 16 行中的位置（其下 3 行留给 g/p/q/y 的下伸部）
CENTER_X = 4                    # 水平锚点（单元中心）
FIRST_CODE, LAST_CODE = 0x20, 0x7F
N_GLYPH = LAST_CODE - FIRST_CODE + 1        # 96

# 候选 TrueType 字体（按优先级）
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    r"C:\Windows\Fonts\arial.ttf",
]

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))      # Tessera-440K/
OUT = os.path.join(PROJ, "mem", "font.mem")

THRESH = 96                     # 灰度阈值：>=96 视为点亮


def pick_font() -> str:
    for p in FONT_CANDIDATES:
        if os.path.isfile(p):
            return p
    raise SystemExit("[font] 找不到可用字体: " + ", ".join(FONT_CANDIDATES))


def glyph_cell(font: ImageFont.FreeTypeFont, code: int) -> list[int]:
    """把一个字符渲染进 8x16 单元，返回 16 个字节（bit7 在左）。"""
    if code == 0x20 or code == 0x7F:        # 空格 / DEL 留空
        return [0] * CELL_H

    img = Image.new("L", (CELL_W, CELL_H), 0)
    d = ImageDraw.Draw(img)
    d.text((CENTER_X, BASELINE), chr(code), font=font, fill=255, anchor="ms")
    rows = []
    for y in range(CELL_H):
        b = 0
        for x in range(CELL_W):
            if img.getpixel((x, y)) >= THRESH:
                b |= 1 << (7 - x)           # MSB 在左
        rows.append(b)
    return rows


def ink_box(font: ImageFont.FreeTypeFont, code: int):
    """在 32x32 画布上测该字符的墨水包围盒，再映射回 8x16 单元坐标。

    返回 (x0, y0, x1, y1)（含端点，单元坐标）；无墨水返回 None。
    """
    if code == 0x20 or code == 0x7F:
        return None
    cv = 32
    ax, ay = 16, 24
    img = Image.new("L", (cv, cv), 0)
    ImageDraw.Draw(img).text((ax, ay), chr(code), font=font, fill=255, anchor="ms")
    box = img.getbbox()
    if box is None:
        return None
    x0, y0, x1, y1 = box                                 # x1/y1 为开区间
    return (x0 - ax + CENTER_X, y0 - ay + BASELINE,
            x1 - 1 - ax + CENTER_X, y1 - 1 - ay + BASELINE)


def choose_size(font_path: str) -> int:
    """从大到小挑一个所有字形都能完整落在 8x16 单元内的字号。"""
    for size in range(16, 8, -1):
        try:
            f = ImageFont.truetype(font_path, size)
        except OSError:
            continue
        ok = True
        for code in range(FIRST_CODE, LAST_CODE + 1):
            bb = ink_box(f, code)
            if bb is None:
                continue
            x0, y0, x1, y1 = bb
            if x0 < 0 or y0 < 0 or x1 > CELL_W - 1 or y1 > CELL_H - 1:
                ok = False
                break
        if ok:
            return size
    return 9


def main() -> int:
    font_path = pick_font()
    size = choose_size(font_path)
    font = ImageFont.truetype(font_path, size)

    lines: list[str] = []
    stats = {"lit": 0, "blank": 0}
    for code in range(FIRST_CODE, LAST_CODE + 1):
        rows = glyph_cell(font, code)
        if any(rows):
            stats["lit"] += 1
        else:
            stats["blank"] += 1
        lines.extend("%02X" % b for b in rows)

    assert len(lines) == N_GLYPH * CELL_H, len(lines)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    # 'T' = 0x54 -> 字模 52，打印它的点阵，便于人工核对
    t = [int(x, 16) for x in lines[52 * 16:53 * 16]]
    print("[font] 字体       : %s" % font_path)
    print("[font] 字号       : %d px" % size)
    print("[font] 输出       : %s" % OUT)
    print("[font] 行数       : %d (96 x 16)" % len(lines))
    print("[font] 有墨/空白  : %d / %d" % (stats["lit"], stats["blank"]))
    print("[font] 'T' 0x54 字模 52：")
    for y, b in enumerate(t):
        print("   %2d %02X %s" % (y, b, "".join("#" if b >> (7 - x) & 1 else "." for x in range(8))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
