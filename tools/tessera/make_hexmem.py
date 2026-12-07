# -*- coding: utf-8 -*-
"""Tessera-440K · 把十进制 .mem 打包成 $readmemh 能用的 64 位十六进制字文件。

为什么需要：CONTRACT 第 3 节的 .mem 是"每行一个十进制整数"（Python
np.loadtxt 直接读），而 xsim 的 $readmemh 只认十六进制、负数还会解析失败。
RTL 一侧（tess_top / tb_model）要按 64 位 BRAM 字载入，所以在这里做一次
"元素流 → 8 字节/字、小端字节序（第 i 字节在 bits 8i）"的打包，生成
mem/hex/*.mem；数据源头仍然是 mem/*.mem，不产生第二份真值。

int4 之后：mem/w.mem 的每一行已经是"1 个打包字节"（低半字节 = 前一个权重），
所以这里按 8 字节/字拼出来正好是 16 个 int4 权重/字，RTL 不需要再做位拼接。

输出（mem/hex/）：
  w.mem        24,640 行 × 16 hex（每字 16 个 int4 权重；尾部 64 字是 int8 γ）
  rope_cos.mem    512 行（每字 4 个 int16，索引 = pos*2 + w）
  rope_sin.mem    512 行
  silu_lut.mem     32 行（每字 8 个 int8）
  prompt.mem        8 行（3 hex，9 位 token）

用法：python tools/tessera/make_hexmem.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import ref_int as R

ROOT = Path(__file__).resolve().parents[2]
MEM = ROOT / "mem"
OUT = MEM / "hex"

# 打包成 64 位字的 LUT：(源文件, 目标文件, 每字元素数, 元素位宽)
PACKS = [("rope_cos.mem", "rope_cos.mem", 4, 16),
         ("rope_sin.mem", "rope_sin.mem", 4, 16),
         ("silu_lut.mem", "silu_lut.mem", 8, 8)]


def load_dec(name):
    """读十进制 .mem（一行一个整数）"""
    return np.loadtxt(MEM / name, dtype=np.int64).reshape(-1)


def pack_words(elems, per, width):
    """元素流 → 64 位字（小端：第 i 个元素占 bits width*i）"""
    elems = np.asarray(elems, dtype=np.int64).reshape(-1)
    assert elems.size % per == 0, (elems.size, per)
    mask = (1 << width) - 1
    words = np.zeros(elems.size // per, dtype=np.uint64)
    for i in range(per):
        words |= ((elems[i::per].astype(np.int64) & mask).astype(np.uint64)) << np.uint64(width * i)
    return words


def write_hex(path, words):
    """每个 64 位字一行，16 位十六进制"""
    with path.open("w", encoding="ascii") as f:
        for w in words:
            f.write(f"{int(w):016x}\n")
    return int(np.asarray(words).size)


def write_byte_hex(path, vals):
    """per-channel 表：每行 1 个字节（2 位十六进制），RTL 用 $readmemh 按行索引"""
    vals = np.asarray(vals, dtype=np.int64).reshape(-1)
    with path.open("w", encoding="ascii") as f:
        for v in vals:
            f.write(f"{int(v) & 0xFF:02x}\n")
    return int(vals.size)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = write_hex(OUT / "w.mem", pack_words(load_dec("w.mem"), 8, 8))
    print(f"[hexmem] w.mem      {n} 字（{n * 8} 字节）")
    for src, dst, per, width in PACKS:
        n = write_hex(OUT / dst, pack_words(load_dec(src), per, width))
        print(f"[hexmem] {dst:<11s} {n} 字（{per} × {width} bit/字）")
    # per-channel 表：按 table_rows() 的行顺序拼成一条字节流（MUL 与 SH 对齐）
    mul, shq = [], []
    for name, rows in R.table_rows():
        mul.append(load_dec(f"mul_{name.replace('.', '_')}.mem"))
        shq.append(load_dec(f"sh_{name.replace('.', '_')}.mem"))
    nm = write_byte_hex(OUT / "mul.mem", np.concatenate(mul))
    ns = write_byte_hex(OUT / "sh.mem", np.concatenate(shq))
    print(f"[hexmem] mul.mem    {nm} 行（{nm} 字节）；sh.mem {ns} 行")
    tok = load_dec("prompt.mem")
    (OUT / "prompt.mem").write_text(
        "\n".join(f"{int(t):03x}" for t in tok) + "\n", encoding="ascii")
    print(f"[hexmem] prompt.mem  {tok.size} 项（{tok.tolist()}）→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
