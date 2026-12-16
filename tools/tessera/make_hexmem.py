# -*- coding: utf-8 -*-
"""Tessera-440K · 把十进制 .mem 打包成 $readmemh 能用的十六进制字文件（int8 权重口径）。

为什么需要：mem/*.mem 是"每行一个十进制整数"（Python np.loadtxt 直接读），而 xsim 的
$readmemh 只认十六进制、负数还会解析失败；RTL/tb 要按字载入，所以在这里做一次
"字节流 → 小端字"的打包，生成 mem/hex/*.mem；数据源头仍然是 mem/*.mem，不产生第二份真值。

int8 之后（docs/66 §2）：
  * 权重 3 个 32-bit 数组：w32[k] = {b[4k+3], b[4k+2], b[4k+1], b[4k]}（小端：b[4k] 在
    bit[7:0]），共 98,304 字；数组 a = k>>15（0/1/2）、地址 addr = k[14:0]；
    输出 mem/hex/w0.mem / w1.mem / w2.mem，各 32,768 行 × 8 hex。
  * γ：mem/gamma.mem（512 字节）→ gram ROM：64 行 × 16 hex（64-bit 小端：字节 8q 在
    bit[7:0]）；gram[r*16+q] = γ 行 r（r=0..3 → L0.g1,L0.g2,L1.g1,L1.g2）的第 q 个 64-bit 字。
  * 其余（rope/silu/prompt/mul/sh）不变；**不再生成旧的 mem/hex/w.mem**（旧文件若存在会被删掉）。

输出（mem/hex/）：
  w0.mem / w1.mem / w2.mem   32,768 行 × 8 hex（32-bit 字，小端）
  gram.mem                   64 行 × 16 hex（64-bit 字，小端）
  rope_cos.mem    512 行（每字 4 个 int16，索引 = pos*2 + w）
  rope_sin.mem    512 行
  silu_lut.mem     32 行（每字 8 个 int8）
  prompt.mem       12 行（3 hex，9-bit BPE token；v21 默认 prompt "It was the best of times, it was"）
  detok.mem       512 行 × 16 hex（64-bit：word={b6..b0,len}，len=bits[7:0]、byte i=bits[8*(i+1)+:8]，
                  id0=EOS → len=0；数据来自 bpe/tokenizer.json）
  mul.mem / sh.mem  2,688 行（每行 1 字节，2 hex）

用法：python tools/tessera/make_hexmem.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import ref_int as R

ROOT = Path(__file__).resolve().parents[2]
MEM = ROOT / "mem"
OUT = MEM / "hex"

# BPE 辅助（detok/prompt 生成）：tools/tessera/bpe/emit_rtl_tables.py
_BPE_DIR = Path(__file__).resolve().parent / "bpe"
if str(_BPE_DIR) not in sys.path:
    sys.path.insert(0, str(_BPE_DIR))
import emit_rtl_tables as BPE  # noqa: E402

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


def pack32(bytes_stream):
    """字节流 → 32-bit 字（小端：w32[k] = {b[4k+3],b[4k+2],b[4k+1],b[4k]}）"""
    b = np.asarray(bytes_stream, dtype=np.int64).reshape(-1)
    assert b.size % 4 == 0, b.size
    assert b.min() >= 0 and b.max() <= 255, (b.min(), b.max())
    return (b[0::4] | (b[1::4] << 8) | (b[2::4] << 16) | (b[3::4] << 24)).astype(np.uint32)


def write_hex(path, words):
    """每个 64 位字一行，16 位十六进制"""
    with path.open("w", encoding="ascii") as f:
        for w in words:
            f.write(f"{int(w):016x}\n")
    return int(np.asarray(words).size)


def write_hex32(path, words):
    """每个 32 位字一行，8 位十六进制"""
    with path.open("w", encoding="ascii") as f:
        for w in words:
            f.write(f"{int(w):08x}\n")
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

    # ---- 权重 3×32-bit 数组：w.mem（393,216 B）→ 98,304 个 32-bit 字 → w0/w1/w2 各 32,768 行
    b = load_dec("w.mem")
    assert b.size == R.WMEM_BYTES == 393216, b.size
    w32 = pack32(b)
    assert w32.size == R.WMEM_WORDS == 98304, w32.size
    depth = R.WROM_DEPTH
    assert w32.size == 3 * depth, (w32.size, depth)
    for a in range(3):
        seg = w32[a * depth:(a + 1) * depth]
        n = write_hex32(OUT / f"w{a}.mem", seg)
        print(f"[hexmem] w{a}.mem      {n} 行 × 8 hex（32-bit 小端；"
              f"k={a * depth}..{(a + 1) * depth - 1}）")

    # ---- γ → gram ROM：64 行 × 64-bit 小端（gram[r*16+q] = 行 r 的第 q 个字）
    g = load_dec("gamma.mem")
    assert g.size == R.GAMMA_BYTES == 512, g.size
    assert g.min() >= 0 and g.max() <= 255, (g.min(), g.max())
    g8 = g & 0xFF
    gw = np.zeros(g8.size // 8, dtype=np.uint64)
    for i in range(8):
        gw |= (g8[i::8].astype(np.uint64)) << np.uint64(8 * i)
    assert gw.size == R.GAMMA_WORDS == 64, gw.size
    ng = write_hex(OUT / "gram.mem", gw)
    print(f"[hexmem] gram.mem    {ng} 行 × 16 hex（64-bit 小端；4 行 γ × 16 字）")

    # ---- 其余 LUT（不变）
    for src, dst, per, width in PACKS:
        n = write_hex(OUT / dst, pack_words(load_dec(src), per, width))
        print(f"[hexmem] {dst:<11s} {n} 字（{per} × {width} bit/字）")

    # ---- per-channel 表：按 table_rows() 的行顺序拼成一条字节流（MUL 与 SH 对齐）
    mul, shq = [], []
    for name, rows in R.table_rows():
        mul.append(load_dec(f"mul_{name.replace('.', '_')}.mem"))
        shq.append(load_dec(f"sh_{name.replace('.', '_')}.mem"))
    nm = write_byte_hex(OUT / "mul.mem", np.concatenate(mul))
    ns = write_byte_hex(OUT / "sh.mem", np.concatenate(shq))
    print(f"[hexmem] mul.mem    {nm} 行（{nm} 字节）；sh.mem {ns} 行")

    # ---- prompt.mem（9-bit，3 hex/行）+ detok.mem（512×64-bit）：由 BPE 表生成器统一写
    # 数据源头是 mem/prompt.mem（gen_vectors.py 写）；先核对它与 tokenizer 默认 prompt 一致。
    tok = load_dec("prompt.mem")
    want = BPE.encode_text(BPE.DEFAULT_TEXT)
    assert tok.tolist() == want, (tok.tolist(), want)
    BPE.main(prompt=tok.tolist(), out_dir=OUT)
    print(f"[hexmem] prompt.mem  {tok.size} 项（9-bit：{tok.tolist()}）；detok.mem 512 行 × 16 hex")

    # ---- 清掉旧 int4 的 mem/hex/w.mem（int8 不再使用；int4 备份在 results/mem_v18_backup/）
    old = OUT / "w.mem"
    if old.exists():
        old.unlink()
        print(f"[hexmem] 已删除旧的 int4 hex：{old.relative_to(ROOT)}（int8 改用 w0/w1/w2.mem）")
    print(f"[hexmem] 输出目录：{OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
