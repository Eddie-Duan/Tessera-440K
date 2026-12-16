# -*- coding: utf-8 -*-
"""v21 BPE：生成 RTL 侧查表（mem/hex/detok.mem）与默认 prompt（prompt.mem）。

协议契约（results/exp/_v21_bpe_plan.md §3/§4）：
  * token id = 9-bit（0..511）；0 = EOS（detokenize 输出 0 字节）。
  * detok.mem：512 行 × 64-bit hex（16 hex/行）：
        word = {b6, b5, b4, b3, b2, b1, b0, len}
        len      = bits[7:0]          （0..7；id 0 → len=0）
        byte i   = bits[8*(i+1) +: 8]  （i=0..len-1，i=0 在 bits[15:8]）
    数据来自 tools/tessera/bpe/tokenizer.json 的 id_to_bytes_hex；id 0 强制 len=0
    （tokenizer 里 id 0 是 0x02 字节，但协议规定 EOS 不输出字节）。
  * prompt.mem：默认 prompt "It was the best of times, it was" 的 12 个 BPE token
    （9-bit，3 hex/行）→ 同时写 mem/hex/prompt.mem（RTL/tb $readmemh 用）与
    mem/prompt.mem、results/vectors/prompt.mem（十进制，供 gen_vectors/人看）。

本文件同时是工具链各脚本共用的 BPE 辅助函数来源（load_tz / encode_text /
decode_display / PROMPTS / EXPECTED_TOKENS），保证 prompt 口径唯一。

用法：python tools/tessera/bpe/emit_rtl_tables.py
"""

from __future__ import annotations

from pathlib import Path

import bpe

BPE_DIR = Path(__file__).resolve().parent
ROOT = BPE_DIR.parents[2]            # tools/tessera/bpe → tools/tessera → tools → ROOT
TOKENIZER = BPE_DIR / "tokenizer.json"

V = 512
EOS_ID = 0

# ---- 协议契约（§3）里的固定 prompt 文本与期望 token 序列（自检用）
DEFAULT_TEXT = "It was the best of times, it was"
CALIB_TEXT = "tessera!"
BOARD_PROMPTS = {                    # 键 = golden_board_prompts.json 里的名字
    "zzzzzzzz": "zzzzzzzz",
    "First:\\n\\n": "First:\n\n",
    "ROMEO:": "ROMEO:",
}
EXPECTED_TOKENS = {
    "It was the best of times, it was": [39, 93, 162, 121, 62, 409, 149, 287, 355, 170, 83, 135],
    "tessera!": [80, 388, 96, 61, 3],
    "First:\n\n": [36, 152, 155, 27, 1, 1],
    "ROMEO:": [48, 45, 43, 35, 45, 27],
    "zzzzzzzz": [86] * 8,
    "the ": [121],
}

_TZ = None


def load_tz():
    """加载 tokenizer.json（带 base 字节 LUT；缓存）"""
    global _TZ
    if _TZ is None:
        _TZ = bpe.load_tokenizer(TOKENIZER)
        assert _TZ["vocab_size"] == V and len(_TZ["id_to_bytes_hex"]) == V
        assert _TZ["eos_id"] == EOS_ID
    return _TZ


def encode_text(text: str, check: bool = True) -> list[int]:
    """文本 → 9-bit token 列表（BPE 编码）；已知 prompt 断言与协议契约一致"""
    tz = load_tz()
    ids = [int(t) for t in bpe.encode(text.encode("utf-8"), tz).tolist()]
    assert all(0 <= t < V for t in ids), (text, ids)
    if check and text in EXPECTED_TOKENS:
        assert ids == EXPECTED_TOKENS[text], (text, ids, EXPECTED_TOKENS[text])
    return ids


def decode_display(ids) -> str:
    """9-bit token → 文本（detok 语义：id 0 输出 0 字节；UTF-8 替换非法字节）"""
    tz = load_tz()
    table = tz["id_to_bytes_hex"]
    out = bytearray()
    for t in ids:
        t = int(t)
        assert 0 <= t < V, t
        if t == EOS_ID:
            continue
        out += bytes.fromhex(table[t])
    return bytes(out).decode("utf-8", errors="replace")


def detok_words():
    """512 个 detok 64-bit 字：word = {b6..b0, len}，byte i = bits[8*(i+1)+:8]"""
    tz = load_tz()
    words = []
    for i in range(V):
        if i == EOS_ID:
            bs = b""                     # 协议：id 0 = EOS，不输出字节
        else:
            bs = bytes.fromhex(tz["id_to_bytes_hex"][i])
        assert 0 <= len(bs) <= 7, (i, len(bs))
        w = len(bs)                      # bits[7:0] = len
        for j, b in enumerate(bs):
            w |= int(b) << (8 * (j + 1))
        words.append(w)
    return words


def _write_tokens_hex(path, toks):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as f:
        for t in toks:
            f.write(f"{int(t):03x}\n")


def _write_tokens_dec(path, toks):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(int(t)) for t in toks) + "\n", encoding="utf-8")


def main(prompt=None, out_dir=None):
    """写 detok.mem / prompt.mem（hex + 十进制）；返回 {detok_words, prompt}"""
    hexdir = Path(out_dir) if out_dir else (ROOT / "mem" / "hex")
    hexdir.mkdir(parents=True, exist_ok=True)
    toks = list(prompt) if prompt is not None else encode_text(DEFAULT_TEXT)
    assert 1 <= len(toks) <= 32, f"prompt token 数 {len(toks)} 超出 1..32"
    assert all(0 <= int(t) < V for t in toks)

    # ---- detok.mem：512 行 × 16 hex（64-bit 小端字段 = {b6..b0,len}）
    words = detok_words()
    assert len(words) == V
    with (hexdir / "detok.mem").open("w", encoding="ascii") as f:
        for w in words:
            f.write(f"{int(w):016x}\n")
    print(f"[bpe_rtl] detok.mem    {len(words)} 行 × 16 hex（64-bit：{'{b6..b0,len}'}；id0 len=0）")

    # ---- prompt.mem：9-bit token → 3 hex/行（mem/hex + 十进制两份）
    _write_tokens_hex(hexdir / "prompt.mem", toks)
    _write_tokens_dec(ROOT / "mem" / "prompt.mem", toks)
    _write_tokens_dec(ROOT / "results" / "vectors" / "prompt.mem", toks)
    print(f"[bpe_rtl] prompt.mem   {len(toks)} 项（9-bit，3 hex/行）：{toks}")

    return {"detok_words": words, "prompt": toks}


if __name__ == "__main__":
    main()
