#!/usr/bin/env python3
"""从 BPE tokenizer.json 生成固件表头 sw/tess_tok.h（v21 9-bit 协议）。

用法（在仓库根目录执行）：
    python tools/tessera/bpe/emit_fw_tables.py
    python tools/tessera/bpe/emit_fw_tables.py --tok <tokenizer.json> --out <tess_tok.h>

生成内容（全部 static const，放进头文件，main.c 与主机 selftest 共用）：
  * TESS_BYTE_TO_ID[256]    base 字节 -> 基础 id（0..89）；0xFF = 不在词表
  * TESS_TOK_LEN[512]       decode 字节数；EOS id 0 固定 0 字节
  * TESS_TOK_BYTES[512][7]  decode 字节串（EOS id 0 全 0）
  * TESS_MERGE_A/B[422]     rank m 的合并对 (a, b)；合并结果 id = 90 + m
  * 内联函数 tess_tok_byte_to_id / tess_tok_decode / tess_bpe_encode

id 约定（与 bpe.py build_tokenizer 一致）：
  id < 90        = 单字节 base_bytes[id]
  id = 90 + m    = merges[m] 合并出的字节串（rank 序）
  id = 0         = EOS（eos_byte=0x02 的基础 token；解码成 0 字节，不参与合并）

只依赖标准库；只写 --out 指定的一个文件，不碰仓库其它文件。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

V = 512
N_BASE = 90
N_MERGE = 422
MAX_BYTES = 7
EOS_ID = 0
EOS_BYTE = 0x02

REPO_ROOT = Path(__file__).resolve().parents[3]
DEF_TOK = REPO_ROOT / "tools" / "tessera" / "bpe" / "tokenizer.json"
DEF_OUT = REPO_ROOT / "sw" / "tess_tok.h"


def _check(tz: dict) -> None:
    """校验 tokenizer.json 满足固件表的所有前提；不满足直接报错，不生成半成品。"""
    assert tz.get("version") == 1, f"tokenizer version={tz.get('version')}"
    assert tz.get("vocab_size") == V, f"vocab_size={tz.get('vocab_size')} != {V}"
    assert tz.get("n_base") == N_BASE, f"n_base={tz.get('n_base')} != {N_BASE}"
    assert tz.get("eos_id") == EOS_ID, f"eos_id={tz.get('eos_id')} != {EOS_ID}"
    assert tz.get("eos_byte") == EOS_BYTE, f"eos_byte={tz.get('eos_byte')} != {EOS_BYTE}"

    base = tz["base_bytes"]
    merges = tz["merges"]
    hexes = tz["id_to_bytes_hex"]
    assert len(base) == N_BASE, f"len(base_bytes)={len(base)}"
    assert len(set(base)) == N_BASE, "base_bytes 有重复字节"
    assert all(0 <= b <= 255 for b in base), "base_bytes 越界"
    assert len(merges) == N_MERGE, f"len(merges)={len(merges)} != {N_MERGE}"
    assert len(hexes) == V, f"len(id_to_bytes_hex)={len(hexes)} != {V}"

    raw = [bytes.fromhex(h) for h in hexes]
    assert raw[EOS_ID] == bytes([EOS_BYTE]), (
        f"id 0 必须是 EOS 字节 0x{EOS_BYTE:02x}，实际 {hexes[EOS_ID]}")
    for i, b in enumerate(raw):
        assert len(b) <= MAX_BYTES, f"id {i} decode 长度 {len(b)} > {MAX_BYTES}"
        if i != EOS_ID:
            assert EOS_BYTE not in b, (
                f"id {i} 的字节串含 EOS 字节 0x{EOS_BYTE:02x}（EOS 不应参与合并）")
    for i, b in enumerate(base):
        assert raw[i] == bytes([b]), f"id {i} 与 base_bytes 不一致"

    seen = {raw[EOS_ID]: EOS_ID}
    for m, (a, b) in enumerate(merges):
        assert 0 <= a < V and 0 <= b < V, f"merge {m} 越界: ({a},{b})"
        assert a != EOS_ID and b != EOS_ID, f"merge {m} 引用了 EOS id 0"
        tid = N_BASE + m
        assert raw[tid] == raw[a] + raw[b], (
            f"merge {m} ({a},{b}) 结果与 id {tid} 的字节串不一致")
        assert raw[tid] not in seen, f"id {tid} 字节串与 id {seen.get(raw[tid])} 重复"
        seen[raw[tid]] = tid


def _fmt_rows(vals, per_line: int, fmt: str, indent: str = "    ") -> str:
    """把数字列表排成每行 per_line 个的 C 初始化文本。"""
    lines = []
    for i in range(0, len(vals), per_line):
        chunk = vals[i:i + per_line]
        lines.append(indent + ", ".join(fmt.format(v) for v in chunk) + ",")
    return "\n".join(lines)


def render(tz: dict) -> str:
    """生成 sw/tess_tok.h 的完整文本。"""
    base = tz["base_bytes"]
    merges = tz["merges"]
    hexes = tz["id_to_bytes_hex"]

    lut = [0xFF] * 256
    for i, b in enumerate(base):
        lut[int(b)] = i

    lens = []
    rows = []
    for i, h in enumerate(hexes):
        raw = b"" if i == EOS_ID else bytes.fromhex(h)
        lens.append(len(raw))
        rows.append(raw + b"\x00" * (MAX_BYTES - len(raw)))

    merge_a = [int(a) for a, _ in merges]
    merge_b = [int(b) for _, b in merges]

    body = []
    body.append(
        "/* 自动生成，不要手改 —— 改 tokenizer.json 后重新生成：\n"
        " *   python tools/tessera/bpe/emit_fw_tables.py\n"
        " * 数据源：tools/tessera/bpe/tokenizer.json（v21 9-bit 协议；vocab 512，\n"
        " * base 90 字节，422 次合并，EOS id 0 解码为 0 字节）。 */\n"
        "#ifndef TESS_TOK_H\n"
        "#define TESS_TOK_H\n\n"
        "#include <stdint.h>\n\n"
        f"#define TESS_TOK_VOCAB       {V}u\n"
        f"#define TESS_TOK_NBASE       {N_BASE}u\n"
        f"#define TESS_TOK_NMERGE      {N_MERGE}u\n"
        f"#define TESS_TOK_EOS_ID      {EOS_ID}u\n"
        f"#define TESS_TOK_MAX_BYTES   {MAX_BYTES}u\n"
        "#define TESS_TOK_BAD         0xFFu\n"
    )

    body.append("/* base 字节 -> 基础 token id（0..89）；0xFF = 该字节不在词表。 */")
    body.append(f"static const uint8_t TESS_BYTE_TO_ID[256] = {{\n"
                f"{_fmt_rows(lut, 16, '0x{:02x}')}\n}};\n")

    body.append("/* decode：id -> 字节数（EOS id 0 固定 0 字节；其余 <= 7）。 */")
    body.append(f"static const uint8_t TESS_TOK_LEN[TESS_TOK_VOCAB] = {{\n"
                f"{_fmt_rows(lens, 16, '{:d}')}\n}};\n")

    body.append("/* decode：id -> 字节串（右侧补 0；EOS id 0 全 0，解码 0 字节）。 */")
    row_lines = []
    for i, r in enumerate(rows):
        row_lines.append("    {" + ", ".join(f"0x{b:02x}" for b in r) + "},")
    body.append("static const uint8_t TESS_TOK_BYTES[TESS_TOK_VOCAB][TESS_TOK_MAX_BYTES] = {\n"
                + "\n".join(row_lines) + "\n};\n")

    body.append("/* 合并表：rank m（m = 0..421）合并 (TESS_MERGE_A[m], TESS_MERGE_B[m]) -> id = 90 + m。 */")
    body.append(f"static const uint16_t TESS_MERGE_A[TESS_TOK_NMERGE] = {{\n"
                f"{_fmt_rows(merge_a, 16, '{:d}')}\n}};\n")
    body.append(f"static const uint16_t TESS_MERGE_B[TESS_TOK_NMERGE] = {{\n"
                f"{_fmt_rows(merge_b, 16, '{:d}')}\n}};\n")

    body.append(r"""/* 基础字节 -> id；0xFF 表示不在词表（调用方决定如何降级）。 */
static inline uint8_t tess_tok_byte_to_id(uint8_t b)
{
    return TESS_BYTE_TO_ID[b];
}

/* 解码一个 token id：写 out[0..len)，返回字节数。
 * EOS（id 0）返回 0；越界 id 防御性返回 0。 */
static inline int tess_tok_decode(uint16_t id, uint8_t *out)
{
    uint32_t len, j;
    if (id >= TESS_TOK_VOCAB) {
        return 0;
    }
    len = TESS_TOK_LEN[id];
    for (j = 0; j < len; j++) {
        out[j] = TESS_TOK_BYTES[id][j];
    }
    return (int)len;
}

/* BPE 编码（与 tools/tessera/bpe/bpe.py encode 等价）：
 *   in[0..n) -> out[0..cnt)，out 至少 n 个元素（原地合并，无需临时数组）；返回 token 数。
 * 做法：先映射为基础 id；再按 rank 序（m = 0..421）对当前序列做无重叠、从左到右的
 * 合并替换，把 (A[m], B[m]) 换成 90 + m，直到没有可合并对。这与 bpe.py 的
 * "找所有匹配 -> 去掉重叠 -> 同时替换 -> 压缩"每步结果相同。
 * 表外字节在调用方已降级为空格；这里再加一层兜底（未知 -> 空格 id）。 */
static inline int tess_bpe_encode(const uint8_t *in, int n, uint16_t *out)
{
    int i, m, cnt;
    if (n <= 0) {
        return 0;
    }
    cnt = n;
    for (i = 0; i < n; i++) {
        uint8_t id = TESS_BYTE_TO_ID[in[i]];
        if (id == TESS_TOK_BAD) {
            id = TESS_BYTE_TO_ID[0x20u];
        }
        out[i] = (uint16_t)id;
    }
    for (m = 0; m < (int)TESS_TOK_NMERGE && cnt >= 2; m++) {
        uint16_t a = TESS_MERGE_A[m];
        uint16_t b = TESS_MERGE_B[m];
        uint16_t nid = (uint16_t)(TESS_TOK_NBASE + (uint32_t)m);
        int r = 0, p = 0;
        while (p < cnt) {
            if (p + 1 < cnt && out[p] == a && out[p + 1] == b) {
                out[r++] = nid;
                p += 2;
            } else {
                out[r++] = out[p++];
            }
        }
        cnt = r;
    }
    return cnt;
}

#endif /* TESS_TOK_H */
""")
    return "\n".join(body)


def main() -> int:
    ap = argparse.ArgumentParser(description="emit sw/tess_tok.h from tokenizer.json")
    ap.add_argument("--tok", type=Path, default=DEF_TOK, help="tokenizer.json 路径")
    ap.add_argument("--out", type=Path, default=DEF_OUT, help="输出 tess_tok.h 路径")
    args = ap.parse_args()

    tz = json.loads(args.tok.read_text(encoding="utf-8"))
    _check(tz)
    text = render(tz)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"[ok] {args.out} ({len(text)} chars) <- {args.tok}")
    print(f"     base={N_BASE} merges={N_MERGE} vocab={V} eos_id={EOS_ID} "
          f"max_bytes={MAX_BYTES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
