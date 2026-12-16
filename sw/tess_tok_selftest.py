#!/usr/bin/env python3
"""sw/tess_tok.h / tess_tok_selftest.exe 与 tools/tessera/bpe/bpe.py 的对拍脚本。

做三件事（全过才返回 0）：
  1) 解析 sw/tess_tok.h 里的 C 表，与 tokenizer.json 逐项比对
     （base LUT、512 条 decode、422 对 merge）；
  2) 调 sw/tess_tok_selftest.exe --batch，用 bpe.py 的 encode 对拍
     C 编码器：固定 prompt（默认/tessera!/First/ROMEO/zzzzzzzz）+ 随机可打印串
     + 随机任意字节串（含表外字节，按"降级为空格"规则）；
  3) 用 tokenizer.json 的 id_to_bytes_hex 对拍 C 解码器：全部 512 个 id + 随机 id 序列
     （EOS id 0 解码为 0 字节）。

用法（仓库根目录）：
    python sw/tess_tok_selftest.py
    python sw/tess_tok_selftest.py --gcc C:/msys64/mingw64/bin/gcc.exe   # 需要时先编译
"""
from __future__ import annotations

import argparse
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # .../sw
ROOT = HERE.parent                              # Tessera-440K
BPE_DIR = ROOT / "tools" / "tessera" / "bpe"
sys.path.insert(0, str(BPE_DIR))
import bpe  # noqa: E402

TOK_JSON = BPE_DIR / "tokenizer.json"
HDR = HERE / "tess_tok.h"
EXE = HERE / "tess_tok_selftest.exe"
SRC = HERE / "tess_tok_selftest.c"

EOS_ID = 0
N_BASE = 90
N_MERGE = 422
V = 512
MAX_BYTES = 7


def _ints(body: str) -> list[int]:
    return [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\b\d+\b", body)]


def _array(text: str, name: str) -> list[int]:
    pat = re.compile(
        rf"{name}\s*\[[^\]]*\]\s*(?:\[[^\]]*\])?\s*=\s*\{{(.*?)\}};", re.S)
    m = pat.search(text)
    if not m:
        raise SystemExit(f"[fail] 在 {HDR} 里找不到数组 {name}")
    body = re.sub(r"/\*.*?\*/", "", m.group(1), flags=re.S)
    return _ints(body)


class Stats:
    def __init__(self) -> None:
        self.pass_ = 0
        self.fail = 0
        self.msgs: list[str] = []

    def check(self, ok: bool, what: str, detail: str = "") -> None:
        if ok:
            self.pass_ += 1
        else:
            self.fail += 1
            if len(self.msgs) < 20:
                self.msgs.append(f"{what}: {detail}")
            print(f"FAIL {what}: {detail}")


def check_header_tables(st: Stats, tz: dict) -> None:
    """C 表 vs tokenizer.json。"""
    text = HDR.read_text(encoding="utf-8")
    lut = _array(text, "TESS_BYTE_TO_ID")
    lens = _array(text, "TESS_TOK_LEN")
    rows = _array(text, "TESS_TOK_BYTES")
    ma = _array(text, "TESS_MERGE_A")
    mb = _array(text, "TESS_MERGE_B")

    st.check(len(lut) == 256, "TESS_BYTE_TO_ID 长度", f"{len(lut)}")
    exp_lut = [0xFF] * 256
    for i, b in enumerate(tz["base_bytes"]):
        exp_lut[int(b)] = i
    st.check(lut == exp_lut, "TESS_BYTE_TO_ID 内容", "与 base_bytes 不一致")

    raw = [bytes.fromhex(h) for h in tz["id_to_bytes_hex"]]
    exp_lens = [0 if i == EOS_ID else len(raw[i]) for i in range(V)]
    exp_rows: list[int] = []
    for i in range(V):
        b = b"" if i == EOS_ID else raw[i]
        assert len(b) <= MAX_BYTES
        exp_rows += list(b) + [0] * (MAX_BYTES - len(b))
    st.check(len(lens) == V and lens == exp_lens, "TESS_TOK_LEN 内容",
             f"len={len(lens)}")
    st.check(len(rows) == V * MAX_BYTES and rows == exp_rows, "TESS_TOK_BYTES 内容",
             f"len={len(rows)}")
    st.check(ma == [int(a) for a, _ in tz["merges"]], "TESS_MERGE_A 内容",
             f"len={len(ma)}")
    st.check(mb == [int(b) for _, b in tz["merges"]], "TESS_MERGE_B 内容",
             f"len={len(mb)}")


def build_exe(gcc: str) -> None:
    cmd = [gcc, "-O2", "-Wall", "-Wextra", "-o", str(EXE), str(SRC)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[fail] gcc 编译失败:\n{r.stdout}\n{r.stderr}")
    if r.stderr.strip():
        print(f"[warn] gcc 有输出:\n{r.stderr}")
    print(f"[ok] compiled {EXE.name}")


def run_batch(lines: list[str]) -> list[str]:
    r = subprocess.run([str(EXE), "--batch"], input="\n".join(lines) + "\n",
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[fail] batch 进程退出码 {r.returncode}\n{r.stderr}")
    out = r.stdout.splitlines()
    if len(out) != len(lines):
        raise SystemExit(f"[fail] batch 输出行数 {len(out)} != 输入 {len(lines)}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gcc", default=None, help="若给出则先用它重新编译 selftest.exe")
    ap.add_argument("--tok", type=Path, default=TOK_JSON)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    if args.gcc:
        build_exe(args.gcc)
    if not EXE.exists():
        raise SystemExit(f"[fail] 找不到 {EXE}；先编译："
                         f"gcc -O2 -Wall -Wextra -o sw/tess_tok_selftest.exe sw/tess_tok_selftest.c")

    tz = bpe.load_tokenizer(str(args.tok))
    lut = tz["_base_lut"].tolist()
    i2b = [b"" if i == EOS_ID else bytes.fromhex(h)
           for i, h in enumerate(tz["id_to_bytes_hex"])]

    st = Stats()
    check_header_tables(st, tz)

    rng = random.Random(args.seed)
    enc_cases: list[tuple[str, bytes]] = [
        ("default prompt", b"It was the best of times, it was"),
        ("tessera!", b"tessera!"),
        ("First:\\n\\n", b"First:\n\n"),
        ("ROMEO:", b"ROMEO:"),
        ("zzzzzzzz", b"zzzzzzzz"),
        ("the ", b"the "),
        ("Hello world!", b"Hello world!"),
        ("empty", b""),
        ("single space", b" "),
        ("single newline", b"\n"),
    ]
    # 随机可打印 ASCII（含表外字符 '#', '<', '>', '@', '\\', '^', '~' 及任意组合）
    for i in range(300):
        n = rng.randint(1, 40)
        raw = bytes(rng.randrange(0x20, 0x7F) for _ in range(n))
        enc_cases.append((f"rand-printable-{i}", raw))
    # 随机任意字节（含控制字节和高位字节 → 大量降级）
    for i in range(100):
        n = rng.randint(1, 40)
        raw = bytes(rng.randrange(0, 256) for _ in range(n))
        enc_cases.append((f"rand-bytes-{i}", raw))

    lines = ["E " + raw.hex() for _, raw in enc_cases]
    dec_cases: list[list[int]] = [[i] for i in range(V)]
    for i in range(200):
        n = rng.randint(1, 20)
        dec_cases.append([rng.randrange(0, V) for _ in range(n)])
    lines += ["D " + ",".join(str(x) for x in ids) for ids in dec_cases]

    outs = run_batch(lines)
    k = 0
    for name, raw in enc_cases:
        san = bytes(b if lut[b] >= 0 else 0x20 for b in raw)
        exp = bpe.encode(san, tz).tolist()
        got = outs[k].split(" ", 1)
        k += 1
        if len(got) != 2 or got[0] != "E":
            st.check(False, f"encode {name}", f"bad output {outs[k - 1]!r}")
            continue
        got_ids = [] if got[1] == "" else [int(x) for x in got[1].split(",")]
        st.check(got_ids == exp, f"encode {name}",
                 f"C={got_ids[:12]}... bpe={exp[:12]}...")
    for ids in dec_cases:
        ref = b"".join(i2b[t] for t in ids)
        got = outs[k].split(" ", 1)
        k += 1
        exp_hex = ref.hex()
        ok = len(got) == 2 and got[0] == "D" and got[1] == exp_hex
        st.check(ok, f"decode {ids[:8]}",
                 f"C={outs[k - 1]!r} ref={exp_hex!r}")
    # 固定向量再单独用 bpe.py 断言一遍（防脚本自身退化）
    for name, raw, exp in [
        ("default", b"It was the best of times, it was",
         [39, 93, 162, 121, 62, 409, 149, 287, 355, 170, 83, 135]),
        ("tessera!", b"tessera!", [80, 388, 96, 61, 3]),
        ("First", b"First:\n\n", [36, 152, 155, 27, 1, 1]),
        ("ROMEO:", b"ROMEO:", [48, 45, 43, 35, 45, 27]),
        ("zzzzzzzz", b"zzzzzzzz", [86] * 8),
    ]:
        st.check(bpe.encode(raw, tz).tolist() == exp, f"bpe.py {name} 预期向量",
                 f"{bpe.encode(raw, tz).tolist()} != {exp}")

    print(f"[selftest.py] {st.pass_} passed, {st.fail} failed "
          f"(encode cases {len(enc_cases)}, decode cases {len(dec_cases)})")
    if st.fail:
        for m in st.msgs:
            print("  -", m)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
