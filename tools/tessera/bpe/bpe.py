# -*- coding: utf-8 -*-
"""Byte-level BPE tokenizer for Tessera V=512 (self-contained, numpy only).

Design
------
* Base vocabulary = the actual byte alphabet of the corpus (incl. EOS = 0x02),
  ids 0..A-1 in ascending byte order.  EOS is a base token on purpose: merges
  never involve EOS, so a document boundary stays a single EOS token.
* The remaining 512-A ids are merge tokens.  Merge `m` (rank m) joins token
  ids (a, b) into id A+m.  Merges are applied in rank order (standard BPE,
  no pre-tokenization: merges may cross word / whitespace boundaries).
* encode() = base map + apply merges in rank order (left-to-right,
  non-overlapping per merge).  decode() = id -> bytes table join.

Output `tokenizer.json` is firmware-friendly:
  n_base, base_bytes (id->byte), base_byte_to_id, eos_id, merges [[a,b],...],
  id_to_bytes_hex (512 entries; each is the exact byte string token id emits).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

V = 512
EOS = 0x02


def make_base(alphabet) -> tuple[np.ndarray, np.ndarray, int]:
    base = np.array(sorted(set(int(b) for b in alphabet)), dtype=np.int64)
    assert 0 <= base.min() and base.max() <= 255
    lut = np.full(256, -1, dtype=np.int32)
    lut[base] = np.arange(base.size, dtype=np.int32)
    eos_id = int(lut[EOS])
    assert eos_id >= 0, "EOS byte 0x02 must be in the alphabet"
    return base, lut, eos_id


def _pair_codes(tok: np.ndarray) -> np.ndarray:
    """adjacent pair code a*V+b (int32, max 511*512+511 = 262143)"""
    return tok[:-1] * V + tok[1:]


def train_bpe(raw: np.ndarray, alphabet, n_merges: int | None = None,
              eos: int = EOS, log=print) -> dict:
    """Train n_merges BPE merges on byte array `raw` (uint8)."""
    raw = np.asarray(raw, dtype=np.uint8)
    base, lut, eos_id = make_base(alphabet)
    n_base = int(base.size)
    if n_merges is None:
        n_merges = V - n_base
    assert n_base + n_merges <= V
    tok = lut[raw].astype(np.int32)
    allowed = np.ones(V * V, dtype=bool)
    allowed[eos_id * V:(eos_id + 1) * V] = False
    allowed[eos_id::V] = False
    merges: list[list[int]] = []
    for m in range(n_merges):
        if tok.size < 2:
            break
        pc = _pair_codes(tok)
        cnt = np.bincount(pc, minlength=V * V)
        cnt[~allowed] = 0
        best = int(cnt.argmax())
        if cnt[best] <= 0:
            log(f"[bpe] no mergeable pair at rank {m}, stop")
            break
        a, b = divmod(best, V)
        new_id = n_base + m
        pos = np.flatnonzero(pc == best)
        if a == b:
            keep = []
            last = -10
            for p in pos:
                if int(p) > last + 1:
                    keep.append(int(p))
                    last = int(p)
            pos = np.array(keep, dtype=np.int64)
        tok[pos] = new_id
        tok[pos + 1] = -1
        tok = tok[tok >= 0]
        merges.append([a, b])
        if log and ((m + 1) % 50 == 0 or m + 1 == n_merges):
            log(f"[bpe] merge {m + 1}/{n_merges}: ({a},{b})->{new_id} "
                f"count={int(cnt[best]):,}  tokens={tok.size:,}  "
                f"bytes/token={raw.size / tok.size:.3f}")
    return build_tokenizer(base, merges, eos_id)


def build_tokenizer(base: np.ndarray, merges: list[list[int]],
                    eos_id: int) -> dict:
    base = [int(x) for x in base]
    n_base = len(base)
    ids = [bytes([x]) for x in base]
    for a, b in merges:
        ids.append(ids[a] + ids[b])
    assert len(ids) <= V, f"vocab {len(ids)} > {V}"
    return {
        "version": 1,
        "vocab_size": V,
        "n_base": n_base,
        "base_bytes": base,
        "eos_id": int(eos_id),
        "eos_byte": EOS,
        "merges": [[int(a), int(b)] for a, b in merges],
        "id_to_bytes_hex": [b.hex() for b in ids],
        "comment": "id < n_base: single byte base_bytes[id]; id = n_base+m: "
                   "merge m of merges; EOS is base token eos_id (never merged)",
    }


def save_tokenizer(tz: dict, path) -> None:
    Path(path).write_text(json.dumps(tz, ensure_ascii=False, indent=1),
                          encoding="utf-8")


def load_tokenizer(path) -> dict:
    tz = json.loads(Path(path).read_text(encoding="utf-8"))
    tz["_base_lut"] = np.full(256, -1, dtype=np.int32)
    for i, b in enumerate(tz["base_bytes"]):
        tz["_base_lut"][int(b)] = i
    return tz


def encode(raw, tz: dict, chunk: int = 4_000_000) -> np.ndarray:
    """Encode bytes (bytes / bytearray / np.uint8) -> int32 token ids."""
    if not isinstance(raw, np.ndarray):
        raw = np.frombuffer(bytes(raw), dtype=np.uint8)
    lut = tz["_base_lut"]
    n_base = tz["n_base"]
    merges = tz["merges"]
    out = []
    for s in range(0, raw.size, chunk):
        r = raw[s:s + chunk]
        tok = lut[r].astype(np.int32)
        if (tok < 0).any():
            bad = np.unique(r[tok < 0])
            raise ValueError(f"bytes not in tokenizer alphabet: {bad.tolist()}")
        for m, (a, b) in enumerate(merges):
            if tok.size < 2:
                break
            code = a * V + b
            pc = _pair_codes(tok)
            pos = np.flatnonzero(pc == code)
            if pos.size == 0:
                continue
            if a == b:
                keep = []
                last = -10
                for p in pos:
                    if int(p) > last + 1:
                        keep.append(int(p))
                        last = int(p)
                pos = np.array(keep, dtype=np.int64)
            tok[pos] = n_base + m
            tok[pos + 1] = -1
            tok = tok[tok >= 0]
        out.append(tok)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int32)


def decode(ids, tz: dict, stop_at_eos: bool = True) -> bytes:
    """Decode token ids -> bytes.  stop_at_eos: stop at first EOS (not emitted)."""
    table = [bytes.fromhex(h) for h in tz["id_to_bytes_hex"]]
    eos_id = tz["eos_id"]
    out = bytearray()
    for t in ids:
        t = int(t)
        if stop_at_eos and t == eos_id:
            break
        out += table[t]
    return bytes(out)


def token_byte_lens(tz: dict) -> np.ndarray:
    return np.array([len(bytes.fromhex(h)) for h in tz["id_to_bytes_hex"]],
                    dtype=np.int64)
