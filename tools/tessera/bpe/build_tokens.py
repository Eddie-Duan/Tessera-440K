# -*- coding: utf-8 -*-
"""Train the V=512 byte-level BPE tokenizer and tokenize corpus + eval files.

Usage:
  python build_tokens.py --corpus tools/tessera/data/corpus_v2_train.txt \
      --eval-old tools/tessera/data/eval_old_100k.bin \
      --eval-new tools/tessera/data/eval_new_1m.bin \
      --out-dir tools/tessera/bpe --sample-mb 12 --val-bytes 1000000

Fallback (old corpus): --corpus tools/tessera/data/corpus_en.txt --eval-old
is then taken as corpus_en.txt[-100000:] and no eval_new.

Outputs in --out-dir:
  tokenizer.json            full tokenizer (id->bytes hex, merges, base, eos)
  train_tokens.npy          uint16 token ids of the training split
  val_tokens.npy            uint16 token ids of the reserved val split (last val_bytes)
  eval_old_tokens.npy       uint16 token ids of eval_old_100k (if available)
  eval_new_tokens.npy       uint16 token ids of eval_new_1m   (if available)
  build_meta.json           sizes, bytes/token, alphabet, split info
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpe  # noqa: E402

DATA = HERE.parent / "data"


def read_bytes(p: Path) -> np.ndarray:
    return np.fromfile(p, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--eval-old", default="")
    ap.add_argument("--eval-new", default="")
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--sample-mb", type=float, default=12.0)
    ap.add_argument("--val-bytes", type=int, default=1_000_000)
    ap.add_argument("--sample-chunk", type=int, default=262_144)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-merges", type=int, default=0, help="0 => V-n_base")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    corpus = read_bytes(Path(a.corpus))
    print(f"[build] corpus {a.corpus}: {corpus.size:,} B  eos={(corpus == bpe.EOS).sum():,}",
          flush=True)
    evals: dict[str, np.ndarray] = {}
    if a.eval_old:
        p = Path(a.eval_old)
        if p.exists():
            evals["old"] = read_bytes(p)
        else:
            print(f"[build] WARN eval-old missing: {p}", flush=True)
    if a.eval_new:
        p = Path(a.eval_new)
        if p.exists():
            evals["new"] = read_bytes(p)
        else:
            print(f"[build] WARN eval-new missing: {p}", flush=True)
    # alphabet = every byte in train corpus + eval files (so encode never fails)
    alpha = set(np.unique(corpus).tolist())
    for k, v in evals.items():
        alpha |= set(np.unique(v).tolist())
    alphabet = np.array(sorted(alpha), dtype=np.int64)
    print(f"[build] alphabet {alphabet.size} bytes: {alphabet.tolist()}", flush=True)

    # merge-training sample: random windows spread across the corpus
    rng = np.random.default_rng(a.seed)
    n_ch = max(1, int(round(a.sample_mb * 1_000_000 / a.sample_chunk)))
    starts = rng.integers(0, corpus.size - a.sample_chunk, size=n_ch)
    sample = np.concatenate([corpus[s:s + a.sample_chunk] for s in starts])
    print(f"[build] merge sample: {n_ch} windows x {a.sample_chunk} = {sample.size:,} B",
          flush=True)
    t0 = time.perf_counter()
    tz = bpe.train_bpe(sample, alphabet, n_merges=a.n_merges or None,
                       log=lambda m: print(m, flush=True))
    print(f"[build] BPE train {time.perf_counter() - t0:.1f}s  vocab={len(tz['id_to_bytes_hex'])}",
          flush=True)
    bpe.save_tokenizer(tz, out / "tokenizer.json")
    tz = bpe.load_tokenizer(out / "tokenizer.json")

    # split off val bytes (tail of corpus, never trained on)
    n_val = min(a.val_bytes, corpus.size // 10)
    tr_raw, va_raw = corpus[:-n_val], corpus[-n_val:]
    t0 = time.perf_counter()
    tr_tok = bpe.encode(tr_raw, tz)
    va_tok = bpe.encode(va_raw, tz)
    print(f"[build] encode train split {tr_raw.size:,}B -> {tr_tok.size:,} tok "
          f"({tr_raw.size / tr_tok.size:.3f} B/tok) + val {va_raw.size:,}B -> "
          f"{va_tok.size:,} tok ({va_raw.size / va_tok.size:.3f} B/tok)  "
          f"{time.perf_counter() - t0:.1f}s", flush=True)
    assert tr_tok.max() < bpe.V and va_tok.max() < bpe.V
    np.save(out / "train_tokens.npy", tr_tok.astype(np.uint16))
    np.save(out / "val_tokens.npy", va_tok.astype(np.uint16))
    meta = {
        "corpus": str(Path(a.corpus).resolve()),
        "corpus_bytes": int(corpus.size),
        "alphabet": alphabet.tolist(),
        "n_base": int(tz["n_base"]),
        "n_merges": len(tz["merges"]),
        "vocab": len(tz["id_to_bytes_hex"]),
        "eos_id": int(tz["eos_id"]),
        "val_bytes": int(n_val),
        "train_bytes": int(tr_raw.size),
        "train_tokens": int(tr_tok.size),
        "val_tokens": int(va_tok.size),
        "bytes_per_token_train": round(float(tr_raw.size / tr_tok.size), 4),
        "bytes_per_token_val": round(float(va_raw.size / va_tok.size), 4),
        "eval": {},
    }
    for k, raw in evals.items():
        t0 = time.perf_counter()
        ids = bpe.encode(raw, tz)
        rec = bpe.decode(ids, tz, stop_at_eos=False)
        ok = rec == raw.tobytes()
        name = "eval_old" if k == "old" else "eval_new"
        np.save(out / f"{name}_tokens.npy", ids.astype(np.uint16))
        meta["eval"][k] = {
            "bytes": int(raw.size), "tokens": int(ids.size),
            "bytes_per_token": round(float(raw.size / ids.size), 4),
            "eos_bytes": int((raw == bpe.EOS).sum()),
            "eos_tokens": int((ids == tz["eos_id"]).sum()),
            "roundtrip": bool(ok),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(f"[build] {name} {raw.size:,}B -> {ids.size:,} tok "
              f"({raw.size / ids.size:.3f} B/tok)  roundtrip={ok}  "
              f"{time.perf_counter() - t0:.1f}s", flush=True)
    (out / "build_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[build] done {time.perf_counter() - t_all:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
