# -*- coding: utf-8 -*-
"""Benchmark BPE train/encode speed on corpus bytes."""
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpe

CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus_en.txt"
raw = np.fromfile(CORPUS, dtype=np.uint8)
print("corpus", raw.size)
rng = np.random.default_rng(0)
# 8 MB random-window sample for merge training
CH = 256_000
n = 32
starts = rng.integers(0, raw.size - CH, size=n)
sample = np.concatenate([raw[s:s + CH] for s in starts])
print("sample", sample.size)
t0 = time.perf_counter()
tz = bpe.train_bpe(sample, np.unique(raw), log=print)
print(f"train {time.perf_counter() - t0:.1f}s  vocab={len(tz['id_to_bytes_hex'])}")
bpe.save_tokenizer(tz, Path(__file__).resolve().parent / "_bench_tok.json")
tz = bpe.load_tokenizer(Path(__file__).resolve().parent / "_bench_tok.json")

# bytes/token on a held-out slice (last 1 MB before val tail)
held = raw[-1_100_000:-100_000]
t0 = time.perf_counter()
ids = bpe.encode(held, tz)
dt = time.perf_counter() - t0
print(f"encode {held.size} bytes in {dt:.2f}s -> {ids.size} tokens  "
      f"bytes/token={held.size / ids.size:.3f}")
rec = bpe.decode(ids, tz, stop_at_eos=False)
print("roundtrip:", rec == held.tobytes())
print("sample tokens:", ids[:40].tolist())
print("decode sample:", bpe.decode(ids[:40], tz)[:80])
