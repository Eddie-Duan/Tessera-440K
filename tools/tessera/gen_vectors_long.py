# -*- coding: utf-8 -*-
"""临时脚本：生成长上下文（默认 64 步）golden，用于验证 TMAX=128 在 pos>64 仍逐值正确。

用法：python tools/tessera/gen_vectors_long.py [N_STEPS]
产物：results/vectors/golden.json（会被后续 run_all.py 覆盖回默认 8 步）
"""

from __future__ import annotations

import sys

import gen_vectors
import quantize
import ref_int as R

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    gen_vectors.N_STEPS = n
    w, _sc = quantize.build_weights()
    luts = R.default_luts()
    sh = quantize.read_sh()
    g = gen_vectors.main(w, luts, sh)
    print(f"[vectors-long] steps={len(g['steps'])} "
          f"argmax={[s['argmax'] for s in g['steps']][:8]}...")
