# -*- coding: utf-8 -*-
"""v27 部署硬口径 val 基线（与 QAT 训练里的 val8 同口径），供对照。

用法：python results/exp/_qat_base_eval.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "tessera"))
sys.path.insert(0, str(ROOT / "tools" / "tessera" / "bpe"))

import torch  # noqa: E402
import quantize as Q  # noqa: E402
import train as T  # noqa: E402

Q.W_QMAX = 127
_o = T.q_ste
T.q_ste = lambda p, d, q: _o(p, d, -127 if (d == 127 and q == -8) else q)  # noqa: E731

import exp_bpe as E  # noqa: E402

TD = E.TD
CAL = [80, 388, 96, 61, 3]
_orig_cal = Q.calibrate


def _cal(w, l, tokens=None):
    return _orig_cal(w, l, tokens=CAL if tokens is None else tokens)


Q.calibrate = _cal


def main():
    tokdir = ROOT / "tools" / "tessera" / "bpe"
    E.install(tokdir)
    dev = torch.device("cuda")
    tok = TD.load_tokens()
    va = tok[-TD.N_VAL:]
    va_b = list(TD.batches(va, 128, 32, 24, 1234))
    for name, path in [("v27", tokdir / "trained_bpe_i8_v27.npz")]:
        net = TD.load_student(str(path), dev, hard=True)
        lscale = TD.measure_scale(net, va_b[0][0].to(dev))
        v8l, v8a = T.val_eval(net, va, 128, va_b[:8], dev, lscale)
        vfl, vfa = T.val_eval(net, va, 128, va_b, dev, lscale)
        v1l, v1a = T.val_eval(net, va, 128, va_b, dev, 1.0)
        print(f"[{name}] hard lscale={lscale:.1f}  val8 loss {v8l:.4f} acc {v8a * 100:.2f}%  "
              f"full-val loss {vfl:.4f} acc {vfa * 100:.2f}%  (T=1 裸 acc {v1a * 100:.2f}%)",
              flush=True)


if __name__ == "__main__":
    main()
