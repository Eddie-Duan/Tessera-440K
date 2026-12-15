"""Check trained_i8.npz under the int8-weight config (W_QMAX=127, hard=True) on eval-v2's
new ruler (old 100k + new 1M x seq 64/128), for the int8-ROM deployment decision.

The int8-weight patch is the same one eval_modes.py uses (q_ste qmin -8 -> -127 when denom==127).
Reports acc% (argmax) and CE_uni at the v16 reference sigma (34721.4), plus own-sigma CE.

Usage: python tools/tessera/eval_i8_check.py [ckpt.npz ...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_v2 as EV
import quantize as Q
import train as T

# --- int8 weight patch (same as eval_modes.py) ---
_orig_q_ste = T.q_ste


def _q_ste_patched(p, denom, qmin):
    if denom == 127 and qmin == -8:
        qmin = -127
    return _orig_q_ste(p, denom, qmin)


T.q_ste = _q_ste_patched
Q.W_QMAX = 127
EV.WQMAX = 127
EV.HARD = True

SIG_UNI = 34721.4  # v16 reference sigma used for CE_uni on the leaderboard


def main(argv):
    ckpts = [Path(a) for a in argv] or [HERE / "trained_i8.npz"]
    dev = EV.pick_device("auto")
    sets = []
    for nm in ("eval_old_100k.bin", "eval_new_1m.bin"):
        r = EV.load_eval(nm, EV.DATA_DIR, EV.CORPUS, allow_fallback=True)
        if r is None:
            print(f"[skip] {nm} missing")
            continue
        sets.append((r[0], r[1]))
    for p in ckpts:
        t0 = time.time()
        net = EV.load_net(p, dev)
        print(f"[load] {p.name}  ({time.time() - t0:.1f}s)", flush=True)
        for lab, tok in sets:
            for seq in (64, 128):
                x, y = EV.make_windows(tok, seq)
                t1 = time.time()
                sig, raw = EV.measure_temp(net, x, seq, dev, 32)
                acc, ce = EV.eval_windows(net, x, y, seq, dev, 32,
                                          {"uni": SIG_UNI, "own": sig})
                print(f"{p.name}|{lab}|seq{seq}: n_win={len(x)} acc={acc.mean()*100:.3f}% "
                      f"ce_uni={ce['uni'].mean():.4f} ce_own={ce['own'].mean():.4f} "
                      f"sig={sig:.0f}  ({time.time() - t1:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
