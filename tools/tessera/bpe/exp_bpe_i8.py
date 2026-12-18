# -*- coding: utf-8 -*-
"""exp_bpe_i8.py — BPE student on the INT8 weight grid (v21), same recipe as 12/15 exp_bpe.py distill.

Why a separate script: the 12/15 `tools/tessera/bpe/trained_bpe.npz` was trained on the INT4 grid
(W_QMAX=7); v20/v21 production deploys an INT8 weight grid (quantize.W_QMAX=127).  Training the
BPE student on the int4 grid and then deploying it as int8 would be a grid mismatch.

int8 grid (same patches as tools/tessera/diag_i8.py / eval_modes.py, applied WITHOUT editing any
production file):
    quantize.W_QMAX = 127
    train.q_ste(p, denom, qmin): when (denom == 127 and qmin == -8) -> qmin = -127
      (train.py TessNet.int_tensor calls q_ste(p, Q.W_QMAX, -8); with W_QMAX=127 the lower bound
       must move from -8 to -127 too, otherwise negative weights are clipped at -8.)

Calibration prompt: v21 protocol pins `quantize.CALIB_PROMPT` to the BPE ids of "tessera!"
([80, 388, 96, 61, 3]); the ckpt's SH / per-channel tables must be calibrated on the same token
sequence as the deployment quantizer.  `quantize.calibrate` has `tokens=CALIB_PROMPT` bound at
definition time, so this script pins `Q.calibrate` via a wrapper (no production edit) — training
recal and the final `[distill]` val therefore use [80, 388, 96, 61, 3] regardless of whether
`quantize.py` has been updated yet at launch time (the detected value is logged + recorded in meta).

Old int4 reproducible path is untouched: `exp_bpe.py distill` still defaults to W_QMAX=7.

Usage (from repo root):
  python tools/tessera/bpe/exp_bpe_i8.py --out tools/tessera/bpe/trained_bpe_i8.npz \
      --teacher tools/tessera/bpe/teacher_bpe.npz --meta results/exp/bpe_i8_train.meta.json \
      *> results/exp/bpe_i8_train.log
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(HERE))

# ------------------------------------------------------------------ int8 grid patches
# Must be in place before any forward / backward / recal.
import quantize as Q  # noqa: E402
import ref_int as R  # noqa: E402
import train as T  # noqa: E402

Q.W_QMAX = 127  # 12/15 int4 run used 7; v20/v21 deploy grid is int8
_orig_q_ste = T.q_ste


def _q_ste_i8(p, denom, qmin):
    # TessNet.int_tensor: q_ste(p, Q.W_QMAX=127, -8) -> lower bound must be -127
    if denom == 127 and qmin == -8:
        qmin = -127
    return _orig_q_ste(p, denom, qmin)


T.q_ste = _q_ste_i8

DEFAULT_CALIB = [80, 388, 96, 61, 3]  # v21: "tessera!" as BPE ids (= quantize.CALIB_PROMPT target)


def pin_calib(tokens):
    """Force Q.calibrate's default calibration tokens (wrapper; production file untouched)."""
    global _CALIB
    _CALIB = list(tokens)
    _orig_cal = Q.calibrate

    def _cal(weights, luts, tokens=None):
        if tokens is None:
            tokens = list(_CALIB)
        return _orig_cal(weights, luts, tokens=tokens)

    Q.calibrate = _cal
    return _CALIB


_CALIB = list(DEFAULT_CALIB)

# exp_bpe imports train_distill (TD) + train + bpe; all our patches above are already active.
import exp_bpe as E  # noqa: E402

TD = E.TD

# ------------------------------------------------------------------ log capture (best-step / val history)
_LOG_LINES: list[str] = []
_orig_log = TD.log


def _log(msg):
    _LOG_LINES.append(str(msg))
    _orig_log(msg)


TD.log = _log


def _parse_log():
    """Extract best step (8-batch in-run val) + val history + [distill] line from captured log."""
    best_step, best_loss, best_acc = None, None, None
    hist = []
    distill_line = ""
    save_line = ""
    for ln in _LOG_LINES:
        m = re.search(r"\[val @ (\d+)\]\s+loss ([0-9.]+)\s+acc ([0-9.]+)%(.*)", ln)
        if m:
            step, loss, acc, tail = int(m.group(1)), float(m.group(2)), float(m.group(3)), m.group(4)
            hist.append([step, loss, acc])
            if "<- best" in tail:
                best_step, best_loss, best_acc = step, loss, acc
        if ln.startswith("[distill]"):
            distill_line = ln.strip()
        if ln.startswith("[save]") or "[save]" in ln:
            save_line = ln.strip()
    return {
        "best_step": best_step,
        "val8_best_loss": best_loss,
        "val8_best_acc_pct": best_acc,
        "val_history": hist,
        "distill_line": distill_line,
        "save_line": save_line,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="BPE student on int8 weight grid (v21)")
    ap.add_argument("--tokdir", default=str(HERE))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--recal", type=int, default=250)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--init", default="")
    ap.add_argument("--out", default=str(HERE / "trained_bpe_i8.npz"))
    ap.add_argument("--teacher", default=str(HERE / "teacher_bpe.npz"))
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--phase", choices=["float", "qat"], default="float")
    ap.add_argument("--sanitize", type=int, default=1)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--calib-tokens", default=",".join(str(x) for x in DEFAULT_CALIB),
                    help="comma-separated token ids used for SH/per-channel calibration; "
                         "default = v21 BPE ids of 'tessera!' [80,388,96,61,3]")
    ap.add_argument("--meta", default="", help="also write meta JSON to this path")
    a = ap.parse_args(argv)

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tokdir = Path(a.tokdir)
    qcp = getattr(Q, "CALIB_PROMPT", None)
    calib = pin_calib([int(x) for x in a.calib_tokens.split(",") if x.strip()])

    print(f"[i8] W_QMAX={Q.W_QMAX} grid=[-{Q.W_QMAX},{Q.W_QMAX}]  "
          f"q_ste lower bound patched (denom==127 & qmin==-8 -> -127)", flush=True)
    print(f"[i8] calib tokens pinned = {calib}  "
          f"(quantize.CALIB_PROMPT at import = {qcp!r})", flush=True)
    if qcp is not None:
        try:
            qcp_list = list(qcp)
        except TypeError:
            qcp_list = None
        if qcp_list != calib:
            print(f"[i8][warn] pinned calib tokens {calib} != quantize.CALIB_PROMPT {qcp!r}; "
                  f"if production quantize.py ends up using a different sequence, the ckpt's "
                  f"SH/per-channel tables must be recalibrated with that sequence "
                  f"(or pass --calib-tokens).", flush=True)

    E.install(tokdir)
    ns = E.base_args(steps=a.steps, seq=a.seq, batch=a.batch, lr=a.lr,
                     warmup=a.warmup, recal=a.recal, val_every=a.val_every,
                     init=a.init, out=str(out_p), teacher=a.teacher, T=a.T,
                     alpha=a.alpha, phase=a.phase, sanitize=a.sanitize,
                     device=a.device, seed=a.seed)
    t0 = time.perf_counter()
    meta, net = TD.run_distill(ns)
    wall = round(time.perf_counter() - t0, 1)

    try:
        sha = hashlib.sha256(out_p.read_bytes()).hexdigest()
    except OSError:
        sha = ""
    try:
        sha_t = hashlib.sha256(Path(a.teacher).read_bytes()).hexdigest()
    except OSError:
        sha_t = ""

    info = _parse_log()
    meta.update({
        "kind": "bpe_i8",
        "layers": R.L,
        "ffn": R.F,
        "total_params": R.TOTAL_PARAMS,
        "weights": "int8 grid: W_QMAX=127, q_ste lower bound -127 (fp32 master weights stored)",
        "wqmax": 127,
        "grid": "int8",
        "calib_tokens": calib,
        "calib_prompt_quantize_at_import": repr(qcp),
        "seconds_wall": wall,
        "tokens_per_step": int(a.seq * a.batch),
        "tokdir": str(tokdir),
        "sha256": sha,
        "sha256_teacher": sha_t,
        "best_step": info["best_step"],
        "val8_best_loss": info["val8_best_loss"],
        "val8_best_acc_pct": info["val8_best_acc_pct"],
        "val_history": info["val_history"],
        "distill_line": info["distill_line"],
    })
    mp = out_p.with_suffix(".meta.json")
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[i8] student meta -> {mp}", flush=True)
    if a.meta:
        mp2 = Path(a.meta)
        mp2.parent.mkdir(parents=True, exist_ok=True)
        mp2.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[i8] student meta -> {mp2}", flush=True)

    print(f"[i8-summary] best_step={info['best_step']}  "
          f"val8(best) loss={info['val8_best_loss']} acc={info['val8_best_acc_pct']}%  "
          f"full-val loss={meta['val_loss']} acc={meta['val_acc'] * 100:.2f}%  "
          f"T1={meta['val_acc_t1'] * 100:.2f}%  steps={meta['steps']}  wall={wall}s  "
          f"sha256={sha}", flush=True)
    print(f"[i8-summary] {info['distill_line']}", flush=True)
    return meta


if __name__ == "__main__":
    main()
