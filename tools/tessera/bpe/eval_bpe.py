# -*- coding: utf-8 -*-
"""Full-window calibrated evaluation of BPE vs byte checkpoints (eval-v2 protocol).

Protocol (agreed with eval agent / lead):
  * windows: x=tok[i:i+seq], y=tok[i+1:i+seq+1], i=0,seq,2seq,...; n_win=(N-1)//seq
  * per-token z = logits - mean(logits, -1); sigma = mean over tokens of z.std(-1)
    on the FIRST 32 windows only, clamped >= 1.0  (reuse eval_v2.measure_temp)
  * CE_cal = mean F.cross_entropy(z/sigma, y);  acc = mean(argmax logits == y)
  * byte model: token=byte, avg_bytes_per_token=1, bpb = CE_cal/ln2
  * BPE model: avg_bytes_per_token = sum(len(token_bytes[y])) / n_tokens,
               bpb = CE_cal/(ln2*avg_bytes_per_token)
  * EOS is a normal target token (1 byte in BPE, token id = tokenizer eos_id)
  * cross-tokenizer comparison uses each model's OWN sigma (same protocol);
    we additionally report a cross-sigma robustness check (byte v16's sigma on BPE
    and BPE's sigma on byte v16) -- it is near-identical when logit scales match.
  * bootstrap 95% CI by resampling windows (paired within a model).

Usage:
  python tools/tessera/bpe/eval_bpe.py --eval old --seq 128
  python tools/tessera/bpe/eval_bpe.py --eval new --seq 128
  python tools/tessera/bpe/eval_bpe.py --eval old --seq 64
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(HERE))

import eval_v2 as EV  # noqa: E402  reuse measure_temp / eval_windows / protocol
import train_distill as TD  # noqa: E402
import bpe as B  # noqa: E402

LN2 = math.log(2.0)
V = 512
DATA = TOOLS / "data"
BYTE_CKPT = TOOLS / "trained_distill.npz"
BPE_CKPT = HERE / "trained_bpe.npz"
N_BOOT = 2000


def make_windows_int(tok: np.ndarray, seq: int):
    """Same as eval_v2.make_windows but for uint16/int token ids (0..511)."""
    tok = np.ascontiguousarray(tok, dtype=np.int64)
    n = int(tok.size)
    n_win = (n - 1) // seq
    if n_win < 1:
        raise ValueError(f"eval data too short: {n} tok < seq+1={seq + 1}")
    w = np.lib.stride_tricks.sliding_window_view(tok, seq)
    x = w[0:n_win * seq:seq]
    y = w[1:n_win * seq + 1:seq]
    assert x.shape == (n_win, seq) and y.shape == (n_win, seq)
    return x, y


def boot_ratio(win_ce: np.ndarray, win_bytes: np.ndarray, n_tok_per_win: int,
               n_boot: int = N_BOOT, seed: int = 20261215):
    """Bootstrap 95% CI for bpb = sum(ce*tok)/(ln2*sum(bytes)) (ratio estimator)."""
    n = win_ce.size
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot, dtype=np.float64)
    per = max(1, min(n_boot, 4_000_000 // max(n, 1)))
    for s in range(0, n_boot, per):
        e = min(s + per, n_boot)
        idx = rng.integers(0, n, size=(e - s, n))
        num = win_ce[idx].sum(axis=1) * n_tok_per_win
        den = win_bytes[idx].sum(axis=1)
        out[s:e] = num / (LN2 * den)
    return out


def boot_mean(arr: np.ndarray, n_boot: int = N_BOOT, seed: int = 20261215):
    n = arr.size
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot, dtype=np.float64)
    per = max(1, min(n_boot, 4_000_000 // max(n, 1)))
    for s in range(0, n_boot, per):
        e = min(s + per, n_boot)
        idx = rng.integers(0, n, size=(e - s, n))
        out[s:e] = arr[idx].mean(axis=1)
    return out


def ci_of(boot: np.ndarray):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def eval_stream(net, tok, token_lens, seq, dev, batch, extra_temps=None,
                n_boot=N_BOOT):
    """Evaluate one (model, token stream, seq).  Returns dict of numbers."""
    x, y = make_windows_int(tok, seq)
    n_win, n_tok = int(x.shape[0]), int(x.shape[0]) * seq
    t0 = __import__("time").perf_counter()
    sigma, sigma_raw = EV.measure_temp(net, x, seq, dev, batch)
    temps = {"own": sigma}
    for k, v in (extra_temps or {}).items():
        temps[k] = float(v)
    win_acc, win_ce = EV.eval_windows(net, x, y, seq, dev, batch, temps)
    lens = np.asarray(token_lens, dtype=np.float64)
    yl = lens[y.astype(np.int64)]
    win_bytes = yl.sum(axis=1)
    total_bytes = int(win_bytes.sum())
    bytes_per_token = float(total_bytes / n_tok)
    acc = float(win_acc.mean())
    acc_b = boot_mean(win_acc, n_boot)
    out = {
        "seq": int(seq), "n_windows": n_win, "n_tokens": n_tok,
        "target_bytes": total_bytes, "avg_bytes_per_token": round(bytes_per_token, 6),
        "sigma_own": round(float(sigma), 4), "sigma_raw": round(float(sigma_raw), 4),
        "acc": round(acc, 5), "acc_ci": ci_of(acc_b),
        "acc_pct": round(acc * 100, 3),
        "acc_ci_pct": [round(v * 100, 3) for v in ci_of(acc_b)],
        "seconds": None,
    }
    for k, wce in win_ce.items():
        ce = float(wce.mean())
        bpb_point = ce / (LN2 * bytes_per_token)
        bb = boot_ratio(wce, win_bytes, seq, n_boot)
        d = {"ce_cal": round(ce, 5), "ce_cal_ci": ci_of(boot_mean(wce, n_boot)),
             "bpb_cal": round(bpb_point, 5), "bpb_cal_ci": ci_of(bb),
             "sigma": round(float(temps[k]), 4)}
        out[k] = d
    out["seconds"] = round(__import__("time").perf_counter() - t0, 2)
    return out


def load_eval_raw(name: str) -> tuple[Path, np.ndarray]:
    f = {"old": DATA / "eval_old_100k.bin", "new": DATA / "eval_new_1m.bin"}[name]
    if not f.exists():
        raise SystemExit(f"eval file missing: {f}")
    return f, np.fromfile(f, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", dest="ev", choices=["old", "new"], default="old")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ckpt", default=str(BPE_CKPT))
    ap.add_argument("--byte-ckpt", default=str(BYTE_CKPT))
    ap.add_argument("--tokdir", default=str(HERE))
    ap.add_argument("--byte-seqs", default="", help="seqs for byte baseline, e.g. 64,128; default = seq")
    ap.add_argument("--ref-seq", type=int, default=0,
                    help="byte-baseline seq used for the delta (must be in --byte-seqs); default = --seq. "
                         "Use e.g. --seq 56 --byte-seqs 64,128 --ref-seq 128 for matched-byte-context comparison")
    ap.add_argument("--no-cross", action="store_true", help="skip cross-sigma robustness passes")
    ap.add_argument("--out", default="")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    out_path = Path(a.out) if a.out else REPO / "results" / "bpe" / f"eval_{a.ev}_seq{a.seq}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev = EV.pick_device("cuda" if torch.cuda.is_available() else "cpu")

    raw_path, raw = load_eval_raw(a.ev)
    tokdir = Path(a.tokdir)
    tz = B.load_tokenizer(tokdir / "tokenizer.json")
    lens = B.token_byte_lens(tz)
    tok_file = tokdir / ("eval_old_tokens.npy" if a.ev == "old" else "eval_new_tokens.npy")
    if tok_file.exists():
        btok = np.load(tok_file).astype(np.int64)
    else:
        btok = B.encode(raw, tz).astype(np.int64)
    assert btok.max() < V

    res = {
        "eval": a.ev, "eval_file": str(raw_path), "eval_bytes": int(raw.size),
        "seq": a.seq, "protocol": "eval-v2: full non-overlapping windows, own-sigma "
        "from first 32 windows, z=lg-mean, CE(z/sigma,y), EOS counted",
        "bpe_tokenizer": str(tokdir / "tokenizer.json"),
        "bpe_tokens": int(btok.size),
    }

    # ---- byte baseline (v16 trained_distill.npz), own sigma per seq
    byte = {}
    byte_seqs = [int(s) for s in a.byte_seqs.split(",") if s] or [a.seq]
    for s in byte_seqs:
        net_b = TD.load_student(str(a.byte_ckpt), dev, hard=True)
        r = eval_stream(net_b, raw.astype(np.int64), np.ones(256), s, dev, a.batch,
                        n_boot=a.n_boot)
        byte[f"seq{s}"] = r
        print(f"[byte v16] seq={s:3d}  acc={r['acc_pct']:.2f}%  CE_cal={r['own']['ce_cal']:.4f}  "
              f"bpb={r['own']['bpb_cal']:.4f}  sigma={r['sigma_own']:.1f}  "
              f"n_win={r['n_windows']}", flush=True)
        del net_b
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    res["byte_baseline"] = byte
    ref = a.ref_seq or a.seq
    if f"seq{ref}" not in byte:
        raise SystemExit(f"--ref-seq {ref} must be listed in --byte-seqs {byte_seqs}")
    sigma_byte = byte[f"seq{ref}"]["sigma_own"]
    res["ref_seq"] = ref

    # ---- BPE student (own sigma + cross-sigma robustness vs byte sigma)
    net = TD.load_student(a.ckpt, dev, hard=True)
    extra = {} if a.no_cross else {"x_byte_sigma": sigma_byte}
    rb = eval_stream(net, btok, lens, a.seq, dev, a.batch,
                     extra_temps=extra, n_boot=a.n_boot)
    res["bpe"] = rb
    sigma_bpe = rb["sigma_own"]
    print(f"[BPE]      seq={a.seq:3d}  acc={rb['acc_pct']:.2f}%  "
          f"CE_cal={rb['own']['ce_cal']:.4f}  bpb={rb['own']['bpb_cal']:.4f}  "
          f"avgB/tok={rb['avg_bytes_per_token']:.3f}  sigma={rb['sigma_own']:.1f}  "
          f"n_win={rb['n_windows']}  target_bytes={rb['target_bytes']:,}", flush=True)
    if not a.no_cross:
        print(f"[BPE cross-sigma = byte sigma {sigma_byte:.1f}] CE_cal="
              f"{rb['x_byte_sigma']['ce_cal']:.4f}  bpb={rb['x_byte_sigma']['bpb_cal']:.4f}",
              flush=True)
        # byte v16 under BPE's sigma (cross check, only for the reference seq)
        net_b = TD.load_student(str(a.byte_ckpt), dev, hard=True)
        rbx = eval_stream(net_b, raw.astype(np.int64), np.ones(256), ref, dev, a.batch,
                          extra_temps={"x_bpe_sigma": sigma_bpe}, n_boot=a.n_boot)
        res["byte_under_bpe_sigma"] = {
            "ref_seq": ref,
            "sigma": round(sigma_bpe, 4),
            "ce_cal": rbx["x_bpe_sigma"]["ce_cal"],
            "bpb_cal": rbx["x_bpe_sigma"]["bpb_cal"],
        }
        print(f"[byte v16 seq{ref} under BPE sigma {sigma_bpe:.1f}] CE_cal="
              f"{rbx['x_bpe_sigma']['ce_cal']:.4f}  bpb={rbx['x_bpe_sigma']['bpb_cal']:.4f}",
              flush=True)
        del net_b
    del net
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---- delta (own-sigma, same protocol)
    b_ref = byte[f"seq{ref}"]
    res["delta_own"] = {
        "bpe_seq": a.seq, "byte_ref_seq": ref,
        "bpb_bpe_minus_byte": round(rb["own"]["bpb_cal"] - b_ref["own"]["bpb_cal"], 5),
        "bpb_byte_over_bpe": round(b_ref["own"]["bpb_cal"] - rb["own"]["bpb_cal"], 5),
        "relative_improvement_pct": round(
            (1.0 - rb["own"]["bpb_cal"] / b_ref["own"]["bpb_cal"]) * 100, 3),
        "threshold_delta_bpb": 0.05,
        "verdict_vs_threshold": "integration_worthwhile" if
        (b_ref["own"]["bpb_cal"] - rb["own"]["bpb_cal"]) >= 0.05 else "not_worthwhile",
        "note": "cross-tokenizer comparison uses each model's own sigma under the "
                "same protocol; x_byte_sigma is a robustness check only",
    }
    if not a.no_cross:
        res["delta_byte_sigma"] = {
            "bpb_diff": round(rb["x_byte_sigma"]["bpb_cal"] - b_ref["own"]["bpb_cal"], 5),
        }
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[delta] own-sigma: byte {b_ref['own']['bpb_cal']:.4f} -> BPE "
          f"{rb['own']['bpb_cal']:.4f}  Δbpb={res['delta_own']['bpb_byte_over_bpe']:+.4f}  "
          f"({res['delta_own']['relative_improvement_pct']:+.2f}%)  verdict="
          f"{res['delta_own']['verdict_vs_threshold']}", flush=True)
    print(f"[save] {out_path}", flush=True)


if __name__ == "__main__":
    main()
