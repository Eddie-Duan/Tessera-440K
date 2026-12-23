# -*- coding: utf-8 -*-
"""_paired_ema.py — v35ema（EMA 0.997 影子）vs v34（q15clong）配对 window bootstrap（old/new）。
口径与 eval_bpe_i8/paired 一致：长标定 128-token 窗、q15、hard=True、seq128、own-σ 温度。
输出 results/exp/ema_paired.json。"""
import os
import json
import math
import sys
from pathlib import Path

os.environ.setdefault("TESS_LAYERS", "4")
os.environ.setdefault("TESS_FFN", "104")
os.environ.setdefault("TESS_Q15", "1")
os.environ.setdefault("TESS_CALIB_LONG", "1")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))
sys.path.insert(0, str(HERE))

import _ablate_fp as A  # noqa: E402
import train_distill as TD  # noqa: E402
import eval_bpe as EB  # noqa: E402
import eval_v2 as EV  # noqa: E402
import bpe as B  # noqa: E402

SEQ, BATCH, NBOOT = 128, 32, 2000
LN2 = math.log(2.0)
LONG = TD.load_tokens()[100000:100128].tolist()
CK = {
    "v34": BPE / "trained_bpe_i8_q15clong.npz",
    "ema997": BPE / "trained_bpe_i8_v35ema_997.npz",
    "main": BPE / "trained_bpe_i8_v35ema.npz",
}


def load_windows(ev):
    tz = B.load_tokenizer(BPE / "tokenizer.json")
    plens = np.asarray(B.token_byte_lens(tz), dtype=np.float64)
    _, raw = EB.load_eval_raw(ev)
    ptok = np.load(BPE / ("eval_old_tokens.npy" if ev == "old" else "eval_new_tokens.npy")).astype(np.int64)
    x, y = EB.make_windows_int(ptok, SEQ)
    yl = plens[y.astype(np.int64)]
    return x, y, yl.sum(axis=1)


def run_ckpt(path, evdata, dev):
    net = TD.load_student(str(path), dev, hard=True)
    x, y, win_bytes = evdata
    sigma, _ = EV.measure_temp(net, x, SEQ, dev, BATCH)
    acc, win_ce = EV.eval_windows(net, x, y, SEQ, dev, BATCH, {"own": sigma})
    wce = np.asarray(win_ce["own"], dtype=np.float64)
    wacc = np.asarray(acc, dtype=np.float64)   # eval_windows 返回 (win_acc array, win_ce dict)
    bpb = SEQ * wce.sum() / (LN2 * win_bytes.sum())
    return wce, wacc, float(bpb), float(100.0 * wacc.mean())


def paired(base_wce, base_wacc, var_wce, var_wacc, win_bytes, seed=12345):
    n = base_wce.shape[0]
    rng = np.random.default_rng(seed)
    tot = win_bytes.sum()
    d0 = SEQ * (var_wce.sum() - base_wce.sum()) / (LN2 * tot)
    idx = rng.integers(0, n, size=(NBOOT, n))
    s = SEQ * (var_wce[idx].sum(1) - base_wce[idx].sum(1)) / (LN2 * win_bytes[idx].sum(1))
    ci = [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]
    a0 = 100.0 * (var_wacc.mean() - base_wacc.mean())
    sa = 100.0 * (var_wacc[idx].mean(1) - base_wacc[idx].mean(1))
    aci = [float(np.percentile(sa, 2.5)), float(np.percentile(sa, 97.5))]
    return float(d0), ci, float(a0), aci


def main():
    A.M.pin_calib(LONG)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"n_boot": NBOOT, "seq": SEQ, "calib": "long128", "q15": True,
           "method": "paired window bootstrap (var - base), own-sigma temperature",
           "ckpts": {k: str(v) for k, v in CK.items()}, "evals": {}}
    for ev in ("old", "new"):
        evdata = load_windows(ev)
        base_wce, base_wacc, bpb_b, acc_b = run_ckpt(CK["v34"], evdata, dev)
        print(f"[paired] {ev}: v34 bpb={bpb_b:.5f} acc={acc_b:.3f}%", flush=True)
        rec = {}
        for name in ("ema997", "main"):
            wce, wacc, bpb, accp = run_ckpt(CK[name], evdata, dev)
            d0, ci, a0, aci = paired(base_wce, base_wacc, wce, wacc, evdata[2])
            sig = bool(ci[1] < 0 or ci[0] > 0)
            siga = bool(aci[1] < 0 or aci[0] > 0)
            rec[name] = {"bpb": round(bpb, 5), "acc_pct": round(accp, 3),
                         "delta_bpb": round(d0, 5), "delta_ci": [round(x, 5) for x in ci], "sig": sig,
                         "delta_acc_pp": round(a0, 3), "delta_acc_ci": [round(x, 3) for x in aci], "sig_acc": siga}
            print(f"[paired] {ev}: {name:6s} bpb={bpb:.5f} Δ={d0:+.5f} CI=[{ci[0]:+.5f},{ci[1]:+.5f}] "
                  f"{'显著' if sig else '不显著'} | acc={accp:.3f}% Δ={a0:+.3f}pp CI=[{aci[0]:+.3f},{aci[1]:+.3f}] "
                  f"{'显著' if siga else '不显著'}", flush=True)
        out["evals"][ev] = rec
    p = HERE / "ema_paired.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[paired] wrote {p.name}", flush=True)


if __name__ == "__main__":
    main()
