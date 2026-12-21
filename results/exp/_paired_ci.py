# -*- coding: utf-8 -*-
"""_paired_ci.py — 配对 bootstrap：同 seed / 同窗口下各变体与 base 的 bpb 差及 95% CI。

做法：对每个 ckpt 用 eval_bpe_i8 同协议取逐窗 CE（EV.eval_windows），按窗口配对重采样
（同一组 index 同时用于变体与 base），Δbpb = seq·(Σce_var − Σce_base)/(ln2·Σwin_bytes)。
输出 results/exp/abl_fp_paired.json 并打印。
"""
import json
import math
import sys
from pathlib import Path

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
LABEL = {"base": "base(L4F104)", "q15": "q15", "exp8": "exp8", "rope17": "rope17"}
ORDER = ["base", "q15", "exp8", "rope17"]


def load_windows(ev):
    tz = B.load_tokenizer(BPE / "tokenizer.json")
    plens = np.asarray(B.token_byte_lens(tz), dtype=np.float64)
    _, raw = EB.load_eval_raw(ev)
    tok_file = BPE / ("eval_old_tokens.npy" if ev == "old" else "eval_new_tokens.npy")
    ptok = np.load(tok_file).astype(np.int64)
    x, y = EB.make_windows_int(ptok, SEQ)
    yl = plens[y.astype(np.int64)]
    win_bytes = yl.sum(axis=1)
    return x, y, win_bytes


def run_ckpt(tag, evdata, dev):
    A.apply_variant(tag)
    net = TD.load_student(str(BPE / f"abl_fp_{tag}.npz"), dev, hard=True)
    x, y, win_bytes = evdata
    sigma, _ = EV.measure_temp(net, x, SEQ, dev, BATCH)
    _acc, win_ce = EV.eval_windows(net, x, y, SEQ, dev, BATCH, {"own": sigma})
    wce = np.asarray(win_ce["own"], dtype=np.float64)
    bpb = SEQ * wce.sum() / (LN2 * win_bytes.sum())
    return wce, float(bpb)


def paired(base_wce, var_wce, win_bytes, seed=12345):
    n = base_wce.shape[0]
    rng = np.random.default_rng(seed)
    tot = win_bytes.sum()
    d0 = SEQ * (var_wce.sum() - base_wce.sum()) / (LN2 * tot)
    idx = rng.integers(0, n, size=(NBOOT, n))
    s = SEQ * (var_wce[idx].sum(1) - base_wce[idx].sum(1)) / (LN2 * win_bytes[idx].sum(1))
    return float(d0), [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def main():
    A.M.pin_calib(A.CALIB)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"n_boot": NBOOT, "seq": SEQ, "method": "paired window bootstrap, delta = variant - base (bpb)",
           "evals": {}}
    for ev in ("old", "new"):
        evdata = load_windows(ev)
        base_wce, base_bpb = run_ckpt("base", evdata, dev)
        print(f"[paired] {ev}: base bpb={base_bpb:.5f}", flush=True)
        rec = {}
        for v in ORDER:
            if v == "base":
                continue
            wce, bpb = run_ckpt(v, evdata, dev)
            d0, ci = paired(base_wce, wce, evdata[2])
            rec[v] = {"bpb": round(bpb, 5), "delta_bpb": round(d0, 5),
                      "delta_ci": [round(ci[0], 5), round(ci[1], 5)],
                      "sig": bool(ci[1] < 0 or ci[0] > 0)}
            print(f"[paired] {ev}: {v:6s} bpb={bpb:.5f} Δ={d0:+.5f} CI=[{ci[0]:+.5f},{ci[1]:+.5f}] "
                  f"{'显著' if rec[v]['sig'] else '不显著'}", flush=True)
        out["evals"][ev] = rec
    p = HERE / "abl_fp_paired.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[paired] wrote {p.name}", flush=True)


if __name__ == "__main__":
    main()
