# -*- coding: utf-8 -*-
"""Probe: deployment (hard=int8) vs fp32 forward on the SAME BPE-int8 ckpt.

Measures how much bpb is lost by the deployed integer grid (int8 weights +
int8/BFP activations + hard shift/LUT semantics) relative to a plain fp32
forward of the same fp32 master weights.  Protocol identical to eval_bpe.py.

Run: python tools/tessera/bpe/_probe_fp32_gap.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

import eval_bpe as E
import eval_v2 as EV
import train_distill as TD
import bpe as B


def run(ev: str, seq: int = 128, batch: int = 32, n_boot: int = 300):
    dev = EV.pick_device("cuda" if torch.cuda.is_available() else "cpu")
    ck = HERE / "trained_bpe_i8.npz"
    raw_path, raw = E.load_eval_raw(ev)
    tz = B.load_tokenizer(HERE / "tokenizer.json")
    lens = B.token_byte_lens(tz)
    tf = HERE / ("eval_old_tokens.npy" if ev == "old" else "eval_new_tokens.npy")
    btok = np.load(tf).astype(np.int64) if tf.exists() else B.encode(raw, tz).astype(np.int64)
    res = {"eval": ev, "seq": seq, "ckpt": str(ck), "n_tokens": int(btok.size)}
    for tag, hard in (("int8_hard", True), ("fp32_float", False)):
        net = TD.load_student(str(ck), dev, hard=hard)
        r = E.eval_stream(net, btok, lens, seq, dev, batch, n_boot=n_boot)
        res[tag] = {
            "acc_pct": r["acc_pct"],
            "bpb": r["own"]["bpb_cal"],
            "bpb_ci": r["own"]["bpb_cal_ci"],
            "ce_cal": r["own"]["ce_cal"],
            "sigma": r["sigma_own"],
            "seconds": r["seconds"],
        }
        print(f"[{ev} seq{seq}] {tag:10s} acc={r['acc_pct']:.2f}%  "
              f"CE_cal={r['own']['ce_cal']:.4f}  bpb={r['own']['bpb_cal']:.4f}  "
              f"sigma={r['sigma_own']:.1f}  ({r['seconds']}s)", flush=True)
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    d = res["int8_hard"]["bpb"] - res["fp32_float"]["bpb"]
    res["delta_bpb_int8_minus_fp32"] = round(float(d), 5)
    print(f"[{ev} seq{seq}] delta bpb (int8 - fp32) = {d:+.4f}", flush=True)
    return res


if __name__ == "__main__":
    out = {}
    for ev in ("old", "new"):
        out[ev] = run(ev)
    p = REPO / "results" / "exp" / "_probe_fp32_gap.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", p, flush=True)
