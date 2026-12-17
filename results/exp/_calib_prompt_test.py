# -*- coding: utf-8 -*-
"""_calib_prompt_test.py -- calibration-prompt experiment (no retraining).

Question: for the SAME v27 BPE-int8 weights, does a longer / more representative
calibration token sequence (which sets SH_ADD, SH tables and per-channel mul/shq)
give better hard (deployed) bpb than the 5-token "tessera!" prompt?
Only tables/SH change; weights untouched.

Usage: python results/exp/_calib_prompt_test.py [--ckpt <npz>] [--threads 2]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))

import exp_bpe_i8 as M  # noqa: E402  (int8 grid patches)
import train_distill as TD  # noqa: E402
import eval_bpe as EB  # noqa: E402
import bpe as B  # noqa: E402
import quantize as Q  # noqa: E402

BASE5 = [80, 388, 96, 61, 3]


def enc(tz, s):
    return [int(x) for x in B.encode(s.encode("utf-8"), tz)]


def eval_one(net, dev, tz):
    out = {}
    lens = B.token_byte_lens(tz)
    for ev, tf, key in (("old", "eval_old_tokens.npy", "old_100k"),
                        ("new", "eval_new_tokens.npy", "new_1m")):
        btok = np.load(BPE / tf).astype(np.int64)
        r = EB.eval_stream(net, btok, lens, 128, dev, 32, n_boot=300)
        out[key] = {"acc": round(float(r["acc_pct"]), 3),
                    "bpb": round(float(r["own"]["bpb_cal"]), 5),
                    "ce": round(float(r["own"]["ce_cal"]), 5),
                    "sigma": round(float(r["sigma_own"]), 1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(TOOLS / "trained.npz"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=str(HERE / "_calib_prompt_test.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    tz = B.load_tokenizer(str(BPE / "tokenizer.json"))
    val = np.load(BPE / "val_tokens.npy").astype(np.int64)

    cands = {
        "base5": BASE5,
        "quick": enc(tz, "The quick brown fox jumps over the lazy dog. "),
        "itwas": enc(tz, "It was the best of times, it was the worst of times, "
                         "it was the age of wisdom, it was the age of foolishness."),
        "prose64": [int(x) for x in val[:64]],
        "prose128": [int(x) for x in val[:128]],
    }
    res = {"ckpt": a.ckpt, "candidates": {}}
    for name, ids in cands.items():
        t0 = time.perf_counter()
        M.pin_calib(ids)
        net = TD.load_student(a.ckpt, dev, hard=True)
        sh = {k: int(v) for k, v in net.sh.items()}
        r = eval_one(net, dev, tz)
        r["sh"] = sh
        r["n_calib"] = len(ids)
        res["candidates"][name] = r
        print(f"[calib {name}] n={len(ids)} SH_ADD_L0={sh.get('SH_ADD_L0')} SH_ADD_L1={sh.get('SH_ADD_L1')} "
              f"old={r['old_100k']['bpb']} (acc {r['old_100k']['acc']}) new={r['new_1m']['bpb']} "
              f"(acc {r['new_1m']['acc']}) [{time.perf_counter()-t0:.1f}s]", flush=True)
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[saved]", a.out, flush=True)


if __name__ == "__main__":
    main()
