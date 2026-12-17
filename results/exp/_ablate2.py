# -*- coding: utf-8 -*-
"""_ablate2.py -- accuracy round 2 structure/seed probes on top of v27 (exact norm).

Variants:
  shadd  : after every recalibration, add +1 to SH_ADD_L0 / SH_ADD_L1
           (more residual headroom; final residual saturation currently ~7.7%).
           Deployable knob: only SH_ADD values in mem/params change.
  seed2  : identical recipe, different seed (variance estimate for 15k runs).

Usage: python results/exp/_ablate2.py --variant shadd --steps 15000
       python results/exp/_ablate2.py --variant base --ckpt tools/tessera/bpe/trained_bpe_i8_v27.npz --skip-train
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import exp_bpe_i8 as M  # noqa: E402
import exp_bpe as EX  # noqa: E402
import train_distill as TD  # noqa: E402
import eval_bpe as EB  # noqa: E402
import bpe as B  # noqa: E402
import quantize as Q  # noqa: E402

CALIB = [80, 388, 96, 61, 3]


def apply_variant(tag):
    if tag == "shadd":
        orig = Q.calibrate

        def cal(*a, **k):
            sh, maxabs, passes, extra, tables = orig(*a, **k)
            sh = dict(sh)
            for kk in ("SH_ADD_L0", "SH_ADD_L1"):
                if kk in sh:
                    sh[kk] = int(sh[kk]) + 1
            return sh, maxabs, passes, extra, tables

        Q.calibrate = cal


def eval_ckpt(ck, dev, hard, n_boot=300):
    out = {}
    net = TD.load_student(str(ck), dev, hard=hard)
    tz = B.load_tokenizer(str(BPE / "tokenizer.json"))
    lens = B.token_byte_lens(tz)
    for ev, tf, key in (("old", "eval_old_tokens.npy", "eval_old_100k"),
                        ("new", "eval_new_tokens.npy", "eval_new_1m")):
        btok = np.load(BPE / tf).astype(np.int64)
        r = EB.eval_stream(net, btok, lens, 128, dev, 32, n_boot=n_boot)
        out[key] = {"acc_pct": round(float(r["acc_pct"]), 3),
                    "bpb": round(float(r["own"]["bpb_cal"]), 5),
                    "ce_cal": round(float(r["own"]["ce_cal"]), 5),
                    "sigma": round(float(r["sigma_own"]), 1),
                    "seconds": r["seconds"]}
        print(f"[eval {key} hard={int(hard)}] acc={r['acc_pct']:.2f}% bpb={r['own']['bpb_cal']:.4f} "
              f"(ce={r['own']['ce_cal']:.4f}, sigma={r['sigma_own']:.1f})", flush=True)
    del net
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["base", "shadd", "seed2"])
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args(argv)

    tag = a.variant
    out_p = Path(a.out or (REPO / "results" / "exp" / f"abl2_{tag}.json"))
    ck_p = Path(a.ckpt or (BPE / f"abl2_{tag}.npz"))
    seed = 777 if tag == "seed2" else a.seed
    t0 = time.perf_counter()
    print(f"[ablate2] variant={tag} steps={a.steps} seed={seed} ckpt={ck_p.name}", flush=True)
    calib = M.pin_calib(CALIB)
    apply_variant(tag)
    EX.install(BPE)

    res = {"variant": tag, "steps": a.steps, "seed": seed, "calib": calib,
           "method": "TessNet hard=False (train.py, exact RMSNorm) + optional patches (_ablate2.py)"}

    if not a.skip_train:
        ns = EX.base_args(steps=a.steps, seq=128, batch=32, lr=3e-4, warmup=500,
                          recal=250, val_every=500, init="", out=str(ck_p),
                          teacher=str(BPE / "teacher_bpe.npz"), T=1.0, alpha=0.5,
                          phase="float", sanitize=1, device=a.device, seed=seed)
        meta, net = TD.run_distill(ns)
        res["train"] = {k: meta.get(k) for k in
                        ("val_loss", "val_acc", "val_acc_t1", "steps", "best_step", "lscale")}
        res["train_seconds"] = round(time.perf_counter() - t0, 1)
        print(f"[ablate2] train done {res['train_seconds']}s meta={res['train']}", flush=True)
        del net
        if a.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    dev = torch.device(a.device)
    res["eval_hard"] = eval_ckpt(ck_p, dev, True)
    res["eval_soft"] = eval_ckpt(ck_p, dev, False)
    res["total_seconds"] = round(time.perf_counter() - t0, 1)
    d = ck_p.with_suffix(".meta.json")
    if d.exists():
        try:
            res["ckpt_meta"] = json.loads(io.open(d, encoding="utf-8").read())
        except Exception:
            pass
    out_p.parent.mkdir(parents=True, exist_ok=True)
    io.open(out_p, "w", encoding="utf-8", newline="\n").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(f"[ablate2] saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
