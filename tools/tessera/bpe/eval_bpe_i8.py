# -*- coding: utf-8 -*-
"""Same-scale deploy-protocol bpb: BPE-int8 (v21) vs byte-int8 (v20 baseline).

v21 plan (results/exp/_v21_bpe_plan.md): quantize.CALIB_PROMPT = BPE ids
[80, 388, 96, 61, 3] (= "tessera!"), int8 weight grid (W_QMAX=127, hard=True),
so the BPE student is retrained on the int8 grid (exp_bpe_i8.py) and the byte
baseline is the existing v20 int8 checkpoint tools/tessera/trained_i8.npz.

Calibration tokens are per-tokenizer (IMPORTANT, verified 2026-12-16):
  * BPE model: its tokens [80,388,96,61,3] (== quantize.CALIB_PROMPT, v21);
  * byte model: its native byte prompt b"tessera!" = [116,101,115,115,101,114,97,33]
    (what trained_i8.npz was recalibrated/trained with).
  Feeding BPE ids to the byte model hits untrained embedding rows (388 >= 256)
  and collapses it to ~21% -- so "same calibration string" across tokenizers is
  WRONG; each model is calibrated on its own encoding of the same prompt text.
  The byte model is ALSO evaluated with the BPE pin as a documented caution row.

Protocol (identical to eval_bpe.py / eval-v2):
  * windows x=tok[i:i+seq], y=tok[i+1:i+seq+1], i=0,seq,...; n_win=(N-1)//seq
  * sigma_own = mean over tokens of z.std(-1) on the first 32 windows
  * CE_cal = mean CE(z/sigma_own, y); acc = per-token argmax accuracy
  * byte: bpb = CE/ln2;  BPE: bpb = CE/(ln2*avg_bytes_per_token)
  * bootstrap 95% CI by resampling windows (2000)
  * cross-tokenizer comparison: each model uses its own sigma; cross-sigma
    robustness pass included (BPE evaluated with byte's sigma and vice versa)

int8 grid patches (must be applied BEFORE loading any checkpoint):
  * quantize.W_QMAX = 127
  * train.q_ste: lower bound -8 -> -127 (eval_mode "i8" convention, diag_i8.py)
  * quantize.calibrate pinned per model (BPE ids / native byte ids; see above)

Output: results/exp/bpe_i8_eval.json (default).
Usage (repo root):
  python tools/tessera/bpe/eval_bpe_i8.py
  python tools/tessera/bpe/eval_bpe_i8.py --evals old --byte-seqs 128,64 --bpe-seqs 128,64,56,28
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(HERE))

import quantize as Q  # noqa: E402
import train as T  # noqa: E402
import train_distill as TD  # noqa: E402

# ---------------------------------------------------------------------------
# 1) int8 grid + pinned calibration patches (mirror exp_bpe_i8.py / diag_i8.py)
# ---------------------------------------------------------------------------
Q.W_QMAX = 127
_orig_q_ste = T.q_ste


def q_ste_i8(p, denom, qmin):
    # train.py TessNet.int_tensor calls q_ste(p, Q.W_QMAX, -8); with W_QMAX=127
    # the lower bound must be -127 (same as train.py's hardcoded emb/norm call)
    if int(denom) == 127 and int(qmin) == -8:
        qmin = -127
    return _orig_q_ste(p, denom, qmin)


T.q_ste = q_ste_i8
for _m in (TD,):
    if hasattr(_m, "q_ste"):
        _m.q_ste = q_ste_i8

DEFAULT_CALIB = [80, 388, 96, 61, 3]          # v21 pinned calibration ("tessera!")
OLD_BYTE_CALIB = [116, 101, 115, 115, 101, 114, 97, 33]  # old quantize.CALIB_PROMPT = b"tessera!"

_calib_state = {"tokens": list(DEFAULT_CALIB)}
_orig_calibrate = Q.calibrate


def calibrate_pinned(weights, luts, tokens=None):
    """quantize.calibrate wrapper: tokens=None -> pinned sequence."""
    tok = _calib_state["tokens"] if tokens is None else tokens
    return _orig_calibrate(weights, luts, tokens=tok)


Q.calibrate = calibrate_pinned

# eval_bpe imports reuse the patched modules (TD/T/Q), so patch before import
import eval_bpe as EB  # noqa: E402
import bpe as B  # noqa: E402
import exp_bpe as E  # noqa: E402  gen helpers only (module import has no side effects)

LN2 = math.log(2.0)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bpb_delta(rec_bpe: dict, rec_byte: dict):
    """bpb delta from full eval_stream records (BPE record vs byte record)."""
    d, base = rec_bpe["own"], rec_byte["own"]
    ci_b, ci_p = d.get("bpb_cal_ci"), base.get("bpb_cal_ci")
    if ci_b and ci_p:
        overlap = not (ci_p[1] < ci_b[0] or ci_b[1] < ci_p[0])
        ci_note = ("CI overlap of the two bpb CIs => not interpretable" if overlap
                   else "bpb 95% CIs do not overlap => delta is interpretable")
    else:
        ci_note = "CI unavailable"
    return {
        "bpb_delta": round(d["bpb_cal"] - base["bpb_cal"], 5),
        "bpb_delta_ci_note": ci_note,
        "bpb_ci_bpe": ci_b,
        "bpb_ci_byte": ci_p,
        "bpb_bpe": d["bpb_cal"],
        "bpb_byte": base["bpb_cal"],
        "ce_bpe_nats_per_byte": round(d["ce_cal"] / rec_bpe["avg_bytes_per_token"], 5),
        "acc_bpe_pct": rec_bpe["acc_pct"],
        "acc_byte_pct": rec_byte["acc_pct"],
    }


def _clean(rec: dict) -> dict:
    """Drop raw bootstrap arrays; keep JSON-friendly numbers only."""
    return {k: v for k, v in rec.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bpe-ckpt", default=str(HERE / "trained_bpe_i8.npz"))
    ap.add_argument("--byte-ckpt", default=str(TOOLS / "trained_i8.npz"))
    ap.add_argument("--tokdir", default=str(HERE))
    ap.add_argument("--out", default=str(REPO / "results" / "exp" / "bpe_i8_eval.json"))
    ap.add_argument("--evals", default="old,new")
    ap.add_argument("--byte-seqs", default="128,64")
    ap.add_argument("--bpe-seqs", default="128,64,56,28")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--calib-tokens", default="80,388,96,61,3")
    ap.add_argument("--byte-calib-tokens", default="116,101,115,115,101,114,97,33")
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--no-cross", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    calib = [int(x) for x in a.calib_tokens.split(",") if x.strip()]
    byte_calib = [int(x) for x in a.byte_calib_tokens.split(",") if x.strip()]
    _calib_state["tokens"] = calib
    evals = [s.strip() for s in a.evals.split(",") if s.strip()]
    byte_seqs = [int(x) for x in a.byte_seqs.split(",") if x.strip()]
    bpe_seqs = [int(x) for x in a.bpe_seqs.split(",") if x.strip()]
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)

    tz = B.load_tokenizer(Path(a.tokdir) / "tokenizer.json")
    print(f"[i8] W_QMAX={Q.W_QMAX} hard=True calib_tokens_bpe={calib} "
          f"calib_tokens_byte_native={byte_calib} "
          f"quantize.CALIB_PROMPT_at_import={getattr(Q, 'CALIB_PROMPT', None)}")
    if getattr(Q, "CALIB_PROMPT", None) != calib:
        print("[i8][warn] BPE pinned calib != quantize.CALIB_PROMPT at import; BPE model uses --calib-tokens")

    bpe_ckpt, byte_ckpt = Path(a.bpe_ckpt), Path(a.byte_ckpt)
    if not bpe_ckpt.exists():
        raise SystemExit(f"BPE int8 ckpt missing: {bpe_ckpt}")
    if byte_seqs and not byte_ckpt.exists():
        raise SystemExit(f"byte int8 ckpt missing: {byte_ckpt}")

    res = {
        "title": "BPE-int8 (v21) vs byte-int8 (v20 baseline) -- same-scale deploy-protocol bpb",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "quant": {
            "wqmax": 127, "grid": "int8", "hard": True,
            "q_ste_patch": "lower bound -8 -> -127 when denom=127 (diag_i8.py convention)",
            "calib_tokens_bpe": calib,
            "calib_tokens_byte_native": byte_calib,
            "calib_tokens_old_byte_prompt": OLD_BYTE_CALIB,
            "quantize_calib_prompt_at_import": getattr(Q, "CALIB_PROMPT", None),
            "note": "each ckpt loaded via train_distill.load_student(..., hard=True) and recalibrated on "
                    "ITS OWN tokenization of the same prompt text ('tessera!'): BPE [80,388,96,61,3], "
                    "byte [116,101,115,115,101,114,97,33]. Same-scale = same eval protocol/windows/"
                    "sigma rule, NOT the same calibration id sequence (byte model given BPE ids hits "
                    "untrained emb rows >=256 and collapses to ~21%; see sensitivity.byte_under_bpe_calib)",
        },
        "ckpts": {
            "bpe": {"path": str(bpe_ckpt), "sha256": _sha256(bpe_ckpt)},
            "byte": ({"path": str(byte_ckpt), "sha256": _sha256(byte_ckpt)}
                     if byte_ckpt.exists() else None),
        },
        "protocol": {
            "windows": "x=tok[i:i+seq], y=tok[i+1:i+seq+1], i=0,seq,...; n_win=(N-1)//seq",
            "ce": "mean F.cross_entropy(z/sigma_own, y); sigma_own on first 32 windows",
            "bpb": "byte: CE/ln2 ; BPE: CE/(ln2*avg_bytes_per_token)",
            "avg_bytes_per_token": "sum(len(token_bytes[y]))/n_tokens on the same byte text",
            "bootstrap": f"resample windows, n_boot={a.n_boot}",
        },
        "byte_seqs": byte_seqs,
        "bpe_seqs": bpe_seqs,
        "footnote": "Main-table byte baseline uses the byte model's NATIVE calibration ids "
                    "(b\"tessera!\" = [116,101,115,115,101,114,97,33]); BPE student uses the v21 pin "
                    "[80,388,96,61,3]. 'Same scale' = same eval protocol/windows/sigma rule, not the same "
                    "calibration id sequence. byte_under_bpe_calib (byte model fed BPE ids) is a documented "
                    "caution ONLY (old 21.36% / new 23.60% acc, bpb 4.50/4.41) and is NOT a main-table baseline.",
        "evals": {},
    }

    # ---- load nets: byte with its native byte calibration, BPE with pinned BPE ids ----
    t0 = time.perf_counter()
    _calib_state["tokens"] = byte_calib
    net_byte = TD.load_student(str(byte_ckpt), dev, hard=True) if byte_seqs else None
    _calib_state["tokens"] = calib
    net_bpe = TD.load_student(str(bpe_ckpt), dev, hard=True)
    print(f"[i8] loaded+recalibrated nets in {time.perf_counter() - t0:.1f}s")

    for ev in evals:
        raw_path, raw = EB.load_eval_raw(ev)
        btok = raw.astype(np.int64)
        blens = np.ones(256, dtype=np.float64)
        plens = np.asarray(B.token_byte_lens(tz), dtype=np.float64)
        tok_file = Path(a.tokdir) / ("eval_old_tokens.npy" if ev == "old" else "eval_new_tokens.npy")
        if tok_file.exists():
            ptok = np.load(tok_file).astype(np.int64)
        else:
            ptok = np.asarray(B.encode(raw, tz), dtype=np.int64)
        assert int(ptok.max()) < 512
        avgB = float(plens[ptok].sum() / ptok.size)
        print(f"[i8] eval={ev} bytes={raw.size} | bpe_tokens={ptok.size} avg_bytes_per_token={avgB:.4f}")
        rec = {
            "source": str(raw_path),
            "sha256": _sha256(raw_path),
            "bytes": int(raw.size),
            "bpe_tokens": int(ptok.size),
            "avg_bytes_per_token": round(avgB, 6),
            "byte": {}, "bpe": {},
        }
        for s in byte_seqs:
            r = EB.eval_stream(net_byte, btok, blens, s, dev, a.batch, n_boot=a.n_boot)
            rec["byte"][str(s)] = _clean(r)
            print(f"[i8][byte] eval={ev} seq={s:<3d} acc={r['acc_pct']:.3f}% CE={r['own']['ce_cal']:.4f} "
                  f"bpb={r['own']['bpb_cal']:.4f} sigma={r['sigma_own']:.1f} ({r['seconds']}s)")
        for s in bpe_seqs:
            r = EB.eval_stream(net_bpe, ptok, plens, s, dev, a.batch, n_boot=a.n_boot)
            rec["bpe"][str(s)] = _clean(r)
            print(f"[i8][bpe ] eval={ev} seq={s:<3d} acc={r['acc_pct']:.3f}% CE={r['own']['ce_cal']:.4f} "
                  f"bpb={r['own']['bpb_cal']:.4f} sigma={r['sigma_own']:.1f} avgB={r['avg_bytes_per_token']:.4f} "
                  f"({r['seconds']}s)")

        # ---- matched-context deltas (BPE seq -> byte reference) ----
        deltas = {}
        pairs = [(128, 128), (64, 128), (56, 128), (28, 64)]
        for pseq, bseq in pairs:
            if str(pseq) in rec["bpe"] and str(bseq) in rec["byte"]:
                d = _bpb_delta(rec["bpe"][str(pseq)], rec["byte"][str(bseq)])
                d["bpe_seq"] = pseq
                d["byte_seq"] = bseq
                d["match"] = "same tokens/window" if pseq == bseq else "matched byte context"
                deltas[f"bpe{pseq}_vs_byte{bseq}"] = d
        rec["deltas"] = deltas

        # ---- cross-sigma robustness (seq 128) ----
        if not a.no_cross and "128" in rec["byte"] and "128" in rec["bpe"]:
            sig_b = rec["byte"]["128"]["sigma_own"]
            sig_p = rec["bpe"]["128"]["sigma_own"]
            r1 = EB.eval_stream(net_bpe, ptok, plens, 128, dev, a.batch,
                                extra_temps={"byte_sigma": sig_b}, n_boot=a.n_boot)
            r2 = EB.eval_stream(net_byte, btok, blens, 128, dev, a.batch,
                                extra_temps={"bpe_sigma": sig_p}, n_boot=a.n_boot)
            rec["cross_sigma"] = {
                "bpe128_under_byte_sigma": round(r1["byte_sigma"]["bpb_cal"], 5),
                "bpe128_under_own_sigma": rec["bpe"]["128"]["own"]["bpb_cal"],
                "byte128_under_bpe_sigma": round(r2["bpe_sigma"]["bpb_cal"], 5),
                "byte128_under_own_sigma": rec["byte"]["128"]["own"]["bpb_cal"],
                "delta_under_byte_sigma": round(r1["byte_sigma"]["bpb_cal"] - rec["byte"]["128"]["own"]["bpb_cal"], 5),
                "delta_under_bpe_sigma": round(rec["bpe"]["128"]["own"]["bpb_cal"] - r2["bpe_sigma"]["bpb_cal"], 5),
            }
            print(f"[i8][cross] eval={ev} bpe@byteσ={r1['byte_sigma']['bpb_cal']:.4f} "
                  f"byte@bpeσ={r2['bpe_sigma']['bpb_cal']:.4f}")

        # ---- sensitivity: byte baseline calibrated with BPE-pin ids (WRONG tokenizer -> collapse) ----
        if (not a.no_sensitivity) and byte_seqs:
            _calib_state["tokens"] = list(calib)
            try:
                net_byte_pin = TD.load_student(str(byte_ckpt), dev, hard=True)
                r = EB.eval_stream(net_byte_pin, btok, blens, 128, dev, a.batch, n_boot=a.n_boot)
                rec["byte_under_bpe_calib"] = {
                    "calib_tokens": list(calib),
                    "native_calib_tokens": list(byte_calib),
                    "seq": 128,
                    "acc_pct": r["acc_pct"],
                    "ce_cal": r["own"]["ce_cal"],
                    "bpb_cal": r["own"]["bpb_cal"],
                    "bpb_vs_native": round(r["own"]["bpb_cal"] - rec["byte"]["128"]["own"]["bpb_cal"], 5),
                    "note": "byte model recalibrated with BPE ids (id 388 >= 256 hits untrained emb rows) "
                            "-- documents that calibration ids are tokenizer-specific",
                }
                print(f"[i8][sens] eval={ev} byte@BPE-pin seq128 acc={r['acc_pct']:.3f}% "
                      f"bpb={r['own']['bpb_cal']:.4f} (native calib: acc={rec['byte']['128']['acc_pct']:.3f}% "
                      f"bpb={rec['byte']['128']['own']['bpb_cal']:.4f})")
            finally:
                _calib_state["tokens"] = list(calib)

        res["evals"][ev] = rec

    # ---- int4 reference from 12/15 run ----
    try:
        ref = json.loads((REPO / "results" / "bpe" / "bpe_vs_byte.json").read_text(encoding="utf-8"))
        rows = ref.get("rows", [])

        def _row(label, ev, seq=128):
            return next((r for r in rows if r.get("label") == label and r.get("eval") == ev
                         and r.get("seq") == seq), None)

        int4 = {}
        for ev in evals:
            br, pr = _row("byte_v16", ev, 128), _row("bpe_student", ev, 128)
            if br is not None and pr is not None:
                int4[ev] = {
                    "bpe_int4_128": {"acc_pct": pr["acc_pct"], "ce_cal": pr["ce_cal"],
                                     "bpb_cal": pr["bpb_cal"]},
                    "byte_v16_128": {"acc_pct": br["acc_pct"], "ce_cal": br["ce_cal"],
                                     "bpb_cal": br["bpb_cal"]},
                    "delta_bpb": round(pr["bpb_cal"] - br["bpb_cal"], 5),
                    "note": "12/15 reference (script v1): BPE-int4 student (trained_bpe.npz) vs byte v16 "
                            "(trained_distill.npz), int4 grid + byte-prompt calibration, own sigma",
                }
        res["int4_reference"] = int4
    except Exception as e:  # noqa: BLE001
        res["int4_reference"] = {"error": repr(e)}

    # ---- generation samples (greedy) ----
    if not a.skip_gen:
        tzok = Path(a.tokdir) / "tokenizer.json"
        tz2 = B.load_tokenizer(tzok)
        gen = {"prompts": [p.decode("utf-8") for p in E.PROMPTS], "bpe_int8": [], "byte_int8": []}
        for p in E.PROMPTS:
            g, tids = E._gen_bpe(net_bpe, tz2, p, max_bytes=250, ctx=128)
            gen["bpe_int8"].append({"prompt": p.decode("utf-8", "replace"),
                                    "text": g.decode("utf-8", "replace"),
                                    "bytes": len(g), "tokens": len(tids),
                                    "token_ids": tids[:40],
                                    "stopped_eos": bool(tids and tids[-1] == tz2["eos_id"])})
            gb = E._gen_byte(net_byte, p, max_bytes=250, ctx=128)
            gen["byte_int8"].append({"prompt": p.decode("utf-8", "replace"), "ctx": 128,
                                     "text": gb.decode("utf-8", "replace"), "bytes": len(gb)})
            print(f"[i8][gen] prompt={p.decode()!r}\n  BPE-int8 : {g.decode('utf-8', 'replace')!r}\n"
                  f"  byte-int8: {gb.decode('utf-8', 'replace')!r}")
        res["gen"] = gen

    # ---- headline summary ----
    summ = {}
    for ev in evals:
        e = res["evals"][ev]
        if "128" in e["byte"] and "128" in e["bpe"]:
            d128 = e["deltas"].get("bpe128_vs_byte128", {})
            summ[ev] = {
                "byte_int8_128": {"acc_pct": e["byte"]["128"]["acc_pct"],
                                  "ce_cal": e["byte"]["128"]["own"]["ce_cal"],
                                  "bpb_cal": e["byte"]["128"]["own"]["bpb_cal"]},
                "bpe_int8_128": {"acc_pct": e["bpe"]["128"]["acc_pct"],
                                 "ce_cal": e["bpe"]["128"]["own"]["ce_cal"],
                                 "bpb_cal": e["bpe"]["128"]["own"]["bpb_cal"],
                                 "avg_bytes_per_token": e["bpe"]["128"]["avg_bytes_per_token"]},
                "delta_bpb_128": d128.get("bpb_delta"),
                "delta_bpb_64_vs_128": e["deltas"].get("bpe64_vs_byte128", {}).get("bpb_delta"),
            }
    res["summary"] = summ

    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[i8] wrote {out_path}")
    print("[i8-summary] " + json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
