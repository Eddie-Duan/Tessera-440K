# -*- coding: utf-8 -*-
"""Collect eval_bpe.py outputs -> results/bpe/bpe_vs_byte.json + markdown table.

Usage: python tools/tessera/bpe/make_summary.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
RES = REPO / "results" / "bpe"
LN2 = math.log(2.0)

# byte baseline recorded by eval_v2 leaderboard (cross-check)
LEADERBOARD = {
    ("old", 64): {"acc": 43.859, "ce": 2.5105, "bpb": 3.6219},
    ("old", 128): {"acc": 42.784, "ce": 2.5431, "bpb": 3.6689},
    ("new", 64): {"acc": 44.289, "ce": 2.4681, "bpb": 3.5608},
    ("new", 128): {"acc": 43.264, "ce": 2.5059, "bpb": 3.6152},
}


def main():
    rows, deltas, byte_rows = [], [], {}
    files = sorted(RES.glob("eval_old_seq*.json")) + sorted(RES.glob("eval_new_seq*.json"))
    if not files:
        raise SystemExit("no eval_*.json")
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        ev = r["eval"]
        for k, b in r["byte_baseline"].items():
            s = int(k[3:])
            key = (ev, s)
            if key in byte_rows:
                continue
            byte_rows[key] = {
                "label": "byte_v16", "eval": ev, "seq": s,
                "ce_cal": b["own"]["ce_cal"], "bpb_cal": b["own"]["bpb_cal"],
                "avg_bytes_per_token": 1.0,
                "n_tokens": b["n_tokens"], "n_windows": b["n_windows"],
                "temp_own": b["sigma_own"],
                "acc_pct": b["acc_pct"],
                "note": "byte baseline: tools/tessera/trained_distill.npz (v16, deploy hard=True), "
                        "eval_bpe.py same protocol; if the same (eval,seq) was measured by the "
                        "eval agent it is identical.",
            }
        bpe = r["bpe"]
        ref = r["ref_seq"]
        br = r["byte_baseline"][f"seq{ref}"]
        row = {
            "label": "bpe_student", "eval": ev, "seq": r["seq"],
            "ce_cal": bpe["own"]["ce_cal"], "bpb_cal": bpe["own"]["bpb_cal"],
            "avg_bytes_per_token": bpe["avg_bytes_per_token"],
            "n_tokens": bpe["n_tokens"], "n_windows": bpe["n_windows"],
            "temp_own": bpe["sigma_own"],
            "acc_pct": bpe["acc_pct"],
            "target_bytes": bpe["target_bytes"],
            "note": f"BPE student: tools/tessera/bpe/trained_bpe.npz (best ckpt, val loss 4.2864 @ step 10500); "
                    f"byte ref seq={ref}; avg_bytes_per_token = target_bytes/n_tokens "
                    f"= {bpe['target_bytes']}/{bpe['n_tokens']}; same as tokenizer.",
        }
        if "x_byte_sigma" in bpe:
            row["bpb_under_byte_sigma"] = bpe["x_byte_sigma"]["bpb_cal"]
            row["ce_under_byte_sigma"] = bpe["x_byte_sigma"]["ce_cal"]
        if "byte_under_bpe_sigma" in r:
            row["byte_ref_bpb_under_bpe_sigma"] = r["byte_under_bpe_sigma"]["bpb_cal"]
            row["byte_ref_ce_under_bpe_sigma"] = r["byte_under_bpe_sigma"]["ce_cal"]
        rows.append(row)
        d = r["delta_own"]
        deltas.append({
            "eval": ev, "bpe_seq": r["seq"], "byte_seq": ref,
            "bpb_byte": br["own"]["bpb_cal"], "bpb_bpe": bpe["own"]["bpb_cal"],
            "delta_bpb": d["bpb_byte_over_bpe"],
            "relative_pct": d["relative_improvement_pct"],
            "verdict": d["verdict_vs_threshold"],
            "matched_byte_context": (r["seq"] != ref),
            "note": r["delta_own"]["note"],
        })

    out = {
        "protocol": "eval-v2: full non-overlapping windows; x=tok[i:i+seq], y=tok[i+1:i+seq+1], i=0,seq,...; "
                    "per-token z=lg-mean(lg); sigma=mean z.std(-1) on first 32 windows; "
                    "CE_cal=mean F.cross_entropy(z/sigma,y); acc=mean(argmax==y); EOS counted; "
                    "bpb=CE_cal/(ln2*avg_bytes_per_token); avg_bytes_per_token=target_bytes/n_tokens "
                    "(BPE: sum len(token_bytes[y])/n_tok; byte: 1). Own-sigma is primary; cross-sigma is robustness.",
        "comparability": "Cross-tokenizer rows use each model's OWN sigma (same fixed-temp protocol). "
                         "Robustness passes: BPE evaluated under byte v16's sigma and byte v16 under BPE's sigma "
                         "(old/new seq128 rows). Same model family/protocol as results/eval_v2/leaderboard.md; "
                         "byte rows reproduce the leaderboard exactly.",
        "threshold_delta_bpb": 0.05,
        "rows": [byte_rows[k] for k in sorted(byte_rows)] + rows,
        "deltas": deltas,
        "leaderboard_crosscheck": {
            f"{ev}_seq{s}": {
                "leaderboard": v,
                "ours": (byte_rows.get((ev, s)) or {}).get("bpb_cal"),
                "match": abs((byte_rows.get((ev, s)) or {}).get("bpb_cal", -9) - v["bpb"]) < 6e-4,
            }
            for (ev, s), v in LEADERBOARD.items() if (ev, s) in byte_rows
        },
    }
    (RES / "bpe_vs_byte.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", RES / "bpe_vs_byte.json")
    print("\n| eval | seq | model | acc% | CE_cal | avgB/tok | bpb | n_win | n_tok | sigma |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in out["rows"]:
        print(f"| {r['eval']} | {r['seq']} | {r['label']} | {r['acc_pct']:.2f} | {r['ce_cal']:.4f} | "
              f"{r['avg_bytes_per_token']:.3f} | {r['bpb_cal']:.4f} | {r['n_windows']} | {r['n_tokens']:,} | {r['temp_own']:.0f} |")
    print("\n| eval | BPE seq | byte ref seq | byte bpb | BPE bpb | delta bpb | rel% | matched-byte-ctx |")
    print("|---|---|---|---|---|---|---|---|")
    for d in out["deltas"]:
        print(f"| {d['eval']} | {d['bpe_seq']} | {d['byte_seq']} | {d['bpb_byte']:.4f} | {d['bpb_bpe']:.4f} | "
              f"{d['delta_bpb']:+.4f} | {d['relative_pct']:+.2f} | {d['matched_byte_context']} |")
    print("\nleaderboard crosscheck:", json.dumps(out["leaderboard_crosscheck"]))


if __name__ == "__main__":
    main()
