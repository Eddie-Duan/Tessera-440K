# -*- coding: utf-8 -*-
"""A 组训练：L4F104 30k（长标定 / q15+长标定），与 v30 同配方 (lr 3e-4, warmup 500, seed 20261210)。

用法：
  python -u results/exp/_run_abc_train.py --mode clong     # 长标定 30k
  python -u results/exp/_run_abc_train.py --mode q15clong  # q15 尾数 + 长标定 30k

长标定 = 标定 token 用自然文本 128-token 窗 TD.load_tokens()[100000:100128]（同 _ablate_struct calib_long）。
q15 = Q.row_tables 替换为 _ablate_fp._q15_row_tables（MUL 15-bit、shq+8 → 7+shq = 15+SH）。
评测：进程内 eval_ckpt（hard net，eval_bpe_i8 同口径 old_100k/new_1m 配对 CI）。
输出：tools/tessera/bpe/trained_bpe_i8_<tag>.npz；results/exp/abc_train_<tag>.json。
"""
import argparse
import json
import os
import pathlib
import sys
import time

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
EXP = REPO / "results" / "exp"
BPE = REPO / "tools" / "tessera" / "bpe"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(BPE))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import torch  # noqa: E402
import _ablate_fp as AF  # noqa: E402  (先导入：装好 W_QMAX=127 / STE / 标定钩子)
import train_distill as TD  # noqa: E402
import exp_bpe as EX  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["clong", "q15clong"])
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--tag", default="", help="输出 tag（默认 = mode）")
    ap.add_argument("--ema", default="", help="EMA 衰减（如 0.997）")
    ap.add_argument("--swa-last", default="", help="SWA 最后 n 步（如 1500）")
    ap.add_argument("--save-last", type=int, default=0)
    a = ap.parse_args()

    tag = a.tag or a.mode
    ckpt = pathlib.Path(a.out) if a.out else BPE / f"trained_bpe_i8_{tag}.npz"
    out_json = pathlib.Path(a.json) if a.json else EXP / f"abc_train_{tag}.json"

    long_toks = TD.load_tokens()[100000:100128].tolist()
    if "q15" in a.mode:
        import quantize as Q
        Q.row_tables = AF._q15_row_tables
    calib = AF.M.pin_calib(long_toks)
    EX.install(BPE)
    print(f"[abc] mode={tag} seed={a.seed} steps={a.steps} lr={a.lr} calib_len={len(calib)}", flush=True)

    ns = EX.base_args(steps=a.steps, seq=128, batch=32, lr=a.lr, warmup=500,
                      recal=250, val_every=500, init="", out=str(ckpt),
                      teacher=str(BPE / "teacher_bpe.npz"), T=1.0, alpha=0.5,
                      phase="float", sanitize=1, seed=a.seed, device="cuda")
    ns.ema = a.ema
    ns.swa_last = a.swa_last
    ns.save_last = a.save_last
    t0 = time.perf_counter()
    meta, net = TD.run_distill(ns)
    meta = dict(meta) if isinstance(meta, dict) else {"meta": str(meta)}
    meta["seconds_this_run"] = round(time.perf_counter() - t0, 1)
    print(f"[abc] train done wall={meta['seconds_this_run']}s ckpt={ckpt}", flush=True)
    del net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev = AF.eval_ckpt(ckpt, dev, n_boot=2000)
    avg_evals = {}
    for it in (meta.get("avg_ckpts") or []):
        p = pathlib.Path(it["path"])
        if p.exists():
            k = f"{it['kind']}:{it['param']}"
            print(f"[abc] eval avg {k} ({p.name}) ...", flush=True)
            avg_evals[k] = AF.eval_ckpt(p, dev, n_boot=2000)
    rec = {"mode": tag, "seed": a.seed, "steps": a.steps, "lr": a.lr,
           "calib_len": len(calib), "ckpt": str(ckpt), "ckpt_sha256": AF._sha(ckpt),
           "meta": meta, "eval": ev, "avg_evals": avg_evals,
           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    out_json.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[abc] wrote {out_json.name}", flush=True)


if __name__ == "__main__":
    main()
