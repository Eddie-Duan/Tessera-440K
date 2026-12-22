# -*- coding: utf-8 -*-
"""own-σ bpb 口径审计：v33 vs v34 在固定/最优温度下的 bpb 对比（12/22 22:36）。

背景：eval_bpe_i8 的 own-σ bpb 用逐模型 σ=mean std(logits) 做归一，σ 对 logit 形状敏感
（arch_posthoc 发现不重训的单调变形就能把 own-σ bpb 改 0.05–0.13）。v34 的 bpb 增益
（−0.0297/−0.0477）可能部分来自 σ 36804 vs 38107 的校准效应。本脚本对两模型在
同一套绝对温度网格（τ = T/σ_own ∈ [0.55, 1.10]）下重新算 bpb=CE(z/T)，比较：
  - 各自最优温度 T* 的 bpb（NLL 能力上界）
  - 固定归一温度 τ（如 0.8/1.0）下的 bpb
  - acc（argmax，温度不变）作能力锚。

用法（驱动，自己起两个子进程切 env）：
  python -X utf8 results/exp/_audit_temp.py            # 跑 v33+v34 并合并
  python -X utf8 results/exp/_audit_temp.py --model v33 # 子进程模式
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"

TAUS = [0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.30, 1.40, 1.50, 1.60, 1.70, 1.80, 2.00, 2.20, 2.50, 3.00]
MODELS = {
    "v33": {"ckpt": BPE / "trained_bpe_i8_l4f104.npz", "q15": "0", "calib_long": "0"},
    "v34": {"ckpt": BPE / "trained_bpe_i8_q15clong.npz", "q15": "1", "calib_long": "1"},
}


def worker(model: str):
    import numpy as np
    import torch

    sys.path.insert(0, str(TOOLS))
    sys.path.insert(0, str(BPE))
    import quantize as Q
    import train as T
    import train_distill as TD

    Q.W_QMAX = 127
    _orig_q_ste = T.q_ste

    def q_ste_i8(p, denom, qmin):
        if int(denom) == 127 and int(qmin) == -8:
            qmin = -127
        return _orig_q_ste(p, denom, qmin)

    T.q_ste = q_ste_i8
    for _m in (TD,):
        if hasattr(_m, "q_ste"):
            _m.q_ste = q_ste_i8

    DEFAULT_CALIB = [80, 388, 96, 61, 3]
    long_toks = TD.load_tokens()[100000:100128].tolist()
    calib = DEFAULT_CALIB if model == "v33" else long_toks

    _calib_state = {"tokens": list(calib)}
    _orig_calibrate = Q.calibrate

    def calibrate_pinned(weights, luts, tokens=None):
        tok = _calib_state["tokens"] if tokens is None else tokens
        return _orig_calibrate(weights, luts, tokens=tok)

    Q.calibrate = calibrate_pinned

    import eval_bpe as EB
    import eval_v2 as EV
    import bpe as B
    # 注意：import eval_bpe_i8 会把它自己的 calibrate_pinned 装到 Q.calibrate 上，
    # 读的是它自己的 _calib_state —— 必须以它为准来设 calib（否则长标定不生效）。
    import eval_bpe_i8 as E8
    _clean = E8._clean

    dev = EV.pick_device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = MODELS[model]["ckpt"]
    t0 = __import__("time").perf_counter()
    E8._calib_state["tokens"] = list(calib)
    net = TD.load_student(str(ckpt), dev, hard=True)
    print(f"[audit] {model}: loaded {ckpt.name} ({__import__('time').perf_counter()-t0:.1f}s) calib_len={len(calib)}", flush=True)

    tz = B.load_tokenizer(BPE / "tokenizer.json")
    plens = np.asarray(B.token_byte_lens(tz), dtype=np.float64)
    out = {"model": model, "ckpt": str(ckpt), "calib_len": len(calib), "taus": TAUS, "evals": {}}
    for ev in ("old", "new"):
        raw_path, raw = EB.load_eval_raw(ev)
        tok_file = BPE / ("eval_old_tokens.npy" if ev == "old" else "eval_new_tokens.npy")
        ptok = np.load(tok_file).astype(np.int64)
        x, y = EB.make_windows_int(ptok, 128)
        sigma, sigma_raw = EV.measure_temp(net, x, 128, dev, 32)
        print(f"[audit] {model} ev={ev}: sigma_own={sigma:.1f} sigma_raw={sigma_raw:.1f} windows={x.shape[0]}", flush=True)
        extra = {f"tau{t:.2f}": float(sigma) / float(t) for t in TAUS}
        r = EB.eval_stream(net, ptok, plens, 128, dev, 32, extra_temps=extra, n_boot=100)
        d = {"sigma_own": r["sigma_own"], "sigma_raw": r["sigma_raw"], "acc_pct": r["acc_pct"],
             "acc_ci_pct": r["acc_ci_pct"], "bpb": {}, "bpb_ci": {}}
        for t in TAUS:
            k = f"tau{t:.2f}"
            d["bpb"][k] = r[k]["bpb_cal"]
            d["bpb_ci"][k] = r[k]["bpb_cal_ci"]
        best_k = min(d["bpb"], key=lambda k: d["bpb"][k])
        d["best_tau"] = float(best_k.replace("tau", ""))
        d["best_bpb"] = d["bpb"][best_k]
        d["best_bpb_ci"] = d["bpb_ci"][best_k]
        out["evals"][ev] = d
        print(f"[audit] {model} ev={ev}: acc={r['acc_pct']:.3f}% best_tau={d['best_tau']:.2f} "
              f"best_bpb={d['best_bpb']:.5f} own_bpb={d['bpb']['tau1.00']:.5f}", flush=True)

    p = HERE / f"audit_temp_{model}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[audit] wrote {p}", flush=True)


def driver():
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    for m in ("v33", "v34"):
        e = dict(env)
        e.update(TESS_LAYERS="4", TESS_FFN="104", TESS_Q15=MODELS[m]["q15"],
                 TESS_CALIB_LONG=MODELS[m]["calib_long"])
        subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--model", m],
                       env=e, check=True)
    res = {m: json.loads((HERE / f"audit_temp_{m}.json").read_text(encoding="utf-8")) for m in ("v33", "v34")}
    merged = {"taus": TAUS,
              "old": {f"tau{t:.2f}": {"v33": res["v33"]["evals"]["old"]["bpb"][f"tau{t:.2f}"],
                                       "v34": res["v34"]["evals"]["old"]["bpb"][f"tau{t:.2f}"]} for t in TAUS},
              "new": {f"tau{t:.2f}": {"v33": res["v33"]["evals"]["new"]["bpb"][f"tau{t:.2f}"],
                                       "v34": res["v34"]["evals"]["new"]["bpb"][f"tau{t:.2f}"]} for t in TAUS},
              "acc": {"old": {"v33": res["v33"]["evals"]["old"]["acc_pct"], "v34": res["v34"]["evals"]["old"]["acc_pct"]},
                      "new": {"v33": res["v33"]["evals"]["new"]["acc_pct"], "v34": res["v34"]["evals"]["new"]["acc_pct"]}},
              "sigma_own": {"old": {"v33": res["v33"]["evals"]["old"]["sigma_own"], "v34": res["v34"]["evals"]["old"]["sigma_own"]},
                            "new": {"v33": res["v33"]["evals"]["new"]["sigma_own"], "v34": res["v34"]["evals"]["new"]["sigma_own"]}}}
    (HERE / "audit_temp.json").write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    print("tau    old_v33   old_v34   Δold      new_v33   new_v34   Δnew")
    for t in TAUS:
        k = f"tau{t:.2f}"
        o = merged["old"][k]; n = merged["new"][k]
        print(f"{t:.2f}   {o['v33']:.5f}   {o['v34']:.5f}   {o['v34']-o['v33']:+.5f}   "
              f"{n['v33']:.5f}   {n['v34']:.5f}   {n['v34']-n['v33']:+.5f}")
    print("sigma_own:", merged["sigma_own"])
    print("acc:", merged["acc"])
    print("wrote", HERE / "audit_temp.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", choices=["", "v33", "v34"])
    a = ap.parse_args()
    if a.model:
        worker(a.model)
    else:
        driver()
