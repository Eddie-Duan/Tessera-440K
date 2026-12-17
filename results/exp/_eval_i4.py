# -*- coding: utf-8 -*-
"""int4-per-row 模型的评估（容量线探针用；与 eval_bpe_i8 同口径、只评 BPE old/new seq128）。

- 权重格点：除 emb/γ 外 **per-row int4**（denom=7, qmin=-8；每输出行 amax/7），
  emb 保持 int8 per-tensor、γ int8 —— 与 results/exp/_qat_i4_probe.py 的硬口径一致。
- 数据/窗口/σ/CI 全部复用 eval_bpe（eval_stream），与 v27 对照（bpe 2.6793/17.101、2.5695/20.143）。
- 只把结果写到 results/exp/eval_i4.json（不覆盖 v27 的 json）。
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "tessera"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "bpe"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import ref_int as R  # noqa: E402
import train as T  # noqa: E402
import quantize as Q  # noqa: E402
import train_distill as TD  # noqa: E402
import bpe as B  # noqa: E402
import eval_bpe as EB  # noqa: E402
import eval_bpe_i8  # noqa: E402,F401  (set_grid-agnostic; ensures the standard patches/imports)


def q_ste_rows(p, denom=7, qmin=-8):
    amax = p.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    t = p / (amax / float(denom))
    q = torch.clamp(torch.round(t), qmin, denom)
    return q + (t - t.detach())


def _int_tensor_i4(self, name):
    if R.is_gamma(name):
        return T.q_gamma(self.W(name))
    if name == "emb":
        return T.q_ste(self.emb, 127, -127)
    return q_ste_rows(self.W(name), 7, -8)


T.TessNet.int_tensor = _int_tensor_i4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(TOOLS / "bpe" / "trained_bpe_i4_qat.npz"))
    ap.add_argument("--out", default=str(ROOT / "results" / "exp" / "eval_i4.json"))
    ap.add_argument("--tokdir", default=str(TOOLS / "bpe"))
    ap.add_argument("--seqs", default="128")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device
    tz = B.load_tokenizer(Path(a.tokdir) / "tokenizer.json")
    plens = np.asarray(B.token_byte_lens(tz), dtype=np.float64)
    t0 = time.perf_counter()
    net = TD.load_student(a.ckpt, dev, hard=True)
    print(f"[i4] loaded+recalibrated in {time.perf_counter() - t0:.1f}s "
          f"(per-row int4 weights, emb int8)", flush=True)
    out = {"ckpt": Path(a.ckpt).name, "grid": "per-row int4 (denom=7,qmin=-8) lin weights; emb int8; gamma int8",
           "hard": True, "evals": {}}
    for ev in ("old", "new"):
        raw_path, raw = EB.load_eval_raw(ev)
        tf = Path(a.tokdir) / ("eval_old_tokens.npy" if ev == "old" else "eval_new_tokens.npy")
        ptok = np.load(tf).astype(np.int64) if tf.exists() else np.asarray(B.encode(raw, tz), dtype=np.int64)
        rec = {"source": str(raw_path), "bytes": int(raw.size), "bpe_tokens": int(ptok.size), "long": {}}
        for s in [int(x) for x in a.seqs.split(",")]:
            r = EB.eval_stream(net, ptok, plens, s, dev, a.batch, n_boot=a.n_boot)
            rec["long"][str(s)] = r
            print(f"[i4] eval={ev} seq={s} acc={r['acc_pct']:.3f}% "
                  f"CE={r['own']['ce_cal']:.4f} bpb={r['own']['bpb_cal']:.4f} "
                  f"bpbCI={r['own']['bpb_cal_ci']} accCI={r['acc_ci_pct']} "
                  f"sigma={r['sigma_own']:.1f} ({r['seconds']}s)", flush=True)
        out["evals"][ev] = rec
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[i4] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
