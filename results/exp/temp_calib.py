"""采样温度标定核对：用 RTL 采样公式（d=(max-lg)>>shift, e=EXP_LUT[d]）对比 v16 与候选权重

用法: python results/exp/temp_calib.py <npz> [<npz2> ...]
输出每个 ckpt 在 prompt zzzzzzzz / First:\\n\\n 上 24 步的 logit std / top1 / 熵 / P(id>=256)
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "tessera"))
import quantize  # noqa: E402
import ref_int as R  # noqa: E402

EXP = np.array([int(round(128.0 * math.exp(-d / 4.0))) for d in range(32)], dtype=np.int64)


def rtl_probs(lg, shift):
    lg = np.asarray(lg, dtype=np.int64)
    mb = int(lg.max())
    d = np.clip((mb - lg) >> shift, 0, 31)
    e = EXP[d]
    return e / e.sum()


def stats(npz, prompts, n=24):
    quantize.TRAINED = Path(npz)
    q = quantize.main()
    mul = {k: v[0] for k, v in q["tables"].items()}
    shq = {k: v[1] for k, v in q["tables"].items()}
    m = R.Tessera(q["weights"], q["luts"], q["sh"], mul, shq)
    out = {"npz": Path(npz).name, "extra": q["extra"], "sh_add": q["sh"]["SH_ADD_L0"]}
    for name, prompt in prompts.items():
        m.reset()
        steps = m.forward(list(prompt), n_steps=n - 1)
        stds, t1, ent, oov = [], {11: [], 12: []}, {11: [], 12: []}, {11: [], 12: []}
        for lg, _am in steps:
            a = np.asarray(lg, dtype=np.float64)
            z = a - a.mean()
            stds.append(float(z.std()))
            for s in (11, 12):
                p = rtl_probs(lg, s)
                t1[s].append(float(p.max()))
                ent[s].append(float(-(p * np.log(p + 1e-30)).sum()))
                oov[s].append(float(p[256:].sum()))
        out[name] = {
            "logit_std": round(float(np.mean(stds)), 1),
            "top1": {s: round(float(np.mean(t1[s])), 3) for s in (11, 12)},
            "entropy": {s: round(float(np.mean(ent[s])), 3) for s in (11, 12)},
            "p_vocab_ge256": {s: round(float(np.mean(oov[s])), 3) for s in (11, 12)},
        }
    return out


def main(argv):
    prompts = {"zzzzzzzz": [122] * 8, "FirstNL": list(b"First:\n\n")}
    for a in argv:
        print(stats(a, prompts))


if __name__ == "__main__":
    main(sys.argv[1:])
