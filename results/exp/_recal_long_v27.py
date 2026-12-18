# -*- coding: utf-8 -*-
"""P0 归因：把 v27 权重的 SH/表 用「128-token 长序列」重标定（不改权重、不训练），
看部署口径 val loss 是否变好；并打印新表在长序列下的闭合度（gain*rowmax / 127）。"""
import sys, os, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "tessera"))
sys.path.insert(0, str(ROOT / "tools" / "tessera" / "bpe"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import quantize as Q  # noqa: E402
import train as T  # noqa: E402
import ref_int as R  # noqa: E402

Q.W_QMAX = 127
_o = T.q_ste
T.q_ste = lambda p, d, q: _o(p, d, -127 if (d == 127 and q == -8) else q)  # noqa: E731

import exp_bpe as E  # noqa: E402

TD = E.TD
tokdir = ROOT / "tools" / "tessera" / "bpe"
E.install(tokdir)
dev = torch.device("cuda")
tok = TD.load_tokens()
va = tok[-TD.N_VAL:]
va_b = list(TD.batches(va, 128, 32, 24, 1234))
net = TD.load_student(str(tokdir / "trained_bpe_i8_v27.npz"), dev, hard=True)
lscale = TD.measure_scale(net, va_b[0][0].to(dev))


def ev(tag, nb8=8, nbfull=24):
    v8l, v8a = T.val_eval(net, va, 128, va_b[:nb8], dev, lscale)
    vfl, vfa = T.val_eval(net, va, 128, va_b[:nbfull], dev, lscale)
    print(f"[{tag}] val8 {v8l:.4f}/{v8a * 100:.2f}%  full {vfl:.4f}/{vfa * 100:.2f}%", flush=True)


with torch.no_grad():
    ev("baseline(deployed 5-tok tables)")
    w = TD.int_weights_cpu(net)
    luts = R.default_luts()
    # 标定序列：训练流前 128 token（真实训练分布）；另测 val 前 128 token（防过拟合）
    cands = [("long-train128", tok[:128].tolist()),
             ("long-val128", va[:128].tolist())]
    for name, toks in cands:
        t0 = time.time()
        sh, maxabs, passes, extra, tables = Q.calibrate(w, luts, tokens=toks)
        print(f"[{name}] calib {time.time() - t0:.1f}s passes={passes} extra={extra} "
              f"SH_ADD_L0={sh['SH_ADD_L0']} SH_DOWN_L0={sh['SH_DOWN_L0']} SH_WQ_L0={sh['SH_WQ_L0']}", flush=True)
        net.set_calib(sh, tables)
        ev(name)
        net.set_calib({k: 0 for k in R.SH_KEYS}, {})
