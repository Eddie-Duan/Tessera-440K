# -*- coding: utf-8 -*-
"""_qat_diag.py — 诊断 hard=True (部署口径) 反传：NaN/inf 来自哪、梯度尺度 vs hard=False."""
import sys, math
import numpy as np
import torch
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent.parent / "tools" / "tessera"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "bpe"))

import quantize as Q  # noqa: E402
import train as T  # noqa: E402

Q.W_QMAX = 127
_orig_q_ste = T.q_ste


def _q_ste_i8(p, denom, qmin):
    if denom == 127 and qmin == -8:
        qmin = -127
    return _orig_q_ste(p, denom, qmin)


T.q_ste = _q_ste_i8

import ref_int as R  # noqa: E402

CAL = [80, 388, 96, 61, 3]
CKPT = TOOLS / "bpe" / "trained_bpe_i8_v27.npz"
TOK = np.load(TOOLS / "bpe" / "train_tokens.npy")
luts = R.default_luts()


def build(hard, dev):
    net = T.TessNet(hard=hard, seed=0).to(dev)
    sd = np.load(CKPT)
    with torch.no_grad():
        net.emb.copy_(torch.tensor(sd["emb"]))
        for name, _o, _r, _c in R.LAYOUT:
            if name == "emb":
                continue
            net.W(name).copy_(torch.tensor(sd[name]))
    w = net.int_weights()
    sh, _ma, _p, extra, tables = Q.calibrate(w, luts, tokens=CAL)
    net.set_calib(sh, tables)
    return net, extra


def main():
    dev = torch.device("cuda")
    torch.manual_seed(0)
    x = torch.tensor(np.stack([TOK[i * 128:(i + 1) * 128] for i in range(32)]), dtype=torch.long).to(dev)
    y = torch.tensor(np.stack([TOK[i * 128 + 1:(i + 1) * 128 + 1] for i in range(32)]), dtype=torch.long).to(dev)
    out = {}
    for hard in (False, True):
        net, extra = build(hard, dev)
        lg = net(x)
        ls = max(float((lg - lg.mean(-1, keepdim=True)).detach().std(-1).mean()), 1.0)
        loss = T._normed_ce(lg, y, ls)
        loss.backward()
        g = {}
        for n, p in net.named_parameters():
            if p.grad is None:
                g[n] = (0.0, 0)
                continue
            gv = p.grad.detach()
            g[n] = (float(gv.norm()), int((~torch.isfinite(gv)).sum()))
        out[hard] = dict(loss=float(loss.detach()), lscale=ls, grads=g)
        print(f"[hard={hard}] loss={out[hard]['loss']:.4f} lscale={ls:.1f} extra={extra}", flush=True)
        print(f"  {'param':16s} {'norm':>12s} {'nonfinite':>6s}", flush=True)
        for n, (nm, nf) in g.items():
            print(f"  {n:16s} {nm:12.3e} {nf:6d}", flush=True)
    print("\n=== ratio hard/soft (grad norm) ===", flush=True)
    for n in out[False]["grads"]:
        gf, nf = out[False]["grads"][n]
        gh, nh = out[True]["grads"][n]
        r = (gh / gf) if gf > 0 else float("inf")
        print(f"  {n:16s} soft={gf:10.3e} hard={gh:10.3e} ratio={r:9.3e}  nonfinite_soft={nf} hard={nh}", flush=True)


if __name__ == "__main__":
    main()

