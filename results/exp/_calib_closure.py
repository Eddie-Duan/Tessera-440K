# -*- coding: utf-8 -*-
"""P0 归因：部署 per-row 表（MUL/SH）是否「闭合」——对每个有表的张量，算
  ratio_row = gain_row * rowmax|y32|  （校准正确时应 ≈127）
  以及实际饱和率。若 ratio ≫ 127 → 表是「旧幅值」定的（标定 6 趟没收敛 / 换表后幅值又涨）。
"""
import sys, os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "tessera"))
import train as T
import ref_int as R

torch.set_num_threads(4)
ckpt = os.path.join(ROOT, "tools", "tessera", "bpe", "trained_bpe_i8_v27.npz")
tok = T.load_tokens()
va = tok[-100_000:]
vb = list(T.make_batches(va, 128, 32, 2, seed=1234))
net, info = T.load_net_from_npz(ckpt, hard=True)
net.eval()
CAL = [80, 388, 96, 61, 3]

TABLE_NAMES = ["L0.wq", "L0.wk", "L0.wv", "L0.wo", "L0.gate", "L0.up", "L0.down",
               "L1.wq", "L1.wk", "L1.wv", "L1.wo", "L1.gate", "L1.up", "L1.down"]


def run(x):
    """返回 {name: (gain, y32)}；gain 是 per-row 表增益 (mul/2^(7+shq))"""
    out = {}

    def rec(name, y32):
        if name in net.mul:
            g = (net.mul[name].float() / (2.0 ** (7 + net.shq[name].float()))).cpu().numpy()
        else:
            g = None
        out[name] = (g, y32.detach().float().cpu().numpy())

    emb = net.int_emb()
    X = net.rs.sat8(emb[x])
    for layer in range(R.L):
        p = f"L{layer}"
        xn = net.norm(X, T.q_gamma(net.W(f"{p}.g1")), tag=f"1_{p}")
        q = net.lin(xn, f"{p}.wq", f"SH_WQ_L{layer}"); rec(f"{p}.wq", xn @ net.int_tensor(f"{p}.wq").t())
        k = net.lin(xn, f"{p}.wk", f"SH_WK_L{layer}"); rec(f"{p}.wk", xn @ net.int_tensor(f"{p}.wk").t())
        v = net.lin(xn, f"{p}.wv", f"SH_WV_L{layer}"); rec(f"{p}.wv", xn @ net.int_tensor(f"{p}.wv").t())
        qr = net.rope(q, R.H); kr = net.rope(k, R.KVH)
        Bn, Tn, _ = qr.shape
        qh = qr.reshape(Bn, Tn, R.H, R.HD).transpose(1, 2)
        kh = kr.reshape(Bn, Tn, R.KVH, R.HD).transpose(1, 2)
        vh = v.reshape(Bn, Tn, R.KVH, R.HD).transpose(1, 2)
        kh = kh.repeat_interleave(R.QPG, dim=1); vh = vh.repeat_interleave(R.QPG, dim=1)
        s = net.rs.sat8(net.rs.shift(qh @ kh.transpose(-1, -2), R.SCORE_SH))
        mask = torch.triu(torch.ones(Tn, Tn, dtype=torch.bool, device=s.device), diagonal=1)
        s = s.masked_fill(mask, float("-inf"))
        m = s.max(dim=-1, keepdim=True).values
        d = torch.clamp(m - s, max=31.0)
        e = net.exp_lut[d.long()]
        S = e.sum(-1, keepdim=True)
        Rr = torch.div(torch.full_like(S, 1 << 30), S, rounding_mode="floor")
        ph = net.rs.sat8(torch.div(e * Rr, 1 << 23, rounding_mode="floor").to(torch.float32))
        y = net.rs.sat8(net.rs.shift(ph @ vh, int(net.sh[f"SH_AV_L{layer}"])))
        rec(f"{p}.wo", y.transpose(1, 2).reshape(Bn, Tn, R.H * R.HD) @ net.int_tensor(f"{p}.wo").t())
        o = net.lin(y.transpose(1, 2).reshape(Bn, Tn, R.H * R.HD), f"{p}.wo", f"SH_WO_L{layer}")
        X = net.rs.sat8(X + net.rs.shift(o, int(net.sh[f"SH_ADD_L{layer}"])))
        xn2 = net.norm(X, T.q_gamma(net.W(f"{p}.g2")), tag=f"2_{p}")
        g = net.lin(xn2, f"{p}.gate", f"SH_GATE_L{layer}"); rec(f"{p}.gate", xn2 @ net.int_tensor(f"{p}.gate").t())
        u = net.lin(xn2, f"{p}.up", f"SH_UP_L{layer}"); rec(f"{p}.up", xn2 @ net.int_tensor(f"{p}.up").t())
        h = net.swiglu(g, u)
        dn = net.lin(h, f"{p}.down", f"SH_DOWN_L{layer}"); rec(f"{p}.down", h @ net.int_tensor(f"{p}.down").t())
        X = net.rs.sat8(X + net.rs.shift(dn, int(net.sh[f"SH_ADD_L{layer}"])))
    return out


def report(tag, xs):
    acc = {}
    for x in xs:
        r = run(x)
        for nm, (g, y32) in r.items():
            rowmax = np.abs(y32).max(axis=0)          # (out,)
            gain = g
            ratio = rowmax * gain
            sat = (np.abs(y32) * gain[None, :] >= 127.0).mean() * 100.0
            acc.setdefault(nm, []).append((ratio, sat))
    print(f"\n=== {tag} ===")
    print(f"  {'tensor':9s} {'ratio p10':>9s} {'p50':>7s} {'p90':>7s} {'max':>8s} | {'sat%':>6s}")
    for nm in TABLE_NAMES:
        rs = np.concatenate([a[0] for a in acc[nm]])
        sat = np.mean([a[1] for a in acc[nm]])
        print(f"  {nm:9s} {np.percentile(rs,10):9.1f} {np.percentile(rs,50):7.1f} "
              f"{np.percentile(rs,90):7.1f} {rs.max():8.1f} | {sat:6.2f}")


with torch.no_grad():
    report("CALIB prompt (5 tok)", [torch.tensor([CAL], dtype=torch.long)])
    report("val 2x128", [x for x, _ in vb])
