# -*- coding: utf-8 -*-
"""v27 部署口径（hard=True）全边界饱和率统计：每个 lin/attn/p/swiglu/residual 的输出。
只读，不改生产代码。给「定点/结构税」归因（P0）用。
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
vb = list(T.make_batches(va, 128, 32, 4, seed=1234))
net, info = T.load_net_from_npz(ckpt, hard=True)
net.eval()
print("SH_ADD extra =", info.get("extra"))


def stats_forward(net, x):
    rec = {}

    def note(key, v, thr=127.0):
        a = v.detach().abs().float()
        rec.setdefault(key, []).append(
            (float((a >= thr).float().mean()) * 100.0, float(a.mean()), float(a.max())))

    emb = net.int_emb()
    X = net.rs.sat8(emb[x])
    note("emb", X)
    for layer in range(R.L):
        p = f"L{layer}"
        xn = net.norm(X, T.q_gamma(net.W(f"{p}.g1")), tag=f"1_{p}")
        note(f"xn1_{p}", xn)
        q = net.lin(xn, f"{p}.wq", f"SH_WQ_L{layer}")
        note(f"q_lin_{p}", q)
        qr = net.rope(q, R.H)
        note(f"q_rope_{p}", qr)
        k = net.lin(xn, f"{p}.wk", f"SH_WK_L{layer}")
        note(f"k_lin_{p}", k)
        kr = net.rope(k, R.KVH)
        note(f"k_rope_{p}", kr)
        v = net.lin(xn, f"{p}.wv", f"SH_WV_L{layer}")
        note(f"v_lin_{p}", v)
        # ---- attn internals (hard)
        Bn, Tn, _ = qr.shape
        qh = qr.reshape(Bn, Tn, R.H, R.HD).transpose(1, 2)
        kh = kr.reshape(Bn, Tn, R.KVH, R.HD).transpose(1, 2)
        vh = v.reshape(Bn, Tn, R.KVH, R.HD).transpose(1, 2)
        kh = kh.repeat_interleave(R.QPG, dim=1)
        vh = vh.repeat_interleave(R.QPG, dim=1)
        s32 = qh @ kh.transpose(-1, -2)
        note(f"s32_{p}", s32, 127.0)
        s = net.rs.sat8(net.rs.shift(s32, R.SCORE_SH))
        mask = torch.triu(torch.ones(Tn, Tn, dtype=torch.bool, device=s.device),
                          diagonal=1)
        s = s.masked_fill(mask, float("-inf"))
        m = s.max(dim=-1, keepdim=True).values
        d = torch.clamp(m - s, max=31.0)
        note(f"d31_{p}", d, 31.0)
        e = net.exp_lut[d.long()]
        S = e.sum(-1, keepdim=True)
        Rr = torch.div(torch.full_like(S, 1 << 30), S, rounding_mode="floor")
        ph = net.rs.sat8(torch.div(e * Rr, 1 << 23, rounding_mode="floor").to(torch.float32))
        note(f"p_{p}", ph)
        pv = ph @ vh
        note(f"av_raw_{p}", pv, 1e9)
        y = net.rs.sat8(net.rs.shift(pv, int(net.sh[f"SH_AV_L{layer}"])))
        note(f"attn_y_{p}", y)
        o = net.lin(y.transpose(1, 2).reshape(Bn, Tn, R.H * R.HD),
                    f"{p}.wo", f"SH_WO_L{layer}")
        note(f"wo_{p}", o)
        X = net.rs.sat8(X + net.rs.shift(o, int(net.sh[f"SH_ADD_L{layer}"])))
        note(f"res_a_{p}", X)
        xn2 = net.norm(X, T.q_gamma(net.W(f"{p}.g2")), tag=f"2_{p}")
        note(f"xn2_{p}", xn2)
        g = net.lin(xn2, f"{p}.gate", f"SH_GATE_L{layer}")
        note(f"gate_{p}", g)
        u = net.lin(xn2, f"{p}.up", f"SH_UP_L{layer}")
        note(f"up_{p}", u)
        h = net.swiglu(g, u)
        note(f"h_{p}", h)
        dn = net.lin(h, f"{p}.down", f"SH_DOWN_L{layer}")
        note(f"down_{p}", dn)
        X = net.rs.sat8(X + net.rs.shift(dn, int(net.sh[f"SH_ADD_L{layer}"])))
        note(f"res_f_{p}", X)
    xn = net.norm(X, T.q_gamma(net.W(f"L{R.L - 1}.g2")), tag="f_final")
    note("xn_final", xn)
    lg = xn @ emb.t()
    note("logits", lg, 1e9)
    return rec


acc = {}
with torch.no_grad():
    for x, _y in vb:
        r = stats_forward(net, x)
        for k, v in r.items():
            acc.setdefault(k, []).append(v[0])
print("\n=== saturation at every boundary (v27 hard, 4 val batches, % of |val|>=thr) ===")
for k in acc:
    arr = np.array(acc[k])          # (n_batch, 3)
    sat = arr[:, 0].mean()
    mean = arr[:, 1].mean()
    mx = arr[:, 2].max()
    print(f"  {k:12s} sat={sat:6.2f}%  mean|x|={mean:9.3f}  max|x|={mx:10.1f}")
