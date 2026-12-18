# -*- coding: utf-8 -*-
"""P0 归因：v27 部署表是在 5-token 标定 prompt 上定的；看同一批权重在不同序列长度下
各边界的 sat8 饱和率（5 / 32 / 64 / 128 token），判断「标定数据太短」是否是饱和的主因。"""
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
CAL = list(T.Q.CALIB_PROMPT) if hasattr(T, "Q") else [80, 388, 96, 61, 3]
print("CALIB_PROMPT =", CAL)

KEYS = ["xn1_L0", "q_lin_L0", "k_lin_L0", "v_lin_L0", "wo_L0", "xn2_L0", "gate_L0", "up_L0",
        "down_L0", "res_f_L0", "xn1_L1", "gate_L1", "up_L1", "down_L1", "res_f_L1", "xn_final"]


def sat_all(net, x):
    out = {}
    emb = net.int_emb()
    X = net.rs.sat8(emb[x])

    def note(k, v, thr=127.0):
        a = v.detach().abs().float()
        out[k] = float((a >= thr).float().mean()) * 100.0

    note("xn1_L0", net.norm(X, T.q_gamma(net.W("L0.g1")), tag="1_L0"))
    for layer in range(R.L):
        p = f"L{layer}"
        xn = net.norm(X, T.q_gamma(net.W(f"{p}.g1")), tag=f"1_{p}")
        q = net.lin(xn, f"{p}.wq", f"SH_WQ_L{layer}"); note(f"q_lin_{p}", q)
        k = net.lin(xn, f"{p}.wk", f"SH_WK_L{layer}"); note(f"k_lin_{p}", k)
        v = net.lin(xn, f"{p}.wv", f"SH_WV_L{layer}"); note(f"v_lin_{p}", v)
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
        o = net.lin(y.transpose(1, 2).reshape(Bn, Tn, R.H * R.HD), f"{p}.wo", f"SH_WO_L{layer}"); note(f"wo_{p}", o)
        X = net.rs.sat8(X + net.rs.shift(o, int(net.sh[f"SH_ADD_L{layer}"])))
        xn2 = net.norm(X, T.q_gamma(net.W(f"{p}.g2")), tag=f"2_{p}")
        if layer == 0:
            note("xn2_L0", xn2)
        g = net.lin(xn2, f"{p}.gate", f"SH_GATE_L{layer}"); note(f"gate_{p}", g)
        u = net.lin(xn2, f"{p}.up", f"SH_UP_L{layer}"); note(f"up_{p}", u)
        h = net.swiglu(g, u)
        dn = net.lin(h, f"{p}.down", f"SH_DOWN_L{layer}"); note(f"down_{p}", dn)
        X = net.rs.sat8(X + net.rs.shift(dn, int(net.sh[f"SH_ADD_L{layer}"])))
        note(f"res_f_{p}", X)
        if layer == 1:
            Xf = X
    xf = net.norm(Xf, T.q_gamma(net.W("L1.g2")), tag="f_final")
    note("xn_final", xf)
    return out


with torch.no_grad():
    # 5-token 标定 prompt
    for Tn in (5, 32, 64, 128):
        if Tn == 5:
            batches = [torch.tensor([CAL], dtype=torch.long)]
        else:
            batches = [x[:, :Tn] for x, _y in vb]
        accs = {}
        for xb in batches:
            o = sat_all(net, xb)
            for k, v in o.items():
                accs.setdefault(k, []).append(v)
        print(f"\n--- Tn={Tn} (n_batch={len(batches)}) ---")
        print("  " + " ".join(f"{k}={np.mean(accs[k]):.1f}%" for k in KEYS if k in accs))
