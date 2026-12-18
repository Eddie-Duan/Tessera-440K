# -*- coding: utf-8 -*-
"""P0 归因补充：v27 部署表（recalibrate 口径）是否与 mem/*.mem 一致 + 关键边界 sat8 之前被截掉多少。"""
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
print("recalibrate extra =", info["extra"], "SH_ADD_L0 =", info["sh"]["SH_ADD_L0"],
      "SH_DOWN_L0 =", info["sh"]["SH_DOWN_L0"])

# 1) 部署表是否与 mem 一致
MEM = os.path.join(ROOT, "mem")
bad = 0
for name in R.table_rows():
    nm = name[0] if isinstance(name, tuple) else name
    if nm not in net.mul:
        continue
    mn = nm.replace(".", "_")
    fm, fs = os.path.join(MEM, f"mul_{mn}.mem"), os.path.join(MEM, f"sh_{mn}.mem")
    if not os.path.exists(fm):
        continue
    mul = np.array([int(x) for x in open(fm).read().split()], dtype=np.int64)
    shq = np.array([int(x) for x in open(fs).read().split()], dtype=np.int64)
    tmul, tsh = net.mul[nm].cpu().numpy().astype(np.int64), net.shq[nm].cpu().numpy().astype(np.int64)
    ok = len(mul) == len(tmul) and np.array_equal(mul, tmul) and np.array_equal(shq, tsh)
    if not ok:
        bad += 1
        print(f"  [DIFF] {nm}: mem mul {mul[:6]} vs {tmul[:6]} | sh {shq[:6]} vs {tsh[:6]}")
print("deploy-table match:", "OK" if bad == 0 else f"{bad} DIFF")

# 2) 关键边界 pre-sat8 分布（用部署表）
def pre_sat_stats(net, x):
    out = {}
    emb = net.int_emb()
    X = net.rs.sat8(emb[x])
    for layer in range(R.L):
        p = f"L{layer}"
        xn = net.norm(X, T.q_gamma(net.W(f"{p}.g1")), tag=f"1_{p}")
        q = net.lin(xn, f"{p}.wq", f"SH_WQ_L{layer}")
        k = net.lin(xn, f"{p}.wk", f"SH_WK_L{layer}")
        v = net.lin(xn, f"{p}.wv", f"SH_WV_L{layer}")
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
        out.setdefault("d31_frac_at31", []).append(float((d == 31).float().mean()))
        e = net.exp_lut[d.long()]
        S = e.sum(-1, keepdim=True)
        Rr = torch.div(torch.full_like(S, 1 << 30), S, rounding_mode="floor")
        ph = net.rs.sat8(torch.div(e * Rr, 1 << 23, rounding_mode="floor").to(torch.float32))
        y = net.rs.sat8(net.rs.shift(ph @ vh, int(net.sh[f"SH_AV_L{layer}"])))
        o = net.lin(y.transpose(1, 2).reshape(Bn, Tn, R.H * R.HD), f"{p}.wo", f"SH_WO_L{layer}")
        X = net.rs.sat8(X + net.rs.shift(o, int(net.sh[f"SH_ADD_L{layer}"])))
        xn2 = net.norm(X, T.q_gamma(net.W(f"{p}.g2")), tag=f"2_{p}")
        g = net.lin(xn2, f"{p}.gate", f"SH_GATE_L{layer}")
        u = net.lin(xn2, f"{p}.up", f"SH_UP_L{layer}")
        h = net.swiglu(g, u)
        dn = net.lin(h, f"{p}.down", f"SH_DOWN_L{layer}")
        # pre-sat8 down: 重算一次（lin 内 sat8 之前）
        W = net.int_tensor(f"{p}.down")
        y32 = h @ W.t()
        yy = net.rs.shift(y32 * net.mul[f"{p}.down"], 7 + net.shq[f"{p}.down"])
        a = yy.abs().float()
        out.setdefault(f"down_pre_L{layer}", []).append(
            (float((a > 127).float().mean()), float(a.mean()), float(a.max()),
             float((a > 254).float().mean()), float((a > 508).float().mean())))
        X = net.rs.sat8(X + net.rs.shift(dn, int(net.sh[f"SH_ADD_L{layer}"])))
    return out, X


with torch.no_grad():
    acc = {}
    for x, _y in vb:
        o, _ = pre_sat_stats(net, x)
        for k, v in o.items():
            acc.setdefault(k, []).append(v[0])
print("\n=== d31 clamp & down pre-sat8 (v27 deployed tables, 2 val batches) ===")
for k in ("d31_frac_at31", "down_pre_L0", "down_pre_L1"):
    if k == "d31_frac_at31":
        print(f"  {k}: mean over batches = {np.mean(acc[k])*100:.2f}%")
    else:
        arr = np.array(acc[k], dtype=float)
        print(f"  {k}: frac>127={arr[:,0].mean()*100:.2f}%  mean|y|={arr[:,1].mean():.1f}  max={arr[:,2].max():.0f}  "
              f"frac>254={arr[:,3].mean()*100:.2f}%  frac>508={arr[:,4].mean()*100:.2f}%")
