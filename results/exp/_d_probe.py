# -*- coding: utf-8 -*-
"""_d_probe.py — 部署口径（L4F104 hard=True）注意力 softmax 内部统计：
  * score 饱和率（|s32| > 127<<SCORE_SH）
  * 合法（因果）项里 d>=31（被 clamp 到 31）/ d>=23（e=0）的比例
  * e==0 的合法项比例、有效键数（1/Σp² 与 exp(entropy)）
  * d 直方图（合法项）
只读；给「定点税细项」消融（Q15 requant / softmax LUT / RoPE）定方向用。
"""
import sys, os, json
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "tessera"))
sys.path.insert(0, os.path.join(ROOT, "tools", "tessera", "bpe"))
import train as T
import train_distill as TD
import ref_int as R

torch.set_num_threads(4)
CK = os.path.join(ROOT, "tools", "tessera", "bpe", "trained_bpe_i8_l4f104.npz")
dev = torch.device("cuda")
tok = TD.load_tokens()
va = tok[-100_000:]
vb = list(TD.batches(va, 128, 32, 4, 1234))
net = TD.load_student(CK, dev, hard=True)
net.eval()
print("ckpt", os.path.basename(CK), "L=", R.L, "FFN=", R.FFN, "SH_ADD extra check:",
      net.sh.get("SH_ADD_L0"))

sat_before = []   # |s32| > 127<<SCORE_SH
sat_after = []    # |s| == 127
d31 = []          # valid entries with d==31
d23 = []          # valid entries with d>=23 (e==0)
e0 = []           # valid entries with e==0
neff = []         # 1/sum(p^2)  (use e, continuous)
nent = []         # exp(entropy) of e
hist = np.zeros(33, dtype=np.int64)
hist_tot = 0
nvalid = 0
ntot = 0

with torch.no_grad():
    for x, _y in vb:
        emb = net.int_emb()
        X = net.rs.sat8(emb[x])
        for layer in range(R.L):
            p = f"L{layer}"
            xn = net.norm(X, T.q_gamma(net.W(f"{p}.g1")), tag=f"1_{p}")
            q = net.rope(net.lin(xn, f"{p}.wq", f"SH_WQ_L{layer}"), R.H)
            k = net.rope(net.lin(xn, f"{p}.wk", f"SH_WK_L{layer}"), R.KVH)
            v = net.lin(xn, f"{p}.wv", f"SH_WV_L{layer}")
            Bn, Tn, _ = q.shape
            qh = q.reshape(Bn, Tn, R.H, R.HD).transpose(1, 2)
            kh = k.reshape(Bn, Tn, R.KVH, R.HD).transpose(1, 2)
            vh = v.reshape(Bn, Tn, R.KVH, R.HD).transpose(1, 2)
            kh = kh.repeat_interleave(R.QPG, dim=1)
            vh = vh.repeat_interleave(R.QPG, dim=1)
            s32 = qh @ kh.transpose(-1, -2)
            mask = torch.triu(torch.ones(Tn, Tn, dtype=torch.bool, device=s32.device),
                              diagonal=1)
            valid = (~mask).view(1, 1, Tn, Tn).expand(Bn, R.H, Tn, Tn)
            sb = (s32.abs() > float(127 << R.SCORE_SH))
            s = net.rs.sat8(net.rs.shift(s32, R.SCORE_SH))
            s = s.masked_fill(mask, float("-inf"))
            m = s.max(dim=-1, keepdim=True).values
            d = torch.clamp(m - s, max=31.0)
            e = net.exp_lut[d.long()].to(torch.float32)
            e_valid = torch.where(valid, e, torch.zeros_like(e))
            sv = s[valid]
            dv = d[valid]
            ev = e_valid[valid]
            sat_before.append(float(sb[valid].float().mean()))
            sat_after.append(float((sv.abs() >= 127).float().mean()))
            d31.append(float((dv >= 31).float().mean()))
            d23.append(float((dv >= 23).float().mean()))
            e0.append(float((ev <= 0).float().mean()))
            # effective #keys from continuous e (normalized)
            ee = e_valid / e_valid.sum(-1, keepdim=True).clamp_min(1e-9)
            neff.append(float((1.0 / (ee * ee).sum(-1).clamp_min(1e-9)).mean()))
            ent = -(ee * torch.log(ee.clamp_min(1e-9))).sum(-1)
            nent.append(float(torch.exp(ent).mean()))
            hh = torch.bincount(dv.long(), minlength=33).cpu().numpy()
            hist += hh
            hist_tot += int(dv.numel())
            # next layer
            att = net.attn(q, k, v, layer)
            o = net.lin(att, f"{p}.wo", f"SH_WO_L{layer}")
            X = net.rs.sat8(X + net.rs.shift(o, int(net.sh[f"SH_ADD_L{layer}"])))
            xn2 = net.norm(X, T.q_gamma(net.W(f"{p}.g2")), tag=f"2_{p}")
            g = net.lin(xn2, f"{p}.gate", f"SH_GATE_L{layer}")
            u = net.lin(xn2, f"{p}.up", f"SH_UP_L{layer}")
            h = net.swiglu(g, u)
            dn = net.lin(h, f"{p}.down", f"SH_DOWN_L{layer}")
            X = net.rs.sat8(X + net.rs.shift(dn, int(net.sh[f"SH_ADD_L{layer}"])))
    print(f"ckpt sha? (skip)  L={R.L} FFN={R.FFN}")
    print("valid entries per layer (causal):", 4 * 8 * 32 * 128 * 129 // 2, "x L")
    print("sat_before |s32|>127<<9 : %.2f%%  (4 batches, means per L)" % (100 * np.mean(sat_before)))
    print("sat_after  |s|==127      : %.2f%%" % (100 * np.mean(sat_after)))
    print("d>=31 (clamped)          : %.2f%%" % (100 * np.mean(d31)))
    print("d>=23 (e==0)             : %.2f%%" % (100 * np.mean(d23)))
    print("e==0                     : %.2f%%" % (100 * np.mean(e0)))
    print("effective keys (1/sum p^2): %.2f" % np.mean(neff))
    print("effective keys (exp H)   : %.2f" % np.mean(nent))
    print("d histogram (valid, %):")
    for i in range(33):
        pc = 100.0 * hist[i] / max(hist_tot, 1)
        if pc >= 0.05:
            print("  d=%2d %6.2f%%" % (i, pc))
    print("L0..L3 per-layer: sat_before=%s sat_after=%s d31=%s d23=%s e0=%s neff=%s" % (
        ["%.2f" % (100 * x) for x in sat_before],
        ["%.2f" % (100 * x) for x in sat_after],
        ["%.2f" % (100 * x) for x in d31],
        ["%.2f" % (100 * x) for x in d23],
        ["%.2f" % (100 * x) for x in e0],
        ["%.2f" % x for x in neff]))
