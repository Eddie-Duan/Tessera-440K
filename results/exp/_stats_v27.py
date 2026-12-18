# -*- coding: utf-8 -*-
"""Health stats for deployed v27 weights (saturation / levels / SH tables) — read-only probe."""
import sys, os, json
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "tessera"))
import train as T
import ref_int as R

ckpt = os.path.join(ROOT, "tools", "tessera", "bpe", "trained_bpe_i8_v27.npz")
tok = T.load_tokens()
va = tok[-100_000:]
vb = list(T.make_batches(va, 128, 32, 4, seed=1234))
net, info = T.load_net_from_npz(ckpt, hard=True)
print("SH_ADD extra =", info.get("extra"))
dev = torch.device("cpu")
sats = T.collect_stats(net, vb, dev)
# SH table stats
sh = net.sh
shq = net.shq
print("\n=== global SH ===")
for k in sorted(sh):
    print(f"  {k} = {sh[k]}")
print("\n=== per-row SH ranges (shq) ===")
for k in sorted(shq):
    a = np.asarray(shq[k])
    print(f"  {k}: n={a.size} sh_min={a.min()} sh_max={a.max()} med={int(np.median(a))}")
print("\n=== per-row MUL ranges (mul) ===")
for k in sorted(net.mul):
    a = np.asarray(net.mul[k])
    print(f"  {k}: n={a.size} mul_min={a.min()} mul_max={a.max()} med={int(np.median(a))}")
# embedding saturation
e = net.int_emb().detach().round().numpy()
print("\nemb: max|.|=", int(np.abs(e).max()), " sat(>=127)=", float((np.abs(e) >= 127).mean()) * 100.0, "%")
