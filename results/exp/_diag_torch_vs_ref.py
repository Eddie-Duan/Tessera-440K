# -*- coding: utf-8 -*-
"""诊断：ref_int vs Torch(hard=True) 在 v27 权重下首个分歧点（逐层中间量对比）。"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
TESS = ROOT / "tools" / "tessera"
for p in (str(TESS), str(TESS / "bpe")):
    if p not in sys.path:
        sys.path.insert(0, p)

import quantize as Q
import ref_int as R
import check_i8_torch as C

sys.path.insert(0, str(TESS))
import train as T
import torch

PROMPT = list(C.PROMPT)

# ---- 参考侧
weights, _scales = Q.build_weights()
luts = R.default_luts()
sh, _ma, _p, _e, tables = Q.calibrate(weights, luts)
m = C._mk_ref(weights, luts, sh, tables)
dbg = {}
ref_pref = m.prefill(PROMPT, dbg=dbg)

# ---- Torch 侧
net, info, torch = C._build_torch(C.CKPT, hard=True)

rec = {"lin": {}, "norm": {}, "norm_in": {}, "attn": {}, "rope": {}}
o_lin, o_norm, o_attn, o_rope = net.lin, net.norm, net.attn, net.rope
_rope_n = [0]


def w_lin(A, name, sh_key):
    out = o_lin(A, name, sh_key)
    rec["lin"][name] = out.detach().cpu().numpy()[0]
    return out


def w_norm(X, g, tag=""):
    rec["norm_in"][tag] = X.detach().cpu().numpy()[0]
    out = o_norm(X, g, tag=tag)
    rec["norm"][tag] = out.detach().cpu().numpy()[0]
    return out


def w_attn(q, k, v, layer):
    out = o_attn(q, k, v, layer)
    rec["attn"][f"L{layer}"] = out.detach().cpu().numpy()[0]
    return out


def w_rope(X, heads):
    out = o_rope(X, heads)
    i = _rope_n[0]
    _rope_n[0] += 1
    rec["rope"][f"L{i // 2}_{('q' if i % 2 == 0 else 'k')}"] = out.detach().cpu().numpy()[0]
    return out


net.lin, net.norm, net.attn, net.rope = w_lin, w_norm, w_attn, w_rope
with torch.no_grad():
    t_pref = net(torch.tensor([PROMPT], dtype=torch.long))[0].numpy()
t_pref = np.asarray(t_pref).round().astype(np.int64)


def rep(name, a, b):
    a = np.asarray(a).astype(np.int64)
    b = np.asarray(b).astype(np.int64)
    n = int((a != b).sum())
    mx = int(np.abs(a - b).max()) if n else 0
    print(f"{name:22s} diff={n:5d}/{a.size:<6d} max={mx:5d}  {'OK' if n == 0 else '<<<'}")
    return n


print("== 逐层对比（ref dbg vs Torch 记录） ==")
bad = 0
fill = lambda shp: np.full(shp, -999)
for layer in (0, 1):
    p = f"L{layer}"
    d = dbg[p]
    bad += rep(f"{p}.xn1 (norm)", d["xn1"], rec["norm"].get(f"1_{p}", fill(d["xn1"].shape)))
    bad += rep(f"{p}.q (rope vs ref)", d["q"], rec["rope"].get(f"{p}_q", fill(d["q"].shape)))
    bad += rep(f"{p}.k (rope vs ref)", d["k"], rec["rope"].get(f"{p}_k", fill(d["k"].shape)))
    bad += rep(f"{p}.v (lin)", d["v"], rec["lin"].get(f"{p}.wv", fill(d["v"].shape)))
    bad += rep(f"{p}.attn", d["attn"], rec["attn"].get(p, fill(d["attn"].shape)))
    bad += rep(f"{p}.o (lin wo)", d["o"], rec["lin"].get(f"{p}.wo", fill(d["o"].shape)))
    bad += rep(f"{p}.x1 (res)", d["x1"], rec["norm_in"].get(f"2_{p}", fill(d["x1"].shape)))
    bad += rep(f"{p}.xn2 (norm)", d["xn2"], rec["norm"].get(f"2_{p}", fill(d["xn2"].shape)))
    bad += rep(f"{p}.gate", d["gate"], rec["lin"].get(f"{p}.gate", fill(d["gate"].shape)))
    bad += rep(f"{p}.up", d["up"], rec["lin"].get(f"{p}.up", fill(d["up"].shape)))
    bad += rep(f"{p}.down", d["down"], rec["lin"].get(f"{p}.down", fill(d["down"].shape)))
    last = "1_L1" if layer == 0 else "f_final"
    bad += rep(f"{p}.x_out", d["x_out"], rec["norm_in"].get(last, fill(d["x_out"].shape)))

bad += rep("prefill logits", ref_pref, t_pref)
print("total bad:", bad)

np.savez(str(ROOT / "results" / "exp" / "_diag_ref_dbg.npz"),
         **{f"{k}__{kk}": vv for k, d in dbg.items() for kk, vv in d.items()},
         pref=ref_pref, t_pref=t_pref)
print("saved _diag_ref_dbg.npz")
