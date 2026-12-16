# -*- coding: utf-8 -*-
"""定位 L0.attn 的 11 个 ±1 差异：softmax 里 float32 (Rr / e*Rr) 的取整 vs 整数精确路径。"""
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

dbg = np.load(str(ROOT / "results" / "exp" / "_diag_ref_dbg.npz"))
q = dbg["L0__q"].astype(np.int64)      # (12,128)
k = dbg["L0__k"].astype(np.int64)      # (12,32)
v = dbg["L0__v"].astype(np.int64)      # (12,32)
attn_ref = dbg["L0__attn"].astype(np.int64)  # (12,128)

luts = R.default_luts()
exp_lut = luts["exp"].astype(np.int64)   # 128*exp(-d/4)
print("exp_lut dtype", luts["exp"].dtype, "len", len(luts["exp"]))

SCORE_SH = R.SCORE_SH
SH_AV = None
# 直接拿 ref 的 SH_AV：重算标定（与 run_all 同源）
weights, _sc = Q.build_weights()
sh, _ma, _p, _e, tables = Q.calibrate(weights, luts)
SH_AV = int(sh["SH_AV_L0"])
print("SCORE_SH", SCORE_SH, "SH_AV_L0", SH_AV)


def rs(x, s):
    x = np.asarray(x, dtype=np.int64)
    return (x + (1 << (s - 1))) >> s


def sat8(x):
    return np.clip(x, -127, 127)


T = len(q)
H = R.H
HD = R.HD
KVH = R.KVH
QPG = R.QPG

n_diff_p = 0
n_diff_att = 0
p_int_all = np.zeros((T, H, T), np.int64)
p_f32_all = np.zeros((T, H, T), np.int64)
for ti in range(T):
    for h in range(H):
        kh = h // QPG
        s32 = k[: ti + 1, kh * HD:(kh + 1) * HD] @ q[ti, h * HD:(h + 1) * HD]
        s = sat8(rs(s32, SCORE_SH))
        m = int(s.max())
        d = np.minimum(m - s, 31)
        e = exp_lut[d]
        S = int(e.sum())
        # 整数精确
        Rr = (1 << 30) // S
        p_int = sat8((e * Rr) >> 23)
        # Torch float32 路径
        ef = e.astype(np.float32)
        Sf = np.float32(ef.sum())
        Rrf = np.floor(np.float32(2.0 ** 30) / Sf)
        pf = np.floor((ef * Rrf) / np.float32(2.0 ** 23))
        p_f32 = sat8(pf.astype(np.int64))
        # 记录
        p_int_all[ti, h, : ti + 1] = p_int
        p_f32_all[ti, h, : ti + 1] = p_f32
        if not np.array_equal(p_int, p_f32):
            n_diff_p += 1
            idx = np.where(p_int != p_f32)[0]
            if n_diff_p <= 6:
                print(f"  p diff pos=ti {ti} head {h} heads_kv {kh}: idx {idx.tolist()} "
                      f"p_int {p_int[idx].tolist()} p_f32 {p_f32[idx].tolist()} "
                      f"S={S} Rr_int={Rr} Rr_f32={int(Rrf)} e={e[idx].tolist()}")
print("rows with p diff:", n_diff_p)

# AV：ref 用 p_int；Torch 用 p_f32
y_int = np.zeros((T, 128), np.int64)
y_f32 = np.zeros((T, 128), np.int64)
for ti in range(T):
    for h in range(H):
        kh = h // QPG
        vv = v[: ti + 1, kh * HD:(kh + 1) * HD]
        a = vv.T @ p_int_all[ti, h, : ti + 1]
        b = vv.T @ p_f32_all[ti, h, : ti + 1]
        y_int[ti, h * HD:(h + 1) * HD] = sat8(rs(a, SH_AV))
        y_f32[ti, h * HD:(h + 1) * HD] = sat8(rs(b, SH_AV))
print("attn ref vs int path:", int((attn_ref != y_int).sum()))
print("attn ref vs f32 path:", int((attn_ref != y_f32).sum()))
print("attn int vs f32 path:", int((y_int != y_f32).sum()))
diff_idx = np.where(attn_ref != y_f32)
if len(diff_idx[0]):
    print("first diffs (ref vs f32):", [(int(a), int(b), int(attn_ref[a, b]), int(y_f32[a, b])) for a, b in zip(*diff_idx)][:15])
