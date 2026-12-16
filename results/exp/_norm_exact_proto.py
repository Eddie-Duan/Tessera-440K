# -*- coding: utf-8 -*-
"""_norm_exact_proto.py — 12/16 23:15 精确 RMSNorm 整数配方原型/验证。

目标：把 norm 从 Pow2（y=sat8(rs(x·γ, k))，2^k≈rms，误差最大 ×√2）
换成「乘 T 后移位」的等价整数实现，且能与 RTL 逐位一致：

    ss = Σ x²
    e  = floor(log2(ss))            (ss>0)
    u  = e - 15
    w  = floor(u/2), par = u & 1
    m  = ss << (15-e) if e<15 else ss >> (e-15)      # m ∈ [2^15, 2^16)
    idx= m >> 8                                       # 128..255
    T  = LUT[par][idx] >> (6 + w)                     # ≈ 2^17·√128/√ss
    y  = sat8( (x·γ·T + 2^16) >> 17 )
其中 LUT[0] = round(2^26.5 / √m_c)、LUT[1] = round(2^26 / √m_c)，m_c=(2·idx+1)·128。
ss < 128 时 T=2^17（= 不缩放，与 Pow2 的 k=0 相同）；ss=0 时 T=0。
"""
import numpy as np

S = 17
T_MAX = 1 << S


def build_lut():
    idx = np.arange(128, 256, dtype=np.int64)
    mc = (2 * idx + 1) * 128.0
    lutA = np.round(np.sqrt(2.0 ** 53 / mc)).astype(np.int64)   # 2^26.5/√mc (par=0)
    lutB = np.round(np.sqrt(2.0 ** 52 / mc)).astype(np.int64)   # 2^26  /√mc (par=1)
    return lutA, lutB


LUTA, LUTB = build_lut()


def bitlen(v):
    v = int(v)
    return 0 if v <= 0 else v.bit_length()


def t_of_ss(ss):
    """由 ss 求整数 T（逐向量，与 RTL 一致）"""
    if ss <= 0:
        return 0
    if ss < 128:
        return T_MAX
    e = bitlen(ss) - 1
    u = e - 15
    w = u >> 1
    par = u & 1
    m = (ss << (15 - e)) if e < 15 else (ss >> (e - 15))
    idx = m >> 8
    assert 128 <= idx <= 255, (ss, e, m, idx)
    s = 6 + w
    assert 2 <= s <= 14, (ss, e, u, w, s)
    return int((LUTB if par else LUTA)[idx - 128] >> s)


def rs(x, s):
    """round-half-up 算术右移（int64 数组）"""
    x = np.asarray(x, dtype=np.int64)
    return (x + (1 << (s - 1))) >> s


def sat8(x):
    return np.clip(x, -127, 127)


def norm_exact_int(X, g):
    """精确 RMSNorm 的整数配方。X:(T,D) int64, g:(D,) int64 -> int64"""
    X = np.asarray(X, dtype=np.int64)
    g = np.asarray(g, dtype=np.int64)
    out = np.zeros_like(X)
    for i in range(X.shape[0]):
        ss = int((X[i] * X[i]).sum())
        T = t_of_ss(ss)
        p = X[i] * g
        out[i] = sat8((p * T + (1 << (S - 1))) >> S)
    return out


def norm_exact_float(X, g):
    """训练 non-hard 口径：y = sat8(X*g / sqrt(mean(X²)))"""
    X = np.asarray(X, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    ss = (X * X).mean(axis=1, keepdims=True)
    return sat8(X * g / np.sqrt(ss + 1e-12))


def norm_pow2_int(X, g):
    X = np.asarray(X, dtype=np.int64)
    g = np.asarray(g, dtype=np.int64)
    out = np.zeros_like(X)
    for i in range(X.shape[0]):
        ss = int((X[i] * X[i]).sum())
        k = max(0, bitlen(ss) - 7) >> 1
        out[i] = sat8(rs(X[i] * g, k)) if k > 0 else sat8(X[i] * g)
    return out


def main():
    rng = np.random.default_rng(0)
    # 1) 构造真实感数据：residual 流 int8，几条不同尺度的行
    rows = []
    for _ in range(600):
        scale = rng.choice([1.0, 3.0, 8.0, 20.0, 50.0])
        x = np.clip(np.round(rng.normal(0, scale, 128)), -127, 127).astype(np.int64)
        rows.append(x)
    # 极小/稀疏/零 行
    for _ in range(40):
        x = np.zeros(128, np.int64)
        nz = rng.integers(1, 8)
        pos = rng.choice(128, nz, replace=False)
        x[pos] = rng.integers(-3, 4, nz)
        rows.append(np.clip(x, -127, 127))
    rows.append(np.zeros(128, np.int64))
    rows.append(np.ones(128, np.int64))
    rows.append(-np.ones(128, np.int64))
    X = np.stack(rows)

    ss = (X * X).sum(axis=1)
    print(f"rows={len(X)}  ss<128: {(ss < 128).sum()}  ss==0: {(ss == 0).sum()}  "
          f"ss_min>0={ss[ss>0].min()}  ss_max={ss.max()}")

    for gname, g in [
        ("gamma=127 (1.0)", np.full(128, 127, np.int64)),
        ("gamma=~0.8..1.0", np.clip(np.round(rng.uniform(0.6, 1.05, 128) * 127), 0, 127).astype(np.int64)),
        ("gamma=-1.0", np.full(128, -127, np.int64)),
    ]:
        yf = norm_exact_float(X, g)
        yi = norm_exact_int(X, g)
        yp = norm_pow2_int(X, g)
        d_i = np.abs(yi - yf)
        d_p = np.abs(yp - yf)
        sat = (np.abs(yf) >= 127).mean() * 100
        print(f"\n[{gname}]  饱和率(yf=±127)={sat:.1f}%")
        print(f"  exact-int  |Δ|: mean={d_i.mean():.3f} max={d_i.max():.0f} "
              f"P(Δ=0)={100*(d_i==0).mean():.1f}%  P(Δ≤1)={100*(d_i<=1).mean():.1f}%")
        print(f"  pow2-int   |Δ|: mean={d_p.mean():.3f} max={d_p.max():.0f} "
              f"P(Δ=0)={100*(d_p==0).mean():.1f}%  P(Δ≤1)={100*(d_p<=1).mean():.1f}%")
        print(f"  relative RMS: exact={np.sqrt((d_i**2).mean())/np.sqrt((yf**2).mean()):.4f}  "
              f"pow2={np.sqrt((d_p**2).mean())/np.sqrt((yf**2).mean()):.4f}")
        # T 精度
        T_expected = np.array([2.0 ** S * np.sqrt(128.0 / s) if s > 0 else 0.0 for s in ss])
        T_got = np.array([t_of_ss(int(s)) for s in ss], dtype=np.float64)
        rel = np.abs(T_got - T_expected) / np.maximum(T_expected, 1e-9)
        mask = (ss >= 128)
        print(f"  T rel-err (ss>=128): mean={rel[mask].mean()*100:.3f}% max={rel[mask].max()*100:.3f}%  "
              f"T range=[{T_got[mask].min():.0f},{T_got[mask].max():.0f}] bits={int(np.ceil(np.log2(T_got[mask].max())))}")

    # 2) 溢出检查（worst case）
    xm = np.array([127] * 128, np.int64)
    print("\nworst |x|=127: ss=", int((xm * xm).sum()), "T=", t_of_ss(int((xm * xm).sum())))
    print("max |p*T| =", 127 * 127 * t_of_ss(int((xm * xm).sum())))
    print("LUT widths: A max bits=", int(np.ceil(np.log2(LUTA.max()))),
          " B max bits=", int(np.ceil(np.log2(LUTB.max()))))


if __name__ == "__main__":
    main()
