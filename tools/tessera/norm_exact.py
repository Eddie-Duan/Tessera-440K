# -*- coding: utf-8 -*-
"""norm_exact.py — 精确 RMSNorm 的整数配方（Python 参考 / 标定 / RTL 共用同一表达式）。

背景（docs/90 §20）：部署的 Pow2-RMSNorm 用 2^k 近似 rms（k=(bitlen(ss)-7)>>1），
缩放误差最大 ×√2（最多差 41%）。结构消融（_ablate_struct.py）显示换成精确
RMSNorm 后 bpb 明显下降。这里给出与 RTL norm_rms.sv 逐位一致的整数实现：

    ss = Σ x²
    e  = floor(log2(ss))                       # ss>0 时（= bitlen(ss)-1）
    u  = e - 15
    w  = floor(u/2),  par = u & 1
    m  = ss << (15-e)   (e<15)  /  ss >> (e-15) (e>=15)      # m ∈ [2^15, 2^16)
    idx= m[14:8]                                               # 0..127
    T  = LUT[par][idx] >> (6+w)   （6+w<0 时左移）             # ≈ 2^17·√128/√ss
    y  = sat8( (x·γ·T + 2^16) >> 17 )

其中 m_c = (2·(idx+128)+1)·128；LUT0 = round(2^26.5/√m_c)，LUT1 = round(2^26/√m_c)。
即 T ≈ 2^17·√128/√ss（y = x·γ/rms，rms=√(ss/128)）。RTL 用同一张表与同一移位链，
tb_norm 用 f_rms_T(); ref_int._norm()、Train TessNet(hard=True) 调本文件。
"""
from __future__ import annotations

import numpy as np

S = 17                      # 输出移位（y = (x·γ·T + 2^(S-1)) >> S）
T_ONE = 1 << S              # T=2^17 时等价于不缩放（ss=128 → rms=1）
IDX0 = 128                  # idx 偏移：m>>8 ∈ [128,255] → 表下标 [0,127]


def _build_lut():
    idx = np.arange(128, 256, dtype=np.int64)
    mc = (2 * idx + 1) * 128.0                       # m 的区间中点
    lut0 = np.round(np.sqrt(2.0 ** 53 / mc)).astype(np.int64)   # 2^26.5/√mc  (par=0)
    lut1 = np.round(np.sqrt(2.0 ** 52 / mc)).astype(np.int64)   # 2^26  /√mc  (par=1)
    return lut0, lut1


LUT0, LUT1 = _build_lut()


def bitlen(v: int) -> int:
    v = int(v)
    return 0 if v <= 0 else v.bit_length()


def t_of_ss_scalar(ss: int) -> int:
    """单个 ss → T（逐位与 RTL 相同；标定/调试用）"""
    ss = int(ss)
    if ss <= 0:
        return 0
    e = bitlen(ss) - 1
    u = e - 15
    w = u >> 1                    # floor(u/2)（Python >> 对负数是算术右移=floor）
    par = u & 1
    m = (ss << (15 - e)) if e < 15 else (ss >> (e - 15))
    idx = (m >> 8) - IDX0
    lut = (LUT1 if par else LUT0)[idx]
    s = 6 + w
    return int(lut >> s) if s >= 0 else int(lut << (-s))


def t_of_ss(ss: np.ndarray) -> np.ndarray:
    """向量化：ss (N,) int64 ≥ 0 → T (N,) int64"""
    ss = np.asarray(ss, dtype=np.int64)
    T = np.zeros(ss.shape, dtype=np.int64)
    nz = ss > 0
    if not nz.any():
        return T
    s_nz = ss[nz]
    _mant, expo = np.frexp(s_nz.astype(np.float64))      # ss = mant·2^expo → e=expo-1
    e = expo.astype(np.int64) - 1
    u = e - 15
    w = u >> 1
    par = u & 1
    m = np.where(e >= 15,
                 np.right_shift(s_nz, np.clip(e - 15, 0, None)),
                 np.left_shift(s_nz, np.clip(15 - e, 0, None)))
    idx = np.right_shift(m, 8) - IDX0
    lut = np.where(par == 0, LUT0[idx], LUT1[idx])
    s = 6 + w
    T[nz] = np.where(s >= 0,
                     np.right_shift(lut, np.clip(s, 0, None)),
                     np.left_shift(lut, np.clip(-s, 0, None)))
    return T


def _rs(x: np.ndarray, s: int) -> np.ndarray:
    return (np.asarray(x, dtype=np.int64) + (1 << (s - 1))) >> s


def _sat8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -127, 127)


def norm_exact_int(X: np.ndarray, g: np.ndarray) -> np.ndarray:
    """整数精确 RMSNorm：X (...,D) int64、g (D,) int64 → (...,D) int64 ∈ [-127,127]"""
    X = np.asarray(X, dtype=np.int64)
    g = np.asarray(g, dtype=np.int64)
    ss = (X * X).sum(axis=-1)
    T = t_of_ss(ss.reshape(-1)).reshape(ss.shape)
    p = X * g
    y = (p * T[..., None] + (1 << (S - 1))) >> S
    return _sat8(y)


def self_check(verbose: bool = False) -> bool:
    """快速自检：标量/向量一致、T 精度、与精确实数公式误差"""
    rng = np.random.default_rng(1)
    ssv = np.array([0, 1, 2, 127, 128, 129, 255, 256, 1000, 65535, 65536,
                    2 ** 20, 2 ** 21 - 1], dtype=np.int64)
    ok = all(t_of_ss_scalar(int(s)) == int(t_of_ss(np.array([s]))[0]) for s in ssv)
    # 误差：T 与 2^17·√128/√ss 相对误差（ss>=128）
    ss2 = np.arange(128, 2 ** 21, 997)
    T = t_of_ss(ss2).astype(np.float64)
    ref = 2.0 ** S * np.sqrt(128.0 / ss2)
    rel = np.abs(T - ref) / ref
    if verbose:
        print(f"[norm_exact] scalar==vec: {ok}  T rel-err max={rel.max()*100:.3f}% "
              f"mean={rel.mean()*100:.3f}%  T_max={T.max():.0f}")
    return bool(ok and rel.max() < 0.005)


if __name__ == "__main__":
    raise SystemExit(0 if self_check(verbose=True) else 1)
