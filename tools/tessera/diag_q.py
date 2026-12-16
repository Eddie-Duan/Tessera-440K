# -*- coding: utf-8 -*-
"""诊断脚本：int4 / int8 权重 × 不同 RMS_TARGET 下的 fp32 余弦，定位量化损失来源。

不是验收链的一部分，只是给"余弦为什么掉"提供可复现的实测数据：
  python tools/tessera/diag_q.py            （结论打印到 stdout）

两种量化口径：
  * 全部张量 int4（任务书要求的配置）；
  * 混合：emb 保持 int8、其余 int4（"可选方案"的定量依据，emb 同时是
    embedding 与 LM Head 的权重，对末位 logits 影响最大）。
"""

from __future__ import annotations

import numpy as np

import quantize
import ref_int as R

# v21 BPE 9-bit：标定 prompt "tessera!" 的 BPE 编码（list[int]；旧字节口径 b"tessera!" 已废弃）
PROMPT = list(quantize.CALIB_PROMPT) if hasattr(quantize, "CALIB_PROMPT") else [80, 388, 96, 61, 3]


def cos(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def build(denoms):
    """按 name → 量化分母（7=int4，127=int8）生成权重"""
    rng = np.random.default_rng(quantize.SEED)
    w, sc = {}, {}
    for name, _o, rows, cols in R.LAYOUT:
        if R.is_gamma(name):
            w[name] = np.full((1, cols), R.GAMMA_INIT, dtype=np.int64)
            sc[name] = 1.0
            continue
        den = denoms.get(name, denoms.get("*", 7))
        a = rng.normal(0.0, quantize.W_SIGMA, (rows, cols))
        s = float(np.abs(a).max()) / float(den)
        w[name] = np.clip(np.rint(a / s), -den, min(den, 127)).astype(np.int64)
        sc[name] = s
    return w, sc


def probe(denoms, rms_target, label):
    quantize.RMS_TARGET = rms_target
    w, _ = build(denoms)
    luts = R.default_luts()
    sh, _maxabs, _passes, extra, _tables = quantize.calibrate(w, luts)
    m = R.Tessera(w, luts, sh)
    dbg = {}
    li = m.prefill(PROMPT, dbg=dbg)
    f = R.TesseraFP32(m)
    lr = f.prefill(PROMPT)
    got = cos(li[-1], lr[-1])
    r = float(np.sqrt((dbg["L1"]["x_out"] ** 2).mean()))
    xn = float(np.sqrt((dbg["L1"]["xn1"] ** 2).mean()))
    print(f"{label:28s} rms={str(rms_target):>5s} extra={extra} 残差rms={r:5.1f} "
          f"xn1rms={xn:6.2f} 末位余弦={got:.4f}")
    return got


if __name__ == "__main__":
    print("== 全部 int4：扫描 RMS_TARGET ==")
    for rpm in (None, 32.0, 24.0, 16.0, 12.0, 8.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0):
        probe({"*": 7}, rpm, "int4")
    print()
    print("== 混合（emb 保持 int8，其余 int4）：扫描 RMS_TARGET ==")
    for rpm in (32.0, 8.0, 4.0, 2.0, 1.0):
        probe({"emb": 127, "*": 7}, rpm, "emb=int8, rest int4")
    print()
    print("== 对照：全部 int8 ==")
    for rpm in (32.0,):
        probe({"*": 127}, rpm, "int8")
