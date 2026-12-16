# -*- coding: utf-8 -*-
"""int8 权重口径的 bit-exact 交叉验证（v21 BPE 9-bit）：ref_int.Tessera vs Torch TessNet(hard=True)。

口径（docs/66_int8.md §4 + results/exp/_v21_bpe_plan.md §6）：
  * 权重 = tools/tessera/trained.npz（= trained_bpe_i8.npz 的副本；float ckpt，per-tensor
    int8 量化 qmax=127, qmin=-127；可用 TESS_WEIGHTS 覆盖，Torch 侧默认读同一文件）；
  * Torch 侧用与 eval_modes.py / eval_i8_check.py 相同的 int8 patch：
      - q_ste(p, 127, -8) 的下界改成 -127；
      - quantize.W_QMAX = 127；
      - TessNet(hard=True)，再用 quantize.calibrate 标定出同一套 SH / per-channel 表；
  * prompt = gen_vectors.PROMPT（BPE 9-bit，默认 12 token）；比较 prefill 的 12×512 logits
    + 7 步贪心 decode 的 512 logits（共 8 步 × 512），逐 logit 整数相等，并核对
    int 权重 / SH / per-channel 表完全一致。
  * 通过打印 PASS，exit code 0；任何不一致打印 FAIL 并返回 1。

用法：python tools/tessera/check_i8_torch.py [--ckpt 路径] [--steps 8]
也可被 run_all.py 调用：main(weights=..., luts=..., sh=..., tables=..., ckpt=...)。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import quantize as Q          # noqa: E402
import ref_int as R           # noqa: E402
import gen_vectors as G       # noqa: E402

# 默认 ckpt 与 build_weights 同源：trained.npz = trained_bpe_i8.npz（TESS_WEIGHTS 可覆盖）
CKPT = Q.TRAINED
PROMPT = list(G.PROMPT)        # BPE 9-bit prompt（默认 12 token，与 gen_vectors 对拍口径对齐）
N_STEPS = G.N_STEPS            # prefill 后 8 个 logits 向量（每步 512 个）


def _mk_ref(weights, luts, sh, tables):
    """构造整数参考模型（sh/tables 由调用方传入，保证与 Torch 侧同一套）"""
    mul = {k: v[0] for k, v in tables.items()}
    shq = {k: v[1] for k, v in tables.items()}
    return R.Tessera(weights, luts, sh, mul, shq)


def _build_torch(ckpt, hard=True):
    """加载 Torch 参考：TessNet(hard=True) + int8 权重 patch + 同一套标定。"""
    import torch
    import train as T

    # int8 权重 patch（与 eval_modes.py / eval_i8_check.py 完全一致；防止重复叠加）
    if not getattr(T, "_t1_i8_patched", False):
        _orig_q_ste = T.q_ste

        def _q_ste_patched(p, denom, qmin):
            if denom == 127 and qmin == -8:
                qmin = -127
            return _orig_q_ste(p, denom, qmin)

        T.q_ste = _q_ste_patched
        T._t1_i8_patched = True
    Q.W_QMAX = 127
    net, info = T.load_net_from_npz(str(ckpt), hard=hard)
    return net, info, torch


def run(weights=None, luts=None, sh=None, tables=None, ckpt=None,
        n_steps=N_STEPS, verbose=True):
    """对拍入口；返回 dict(ok=..., detail=..., ...)。weights/sh/tables 为 None 时自行标定。"""
    t0 = time.perf_counter()
    ckpt = Path(ckpt) if ckpt else CKPT
    if weights is None or sh is None or tables is None:
        weights, _scales = Q.build_weights()
        luts = luts or R.default_luts()
        sh, _ma, _p, _e, tables = Q.calibrate(weights, luts)
    luts = luts or R.default_luts()

    # ---- 参考侧（ref_int）
    m = _mk_ref(weights, luts, sh, tables)
    ref_pref = m.prefill(PROMPT)
    ref_steps = [ref_pref[-1].copy()]
    for _ in range(n_steps - 1):
        ref_steps.append(m.decode_one(int(np.argmax(ref_steps[-1]))))

    # ---- Torch 侧
    net, info, torch = _build_torch(ckpt, hard=True)
    w_t = net.int_weights()
    w_same = all(np.array_equal(np.asarray(weights[k]).reshape(-1),
                                np.asarray(w_t[k]).reshape(-1))
                 for k in weights)
    sh_same = all(int(info["sh"][k]) == int(sh[k]) for k in R.SH_KEYS)
    tbl_same = all(
        np.array_equal(np.asarray(tables[k][0]), np.asarray(net.mul[k].cpu().numpy()).reshape(-1))
        and np.array_equal(np.asarray(tables[k][1]), np.asarray(net.shq[k].cpu().numpy()).reshape(-1))
        for k in tables)

    with torch.no_grad():
        seq = list(PROMPT)
        t_pref = net(torch.tensor([seq], dtype=torch.long))[0].numpy().astype(np.int64)
        t_steps = [t_pref[-1].copy()]
        for _ in range(n_steps - 1):
            seq.append(int(np.argmax(t_steps[-1])))
            lg = net(torch.tensor([seq], dtype=torch.long))[0, -1].numpy().astype(np.int64)
            t_steps.append(lg)

    pref_ok = np.array_equal(ref_pref, t_pref)
    steps_ok = all(np.array_equal(a, b) for a, b in zip(ref_steps, t_steps))
    ref_all = np.concatenate([ref_pref.reshape(-1)] + [s.reshape(-1) for s in ref_steps])
    t_all = np.concatenate([t_pref.reshape(-1)] + [s.reshape(-1) for s in t_steps])
    n_cmp = int(ref_all.size)
    n_diff = int(np.sum(ref_all != t_all))
    max_diff = int(np.abs(ref_all - t_all).max()) if n_diff else 0
    argmax_ok = all(int(np.argmax(a)) == int(np.argmax(b))
                    for a, b in zip(ref_steps, t_steps))
    ok = bool(pref_ok and steps_ok and w_same and sh_same and tbl_same and n_diff == 0)
    dt = time.perf_counter() - t0
    detail = (f"ref_int vs Torch(hard=True,int8) ckpt={ckpt.name}，prompt {len(PROMPT)} token"
              f"（BPE 9-bit {PROMPT}）："
              f"prefill {ref_pref.shape[0]}×{ref_pref.shape[1]}={'一致' if pref_ok else '不一致'}，"
              f"后 {n_steps} 步 logits 逐 logit 相等={steps_ok}；比较 {n_cmp} 个 logits，"
              f"不等 {n_diff} 个，max|diff|={max_diff}；argmax {n_steps}/{n_steps} 一致={argmax_ok}；"
              f"int 权重一致={w_same}，SH 一致={sh_same}，per-channel 表一致={tbl_same}；"
              f"argmax={[int(np.argmax(s)) for s in ref_steps]}（{dt:.1f}s）")
    res = {"ok": ok, "detail": detail, "n_logits": n_cmp, "n_diff": n_diff,
           "max_diff": max_diff, "prefill_ok": bool(pref_ok), "steps_ok": bool(steps_ok),
           "w_same": bool(w_same), "sh_same": bool(sh_same), "tbl_same": bool(tbl_same),
           "argmax": [int(np.argmax(s)) for s in ref_steps]}
    if verbose:
        print(f"[check_i8_torch] {detail}")
        print(f"[check_i8_torch] {'PASS' if ok else 'FAIL'}")
    return res


def main(argv=None, **kw):
    ap = argparse.ArgumentParser(description="ref_int vs Torch int8 bit-exact 交叉验证")
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--steps", type=int, default=N_STEPS)
    a = ap.parse_args(argv)
    res = run(ckpt=a.ckpt, n_steps=a.steps, **kw)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
