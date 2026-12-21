# -*- coding: utf-8 -*-
"""_ablate_fp.py — 12/21 夜 实验②：int8 定点税细项消融（Q15 requant / exp8 / rope17）。

用法:
  python results/exp/_ablate_fp.py --variant base --steps 15000 --seed 20261210
  python results/exp/_ablate_fp.py --variant q15  --steps 15000 --seed 20261210
  python results/exp/_ablate_fp.py --variant exp8 --steps 15000 --seed 20261210
  python results/exp/_ablate_fp.py --variant rope17 --steps 15000 --seed 20261210
  python results/exp/_ablate_fp.py --variant exp8 --skip-train   # 复用已有 ckpt 只重评测

变体（全部运行时 monkeypatch，不改生产文件；训练后同一进程内按 eval_bpe_i8 协议评测）:
  base   : 生产口径（== _ablate_struct --variant norm_exact 的软路径；seed 20261210 = s10）
  q15    : per-channel 表改 Q15 尾数：MUL=round(127*2^(15+SH)/M)（≈Q7×128，16-bit），
           返回 (MUL, SH+8) —— 所有代码统一按 `7+shq` 位移，等效 15+SH，不改 lin/ref_int。
  exp8   : R.EXP_STEP=8.0（LUT 温度翻倍）+ LUT[31]=LUT[32]=0（截断/掩码项保持严格 0）；
           重写 TessNet.attn：hard 用新 LUT，soft 用 e=where(d>=31,0,exp(-d/8)) 与 hard 对齐。
  rope17 : R.ROPE_Q=17，default_luts 的 cos/sin ×4（Q15→Q17）；
           TessNet.rope / ref_int._rope 均读 R.ROPE_Q，自动跟随。

结果写到 results/exp/abl_fp_<variant>.json（含 old/new seq128 的 acc/CI/bpb/CI/sigma）。
ckpt 写到 tools/tessera/bpe/abl_fp_<variant>.npz。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))

import exp_bpe_i8 as M  # noqa: E402  必须先导入：装上 W_QMAX=127 / Q_STE / 标定钩子
import exp_bpe as EX  # noqa: E402
import train as T  # noqa: E402
import train_distill as TD  # noqa: E402
import eval_bpe as EB  # noqa: E402
import ref_int as R  # noqa: E402
import bpe as B  # noqa: E402
import quantize as Q  # noqa: E402

CALIB = [80, 388, 96, 61, 3]
VARIANTS = ("base", "q15", "exp8", "rope17")

_ORIG_ROW_TABLES = Q.row_tables
_ORIG_DEFAULT_LUTS = R.default_luts
_ORIG_ATTN = T.TessNet.attn
_ORIG_EXP_STEP = float(R.EXP_STEP)
_ORIG_ROPE_Q = int(R.ROPE_Q)


# ---------------------------------------------------------------- 变体补丁
def _q15_row_tables(m):
    """Q15 尾数版逐行表：MUL≈127·2^(15+SH)/M（16-bit），shq 加 8 让 7+shq=15+SH。"""
    Mx = np.maximum(np.asarray(m, dtype=np.int64), 1)
    shq = np.array([max(0, R.bitlen(int(v)) - 8) for v in Mx], dtype=np.int64)
    num = 127 * np.left_shift(np.int64(1), (15 + shq).astype(np.int64))
    mul = (num + (Mx >> 1)) // Mx
    mul = np.clip(mul, 1, 65535).astype(np.int64)
    return mul, (shq + 8).astype(np.int64)


def _luts_exp8():
    luts = _ORIG_DEFAULT_LUTS()
    lut = np.array([min(127, int(round(128.0 * math.exp(-d / 8.0)))) for d in range(33)],
                   dtype=np.int64)
    lut[31] = 0
    lut[32] = 0
    luts["exp"] = lut
    return luts


def _luts_rope17():
    """Q17 版 RoPE 表：按角度公式重算 round(cos·(2^17−1))（不是 Q15 表 ×4，×4 与 Q15 逐位等价）。"""
    luts = _ORIG_DEFAULT_LUTS()
    cos = np.zeros((R.TMAX, R.HD // 2), dtype=np.int64)
    sin = np.zeros((R.TMAX, R.HD // 2), dtype=np.int64)
    for i in range(R.HD // 2):
        theta = 10000.0 ** (-2.0 * i / R.HD)
        for p in range(R.TMAX):
            ang = p * theta
            cos[p, i] = int(round(math.cos(ang) * 131071))
            sin[p, i] = int(round(math.sin(ang) * 131071))
    luts["cos"] = cos
    luts["sin"] = sin
    return luts


def _attn_exp8(self, q, k, v, layer: int):
    """exp8 变体：温度 8 的 LUT + 截断项 e=0；soft 路径与 hard 对齐（d>=31 → 0）。"""
    B_, T_, _ = q.shape
    qh = q.reshape(B_, T_, R.H, R.HD).transpose(1, 2)
    kh = k.reshape(B_, T_, R.KVH, R.HD).transpose(1, 2)
    vh = v.reshape(B_, T_, R.KVH, R.HD).transpose(1, 2)
    kh = kh.repeat_interleave(R.QPG, dim=1)
    vh = vh.repeat_interleave(R.QPG, dim=1)
    s32 = qh @ kh.transpose(-1, -2)
    s = self.rs.sat8(self.rs.shift(s32, R.SCORE_SH))
    mask = torch.triu(torch.ones(T_, T_, dtype=torch.bool, device=s.device), diagonal=1)
    s = s.masked_fill(mask, float("-inf"))
    m = s.max(dim=-1, keepdim=True).values
    d = torch.clamp(m - s, max=31.0)              # -inf → 31
    if self.hard:
        e = self.exp_lut[d.long()]                # 新 LUT：d=31 → 0
        S = e.sum(-1, keepdim=True)
        Rr = torch.div(torch.full_like(S, 1 << 30), S, rounding_mode="floor")
        p_h = self.rs.sat8(torch.div(e * Rr, 1 << 23,
                                     rounding_mode="floor").to(torch.float32))
        es = torch.where(d >= 31.0, torch.zeros_like(d), torch.exp(-d / 8.0))
        p_s = self.rs.sat8(128.0 * es / es.sum(-1, keepdim=True))
        p = p_h + (p_s - p_s.detach())
    else:
        e = torch.where(d >= 31.0, torch.zeros_like(d), torch.exp(-d / 8.0))
        p = self.rs.sat8(128.0 * e / e.sum(-1, keepdim=True))
    y = p @ vh
    y = self.rs.sat8(self.rs.shift(y, int(self.sh[f"SH_AV_L{layer}"])))
    return y.transpose(1, 2).reshape(B_, T_, R.H * R.HD)


def apply_variant(name: str):
    Q.row_tables = _ORIG_ROW_TABLES
    R.default_luts = _ORIG_DEFAULT_LUTS
    T.TessNet.attn = _ORIG_ATTN
    R.EXP_STEP = _ORIG_EXP_STEP
    R.ROPE_Q = _ORIG_ROPE_Q
    if name == "base":
        return
    if name == "q15":
        Q.row_tables = _q15_row_tables
    elif name == "exp8":
        R.EXP_STEP = 8.0
        R.default_luts = _luts_exp8
        T.TessNet.attn = _attn_exp8
    elif name == "rope17":
        R.ROPE_Q = 17
        R.default_luts = _luts_rope17
    else:
        raise SystemExit(f"unknown variant: {name}")


# ---------------------------------------------------------------- 评测
def eval_ckpt(ckpt, dev, n_boot=2000, evals=("old", "new")):
    tz = B.load_tokenizer(BPE / "tokenizer.json")
    plens = np.asarray(B.token_byte_lens(tz), dtype=np.float64)
    t0 = time.perf_counter()
    net = TD.load_student(str(ckpt), dev, hard=True)
    out = {"load_s": round(time.perf_counter() - t0, 1)}
    for ev in evals:
        raw_path, raw = EB.load_eval_raw(ev)
        tok_file = BPE / ("eval_old_tokens.npy" if ev == "old" else "eval_new_tokens.npy")
        ptok = np.load(tok_file).astype(np.int64)
        r = EB.eval_stream(net, ptok, plens, 128, dev, 32, n_boot=n_boot)
        out[ev] = {
            "acc_pct": round(float(r["acc_pct"]), 3),
            "acc_ci_pct": [round(float(x), 3) for x in r["acc_ci_pct"]],
            "bpb": round(float(r["own"]["bpb_cal"]), 5),
            "bpb_ci": [round(float(x), 5) for x in r["own"]["bpb_cal_ci"]],
            "sigma": round(float(r["sigma_own"]), 1),
        }
        print(f"[eval] {ckpt.name} {ev}: acc={out[ev]['acc_pct']:.3f}% "
              f"CI={out[ev]['acc_ci_pct']} bpb={out[ev]['bpb']:.5f} "
              f"CI={out[ev]['bpb_ci']} sigma={out[ev]['sigma']:.1f} "
              f"({r['seconds']}s)", flush=True)
    return out


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--steps-eval", type=int, default=0, help=">0 只跑这么多步的快速冒烟")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--evals", default="old,new")
    a = ap.parse_args()

    dev = torch.device(a.device)
    tag = a.variant
    ckpt = Path(a.ckpt) if a.ckpt else BPE / f"abl_fp_{tag}.npz"
    out_json = Path(a.out) if a.out else HERE / f"abl_fp_{tag}.json"
    steps = a.steps_eval or a.steps

    apply_variant(a.variant)
    print(f"[abl_fp] variant={tag} seed={a.seed} steps={steps} device={a.device}", flush=True)

    meta = None
    if not a.skip_train:
        M.pin_calib(CALIB)
        EX.install(BPE)
        ns = EX.base_args(steps=steps, seq=128, batch=32, lr=a.lr, warmup=500,
                          recal=250, val_every=500, init="", out=str(ckpt),
                          teacher=str(BPE / "teacher_bpe.npz"), T=1.0, alpha=0.5,
                          phase="float", sanitize=1, seed=a.seed, device=a.device)
        t0 = time.perf_counter()
        meta, net = TD.run_distill(ns)
        meta = dict(meta) if isinstance(meta, dict) else {"meta": str(meta)}
        meta["seconds_this_run"] = round(time.perf_counter() - t0, 1)
        print(f"[abl_fp] train done wall={meta['seconds_this_run']}s ckpt={ckpt}", flush=True)
    else:
        print(f"[abl_fp] skip-train，复用 {ckpt}", flush=True)
        if not ckpt.exists():
            raise SystemExit(f"ckpt missing: {ckpt}")

    ev = eval_ckpt(ckpt, dev, n_boot=a.n_boot,
                   evals=tuple(x.strip() for x in a.evals.split(",") if x.strip()))
    rec = {
        "variant": tag, "seed": a.seed, "steps": steps, "lr": a.lr,
        "ckpt": str(ckpt), "ckpt_sha256": _sha(ckpt),
        "calib_tokens": CALIB, "meta": meta, "eval": ev,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_json.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[abl_fp] wrote {out_json.name}", flush=True)


def _sha(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    main()
