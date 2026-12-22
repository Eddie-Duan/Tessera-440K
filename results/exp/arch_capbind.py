# -*- coding: utf-8 -*-
"""softcap 变体的「cap 到底吃没吃到」离线分析（纯 CPU，不占 GPU；numpy + torch）。

背景：`_probe_arch.py::logit_stats` 是在 `net(xb)` 输出上量的，而 SoftcapTess 的输出已经被
cap*tanh 压过，所以 `frac_abs_gt_cap` 恒为 0，不能说明 cap 是否真的剪到了 raw logits。
本脚本从已保存的 `arch_<variant>.npz` 权重出发，用 `ProbeTess.forward` 直接取 **cap 之前的
raw logits**（与训练/评测同权重、同 val 前 8 个 batch，seq=128、batch=32、seed=1234），量：
  raw 幅度（maxabs / std）、|raw|>cap 的比例（饱和比例）、|raw|>0.5cap / 0.8cap 比例、
  cap 造成的最大/平均压缩量 |raw - cap*tanh(raw/cap)|、以及把同一 cap 施加到 control 权重上
  的「反事实」触发比例（cap 对基线是否本来就会剪到）。
对 control 只做反事实统计（cap=10 / cap=30 各一组）。

用法:
  python -X utf8 results/exp/arch_capbind.py                 # 所有已存在的 arch_*.npz（control 必选）
  python -X utf8 results/exp/arch_capbind.py --variants softcap10 softcap30 control
输出: results/exp/arch_capbind.json + results/exp/arch_capbind.log
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""     # 强制 CPU：本脚本绝不碰 GPU

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import torch                                  # noqa: E402
import _probe_arch as PA                      # noqa: E402

torch.set_num_threads(2)
PC, TD = PA.PC, PA.TD
N_BATCH = 8
OUT_JSON = HERE / "arch_capbind.json"
OUT_LOG = HERE / "arch_capbind.log"

_LINES = []


def log(msg):
    print(msg, flush=True)
    _LINES.append(msg)


def raw_logits(net, x):
    """cap 之前的 raw logits（对 SoftcapTess 同样走 ProbeTess.forward）。"""
    return PC.ProbeTess.forward(net, x)


def analyze(name, va_b, caps):
    ck = HERE / f"arch_{name}.npz"
    if not ck.exists():
        log(f"[skip] {ck.name} 不存在")
        return None
    blob = torch.load(ck, map_location="cpu", weights_only=False)
    net = PA.VARIANTS[name](PA.LAYERS, PA.FFN, seed=20261210, qweights=False)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    n = 0
    vals = []                                  # 存抽样后的 raw（float32，内存可控：8 batch*32*128*512=16.8M*4B=67MB）
    with torch.no_grad():
        for xb, _yb in va_b[:N_BATCH]:
            xb = xb.cpu() if torch.is_tensor(xb) else torch.as_tensor(xb)
            raw = raw_logits(net, xb).float()
            vals.append(raw.reshape(-1, raw.shape[-1]).numpy())
    R = np.concatenate(vals, axis=0)           # (N, V) raw logits
    n = int(R.size)
    absr = np.abs(R)
    out = {
        "variant": name,
        "n_logits": n,
        "raw_maxabs": round(float(absr.max()), 4),
        "raw_std": round(float(R.std(axis=-1).mean()), 4),      # 逐 token 跨 vocab 的 std 均值
        "raw_mean_abs": round(float(absr.mean()), 4),
        "raw_mean": round(float(R.mean()), 4),                  # 全局均值（centering 前）
        "raw_token_mean_abs": round(float(np.abs(R.mean(axis=-1)).mean()), 4),  # 逐 token 均值的平均绝对值（centering 偏移量）
    }
    cap_list = caps if caps else []
    if name.startswith("softcap"):
        cap_list = [float(getattr(net, "cap", 10.0 if name == "softcap10" else 30.0))] + list(caps)
    # 去重保序
    seen, cl = set(), []
    for c in cap_list:
        if c not in seen:
            seen.add(c)
            cl.append(float(c))
    out["caps"] = {}
    for c in cl:
        capped = c * np.tanh(R / c)
        diff = np.abs(R - capped)
        out["caps"][f"{c:g}"] = {
            "frac_gt_cap": round(float((absr > c).mean()), 6),
            "frac_gt_0.8cap": round(float((absr > 0.8 * c).mean()), 6),
            "frac_gt_0.5cap": round(float((absr > 0.5 * c).mean()), 6),
            "frac_gt_0.25cap": round(float((absr > 0.25 * c).mean()), 6),
            "max_abs_compress": round(float(diff.max()), 5),
            "mean_abs_compress": round(float(diff.mean()), 6),
            "capped_maxabs": round(float(np.abs(capped).max()), 4),
            "capped_std": round(float(capped.std(axis=-1).mean()), 4),
            "mean_sign_flip": 0.0,
        }
    out["arch_is_softcap"] = name.startswith("softcap")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=None,
                    help="默认：control + 所有已存在 ckpt 的 softcap 变体")
    ap.add_argument("--caps", nargs="*", type=float, default=[10.0, 30.0],
                    help="反事实 cap 列表（用于 control 与所有变体）")
    a = ap.parse_args()
    names = a.variants
    if names is None:
        names = ["control"] + [n for n in ("softcap10", "softcap30") if (HERE / f"arch_{n}.npz").exists()]
    va = np.load(PC.TOKDIR / "val_tokens.npy").astype(np.int64)
    va_b = list(TD.batches(va, PA.SEQ, 32, 24, 1234))
    log(f"[capbind] start {datetime.now().isoformat(timespec='seconds')}  variants={names}  val batches[:{N_BATCH}] of {len(va_b)}")
    res = {"created": datetime.now().isoformat(timespec="seconds"), "val_batches": N_BATCH,
           "val_tokens_per_batch": 32 * PA.SEQ, "note": "raw = ProbeTess.forward(net, x) = pre-softcap logits; same weights as arch_<v>.npz", "variants": {}}
    old = {}
    if OUT_JSON.exists():
        try:
            old = json.loads(OUT_JSON.read_text(encoding="utf-8")).get("variants", {})
        except Exception:  # noqa: BLE001
            old = {}
    for nm in names:
        r = analyze(nm, va_b, a.caps)
        if r is None:
            continue
        old[nm] = r
        res["variants"][nm] = old[nm]
        log(f"[{nm}] raw maxabs={r['raw_maxabs']:.3f} std={r['raw_std']:.4f} meanabs={r['raw_mean_abs']:.4f}  " +
            "  ".join(f"cap{c}: >cap={v['frac_gt_cap']*100:.3f}% >.8cap={v['frac_gt_0.8cap']*100:.3f}% maxCompress={v['max_abs_compress']:.3f}"
                      for c, v in r["caps"].items()))
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_LOG.write_text("\n".join(_LINES) + "\n", encoding="utf-8")
    log(f"[saved] {OUT_JSON}  {OUT_LOG}")


if __name__ == "__main__":
    main()
