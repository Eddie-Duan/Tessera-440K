# -*- coding: utf-8 -*-
"""FFN 宽度 probe（临时实验，不改生产）：FFN=320→384/448 的 8k 筛选 + eval-v2 全量评测。

用法（仓库根目录）:
  .venv_gpu\\Scripts\\python.exe -u tools\\tessera\\ffn_probe.py --ffns 384,448 --steps 8000
输出: results/exp/ffn_probe.json / ffn_probe.log；ckpt 在 tools/tessera/exp/F{ffn}_8k.npz。
不改 mem/、rtl/、tools/tessera/trained*.npz 等任何生产文件。

做法：进程内把 ref_int.LAYOUT 的 gate/up/down 形状改成 F，其余与 S0 配方逐项相同
（seq64×b64、corpus_en、teacher.npz、T=1.0、α=0.5、lr 3e-4、warmup 500、recal 250、
seed 20261210、8k 步）；S0 与各变体都在同一进程里按 eval_v2 全量窗口口径重评，
做配对 bootstrap（同一批窗口）比较 Δacc。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

# 本 probe 的基线与 F384/F448 变体都从 FFN=320 出发（生产当前默认已是 448，这里显式钉住 320）
os.environ.setdefault("TESS_FFN", "320")

import ref_int as R          # noqa: E402
import train_distill as TD   # noqa: E402
import eval_v2 as EV         # noqa: E402

EVAL_FILES = ["eval_old_100k.bin", "eval_new_1m.bin"]
SEQS = [64, 128]
# σ_uni 取自 results/eval_v2/results.json（v16 生产 ckpt 的 temp_uni）
SIGMA_UNI = {
    ("eval_old_100k", 64): 35171.52,
    ("eval_old_100k", 128): 35044.38,
    ("eval_new_1m", 64): 34721.4,
    ("eval_new_1m", 128): 34709.92,
}
BATCH = 64
N_BOOT = 500
SEED = 20261210
BASE_PARAMS = 393728


def log(msg: str) -> None:
    print(msg, flush=True)


def patch_ffn(F: int) -> int:
    """把 R.LAYOUT 的 FFN 形状改成 F（gate/up 行、down 列），偏移顺序重排。返回 FFN 参数总数。"""
    new = []
    off = 0
    for name, _o, rows, cols in R.LAYOUT:
        if name.endswith((".gate", ".up")):
            rows = F
        elif name.endswith(".down"):
            cols = F
        new.append((name, off, rows, cols))
        off += rows * cols
    R.LAYOUT = new
    R.F = F
    R.TOTAL_PARAMS = off
    R.WEIGHT_PARAMS = sum(r * c for n, _o, r, c in new if not R.is_gamma(n))
    R.GAMMA_PARAMS = R.TOTAL_PARAMS - R.WEIGHT_PARAMS
    R.I4_PARAMS = sum(r * c for n, _o, r, c in new
                      if not R.is_gamma(n) and n not in R.I8_TENSORS)
    return sum(r * c for n, _o, r, c in new if n.endswith((".gate", ".up", ".down")))


def eval_ckpt(net, dev, tag: str):
    """按 eval_v2 口径全量评（acc 原始 logits argmax；CE_uni 用 v16 的 σ_uni）。"""
    out, wins = {}, {}
    for ef in EVAL_FILES:
        label, tok, _info = EV.load_eval(ef, EV.DATA_DIR, EV.CORPUS)
        for seq in SEQS:
            x, y = EV.make_windows(tok, seq)
            so, _raw = EV.measure_temp(net, x, seq, dev, BATCH)
            uni = SIGMA_UNI[(label, seq)]
            wa, wc = EV.eval_windows(net, x, y, seq, dev, BATCH,
                                     {"cal": so, "uni": uni, "t1": 1.0})
            b = EV.bootstrap_means({"acc": wa}, N_BOOT, 1234)
            s = EV.summarize(wa, b["acc"])
            key = f"{label}|{seq}"
            out[key] = {
                "acc": round(s["point"] * 100, 3),
                "acc_ci": [round(s["ci"][0] * 100, 3), round(s["ci"][1] * 100, 3)],
                "ce_uni": round(float(wc["uni"].mean()), 4),
                "bpb_uni": round(float(wc["uni"].mean()) / math.log(2), 4),
                "ce_cal": round(float(wc["cal"].mean()), 4),
                "temp_own": round(so, 1),
                "n_win": int(x.shape[0]),
                "n_tokens": int(x.size),
            }
            wins[key] = wa
            log(f"[eval {tag}] {key}: acc {out[key]['acc']:.3f} {out[key]['acc_ci']}  "
                f"CE_uni {out[key]['ce_uni']:.4f}  CE_cal {out[key]['ce_cal']:.4f}")
    return out, wins


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ffns", default="384,448")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default=str(ROOT / "results" / "exp" / "ffn_probe.json"))
    a = ap.parse_args()

    import torch
    dev = torch.device("cuda")
    res = {
        "_note": "FFN 宽度 probe：同 S0 配方（8k、seq64×b64、corpus_en）只改 FFN；非部署实验；"
                 "acc=eval_v2 全量窗口口径；Δacc 为与 S0 的配对 bootstrap（同一批窗口）",
        "steps": a.steps, "seq": a.seq, "batch": a.batch, "seed": SEED,
        "variants": {},
    }

    # 基线 S0（FFN=320），未 patch 状态
    s0 = HERE / "exp" / "S0.npz"
    log(f"[eval S0] {s0}")
    net0 = TD.load_student(str(s0), dev, hard=True)
    net0.eval()
    out0, win0 = eval_ckpt(net0, dev, "S0")
    res["variants"]["S0"] = {"ffn": 320, "params": R.TOTAL_PARAMS, "ckpt": str(s0), "eval": out0}
    del net0
    torch.cuda.empty_cache()

    for fs in a.ffns.split(","):
        F = int(fs)
        n_ffn = patch_ffn(F)
        log(f"\n=== FFN={F}: FFN params={n_ffn}（原 245,760，+{n_ffn - 245760}）；"
            f"TOTAL={R.TOTAL_PARAMS}（原 {BASE_PARAMS}，+{R.TOTAL_PARAMS - BASE_PARAMS}，"
            f"int4 新增 {(R.TOTAL_PARAMS - BASE_PARAMS) // 2} B）")
        out_path = HERE / "exp" / f"F{F}_{a.steps // 1000}k.npz"
        args = argparse.Namespace(
            seed=SEED, device="cuda", data=str(TD.DATA), seq=a.seq, batch=a.batch,
            steps=a.steps, lr=3e-4, warmup=500, recal=250, T=1.0, alpha=0.5,
            teacher=str(TD.TEACHER), phase="float", init="", out=str(out_path),
            val_every=500, sanitize=1)
        meta, net = TD.run_distill(args)
        net.eval()
        # 12/15 修：run_distill 返回的 net 带 best 权重但表是最后一步的（best≠末步时虚低，
        # 30k 探针曾报 40.57 而重标定后是 44.19）。评测必须走部署口径 load_student 重标定。
        net = TD.load_student(str(out_path), dev, hard=True)
        outv, winv = eval_ckpt(net, dev, f"F{F}")
        paired = {}
        for key, wa in winv.items():
            arr = {"d": wa - win0[key]}
            b = EV.bootstrap_means(arr, N_BOOT, 1234)
            s = EV.summarize(arr["d"], b["d"])
            paired[key] = {
                "delta_acc_pt": round(s["point"] * 100, 3),
                "ci": [round(s["ci"][0] * 100, 3), round(s["ci"][1] * 100, 3)],
                "p_gt0": round(float((b["d"] > 0).mean()), 3),
            }
            log(f"[Δacc vs S0 {key}] {paired[key]['delta_acc_pt']:+.3f} {paired[key]['ci']} "
                f"P(>0)={paired[key]['p_gt0']}")
        res["variants"][f"F{F}"] = {
            "ffn": F, "params": R.TOTAL_PARAMS,
            "delta_params": R.TOTAL_PARAMS - BASE_PARAMS,
            "i4_bytes_added": (R.TOTAL_PARAMS - BASE_PARAMS) // 2,
            "ckpt": str(out_path),
            "train": {k: meta.get(k) for k in ("steps", "seconds", "val_loss", "val_acc", "lscale", "tscale")},
            "eval": outv,
            "delta_vs_S0": paired,
        }
        del net
        torch.cuda.empty_cache()

    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"\n[save] {a.out}")


if __name__ == "__main__":
    main()
