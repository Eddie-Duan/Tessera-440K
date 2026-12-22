# -*- coding: utf-8 -*-
"""C 组附加诊断：softcap10 的 bpb 收益是「后处理校准」还是必须重训？（纯 CPU，不占 GPU）

问题：softcap10 训练后 bpb 显著变好（old −0.021 / new −0.024）但 new acc −0.15pp，且 capbind 显示
模型把 raw logits 整体偏移到 mean≈−2.83、让 tanh 在低分 tail 处压缩更多。若把同样的「偏移+tanh」
**直接后处理**到 control 的 logits 上（不重训）就能拿到大部分 bpb 收益，则该收益本质是输出层校准/
非线性温度，而不是需要改权重的架构收益；反之若只有重训后的权重才有效，则必须带 softcap 重训。

做两件事（fp32 代理权重，eval 口径与 arch_<v>.json 完全一致：old_100k 335 窗 / new_1m 3350 窗，
seq=128，own-σ=前 32 窗逐 token z 的 vocab std 均值 clamp≥1.0，bpb=seq*Σwce/(ln2*Σwin_bytes)）：
 A. control 权重（raw logits z）上做后处理变换，各算 bpb/acc/σ 与 paired Δ vs identity：
      identity / cap30 / cap10 / 10·tanh((z+δ)/10), δ∈{−1,−2,−2.33,−3,−4} / 30·tanh((z−2.33)/30)
 B. softcap10 权重（raw z 取 cap 之前）上做：native=10·tanh(z/10)（应复现 arch_softcap10.json）、
      raw(no cap)=z（去掉 cap 会怎样）、cap30=30·tanh(z/30)、10·tanh((z+δ)/10) 再加偏移。
报告每组 bpb / acc / σ 与 paired Δ（vs 该模型 reference：control=identity；softcap10=native）。

用法:
  python -X utf8 results/exp/arch_posthoc.py                    # 全量（CPU，约 5–10 分钟）
  python -X utf8 results/exp/arch_posthoc.py --max-batches 4    # 快速计时/冒烟（只跑前 4 个 batch）
输出: results/exp/arch_posthoc.json + arch_posthoc.log
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = ""     # 强制 CPU：不占 GPU

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import torch                                  # noqa: E402
import _probe_arch as PA                      # noqa: E402

torch.set_num_threads(2)
PC, TD, EV, B = PA.PC, PA.TD, PA.EV, PA.B
LN2 = math.log(2.0)
SEQ, BATCH, N_BOOT = 128, 32, 2000
BOOT_SEED = 20261215
OUT_JSON = HERE / "arch_posthoc.json"
OUT_LOG = HERE / "arch_posthoc.log"

_LINES = []


def log(msg):
    print(msg, flush=True)
    _LINES.append(msg)


# ------------------------------------------------------------------ transforms
def _tanhcap(z, cap, shift=0.0):
    return cap * torch.tanh((z + shift) / cap)


def transforms_for(model, delta_list):
    """返回 {name: fn(z_raw)->z_out}；z_raw 为 cap 之前的 raw logits。"""
    if model not in ("control", "softcap10"):
        # 其余变体：只做固定温度扫描 / own-σ 复现（native 输出 = identity）
        return {"identity": lambda z: z}
    if model == "control":
        tr = {
            "identity": lambda z: z,
            "cap30": lambda z: _tanhcap(z, 30.0),
            "cap10": lambda z: _tanhcap(z, 10.0),
            "tanh30_shift-2.33": lambda z: _tanhcap(z, 30.0, -2.33),
            "tanh5_shift-2.33": lambda z: _tanhcap(z, 5.0, -2.33),
            "tanh20_shift-2.33": lambda z: _tanhcap(z, 20.0, -2.33),
            # 每 token 温度归一（z-score）：非全局温度，形状不变但逐 token 硬度对齐；argmax 不变
            "zscore_token": lambda z: (z - z.mean(-1, keepdim=True)) / z.std(-1, keepdim=True).clamp(min=0.25),
        }
        for d in delta_list:
            tr[f"tanh10_shift{d:+.1f}"] = (lambda z, d=d: _tanhcap(z, 10.0, d))
        return tr
    # softcap10 weights
    tr = {
        "native(cap10)": lambda z: _tanhcap(z, 10.0),
        "raw(no cap)": lambda z: z,
        "cap30": lambda z: _tanhcap(z, 30.0),
        "zscore_token": lambda z: (z - z.mean(-1, keepdim=True)) / z.std(-1, keepdim=True).clamp(min=0.25),
    }
    for d in delta_list:
        tr[f"tanh10_shift{d:+.1f}"] = (lambda z, d=d: _tanhcap(z, 10.0, d))
    return tr


# ------------------------------------------------------------------ one model
def eval_model(model, delta_list, max_batches=0, temps=(0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5)):
    ck = HERE / f"arch_{model}.npz"
    blob = torch.load(ck, map_location="cpu", weights_only=False)
    net = PA.VARIANTS[model](PA.LAYERS, PA.FFN, seed=20261210, qweights=False)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    tr = transforms_for(model, delta_list)
    trs = list(tr.keys())
    ref = "native(cap10)" if model == "softcap10" else "identity"
    res = {"variant": model, "ref": ref, "old": {}, "new": {}}

    for which in ("old", "new"):
        tz = B.load_tokenizer(PC.TOKDIR / "tokenizer.json")
        plens = np.asarray(B.token_byte_lens(tz), dtype=np.float64)
        tokf = PC.TOKDIR / ("eval_old_tokens.npy" if which == "old" else "eval_new_tokens.npy")
        ptok = np.load(tokf)
        x, y = PA.EB.make_windows_int(ptok, SEQ)
        if max_batches:
            n_win = min(max_batches * BATCH, int(x.shape[0]))
            x, y = x[:n_win], y[:n_win]
        else:
            n_win = int(x.shape[0])
        yl = plens[y.astype(np.int64)]
        win_bytes = yl.sum(axis=1)
        # pass 1: σ from first 32 windows (EV.N_TEMP_WIN) on transformed centered logits
        n_t = min(EV.N_TEMP_WIN, n_win)
        with torch.no_grad():
            xb = torch.from_numpy(x[:n_t].astype(np.int64))
            # σ 必须取自与 pass 2 相同的 logits（control/softcap10: pre-cap raw；其余: net 自身输出）
            if model in ("control", "softcap10"):
                zr = PC.ProbeTess.forward(net, xb).float()
            else:
                zr = net(xb).float()
            sig = {}
            for k in trs:
                zo = tr[k](zr)
                zc = zo - zo.mean(-1, keepdim=True)
                raw = float(zc.std(-1).mean().item())
                sig[k] = max(raw, 1.0)
        # pass 2: full windows
        wce = {k: np.empty(n_win, dtype=np.float64) for k in trs}
        wacc = {k: np.empty(n_win, dtype=np.float64) for k in trs}
        wce_t = {float(t): np.empty(n_win, dtype=np.float64) for t in temps}
        # reference transform applied to raw = 模型自身输出（control: raw；softcap10: native=10·tanh(raw/10)）
        out_fn = tr[ref]
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, n_win, BATCH):
                e = min(s + BATCH, n_win)
                xb = torch.from_numpy(x[s:e].astype(np.int64))
                yb = torch.from_numpy(y[s:e].astype(np.int64))
                # control / softcap10：取 pre-cap raw（ProbeTess.forward）；其余变体：取模型自身输出 net(x)
                if model in ("control", "softcap10"):
                    zr = PC.ProbeTess.forward(net, xb).float()
                else:
                    zr = net(xb).float()
                flat_y = yb.reshape(-1)
                for k in trs:
                    zo = tr[k](zr)
                    wacc[k][s:e] = (zo.argmax(-1) == yb).sum(-1).double().numpy() / SEQ
                    zc = zo - zo.mean(-1, keepdim=True)
                    ce = torch.nn.functional.cross_entropy((zc / sig[k]).reshape(-1, PC.V), flat_y, reduction="none")
                    wce[k][s:e] = ce.view(e - s, SEQ).double().sum(-1).numpy() / SEQ
                zo = out_fn(zr)
                zc = zo - zo.mean(-1, keepdim=True)
                for t in temps:
                    ce = torch.nn.functional.cross_entropy((zc / t).reshape(-1, PC.V), flat_y, reduction="none")
                    wce_t[float(t)][s:e] = ce.view(e - s, SEQ).double().sum(-1).numpy() / SEQ
        tot_b = float(win_bytes.sum())
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, n_win, size=(N_BOOT, n_win))
        wb_sum = win_bytes[idx].sum(axis=1)

        def bpb_of(w):
            return float(SEQ * w.sum() / (LN2 * tot_b))

        def bpb_boot(w):
            return SEQ * w[idx].sum(axis=1) / (LN2 * wb_sum)

        ref_b = bpb_of(wce[ref])
        ref_bb = bpb_boot(wce[ref])
        ref_acc = float(wacc[ref].mean())
        ref_acc_b = wacc[ref][idx].mean(axis=1)
        out = {}
        for k in trs:
            b = bpb_of(wce[k])
            acc = float(wacc[k].mean())
            db = b - ref_b
            if k == ref:
                dci = [0.0, 0.0]
                p = 1.0
                daci = [0.0, 0.0]
                pacc = 1.0
            else:
                d = bpb_boot(wce[k]) - ref_bb
                dci = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
                p = 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean()))
                da = (wacc[k] - wacc[ref])[idx].mean(axis=1) * 100.0
                daci = [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))]
                pacc = 2.0 * min(float((da <= 0).mean()), float((da >= 0).mean()))
            out[k] = {
                "bpb": round(b, 5), "acc_pct": round(acc * 100, 3), "sigma": round(float(sig[k]), 4),
                "d_bpb_vs_ref": round(db, 5), "d_bpb_ci": [round(dci[0], 5), round(dci[1], 5)],
                "p_bpb": round(p, 4),
                "d_acc_pp_vs_ref": round(acc * 100 - ref_acc * 100, 3),
                "d_acc_ci": [round(daci[0], 3), round(daci[1], 3)], "p_acc": round(pacc, 4),
            }
        res[which] = out
        res.setdefault("temp_sweep", {})[which] = {str(float(t)): round(bpb_of(wce_t[float(t)]), 5) for t in temps}
        log(f"[{model}/{which}] {n_win} windows, {time.perf_counter()-t0:.1f}s  ref={ref} bpb={ref_b:.5f} acc={ref_acc*100:.3f}%")
        for k in trs:
            o = out[k]
            log(f"    {k:<18s} bpb={o['bpb']:.5f}  acc={o['acc_pct']:.3f}%  σ={o['sigma']:.4f}  Δbpb={o['d_bpb_vs_ref']:+.5f} [{o['d_bpb_ci'][0]:+.5f},{o['d_bpb_ci'][1]:+.5f}] p={o['p_bpb']:.3f}  Δacc={o['d_acc_pp_vs_ref']:+.3f}pp [{o['d_acc_ci'][0]:+.3f},{o['d_acc_ci'][1]:+.3f}] p={o['p_acc']:.3f}")
        log("    -- own-σ temp sweep on the model's own output logits (fixed t, NO own-σ renorm): " + "  ".join(f"t={float(t):.2f}:{bpb_of(wce_t[float(t)]):.5f}" for t in temps))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["control", "softcap10"])
    ap.add_argument("--deltas", nargs="+", type=float, default=[-1.0, -1.5, -2.0, -2.33, -2.5, -3.0, -3.5, -4.0, -4.5, -5.0, -6.0])
    ap.add_argument("--max-batches", type=int, default=0, help="冒烟：每个 stream 只跑前 N 个 batch（不计最终 bpb）")
    ap.add_argument("--temps", nargs="+", type=float, default=[0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.20, 1.30, 1.40, 1.50])
    a = ap.parse_args()
    t0 = time.time()
    old_models = {}
    old_log = ""
    if OUT_JSON.exists() and not a.max_batches:
        try:
            old_models = json.loads(OUT_JSON.read_text(encoding="utf-8")).get("models", {})
        except Exception:  # noqa: BLE001
            old_models = {}
        if old_models and "control" not in a.models and OUT_LOG.exists():
            old_log = OUT_LOG.read_text(encoding="utf-8").rstrip("\n") + "\n"
    log(f"[posthoc] start {datetime.now().isoformat(timespec='seconds')} models={a.models} deltas={a.deltas}")
    res = {"created": datetime.now().isoformat(timespec="seconds"), "note": "fp32 代理权重后处理诊断；control 的 raw=net(x)，softcap10 的 raw=ProbeTess.forward（cap 之前）；全量窗口 old_100k 335 / new_1m 3350，own-σ=前 32 窗，bpb=seq*Σwce/(ln2*Σwin_bytes)；paired bootstrap n=2000 seed=20261215", "models": {}}
    for m in a.models:
        if not (HERE / f"arch_{m}.npz").exists():
            log(f"[skip] arch_{m}.npz 不存在")
            continue
        res["models"][m] = eval_model(m, a.deltas, a.max_batches, a.temps)
    res["models"] = {**old_models, **res["models"]}
    res["seconds"] = round(time.time() - t0, 1)
    if a.max_batches:
        res["smoke_only"] = True
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_LOG.write_text(old_log + "\n".join(_LINES) + "\n", encoding="utf-8")
    log(f"[saved] {OUT_JSON}  ({res['seconds']} s)")


if __name__ == "__main__":
    main()
