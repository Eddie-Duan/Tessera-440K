# -*- coding: utf-8 -*-
"""int4 格点 QAT 可行性探针（容量线）：v27 fp32 主权重 → int4 权重格点 → hard=True QAT。

- 权重张量（除 emb/γ）用 int4 格点 [-8,7]（`TessNet.int_tensor` patch：q_ste(p, 7, -8)）；
  emb 保持 int8（与部署 ROM 口径一致，emb 占 65,536 B = 16/96 块），γ 走 q_gamma。
- 目的：回答「int4 格点的精度损失能否被 QAT 补回」。若 QAT 能把 int4 拉回 v27 int8 水平，
  则 L3F320-int4 权重 245,760 B + emb 65,536 B + γ 768 B = 312,064 B → 76.2/96 块 → 可装进
  现有 ROM（96×RAMB36），+42% 参数才有意义（§20：L3 −0.041/−0.064 bpb）。
- 只做 GPU 探针，不改生产代码。

用法：python results/exp/_qat_i4_probe.py --steps 6000 --lr 1e-4
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "tessera"))
sys.path.insert(0, str(ROOT / "tools" / "tessera" / "bpe"))

import torch  # noqa: E402
import quantize as Q  # noqa: E402
import train as T  # noqa: E402
import ref_int as R  # noqa: E402


# ---- int4 格点 patch：除 emb/γ 外全部 **per-row** int4（每输出行独立 amax/7；前向返回整数 q）
# 说明：硬口径前向只用整数权重 q 与逐行 (MUL,SH) 输出表 —— 逐行尺度被输出表吸收，
# 所以 per-row 量化在 RTL 上零额外代价（旧 int4 v16–v18 也是 per-row：余弦 0.9906–0.9999）。
def q_ste_rows(p, denom=7, qmin=-8):
    amax = p.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    t = p / (amax / float(denom))
    q = torch.clamp(torch.round(t), qmin, denom)
    return q + (t - t.detach())


def _int_tensor_i4(self, name):
    if R.is_gamma(name):
        return T.q_gamma(self.W(name))
    if name == "emb":
        return T.q_ste(self.emb, 127, -127)
    return q_ste_rows(self.W(name), 7, -8)


T.TessNet.int_tensor = _int_tensor_i4
Q.W_QMAX = 7

import exp_bpe as E  # noqa: E402

TD = E.TD
CAL = [80, 388, 96, 61, 3]
_orig_cal = Q.calibrate


def _cal(w, l, tokens=None):
    return _orig_cal(w, l, tokens=CAL if tokens is None else tokens)


Q.calibrate = _cal

HERE = ROOT / "results" / "exp"
TOKDIR = ROOT / "tools" / "tessera" / "bpe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--init", default=str(TOKDIR / "trained_bpe_i8_v27.npz"))
    ap.add_argument("--out", default=str(TOKDIR / "trained_bpe_i4_qat.npz"))
    ap.add_argument("--meta", default=str(HERE / "bpe_i4_qat_train.meta.json"))
    a = ap.parse_args()

    E.install(TOKDIR)
    ns = E.base_args(steps=a.steps, seq=128, batch=32, lr=a.lr, warmup=a.warmup,
                     recal=250, val_every=500, init=a.init, out=a.out,
                     teacher=str(TOKDIR / "teacher_bpe.npz"), T=1.0, alpha=0.5,
                     phase="qat", sanitize=1, device="cuda", seed=20261210)
    t0 = time.perf_counter()
    meta, net = TD.run_distill(ns)
    wall = round(time.perf_counter() - t0, 1)
    sha = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    meta.update({
        "kind": "bpe_i4_qat_probe",
        "grid": "per-row int4 (denom=7, qmin=-8) for wq/wk/wv/wo/gate/up/down; emb int8 per-tensor; gamma int8",
        "init": Path(a.init).name,
        "seconds_wall": wall,
        "sha256": sha,
        "calib_tokens": CAL,
        "note": "容量线探针：验证 int4 格点 + QAT 能否补回精度（非部署权重）",
    })
    Path(a.meta).parent.mkdir(parents=True, exist_ok=True)
    Path(a.meta).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[i4-qat] wall={wall}s sha={sha}", flush=True)


if __name__ == "__main__":
    main()
