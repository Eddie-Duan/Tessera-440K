# -*- coding: utf-8 -*-
"""_ss_stats.py — 12/16 23:20 统计实际 residual 流的 ss=Σx² 分布，决定精确 RMSNorm 的 T 位宽。

若 ss<128 的 row 极少（或没有），RTL 的 T 可限制在 18-bit（≈2^17 max），
用 16×17 有符号乘法（每个 lane 1 个 DSP）即可；否则要 21-bit T + 拆高位。
只读 weights / token（CPU 即可），不改任何生产文件。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))

import train as T          # noqa: E402
import train_distill as TD  # noqa: E402
import exp_bpe_i8 as M      # noqa: E402
import exp_bpe as EX        # noqa: E402

CALIB = [80, 388, 96, 61, 3]


def main():
    dev = torch.device("cpu")
    M.pin_calib(CALIB)
    EX.install(BPE)
    net = TD.load_student(str(TOOLS / "trained.npz"), dev, hard=False)
    net.eval()
    rec = []
    orig = T.TessNet.norm

    def norm_rec(self, X, g, tag=""):
        ss = (X * X).sum(-1).detach().cpu().numpy().reshape(-1).astype(np.int64)
        rec.append(ss)
        return orig(self, X, g, tag=tag)

    T.TessNet.norm = norm_rec
    toks = np.load(BPE / "val_tokens.npy").astype(np.int64)
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for _ in range(8):
            st = int(rng.integers(0, len(toks) - 128 * 32))
            x = torch.from_numpy(toks[st:st + 128 * 32].reshape(32, 128))
            net(x)
    T.TessNet.norm = orig
    allss = np.concatenate(rec)
    n = len(allss)
    print(f"norm 调用样本数 (row) = {n}  (含 8 batch×32 seq×128 tok×5 norm)")
    print(f"ss: min={allss.min()}  p0.1%={np.percentile(allss, 0.1):.0f} "
          f"p1%={np.percentile(allss, 1):.0f} p50%={np.percentile(allss, 50):.0f} "
          f"max={allss.max()}")
    print(f"ss<128: {(allss < 128).sum()} ({(allss < 128).mean()*100:.3f}%)")
    print(f"ss<200: {(allss < 200).sum()} ({(allss < 200).mean()*100:.3f}%)")
    print(f"ss==0 : {(allss == 0).sum()}")
    print(f"ss>=2^21? : {(allss >= (1 << 21)).sum()}  (max 允许 2^21)")
    # 完整 5 norm 链路：也看 ss<128 时对应 X 是否近零
    if (allss < 128).any():
        small = allss[allss < 128]
        print("ss<128 样本（前 20）:", small[:20].tolist())


if __name__ == "__main__":
    main()
