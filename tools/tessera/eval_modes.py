# -*- coding: utf-8 -*-
"""eval_modes.py — 24-batch 全量 val（seq64/128）通用评测：指定权重格点 (--wqmax) 与 hard 口径。

用法:
  python tools/tessera/eval_modes.py [--wqmax 7] [--hard 1] ckpt1.npz [ckpt2.npz ...]
    --wqmax : 权重训练格点分母（int4=7 默认；int8=127 用于 trained_i8.npz）
    --hard  : 1=部署口径（移位取整+查表，与 44.06% 同口径，默认）；0=浮点激活（hard=False）
    缺省 ckpt: trained_i8.npz

格点说明：ckpt 里存的是**未取整**的原始权重 p；训练时前向权重 = round(p/(max|p|/denom))。
评测必须用与训练相同的 denom，否则等于换了权重（见 results/diag_quant.log）。
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch
import train as T
import train_distill as TD
import quantize as Q

# int8 权重口径：int_tensor 用 q_ste(p, Q.W_QMAX=127, -8)，把下界也放到 -127
_orig_q_ste = T.q_ste


def _q_ste_patched(p, denom, qmin):
    if denom == 127 and qmin == -8:
        qmin = -127
    return _orig_q_ste(p, denom, qmin)


T.q_ste = _q_ste_patched


def main(argv):
    wqmax, hard = 7, True
    pos = []
    i = 0
    while i < len(argv):
        if argv[i] == "--wqmax":
            wqmax = int(argv[i + 1]); i += 2
        elif argv[i] == "--hard":
            hard = bool(int(argv[i + 1])); i += 2
        else:
            pos.append(argv[i]); i += 1
    Q.W_QMAX = wqmax
    ckpts = [Path(a) for a in pos] or [HERE / "trained_i8.npz"]
    dev = TD.pick_device("auto")
    print(f"[dev] {dev}  wqmax={wqmax} hard={int(hard)}", flush=True)
    tok = TD.load_tokens(TD.DATA)
    va = tok[-TD.N_VAL:]
    for seq in (64, 128):
        vb = list(TD.batches(va, seq, 32, 24, 1234))
        for p in ckpts:
            t0 = time.time()
            net = TD.load_student(str(p), dev, hard=hard)
            with torch.no_grad():
                z = TD.student_z(net(vb[0][0].to(dev)))
                sc = max(float(z.detach().std(-1).mean()), 1.0)
            vl, vacc = T.val_eval(net, va, seq, vb, dev, sc)
            print(f"[modes] seq{seq:3d} {p.stem:16s} wqmax={wqmax:3d} hard={int(hard)}  "
                  f"loss {vl:.4f} acc {vacc*100:.2f}% ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
