# -*- coding: utf-8 -*-
"""公平对比（24 batch 全量 val，seq 64 与 seq 128，部署口径 hard=True）：
新学生 ckpt  vs  旧学生 trained_distill.npz (44.06%)  vs  历史基线 trained_from_mem.npz (40.55%)
用法: python eval_pair.py [ckpt1 ckpt2 ...]   # 不给参数时默认 trained_v2.npz
"""
import sys
import time
from pathlib import Path

HERE = Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K\tools\tessera")
sys.path.insert(0, str(HERE))
import torch
import train_distill as TD

args = [Path(a) for a in sys.argv[1:]] or [HERE / "trained_v2.npz"]
dev = TD.pick_device("auto")
print(f"[dev] {dev}", flush=True)
tok = TD.load_tokens(TD.DATA)
va = tok[-TD.N_VAL:]
ckpts = [(p.stem, p) for p in args] + [
    ("distill", HERE / "trained_distill.npz"),
    ("from_mem", HERE / "trained_from_mem.npz"),
]
for seq in (64, 128):
    vb = list(TD.batches(va, seq, 32, 24, 1234))
    for name, p in ckpts:
        t0 = time.time()
        net = TD.load_student(str(p), dev, hard=True)
        with torch.no_grad():
            z = TD.student_z(net(vb[0][0].to(dev)))
            sc = max(float(z.detach().std(-1).mean()), 1.0)
        vl, vacc = TD.T.val_eval(net, va, seq, vb, dev, sc)
        print(f"[pair] seq{seq:3d} {name:10s} hard  loss {vl:.4f} acc {vacc*100:.2f}% "
              f"({time.time()-t0:.1f}s)", flush=True)
