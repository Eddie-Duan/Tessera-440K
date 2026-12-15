# -*- coding: utf-8 -*-
"""diag_float.py — 容量诊断：同架构「float 学生」（权重/激活都不量化）重训，回答「44% 天花板是容量还是量化」。

背景（12/15 推理期诊断，见 results/diag_quant.log）：把 v16 已训好的权重直接换成 fp32/int8/per-group
格点**不重训**，准确率一律掉到 37~39%——因为训练用 STE 把权重推到了 int4 格点上，换格点=换权重。
所以「量化损失」只能靠重新训练测：本脚本 = 同配置重训一个 float 学生（权重不取整、移位不取整），
其余（数据/教师 v1/30k 步/seq64/batch64/α=0.5/T=1.0/seed/24-batch 评测口径）全部与 v16 生产蒸馏一致。

做法：TessNet 的权重参数是 float；正常 int_tensor/int_emb 用 q_ste/q_gamma 做「前向取整 STE」。
这里 patch 成返回 float 权重本身（乘量纲常数，让激活量级与 int4 模型同数量级，标定 SH 落在合理范围）：
  * 线性权重 ×S（S=1024）：init |w|≈0.02→±20，训后 ~±1000；SH 由标定自动吸收（SH≈bitlen(y)−7）。
  * emb ×S_emb（S_emb = 127/init max|emb|≈1512）：init 即 ±127，与 int4 模型 int8 emb 同量级；
    前向 X = sat8(emb) 保留 ±127 饱和（= 架构约束，不是「量化」）。
  * γ 不缩放（≈127，与 int4 相同）。
  * hard=False（phase=float）：移位为实数除法、softmax 用 exp 而非 LUT，仍过 sat8 ±127
    —— 与 ref_int.TesseraFP32 同语义（见 train.py:15-19）。
标定：int_weights_cpu 对 float 权重 round 成整数（γ→127、emb→±127、线性→±1000）算 SH/mul 表，
前向用同一 SH 表 + float 权重。即被去掉的量化只有「权重格点」与「移位取整」两种。

用法:
  python tools/tessera/diag_float.py train                 # 30k 步 → trained_float.npz
  python tools/tessera/diag_float.py eval ckpt.npz         # 24-batch 全量 val，seq64/seq128
  python tools/tessera/diag_float.py eval ckpt.npz --seq 64
"""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch
import train as T
import train_distill as TD
import ref_int as R

S_LIN = 1024.0
_S_EMB = None  # 首次 int_emb() 调用时按 init max|emb| 定（seed 固定 → 可复现）


def _int_tensor_float(self, name):
    p = self.W(name)
    if R.is_gamma(name):
        return p
    return p * S_LIN


def _int_emb_float(self):
    global _S_EMB
    if _S_EMB is None:
        _S_EMB = 127.0 / max(float(self.emb.detach().abs().max()), 1e-9)
    return self.emb * _S_EMB


T.TessNet.int_tensor = _int_tensor_float
T.TessNet.int_emb = _int_emb_float
T.q_gamma = lambda p: p  # forward 里 q_gamma(W("..g1/g2")) → 直接返回 float γ

TRAIN_ARGV = [
    "train_distill.py", "distill",
    "--steps", "30000", "--seq", "64", "--batch", "64", "--lr", "3e-4",
    "--warmup", "500", "--recal", "250", "--val-every", "500", "--seed", "20261210",
    "--phase", "float", "--T", "1.0", "--alpha", "0.5",
    "--teacher", str(HERE / "teacher.npz"),
    "--out", str(HERE / "trained_float.npz"),
]


def cmd_train(argv):
    sys.argv = TRAIN_ARGV + argv
    TD.main()


def cmd_eval(argv):
    global _S_EMB
    ckpts = [Path(a) for a in argv if not a.startswith("--")] or [HERE / "trained_float.npz"]
    seqs = (64, 128)
    if "--seq" in argv:
        seqs = (int(argv[argv.index("--seq") + 1]),)
    dev = TD.pick_device("auto")
    # 训练时 _S_EMB 由 init emb 定（seed=0）；eval 进程里必须先固定成同一个值，
    # 否则 127/max(已训练 emb) 会比训练小 5×（emb 训练中增长）→ 标度全错（24%）。
    _S_EMB = 127.0 / max(float(T.TessNet(False, seed=0).emb.detach().abs().max()), 1e-9)
    print(f"[S_EMB] fixed to init-based {_S_EMB:.3f}", flush=True)
    print(f"[dev] {dev}", flush=True)
    tok = TD.load_tokens(TD.DATA)
    va = tok[-TD.N_VAL:]
    for seq in seqs:
        vb = list(TD.batches(va, seq, 32, 24, 1234))
        for p in ckpts:
            t0 = time.time()
            net = TD.load_student(str(p), dev, hard=False)
            with torch.no_grad():
                z = TD.student_z(net(vb[0][0].to(dev)))
                sc = max(float(z.detach().std(-1).mean()), 1.0)
            vl, vacc = T.val_eval(net, va, seq, vb, dev, sc)
            print(f"[float-eval] seq{seq:3d} {p.stem:16s} hard=False  loss {vl:.4f} acc {vacc*100:.2f}% "
                  f"({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    rest = sys.argv[2:]
    {"train": cmd_train, "eval": cmd_eval}[cmd](rest)
