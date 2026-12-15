# -*- coding: utf-8 -*-
"""诊断实验：权重从 int4 换成 int8 重新蒸馏，测「权重精度」是不是 44% 天花板的原因。

背景（推理期实测，见 results/diag_quant.log）：
  * int8 激活 vs float 激活：44.06% vs 44.06%（seq64）→ 激活量化无损失；
  * 对已训练好的 v16 checkpoint 直接换权重格点（f4 / int8 / per-group int4）全部掉到
    ~38–39.5%：checkpoint 是「int4 格点上」训练出来的固定点模型，推理期细格点不是它
    自己的函数，所以权重精度的收益只能在**重新训练**里测。

做法：monkeypatch train.q_ste 的下界（-8 → -127）并把 quantize.W_QMAX 置 127，
其余训练超参/数据/种子与生产蒸馏（trained_distill.npz = v16）完全一致（见
results/distill_student.log 尾部 meta）：
  teacher.npz (v1), alpha 0.5, T 1.0, seq 64, batch 64, lr 3e-4, warmup 500,
  30k steps, seed 20261210, phase float（=部署硬激活前的训练口径）。
只改 Python / 只加脚本；不改 RTL、不改部署权重；输出新文件 trained_i8.npz。

判读：
  * int8 权重学生 ≈ 44.06%（±1 点内）→ 权重精度不是瓶颈 → 容量（393K 参数）是瓶颈；
  * int8 权重学生明显 > 44.06%（≥2 点）→ 权重 int4 量化是瓶颈 → 「提精度」路线有收益。

用法: python diag_i8.py [额外的 train_distill distill 参数会覆盖默认]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train as T
import quantize as Q

# int4 → int8 权重：q_ste 的 denom 用 W_QMAX（127），下界要跟着 -8 → -127
Q.W_QMAX = 127
_orig_q_ste = T.q_ste


def q_ste(p, denom, qmin):
    if denom == 127 and qmin == -8:
        qmin = -127
    return _orig_q_ste(p, denom, qmin)


T.q_ste = q_ste

import train_distill as TD  # noqa: E402

DEFAULT = [
    "distill", "--steps", "30000", "--seq", "64", "--batch", "64",
    "--lr", "3e-4", "--warmup", "500", "--recal", "250", "--val-every", "500",
    "--seed", "20261210", "--phase", "float", "--T", "1.0", "--alpha", "0.5",
    "--teacher", str(HERE / "teacher.npz"),
    "--out", str(HERE / "trained_i8.npz"),
]

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv = [sys.argv[0]] + DEFAULT
    TD.main()
