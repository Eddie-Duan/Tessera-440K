# -*- coding: utf-8 -*-
"""P1：L4F104 int8 学生重训（30k 步，与 v27 同配方：默认 5-token 标定、seed 20261210）。

形状由 env TESS_LAYERS=4 TESS_FFN=104 传给 ref_int（子进程继承）。
注意：工具链需先完成 T1 形状参数化（task-14）；本脚本只负责启动与日志。
"""
import os
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
EXP = REPO / "results" / "exp"
BPE = REPO / "tools" / "tessera" / "bpe"

os.environ["TESS_LAYERS"] = "4"
os.environ["TESS_FFN"] = "104"
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
env = dict(os.environ)

out = BPE / "trained_bpe_i8_l4f104.npz"
meta = EXP / "bpe_i8_l4f104_train.meta.json"
cmd = [sys.executable, "-u", str(BPE / "exp_bpe_i8.py"),
       "--steps", "30000",
       "--out", str(out), "--meta", str(meta)]
print("TESS_LAYERS=4 TESS_FFN=104", "out", out, flush=True)
log = open(EXP / "bpe_i8_l4f104_train.log", "w", encoding="utf-8")
t0 = time.time()
r = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT)
log.close()
print("L4TRAIN_EXIT", r.returncode, "wall", round(time.time() - t0, 1), flush=True)
