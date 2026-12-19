# -*- coding: utf-8 -*-
"""P2：L3F176 int8 学生重训（30k 步，与 v27/v30 同配方：5-token 标定、seed 20261210、lr 3e-4）。

形状由 env TESS_LAYERS=3 TESS_FFN=176 传给 ref_int（子进程继承）。
out = tools/tessera/bpe/trained_bpe_i8_l3f176.npz, meta/log 在 results/exp/。
"""
import os
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
EXP = REPO / "results" / "exp"
BPE = REPO / "tools" / "tessera" / "bpe"

os.environ["TESS_LAYERS"] = "3"
os.environ["TESS_FFN"] = "176"
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
env = dict(os.environ)

out = BPE / "trained_bpe_i8_l3f176.npz"
meta = EXP / "bpe_i8_l3f176_train.meta.json"
cmd = [sys.executable, "-u", str(BPE / "exp_bpe_i8.py"),
       "--steps", "30000",
       "--out", str(out), "--meta", str(meta)]
print("TESS_LAYERS=3 TESS_FFN=176", "out", out, flush=True)
log = open(EXP / "bpe_i8_l3f176_train.log", "w", encoding="utf-8")
t0 = time.time()
r = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT)
log.close()
print("L3TRAIN_EXIT", r.returncode, "wall", round(time.time() - t0, 1), flush=True)
