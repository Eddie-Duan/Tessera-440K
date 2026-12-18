# -*- coding: utf-8 -*-
"""P1：L4F104 int8 学生评测（eval_bpe_i8，old_100k/new_1m 配对 CI）。

形状由 env TESS_LAYERS=4 TESS_FFN=104 传给 ref_int（子进程继承）。
用法：python results/exp/_eval_l4.py [--ckpt 路径] [--out 路径]
"""
import argparse
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
EXP = REPO / "results" / "exp"
BPE = REPO / "tools" / "tessera" / "bpe"

os.environ["TESS_LAYERS"] = "4"
os.environ["TESS_FFN"] = "104"
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
env = dict(os.environ)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=str(BPE / "trained_bpe_i8_l4f104.npz"))
ap.add_argument("--out", default=str(EXP / "eval_l4f104.json"))
ap.add_argument("--tag", default="l4f104")
a = ap.parse_args()

# L4F104 没有对应的 byte 模型（byte ckpt 是 L2F320 形状）→ 跳过 byte 评测与 sensitivity/cross
cmd = [sys.executable, "-u", str(BPE / "eval_bpe_i8.py"),
       "--bpe-ckpt", a.ckpt, "--out", a.out,
       "--evals", "old,new", "--byte-seqs", "", "--no-sensitivity", "--no-cross",
       "--n-boot", "2000", "--skip-gen"]
log = open(EXP / f"eval_{a.tag}.log", "w", encoding="utf-8")
r = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT)
log.close()
print("EVAL_L4_EXIT", r.returncode, flush=True)
