"""对照实验：自然 128-token 长标定（BPE train_tokens[100000:100128]）15k 消融。
背景：calib_long / v29 的 128-token 标定序列来自字节语料切片（BPE 解码为乱码）；
本实验用真实自然文本窗口（train_tokens[100000:100128]）做同一 15k 消融，检验
「长标定」收益是否也来自自然窗口（以及给部署一个干净的标定序列候选）。
用法: python results/exp/_run_calib_nat.py [--steps 15000]
"""
import argparse
import pathlib
import subprocess
import sys

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))

import numpy as np  # noqa: E402

tr = np.load(BPE / "train_tokens.npy")
nat = tr[100000:100128].astype(int).tolist()
assert len(nat) == 128 and 0 <= min(nat) and max(nat) < 512, (len(nat), min(nat), max(nat))
argp = argparse.ArgumentParser()
argp.add_argument("--steps", type=int, default=15000)
a = argp.parse_args()

nat_s = ",".join(str(x) for x in nat)
ck = results_ck = BPE / "abl_calib_nat.npz"
out = REPO / "results" / "exp" / "abl_calib_nat.json"
print("n_calib_tokens", len(nat), "first", nat[:8], "ckpt", ck, flush=True)
log = open(REPO / "results" / "exp" / "abl_calib_nat.log", "w", encoding="utf-8")
cmd = [
    sys.executable, str(REPO / "results" / "exp" / "_ablate_struct.py"),
    "--variant", "calib_long",
    "--steps", str(a.steps),
    "--calib-tokens", nat_s,
    "--ckpt", str(ck),
    "--out", str(out),
]
r = subprocess.run(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
log.close()
print("EXIT", r.returncode, flush=True)
