"""v29 候选：30k 步 + 128-token 长标定（calib_long 的 30k 版）。
PowerShell 直传逗号长串会被拆错，这里用 subprocess 列表参数传 calib tokens。"""
import subprocess
import sys
import pathlib

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))

import train_distill as TD  # noqa: E402

long = ",".join(str(x) for x in TD.load_tokens()[100000:100128].tolist())
cmd = [
    sys.executable, str(BPE / "exp_bpe_i8.py"),
    "--steps", "30000",
    "--calib-tokens", long,
    "--out", str(BPE / "trained_bpe_i8_v29.npz"),
    "--meta", str(REPO / "results" / "exp" / "bpe_i8_v29_train.meta.json"),
]
print("n_calib_tokens", len(long.split(",")), "ckpt", BPE / "trained_bpe_i8_v29.npz", flush=True)
log = open(REPO / "results" / "exp" / "bpe_i8_v29_train.log", "w", encoding="utf-8")
r = subprocess.run(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
log.close()
print("EXIT", r.returncode, flush=True)
