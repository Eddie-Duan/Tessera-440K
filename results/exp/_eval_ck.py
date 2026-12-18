"""通用 eval_bpe_i8 CI 口径评测：python _eval_ck.py <ckpt.npz> <out.json> <calib:default|long|nat>"""
import pathlib
import subprocess
import sys

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))
import numpy as np  # noqa: E402
import train_distill as TD  # noqa: E402

ck = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
mode = sys.argv[3] if len(sys.argv) > 3 else "default"
if mode == "long":
    calib = ",".join(str(x) for x in TD.load_tokens()[100000:100128].tolist())
elif mode == "nat":
    calib = ",".join(str(x) for x in np.load(BPE / "train_tokens.npy")[100000:100128].astype(int).tolist())
else:
    calib = "80,388,96,61,3"
cmd = [sys.executable, str(BPE / "eval_bpe_i8.py"), "--bpe-ckpt", str(ck), "--out", str(out),
       "--calib-tokens", calib, "--skip-gen", "--no-sensitivity", "--no-cross"]
print("eval", ck.name, "calib", mode, flush=True)
r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
log = out.with_suffix(".log")
log.write_text(r.stdout + "\n[stderr]\n" + r.stderr, encoding="utf-8")
print("EXIT", r.returncode, flush=True)
