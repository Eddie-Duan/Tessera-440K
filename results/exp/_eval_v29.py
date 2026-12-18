"""eval_bpe_i8 CI 口径评 v29（30k、128-token 长标定）。"""
import pathlib
import subprocess
import sys

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))

import train_distill as TD  # noqa: E402

LONG = ",".join(str(x) for x in TD.load_tokens()[100000:100128].tolist())
ck = BPE / "trained_bpe_i8_v29.npz"
out = REPO / "results" / "exp" / "eval_v29.json"
cmd = [sys.executable, str(BPE / "eval_bpe_i8.py"), "--bpe-ckpt", str(ck), "--out", str(out),
       "--calib-tokens", LONG, "--skip-gen", "--no-sensitivity", "--no-cross"]
print("v29 eval start", flush=True)
r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
log = REPO / "results" / "exp" / "eval_v29.log"
log.write_text(r.stdout + "\n[stderr]\n" + r.stderr, encoding="utf-8")
print("EXIT", r.returncode, flush=True)
