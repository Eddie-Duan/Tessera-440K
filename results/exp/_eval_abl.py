"""补 eval_bpe_i8 的 CI 口径（12/18）：对 abl_* ckpt 跑 eval_bpe_i8（bpe 128 头行为主）。
用法: python results/exp/_eval_abl.py norm_exact [calib_closure ...]
- norm_exact / calib_closure / sat_ste：5-token 标定 [80,388,96,61,3]
- calib_long / calib_long_closure：128-token 标定（= 字节流切片 TD.load_tokens()[100000:100128]）
- calib_nat：自然 128-token 窗口（BPE train_tokens[100000:100128]）
"""
import subprocess
import sys
import pathlib

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))

import train_distill as TD  # noqa: E402

LONG = ",".join(str(x) for x in TD.load_tokens()[100000:100128].tolist())
_NAT = __import__("numpy").load(BPE / "train_tokens.npy")[100000:100128].astype(int).tolist()
NAT = ",".join(str(x) for x in _NAT)
DEFAULT = "80,388,96,61,3"

tags = sys.argv[1:]
if not tags:
    tags = ["norm_exact", "calib_closure", "calib_long"]
for tag in tags:
    ck = BPE / f"abl_{tag}.npz"
    out = REPO / "results" / "exp" / f"eval_abl_{tag}.json"
    calib = LONG if tag in ("calib_long", "calib_long_closure") else DEFAULT
    if tag == "calib_nat":
        calib = NAT
    cmd = [
        sys.executable, str(BPE / "eval_bpe_i8.py"),
        "--bpe-ckpt", str(ck),
        "--out", str(out),
        "--calib-tokens", calib,
        "--skip-gen", "--no-sensitivity", "--no-cross",
    ]
    print(f"=== {tag} ckpt={ck.name} calib={'long' if calib == LONG else 'default'}", flush=True)
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = REPO / "results" / "exp" / f"eval_abl_{tag}.log"
    log.write_text(r.stdout + "\n[stderr]\n" + r.stderr, encoding="utf-8")
    print(f"EXIT={r.returncode} log={log.name}", flush=True)
