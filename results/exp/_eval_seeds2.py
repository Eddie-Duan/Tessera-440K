"""种子复现第二轮 eval（eval_bpe_i8 CI 口径）：abl_calib_long_s{13,14,15} / abl_norm_exact_s{13,14,15}。
用法: python results/exp/_eval_seeds2.py
"""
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
DEFAULT = "80,388,96,61,3"
for tag, calib in (("abl_calib_long_s20261213", LONG), ("abl_calib_long_s20261214", LONG),
                   ("abl_calib_long_s20261215", LONG), ("abl_norm_exact_s20261213", DEFAULT),
                   ("abl_norm_exact_s20261214", DEFAULT), ("abl_norm_exact_s20261215", DEFAULT)):
    ck = BPE / f"{tag}.npz"
    out = REPO / "results" / "exp" / f"eval_seed_{tag[4:]}.json"
    cmd = [sys.executable, str(BPE / "eval_bpe_i8.py"), "--bpe-ckpt", str(ck), "--out", str(out),
           "--calib-tokens", calib, "--skip-gen", "--no-sensitivity", "--no-cross"]
    log = out.with_suffix(".log")
    print(f"=== {tag}", flush=True)
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
    log.write_text(r.stdout + "\n[stderr]\n" + r.stderr, encoding="utf-8")
    print(f"EXIT={r.returncode}", flush=True)
print("SEED2_EVAL_DONE", flush=True)
