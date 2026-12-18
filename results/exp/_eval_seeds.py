"""种子复现的 eval_bpe_i8 CI 口径评测（12/18）：
对 abl_calib_long_s{11,12} / abl_norm_exact_s{11,12} 四个 ckpt 跑 eval_bpe_i8（bpe 128 头行为主）。
- calib_long_s*：用 128-token 字节切片标定（与训练一致）
- norm_exact_s*：用默认 5-token 标定 [80,388,96,61,3]
用法: python results/exp/_eval_seeds.py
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
for tag, calib in (("abl_calib_long_s20261211", LONG), ("abl_calib_long_s20261212", LONG),
                   ("abl_norm_exact_s20261211", DEFAULT), ("abl_norm_exact_s20261212", DEFAULT)):
    ck = BPE / f"{tag}.npz"
    out = REPO / "results" / "exp" / f"eval_seed_{tag[4:]}.json"
    cmd = [sys.executable, str(BPE / "eval_bpe_i8.py"), "--bpe-ckpt", str(ck), "--out", str(out),
           "--calib-tokens", calib, "--skip-gen", "--no-sensitivity", "--no-cross"]
    log = out.with_suffix(".log")
    print(f"=== {tag}", flush=True)
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
    log.write_text(r.stdout + "\n[stderr]\n" + r.stderr, encoding="utf-8")
    print(f"EXIT={r.returncode}", flush=True)
print("SEED_EVAL_DONE", flush=True)
