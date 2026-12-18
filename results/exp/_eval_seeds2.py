"""种子复现第二轮 eval（eval_bpe_i8 CI 口径）：abl_calib_long_s{13,14,15} / abl_norm_exact_s{13,14,15}。
2 线程并行（每种子一对）。用法: python results/exp/_eval_seeds2.py
"""
import pathlib
import subprocess
import sys
import threading

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))
import train_distill as TD  # noqa: E402

LONG = ",".join(str(x) for x in TD.load_tokens()[100000:100128].tolist())
DEFAULT = "80,388,96,61,3"
lock = threading.Lock()


def log(msg):
    with lock:
        print(msg, flush=True)


def ev(tag, calib):
    ck = BPE / f"{tag}.npz"
    out = REPO / "results" / "exp" / f"eval_seed_{tag[4:]}.json"
    cmd = [sys.executable, str(BPE / "eval_bpe_i8.py"), "--bpe-ckpt", str(ck), "--out", str(out),
           "--calib-tokens", calib, "--skip-gen", "--no-sensitivity", "--no-cross"]
    lg = out.with_suffix(".log")
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
    lg.write_text(r.stdout + "\n[stderr]\n" + r.stderr, encoding="utf-8")
    log(f"{tag} EXIT {r.returncode}")


def pair(seed):
    ts = [threading.Thread(target=ev, args=(f"abl_{v}_s{seed}", LONG if v == "calib_long" else DEFAULT))
          for v in ("calib_long", "norm_exact")]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


for seed in (20261213, 20261214, 20261215):
    log(f"=== seed {seed} ===")
    pair(seed)
log("SEED2_EVAL_DONE")
