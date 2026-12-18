"""种子复现：calib_long vs norm_exact（5-token 基线）各 2 个新种子（15k 步）。

背景：12/18 各配置只跑了 1 个种子，训练轨迹从第 1 步起就被初始标定表分叉
（v29 30k 长标定反而差于 15k calib_long）→ 必须用多种子看 calib_long 的 −0.047/−0.078
是否可复现。两两并发（GPU ~8 GB 只够 2 个训练），顺序跑 s11 对、s12 对。
"""
import pathlib
import subprocess
import sys
import threading

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
EXP = REPO / "results" / "exp"
BPE = REPO / "tools" / "tessera" / "bpe"
sys.path.insert(0, str(REPO / "tools" / "tessera"))
sys.path.insert(0, str(BPE))
import train_distill as TD  # noqa: E402

LONG = ",".join(str(x) for x in TD.load_tokens()[100000:100128].tolist())


def run(variant, seed, name):
    cmd = [sys.executable, str(EXP / "_ablate_struct.py"), "--variant", variant,
           "--steps", "15000", "--seed", str(seed),
           "--ckpt", str(BPE / f"{name}.npz"), "--out", str(EXP / f"{name}.json")]
    if variant == "calib_long":
        cmd += ["--calib-tokens", LONG]
    log = open(EXP / f"{name}.log", "w", encoding="utf-8")
    r = subprocess.run(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
    log.close()
    print(name, "EXIT", r.returncode, flush=True)


def pair(seed):
    ts = []
    for variant, name in (("calib_long", f"abl_calib_long_s{seed}"),
                          ("norm_exact", f"abl_norm_exact_s{seed}")):
        t = threading.Thread(target=run, args=(variant, seed, name))
        t.start()
        ts.append(t)
    for t in ts:
        t.join()


for seed in (20261211, 20261212):
    print(f"=== seed {seed} ===", flush=True)
    pair(seed)
print("SEEDS_DONE", flush=True)
