"""形状多种子确认（实验 B）：control / L4F104 / L3F176 × 新种子 20261213、20261214。
fp32 代理（_probe_capacity.py，15k 步）。2 个并行 worker，各跑一种子。
用法: python results/exp/_run_shapesB.py
"""
import pathlib
import subprocess
import sys
import threading
import time

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
EXP = REPO / "results" / "exp"
PY = sys.executable
CONFIGS = [("control", 2, 320), ("L4F104", 4, 104), ("L3F176", 3, 176)]
SEEDS = [20261213, 20261214]

lock = threading.Lock()


def log(msg):
    with lock:
        print(msg, flush=True)


def worker(seed):
    for name, L, F in CONFIGS:
        out = EXP / f"probe_shapesB_{seed}_{name}.json"
        lg = EXP / f"probe_shapesB_{seed}_{name}.log"
        t0 = time.time()
        cmd = [PY, str(EXP / "_probe_capacity.py"), "train", "--steps", "15000",
               "--seed", str(seed), "--configs", f"{name}:{L}:{F}", "--out", str(out)]
        with open(lg, "w", encoding="utf-8", errors="replace") as lf:
            r = subprocess.run(cmd, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
        log(f"seed {seed} {name} EXIT {r.returncode} in {time.time()-t0:.0f}s")


threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in SEEDS]
for t in threads:
    t.start()
for t in threads:
    t.join()
log("SHAPESB_DONE")
