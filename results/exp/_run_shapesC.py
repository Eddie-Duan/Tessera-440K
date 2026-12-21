"""夜间实验 (1)：int4 档位 / 扩 ROM 档位 大形状的 fp32 代理扫描（对照 L4F104 fp32 2.48292/2.30937）。

档位：
  A. int4 权重（同 96 块 ROM 能装 ~1.8x 参数）：L3F448 705,280 / L4F312 709,632 / L5F232 717,056 / L6F176 718,336
  B. int8 扩 ROM（需 7 数组/112 块，AW<=8192）：L3F232 456,448 / L4F128 427,008
配方与 §27.4c2 相同：_probe_capacity.py train --steps 15000，seed 20261210 先跑（L4F104 s10 基线 2.48292/2.30937）。
用法: python results/exp/_run_shapesC.py [--seeds 20261210] [--workers 4]
"""
import argparse
import pathlib
import queue
import subprocess
import sys
import threading
import time

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
EXP = REPO / "results" / "exp"
PY = sys.executable

CONFIGS = [
    ("L3F448", 3, 448),
    ("L4F312", 4, 312),
    ("L5F232", 5, 232),
    ("L6F176", 6, 176),
    ("L3F232", 3, 232),
    ("L4F128", 4, 128),
]

lock = threading.Lock()


def log(msg):
    with lock:
        print(msg, flush=True)


def worker(q):
    while True:
        try:
            seed, name, L, F = q.get_nowait()
        except queue.Empty:
            return
        out = EXP / f"probe_shapesC_{seed}_{name}.json"
        lg = EXP / f"probe_shapesC_{seed}_{name}.log"
        t0 = time.time()
        cmd = [PY, str(EXP / "_probe_capacity.py"), "train", "--steps", "15000",
               "--seed", str(seed), "--configs", f"{name}:{L}:{F}", "--out", str(out)]
        with open(lg, "w", encoding="utf-8", errors="replace") as lf:
            r = subprocess.run(cmd, cwd=str(REPO), stdout=lf, stderr=subprocess.STDOUT)
        log(f"seed {seed} {name} EXIT {r.returncode} in {time.time()-t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="20261210")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    q = queue.Queue()
    for s in seeds:
        for name, L, F in CONFIGS:
            q.put((s, name, L, F))
    log(f"total {q.qsize()} jobs, {a.workers} workers")
    ths = [threading.Thread(target=worker, args=(q,), daemon=True) for _ in range(a.workers)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    log("SHAPESC_DONE")


if __name__ == "__main__":
    main()
