# -*- coding: utf-8 -*-
"""_run_abl_fp.py — 4 变体并行跑 _ablate_fp.py（等形状扫描结束/GPU 有空间后跑）。

用法: python results/exp/_run_abl_fp.py [--steps 15000] [--seed 20261210] [variant ...]
日志: results/exp/abl_fp_<variant>.log；结果: results/exp/abl_fp_<variant>.json
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PY = sys.executable
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"

args = sys.argv[1:]
steps, seed = 15000, 20261210
variants = []
i = 0
while i < len(args):
    if args[i] == "--steps":
        steps = int(args[i + 1]); i += 2
    elif args[i] == "--seed":
        seed = int(args[i + 1]); i += 2
    else:
        variants.append(args[i]); i += 1
if not variants:
    variants = ["base", "q15", "exp8", "rope17"]

procs = []
for v in variants:
    log = HERE / f"abl_fp_{v}.log"
    f = open(log, "w", encoding="utf-8")
    p = subprocess.Popen(
        [PY, "-X", "utf8", str(HERE / "_ablate_fp.py"), "--variant", v,
         "--steps", str(steps), "--seed", str(seed)],
        cwd=str(REPO), stdout=f, stderr=subprocess.STDOUT)
    procs.append((v, p, f, log))
    print(f"[runner] started {v} pid={p.pid} log={log.name}", flush=True)
    time.sleep(2.0)

t0 = time.time()
while any(p.poll() is None for _, p, _, _ in procs):
    time.sleep(20)
    done = [v for v, p, _, _ in procs if p.poll() is not None]
    print(f"[runner] {time.time() - t0:5.0f}s done={done}", flush=True)

for v, p, f, log in procs:
    f.close()
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
    print(f"[runner] {v} rc={p.returncode} {tail}", flush=True)
print("[runner] ALL_DONE", flush=True)
