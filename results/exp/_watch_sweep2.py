"""等 sweep2 的 L4F104 写完 → 杀 sweep2 python(35180) → 启动自然长标定实验 _run_calib_nat.py。"""
import json
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")
EXP = REPO / "results" / "exp"


def has(tag):
    try:
        d = json.loads((EXP / "probe_shapes2.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    return tag in d.get("configs", {})


t0 = time.time()
while not has("L4F104") and time.time() - t0 < 1800:
    time.sleep(8)
print("L4F104 done" if has("L4F104") else "timeout", flush=True)
subprocess.run(["taskkill", "/F", "/PID", "35180"], capture_output=True)
time.sleep(3)
with open(EXP / "calib_nat_job.log", "w", encoding="utf-8") as f:
    r = subprocess.run([sys.executable, str(EXP / "_run_calib_nat.py")], cwd=str(REPO), stdout=f, stderr=subprocess.STDOUT)
print("nat exit", r.returncode, flush=True)
