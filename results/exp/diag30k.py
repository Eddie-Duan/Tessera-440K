"""诊断：F448_30k 的 8-batch val 与 24-batch val 巨大差异从何而来。
按 24 个 val batch 逐个算 acc（hard=True / hard=False），看前 8 与后 16 是否分布不同，
并对照 F448_8k。只读 checkpoint，不改任何生产文件。
"""
import sys, time, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "tessera"))
import numpy as np
import torch
import train as T
import train_distill as TD

def main():
    dev = torch.device("cuda")
    tok = TD.load_tokens(TD.DATA)
    va = tok[-TD.N_VAL:]
    va_b = list(TD.batches(va, 64, 32, 24, 1234))
    res = {}
    for tag, path in [("F448_30k", REPO / "tools/tessera/exp/F448_30k.npz"),
                      ("F448_8k", REPO / "tools/tessera/exp/F448_8k.npz")]:
        for hard in (True, False):
            net = TD.load_student(str(path), dev, hard=hard)
            accs = []
            with torch.no_grad():
                for x, y in va_b:
                    x, y = x.to(dev), y.to(dev)
                    lg = net(x)
                    accs.append(round(float((lg.argmax(-1) == y).float().mean()) * 100, 2))
            a8 = sum(accs[:8]) / 8
            a24 = sum(accs) / 24
            res[f"{tag}|hard{int(hard)}"] = {"per_batch": accs, "first8": round(a8, 2), "all24": round(a24, 2)}
            print(f"{tag} hard={hard}: first8={a8:.2f} all24={a24:.2f} per-batch={accs}", flush=True)
    out = REPO / "results/exp/diag30k.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out, flush=True)

if __name__ == "__main__":
    main()
