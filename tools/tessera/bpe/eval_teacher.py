# -*- coding: utf-8 -*-
"""Natural-temperature (raw softmax) eval of the two v1 teachers on the SAME eval
sets, plus greedy 250-byte samples.  Cross-tokenizer reference only: the
deploy-protocol own-sigma numbers live in eval_bpe.py.

byte teacher : tools/tessera/teacher.npz      (v1 recipe, corpus_en 21.5MB)
BPE  teacher : tools/tessera/bpe/teacher_bpe.npz (v1 recipe, corpus_v2 67.6MB)
bpb = CE_tok / (ln2 * avg_bytes_per_token); byte avgB = 1.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(HERE))

import train_distill as TD  # noqa: E402
import bpe as B  # noqa: E402

LN2 = math.log(2.0)
V = 512
DATA = TOOLS / "data"
PROMPTS = [b"It was the best of times, it was the ", b"The door opened and ",
           b"In the beginning "]


def windows(tok, seq):
    n = (tok.size - 1) // seq
    x = np.stack([tok[i * seq:i * seq + seq] for i in range(n)]).astype(np.int64)
    y = np.stack([tok[i * seq + 1:i * seq + 1 + seq] for i in range(n)]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def eval_windows(net, x, y, dev, batch):
    net.eval()
    tot = acc = n = 0
    with torch.no_grad():
        for i in range(0, x.shape[0], batch):
            xb = x[i:i + batch].to(dev)
            yb = y[i:i + batch].to(dev)
            lg = net(xb)
            tot += float(F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1))) * yb.numel()
            acc += int((lg.argmax(-1) == yb).sum())
            n += yb.numel()
    return tot / n, acc / n


def greedy(net, ids, ctx, max_new, stop_ids=()):
    net.eval()
    out = list(ids)
    with torch.no_grad():
        for _ in range(max_new):
            x = torch.tensor([out[-ctx:]], dtype=torch.long)
            t = int(net(x)[0, -1].argmax())
            out.append(t)
            if t in stop_ids:
                break
    return out[len(ids):]


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tz = B.load_tokenizer(HERE / "tokenizer.json")
    lens = B.token_byte_lens(tz)
    res = {"protocol": "natural-temperature raw CE (teacher softmax, no sigma calibration); "
                       "full non-overlapping windows, seq=128; byte bpb=CE/ln2; "
                       "BPE bpb=CE/(ln2*target_bytes/n_tokens); EOS counted",
           "teacher_byte": str(TOOLS / "teacher.npz"),
           "teacher_bpe": str(HERE / "teacher_bpe.npz"),
           "evals": {}, "gen": {}}
    nets = {"byte": TD.load_teacher(str(TOOLS / "teacher.npz"), dev),
            "bpe": TD.load_teacher(str(HERE / "teacher_bpe.npz"), dev)}
    for ev in ("old", "new"):
        raw = np.fromfile(DATA / ("eval_old_100k.bin" if ev == "old" else "eval_new_1m.bin"),
                          dtype=np.uint8).astype(np.int64)
        btok = np.load(HERE / ("eval_old_tokens.npy" if ev == "old" else "eval_new_tokens.npy")).astype(np.int64)
        e = {}
        for seq in (64, 128):
            for name, tok in (("byte", raw), ("bpe", btok)):
                x, y = windows(tok, seq)
                t0 = time.perf_counter()
                ce, acc = eval_windows(nets[name], x, y, dev, 64)
                if name == "byte":
                    avgB, tbytes = 1.0, int(y.numel())
                else:
                    yl = lens[y.numpy()]
                    tbytes = int(yl.sum())
                    avgB = tbytes / int(y.numel())
                bpb = ce / (LN2 * avgB)
                e[f"{name}_seq{seq}"] = {"seq": seq, "n_windows": int(x.shape[0]), "n_tokens": int(y.numel()),
                                         "target_bytes": tbytes, "avg_bytes_per_token": round(avgB, 6),
                                         "acc_pct": round(acc * 100, 3), "ce_nats_per_token": round(ce, 4),
                                         "bpb": round(bpb, 4), "seconds": round(time.perf_counter() - t0, 1)}
                print(f"[teacher {name} seq{seq}] {ev}: acc={acc * 100:.2f}%  CE={ce:.4f}  avgB={avgB:.3f}  bpb={bpb:.4f}",
                      flush=True)
            e[f"delta_bpb_byte_minus_bpe_seq{seq}"] = round(e[f"byte_seq{seq}"]["bpb"] - e[f"bpe_seq{seq}"]["bpb"], 4)
        res["evals"][ev] = e

    for name in ("bpe", "byte"):
        rows = []
        for p in PROMPTS:
            if name == "bpe":
                ids = B.encode(p, tz).tolist()
                new = greedy(nets["bpe"], ids, 128, 400, stop_ids=(tz["eos_id"],))
                txt = B.decode(new, tz)
                if isinstance(txt, bytes):
                    txt = txt.decode("utf-8", "replace")
            else:
                ids = list(p)
                new = greedy(nets["byte"], ids, 128, 250)
                txt = bytes(new).decode("utf-8", "replace")
            rows.append({"prompt": p.decode(), "gen_bytes": len(txt), "tokens": len(new),
                         "avg_bytes_per_token": round(len(txt) / max(1, len(new)), 3),
                         "gen": txt})
            print(f"[teacher gen {name}] {p!r} -> {txt!r}", flush=True)
        res["gen"][name] = rows
    (REPO / "results" / "bpe" / "teacher_eval.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[save] results/bpe/teacher_eval.json", flush=True)


if __name__ == "__main__":
    main()
