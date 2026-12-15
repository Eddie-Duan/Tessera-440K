# -*- coding: utf-8 -*-
"""BPE teacher/student experiment driver: monkeypatches train_distill.load_tokens
to read uint16 token ids produced by build_tokens.py, everything else unchanged.

  python tools/tessera/bpe/exp_bpe.py teacher --steps 6000 --seq 128 --batch 32 \
      --out tools/tessera/bpe/teacher_bpe.npz
  python tools/tessera/bpe/exp_bpe.py distill --steps 30000 --seq 128 --batch 32 \
      --teacher tools/tessera/bpe/teacher_bpe.npz --out tools/tessera/bpe/trained_bpe.npz
  python tools/tessera/bpe/exp_bpe.py gen --ckpt tools/tessera/bpe/trained_bpe.npz

Does NOT touch any production file/ckpt: teacher meta and student meta go next
to --out (or under results/bpe when --meta-json is given).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent.parent
RES = REPO / "results" / "bpe"
RES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(HERE))

import train_distill as TD  # noqa: E402  (production module, only monkeypatched)
import train as T           # noqa: E402
import bpe as B            # noqa: E402

EOS = 0x02


def load_token_stream(tokdir: Path):
    tr = np.load(tokdir / "train_tokens.npy").astype(np.int64)
    va = np.load(tokdir / "val_tokens.npy").astype(np.int64)
    return np.concatenate([tr, va]), va.size


def install(tokdir: Path):
    """Patch TD.load_tokens / TD.N_VAL so run_teacher/run_distill read BPE ids."""
    tok, n_val = load_token_stream(tokdir)
    TD.N_VAL = int(n_val)

    def load_tokens(path=None):
        print(f"[data] BPE tokens: train+val = {tok.size:,} tok (val={n_val:,} tok, "
              f"V={B.V}, EOS id={B.load_tokenizer(tokdir / 'tokenizer.json')['eos_id']})",
              flush=True)
        return tok
    TD.load_tokens = load_tokens
    return tok, n_val


def base_args(**kw):
    d = dict(data="", device="cuda", seed=20261210, steps=0, seq=128, batch=32,
             lr=3e-4, warmup=500, recal=250, val_every=500, init="", out="",
             gen=16, ckpt="", d_=384, layers=6, heads=12, ffn=1024,
             teacher="", target_acc=0.0, min_steps=4000, T=1.0, alpha=0.5,
             phase="float", sanitize=1)
    d.update(kw)
    # map python keywords -> argparse attr names
    if "d_" in d:
        d["d"] = d.pop("d_")
    return argparse.Namespace(**d)


def cmd_teacher(a):
    tokdir = Path(a.tokdir)
    install(tokdir)
    ns = base_args(steps=a.steps, seq=a.seq, batch=a.batch, lr=a.lr,
                   warmup=a.warmup, val_every=a.val_every, out=a.out,
                   d_=a.d, layers=a.layers, heads=a.heads, ffn=a.ffn,
                   target_acc=a.target_acc, min_steps=a.min_steps,
                   device=a.device, seed=a.seed)
    t0 = time.perf_counter()
    meta = TD.run_teacher(ns)
    meta["seconds_wall"] = round(time.perf_counter() - t0, 1)
    meta["tokens_per_step"] = int(a.seq * a.batch)
    meta["tokdir"] = str(tokdir)
    meta["kind"] = "bpe"
    mp = Path(a.out).with_suffix(".meta.json")
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[exp] teacher meta -> {mp}", flush=True)


def cmd_distill(a):
    tokdir = Path(a.tokdir)
    install(tokdir)
    # warm-start from a previous student ckpt is NOT used (fresh init) unless --init
    ns = base_args(steps=a.steps, seq=a.seq, batch=a.batch, lr=a.lr,
                   warmup=a.warmup, recal=a.recal, val_every=a.val_every,
                   init=a.init, out=a.out, teacher=a.teacher, T=a.T,
                   alpha=a.alpha, phase=a.phase, sanitize=a.sanitize,
                   device=a.device, seed=a.seed)
    t0 = time.perf_counter()
    meta, net = TD.run_distill(ns)
    meta["seconds_wall"] = round(time.perf_counter() - t0, 1)
    meta["tokens_per_step"] = int(a.seq * a.batch)
    meta["tokdir"] = str(tokdir)
    meta["kind"] = "bpe"
    mp = Path(a.out).with_suffix(".meta.json")
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[exp] student meta -> {mp}", flush=True)


PROMPTS = [
    b"It was the best of times, it was the ",
    b"The door opened and ",
    b"In the beginning ",
]


def _gen_bpe(net, tz, prompt: bytes, max_bytes: int = 250, ctx: int = 128,
             max_ntok: int = 0):
    ids = B.encode(prompt, tz).astype(np.int64).tolist()
    out = list(ids)
    n_new = 0
    net.eval()
    import torch
    with torch.no_grad():
        while n_new < 400:
            x = torch.tensor([out[-ctx:]], dtype=torch.long)
            t = int(net(x)[0, -1].argmax())
            if t == tz["eos_id"]:
                out.append(t)
                break
            out.append(t)
            n_new += 1
            if max_ntok and n_new >= max_ntok:
                break
            if len(B.decode(out[len(ids):], tz)) >= max_bytes:
                break
    gen = B.decode(out[len(ids):], tz)
    return gen, out[len(ids):]


def _gen_byte(net, prompt: bytes, max_bytes: int = 250, ctx: int = 64):
    from train import generate
    g = generate(net, prompt, n=max_bytes, ctx=ctx)
    return g[len(prompt):]


def cmd_gen(a):
    import torch
    from train_distill import load_student
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokdir = Path(a.tokdir)
    tz = B.load_tokenizer(tokdir / "tokenizer.json")
    prompts = PROMPTS
    res = {"prompts": [p.decode() for p in prompts], "bpe": [], "byte": []}
    bnet = load_student(a.ckpt, dev, hard=True) if a.ckpt and Path(a.ckpt).exists() else None
    ynet = load_student(a.byte_ckpt, dev, hard=True) if a.byte_ckpt and Path(a.byte_ckpt).exists() else None
    for p in prompts:
        row_b = {}
        if bnet is not None:
            gen, tids = _gen_bpe(bnet, tz, p, max_bytes=a.max_bytes, ctx=a.ctx,
                                 max_ntok=a.max_ntok)
            row_b = {"gen": gen.decode("utf-8", "replace"), "gen_bytes": len(gen),
                     "tokens": len(tids), "raw_bytes": gen.hex()}
            res["bpe"].append(row_b)
            print(f"[gen bpe] prompt={p.decode()!r}\n  {row_b['gen']!r}\n"
                  f"  ({len(gen)} B / {len(tids)} tok, {len(gen) / max(1, len(tids)):.2f} B/tok)",
                  flush=True)
        if ynet is not None:
            nbyte = a.byte_bytes or a.max_bytes
            for c in a.byte_ctxs:
                gen = _gen_byte(ynet, p, max_bytes=nbyte, ctx=c)
                res["byte"].append({"ctx": c, "prompt": p.decode(),
                                    "gen": gen.decode("utf-8", "replace"),
                                    "gen_bytes": len(gen)})
                print(f"[gen byte ctx={c}] prompt={p.decode()!r}\n  {gen.decode('utf-8', 'replace')!r}",
                      flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                               encoding="utf-8")
        print(f"[gen] -> {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["teacher", "distill", "gen"])
    ap.add_argument("--tokdir", default=str(HERE))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--recal", type=int, default=250)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--init", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--teacher", default=str(HERE / "teacher_bpe.npz"))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--byte-ckpt", default=str(TOOLS / "trained_distill.npz"))
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--phase", choices=["float", "qat"], default="float")
    ap.add_argument("--sanitize", type=int, default=1)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--target-acc", type=float, default=0.0)
    ap.add_argument("--min-steps", type=int, default=4000)
    ap.add_argument("--max-bytes", type=int, default=250)
    ap.add_argument("--max-ntok", type=int, default=0,
                    help="BPE: stop after this many new tokens (0 = bytes-based stop)")
    ap.add_argument("--byte-bytes", type=int, default=0,
                    help="byte model: generated bytes (0 = same as --max-bytes)")
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--byte-ctxs", default="64,128")
    a = ap.parse_args()
    a.byte_ctxs = [int(x) for x in a.byte_ctxs.split(",") if x]
    if a.cmd == "teacher":
        a.steps = a.steps or 6000
        cmd_teacher(a)
    elif a.cmd == "distill":
        a.steps = a.steps or 30000
        a.out = a.out or str(HERE / "trained_bpe.npz")
        cmd_distill(a)
    else:
        a.ckpt = a.ckpt or str(HERE / "trained_bpe.npz")
        cmd_gen(a)


if __name__ == "__main__":
    main()
