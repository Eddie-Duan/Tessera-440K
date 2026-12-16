"""容量探针：不改 RTL 的「加容量/换配方」bpb 对照（12/16 精度目标）。

做两件事：
1) validate：把部署 ckpt（tools/tessera/bpe/trained_bpe_i8.npz）装进一个
   TessNet 同构的 fp32 代理模型（GQA 4:1、RoPE16、RMSNorm、SwiGLU、tied emb），
   用 eval_bpe.eval_stream（与排行榜同协议）量 bpb；若能复现部署值
   （old_100k 2.8165 / new_1M 2.7364 附近），说明代理模型忠实。
2) train：从头训练同一代理模型的两个容量变体（L=3、FFN=384）与一个对照
   （L=2、FFN=320），配方与 BPE-int8 蒸馏一致：teacher_bpe（10.8M）逐 token
   蒸馏 + CE，T=1.0、alpha=0.5、lr=3e-4、warmup 500、batch 32、seq 128。
   三者同 step 数（默认 12000），比较 old_100k / new_1M 的 bpb 差值。
判据：Δbpb（变体 - 对照）≥ ~0.05 才算「容量有实质收益」。

用法：
  python results/exp/_probe_capacity.py validate
  python results/exp/_probe_capacity.py train --steps 12000 \
      --configs control:2:320,L3:3:320,F384:2:384 --out results/exp/probe_capacity.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]                       # results/exp/_probe_capacity.py -> 工程根
BPE = ROOT / "tools" / "tessera" / "bpe"
sys.path.insert(0, str(ROOT / "tools" / "tessera"))
sys.path.insert(0, str(BPE))

import train_distill as TD                   # noqa: E402
import train as T                            # noqa: E402
import eval_bpe as EB                        # noqa: E402
import bpe as B                              # noqa: E402

D, H, HD, KVH, QPG, V = 128, 8, 16, 2, 4, 512
SEQ, BATCH = 128, 32
CKPT = BPE / "trained_bpe_i8.npz"
TEACHER = BPE / "teacher_bpe.npz"
TOKDIR = BPE


def log(msg):
    print(msg, flush=True)


class ProbeTess(nn.Module):
    """TessNet 同构 fp32 代理：GQA(H=8,KVH=2,HD=16) / RoPE16 / RMSNorm / SwiGLU / tied emb。"""

    def __init__(self, layers=2, ffn=320, seed=20261210, vocab=V, qweights=False):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.layers, self.ffn, self.d = layers, ffn, D
        self.qweights = qweights
        self.emb = nn.Parameter(torch.randn(vocab, D, generator=g) * 0.02)
        self.w = nn.ParameterDict()
        for i in range(layers):
            for n, shp in (("wq", (D, D)), ("wk", (KVH * HD, D)), ("wv", (KVH * HD, D)),
                           ("wo", (D, D)), ("gate", (ffn, D)), ("up", (ffn, D)),
                           ("down", (D, ffn))):
                self.w[f"L{i}_{n}"] = nn.Parameter(torch.randn(*shp, generator=g) * 0.02)
            for n in ("g1", "g2"):
                self.w[f"L{i}_{n}"] = nn.Parameter(torch.ones(D))
        inv = 1.0 / (10000 ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))
        f = torch.outer(torch.arange(SEQ, dtype=torch.float32), inv)
        self.register_buffer("cos", f.cos(), persistent=False)
        self.register_buffer("sin", f.sin(), persistent=False)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def _qw(self, p):
        """per-tensor 对称 int8 权重 STE（前向=量化后的实值，反向恒等）"""
        if not self.qweights:
            return p
        scale = (p.detach().abs().max() / 127.0).clamp_min(1e-12)
        t = p / scale
        q = torch.clamp(torch.round(t), -127.0, 127.0) * scale
        return q + (p - p.detach())

    def _rms(self, x, g):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g

    def _rope(self, x, nheads):
        b, t, _ = x.shape
        xh = x.view(b, t, nheads, HD)
        c = self.cos[:t].view(1, t, 1, HD // 2)
        s = self.sin[:t].view(1, t, 1, HD // 2)
        a, bb = xh[..., 0::2], xh[..., 1::2]
        out = torch.empty_like(xh)
        out[..., 0::2] = a * c - bb * s
        out[..., 1::2] = a * s + bb * c
        return out.reshape(b, t, nheads * HD)

    def forward(self, idx):
        b, t = idx.shape
        emb = self._qw(self.emb)
        x = emb[idx]
        for i in range(self.layers):
            p = f"L{i}"
            W = self._qw
            h = self._rms(x, W(self.w[f"{p}_g1"]))
            q = self._rope(F.linear(h, W(self.w[f"{p}_wq"])), H)
            k = self._rope(F.linear(h, W(self.w[f"{p}_wk"])), KVH)
            v = F.linear(h, W(self.w[f"{p}_wv"]))
            qh = q.view(b, t, H, HD).transpose(1, 2)
            kh = k.view(b, t, KVH, HD).transpose(1, 2).repeat_interleave(QPG, dim=1)
            vh = v.view(b, t, KVH, HD).transpose(1, 2).repeat_interleave(QPG, dim=1)
            att = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
            o = F.linear(att.transpose(1, 2).reshape(b, t, D), W(self.w[f"{p}_wo"]))
            x = x + o
            h2 = self._rms(x, W(self.w[f"{p}_g2"]))
            x = x + F.linear(
                F.silu(F.linear(h2, W(self.w[f"{p}_gate"]))) * F.linear(h2, W(self.w[f"{p}_up"])),
                W(self.w[f"{p}_down"]))
        xn = self._rms(x, W(self.w[f"L{self.layers - 1}_g2"]))
        return xn @ emb.t()


def load_deployed_into(proxy: ProbeTess, ckpt=CKPT):
    sd = np.load(ckpt)
    with torch.no_grad():
        proxy.emb.copy_(torch.tensor(sd["emb"]))
        for k in sd.files:
            if k == "emb":
                continue
            tgt = proxy.w[k.replace(".", "_")]
            tgt.copy_(torch.tensor(sd[k]).reshape(tgt.shape))
    return proxy


def rms(x, g):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g


def eval_bpb(net, dev, which="old", n_boot=300):
    tz = B.load_tokenizer(TOKDIR / "tokenizer.json")
    plens = np.asarray(B.token_byte_lens(tz), dtype=np.float64)
    tokf = TOKDIR / ("eval_old_tokens.npy" if which == "old" else "eval_new_tokens.npy")
    ptok = np.load(tokf)
    net.eval()
    r = EB.eval_stream(net, ptok, plens, SEQ, dev, BATCH, n_boot=n_boot)
    return {"n_windows": r["n_windows"], "n_tokens": r["n_tokens"],
            "acc_pct": r["acc_pct"], "ce_cal": r["own"]["ce_cal"],
            "bpb": r["own"]["bpb_cal"], "bpb_ci": r["own"]["bpb_cal_ci"],
            "sigma": r["sigma_own"], "seconds": r["seconds"]}


def cmd_validate(a):
    dev = TD.pick_device(a.device)
    proxy = ProbeTess(2, 320).to(dev)
    load_deployed_into(proxy)
    log(f"[validate] proxy params={proxy.n_params():,}（部署 int8 模型 393,728 参数）")
    out = {}
    for w in ("old", "new"):
        r = eval_bpb(proxy, dev, w)
        log(f"[validate] eval_{w}: bpb={r['bpb']} ci={r['bpb_ci']} ce_cal={r['ce_cal']} "
            f"acc={r['acc_pct']}% sigma={r['sigma']} windows={r['n_windows']}")
        out[w] = r
    log("[validate] 对照（部署 int8 硬口径，已知）：old 2.8165 / new 2.7364")
    Path(a.out).write_text(json.dumps({"mode": "validate", "proxy": out}, ensure_ascii=False,
                                      indent=1), encoding="utf-8")
    log(f"[validate] saved {a.out}")


def cmd_train(a):
    torch.manual_seed(a.seed)
    dev = TD.pick_device(a.device)
    tr = np.load(TOKDIR / "train_tokens.npy").astype(np.int64)
    va = np.load(TOKDIR / "val_tokens.npy").astype(np.int64)
    va_b = list(TD.batches(va, SEQ, 32, 24, 1234))
    log(f"[data] BPE train={tr.size:,} tok  val={va.size:,} tok  V={V}")
    tnet = TD.load_teacher(str(TEACHER), dev).eval()
    tnet.requires_grad_(False)
    x0 = va_b[0][0].to(dev)
    with torch.no_grad():
        tz0 = tnet(x0)
        tz0 = tz0 - tz0.mean(-1, keepdim=True)
        tscale = max(float(tz0.detach().std(-1).mean()), 1e-6)
    log(f"[teacher] logits 逐 token std={tscale:.3f}  T=1.0 alpha=0.5")
    results = {}
    for spec in a.configs.split(","):
        name, ls, fs = spec.split(":")
        layers, ffn = int(ls), int(fs)
        t0 = time.perf_counter()
        net = ProbeTess(layers, ffn, seed=a.seed, qweights=bool(a.qweights)).to(dev)
        npar = net.n_params()
        log(f"[config {name}] L={layers} FFN={ffn} params={npar:,}  steps={a.steps}")
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        with torch.no_grad():
            z0 = net(x0)
            z0 = z0 - z0.mean(-1, keepdim=True)
            lscale = max(float(z0.detach().std(-1).mean()), 1.0)
        if a.lscale > 0:
            log(f"[config {name}] lscale 覆盖：init-auto={lscale:.3f} -> {a.lscale}（训练 CE 温度 T={1/a.lscale:.2f}）")
            lscale = a.lscale
        steps = a.steps
        best, best_w, run, run_n = 1e9, None, 0.0, 0
        for step, (x, y) in enumerate(TD.batches(tr, SEQ, BATCH, steps, a.seed)):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            w = min(1.0, (step + 1) / 500.0)
            c = 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
            for g in opt.param_groups:
                g["lr"] = a.lr * w * (0.1 + 0.9 * c)
            lg = net(x)
            ce = T._normed_ce(lg, y, lscale)
            with torch.no_grad():
                lgt = tnet(x)
            loss = 0.5 * ce + 0.5 * TD.kd_loss(lg, lgt, lscale, tscale, 1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            run += float(loss.detach())
            run_n += 1
            if (step + 1) % 100 == 0:
                dt = time.perf_counter() - t0
                log(f"  [{name}] step {step + 1:5d} loss {run / run_n:.4f} "
                    f"{dt:6.1f}s ({(step + 1) / dt:.1f} it/s)")
                run, run_n = 0.0, 0
            if (step + 1) % 500 == 0 or step + 1 == steps:
                vl, vacc = T.val_eval(net, va, SEQ, va_b[:8], dev, lscale)
                tag = ""
                if vl < best:
                    best = vl
                    best_w = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    tag = "  <- best"
                log(f"  [{name}] val @{step + 1} loss {vl:.4f} acc {vacc * 100:.2f}% "
                    f"best {best:.4f}{tag}")
        net.load_state_dict(best_w)
        net.eval()
        dt = time.perf_counter() - t0
        old = eval_bpb(net, dev, "old")
        new = eval_bpb(net, dev, "new")
        results[name] = {"layers": layers, "ffn": ffn, "params": npar,
                         "steps": steps, "seconds": round(dt, 1),
                         "best_val_loss": round(best, 4),
                         "old": old, "new": new}
        log(f"[done {name}] {dt:.0f}s  old bpb={old['bpb']}  new bpb={new['bpb']}")
        Path(a.out).write_text(json.dumps({"mode": "train", "configs": results,
                                           "lscale": round(lscale, 1),
                                           "tscale": round(tscale, 3)},
                                          ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[saved] {a.out}")
    if "control" in results:
        base = results["control"]
        for k, r in results.items():
            if k == "control":
                continue
            log(f"[delta {k}] old {r['old']['bpb'] - base['old']['bpb']:+.4f}  "
                f"new {r['new']['bpb'] - base['new']['bpb']:+.4f}  (vs control)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "train", "all"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--configs", default="control:2:320,L3:3:320,F384:2:384")
    ap.add_argument("--lscale", type=float, default=0.0,
                    help="覆盖训练 CE 的固定 scale（0=用 init 自动值 ≈0.2，即 T≈5 的锐化训练；"
                         "设为 1.3 可模拟部署 int8 的近似自然温度 T≈1）")
    ap.add_argument("--qweights", type=int, default=0,
                    help="1 = per-tensor symmetric int8 STE weights+emb（模拟部署 int8 权重格点，其余仍 fp32）")
    ap.add_argument("--out", default=str(ROOT / "results" / "exp" / "probe_capacity.json"))
    a = ap.parse_args()
    if a.mode in ("validate", "all"):
        cmd_validate(a)
    if a.mode in ("train", "all"):
        cmd_train(a)


if __name__ == "__main__":
    main()
