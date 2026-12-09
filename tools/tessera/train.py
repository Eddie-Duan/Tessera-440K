# -*- coding: utf-8 -*-
"""Tessera-440K 训练：把随机权重换成训练过的字节级语言模型。

与 RTL / int 参考模型对齐的要点
--------------------------------
* 词表 512：id 0..255 = 原始字节，256..511 未使用（训练只用到前 256）；
* d_model=128、2 层、8 个 q 头 × head_dim=16、**2 个 KV 头**（GQA，h → h//4）、
  FFN 320、SwiGLU、pre-norm、Embedding 与 LM Head 共享权重、RoPE 作用在 16 维上；
* **Pow2-RMSNorm**：y = x·γ / 2^k，k = max(0, bitlen(Σx²) − 7)。k 是整数、按行
  detached 计算，所以前向就是硬件的台阶，梯度照常回传到 x 与 γ；
* 前向默认在**整数单位**里算（激活是 int8 值、权重是 int4 值），见 `TessNet`：
    - `hard=False`（float 阶段）：不取整，只做 ±127 饱和 —— 等价 TesseraFP32；
    - `hard=True`（qat 阶段）：所有激活边界都按 `rs`（round-half-up）+ `sat8` 取整，
      与 ref_int.Tessera 逐位一致（可 `--check-ref` 验证）。
  两种模式共用同一套 int4/int8 权重（STE 量化）与同一套 per-channel 表，
  所以 "hard=False vs hard=True" 就是 run_all.py 里的 fp32 对照口径；
* per-channel 表 / SH 直接用 `quantize.calibrate()` 算（每 `--recal` 步重标定一次），
  保证训练看到的就是板上那套定点数。

用法
----
  python tools/tessera/train.py --phase float --steps 3000          # 阶段 A：float
  python tools/tessera/train.py --phase qat --steps 600 \
      --init tools/tessera/trained.npz                              # 阶段 B：QAT
  python tools/tessera/train.py --eval                              # 看量化后效果

产物：tools/tessera/trained.npz（键名/形状 = quantize.build_weights() 的 weights 字典，
值是量化前的 float 权重，由 build_weights() 用 quantize_tensor 落到 int4/int8）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_int as R          # noqa: E402
import quantize as Q         # noqa: E402

DATA = HERE / "data" / "tinyshakespeare.txt"
OUT = HERE / "trained.npz"
META = HERE / "trained.meta.json"
PROMPT = Q.CALIB_PROMPT


# ------------------------------------------------------------------ 数据
def load_tokens(path=DATA) -> np.ndarray:
    """字节级语料：每个字节直接当 token id（0..255），与 RTL 的 char→id 一致"""
    raw = np.fromfile(path, dtype=np.uint8)
    assert raw.size > 1, f"语料太小或不存在：{path}"
    return raw


def make_batches(tok: np.ndarray, seq: int, batch: int, steps: int, seed: int):
    """随机起点采样 (x, y)，y 是 x 右移一个字节（next-byte 预测）"""
    rng = np.random.default_rng(seed)
    hi = tok.size - seq - 1
    for _ in range(steps):
        idx = rng.integers(0, hi, size=batch)
        x = np.stack([tok[i:i + seq] for i in idx]).astype(np.int64)
        y = np.stack([tok[i + 1:i + seq + 1] for i in idx]).astype(np.int64)
        yield torch.from_numpy(x), torch.from_numpy(y)


# ------------------------------------------------------------- 量化原语（STE）
def q_ste(p: torch.Tensor, denom: int, qmin: int) -> torch.Tensor:
    """per-tensor 对称量化的直通梯度版：前向返回 **整数** q，反向 1/scale。

    q = clamp(round(p/scale), qmin, denom)，scale = max|p|/denom，
    与 quantize.quantize_tensor 完全一致（只是不乘回 scale，因为前向在整数单位里）。
    """
    scale = (p.detach().abs().max() / float(denom)).clamp_min(1e-12)
    t = p / scale
    q = torch.clamp(torch.round(t), qmin, denom)
    return q + (t - t.detach())          # 前向 == q，反向 d/dp = 1/scale


def q_gamma(p: torch.Tensor) -> torch.Tensor:
    """γ 是 int8（Q7，127 ≈ 1.0）：前向 round+clamp，反向恒等"""
    q = torch.clamp(torch.round(p), -127, 127)
    return q + (p - p.detach())


class _RS:
    """rs 的两种口径：hard 时 round-half-up；否则只除不清。"""

    def __init__(self, hard: bool):
        self.hard = hard

    def shift(self, x: torch.Tensor, s) -> torch.Tensor:
        if isinstance(s, int):
            if s == 0:
                return x
            d = float(1 << s)
        else:
            d = torch.pow(torch.tensor(2.0), s.to(x.dtype))
        y = x / d
        if not self.hard:
            return y
        h = torch.floor(y + 0.5)
        return h + (x - x.detach())       # STE：前向取整，反向 1

    def sat8(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, -127.0, 127.0)

    def __call__(self, x, s):
        return self.sat8(self.shift(x, s))


# ------------------------------------------------------------------ 模型
class TessNet(torch.nn.Module):
    """整数单位下的 Tessera-440K（hard=True 与 ref_int.Tessera 逐位一致）"""

    def __init__(self, hard: bool = True, seed: int = 0):
        super().__init__()
        self.hard = hard
        self.rs = _RS(hard)
        g = torch.Generator().manual_seed(seed)
        self.emb = torch.nn.Parameter(torch.randn(R.V, R.D, generator=g) * 0.02)
        self.w = torch.nn.ParameterDict()
        for name, _off, rows, cols in R.LAYOUT:
            if name == "emb":            # emb 单独一个 Parameter（见上），别再建一份
                continue
            if R.is_gamma(name):
                self.w[name.replace(".", "_")] = torch.nn.Parameter(
                    torch.full((rows, cols), float(R.GAMMA_INIT)))
            else:
                self.w[name.replace(".", "_")] = torch.nn.Parameter(
                    torch.randn(rows, cols, generator=g) * 0.02)
        luts = R.default_luts()
        self.register_buffer("exp_lut", torch.tensor(luts["exp"], dtype=torch.float32))
        self.register_buffer("silu_lut", torch.tensor(luts["silu"], dtype=torch.float32))
        self.register_buffer("cosq", torch.tensor(luts["cos"], dtype=torch.float32))
        self.register_buffer("sinq", torch.tensor(luts["sin"], dtype=torch.float32))
        self.sh, self.mul, self.shq = {}, {}, {}
        self.rec = None                      # 非 None 时记录诊断量（见 --diag）

    # ---- 参数名
    def W(self, name: str) -> torch.Tensor:
        return self.w[name.replace(".", "_")]

    def int_tensor(self, name: str) -> torch.Tensor:
        p = self.W(name)
        if R.is_gamma(name):
            return q_gamma(p)
        if name in R.I8_TENSORS:
            return q_ste(p, 127, -127)
        return q_ste(p, Q.W_QMAX, -8)

    def int_emb(self) -> torch.Tensor:
        return q_ste(self.emb, 127, -127)

    # ---- per-channel 表（由 quantize.calibrate 给出）
    def set_calib(self, sh: dict, tables: dict):
        self.sh = {k: int(v) for k, v in sh.items()}
        self.mul = {k: torch.tensor(v[0], dtype=torch.float32) for k, v in tables.items()}
        self.shq = {k: torch.tensor(v[1], dtype=torch.int64) for k, v in tables.items()}

    def int_weights(self) -> dict:
        """当前参数的整数权重（给 quantize.calibrate 用）"""
        out = {}
        with torch.no_grad():
            for name, _o, _r, _c in R.LAYOUT:
                if name == "emb":
                    out[name] = self.int_emb().round().to(torch.int64).numpy()
                else:
                    out[name] = self.int_tensor(name).round().to(torch.int64).numpy()
        return out

    # ---- 算子
    def norm(self, X: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """Pow2-RMSNorm：k = max(0, bitlen(Σx²) − 7)，y = sat8(rs(x·γ, k))"""
        ss = (X * X).sum(-1, keepdim=True)
        _m, e = torch.frexp(ss)                      # e = floor(log2)+1 = bitlen
        k = (e.to(torch.float32) - R.POW2_SHIFT).clamp_min(0.0)
        y = X * g / torch.exp2(k)
        return self.rs.sat8(y if not self.hard else self.rs.shift(X * g, k))

    def lin(self, A: torch.Tensor, name: str, sh_key: str) -> torch.Tensor:
        """y_q = sat8(rs(A·Wᵀ · MUL, 7+SH))；无表时退回全局 SH"""
        W = self.int_tensor(name)
        y = A @ W.t()
        if name in self.mul:
            y = self.rs.shift(y * self.mul[name], 7 + self.shq[name])
        else:
            y = self.rs.shift(y, int(self.sh[sh_key]))
        return self.rs.sat8(y)

    def rope(self, X: torch.Tensor, heads: int) -> torch.Tensor:
        """RoPE：头内相邻维成对，Q15 表，rs(...,15)"""
        B, T, _ = X.shape
        xh = X.reshape(B, T, heads, R.HD)
        c = self.cosq[:T].view(1, T, 1, R.HD // 2)      # (T, HD/2) → 广播到头上
        s = self.sinq[:T].view(1, T, 1, R.HD // 2)
        a, b = xh[..., 0::2], xh[..., 1::2]
        ev = self.rs.shift(a * c - b * s, R.ROPE_Q)
        od = self.rs.shift(a * s + b * c, R.ROPE_Q)
        out = torch.empty_like(xh)
        out[..., 0::2] = self.rs.sat8(ev)
        out[..., 1::2] = self.rs.sat8(od)
        return out.reshape(B, T, heads * R.HD)

    def attn(self, q, k, v, layer: int) -> torch.Tensor:
        """因果注意力：s = sat8(rs(Q·K, SCORE_SH)) → softmax → p → AV"""
        B, T, _ = q.shape
        qh = q.reshape(B, T, R.H, R.HD).transpose(1, 2)              # (B,H,T,HD)
        kh = k.reshape(B, T, R.KVH, R.HD).transpose(1, 2)            # (B,KVH,T,HD)
        vh = v.reshape(B, T, R.KVH, R.HD).transpose(1, 2)
        kh = kh.repeat_interleave(R.QPG, dim=1)                      # h // 4
        vh = vh.repeat_interleave(R.QPG, dim=1)
        s32 = qh @ kh.transpose(-1, -2)                              # (B,H,T,T)
        if self.rec is not None:
            self.rec.setdefault("dbg", {})[f"sat_L{layer}"] = float(
                (s32.abs() / 2 ** R.SCORE_SH > 127).float().mean())
            self.rec["dbg"][f"|q|_L{layer}"] = float(qh.abs().mean())
            self.rec["dbg"][f"|k|_L{layer}"] = float(kh.abs().mean())
        s = self.rs.sat8(self.rs.shift(s32, R.SCORE_SH))
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        s = s.masked_fill(mask, float("-inf"))
        if self.hard:
            m = s.max(dim=-1, keepdim=True).values
            d = torch.clamp(m - s, max=31.0)                          # -inf → 31
            e = self.exp_lut[d.long()].to(torch.float32)
            S = e.sum(-1, keepdim=True)
            Rr = torch.floor(2.0 ** 30 / S)                           # 整数 R
            p = self.rs.sat8(torch.floor(e * Rr / 2.0 ** 23))
        else:
            m = s.max(dim=-1, keepdim=True).values
            d = torch.clamp(m - s, max=31.0)
            e = torch.exp(-d / R.EXP_STEP)
            p = self.rs.sat8(128.0 * e / e.sum(-1, keepdim=True))
        y = p @ vh                                                    # (B,H,T,HD)
        y = self.rs.sat8(self.rs.shift(y, int(self.sh[f"SH_AV_L{layer}"])))
        return y.transpose(1, 2).reshape(B, T, R.H * R.HD)

    def swiglu(self, g, u):
        """h = sat8(rs(SILU_LUT[g+128]·u, 7))"""
        if self.hard:
            silu = self.silu_lut[torch.clamp(g + 128, 0, 255).long()]
        else:
            silu = g * torch.sigmoid(g)
        return self.rs.sat8(self.rs.shift(silu * u, R.SILU_SH))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        emb = self.int_emb()
        X = self.rs.sat8(emb[tokens])                                # (B,T,D)
        for layer in range(R.L):
            p = f"L{layer}"
            xn = self.norm(X, q_gamma(self.W(f"{p}.g1")))
            q = self.rope(self.lin(xn, f"{p}.wq", f"SH_WQ_L{layer}"), R.H)
            k = self.rope(self.lin(xn, f"{p}.wk", f"SH_WK_L{layer}"), R.KVH)
            v = self.lin(xn, f"{p}.wv", f"SH_WV_L{layer}")
            att = self.attn(q, k, v, layer)
            o = self.lin(att, f"{p}.wo", f"SH_WO_L{layer}")
            X = self.rs.sat8(X + self.rs.shift(o, int(self.sh[f"SH_ADD_L{layer}"])))
            xn2 = self.norm(X, q_gamma(self.W(f"{p}.g2")))
            g = self.lin(xn2, f"{p}.gate", f"SH_GATE_L{layer}")
            u = self.lin(xn2, f"{p}.up", f"SH_UP_L{layer}")
            h = self.swiglu(g, u)
            d = self.lin(h, f"{p}.down", f"SH_DOWN_L{layer}")
            X = self.rs.sat8(X + self.rs.shift(d, int(self.sh[f"SH_ADD_L{layer}"])))
        xn = self.norm(X, q_gamma(self.W(f"L{R.L - 1}.g2")))
        return xn @ emb.t()                                           # (B,T,V)


# ------------------------------------------------------------------ 标定
def recalibrate(net: TessNet, luts) -> dict:
    """用 ref_int 的标定流程，从当前整数权重重算 SH 与 per-channel 表"""
    w = net.int_weights()
    sh, maxabs, passes, extra, tables = Q.calibrate(w, luts)
    net.set_calib(sh, tables)
    return {"sh": sh, "extra": extra, "passes": passes,
            "maxabs": {k: int(v) for k, v in maxabs.items()}}


# ------------------------------------------------------------------ 训练
def val_eval(net: TessNet, tok, seq, batches, device, scale=1.0):
    """验证：scale = 训练用的固定温度（与训练口径一致）；scale=1 是 T=1 的真实 CE"""
    net.eval()
    tot, acc, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            lg = net(x)
            tot += float(_normed_ce(lg, y, scale)) * y.numel()
            acc += int((lg.argmax(-1) == y).sum())
            n += y.numel()
    net.train()
    return tot / n, acc / n


def _normed_ce(lg, y, scale):
    """固定温度的 CE：逐 token 减均值 + 除以一个**训练开始时定下的固定** scale。

    为什么必须处理尺度：int8 emb × int8 激活让 logits 天然是 10³ 量级（量纲不是
    bug，见 docs），而且每个 token 有一个所有类共同的直流分量。直接算 CE 会
    one-hot 饱和、梯度只剩 ±1 个类。
      * 减均值：逐 token 常数平移，**不改变 argmax / 余弦**；
      * 除固定 scale：只把梯度条件数拉回正常范围，模型仍可以通过拉开 margin 把
        CE 继续压低（若改成逐次自适应归一化，CE 会卡在 ~3.5 的地板上，训不动）。
    """
    z = lg - lg.mean(-1, keepdim=True)
    return F.cross_entropy((z / scale).reshape(-1, R.V), y.reshape(-1))


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    dev = torch.device("cpu")
    tok = load_tokens()
    n_val = 100_000
    tr, va = tok[:-n_val], tok[-n_val:]
    print(f"[data] {DATA} {tok.size:,} B（train {tr.size:,} / val {va.size:,}）")

    net = TessNet(hard=args.phase == "qat", seed=args.seed).to(dev)
    if args.init:
        sd = np.load(args.init)
        with torch.no_grad():
            net.emb.copy_(torch.tensor(sd["emb"]))
            for name, _o, _r, _c in R.LAYOUT:
                if name == "emb":
                    continue
                net.W(name).copy_(torch.tensor(sd[name]))
        print(f"[init] 从 {args.init} 载入权重")

    luts = R.default_luts()
    if args.simple:      # 诊断用：关掉 per-channel 表 / 右移（只看 int4+pow2norm 的极限）
        info = {"extra": 0, "sh": {k: 0 for k in R.SH_KEYS}, "passes": 0,
                "maxabs": {}}
        net.set_calib(info["sh"], {})
        print("[calib] --simple：SH 全 0、无 per-channel 表（仅诊断，不可上板）")
    else:
        info = recalibrate(net, luts)
        print(f"[calib] SH_ADD extra={info['extra']}，"
              f"SH: " + " ".join(f"{k}={v}" for k, v in info["sh"].items()))

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.0)
    vb = list(make_batches(va, args.seq, args.batch, 24, seed=1234))
    with torch.no_grad():
        lg0 = net(vb[0][0].to(dev))
        z0 = lg0 - lg0.mean(-1, keepdim=True)
        lscale = max(float(z0.detach().std(-1).mean()), 1.0)
    print(f"[loss] 初始逐 token logits std={lscale:.1f}（量纲天然 10³，板上只取 argmax；"
          f"训练用固定温度，CE 起始 ≈ {math.log(R.V):.2f}）")

    steps, t0 = args.steps, time.perf_counter()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps,
                                                       eta_min=args.lr * 0.1)
    batches = make_batches(tr, args.seq, args.batch, steps, seed=args.seed)
    run, run_n = 0.0, 0
    best = 1e9
    for step, (x, y) in enumerate(batches):
        x, y = x.to(dev), y.to(dev)
        lg = net(x)
        loss = _normed_ce(lg, y, lscale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        run += float(loss.detach())
        run_n += 1
        if (step + 1) % 100 == 0:
            dt = time.perf_counter() - t0
            print(f"  step {step + 1:5d}  loss {run / run_n:.4f}  "
                  f"lr {opt.param_groups[0]['lr']:.1e}  {dt:6.1f}s "
                  f"({(step + 1) / dt:.1f} it/s)", flush=True)
            run, run_n = 0.0, 0
        if args.recal and not args.simple and (step + 1) % args.recal == 0:
            info = recalibrate(net, luts)
            print(f"  [recal @ {step + 1}] SH_ADD extra={info['extra']}", flush=True)
        if args.val_every and (step + 1) % args.val_every == 0:
            vq, aq = val_eval(net, va, args.seq, vb[:8], dev, lscale)
            print(f"  [val @ {step + 1}] loss {vq:.4f} acc {aq * 100:.2f}%", flush=True)
        if args.minutes and (time.perf_counter() - t0) > args.minutes * 60:
            print(f"  [time] 到 {args.minutes} 分钟上限，停在 step {step + 1}")
            steps = step + 1
            break
        if args.minutes and (time.perf_counter() - t0) > args.minutes * 60:
            print(f"  [time] 到 {args.minutes} 分钟上限，停在 step {step + 1}")
            steps = step + 1
            break

    t1 = time.perf_counter()
    vl, vacc = val_eval(net, va, args.seq, vb, dev, lscale)
    vl1, vacc1 = val_eval(net, va, args.seq, vb, dev, 1.0)
    print(f"[val] 同温度口径 loss {vl:.4f} acc {vacc * 100:.2f}%；"
          f"T=1（裸 logits）loss {vl1:.1f} acc {vacc1 * 100:.2f}%")

    # 保存：键名 = quantize.build_weights() 的 weights 字典
    out = {}
    with torch.no_grad():
        out["emb"] = net.emb.detach().numpy().astype(np.float32)
        for name, _o, _r, _c in R.LAYOUT:
            if name == "emb":
                continue
            out[name] = net.W(name).detach().numpy().astype(np.float32)
    np.savez(args.out, **out)
    m = {"data": str(DATA), "bytes": int(tok.size), "phase": args.phase,
         "steps": steps, "seconds": round(t1 - t0, 1), "seq": args.seq,
         "batch": args.batch, "lr": args.lr, "loss_t": round(vl, 4),
         "loss_t1": round(vl1, 4), "acc": round(vacc, 4), "acc_t1": round(vacc1, 4),
         "calib_extra": info["extra"], "sh": info["sh"], "out": str(args.out)}
    META.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[save] {args.out}（{len(out)} 个张量）+ {META.name}")
    return net


# ------------------------------------------------------------------ 评估/生成
def load_net_from_npz(path, hard=True):
    """按部署口径构造：int4/int8 权重 + quantize.calibrate 的 SH/表"""
    net = TessNet(hard=hard, seed=0)
    sd = np.load(path)
    with torch.no_grad():
        net.emb.copy_(torch.tensor(sd["emb"]))
        for name, _o, _r, _c in R.LAYOUT:
            if name == "emb":
                continue
            net.W(name).copy_(torch.tensor(sd[name]))
    info = recalibrate(net, R.default_luts())
    return net, info


@torch.no_grad()
def generate(net, prompt: bytes, n: int = 120, ctx: int = 64) -> bytes:
    net.eval()
    ids = list(prompt)
    for _ in range(n):
        x = torch.tensor([ids[-ctx:]], dtype=torch.long)
        lg = net(x)[0, -1]
        ids.append(int(lg.argmax()))
    return bytes(ids)


def evaluate(args):
    if not Path(args.out).exists():
        sys.exit(f"没有 {args.out}，先训练")
    tok = load_tokens()
    va = tok[-100_000:]
    net_h, info = load_net_from_npz(args.out, hard=True)
    net_f, _ = load_net_from_npz(args.out, hard=False)
    vb = list(make_batches(va, args.seq, args.batch, 24, seed=1234))
    with torch.no_grad():
        z = net_h(vb[0][0])
        sc = max(float((z - z.mean(-1, keepdim=True)).detach().std(-1).mean()), 1.0)
    lh, ah = val_eval(net_h, va, args.seq, vb, torch.device("cpu"), sc)
    lf, af = val_eval(net_f, va, args.seq, vb, torch.device("cpu"), sc)
    print(f"[eval] 部署口径(hard)  val loss {lh:.4f}  acc {ah * 100:.2f}%")
    print(f"[eval] fp32 口径       val loss {lf:.4f}  acc {af * 100:.2f}%")
    print(f"[eval] 训练温度 scale={sc:.1f}；标定 SH_ADD extra={info['extra']}")
    e = net_h.int_emb().detach().round().numpy()
    groups = (("ASCII 0x00-0x7F", slice(0, 128)), ("非 ASCII 0x80-0xFF", slice(128, 256)),
              ("未使用 256-511", slice(256, 512)))
    msg = "，".join(f"{n} rms={np.sqrt((e[s] ** 2).mean()):.1f} "
                    f"max|·|={np.abs(e[s]).max()}" for n, s in groups)
    print(f"[eval] emb 分组：{msg}")
    sample = generate(net_h, b"ROMEO:", n=args.gen)
    print("[gen] " + sample.decode("utf-8", "replace").replace("\n", "\\n"))
    return lh, ah, lf, af


def check_ref(args):
    """验证 hard 口径与 ref_int 整数模型逐位一致（同权重、同 SH/表）"""
    net, info = load_net_from_npz(args.out, hard=True) if Path(args.out).exists() else (None, None)
    if net is None:
        sys.exit(f"没有 {args.out}")
    w = net.int_weights()
    luts = R.default_luts()
    sh, _ma, _p, _e, tables = Q.calibrate(w, luts)
    m = R.Tessera(w, luts, sh, {k: v[0] for k, v in tables.items()},
                  {k: v[1] for k, v in tables.items()})
    ref = m.prefill(list(PROMPT))
    with torch.no_grad():
        got = net(torch.tensor([list(PROMPT)])).numpy()[0]
    same = np.array_equal(ref, got)
    md = int(np.abs(ref - got).max())
    print(f"[check] torch-hard vs ref_int：逐位一致 = {same}，最大差 = {md}，"
          f"argmax 一致 = {np.array_equal(ref.argmax(-1), got.argmax(-1))}")
    return same, md


# ------------------------------------------------------------------ 入口
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["float", "qat"], default="float")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--recal", type=int, default=250)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--out", type=str, default=str(OUT))
    ap.add_argument("--temp-auto", type=int, default=1)
    ap.add_argument("--gen", type=int, default=120)
    ap.add_argument("--simple", action="store_true",
                    help="诊断：关掉 SH/表（不可上板，只用来定位瓶颈）")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--check-ref", action="store_true")
    a = ap.parse_args()
    if a.eval:
        evaluate(a)
    elif a.check_ref:
        check_ref(a)
    else:
        train(a)
