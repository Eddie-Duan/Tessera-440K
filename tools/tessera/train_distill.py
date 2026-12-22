# -*- coding: utf-8 -*-
"""阶段 2+3：教师模型训练 + 蒸馏学生（Tessera-440K 部署结构不变）。

* 学生 = `train.TessNet(hard=True)`，即**部署口径**：int4/int8 直通梯度量化、
  Pow2-RMSNorm `k=(bitlen(Σx²)-7)>>1`、per-channel 表（`quantize.calibrate`），
  与 `train.py` 的数值语义完全一致（train.py 本身不改）。
* 教师 = 同词表（512，EOS=0x02）更宽的 fp32 模型（默认 d=384,L=6,H=12,F=1024），
  只用于产生软目标。
* 损失 = `alpha*CE(hard) + (1-alpha)*T²*KL(p_teacher/T ‖ p_student/T)`；
  两边的 logits 都先"逐 token 减均值 + 除以各自固定的 std"（与 train.py 的
  `_normed_ce` 同一口径：不改变 argmax / 余弦，只把梯度拉到正常量级）。

用法
----
  python train_distill.py teacher --steps 20000            # -> teacher.npz
  python train_distill.py sweep                             # 2~4 组超参小实验
  python train_distill.py distill --steps 30000 --T 2 --alpha 0.3
                                                            # -> trained_distill.npz
  python train_distill.py eval --ckpt trained_distill.npz   # 部署口径实测 + ROMEO:
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
# 工作树里的 tools/tessera 在 12/10 20:41 的恢复中被换成了旧版本（quantize.RMS_TARGET=32，
# 而 v3 是 64；train.py 也少了 device/ES 等）。设 TESSERA_TOOLS 指向 v3 版工具目录，
# 就用 v3 的 ref_int/quantize/train 语义（与 40.34% 权重、mem/、rtl/params.svh 对齐）。
_TOOLS = os.environ.get("TESSERA_TOOLS", "")
sys.path.insert(0, str(HERE))
if _TOOLS:
    sys.path.insert(0, _TOOLS)
import quantize as Q          # noqa: E402
import ref_int as R           # noqa: E402
import train as T             # noqa: E402  只复用 TessNet/数据/口径，不修改它

if _TOOLS:
    assert Path(Q.__file__).resolve().parent == Path(_TOOLS).resolve(), (
        f"TESSERA_TOOLS={_TOOLS} 但 quantize 来自 {Q.__file__}")

DATA = HERE / "data" / "corpus_en.txt"
DATA_TINY = HERE / "data" / "tinyshakespeare.txt"
TEACHER = HERE / "teacher.npz"
OUT = HERE / "trained_distill.npz"
BASE = HERE / "trained_from_mem.npz"     # 历史最好（从 mem/ 反量化重建，只读）
if not BASE.exists():
    BASE = HERE / "trained.npz"
META = HERE / "distill_meta.json"
V = R.V
N_VAL = 100_000
EOS = 0x02


def log(msg: str) -> None:
    print(msg, flush=True)


def pick_device(s: str) -> torch.device:
    if s == "auto":
        s = "cuda" if torch.cuda.is_available() else "cpu"
    d = torch.device(s)
    if d.type == "cuda":
        log(f"[dev] cuda:0 {torch.cuda.get_device_name(0)} (torch {torch.__version__}, "
            f"TF32={'on' if torch.backends.cuda.matmul.allow_tf32 else 'off'})")
    else:
        log(f"[dev] cpu (torch {torch.__version__})")
    return d


# ------------------------------------------------------------------ 数据
def load_tokens(path=DATA) -> np.ndarray:
    p = Path(path)
    raw = np.fromfile(p, dtype=np.uint8)
    assert raw.size > 100_000, f"语料太小或不存在：{p}（{raw.size} B）"
    n_eos = int((raw == EOS).sum())
    if n_eos == 0:
        # 文件里没有 EOS：按 train.py(load_tokens) 的规则现插（\n\n 切文档 + 每篇末尾 0x02）
        tok = T.load_tokens(str(p))
        log(f"[data] {p.name} {raw.size:,} B 文件内无 EOS → 按 \\n\\n 切文档插入 "
            f"{int((tok == EOS).sum()):,} 个 EOS，共 {tok.size:,} B")
    else:
        tok = raw
    log(f"[data] {p.relative_to(HERE) if p.is_relative_to(HERE) else p.name} "
        f"{tok.size:,} B  EOS(0x02)={int((tok == EOS).sum()):,} 个文档  "
        f"非 ASCII={int((tok > 127).sum())}  alphabet={len(np.unique(tok))}")
    return tok


def batches(tok, seq, batch, steps, seed):
    return T.make_batches(tok, seq, batch, steps, seed)


def val_batches(tok, seq, batch=32, n=24, seed=1234):
    va = tok[-N_VAL:]
    return va, list(batches(va, seq, batch, n, seed))


# --------------------------------------------------------------- 教师模型
class Teacher(torch.nn.Module):
    """fp32 宽模型：同词表、同 next-byte 目标，pre-norm RMSNorm + RoPE + SwiGLU + tied emb"""

    def __init__(self, d=384, layers=6, heads=12, ffn=1024, vocab=V, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        assert d % heads == 0 and (d // heads) % 2 == 0
        self.d, self.layers, self.heads, self.hd = d, layers, heads, d // heads
        self.emb = torch.nn.Parameter(torch.randn(vocab, d, generator=g) * 0.02)
        self.w = torch.nn.ParameterDict()
        for i in range(layers):
            for n, shp in (("wq", (d, d)), ("wk", (d, d)), ("wv", (d, d)), ("wo", (d, d)),
                           ("gate", (ffn, d)), ("up", (ffn, d)), ("down", (d, ffn))):
                self.w[f"L{i}_{n}"] = torch.nn.Parameter(
                    torch.randn(*shp, generator=g) * (d ** -0.5))
            for n in ("g1", "g2"):
                self.w[f"L{i}_{n}"] = torch.nn.Parameter(torch.ones(d))
        self.register_buffer("cosq", self._rope(8192)[0], persistent=False)
        self.register_buffer("sinq", self._rope(8192)[1], persistent=False)

    def _rope(self, n):
        inv = 1.0 / (10000 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        t = torch.arange(n, dtype=torch.float32)
        f = torch.outer(t, inv)                       # (n, hd/2)
        return f.cos(), f.sin()

    def _rms(self, x, g):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g

    def forward(self, idx):
        B, L = idx.shape
        x = self.emb[idx]
        cos = self.cosq[:L].view(1, L, 1, self.hd // 2)
        sin = self.sinq[:L].view(1, L, 1, self.hd // 2)
        for i in range(self.layers):
            p = f"L{i}"
            h = self._rms(x, self.w[f"{p}_g1"])
            q = F.linear(h, self.w[f"{p}_wq"]).view(B, L, self.heads, self.hd)
            k = F.linear(h, self.w[f"{p}_wk"]).view(B, L, self.heads, self.hd)
            v = F.linear(h, self.w[f"{p}_wv"]).view(B, L, self.heads, self.hd)
            a, b = q[..., 0::2], q[..., 1::2]
            q = torch.empty_like(q)
            q[..., 0::2] = a * cos - b * sin
            q[..., 1::2] = a * sin + b * cos
            a, b = k[..., 0::2], k[..., 1::2]
            k = torch.empty_like(k)
            k[..., 0::2] = a * cos - b * sin
            k[..., 1::2] = a * sin + b * cos
            qt, kt, vt = (t.transpose(1, 2) for t in (q, k, v))
            o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
            x = x + F.linear(o.transpose(1, 2).reshape(B, L, self.d), self.w[f"{p}_wo"])
            h = self._rms(x, self.w[f"{p}_g2"])
            gh = F.linear(h, self.w[f"{p}_gate"])
            uh = F.linear(h, self.w[f"{p}_up"])
            x = x + F.linear(F.silu(gh) * uh, self.w[f"{p}_down"])
        xn = self._rms(x, self.w[f"L{self.layers - 1}_g2"])
        return xn @ self.emb.t()


def teacher_eval(net, vb, device) -> tuple[float, float]:
    net.eval()
    tot = acc = n = 0
    with torch.no_grad():
        for x, y in vb:
            x, y = x.to(device), y.to(device)
            lg = net(x)
            tot += float(F.cross_entropy(lg.reshape(-1, V), y.reshape(-1))) * y.numel()
            acc += int((lg.argmax(-1) == y).sum())
            n += y.numel()
    net.train()
    return tot / n, acc / n


def save_teacher(net, path):
    out = {"emb": net.emb.detach().float().cpu().numpy()}
    for k, v in net.w.items():
        out[k.replace("_", ".", 1) if k[:1] == "L" else k] = v.detach().float().cpu().numpy()
    out["cfg"] = np.array(json.dumps({"d": net.d, "layers": net.layers,
                                      "heads": net.heads}))
    np.savez(path, **out)


def load_teacher(path, device):
    sd = np.load(path)
    cfg = json.loads(str(sd["cfg"])) if "cfg" in sd.files else None
    if cfg is None:                                   # 兜底：从形状反推
        d = int(sd["emb"].shape[1])
        layers = sum(1 for k in sd.files if k.endswith(".wq"))
        heads = 12 if d == 384 else (8 if d == 256 else 8)
        cfg = {"d": d, "layers": layers, "heads": heads}
    ffn = int(sd["L0.gate"].shape[0])
    net = Teacher(d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"], ffn=ffn, seed=0)
    with torch.no_grad():
        net.emb.copy_(torch.tensor(sd["emb"]))
        for i in range(cfg["layers"]):
            for n in ("wq", "wk", "wv", "wo", "gate", "up", "down", "g1", "g2"):
                net.w[f"L{i}_{n}"].copy_(torch.tensor(sd[f"L{i}.{n}"]))
    return net.to(device).eval()


# --------------------------------------------------------------- 学生量化口径
def int_weights_cpu(net) -> dict:
    """与 train.TessNet.int_weights 同义，但显式 .cpu()（GPU 上 .numpy() 会报错）"""
    out = {}
    with torch.no_grad():
        for name, _o, _r, _c in R.LAYOUT:
            t = net.int_emb() if name == "emb" else net.int_tensor(name)
            out[name] = t.round().to(torch.int64).cpu().numpy()
    return out


def recalibrate(net) -> dict:
    """重标定 SH 与 per-channel 表（quantize.calibrate，与 train.py 同一实现）"""
    sh, maxabs, passes, extra, tables = Q.calibrate(int_weights_cpu(net), R.default_luts())
    net.set_calib(sh, tables)
    dev = net.emb.device                 # set_calib 里是 CPU 张量，GPU 前向要搬过去
    net.mul = {k: v.to(dev) for k, v in net.mul.items()}
    net.shq = {k: v.to(dev) for k, v in net.shq.items()}
    return {"sh": {k: int(v) for k, v in sh.items()}, "extra": int(extra),
            "passes": int(passes),
            "maxabs": {k: int(v) for k, v in maxabs.items()}}


def new_student(args, device):
    net = T.TessNet(hard=True, seed=args.seed).to(device)
    info = recalibrate(net)
    log(f"[calib] SH_ADD extra={info['extra']}，SH: "
        + " ".join(f"{k}={v}" for k, v in info["sh"].items()))
    return net, info


def student_z(lg):
    """逐 token 减均值（不改变 argmax/余弦），返回去均值后的 logits 与固定 scale"""
    z = lg - lg.mean(-1, keepdim=True)
    return z


def measure_scale(net, x) -> float:
    with torch.no_grad():
        z = student_z(net(x))
        s = float(z.detach().std(-1).mean())
    return max(s, 1.0)


def kd_loss(lg_s, lg_t, scale_s, scale_t, Tk):
    """T² * KL(softmax(z_t/T) ‖ softmax(z_s/T))，两边先除以各自固定 scale"""
    zs = student_z(lg_s) / scale_s
    zt = student_z(lg_t) / scale_t
    logp_s = F.log_softmax(zs / Tk, dim=-1)
    p_t = F.softmax(zt / Tk, dim=-1)
    kl = F.kl_div(logp_s.reshape(-1, V), p_t.reshape(-1, V), reduction="batchmean")
    return kl * (Tk * Tk)


def save_student(net, path) -> None:
    out = {"emb": net.emb.detach().float().cpu().numpy()}
    for name, _o, _r, _c in R.LAYOUT:
        if name == "emb":
            continue
        out[name] = net.W(name).detach().float().cpu().numpy()
    np.savez(path, **out)


def save_student_sd(sd, path) -> None:
    """把 state_dict 形态的权重（含 "emb"/"w.*"）按 save_student 的 ckpt 格式落盘。

    12/22 B 组：用于 EMA / SWA / last-step 权重快照（权重来自训练中的 state_dict，不必重建
    net）；输出键与 save_student 完全一致（"emb" + R.LAYOUT 名字）。
    """
    out = {"emb": sd["emb"].detach().float().cpu().numpy()}
    for name, _o, _r, _c in R.LAYOUT:
        if name == "emb":
            continue
        out[name] = sd["w." + name.replace(".", "_")].detach().float().cpu().numpy()
    np.savez(path, **out)


def _sha256_file(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_student(path, device, hard=True):
    net = T.TessNet(hard=hard, seed=0)
    sd = np.load(path)
    with torch.no_grad():
        net.emb.copy_(torch.tensor(sd["emb"]))
        for name, _o, _r, _c in R.LAYOUT:
            if name == "emb":
                continue
            net.W(name).copy_(torch.tensor(sd[name]))
    net = net.to(device)
    recalibrate(net)                     # hard=False 也要 SH/表（lin/norm 走同一份标定）
    return net.eval()


# ------------------------------------------------------------------ 教师训练
def run_teacher(args):
    torch.manual_seed(args.seed)
    dev = pick_device(args.device)
    tok = load_tokens(args.data)
    tr, va = tok[:-N_VAL], tok[-N_VAL:]
    va_b = list(batches(va, 64, 32, 24, 1234))
    net = Teacher(d=args.d, layers=args.layers, heads=args.heads, ffn=args.ffn,
                  seed=args.seed).to(dev)
    nparam = sum(p.numel() for p in net.parameters())
    log(f"[teacher] d={args.d} L={args.layers} H={args.heads} F={args.ffn} "
        f"词表={V} 参数={nparam:,}（学生 {R.TOTAL_PARAMS:,} 的 {nparam / R.TOTAL_PARAMS:.1f}×）")
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.01)
    steps, t0 = args.steps, time.perf_counter()

    def sched(step):
        w = min(1.0, (step + 1) / max(args.warmup, 1))
        c = 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
        return w * (0.1 + 0.9 * c)

    best, best_sd = 1e9, None
    run, run_n = 0.0, 0
    for step, (x, y) in enumerate(batches(tr, args.seq, args.batch, steps, args.seed)):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = args.lr * sched(step)
        lg = net(x)
        loss = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        run += float(loss.detach())
        run_n += 1
        if (step + 1) % 100 == 0:
            dt = time.perf_counter() - t0
            log(f"  step {step + 1:5d}  loss {run / run_n:.4f}  "
                f"lr {opt.param_groups[0]['lr']:.1e}  {dt:6.1f}s "
                f"({(step + 1) / dt:.1f} it/s)")
            run, run_n = 0.0, 0
        if (step + 1) % args.val_every == 0 or step + 1 == steps:
            vl, va_acc = teacher_eval(net, va_b, dev)
            tag = ""
            if vl < best:
                best, best_sd = vl, {k: v.detach().clone() for k, v in net.state_dict().items()}
                tag = "  <- best（记住）"
            log(f"  [val @ {step + 1}] loss {vl:.4f}  acc {va_acc * 100:.2f}%  "
                f"最好 {best:.4f}{tag}")
            if args.target_acc and va_acc >= args.target_acc and (step + 1) >= args.min_steps:
                log(f"  [early] 达到目标 val acc {va_acc * 100:.2f}% ≥ "
                    f"{args.target_acc * 100:.0f}%，停在 step {step + 1}")
                steps = step + 1
                break
    if best_sd is not None:
        net.load_state_dict(best_sd)
    vl, va_acc = teacher_eval(net, va_b, dev)
    # 同一权重再按 seq=128 验一次（教师训练用的上下文更长）
    va_b128 = list(batches(va, min(args.seq, 128), 16, 12, 1234))
    vl128, acc128 = teacher_eval(net, va_b128, dev)
    dt = time.perf_counter() - t0
    save_teacher(net, args.out)
    meta = {"role": "teacher", "out": str(args.out), "params": int(nparam),
            "cfg": {"d": args.d, "layers": args.layers, "heads": args.heads,
                    "ffn": args.ffn, "vocab": V, "seq": args.seq,
                    "batch": args.batch, "lr": args.lr, "warmup": args.warmup},
            "data": str(args.data), "data_bytes": int(tok.size),
            "steps": steps, "seconds": round(dt, 1),
            "val_loss_seq64": round(vl, 4), "val_acc_seq64": round(va_acc, 4),
            "val_loss_seq128": round(vl128, 4), "val_acc_seq128": round(acc128, 4)}
    log(f"[teacher] 最终（best 权重）seq64: loss {vl:.4f} acc {va_acc * 100:.2f}%  |  "
        f"{steps} 步 / {dt:.0f}s / {nparam:,} 参数")
    log(f"[save] {args.out}")
    return meta


# ------------------------------------------------------------------ 蒸馏
def run_distill(args, teacher=None, quiet=False):
    torch.manual_seed(args.seed)
    dev = pick_device(args.device)
    tok = load_tokens(args.data)
    tr, va = tok[:-N_VAL], tok[-N_VAL:]
    va_b = list(batches(va, args.seq, 32, 24, 1234))
    hard = args.phase == "qat"
    net = T.TessNet(hard=hard, seed=args.seed).to(dev)
    # 12/22 B 组训练侧便宜实验：全部 getattr 取默认 → 老 Namespace / 默认 CLI 行为逐位不变
    wd = float(getattr(args, "wd", 0.0) or 0.0)
    drop_p = float(getattr(args, "dropout", 0.0) or 0.0)
    res_drop_p = float(getattr(args, "res_dropout", 0.0) or 0.0)
    lr_sched = getattr(args, "lr_sched", "cosine") or "cosine"
    cosine_frac = float(getattr(args, "cosine_frac", 1.0) or 1.0)
    ema_list = [float(x) for x in str(getattr(args, "ema", "") or "").split(",") if x.strip()]
    swa_list = [int(x) for x in str(getattr(args, "swa_last", "") or "").split(",") if x.strip()]
    save_last = int(getattr(args, "save_last", 0) or 0)
    net.drop_p = drop_p
    net.res_drop_p = res_drop_p
    if drop_p > 0.0 or res_drop_p > 0.0:
        log(f"[train] dropout emb={drop_p} res={res_drop_p}（仅训练前向）")
    if wd > 0.0:
        log(f"[train] weight_decay={wd}（仅非 emb/非 γ 矩阵；emb 与 γ 的 wd=0）")
    if lr_sched != "cosine":
        log(f"[train] lr_sched={lr_sched} cosine_frac={cosine_frac}（默认 cosine 为原行为）")
    if ema_list or swa_list:
        log(f"[train] avg weights: ema={ema_list} swa_last={swa_list}")
    if args.init:
        sd = np.load(args.init)
        with torch.no_grad():
            net.emb.copy_(torch.tensor(sd["emb"]))
            for name, _o, _r, _c in R.LAYOUT:
                if name == "emb":
                    continue
                net.W(name).copy_(torch.tensor(sd[name]))
        log(f"[init] 从 {Path(args.init).name} 载入")
    calib = recalibrate(net)
    log(f"[calib] phase={args.phase} SH_ADD extra={calib['extra']}")

    x0 = va_b[0][0].to(dev)
    lscale = measure_scale(net, x0)
    log(f"[loss] 学生 logits 逐 token std={lscale:.1f}（固定温度口径，CE 起始 ≈ "
        f"{math.log(V):.2f}）")

    tnet, tscale = None, 1.0
    if args.alpha < 1.0:
        tnet = load_teacher(args.teacher, dev) if teacher is None else teacher
        with torch.no_grad():
            zt = student_z(tnet(x0))
            tscale = max(float(zt.detach().std(-1).mean()), 1e-6)
        log(f"[teacher] logits 逐 token std={tscale:.3f}；"
            f"T={args.T} alpha={args.alpha}")

    if wd > 0.0:
        # 12/22 B 组：decoupled weight decay，只作用于非 emb / 非 γ 的权重矩阵
        decay, nodecay = [], []
        for n_, p_ in net.named_parameters():
            if n_ == "emb" or R.is_gamma(n_):
                nodecay.append(p_)
            else:
                decay.append(p_)
        opt = torch.optim.AdamW([
            {"params": decay, "weight_decay": wd},
            {"params": nodecay, "weight_decay": 0.0},
        ], lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
        log(f"[train] wd 分组: decay={len(decay)} 张量({sum(p.numel() for p in decay):,} 参) "
            f"nodecay={len(nodecay)} 张量({sum(p.numel() for p in nodecay):,} 参)")
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.95),
                                weight_decay=0.0)
    steps, t0 = args.steps, time.perf_counter()

    def sched(step):
        w = min(1.0, (step + 1) / max(args.warmup, 1))
        if lr_sched == "const_then_cosine":
            # 12/22 B 组：前 (1-cosine_frac) 平台段保持 lr，再余弦衰减到 0.1×lr
            s0 = steps * (1.0 - cosine_frac)
            if step <= s0:
                c = 1.0
            else:
                c = 0.5 * (1 + math.cos(math.pi * min(1.0, (step - s0) / max(steps - s0, 1e-9))))
            return w * (0.1 + 0.9 * c)
        if lr_sched == "constant":
            return w
        c = 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
        return w * (0.1 + 0.9 * c)

    # 12/22 B 组：EMA / SWA 影子权重（空列表时不分配、循环内零开销）
    ema_shadow = {}
    swa_sums, swa_starts = {}, {}
    for d in ema_list:
        if not (0.0 < d < 1.0):
            raise SystemExit(f"bad --ema decay {d}")
        ema_shadow[d] = {k: v.detach().clone() for k, v in net.state_dict().items()}
    swa_lens = [n for n in swa_list if 0 < n <= steps]
    for n in swa_lens:
        swa_starts[n] = steps - n          # 第一个被平均的 step（0-based，含）
        swa_sums[n] = [{k: torch.zeros_like(v) for k, v in net.state_dict().items()}, 0]

    best, best_w, run, run_n = 1e9, None, 0.0, 0
    for step, (x, y) in enumerate(batches(tr, args.seq, args.batch, steps, args.seed)):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = args.lr * sched(step)
        lg = net(x)
        ce = T._normed_ce(lg, y, lscale)
        if tnet is None:
            loss = ce
        else:
            with torch.no_grad():
                lgt = tnet(x)
            loss = args.alpha * ce + (1.0 - args.alpha) * kd_loss(
                lg, lgt, lscale, tscale, args.T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.sanitize:
            # hard(QAT) 口径的反向会经 "floor + frexp" 路径产生 inf/NaN 梯度，
            # 这里把非有限梯度清零再裁剪，保证部署语义下的 step 不发散。
            nbad = 0
            for p in net.parameters():
                if p.grad is not None:
                    nbad += int((~torch.isfinite(p.grad)).sum())
                    torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
            if nbad and not quiet and (step + 1) % 100 == 0:
                log(f"  [grad] 清零非有限梯度 {nbad} 个 @ step {step + 1}")
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if ema_shadow or swa_sums:
            # 12/22 B 组：在 step 之后取权重（EMA 含当前步；SWA 累加最后 n 步）
            cur_sd = net.state_dict()
            for d, sh in ema_shadow.items():
                for k in sh:
                    sh[k].mul_(d).add_(cur_sd[k].detach(), alpha=1.0 - d)
            if swa_sums and step >= min(swa_starts.values()):
                for n, st in swa_starts.items():
                    if step >= st:
                        acc, _cnt = swa_sums[n]
                        for k in acc:
                            acc[k].add_(cur_sd[k].detach())
                        swa_sums[n][1] += 1
        run += float(loss.detach())
        run_n += 1
        if not quiet and (step + 1) % 100 == 0:
            dt = time.perf_counter() - t0
            log(f"  step {step + 1:5d}  loss {run / run_n:.4f}  "
                f"lr {opt.param_groups[0]['lr']:.1e}  {dt:6.1f}s "
                f"({(step + 1) / dt:.1f} it/s)")
            run, run_n = 0.0, 0
        if args.recal and (step + 1) % args.recal == 0:
            info = recalibrate(net)
            if not quiet:
                log(f"  [recal @ {step + 1}] SH_ADD extra={info['extra']}")
        if args.val_every and ((step + 1) % args.val_every == 0 or step + 1 == steps):
            vl, vacc = T.val_eval(net, va, args.seq, va_b[:8], dev, lscale)
            tag = ""
            if vl < best:
                best = vl
                best_w = {k: v.detach().clone() for k, v in net.state_dict().items()}
                tag = "  <- best（记住）"
                if not quiet and args.out:
                    # 新 best 立刻落盘：长跑可在收敛后提前停（kill）而不丢 best
                    save_student(net, args.out)
            if not quiet:
                log(f"  [val @ {step + 1}] loss {vl:.4f} acc {vacc * 100:.2f}%  "
                    f"最好 {best:.4f}{tag}")
    dt = time.perf_counter() - t0
    # 12/22 B 组：在恢复 best 权重之前落盘 EMA / SWA / last-step 权重快照
    # （取的是训练最后一步时的权重路径；输出 ckpt 格式与 save_student 一致）
    avg_ckpts = []
    if (ema_shadow or swa_sums or save_last) and not quiet and args.out:
        base = Path(args.out)

        def _snap_from(avg_sd):
            cur = net.state_dict()
            return {k: (avg_sd[k].clone() if k in avg_sd else v.detach().clone())
                    for k, v in cur.items()}

        for d, sh in ema_shadow.items():
            tag = ("%g" % d).replace("0.", "")
            p = base.with_name(f"{base.stem}_{tag}{base.suffix}")
            save_student_sd(_snap_from(sh), p)
            avg_ckpts.append({"kind": "ema", "param": d, "path": str(p),
                              "sha256": _sha256_file(p)})
            log(f"[avg] EMA decay={d} -> {p.name}")
        for n in swa_lens:
            acc, cnt = swa_sums[n]
            if cnt != n:
                log(f"[avg] SWA last={n} 实际只累计 {cnt} 步，跳过")
                continue
            sd = {k: v / float(cnt) for k, v in acc.items()}
            p = base.with_name(f"{base.stem}_swa{n}{base.suffix}")
            save_student_sd(_snap_from(sd), p)
            avg_ckpts.append({"kind": "swa", "param": n, "path": str(p),
                              "sha256": _sha256_file(p)})
            log(f"[avg] SWA last={n} -> {p.name}")
        if save_last:
            p = base.with_name(f"{base.stem}_last{base.suffix}")
            save_student_sd(_snap_from({}), p)
            avg_ckpts.append({"kind": "last", "param": 0, "path": str(p),
                              "sha256": _sha256_file(p)})
            log(f"[avg] last-step weights -> {p.name}")
    if best_w is not None:
        net.load_state_dict(best_w)
        # 12/15 修：state_dict 不含 SH/per-row 表（set_calib 设的是普通属性），恢复 best 权重后
        # 旧表来自最后一步的权重 → 结尾 val 会虚低（30k 探针实测 40.51 vs 重标定 44.1）。必须重标定。
        recalibrate(net)
    vl, vacc = T.val_eval(net, va, args.seq, va_b, dev, lscale)
    vl1, vacc1 = T.val_eval(net, va, args.seq, va_b, dev, 1.0)
    log(f"[distill] best val loss {vl:.4f}  acc {vacc * 100:.2f}%  "
        f"（T=1 裸 logits acc {vacc1 * 100:.2f}%）  {steps} 步 / {dt:.0f}s")
    meta = {"role": "student_distill", "out": str(args.out), "data": str(args.data),
            "data_bytes": int(tok.size), "steps": steps, "seconds": round(dt, 1),
            "seq": args.seq, "batch": args.batch, "lr": args.lr,
            "warmup": args.warmup, "recal": args.recal,
            "T": args.T, "alpha": args.alpha, "teacher": str(args.teacher),
            "lscale": round(lscale, 1), "tscale": round(tscale, 6),
            "val_loss": round(vl, 4), "val_acc": round(vacc, 4),
            "val_acc_t1": round(vacc1, 4), "calib": calib}
    # 12/22 B 组：只有非默认实验配置才往 meta 追加字段（默认 meta 逐键不变）
    if wd > 0.0:
        meta["wd"] = wd
    if drop_p > 0.0:
        meta["dropout"] = drop_p
    if res_drop_p > 0.0:
        meta["res_dropout"] = res_drop_p
    if lr_sched != "cosine":
        meta["lr_sched"] = lr_sched
        meta["cosine_frac"] = cosine_frac
    if ema_list:
        meta["ema"] = ema_list
    if swa_list:
        meta["swa_last"] = swa_list
    if avg_ckpts:
        meta["avg_ckpts"] = avg_ckpts
    if not quiet:
        save_student(net, args.out)
        log(f"[save] {args.out}")
    return meta, net


# ------------------------------------------------------------------ 评估
def run_eval(args):
    dev = pick_device(args.device)
    tok = load_tokens(args.data)
    va = tok[-N_VAL:]
    rows = []
    for tag, path, hard in (("新权重(部署口径 hard)", args.ckpt, True),
                            ("新权重(fp32 同权重)", args.ckpt, False),
                            ("基线 trained.npz(部署 hard)", str(BASE), True),
                            ("基线 trained.npz(fp32 同权重)", str(BASE), False)):
        if not Path(path).exists():
            log(f"[skip] {path} 不存在")
            continue
        net = load_student(path, dev, hard=hard)
        vb = list(batches(va, args.seq, 32, 24, 1234))
        with torch.no_grad():
            z = student_z(net(vb[0][0].to(dev)))
            sc = max(float(z.detach().std(-1).mean()), 1.0)
        vl, vacc = T.val_eval(net, va, args.seq, vb, dev, sc)
        log(f"[eval] {tag:32s} loss {vl:.4f}  acc {vacc * 100:.2f}%")
        rows.append({"tag": tag, "path": path, "loss": round(vl, 4),
                     "acc": round(vacc, 4)})
    # 贪心 16 token（对比基线 "\nI the shall sel"）
    for tag, path in (("distill", args.ckpt), ("baseline", str(BASE))):
        if not Path(path).exists():
            continue
        net = load_student(path, dev, hard=True)
        g = T.generate(net, b"ROMEO:", n=args.gen, ctx=64)
        log(f"[gen] {tag:9s} ROMEO: -> {g[6:].decode('utf-8', 'replace')!r}  "
            f"(全串 {g.decode('utf-8', 'replace')!r})")
        rows.append({"tag": f"gen_{tag}", "text": g.decode("utf-8", "replace")})
    return rows


# ------------------------------------------------------------------ 入口
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["teacher", "distill", "sweep", "eval"])
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--recal", type=int, default=250)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--init", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--gen", type=int, default=16)
    ap.add_argument("--ckpt", default=str(OUT))
    # 教师结构
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--teacher", default=str(TEACHER))
    ap.add_argument("--target-acc", type=float, default=0.0)
    ap.add_argument("--min-steps", type=int, default=4000)
    # 蒸馏
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--phase", choices=["float", "qat"], default="float",
                    help="float = train.py 的阶段 A（不取整，只 ±127 饱和）；"
                         "qat = 部署口径（所有激活边界取整，需要 --sanitize）")
    ap.add_argument("--sanitize", type=int, default=1,
                    help="1 = 反向把非有限梯度清零（QAT 必需，float 无害）")
    # 12/22 B 组训练侧便宜实验（默认值均 = 原行为）
    ap.add_argument("--wd", type=float, default=0.0,
                    help="decoupled weight decay，仅作用非 emb/非 γ 矩阵（默认 0）")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="embedding dropout p（默认 0）")
    ap.add_argument("--res-dropout", type=float, default=0.0,
                    help="residual dropout p，作用在 wo/down 输出（默认 0）")
    ap.add_argument("--lr-sched", choices=["cosine", "const_then_cosine", "constant"],
                    default="cosine", help="cosine=原行为；const_then_cosine=前段平台后段余弦")
    ap.add_argument("--cosine-frac", type=float, default=1.0,
                    help="const_then_cosine 的余弦段占全程比例（0.5 = 后半程衰减）")
    ap.add_argument("--ema", default="", help="逗号分隔 EMA decay 列表，如 0.997,0.999")
    ap.add_argument("--swa-last", default="", help="逗号分隔 SWA 平均步数列表，如 1500,3000")
    ap.add_argument("--save-last", type=int, default=0,
                    help="1 = 另存最后一步权重 <out stem>_last.npz")
    a = ap.parse_args()

    if a.cmd == "teacher":
        a.steps = a.steps or 20000
        meta = run_teacher(a)
        (HERE / "teacher.meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        log(json.dumps(meta, ensure_ascii=False))
    elif a.cmd == "distill":
        a.steps = a.steps or 30000
        a.out = a.out or str(OUT)
        meta, _ = run_distill(a)
        META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        log(json.dumps(meta, ensure_ascii=False))
    elif a.cmd == "sweep":
        a.steps = a.steps or 3000
        teacher = load_teacher(a.teacher, pick_device(a.device))
        configs = [(0.3, 2.0), (0.5, 2.0), (1.0, 2.0)]
        rows = []
        for alpha, Tk in configs:
            a.alpha, a.T = alpha, Tk
            a.out = str(Path(a.out or OUT).with_name(f"sweep_a{alpha}_T{Tk}.npz"))
            t0 = time.perf_counter()
            meta, _ = run_distill(a, teacher=teacher, quiet=True)
            rows.append({"alpha": alpha, "T": Tk, "steps": a.steps,
                         "val_loss": meta["val_loss"], "val_acc": meta["val_acc"],
                         "val_acc_t1": meta["val_acc_t1"],
                         "seconds": round(time.perf_counter() - t0, 1)})
            log(f"[sweep] alpha={alpha} T={Tk} steps={a.steps} -> "
                f"val acc {meta['val_acc'] * 100:.2f}%（T=1 {meta['val_acc_t1'] * 100:.2f}%）"
                f"  {rows[-1]['seconds']}s")
        log(json.dumps({"sweep": rows}, ensure_ascii=False, indent=1))
    else:
        rows = run_eval(a)
        log(json.dumps({"eval": rows}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
