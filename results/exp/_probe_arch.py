"""C 组：fp32 代理小架构消融（QK-norm / logit soft-cap / 残差缩放）。

口径与 `_probe_capacity.py train` 的 L4F104 control（probe_shapes2.json）完全一致：
L=4, d=128, H=8, HD=16, KVH=2, FFN=104, V=512；teacher_bpe.npz KD (T=1.0, alpha=0.5)；
AdamW lr=3e-4 betas=(0.9,0.95) wd=0；warmup 500 + cosine(0.1..1)；batch 32, seq 128；
seed 20261210；15k 步；按 val loss 取 best；eval old_100k / new_1m 用 eval_bpe 的
"own sigma" 口径（bpb = CE_cal/(ln2*bytes_per_token)，bootstrap 95% CI 按窗口重采样）。

变体（只改 fp32 模型 forward，monkeypatch / 子类；不碰 RTL/tools）：
  control    : 原样 ProbeTess（复跑基线，同时保存逐窗口 wce/wacc 供 paired bootstrap）
  qknorm     : OLMo2 式、无参数 per-head RMSNorm，**RoPE 之后**对 q、k 各 head（HD=16）做
               x / sqrt(mean(x^2)+1e-6)；不引入 learnable γ（0 新参数，RTL 无需新 ROM）。
  softcap30  : Gemma2 式 raw logits -> 30*tanh(logits/30)（在返回前、centering 之前）
  softcap10  : 同上 cap=10（看趋势）
  resscale   : 每层两个可学习标量 α_attn、α_ffn（init 1.0），
               x = x + α_attn*o；x = x + α_ffn*ffn（+8 参数）

输出（默认在 results/exp/）：
  arch_<variant>.log / .json / .npz(ckpt) / _windows.npz
  arch_smoke_<variant>.* （--smoke：300 步、n_boot=200、不存 ckpt）

用法：
  python -X utf8 results/exp/_probe_arch.py --variant control --smoke
  python -X utf8 results/exp/_probe_arch.py --variant qknorm --smoke
  python -X utf8 results/exp/_probe_arch.py --all            # control,qknorm,softcap30,softcap10,resscale
  python -X utf8 results/exp/_probe_arch.py --variant qknorm --eval-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools" / "tessera"))
sys.path.insert(0, str(ROOT / "tools" / "tessera" / "bpe"))

import _probe_capacity as PC          # noqa: E402  (ProbeTess / data paths / constants)
import train_distill as TD            # noqa: E402
import train as T                     # noqa: E402
import eval_bpe as EB                 # noqa: E402
import eval_v2 as EV                  # noqa: E402
import bpe as B                       # noqa: E402

D, H, HD, KVH, QPG, V = PC.D, PC.H, PC.HD, PC.KVH, PC.QPG, PC.V
SEQ, BATCH = PC.SEQ, PC.BATCH
LAYERS, FFN = 4, 104
LN2 = math.log(2.0)
BOOT_SEED = 20261215                  # 与 eval_bpe.boot_mean / boot_ratio 默认一致
BASELINE_REF = HERE / "probe_shapes2.json"
REF_KEY = "L4F104"

_LOG = {"fp": None}


def log(msg: str) -> None:
    print(msg, flush=True)
    f = _LOG["fp"]
    if f is not None:
        f.write(msg + "\n")
        f.flush()


def _open_log(path: Path) -> None:
    if _LOG["fp"] is not None:
        _LOG["fp"].close()
    _LOG["fp"] = open(path, "w", encoding="utf-8")


# ============================================================ 变体模型
class QKNormTess(PC.ProbeTess):
    """OLMo2 式 QK-norm：RoPE 之后、按 head 对 q/k 做无参数 RMSNorm（eps=1e-6）。

    选择无 learnable γ：0 新参数、RTL 不需要为 q/k 新增 γ 表；且 per-head RMS 已把
    q·k 的尺度钉在 O(1)，γ 的逐通道增益可由相邻 Wq/Wk 行吸收，表达力冗余。
    """

    def _head_rms(self, x):
        b, t, _ = x.shape
        nheads = x.shape[-1] // HD
        xh = x.view(b, t, nheads, HD)
        return (xh * torch.rsqrt(xh.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(b, t, nheads * HD)

    def forward(self, idx):
        b, t = idx.shape
        emb = self._qw(self.emb)
        x = emb[idx]
        for i in range(self.layers):
            p = f"L{i}"
            W = self._qw
            h = self._rms(x, W(self.w[f"{p}_g1"]))
            q = self._head_rms(self._rope(F.linear(h, W(self.w[f"{p}_wq"])), H))
            k = self._head_rms(self._rope(F.linear(h, W(self.w[f"{p}_wk"])), KVH))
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


class SoftcapTess(PC.ProbeTess):
    """Gemma2 式 logit soft-cap：raw logits -> cap*tanh(logits/cap)（在 centering 之前）。"""

    cap = 30.0

    def __init__(self, *a, **kw):
        cap = kw.pop("cap", None)
        super().__init__(*a, **kw)
        if cap is not None:
            self.cap = float(cap)

    def forward(self, idx):
        raw = super().forward(idx)
        return self.cap * torch.tanh(raw / self.cap)


class Softcap30Tess(SoftcapTess):
    cap = 30.0


class Softcap10Tess(SoftcapTess):
    cap = 10.0


class ResScaleTess(PC.ProbeTess):
    """per-layer 可学习残差缩放：x += α_attn * o；x += α_ffn * ffn（α init=1.0，+8 参数）。"""

    def __init__(self, layers, ffn, seed=20261210, **kw):
        super().__init__(layers, ffn, seed=seed, **kw)
        for i in range(self.layers):
            self.w[f"L{i}_alpha_a"] = nn.Parameter(torch.ones(1))
            self.w[f"L{i}_alpha_f"] = nn.Parameter(torch.ones(1))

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
            x = x + self.w[f"{p}_alpha_a"] * o
            h2 = self._rms(x, W(self.w[f"{p}_g2"]))
            x = x + self.w[f"{p}_alpha_f"] * F.linear(
                F.silu(F.linear(h2, W(self.w[f"{p}_gate"]))) * F.linear(h2, W(self.w[f"{p}_up"])),
                W(self.w[f"{p}_down"]))
        xn = self._rms(x, W(self.w[f"L{self.layers - 1}_g2"]))
        return xn @ emb.t()


VARIANTS = {
    "control": PC.ProbeTess,
    "qknorm": QKNormTess,
    "softcap30": Softcap30Tess,
    "softcap10": Softcap10Tess,
    "resscale": ResScaleTess,
}
# --all 的顺序：control 必须最先（paired bootstrap 的配对基准）；softcap10 先于 softcap30，
# 因为 cap=30 预期近乎恒等、cap=10 的信息量更大（若时间不够先拿到更有用的结果）。
ORDER = ["control", "qknorm", "softcap10", "softcap30", "resscale"]

ARCH_DESC = {
    "control": "baseline ProbeTess (L=4,FFN=104; identical to _probe_capacity.py)",
    "qknorm": "OLMo2-style non-parametric per-head RMSNorm on q and k AFTER RoPE (eps=1e-6); 0 extra params",
    "softcap30": "Gemma2 logit soft-cap: raw_logits -> 30*tanh(raw/30), applied before centering",
    "softcap10": "Gemma2 logit soft-cap: raw_logits -> 10*tanh(raw/10), applied before centering",
    "resscale": "learnable per-layer residual gates alpha_attn, alpha_ffn (init 1.0); +8 params",
}

DEPLOY = {
    "control": {
        "verdict_basis": "对照（baseline 已部署）",
        "rtl_change": "无",
        "new_rom_lut": "无",
        "bram_wrom": "无变化",
        "export_chain": "无变化",
        "effort": "0",
    },
    "qknorm": {
        "verdict_basis": "见 eval 结果；只有 Δ 显著且过 int8 重训才值得动 RTL",
        "rtl_change": (
            "sched.sv：RoPE 之后、score 之前新增 per-head RMS 状态机（Q 8 head + KVK 2 head，每 head HD=16=2 word）。"
            "需 ss=Σx²（2 word）、rsqrt/归一化（复用 norm_rms 的 T≈c/√ss 思路，√16 而非 √128），"
            "再把归一化后的 q/k 重新量化回 int8（或扩成更宽定点）写回 amem；随后重标定 SCORE_SH/score 范围"
            "（q·k 尺度从任意变成 O(1)，softmax 的 d=clamp(m-s,0..31)/EXP_LUT 量程需重推）与 SH_AV。"
        ),
        "new_rom_lut": "无新权重 ROM（0 参数）；可能复用/新增一个 rsqrt 小表或常数（norm_rms 的 f_rms_T 同族）",
        "bram_wrom": "wrom 不变；amem 中 Q/KVK 布局不变（仍 int8 原地），但需额外中间态/可能多占少量寄存器",
        "export_chain": "需改 golden/ref_int/校准（Q/K 语义变了），重训 int8 并复跑 e2e；训练脚本需支持 QK-norm 导出",
        "effort": "中等偏大：约 150–250 行 RTL + 校准/golden/重训；无新参数",
    },
    "softcap30": {
        "verdict_basis": "见 eval 结果；代理 logit |x|max 远小于 30 时数学上近乎恒等，预期不值得",
        "rtl_change": (
            "sched.sv LM Head：S_M4B 得到 la 后对每个 logit 做 cap*tanh(la/cap)（Q15 定点，cap=30→约 983k int 单位）。"
            "对称 tanh 表 + 1 次乘法/移位；argmax、采样 PB[]、debug lg_data 全部改用 capped 值。"
            "若逐 logit 串行处理则 +512 拍/token（decode ≈63,685 拍/token，约 +0.8%）。"
        ),
        "new_rom_lut": "约 1–2 kbit 对称 tanh 表（如 128–256 项×16 bit，分布式 LUT/组合逻辑，可用分段线性压缩）",
        "bram_wrom": "不进 wrom、不增 BRAM",
        "export_chain": "golden/ref_int 需按 capped logit 重算；参考实现加一个 tanh 表；int8 权重可沿用（softcap 不改权重）",
        "effort": "小到中：约 80–150 行 RTL + LUT 生成 + golden/ref_int 更新",
    },
    "softcap10": {
        "verdict_basis": "与 softcap30 同一 RTL 价格（只改 cap 常量）",
        "rtl_change": "同 softcap30（cap=10→约 327,680 int 单位；|x|>~5 开始明显压缩，表量程可缩小）",
        "new_rom_lut": "同 softcap30（更小量程的 tanh 表）",
        "bram_wrom": "不进 wrom、不增 BRAM",
        "export_chain": "同 softcap30（golden/ref_int 更新）",
        "effort": "小到中：约 80–150 行 RTL",
    },
    "resscale": {
        "verdict_basis": "见 eval 结果",
        "rtl_change": (
            "sched.sv 两处残差加（attn: X += rs(o,SH_ADD)；FFN: X += rs(ffn,SH_ADD)）：每层乘一个常数 α 再累加，"
            "α 为 8 个标量常数（每层 2 个，init 1.0）；需在 128 维残差通路上加定点乘/移位或并入 sh_add 前级"
        ),
        "new_rom_lut": "8 个标量常数（可放配置寄存器/sched 内 LUT，非 wrom）",
        "bram_wrom": "wrom 不变、不增 BRAM",
        "export_chain": "golden/ref_int 需带上 α；训练导出需多写 8 个常数；int8 权重需重训/微调验证",
        "effort": "小：约 20–50 行 RTL + 8 常数导出",
    },
}


# ============================================================ 训练（与 _probe_capacity.cmd_train 同序）
def train_one(name: str, steps: int, seed: int, lr: float, dev: torch.device, smoke: bool):
    torch.manual_seed(seed)
    tr = np.load(PC.TOKDIR / "train_tokens.npy").astype(np.int64)
    va = np.load(PC.TOKDIR / "val_tokens.npy").astype(np.int64)
    va_b = list(TD.batches(va, SEQ, 32, 24, 1234))
    log(f"[data] BPE train={tr.size:,} tok  val={va.size:,} tok  V={V}")
    tnet = TD.load_teacher(str(PC.TEACHER), dev).eval()
    tnet.requires_grad_(False)
    x0 = va_b[0][0].to(dev)
    with torch.no_grad():
        tz0 = tnet(x0)
        tz0 = tz0 - tz0.mean(-1, keepdim=True)
        tscale = max(float(tz0.detach().std(-1).mean()), 1e-6)
    log(f"[teacher] logits 逐 token std={tscale:.3f}  T=1.0 alpha=0.5")

    t0 = time.perf_counter()
    cls = VARIANTS[name]
    net = cls(LAYERS, FFN, seed=seed, qweights=False).to(dev)
    npar = net.n_params()
    log(f"[config {name}] arch={ARCH_DESC[name]}")
    log(f"[config {name}] L={LAYERS} FFN={FFN} params={npar:,}  steps={steps}  lr={lr}  seed={seed}")
    if name == "resscale":
        log("[config resscale] alpha init: " + " ".join(
            f"{k}={float(v):.3f}" for k, v in net.w.items() if "alpha" in k))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    with torch.no_grad():
        z0 = net(x0)
        z0 = z0 - z0.mean(-1, keepdim=True)
        lscale = max(float(z0.detach().std(-1).mean()), 1.0)
    log(f"[config {name}] init lscale(auto)={lscale:.4f}  (baseline 1.0)")

    best, best_w, best_step, run, run_n = 1e9, None, -1, 0.0, 0
    for step, (x, y) in enumerate(TD.batches(tr, SEQ, BATCH, steps, seed)):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        w = min(1.0, (step + 1) / 500.0)
        c = 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr * w * (0.1 + 0.9 * c)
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
                best, best_step = vl, step + 1
                best_w = {k: v.detach().clone() for k, v in net.state_dict().items()}
                tag = "  <- best"
            log(f"  [{name}] val @{step + 1} loss {vl:.4f} acc {vacc * 100:.2f}% "
                f"best {best:.4f}@{best_step}{tag}")
    train_sec = time.perf_counter() - t0
    net.load_state_dict(best_w)
    net.eval()
    log(f"[train {name}] done {train_sec:.1f}s  best_val_loss={best:.4f} @step {best_step}")
    info = {"params": npar, "train_seconds": round(train_sec, 1), "best_val_loss": round(best, 5),
            "best_step": best_step, "lscale": round(lscale, 4), "tscale": round(tscale, 4)}
    if name == "resscale":
        alphas = {k: round(float(v.detach().cpu()), 5) for k, v in net.w.items() if "alpha" in k}
        info["alphas"] = alphas
        log("[resscale] learned alphas: " + " ".join(f"{k}={v}" for k, v in alphas.items()))
    return net, best_w, info


# ============================================================ 评测（与 eval_bpe.eval_stream 同口径，额外保留逐窗口量）
def eval_full(net, dev, which: str, n_boot: int):
    tz = B.load_tokenizer(PC.TOKDIR / "tokenizer.json")
    plens = np.asarray(B.token_byte_lens(tz), dtype=np.float64)
    tokf = PC.TOKDIR / ("eval_old_tokens.npy" if which == "old" else "eval_new_tokens.npy")
    ptok = np.load(tokf)
    x, y = EB.make_windows_int(ptok, SEQ)
    net.eval()
    t0 = time.perf_counter()
    sigma, sigma_raw = EV.measure_temp(net, x, SEQ, dev, BATCH)
    win_acc, win_ce = EV.eval_windows(net, x, y, SEQ, dev, BATCH, {"own": sigma})
    wce = np.asarray(win_ce["own"], dtype=np.float64)
    wacc = np.asarray(win_acc, dtype=np.float64)
    lens = plens[y.astype(np.int64)]
    win_bytes = lens.sum(axis=1)
    n_tok = int(x.shape[0]) * SEQ
    bpt = float(win_bytes.sum() / n_tok)
    acc, ce = float(wacc.mean()), float(wce.mean())
    bpb = ce / (LN2 * bpt)
    acc_ci = EB.ci_of(EB.boot_mean(wacc, n_boot))
    bpb_ci = EB.ci_of(EB.boot_ratio(wce, win_bytes, SEQ, n_boot))
    ce_ci = EB.ci_of(EB.boot_mean(wce, n_boot))
    out = {
        "seq": SEQ, "n_windows": int(x.shape[0]), "n_tokens": n_tok,
        "target_bytes": int(win_bytes.sum()), "avg_bytes_per_token": round(bpt, 6),
        "sigma_own": round(float(sigma), 4), "sigma_raw": round(float(sigma_raw), 4),
        "acc_pct": round(acc * 100, 3),
        "acc_ci_pct": [round(v * 100, 3) for v in acc_ci],
        "ce_cal": round(ce, 5), "ce_cal_ci": ce_ci,
        "bpb": round(bpb, 5), "bpb_ci": bpb_ci,
        "seconds": round(time.perf_counter() - t0, 2),
    }
    wins = {"wce": wce, "wacc": wacc, "win_bytes": win_bytes}
    return out, wins


def paired_delta(var: dict, base: dict, n_boot: int, seed: int = BOOT_SEED):
    """同一批窗口索引重采样：Δ = variant - baseline（bpb 为比率估计量，acc 为配对均值差）。"""
    n = int(base["wce"].size)
    assert var["wce"].size == n and var["wacc"].size == n, "window count mismatch"
    assert np.array_equal(base["win_bytes"], var["win_bytes"]), "win_bytes mismatch"
    wb = base["win_bytes"]
    rng = np.random.default_rng(seed)
    tot = float(wb.sum())
    d_bpb = float(SEQ * (var["wce"].sum() - base["wce"].sum()) / (LN2 * tot))
    d_acc = float((var["wacc"].mean() - base["wacc"].mean()) * 100)
    per = max(1, min(n_boot, 4_000_000 // max(n, 1)))
    db = np.empty(n_boot, dtype=np.float64)
    da = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, per):
        e = min(s + per, n_boot)
        idx = rng.integers(0, n, size=(e - s, n))
        db[s:e] = SEQ * (var["wce"][idx].sum(1) - base["wce"][idx].sum(1)) / (LN2 * wb[idx].sum(1))
        da[s:e] = (var["wacc"][idx] - base["wacc"][idx]).mean(1) * 100
    out = {}
    for tag, d0, draw, nd in (("delta_bpb", d_bpb, db, 5), ("delta_acc_pct", d_acc, da, 3)):
        lo, hi = np.percentile(draw, [2.5, 97.5])
        p = 2.0 * min(float((draw <= 0).mean()), float((draw >= 0).mean()))
        p = min(1.0, p)
        out[tag] = {"point": round(float(d0), nd),
                    "ci95": [round(float(lo), nd), round(float(hi), nd)],
                    "p_two_sided": round(p, 4), "sig_95": bool(lo > 0 or hi < 0)}
    return out


def logit_stats(net, dev, va_b, cap=None):
    """在 val 前 8 个 batch 上量 raw logit 幅度（判断 softcap 是否真的会剪到）。"""
    net.eval()
    mx_raw, mx_c, stds, frac = 0.0, 0.0, [], 0.0
    n = 0
    with torch.no_grad():
        for xb, _yb in va_b[:8]:
            lg = net(xb.to(dev))
            z = lg - lg.mean(-1, keepdim=True)
            mx_raw = max(mx_raw, float(lg.abs().max()))
            mx_c = max(mx_c, float(z.abs().max()))
            stds.append(float(z.std(-1).mean()))
            if cap is not None:
                frac += float((lg.abs() > cap).float().sum())
            n += lg.numel()
    d = {"val_maxabs_raw": round(mx_raw, 4), "val_maxabs_centered": round(mx_c, 4),
         "val_std_mean": round(float(np.mean(stds)), 4), "val_n_logits": n}
    if cap is not None:
        d["frac_abs_gt_cap"] = round(frac / n, 6)
    net.train()
    return d


# ============================================================ 基线引用 / 输出
def load_ref():
    d = json.loads(BASELINE_REF.read_text(encoding="utf-8"))
    c = d["configs"][REF_KEY]
    keys = ("n_windows", "n_tokens", "acc_pct", "ce_cal", "bpb", "bpb_ci", "sigma")
    ref = {"source": "results/exp/probe_shapes2.json configs.L4F104",
           "params": c.get("params"), "steps": c.get("steps"),
           "seconds": c.get("seconds"), "best_val_loss": c.get("best_val_loss"),
           "lscale": d.get("lscale"), "tscale": d.get("tscale"),
           "acc_ci_pct": None,
           "note": "原 baseline JSON 未记录 acc CI；acc_pct/bpb 为 eval_stream(own sigma) 口径"}
    for w in ("old", "new"):
        ref[w] = {k: c[w].get(k) for k in keys}
    return ref


def delta_vs_ref(ev: dict, ref: dict):
    out = {}
    for w in ("old", "new"):
        out[w] = {"delta_bpb": round(ev[w]["bpb"] - ref[w]["bpb"], 5),
                  "delta_acc_pct": round(ev[w]["acc_pct"] - ref[w]["acc_pct"], 3)}
    return out


def save_windows(path: Path, wins: dict) -> None:
    np.savez(path, wce_old=wins["old"]["wce"], wacc_old=wins["old"]["wacc"],
             wb_old=wins["old"]["win_bytes"], wce_new=wins["new"]["wce"],
             wacc_new=wins["new"]["wacc"], wb_new=wins["new"]["win_bytes"])


def load_windows(path: Path) -> dict:
    z = np.load(path)
    return {"old": {"wce": z["wce_old"], "wacc": z["wacc_old"], "win_bytes": z["wb_old"]},
            "new": {"wce": z["wce_new"], "wacc": z["wacc_new"], "win_bytes": z["wb_new"]}}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ============================================================ 单个变体主流程
def run_variant(name: str, a, dev: torch.device, smoke: bool) -> dict:
    steps = a.steps if a.steps else (300 if smoke else 15000)
    n_boot = a.n_boot if a.n_boot else (200 if smoke else 2000)
    prefix = "arch_smoke_" if smoke else "arch_"
    base = HERE / f"{prefix}{name}"
    log_path = base.with_suffix(".log")
    _open_log(log_path)
    t_all = time.perf_counter()
    log("=" * 78)
    log(f"[C-group arch ablation] variant={name}  smoke={smoke}  steps={steps}  seed={a.seed}  "
        f"n_boot={n_boot}  device={dev}")
    log(f"[time] {datetime.now().isoformat(timespec='seconds')}  torch={torch.__version__}  "
        f"cuda={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a'}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        log(f"[gpu] used={(total - free) / 2**30:.2f} GiB / {total / 2**30:.2f} GiB  "
            f"free={free / 2**30:.2f} GiB")
        # 显存闸门：本进程约 1.2–1.3 GiB；free 低于阈值直接退出，避免挤爆同卡其他训练。
        need = 2.5 if a.eval_only else a.min_free_gb
        if free / 2**30 < need and not a.force_mem:
            log(f"[ABORT] GPU free {free / 2**30:.2f} GiB < 需要 {need:.2f} GiB；不启动（--force-mem 可强制）。")
            raise SystemExit(3)
    log(f"[arch] {ARCH_DESC[name]}")

    ckpt_path = base.with_suffix(".npz")
    if a.eval_only:
        blob = torch.load(ckpt_path, map_location=dev, weights_only=False)
        net = VARIANTS[name](LAYERS, FFN, seed=a.seed, qweights=False).to(dev)
        net.load_state_dict(blob["state_dict"])
        info = blob.get("info", {})
        log(f"[eval-only] loaded {ckpt_path.name}  info={info}")
    else:
        net, best_w, info = train_one(name, steps, a.seed, a.lr, dev, smoke)
        if not smoke:
            torch.save({"state_dict": best_w, "variant": name, "arch": ARCH_DESC[name],
                        "info": info, "args": {"steps": steps, "seed": a.seed, "lr": a.lr}}, ckpt_path)
            info["ckpt_sha256"] = sha256_file(ckpt_path)
            log(f"[saved] {ckpt_path.relative_to(ROOT)}  sha256={info['ckpt_sha256'][:16]}…")

    # ---- eval old / new
    ev, wins = {}, {}
    for w in ("old", "new"):
        r, wd = eval_full(net, dev, w, n_boot)
        ev[w], wins[w] = r, wd
        log(f"[eval {name}] {w:3s} bpb={r['bpb']:.5f} CI=[{r['bpb_ci'][0]:.4f},{r['bpb_ci'][1]:.4f}] "
            f"acc={r['acc_pct']:.3f}% CI=[{r['acc_ci_pct'][0]:.3f},{r['acc_ci_pct'][1]:.3f}] "
            f"ce={r['ce_cal']:.5f} sigma={r['sigma_own']} win={r['n_windows']} ({r['seconds']}s)")

    # ---- 与 eval_stream 的独立交叉核对（smoke 下可选；证明评测路径与排行榜口径一致）
    if a.xcheck_eval:
        for w in ("old", "new"):
            tz = B.load_tokenizer(PC.TOKDIR / "tokenizer.json")
            plens = np.asarray(B.token_byte_lens(tz), dtype=np.float64)
            ptok = np.load(PC.TOKDIR / ("eval_old_tokens.npy" if w == "old" else "eval_new_tokens.npy"))
            rr = EB.eval_stream(net, ptok, plens, SEQ, dev, BATCH, n_boot=n_boot)
            same = (abs(rr["own"]["bpb_cal"] - ev[w]["bpb"]) <= 1.1e-5
                    and abs(rr["acc_pct"] - ev[w]["acc_pct"]) <= 1.1e-2
                    and abs(rr["sigma_own"] - ev[w]["sigma_own"]) <= 1.1e-4)
            log(f"[xcheck {name}] {w}: eval_stream bpb={rr['own']['bpb_cal']} CI={rr['own']['bpb_cal_ci']} "
                f"acc={rr['acc_pct']}% CI={rr['acc_ci_pct']} sigma={rr['sigma_own']}  match={same}")
            ev[w]["xcheck_eval_stream"] = {"match": bool(same), "bpb": rr["own"]["bpb_cal"],
                                           "bpb_ci": rr["own"]["bpb_cal_ci"], "acc_pct": rr["acc_pct"],
                                           "acc_ci_pct": rr["acc_ci_pct"], "sigma_own": rr["sigma_own"]}
            assert same, "eval_full 与 eval_bpe.eval_stream 口径不一致！"

    # ---- 逐窗口量落盘 + paired vs control
    win_path = HERE / f"{prefix}{name}_windows.npz"
    save_windows(win_path, wins)
    ctrl_path = HERE / f"{prefix}control_windows.npz"
    paired = None
    if name != "control" and ctrl_path.exists():
        cw = load_windows(ctrl_path)
        paired = {w: paired_delta(wins[w], cw[w], n_boot) for w in ("old", "new")}
        for w in ("old", "new"):
            p = paired[w]
            log(f"[paired vs control {name}] {w}: Δbpb={p['delta_bpb']['point']:+.5f} "
                f"CI=[{p['delta_bpb']['ci95'][0]:+.5f},{p['delta_bpb']['ci95'][1]:+.5f}] "
                f"p={p['delta_bpb']['p_two_sided']} sig={p['delta_bpb']['sig_95']} | "
                f"Δacc={p['delta_acc_pct']['point']:+.3f}pp "
                f"CI=[{p['delta_acc_pct']['ci95'][0]:+.3f},{p['delta_acc_pct']['ci95'][1]:+.3f}] "
                f"p={p['delta_acc_pct']['p_two_sided']} sig={p['delta_acc_pct']['sig_95']}")
    elif name != "control":
        log(f"[paired vs control {name}] SKIP: {ctrl_path.name} 不存在（先跑 --variant control）")

    # ---- 基线引用
    ref = load_ref()
    dvr = delta_vs_ref(ev, ref)
    for w in ("old", "new"):
        log(f"[delta vs probe_shapes2 {REF_KEY} {name}] {w}: Δbpb={dvr[w]['delta_bpb']:+.5f}  "
            f"Δacc={dvr[w]['delta_acc_pct']:+.3f}pp  (ref {ref[w]['bpb']:.5f} / {ref[w]['acc_pct']:.3f}%)")

    # ---- logit 幅度（softcap 是否吃得到）
    va = np.load(PC.TOKDIR / "val_tokens.npy").astype(np.int64)
    va_b = list(TD.batches(va, SEQ, 32, 24, 1234))
    cap = None
    if name.startswith("softcap"):
        cap = VARIANTS[name].cap
    ls = logit_stats(net, dev, va_b, cap=cap)
    log(f"[logit_stats {name}] {json.dumps(ls)}")

    # ---- 汇总 JSON
    out = {
        "group": "C", "variant": name, "arch": ARCH_DESC[name],
        "smoke": bool(smoke), "seed": a.seed, "steps": steps, "lr": a.lr,
        "batch": BATCH, "seq": SEQ, "n_boot": n_boot, "boot_seed": BOOT_SEED,
        "device": str(dev), "created": datetime.now().isoformat(timespec="seconds"),
        **{k: info[k] for k in ("params", "train_seconds", "best_val_loss", "best_step",
                                "lscale", "tscale") if k in info},
        "ckpt": None if smoke else str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "ckpt_sha256": info.get("ckpt_sha256"),
        "windows_npz": str(win_path.relative_to(ROOT)).replace("\\", "/"),
        "eval": ev, "paired_vs_control": paired,
        "baseline_ref": ref, "delta_vs_ref": dvr,
        "logit_stats": ls,
        "deploy_cost": DEPLOY[name],
    }
    if "alphas" in info:
        out["alphas"] = info["alphas"]
    out_path = base.with_suffix(".json")
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out_path)
    log(f"[saved] {out_path.relative_to(ROOT).as_posix()}  (variant total {time.perf_counter() - t_all:.0f}s)")
    return out


def main():
    ap = argparse.ArgumentParser(description="C 组 fp32 代理架构消融（QK-norm / softcap / resscale）")
    ap.add_argument("--variant", default="control", choices=ORDER + ["all"])
    ap.add_argument("--all", dest="all_flag", action="store_true", help="等价 --variant all（按 ORDER 串行）")
    ap.add_argument("--steps", type=int, default=0, help="0=自动（全量 15000 / smoke 300）")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-boot", type=int, default=0, help="0=自动（2000 / smoke 200）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true", help="短跑 smoke（300 步、n_boot=200、不存 ckpt）")
    ap.add_argument("--eval-only", action="store_true", help="加载已有 arch_<variant>.npz 只评测")
    ap.add_argument("--force", action="store_true", help="--all 时重跑已存在的结果")
    ap.add_argument("--xcheck-eval", action="store_true", help="额外跑 eval_bpe.eval_stream 做口径交叉核对")
    ap.add_argument("--min-free-gb", type=float, default=4.0,
                    help="开跑前要求 GPU free ≥ 该值（GiB，默认 4.0；eval-only 固定 2.5）")
    ap.add_argument("--force-mem", action="store_true", help="忽略 --min-free-gb 闸门")
    a = ap.parse_args()
    if a.all_flag:
        a.variant = "all"
    dev = TD.pick_device(a.device)
    names = ORDER if a.variant == "all" else [a.variant]
    for name in names:
        prefix = "arch_smoke_" if a.smoke else "arch_"
        outp = HERE / f"{prefix}{name}.json"
        if a.variant == "all" and outp.exists() and not a.force and not a.eval_only:
            log(f"[skip] {outp.name} 已存在（--force 可重跑）")
            continue
        try:
            run_variant(name, a, dev, a.smoke)
        except Exception as e:  # noqa: BLE001  —— 单个变体失败不拖垮 --all 的其余变体
            import traceback
            log(f"[ERROR {name}] {type(e).__name__}: {e}")
            log(traceback.format_exc())
            if a.variant != "all":
                raise
        finally:
            if _LOG["fp"] is not None:
                _LOG["fp"].close()
                _LOG["fp"] = None


if __name__ == "__main__":
    main()
