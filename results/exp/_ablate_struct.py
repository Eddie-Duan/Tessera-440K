# -*- coding: utf-8 -*-
"""_ablate_struct.py — 12/16 23:xx 结构消融：在「部署训练代码」TessNet(hard=False) 上
逐项放松 TesseraFP32 的结构约束，量出每一项对 bpb 的贡献（不改生产文件，只运行时 monkeypatch）。

为什么这么做：同拓扑 fp32 代理学生 2.4969/2.3395 vs 部署 BPE-int8 2.8165/2.7364，差 0.32/0.40；
权重 int8 / 训练温度 / 容量 都已排除（docs/90 §20），剩余嫌疑 = TesseraFP32 结构前向：
  A pow2-RMSNorm（2^k 近似 rms，误差最大达 √2）
  B 非硬 attn 的 EXP_STEP=4 / d≤31 钳位 / 分数 sat8
  C 各处 sat8(±127) 钳位（SH 表是在 5-token 标定序列上定的）
  D Q7 mul+sh 表误差、固定 SH 移位（未在本脚本消融）
变体（--variant）：
  base        不改（= 部署训练口径 hard=False，15k 步基线）
  norm_exact  norm 改成精确 RMSNorm: y = X*g / sqrt(mean(X^2))
  attn_nat    非硬 attn 自然 softmax: 分数不 sat8、d 不钳 31、EXP_STEP=1
  attn_exp2   非硬 attn: EXP_STEP=4→2、d 上限 31→62（其余同部署）
  score_wide  非硬 attn: 分数 sat8→±1023、d 上限→124（EXP_STEP=4 保留）
  sat_off     非硬 sat8 全部放松到 ±32767（= 不饱和）
训练协议同部署（exp_bpe_i8：calib=[80,388,96,61,3]、T=1.0、alpha=0.5、lr=3e-4、
warmup=500、recal=250、seq=128、batch=32、seed=20261210）；评测用 eval_bpe.eval_stream
同协议（old_100k / new_1M，seq128，own-σ bpb）。

Usage:
  python results/exp/_ablate_struct.py --variant norm_exact --steps 15000 \
      --out results/exp/abl_norm_exact.json
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

import exp_bpe_i8 as M                                # noqa: E402  (int8 网格补丁)
import exp_bpe as EX                                  # noqa: E402
import train as T                                     # noqa: E402
import train_distill as TD                            # noqa: E402
import eval_bpe as EB                                 # noqa: E402
import ref_int as R                                   # noqa: E402
import bpe as B                                       # noqa: E402
import quantize as Q                                  # noqa: E402

CALIB = [80, 388, 96, 61, 3]
OUT_OLD = REPO / "results" / "exp" / "_probe_old.json"
OUT_NEW = REPO / "results" / "exp" / "_probe_new.json"


# ---------------------------------------------------------------- patches
def _norm_exact(self, X, g, tag=""):
    ss = (X * X).mean(-1, keepdim=True)
    y = X * g / torch.sqrt(ss + 1e-12)
    out = self.rs.sat8(y)
    if self.stats is not None:
        self.stats.setdefault(f"xn{tag}", []).append(out.detach())
    return out


def _attn_variant(mode):
    def attn(self, q, k, v, layer):
        Bn, Tn, _ = q.shape
        qh = q.reshape(Bn, Tn, R.H, R.HD).transpose(1, 2)
        kh = k.reshape(Bn, Tn, R.KVH, R.HD).transpose(1, 2)
        vh = v.reshape(Bn, Tn, R.KVH, R.HD).transpose(1, 2)
        kh = kh.repeat_interleave(R.QPG, dim=1)
        vh = vh.repeat_interleave(R.QPG, dim=1)
        s32 = qh @ kh.transpose(-1, -2)
        mask = torch.triu(torch.ones(Tn, Tn, dtype=torch.bool, device=s32.device),
                          diagonal=1)
        if self.hard:
            # 硬口径保持原样（本消融只在 hard=False 跑）
            s = self.rs.sat8(self.rs.shift(s32, R.SCORE_SH)).masked_fill(mask, float("-inf"))
            m = s.max(dim=-1, keepdim=True).values
            d = torch.clamp(m - s, max=31.0)
            e = self.exp_lut[d.long()].to(torch.float32)
            S = e.sum(-1, keepdim=True)
            Rr = torch.floor(2.0 ** 30 / S)
            p = self.rs.sat8(torch.floor(e * Rr / 2.0 ** 23))
        else:
            if mode == "attn_nat":
                s = self.rs.shift(s32, R.SCORE_SH)
                s = s.masked_fill(mask, float("-inf"))
                m = s.max(dim=-1, keepdim=True).values
                d = m - s
                e = torch.exp(-d)
                p = self.rs.sat8(128.0 * e / e.sum(-1, keepdim=True))
            elif mode == "attn_exp2":
                s = self.rs.sat8(self.rs.shift(s32, R.SCORE_SH)).masked_fill(mask, float("-inf"))
                m = s.max(dim=-1, keepdim=True).values
                d = torch.clamp(m - s, max=62.0)
                e = torch.exp(-d / 2.0)
                p = self.rs.sat8(128.0 * e / e.sum(-1, keepdim=True))
            elif mode == "score_wide":
                s = torch.clamp(self.rs.shift(s32, R.SCORE_SH), -1023.0, 1023.0)
                s = s.masked_fill(mask, float("-inf"))
                m = s.max(dim=-1, keepdim=True).values
                d = torch.clamp(m - s, max=124.0)
                e = torch.exp(-d / float(R.EXP_STEP))
                p = self.rs.sat8(128.0 * e / e.sum(-1, keepdim=True))
            else:
                raise ValueError(mode)
        y = p @ vh
        y = self.rs.sat8(self.rs.shift(y, int(self.sh[f"SH_AV_L{layer}"])))
        return y.transpose(1, 2).reshape(Bn, Tn, R.H * R.HD)
    return attn


def _sat8_relaxed(self, x):
    if self.hard:
        return torch.clamp(x, -127.0, 127.0)
    return torch.clamp(x, -32767.0, 32767.0)


def _sat8_ste(self, x):
    """前向不变（仍 clamp ±127），反向把饱和区的梯度改成 1（clipped STE）。

    动机：soft 口径 sat8 = 裸 clamp，饱和区梯度 0；v27 健康度统计显示 norm 输出
    27–37% 饱和、down_L0 79% 饱和 → 大量单元无梯度。只改梯度、不改函数（部署
    语义不变），若有效 = 零 RTL 的纯训练改动。hard 口径仍返 clamp（评测一致）。
    """
    c = torch.clamp(x, -127.0, 127.0)
    if self.hard:
        return c
    return c + (x - x.detach())


def _calibrate_closure(weights, luts, tokens=None):
    """calibrate 的「闭合」版：表轮询到收敛（rowmax 不再变）才停。

    动机（_calib_closure.py，12/18）：原 calibrate 的终表取自 cal1/2/3 的 rowmax，
    cal4/5/6 的更大 rowmax 不再回写 → 表不闭合（L0.down 在 5-token 上 gain·rowmax
    p50=160、max=877，30–60% 饱和）。本函数把 cal4 改成「重算表→跑→再算表」的
    收敛环（最多 6 轮，到表不再变化为止），其余（auto_sh/AV 冻结/RMS_TARGET/最终
    校核趟）与 quantize.calibrate 完全一致。
    """
    from quantize import row_tables, _residual_rms, RMS_TARGET
    tokens = list(CALIB if tokens is None else tokens)
    model = R.Tessera(weights, luts, dict.fromkeys(R.SH_KEYS, 0))
    model.auto_sh = True
    model.cal_rows = {}
    passes = 0
    cal1 = {}
    model._run(tokens, cal1)
    passes += 1
    sh = dict(model.sh)
    av = ("SH_AV_L0", "SH_AV_L1")
    for k in av:
        sh[k] = max(0, R.bitlen(cal1.get(k, 0)) - R.POW2_SHIFT)
    model.sh, model.freeze, model.pos = dict(sh), set(av), 0
    cal2 = {}
    model._run(tokens, cal2)
    passes += 1
    sh.update(model.sh)

    tables = {nm: row_tables(model.cal_rows[nm])
              for nm, _k in R.MAT_SH if nm in model.cal_rows}
    for rnd in range(6):
        for nm, (mul, shq) in tables.items():
            model.mul[nm], model.shq[nm] = mul, shq
        model.pos = 0
        cal = {}
        model._run(tokens, cal)
        passes += 1
        newt = {nm: row_tables(model.cal_rows[nm])
                for nm, _k in R.MAT_SH if nm in model.cal_rows}
        same = all(np.array_equal(tables[nm][0], newt[nm][0]) and
                   np.array_equal(tables[nm][1], newt[nm][1]) for nm in tables)
        tables = newt
        if same:
            break
    model.cal_rows = None

    if RMS_TARGET is not None:
        extra = next((e for e in range(8)
                      if _residual_rms(model, tokens, sh, e) <= RMS_TARGET), 7)
        passes += extra + 1
        for k in ("SH_ADD_L0", "SH_ADD_L1"):
            sh[k] += extra
    else:
        extra = 0
    model.sh, model.freeze, model.pos = dict(sh), set(R.SH_KEYS), 0
    cal5 = {}
    model._run(tokens, cal5)
    passes += 1
    return sh, cal5, passes, extra, tables


def apply_variant(variant: str) -> None:
    if variant in ("calib_long", "calib_closure", "calib_long_closure"):
        return
    if variant == "base":
        return
    if variant == "sat_ste":
        T._RS.sat8 = _sat8_ste
        return
    if variant == "norm_exact":
        T.TessNet.norm = _norm_exact
        return
    if variant in ("attn_nat", "attn_exp2", "score_wide"):
        T.TessNet.attn = _attn_variant(variant)
        return
    if variant == "sat_off":
        T._RS.sat8 = _sat8_relaxed
        return
    raise ValueError(f"unknown variant {variant}")


def eval_ckpt(ck, dev, hard, n_boot=300):
    out = {}
    net = TD.load_student(str(ck), dev, hard=hard)
    for ev, tf, key in (("old", "eval_old_tokens.npy", "eval_old_100k"),
                        ("new", "eval_new_tokens.npy", "eval_new_1m")):
        raw_path, raw = EB.load_eval_raw(ev)
        tz = B.load_tokenizer(str(BPE / "tokenizer.json"))
        lens = B.token_byte_lens(tz)
        btok = np.load(BPE / tf).astype(np.int64)
        r = EB.eval_stream(net, btok, lens, 128, dev, 32, n_boot=n_boot)
        out[key] = {"acc_pct": round(float(r["acc_pct"]), 3),
                    "bpb": round(float(r["own"]["bpb_cal"]), 5),
                    "ce_cal": round(float(r["own"]["ce_cal"]), 5),
                    "sigma": round(float(r["sigma_own"]), 1),
                    "seconds": r["seconds"]}
        print(f"[eval {key} hard={int(hard)}] acc={r['acc_pct']:.2f}% bpb={r['own']['bpb_cal']:.4f} "
              f"(ce={r['own']['ce_cal']:.4f}, sigma={r['sigma_own']:.1f})", flush=True)
    del net
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True,
                    choices=["base", "norm_exact", "attn_nat", "attn_exp2", "score_wide", "sat_off",
                             "calib_long", "calib_closure", "calib_long_closure", "sat_ste"])
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--calib-tokens", default="",
                    help="comma-separated token ids (calib_long/calib_closure 用)");
    ap.add_argument("--skip-train", action="store_true", help="只评测已有 ckpt")
    a = ap.parse_args(argv)

    tag = a.variant
    out_p = Path(a.out or (REPO / "results" / "exp" / f"abl_{tag}.json"))
    ck_p = Path(a.ckpt or (BPE / f"abl_{tag}.npz"))
    t0 = time.perf_counter()

    print(f"[ablate] variant={tag} steps={a.steps} seed={a.seed} ckpt={ck_p.name}", flush=True)
    apply_variant(tag)
    if a.calib_tokens:
        toks = [int(x) for x in a.calib_tokens.split(",") if x.strip()]
    elif tag in ("calib_long", "calib_long_closure"):
        toks = TD.load_tokens()[100000:100128].tolist()
    else:
        toks = list(CALIB)
    calib = M.pin_calib(toks)
    if tag in ("calib_closure", "calib_long_closure"):
        def _cal_closure(weights, luts, tokens=None):
            if tokens is None:
                tokens = list(M._CALIB)
            return _calibrate_closure(weights, luts, tokens=list(tokens))
        Q.calibrate = _cal_closure
    print(f"[ablate] calib pinned={calib}", flush=True)
    EX.install(BPE)

    res = {"variant": tag, "steps": a.steps, "seed": a.seed, "calib": calib,
           "method": "TessNet hard=False + runtime monkeypatch (see _ablate_struct.py)"}

    if not a.skip_train:
        ns = EX.base_args(steps=a.steps, seq=128, batch=32, lr=3e-4, warmup=500,
                          recal=250, val_every=500, init="", out=str(ck_p),
                          teacher=str(BPE / "teacher_bpe.npz"), T=1.0, alpha=0.5,
                          phase="float", sanitize=1, device=a.device, seed=a.seed)
        meta, net = TD.run_distill(ns)
        res["train"] = {k: meta.get(k) for k in
                        ("val_loss", "val_acc", "val_acc_t1", "steps", "best_step", "lscale")}
        res["train_seconds"] = round(time.perf_counter() - t0, 1)
        print(f"[ablate] train done {res['train_seconds']}s  meta={res['train']}", flush=True)
        del net
        if a.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    dev = torch.device(a.device)
    res["eval_hard"] = eval_ckpt(ck_p, dev, True)
    res["eval_soft"] = eval_ckpt(ck_p, dev, False)
    res["total_seconds"] = round(time.perf_counter() - t0, 1)
    d = ck_p.with_suffix(".meta.json")
    if d.exists():
        try:
            res["ckpt_meta"] = json.loads(io.open(d, encoding="utf-8").read())
        except Exception:
            pass
    out_p.parent.mkdir(parents=True, exist_ok=True)
    io.open(out_p, "w", encoding="utf-8", newline="\n").write(
        json.dumps(res, ensure_ascii=False, indent=1))
    print(f"[ablate] saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
