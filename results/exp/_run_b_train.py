# -*- coding: utf-8 -*-
"""_run_b_train.py — B 组：训练侧便宜实验 15k 消融（wd / dropout / cosine / EMA-SWA）。

协议与 _ablate_fp.py（base = L4F104 15k 消融）完全一致：
  * int8 权重格点：先 import exp_bpe_i8（W_QMAX=127 / q_ste(-127) / pin_calib 钩子）
  * EX.install(BPE) + EX.base_args(...) + TD.run_distill(ns)，配方：
    batch 32, seq 128, lr 3e-4, warmup 500, recal 250, val_every 500,
    KD alpha 0.5 T=1.0, teacher_bpe, seed 20261210, 5-token calib [80,388,96,61,3],
    phase float（hard=False 训练）, sanitize 1, init fresh
  * 评测：hard=True；old_100k / new_1m 用 eval_bpe.eval_stream 同一套原语
    （EV.measure_temp + EV.eval_windows + EB.boot_ratio / EB.boot_mean / EB.ci_of,
    n_boot=2000, seed=20261215），硬口径与 _ablate_fp.eval_ckpt 逐位一致（见 base_check）。
  * Δ vs 基线：paired bootstrap —— 基线与变体 ckpt 用同一批重采样窗口索引（n_boot=2000），
    Δbpb = bpb(变体) - bpb(基线)（负 = 变体更好）；CI 不含 0 才算显著。

变体（--variant）:
  base    : 不改任何训练 flag（用于验证默认路径逐位不变：与 abl_fp_base.npz 对比）
  wd      : decoupled weight decay（仅非 emb/非 γ 矩阵），默认 --wd 0.01
  dropout : embedding dropout，默认 --dropout 0.1（--res-dropout 0 可选）
  cosine  : 前段平台 + 后段余弦（默认 --cosine-frac 0.5；注意基线已是全程 cosine 3e-4→3e-5）
  ema     : 同一 run 内 EMA(0.997,0.999) + SWA(last 1500,3000) + last-step 权重快照，
            一起评测（--ema / --swa-last / --save-last 可覆盖）；另写 abl_b_swa.json

输出（默认 tag = variant）:
  ckpt   tools/tessera/bpe/abl_b_<tag>.npz         （best-val 权重，run_distill 原逻辑）
  平均体 tools/tessera/bpe/abl_b_<tag>_<decay|swaN|last>.npz
  json   results/exp/abl_b_<tag>.json
  log    results/exp/abl_b_<tag>.log（本脚本 tee stdout/stderr）

用法（仓库根目录）:
  python -X utf8 results/exp/_run_b_train.py --variant wd --steps 15000
  python -X utf8 results/exp/_run_b_train.py --variant ema --steps 15000
  python -X utf8 results/exp/_run_b_train.py --variant base --steps 300 --tag base_smoke --paired 0
  python -X utf8 results/exp/_run_b_train.py --variant wd --skip-train      # 只重评测已有 ckpt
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TOOLS = REPO / "tools" / "tessera"
BPE = TOOLS / "bpe"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(BPE))
# 可选：B_LEGACY_DIR 指向放了改前 train.py / train_distill.py 的目录（git show HEAD:...），
# 用于默认路径 300 步逐位不变对比（不碰工作区文件；正常训练不要设置该变量）。
_LEGACY = __import__("os").environ.get("B_LEGACY_DIR", "").strip()
if _LEGACY:
    sys.path.insert(0, _LEGACY)
    print(f"[b] LEGACY modules dir = {_LEGACY}", flush=True)

import exp_bpe_i8 as M  # noqa: E402  必须先导入：装上 W_QMAX=127 / Q_STE / 标定钩子
import exp_bpe as EX  # noqa: E402
import train as T  # noqa: E402
import train_distill as TD  # noqa: E402
import eval_bpe as EB  # noqa: E402
import eval_v2 as EV  # noqa: E402
import ref_int as R  # noqa: E402
import bpe as B  # noqa: E402

CALIB = [80, 388, 96, 61, 3]
SEQ = 128
BATCH_EVAL = 32
BASE_CKPT = BPE / "abl_fp_base.npz"
BASE_JSON = HERE / "abl_fp_base.json"
VARIANTS = ("base", "wd", "dropout", "cosine", "ema")
BOOT_SEED = 20261215


# ---------------------------------------------------------------- 日志 tee
class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass
        return len(s)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def _sha(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _wins_path(base: Path, label: str) -> Path:
    return base.with_name(f"{base.stem}_{label}{base.suffix}")


# ---------------------------------------------------------------- 配置
def resolve_cfg(a):
    """返回送给 run_distill 的非默认 kwargs（默认 variant=base 时为空 dict）。"""
    extra = {}
    if a.variant == "wd":
        extra["wd"] = 0.01 if a.wd is None else a.wd
    elif a.variant == "dropout":
        extra["dropout"] = 0.1 if a.dropout is None else a.dropout
        rd = 0.0 if a.res_dropout is None else a.res_dropout
        if rd > 0:
            extra["res_dropout"] = rd
    elif a.variant == "cosine":
        extra["lr_sched"] = a.lr_sched or "const_then_cosine"
        extra["cosine_frac"] = 0.5 if a.cosine_frac is None else a.cosine_frac
    elif a.variant == "ema":
        extra["ema"] = a.ema or "0.997,0.999"
        extra["swa_last"] = a.swa_last or "1500,3000"
        extra["save_last"] = 1 if a.save_last is None else int(a.save_last)
    # 显式覆盖（允许任意 variant 叠加）
    if a.variant != "wd" and a.wd is not None and a.wd > 0:
        extra["wd"] = a.wd
    if a.variant != "dropout" and a.dropout is not None and a.dropout > 0:
        extra["dropout"] = a.dropout
    if a.res_dropout is not None and a.res_dropout > 0:
        extra["res_dropout"] = a.res_dropout
    if a.variant != "cosine" and a.lr_sched:
        extra["lr_sched"] = a.lr_sched
        extra["cosine_frac"] = 0.5 if a.cosine_frac is None else a.cosine_frac
    if a.variant != "ema":
        if a.ema:
            extra["ema"] = a.ema
        if a.swa_last:
            extra["swa_last"] = a.swa_last
        if a.save_last:
            extra["save_last"] = int(a.save_last)
    return extra


def avg_ckpts_from_meta(meta, ckpt: Path, extra: dict):
    """从 run_distill meta 取平均权重清单；--skip-train 时按命名规则从 extra 推导。"""
    if meta and meta.get("avg_ckpts"):
        return list(meta["avg_ckpts"])
    out = []
    ema = [x for x in str(extra.get("ema", "") or "").split(",") if x.strip()]
    swa = [x for x in str(extra.get("swa_last", "") or "").split(",") if x.strip()]
    sl = int(extra.get("save_last", 0) or 0)
    for s in ema:
        d = float(s)
        out.append({"kind": "ema", "param": d, "path": str(_wins_path(ckpt, ("%g" % d).replace("0.", "")))})
    for s in swa:
        n = int(s)
        out.append({"kind": "swa", "param": n, "path": str(_wins_path(ckpt, f"swa{n}"))})
    if sl:
        out.append({"kind": "last", "param": 0, "path": str(_wins_path(ckpt, "last"))})
    return [r for r in out if Path(r["path"]).exists()]


# ---------------------------------------------------------------- 评测（同 eval_bpe.eval_stream，另留逐窗数组）
def eval_ckpt_windows(ckpt, dev, n_boot=2000, evals=("old", "new")):
    tz = B.load_tokenizer(BPE / "tokenizer.json")
    plens = np.asarray(B.token_byte_lens(tz), dtype=np.float64)
    t0 = time.perf_counter()
    net = TD.load_student(str(ckpt), dev, hard=True)
    out = {"load_s": round(time.perf_counter() - t0, 1)}
    wins = {}
    for ev in evals:
        raw_path, raw = EB.load_eval_raw(ev)
        tok_file = BPE / ("eval_old_tokens.npy" if ev == "old" else "eval_new_tokens.npy")
        ptok = np.load(tok_file).astype(np.int64)
        x, y = EB.make_windows_int(ptok, SEQ)
        n_win, n_tok = int(x.shape[0]), int(x.shape[0]) * SEQ
        t1 = time.perf_counter()
        sigma, sigma_raw = EV.measure_temp(net, x, SEQ, dev, BATCH_EVAL)
        win_acc, win_ce = EV.eval_windows(net, x, y, SEQ, dev, BATCH_EVAL, {"own": sigma})
        wce = np.asarray(win_ce["own"], dtype=np.float64)
        wacc = np.asarray(win_acc, dtype=np.float64)
        win_bytes = plens[y.astype(np.int64)].sum(axis=1)
        total_bytes = int(win_bytes.sum())
        bytes_per_token = float(total_bytes / n_tok)
        acc = float(wacc.mean())
        ce = float(wce.mean())
        bpb_point = ce / (EB.LN2 * bytes_per_token)
        acc_ci = EB.ci_of(EB.boot_mean(wacc, n_boot))
        bpb_ci = EB.ci_of(EB.boot_ratio(wce, win_bytes, SEQ, n_boot))
        out[ev] = {
            "acc_pct": round(acc * 100, 3),
            "acc_ci_pct": [round(float(v) * 100, 3) for v in acc_ci],
            "bpb": round(bpb_point, 5),
            "bpb_ci": [round(float(v), 5) for v in bpb_ci],
            "sigma": round(float(sigma), 1),
            "ce_cal": round(ce, 5),
            "seconds": round(time.perf_counter() - t1, 1),
        }
        wins[ev] = {"wce": wce, "wacc": wacc, "wbytes": win_bytes,
                    "n_win": n_win, "n_tok": n_tok, "seq": SEQ,
                    "total_bytes": total_bytes}
        print(f"[eval] {Path(ckpt).name} {ev}: acc={out[ev]['acc_pct']:.3f}% CI={out[ev]['acc_ci_pct']} "
              f"bpb={out[ev]['bpb']:.5f} CI={out[ev]['bpb_ci']} sigma={out[ev]['sigma']:.1f} "
              f"({out[ev]['seconds']}s)", flush=True)
    del net
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out, wins


def paired_delta(v_eval, v_wins, b_eval, b_wins, n_boot=2000, seed=BOOT_SEED):
    """Δ = 变体 - 基线，paired bootstrap（两模型用同一批窗口索引）。负 Δbpb = 变体更好。"""
    out = {}
    for ev in v_wins:
        a, b = v_wins[ev], b_wins[ev]
        assert a["n_win"] == b["n_win"] and np.array_equal(a["wbytes"], b["wbytes"])
        n, seq, n_tok = a["n_win"], a["seq"], a["n_tok"]
        wbytes = a["wbytes"]
        rng = np.random.default_rng(seed)
        per = max(1, min(n_boot, 4_000_000 // max(n, 1)))
        dbpb = np.empty(n_boot, dtype=np.float64)
        dacc = np.empty(n_boot, dtype=np.float64)
        for s in range(0, n_boot, per):
            e = min(s + per, n_boot)
            idx = rng.integers(0, n, size=(e - s, n))
            den = wbytes[idx].sum(axis=1) * EB.LN2
            bpb_a = a["wce"][idx].sum(axis=1) * seq / den
            bpb_b = b["wce"][idx].sum(axis=1) * seq / den
            dbpb[s:e] = bpb_a - bpb_b
            dacc[s:e] = (a["wacc"][idx] - b["wacc"][idx]).mean(axis=1) * 100.0
        bt = float(wbytes.sum() / n_tok)
        dbpb_point = float((a["wce"].mean() - b["wce"].mean()) / (EB.LN2 * bt))
        dacc_point = float((a["wacc"].mean() - b["wacc"].mean()) * 100.0)
        lo, hi = np.percentile(dbpb, [2.5, 97.5])
        alo, ahi = np.percentile(dacc, [2.5, 97.5])
        out[ev] = {
            "dbpb": round(dbpb_point, 5),
            "dbpb_ci": [round(float(lo), 5), round(float(hi), 5)],
            "dacc_pct": round(dacc_point, 3),
            "dacc_ci_pct": [round(float(alo), 3), round(float(ahi), 3)],
            "p_dbpb_lt_0": round(float((dbpb < 0).mean()), 4),
            "p_dbpb_le_0": round(float((dbpb <= 0).mean()), 4),
            "check_vs_eval": {
                "dbpb_round_diff": round(dbpb_point - (v_eval[ev]["bpb"] - b_eval[ev]["bpb"]), 6),
            },
            "n_boot": n_boot,
            "method": "paired bootstrap: same window resample indices for base & variant; "
                      "bpb = total CE/(ln2*total bytes) ratio estimator; seed=20261215",
        }
        print(f"[delta] {ev}: Δbpb={out[ev]['dbpb']:+.5f} CI={out[ev]['dbpb_ci']} "
              f"Δacc={out[ev]['dacc_pct']:+.3f}pp CI={out[ev]['dacc_ci_pct']} "
              f"P(Δbpb<0)={out[ev]['p_dbpb_lt_0']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--tag", default="", help="输出 tag（默认 = variant；smoke 请另起名如 base_smoke）")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--recal", type=int, default=250)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default="", help="默认 tools/tessera/bpe/abl_b_<tag>.npz")
    ap.add_argument("--out-json", default="", help="默认 results/exp/abl_b_<tag>.json")
    ap.add_argument("--log", default="", help="默认 results/exp/abl_b_<tag>.log")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--evals", default="old,new")
    ap.add_argument("--paired", type=int, default=-1,
                    help="-1 自动（steps==15000 时对基线做 paired Δ）；0 关；1 开")
    ap.add_argument("--base-ckpt", default=str(BASE_CKPT))
    # 变体参数（None = 用该 variant 的默认值；显式传值可覆盖/叠加）
    ap.add_argument("--wd", type=float, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--res-dropout", type=float, default=None)
    ap.add_argument("--lr-sched", choices=["", "cosine", "const_then_cosine", "constant"], default="")
    ap.add_argument("--cosine-frac", type=float, default=None)
    ap.add_argument("--ema", default="")
    ap.add_argument("--swa-last", default="")
    ap.add_argument("--save-last", type=int, default=None)
    a = ap.parse_args()

    dev = torch.device(a.device)
    tag = a.tag or a.variant
    ckpt = Path(a.ckpt) if a.ckpt else BPE / f"abl_b_{tag}.npz"
    out_json = Path(a.out_json) if a.out_json else HERE / f"abl_b_{tag}.json"
    log_path = Path(a.log) if a.log else HERE / f"abl_b_{tag}.log"
    evals = tuple(x.strip() for x in a.evals.split(",") if x.strip())
    steps = a.steps
    use_paired = (steps == 15000) if a.paired < 0 else bool(a.paired)
    extra = resolve_cfg(a)

    logf = open(log_path, "w", encoding="utf-8", buffering=1)
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = _Tee(orig_out, logf)
    sys.stderr = _Tee(orig_err, logf)
    try:
        print(f"[b] variant={a.variant} tag={tag} steps={steps} seed={a.seed} lr={a.lr} "
              f"device={a.device} extra={extra} paired={use_paired} n_boot={a.n_boot} evals={evals}", flush=True)
        print(f"[b] started {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

        # ---------------- 训练
        meta = None
        if not a.skip_train:
            if ckpt.exists():
                print(f"[b] NOTE: 覆盖已有 ckpt {ckpt.name}", flush=True)
            M.pin_calib(CALIB)
            EX.install(BPE)
            kw = dict(steps=steps, seq=SEQ, batch=32, lr=a.lr, warmup=a.warmup,
                      recal=a.recal, val_every=a.val_every, init="", out=str(ckpt),
                      teacher=str(BPE / "teacher_bpe.npz"), T=1.0, alpha=0.5,
                      phase="float", sanitize=1, seed=a.seed, device=a.device)
            kw.update(extra)
            ns = EX.base_args(**kw)
            t0 = time.perf_counter()
            meta, net = TD.run_distill(ns)
            meta = dict(meta) if isinstance(meta, dict) else {"meta": str(meta)}
            meta["seconds_this_run"] = round(time.perf_counter() - t0, 1)
            print(f"[b] train done wall={meta['seconds_this_run']}s ckpt={ckpt}", flush=True)
            if not meta.get("avg_ckpts") and (extra.get("ema") or extra.get("swa_last") or extra.get("save_last")):
                raise SystemExit("[b] ERROR: 训练完成但 meta 没有 avg_ckpts（平均权重未落盘）")
        else:
            print(f"[b] skip-train，复用 {ckpt}", flush=True)
            if not ckpt.exists():
                raise SystemExit(f"ckpt missing: {ckpt}")

        ckpt_sha = _sha(ckpt)
        rec = {
            "variant": tag, "base_variant": a.variant, "seed": a.seed, "steps": steps,
            "lr": a.lr, "config": extra,
            "recipe": {"seq": SEQ, "batch": 32, "warmup": a.warmup, "recal": a.recal,
                       "val_every": a.val_every, "T": 1.0, "alpha": 0.5, "phase": "float",
                       "sanitize": 1, "teacher": "teacher_bpe.npz", "init": "fresh",
                       "calib_tokens": CALIB},
            "ckpt": str(ckpt), "ckpt_sha256": ckpt_sha,
            "meta": meta, "eval": None, "base": None, "delta_vs_base": None,
            "avg_runs": [], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        def _save():
            out_json.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")

        # ---------------- 基线（paired 时需要逐窗数组）
        base_eval = base_wins = None
        if use_paired:
            bpath = Path(a.base_ckpt)
            if not bpath.exists():
                raise SystemExit(f"base ckpt missing: {bpath}")
            print(f"[b] === eval base {bpath.name} (sha={_sha(bpath)[:16]}…) ===", flush=True)
            base_eval, base_wins = eval_ckpt_windows(bpath, dev, n_boot=a.n_boot, evals=evals)
            rec["base"] = {"ckpt": str(bpath), "ckpt_sha256": _sha(bpath),
                           "json": str(BASE_JSON) if bpath == BASE_CKPT else "",
                           "eval": base_eval, "window_arrays": "in-memory only (paired bootstrap)"}
            if bpath == BASE_CKPT and BASE_JSON.exists():
                stored = json.loads(BASE_JSON.read_text(encoding="utf-8"))
                chk = {}
                for ev in evals:
                    s = stored.get("eval", {}).get(ev)
                    if s:
                        chk[ev] = {
                            "bpb_equal": base_eval[ev]["bpb"] == s["bpb"],
                            "acc_equal": base_eval[ev]["acc_pct"] == s["acc_pct"],
                            "ci_equal": (base_eval[ev]["bpb_ci"] == s["bpb_ci"]
                                         and base_eval[ev]["acc_ci_pct"] == s["acc_ci_pct"]),
                            "stored_bpb": s["bpb"], "stored_acc_pct": s["acc_pct"],
                        }
                rec["base"]["matches_stored_json"] = chk
                rec["base"]["stored_ckpt_sha256"] = stored.get("ckpt_sha256")
                print(f"[b] base reproduction vs abl_fp_base.json: {json.dumps(chk, ensure_ascii=False)}", flush=True)
                if not all(v["bpb_equal"] and v["acc_equal"] for v in chk.values()):
                    print("[b] WARNING: base eval 与 abl_fp_base.json 不一致！", flush=True)
            _save()

        # ---------------- 主 ckpt
        # 同 sha 的 ckpt 复用评测结果（ema run 不改训练轨迹 → main 应与基线 ckpt 逐位相同）
        eval_cache = {}
        if use_paired:
            eval_cache[rec["base"]["ckpt_sha256"]] = (base_eval, base_wins)
        if ckpt_sha in eval_cache:
            print(f"[b] main ckpt sha == 已评 ckpt sha（{ckpt_sha[:16]}…）→ 复用评测（训练轨迹逐位一致）", flush=True)
            main_eval, main_wins = eval_cache[ckpt_sha]
            rec["main_equals_base_ckpt"] = bool(use_paired and ckpt_sha == rec["base"]["ckpt_sha256"])
        else:
            print(f"[b] === eval main {ckpt.name} (sha={ckpt_sha[:16]}…) ===", flush=True)
            main_eval, main_wins = eval_ckpt_windows(ckpt, dev, n_boot=a.n_boot, evals=evals)
        eval_cache[ckpt_sha] = (main_eval, main_wins)
        rec["eval"] = main_eval
        if use_paired:
            rec["delta_vs_base"] = paired_delta(main_eval, main_wins, base_eval, base_wins,
                                                n_boot=a.n_boot)
            rec["delta_note"] = ("Δ = 变体 - 基线（负 Δbpb = 变体更好）；paired bootstrap 同一批窗口索引；"
                                 "CI 不含 0 才显著。base ckpt = tools/tessera/bpe/abl_fp_base.npz")
        _save()

        # ---------------- 平均权重 / last 快照
        avg_list = avg_ckpts_from_meta(meta, ckpt, extra)
        for r in avg_list:
            p = Path(r["path"])
            if not p.exists():
                print(f"[b] WARNING: avg ckpt missing {p}", flush=True)
                continue
            sha_p = _sha(p)
            if sha_p in eval_cache:
                print(f"[b] === {r['kind']} {r.get('param')} {p.name}: sha == 已评 ckpt → 复用评测 ===", flush=True)
                ev, wins = eval_cache[sha_p]
                reused = True
            else:
                print(f"[b] === eval {r['kind']} {r.get('param')} {p.name} ===", flush=True)
                ev, wins = eval_ckpt_windows(p, dev, n_boot=a.n_boot, evals=evals)
                eval_cache[sha_p] = (ev, wins)
                reused = False
            item = {"kind": r["kind"], "param": r.get("param"), "path": str(p),
                    "sha256": sha_p, "eval": ev, "reused_eval": reused}
            if use_paired:
                item["delta_vs_base"] = paired_delta(ev, wins, base_eval, base_wins, n_boot=a.n_boot)
            rec["avg_runs"].append(item)
            _save()
            if r["kind"] == "ema":
                print(f"[b] main(best-val) vs EMA[{r.get('param')}]: "
                      f"old bpb {main_eval['old']['bpb']:.5f} vs {ev['old']['bpb']:.5f}; "
                      f"new bpb {main_eval['new']['bpb']:.5f} vs {ev['new']['bpb']:.5f}", flush=True) if "new" in ev else None

        rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save()
        print(f"[b] wrote {out_json}", flush=True)

        # ---------------- SWA 专用汇总（与 EMA 同 run 产出）
        if a.variant == "ema":
            swa_runs = [r for r in rec["avg_runs"] if r["kind"] == "swa"]
            last_runs = [r for r in rec["avg_runs"] if r["kind"] == "last"]
            swa_rec = {
                "variant": "swa", "source_variant": tag, "source_json": str(out_json),
                "note": "SWA(last N steps) 与 EMA 来自同一次 15k 训练（同一 run 的最后一步权重路径）；"
                        "对照 ckpt 为 run_distill 的 best-val 主 ckpt 与 abl_fp_base.npz。",
                "seed": a.seed, "steps": steps, "lr": a.lr,
                "ckpt_main": str(ckpt), "ckpt_main_sha256": ckpt_sha,
                "main_eval": main_eval,
                "base": rec["base"], "delta_main_vs_base": rec["delta_vs_base"],
                "swa_runs": swa_runs, "last_step": last_runs, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            swa_json = HERE / f"abl_b_{tag}_swa.json"
            swa_json.write_text(json.dumps(swa_rec, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[b] wrote {swa_json}", flush=True)

        # ---------------- 汇总行
        print("[b] ===== SUMMARY =====", flush=True)
        rows = [("main(best-val)", main_eval, rec["delta_vs_base"])]
        for r in rec["avg_runs"]:
            rows.append((f"{r['kind']}:{r.get('param')}", r["eval"], r.get("delta_vs_base")))
        for name, ev, d in rows:
            s = f"[b] {name:16s}"
            for e in evals:
                if e not in ev:
                    continue
                s += f" | {e}: bpb={ev[e]['bpb']:.5f}{ev[e]['bpb_ci']} acc={ev[e]['acc_pct']:.3f}%{ev[e]['acc_ci_pct']}"
                if d and e in d:
                    s += f" Δbpb={d[e]['dbpb']:+.5f}{d[e]['dbpb_ci']} Δacc={d[e]['dacc_pct']:+.3f}pp{d[e]['dacc_ci_pct']}"
            print(s, flush=True)
        print(f"[b] finished {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err
        logf.close()


if __name__ == "__main__":
    main()
