# -*- coding: utf-8 -*-
"""C 组 arch 消融：离线汇总 / paired 配对重算（纯 stdlib + numpy，不 import torch，不占 GPU）。

功能：
  python -X utf8 results/exp/arch_report.py --fix-pairs   # 由 *_windows.npz 重算/补齐所有 paired_vs_control 并回写 JSON
  python -X utf8 results/exp/arch_report.py --summary     # 生成 results/exp/arch_summary.md
  python -X utf8 results/exp/arch_report.py               # 两者都做

paired 公式与 `_probe_arch.py::paired_delta` 逐字相同（同一 seed=20261215、同一 (n_boot, n_win) 窗口索引）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path

# 显存/页面文件紧张时 OpenBLAS 默认多线程缓冲会分配失败（18:26 实测），单线程足够。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LN2 = math.log(2.0)
SEQ = 128
BOOT_SEED = 20261215
ORDER = ["control", "qknorm", "softcap10", "softcap30", "resscale"]
REF_JSON = HERE / "probe_shapes2.json"
REF_KEY = "L4F104"
SUMMARY = HERE / "arch_summary.md"
BASE_LOG = HERE / "probe_shapes2.log"


# ------------------------------------------------------------------ paired bootstrap（与 _probe_arch.py 相同）
def paired_delta(var: dict, base: dict, n_boot: int, seed: int = BOOT_SEED):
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


def load_windows(path: Path) -> dict:
    z = np.load(path)
    return {"old": {"wce": z["wce_old"], "wacc": z["wacc_old"], "win_bytes": z["wb_old"]},
            "new": {"wce": z["wce_new"], "wacc": z["wacc_new"], "win_bytes": z["wb_new"]}}


def fix_pairs(verbose: bool = True) -> int:
    changed = 0
    for smoke in (False, True):
        prefix = "arch_smoke_" if smoke else "arch_"
        ctrl = HERE / f"{prefix}control_windows.npz"
        if not ctrl.exists():
            continue
        cw = load_windows(ctrl)
        for name in ORDER[1:]:
            jp = HERE / f"{prefix}{name}.json"
            wp = HERE / f"{prefix}{name}_windows.npz"
            if not (jp.exists() and wp.exists()):
                continue
            d = json.loads(jp.read_text(encoding="utf-8"))
            vw = load_windows(wp)
            paired = {w: paired_delta(vw[w], cw[w], int(d["n_boot"])) for w in ("old", "new")}
            if d.get("paired_vs_control") != paired:
                d["paired_vs_control"] = paired
                jp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
                changed += 1
                if verbose:
                    for w in ("old", "new"):
                        p = paired[w]
                        print(f"[fix {prefix}{name}] {w}: Δbpb={p['delta_bpb']['point']:+.5f} "
                              f"{p['delta_bpb']['ci95']} p={p['delta_bpb']['p_two_sided']} | "
                              f"Δacc={p['delta_acc_pct']['point']:+.3f} {p['delta_acc_pct']['ci95']} "
                              f"p={p['delta_acc_pct']['p_two_sided']}")
    if verbose:
        print(f"[fix-pairs] updated {changed} json(s)")
    return changed


# ------------------------------------------------------------------ 轨迹复现核对
_VAL_RE = re.compile(r"\[(?P<tag>[^\]]+)\] val @(?P<step>\d+) loss (?P<loss>[\d.]+) acc (?P<acc>[\d.]+)%")


def parse_val_traj(path: Path, tag: str):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _VAL_RE.search(line)
        if m and m.group("tag") == tag:
            out[int(m.group("step"))] = (m.group("loss"), m.group("acc"))
    return out


def traj_compare():
    base = parse_val_traj(BASE_LOG, "L4F104")
    ctl = parse_val_traj(HERE / "arch_control.log", "control")
    common = sorted(set(base) & set(ctl))
    matched = [s for s in common if base[s] == ctl[s]]
    diff = [(s, base[s], ctl[s]) for s in common if base[s] != ctl[s]]
    return base, ctl, common, matched, diff


# ------------------------------------------------------------------ markdown 汇总
def _fmt_ci(ci, nd=4):
    return f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def _fmt_delta(p, nd=5):
    if p is None:
        return "—"
    return f"{p['point']:+.{nd}f} {_fmt_ci(p['ci95'], nd)} p={p['p_two_sided']:.4f}{' *' if p['sig_95'] else ''}"


def ref_row():
    d = json.loads(REF_JSON.read_text(encoding="utf-8"))
    return d["configs"][REF_KEY]


def build_summary() -> str:
    now = datetime.now().isoformat(timespec="seconds")
    ref = ref_row()
    full = {}
    smoke = {}
    for name in ORDER:
        for smoke_flag, store, prefix in ((False, full, "arch_"), (True, smoke, "arch_smoke_")):
            jp = HERE / f"{prefix}{name}.json"
            if jp.exists():
                store[name] = json.loads(jp.read_text(encoding="utf-8"))
    L = []
    A = L.append
    A("# C 组：fp32 代理小架构消融——结果汇总")
    A("")
    A(f"> 生成时间 {now}；由 `results/exp/arch_report.py --summary` 自动生成；设计依据见 `arch_design.md`。")
    A("> 口径：ProbeTess L4F104（L=4,FFN=104,d=128,H=8,HD=16,KVH=2,V=512, params 390,144），KD teacher_bpe T=1.0 α=0.5，"
      "15k 步，batch 32×seq 128，lr 3e-4，warmup 500+cosine，seed 20261210；eval `eval_bpe.eval_stream` own-σ，"
      "old_100k 335 窗 / new_1m 3350 窗，n_boot=2000。")
    A("> 基线引用 `probe_shapes2.json::configs.L4F104`：old bpb **2.48292**（acc 23.615%），new bpb **2.30937**（acc 28.678%）。")
    A("> 注意：任务书旧口径 acc 21.64%/26.10% 与 `probe_shapes2.json` 的 23.615%/28.678% 不同（窗口批次不同；bpb 一致）；本表统一用 JSON 值。")
    A("")

    # ---- §A 复现核对
    A("## A. control 复现核对（与 probe_shapes2 基线逐点比对）")
    A("")
    if "control" in full:
        c = full["control"]
        A("| 项 | 基线 probe_shapes2 | 本次 control 复跑 | 差 |")
        A("|---|---|---|---|")
        for w, wl in (("old", "old_100k"), ("new", "new_1m")):
            r = ref[w]
            e = c["eval"][w]
            A(f"| {wl} bpb | {r['bpb']:.5f} {_fmt_ci(r['bpb_ci'])} | {e['bpb']:.5f} {_fmt_ci(e['bpb_ci'])} | {e['bpb']-r['bpb']:+.5f} |")
            A(f"| {wl} acc% | {r['acc_pct']:.3f} | {e['acc_pct']:.3f} {_fmt_ci(e['acc_ci_pct'],3)} | {e['acc_pct']-r['acc_pct']:+.3f} |")
            A(f"| {wl} CE_cal | {r['ce_cal']:.5f} | {e['ce_cal']:.5f} | {e['ce_cal']-r['ce_cal']:+.5f} |")
            A(f"| {wl} σ | {r['sigma']:.4f} | {e['sigma_own']:.4f} | {e['sigma_own']-r['sigma']:+.4f} |")
        A(f"| best val loss | {ref['best_val_loss']} | {c.get('best_val_loss')} @{c.get('best_step')} | {c.get('best_val_loss',0)-ref['best_val_loss']:+.4f} |")
        A(f"| train seconds | {ref['seconds']} | {c.get('train_seconds')} | — |")
        A("")
        base, ctl, common, matched, diff = traj_compare()
        if common:
            A(f"- val 轨迹逐点比对（`probe_shapes2.log` `[L4F104]` vs `arch_control.log`）：共同 val 点 **{len(common)}** 个，"
              f"loss 与 acc 字符串**逐位相同 {len(matched)}/{len(common)}**。")
            if diff:
                A("- 不一致的点：")
                for s, b, cc in diff:
                    A(f"  - @{s}: 基线 {b} vs 本次 {cc}")
            if len(matched) == len(common):
                A("- 结论：control 复跑与基线**训练轨迹逐位一致**（同一初始化/数据顺序/数值路径），说明代理 harness 与基线完全同口径；Δ 可归因于架构改动本身。")
        else:
            A("- val 轨迹比对：未找到完整轨迹（control 尚未跑完或日志缺失）。")
    else:
        A("- 全量 control 尚未完成；仅 smoke 结果见 §C。")
    A("")

    # ---- §B 全量结果
    A("## B. 全量结果（15,000 步；Δ 为 paired bootstrap：变体 − control）")
    A("")
    A("| variant | old bpb [95% CI] | old acc% [95% CI] | new bpb [95% CI] | new acc% [95% CI] |")
    A("|---|---|---|---|---|")
    A(f"| **baseline ref** (probe_shapes2) | {ref['old']['bpb']:.5f} {_fmt_ci(ref['old']['bpb_ci'])} | {ref['old']['acc_pct']:.3f} (—) | "
      f"{ref['new']['bpb']:.5f} {_fmt_ci(ref['new']['bpb_ci'])} | {ref['new']['acc_pct']:.3f} (—) |")
    for name in ORDER:
        if name not in full:
            continue
        d = full[name]
        e = d["eval"]
        tag = "control (本次复跑)" if name == "control" else name
        A(f"| {tag} | {e['old']['bpb']:.5f} {_fmt_ci(e['old']['bpb_ci'])} | {e['old']['acc_pct']:.3f} {_fmt_ci(e['old']['acc_ci_pct'],3)} | "
          f"{e['new']['bpb']:.5f} {_fmt_ci(e['new']['bpb_ci'])} | {e['new']['acc_pct']:.3f} {_fmt_ci(e['new']['acc_ci_pct'],3)} |")
    A("")
    A("### B.1 与 control 的 paired Δ（同一批窗口索引重采样，n_boot=2000，seed 20261215）")
    A("")
    A("| variant | Δold bpb [95% CI] | Δnew bpb [95% CI] | Δold acc pp [95% CI] | Δnew acc pp [95% CI] |")
    A("|---|---|---|---|---|")
    for name in ORDER[1:]:
        if name not in full:
            continue
        p = full[name].get("paired_vs_control")
        if not p:
            A(f"| {name} | （待 paired：缺 control/窗口 npz） | | | |")
            continue
        A(f"| {name} | {_fmt_delta(p['old']['delta_bpb'])} | {_fmt_delta(p['new']['delta_bpb'])} | "
          f"{_fmt_delta(p['old']['delta_acc_pct'],3)} | {_fmt_delta(p['new']['delta_acc_pct'],3)} |")
    A("")
    A("`*` = 95% CI 不跨 0。Δacc 单位 pp（百分点）。")
    A("")
    A("### B.2 与 probe_shapes2 基线引用值的差（非配对，仅作对照）")
    A("")
    A("| variant | Δold bpb | Δold acc pp | Δnew bpb | Δnew acc pp | best val | train s (it/s) |")
    A("|---|---|---|---|---|---|---|")
    for name in ORDER:
        if name not in full:
            continue
        d = full[name]
        dv = d["delta_vs_ref"]
        it = d.get("train_seconds") and (15000.0 / d["train_seconds"])
        A(f"| {name} | {dv['old']['delta_bpb']:+.5f} | {dv['old']['delta_acc_pct']:+.3f} | {dv['new']['delta_bpb']:+.5f} | "
          f"{dv['new']['delta_acc_pct']:+.3f} | {d.get('best_val_loss')} @{d.get('best_step')} | {d.get('train_seconds')} ({it:.1f}) |")
    A("")
    A("### B.3 logit 幅度（val 前 8 batch；判断 softcap 是否真的削到）")
    A("")
    A("| variant | val mean std | max|raw logit| | max|centered| | frac |x|>cap |")
    A("|---|---|---|---|---|")
    for name in ORDER:
        if name not in full:
            continue
        s = full[name].get("logit_stats", {})
        A(f"| {name} | {s.get('val_std_mean')} | {s.get('val_maxabs_raw')} | {s.get('val_maxabs_centered')} | {s.get('frac_abs_gt_cap', '—')} |")
    A("")
    if "resscale" in full and full["resscale"].get("alphas"):
        A("### B.4 resscale 学到的残差门控 α（init=1.0）")
        A("")
        A("| key | value |")
        A("|---|---|")
        for k, v in full["resscale"]["alphas"].items():
            A(f"| {k} | {v} |")
        A("")

    # ---- §C smoke
    A("## C. smoke（300 步，仅验证代码/数值可跑，**不作结论**）")
    A("")
    if smoke:
        A("| variant | best val @300 | old bpb | new bpb | paired Δold bpb vs smoke-control | paired Δnew bpb |")
        A("|---|---|---|---|---|---|")
        for name in ORDER:
            if name not in smoke:
                continue
            d = smoke[name]
            e = d["eval"]
            p = d.get("paired_vs_control")
            po = f"{p['old']['delta_bpb']['point']:+.5f} {_fmt_ci(p['old']['delta_bpb']['ci95'],5)}" if p else "—"
            pn = f"{p['new']['delta_bpb']['point']:+.5f} {_fmt_ci(p['new']['delta_bpb']['ci95'],5)}" if p else "—"
            A(f"| {name} | {d.get('best_val_loss')} | {e['old']['bpb']:.5f} | {e['new']['bpb']:.5f} | {po} | {pn} |")
        A("")
        smk = [n for n in ORDER if n in smoke]
        bv = [smoke[n].get("best_val_loss") for n in smk if smoke[n].get("best_val_loss") is not None]
        A(f"- smoke 共 {len(smk)} 个变体（{', '.join(smk)}）；300 步 best val loss {min(bv):.4f}–{max(bv):.4f} 几乎重合，"
          "只说明改动可训练、无 shape/dtype/NaN 问题；300 步时 val |logit| 只有 ~2.1，softcap 远未触发（softcap10 的 frac|x|>cap=0）。")
        miss = [n for n in ORDER if n not in smoke]
        if miss:
            A(f"- 未单独 smoke：{', '.join(miss)}（softcap30 与 softcap10 共用 `arch_logits` 同一分支，仅 cap=30；恢复 GPU 时随全量首次运行核验）。")
        A("- control smoke 中 `eval_full` 与 `eval_bpe.eval_stream` 交叉核对 old/new 的 bpb/CI/acc/sigma **逐位一致**（`arch_smoke_control.json::eval.*.xcheck_eval_stream.match=true`）。")
    else:
        A("- （无 smoke JSON）")
    A("")

    # ---- §D 部署代价
    A("## D. 部署代价（若收益足够才实施；详见 `arch_design.md`）")
    A("")
    A("| variant | RTL 改动 | 新 LUT/常量 ROM | wrom / BRAM | 导出链 | 量级 |")
    A("|---|---|---|---|---|---|")
    for name in ORDER:
        dc = (full.get(name) or smoke.get(name) or {}).get("deploy_cost")
        if not dc:
            continue
        A(f"| {name} | {dc['rtl_change']} | {dc['new_rom_lut']} | {dc['bram_wrom']} | {dc['export_chain']} | {dc['effort']} |")
    A("")
    pending = [n for n in ORDER if n not in full]
    if pending:
        A(f"**尚未完成全量的变体**：{', '.join(pending)}（跑完后重跑本脚本即可补全）。")
        A("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix-pairs", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    do_all = not (a.fix_pairs or a.summary)
    if a.fix_pairs or do_all:
        fix_pairs(verbose=True)
    if a.summary or do_all:
        txt = build_summary()
        SUMMARY.write_text(txt, encoding="utf-8")
        print(f"[summary] wrote {SUMMARY.relative_to(ROOT).as_posix()} ({len(txt)} chars)")


if __name__ == "__main__":
    main()
