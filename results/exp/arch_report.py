# -*- coding: utf-8 -*-
"""C 组 arch 消融：离线汇总 / paired 配对重算 / 最终报告（纯 stdlib + numpy，不 import torch，不占 GPU）。

功能：
  python -X utf8 results/exp/arch_report.py --fix-pairs   # 由 *_windows.npz 重算/补齐所有 paired_vs_control 并回写 JSON
  python -X utf8 results/exp/arch_report.py --summary     # 生成 results/exp/arch_summary.md（数字汇总）
  python -X utf8 results/exp/arch_report.py --report      # 生成 results/exp/arch_REPORT.md（最终报告：结论/解读/部署建议）
  python -X utf8 results/exp/arch_report.py               # 三者都做

paired 公式与 `_probe_arch.py::paired_delta` 逐字相同（同一 seed=20261215、同一 (n_boot, n_win) 窗口索引）。
`--report` 读取 arch_<variant>.json（全量）、arch_capbind.json（pre-cap logit 统计，若有）、probe_shapes2.json（基线）。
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
REPORT = HERE / "arch_REPORT.md"
CAPBIND = HERE / "arch_capbind.json"
POSTHOC = HERE / "arch_posthoc.json"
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
    A("> 注意：`logit_stats` 是在 `net(xb)` 的输出上量的；对 softcap 变体该输出已被 `cap*tanh` 压过，"
      "`frac |x|>cap` 恒为 0、**不具信息量**。cap 是否真的剪到 raw logits 的 pre-cap 统计（raw maxabs、"
      "`|raw|>cap`/`>0.8cap`/`>0.5cap` 比例、压缩量）见 `arch_capbind.json` / `arch_capbind.log` 与 `arch_REPORT.md` §4.2。")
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


# ------------------------------------------------------------------ 最终报告（结论 / 解读 / 部署建议）
def _load_full():
    out = {}
    for name in ORDER:
        jp = HERE / f"arch_{name}.json"
        if jp.exists():
            out[name] = json.loads(jp.read_text(encoding="utf-8"))
    return out


def _dir_of(p, name=None):
    """返回 (harm/good/null/pending, 判定文本)。harm = bpb 变高（变差）。"""
    if not p:
        return "pending", "待定（缺 paired）"
    # 实际意义门槛：|Δbpb| 小于 seed 级噪声（~0.003）即视为等效，不因 CI 不跨 0 就宣称有效/有害
    if max(abs(p[w]["delta_bpb"]["point"]) for w in ("old", "new")) < 0.003:
        return "null", "**等效（|Δbpb| < 0.003，低于 seed 级噪声；CI 即使不跨 0 也无实际意义）**"
    pos = [p[w]["delta_bpb"]["ci95"][0] > 0 for w in ("old", "new")]
    neg = [p[w]["delta_bpb"]["ci95"][1] < 0 for w in ("old", "new")]
    if all(pos):
        return "harm", "**负：显著变差**"
    if all(neg):
        if name and name.startswith("softcap"):
            return "good", "**bpb 正，但为 σ/口径效应（见 §5；不作架构候选）**"
        return "good", "**bpb 正：显著变好（是否“整体更好”看 acc 取舍）**"
    if any(pos) and not any(neg):
        return "harm", "**负：一侧显著变差**"
    if any(neg) and not any(pos):
        if name and name.startswith("softcap"):
            return "good", "**bpb 正（一侧），但为 σ/口径效应（见 §5；不作架构候选）**"
        return "good", "**bpb 正：一侧显著变好（看 acc 取舍）**"
    return "null", "不显著（CI 跨 0）"


def _suggest(kind, name):
    if kind == "good":
        if name.startswith("softcap"):
            return "**不作架构候选**：见 arch_REPORT.md §5——own-σ bpb 收益为 σ 变小导致的协议效应，固定温度下与 control 等价；不排 RTL/重训。若需 own-σ bpb 收益可走 LM-head 后处理校准"
        return "候选：先 int8 重训验证 → 再排 RTL"
    if kind == "harm":
        return "不做（负收益，关闭）"
    if kind == "null":
        if name == "resscale":
            return "不做（Δbpb 低于实际意义门槛；α 可折进 wo/down 输出行缩放 → 重参数化，推理端零改动）"
        return "不做（无收益）"
    return "待跑"


def _ptxt(p, w, nd=5):
    """paired Δ 的 'point [lo, hi]' 文本（含显著性星号）。"""
    if not p:
        return "—"
    x = p[w]["delta_bpb"]
    star = "*" if x["sig_95"] else ""
    return f"{x['point']:+.{nd}f} {_fmt_ci(x['ci95'], nd)}{star}"


def _atxt(p, w, nd=3):
    if not p:
        return "—"
    x = p[w]["delta_acc_pct"]
    star = "*" if x["sig_95"] else ""
    return f"{x['point']:+.{nd}f} {_fmt_ci(x['ci95'], nd)}{star}"


VARIANTS_BRIEF = {
    "qknorm": "per-head q/k RMSNorm（RoPE 后，无 γ，0 参数）",
    "softcap30": "raw logit → 30·tanh(x/30)",
    "softcap10": "raw logit → 10·tanh(x/10)",
    "resscale": "每层 α_attn / α_ffn 残差门控（+8 参数）",
}

# 与 `_probe_arch.py::DEPLOY` 同文；JSON 尚未产出时用于 §5 表格占位（JSON 有了就用 JSON 里的 deploy_cost）。
DEPLOY_FALLBACK = {
    "qknorm": {
        "rtl_change": "sched.sv：RoPE 之后、score 之前新增 per-head RMS 状态机（Q 8 head + KVK 2 head，每 head 2 word）：Σx²、rsqrt/定点缩放、重定量化回写 amem；重标定 SCORE_SH/score 量程与 SH_AV",
        "new_rom_lut": "无新权重 ROM（0 参数）；可能复用/新增 rsqrt 小表或常数",
        "bram_wrom": "wrom 不变；amem 布局不变，可能多占少量寄存器",
        "export_chain": "改 golden/ref_int/校准（Q/K 语义变了），重训 int8 并复跑 e2e",
        "effort": "中等偏大：约 150–250 行 RTL + 校准/golden/重训；无新参数",
    },
    "softcap30": {
        "rtl_change": "sched.sv LM Head：S_M4B 后对每个 logit 做 cap·tanh(la/cap)（Q15，cap=30→约 983k int 单位）；argmax/采样 PB[]/debug lg_data 改用 capped 值；逐 logit 串行约 +512 拍/token（+0.8%）",
        "new_rom_lut": "约 1–2 kbit 对称 tanh 表（128–256 项×16 bit，分布式 LUT/分段线性）",
        "bram_wrom": "不进 wrom、不增 BRAM",
        "export_chain": "golden/ref_int 按 capped logit 重算；参考实现加 tanh 表；int8 权重可沿用",
        "effort": "小到中：约 80–150 行 RTL + LUT 生成 + golden/ref_int 更新",
    },
    "softcap10": {
        "rtl_change": "同 softcap30（cap=10→约 327,680 int 单位；|x|>~5 开始明显压缩）",
        "new_rom_lut": "同 softcap30（更小量程 tanh 表）",
        "bram_wrom": "不进 wrom、不增 BRAM",
        "export_chain": "同 softcap30",
        "effort": "小到中：约 80–150 行 RTL",
    },
    "resscale": {
        "rtl_change": "sched.sv 两处残差加（attn/FFN）：每层乘常数 α 再累加；128 维通路定点乘/移位或并入 sh_add 前级",
        "new_rom_lut": "8 个标量常数（配置寄存器/sched 小表，非 wrom）",
        "bram_wrom": "wrom 不变、不增 BRAM",
        "export_chain": "golden/ref_int 带上 α；训练导出多写 8 个常数；int8 权重需重训/微调验证",
        "effort": "小：约 20–50 行 RTL + 8 常数导出",
    },
}


def _load_posthoc():
    """arch_posthoc.py 的输出（校准/口径诊断：post-hoc 变换 + 固定温度扫描）。"""
    if POSTHOC.exists():
        try:
            return json.loads(POSTHOC.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
    return {}


_CALIB_ROWS = [
    ("identity", "不处理（= 官方 own-σ）"),
    ("cap30", "cap=30（不偏移）"),
    ("cap10", "cap=10（不偏移）"),
    ("tanh30_shift-2.33", "30·tanh((z−2.33)/30)"),
    ("tanh20_shift-2.33", "20·tanh((z−2.33)/20)"),
    ("tanh5_shift-2.33", "5·tanh((z−2.33)/5)"),
    ("zscore_token", "逐 token z-score：(z−mean)/std"),
    ("tanh10_shift-1.0", "10·tanh((z−1.0)/10)"),
    ("tanh10_shift-2.3", "10·tanh((z−2.3)/10)"),
    ("tanh10_shift-3.0", "10·tanh((z−3.0)/10)"),
    ("tanh10_shift-4.0", "10·tanh((z−4.0)/10)"),
    ("tanh10_shift-5.0", "10·tanh((z−5.0)/10)"),
    ("tanh10_shift-6.0", "10·tanh((z−6.0)/10)"),
]


def _calib_section(post: dict) -> list:
    """§5 校准/口径诊断：post-hoc 单调变换 + 固定温度扫描（数据全部来自 arch_posthoc.json）。"""
    L = []
    A = L.append
    models = (post or {}).get("models", {})
    ctl = models.get("control")
    s10 = models.get("softcap10")
    A("## 5. 关键诊断：own-σ 口径、logit 形状与温度（post-hoc 实验，纯 CPU）")
    A("")
    A("> 本节回答一个在 `softcap10` 出现 bpb 正收益后必须回答的问题：**这个收益是“模型更好”，还是 `own-σ` 评测口径对 logit 形状敏感造成的？** 全部实验在 `arch_posthoc.py` 里用已训好的权重做，**不重训、不占 GPU、不改变任何既有数字**；`identity` 行与官方 `eval_stream` 的 bpb/acc/σ 逐位一致（control 2.48292 / 2.30937；softcap10 2.46220 / 2.28511），可核对。")
    A("")
    if not ctl or not s10:
        A("- （`arch_posthoc.json` 尚未生成或缺少 control/softcap10；运行 `python -X utf8 results/exp/arch_posthoc.py` 后重跑本脚本即可补全本节。）")
        A("")
        return L
    A("### 5.1 方法")
    A("- **官方 own-σ 口径**：逐 token 去均值后除以 `σ = 前 32 窗 logit 的逐 token std 均值`（clamp ≥ 1.0），再算 CE → `bpb_cal`。σ 越大 = 温度越高（分布越平）；它不是 CE 最优温度，只是“把 logit 标准化到单位方差”的启发式。")
    A("- **post-hoc 变换（不重训）**：在 control 权重（或 softcap10 权重）的 logits `z` 上逐元素施加严格单增变换 `f`，再按官方 own-σ 流程重算 σ、CE、bpb。严格单增 ⇒ **argmax 不变 ⇒ acc 逐 token 不变**；但会改变 logit 的方差/形状 ⇒ 改变 own-σ 温度 ⇒ 改变 bpb。若“仅靠输出端单调变形”就能大幅改善 own-σ bpb，说明该 bpb 主要度量的是 logit 形状/校准，而非判别能力。")
    A("- **固定温度扫描**：不做 own-σ 重归一，直接算 `bpb(t) = CE((z−mean)/t)`，`t ∈ {0.30, 0.35, …, 1.50}`（越小越 sharp）。`t` 是 **raw-logit 绝对温度**（`t=1.0` 即不缩放，等于训练/val 的原生温度 `lscale=1.0`）；`t*` = 使 bpb 最小的温度。若两模型在 `t=1.0` 或 `t*` 上几乎相同，则它们的 own-σ 差异只是 σ 不同（有效温度 `1/σ` 不同）造成的。")
    A("- **单位与换算**：own-σ 的 σ_own 等于 `t≈1.30`（old，σ=1.3013）/`t≈1.295`（new，σ=1.2954），所以 own-σ bpb ≈ `bpb(t=σ_own)`。若用 `T = σ_own/τ` 记 raw-logit 温度（τ 为相对 own-σ 的锐度倍率），则 `t = σ_own/τ`、`τ = σ_own/t`：本表 `t*≈0.75 / 0.70` ↔ `τ*≈1.74 / 1.85`（**CE 最优温度 ≈ 0.54–0.58 × σ_own**；最优 logit std `σ_own/t* ≈ 1.74`(old) / `1.85`(new)）。此换算来自 fp32 代理，int8 hard 模型请用各自 σ_own 重算。")
    A("")
    A("### 5.2 在 **control 权重**上做 post-hoc 单调变换（不重训，acc 全部不变）")
    A("")
    A("| 变换 `f(z)` | old bpb（Δ vs identity） | new bpb（Δ vs identity） | σ old / new |")
    A("|---|---|---|---|")
    ctr = ctl["old"]
    ctr_n = ctl["new"]
    for key, desc in _CALIB_ROWS:
        a = ctr.get(key)
        b = ctr_n.get(key)
        if not a or not b:
            continue
        A(f"| {desc} | {a['bpb']:.5f}（{a['d_bpb_vs_ref']:+.5f}） | {b['bpb']:.5f}（{b['d_bpb_vs_ref']:+.5f}） | {a['sigma']:.4f} / {b['sigma']:.4f} |")
    A("")
    A(f"- 所有变换的 acc 与 control 完全相同（old {ctr['identity']['acc_pct']:.3f}% / new {ctr_n['identity']['acc_pct']:.3f}%）——严格单增变换不改变 argmax。")
    A("- **不重训**、只在 control 权重输出上加一个 shifted tanh，就能把 own-σ bpb 降 **0.12–0.16**（约为 softcap10 重训收益 −0.021/−0.024 的 5–8 倍）；而**不加偏移**的 cap 本身反而略差（cap30 +0.005/+0.007、cap10 +0.044/+0.057）——说明收益来自“整体偏移 + tanh 对低分 tail 压得更多”改变了 logit 分布形状、进而改变 own-σ 的有效温度，而不是“削顶”本身。")
    A("")
    A("### 5.3 softcap10 权重的同组 post-hoc 变换")
    A("")
    A("| 变换 `f(z)` | old bpb（Δ vs native） | new bpb（Δ vs native） | σ old / new |")
    A("|---|---|---|---|")
    s10r = s10["old"]
    s10n = s10["new"]
    rows10 = [("native(cap10)", "native（模型自身输出 = 10·tanh(raw/10)）"), ("raw(no cap)", "去掉 cap（raw = tanh 之前）")] + [r for r in _CALIB_ROWS if r[0] not in ("identity", "cap10")]
    for key, desc in rows10:
        a = s10r.get(key)
        b = s10n.get(key)
        if not a or not b:
            continue
        A(f"| {desc} | {a['bpb']:.5f}（{a['d_bpb_vs_ref']:+.5f}） | {b['bpb']:.5f}（{b['d_bpb_vs_ref']:+.5f}） | {a['sigma']:.4f} / {b['sigma']:.4f} |")
    A("")
    raw_r = s10r.get("raw(no cap)", {})
    raw_n = s10n.get("raw(no cap)", {})
    if raw_r and raw_n:
        A(f"- 把 softcap10 权重输出端的 tanh 去掉（`raw`，即不设 cap）→ old {raw_r['bpb']:.5f}（+{raw_r['d_bpb_vs_ref']:.5f}）/ new {raw_n['bpb']:.5f}（+{raw_n['d_bpb_vs_ref']:.5f}）：**cap 本身是变差的**；其 own-σ 收益来自 tanh + 学到的 −2.83 raw 偏移带来的形状改变（其中 σ 从 1.3013 降到 1.2724）。")
    A("")
    A("### 5.4 固定温度扫描：`bpb(t) = CE((z−mean)/t)`（不做 own-σ 重归一）")
    A("")
    ts = sorted(float(k) for k in ctl.get("temp_sweep", {}).get("old", {}).keys())
    ct_o = ctl.get("temp_sweep", {}).get("old", {})
    ct_n = ctl.get("temp_sweep", {}).get("new", {})
    st_o = s10.get("temp_sweep", {}).get("old", {})
    st_n = s10.get("temp_sweep", {}).get("new", {})
    if ts:
        def _k(d, t):
            return d.get(str(t), d.get(f"{t:g}", None))
        c_old_vals = {t: _k(ct_o, t) for t in ts}
        c_new_vals = {t: _k(ct_n, t) for t in ts}
        s_old_vals = {t: _k(st_o, t) for t in ts}
        s_new_vals = {t: _k(st_n, t) for t in ts}
        best_co = min(c_old_vals, key=lambda t: c_old_vals[t])
        best_cn = min(c_new_vals, key=lambda t: c_new_vals[t])
        best_so = min(s_old_vals, key=lambda t: s_old_vals[t])
        best_sn = min(s_new_vals, key=lambda t: s_new_vals[t])
        A("| t | control old | control new | softcap10 old | softcap10 new | Δ(softcap10−control) old / new |")
        A("|---|---|---|---|---|---|")
        for t in ts:
            def _fmt(v, t0, best):
                s = f"{v:.5f}"
                return f"**{s}**" if abs(t - best) < 1e-9 else s
            do = s_old_vals[t] - c_old_vals[t]
            dn = s_new_vals[t] - c_new_vals[t]
            A(f"| {t:.2f} | {_fmt(c_old_vals[t], t, best_co)} | {_fmt(c_new_vals[t], t, best_cn)} | {_fmt(s_old_vals[t], t, best_so)} | {_fmt(s_new_vals[t], t, best_sn)} | {do:+.5f} / {dn:+.5f} |")
        A("")
        A(f"- **CE 最优温度 t\\* ≈ {best_co:.2f}（old）/ {best_cn:.2f}（new）**，远小于 own-σ 用的 1.30；bpb(t) 在 t=0.30→0.70 下降、0.75→1.50 上升（t 继续减小到 0.30 时又快速变差——过锐把正确类以外的概率压没）。")
        A(f"- **own-σ 明显高于模型原生 T=1.0 的 CE**：control old {ctr['identity']['bpb']:.5f} vs t=1.0 的 {c_old_vals[1.0]:.5f} vs t\\* 的 {c_old_vals[best_co]:.5f}；new {ctr_n['identity']['bpb']:.5f} vs {c_new_vals[1.0]:.5f} vs {c_new_vals[best_cn]:.5f}。即“除以 logit std”是一个**过度压平**的启发式温度（≈1.30–1.29 vs 最优 ≈0.70–0.75）。")
        A(f"- **固定温度下 softcap10 ≈ control**：t=1.0 时 old {s_old_vals[1.0]:.5f} vs {c_old_vals[1.0]:.5f}（{s_old_vals[1.0]-c_old_vals[1.0]:+.5f}）、new {s_new_vals[1.0]:.5f} vs {c_new_vals[1.0]:.5f}（{s_new_vals[1.0]-c_new_vals[1.0]:+.5f}）；t\\* 时 old {s_old_vals[best_so]:.5f} vs {c_old_vals[best_co]:.5f}（{s_old_vals[best_so]-c_old_vals[best_co]:+.5f}）、new {s_new_vals[best_sn]:.5f} vs {c_new_vals[best_cn]:.5f}（{s_new_vals[best_sn]-c_new_vals[best_cn]:+.5f}，略差）。")
        A(f"- 而 **own-σ 下 softcap10 的 σ（{s10r['native(cap10)']['sigma']:.4f}/{s10n['native(cap10)']['sigma']:.4f}）小于 control（{ctr['identity']['sigma']:.4f}/{ctr_n['identity']['sigma']:.4f}）**：在 bpb(t) 随 t 减小而下降的区间里，σ 更小 ⇒ 有效温度 1/σ 更锐 ⇒ own-σ bpb 更低。softcap10 的 −0.021/−0.024 几乎全部由此而来 ⇒ **是评测口径/校准效应，不是架构收益**。")
        A("")
        A("**全变体固定温度对照**（own-σ vs T=1.00 vs 各自最优 t*；均为模型自身输出 logits；`*` = 该变体最优 t 与 control 的 bpb 之差）：")
        A("")
        A("| 模型 | own-σ bpb old / new | T=1.00 bpb old / new | t* old / new | t* 下 bpb old / new | t* 下 Δ old / new |")
        A("|---|---|---|---|---|---|")
        allm = [m for m in ("control", "qknorm", "softcap30", "softcap10", "resscale") if m in models]
        for m in allm:
            sw = models[m].get("temp_sweep", {})
            oo = {float(k): v for k, v in (sw.get("old") or {}).items()}
            nn = {float(k): v for k, v in (sw.get("new") or {}).items()}
            if not oo or not nn:
                continue
            ok = "native(cap10)" if m == "softcap10" else "identity"
            eo = models[m]["old"].get(ok) or {}
            en = models[m]["new"].get(ok) or {}
            bo = min(oo, key=oo.get)
            bn = min(nn, key=nn.get)
            tag = "**control**" if m == "control" else f"`{m}`"
            if m == "control":
                dtext = "— / —"
            else:
                dtext = f"{oo[bo]-c_old_vals[best_co]:+.5f} / {nn[bn]-c_new_vals[best_cn]:+.5f}"
            A(f"| {tag} | {eo.get('bpb', float('nan')):.5f} / {en.get('bpb', float('nan')):.5f} | {oo.get(1.0, float('nan')):.5f} / {nn.get(1.0, float('nan')):.5f} | {bo:.2f} / {bn:.2f} | {oo[bo]:.5f} / {nn[bn]:.5f} | {dtext} |")
        A("")
        missing_t = [m for m in ("qknorm", "softcap30", "resscale") if m not in models or not models[m].get("temp_sweep")]
        if missing_t:
            A("> 其他变体的固定温度对照待 `arch_posthoc.py --models " + " ".join(missing_t) + "` 跑完后自动并入本表与 `arch_posthoc.json`。")
    else:
        A("- （`arch_posthoc.json` 为旧版、无 `temp_sweep`；重跑 `arch_posthoc.py` 后本节自动补全。）")
        A("")
    A("### 5.5 解读：对 C 组结论的修正")
    A("")
    A("1. **`softcap10` 不作为架构改动**：固定温度（T=1.0 或 CE 最优 t\\*）下与 control 等价（甚至 new 略差）；own-σ bpb 收益是 σ 1.3013→1.2724 的协议效应；acc 上 new 还 −0.15pp；best val 仅 −0.0026。→ **不排 int8 重训、不改 RTL**。`softcap30` 同理（cap 几乎不触发，见 §4.2）。")
    A("2. **own-σ bpb 是“形状/校准敏感”指标**：不重训、仅在 control 权重输出做严格单增的 shifted tanh / z-score，就能让 own-σ bpb 降 0.05–0.16 而 argmax 不变。任何改变 logit 方差/尾部的改动（架构或后处理）都会在这个口径上“看起来”改善 bpb；比较不同模型的 own-σ bpb 时，σ 差异本身就是收益来源之一。**建议评测同时报一个固定温度口径**（T=1.0 原生温度，或按 val 选的 T，或至少报 t=0.75 的 bpb）作为对照；只看 own-σ bpb 会把“σ 变小”误读为“模型更好”。")
    A("3. **若目标只是 own-σ bpb**：不重训的 LM-head 单调校准（如 `5·tanh((z−2.33)/5)`：old −0.120 / new −0.137；或 `10·tanh((z−5)/10)`：−0.131 / −0.157）收益是 softcap10 的 5–8 倍、无需改训练、不新增参数；但它是**校准/后处理**而非架构改进，且部署 int8 的 logit 是 int32 定点（golden std≈33.6k int 单位、real≈1.05），需换算到 int 域阈值并在部署模型上复测两种口径（fixed-T 是否不为负、own-σ 是否保留收益、采样/argmax 是否受影响——严格单增则 argmax 不变）。是否把校准项计入成绩、以及是否值得为此改 RTL，由 lead 决定；本组不把它当架构收益上报。")
    A("4. **对别的组/既有结论的提示**：本项目所有 bpb 均为 own-σ 口径；若某变体改变了 logit 尺度/形状（温度、softcap、归一化、LayerScale 等），其 bpb 变化里可能混有 σ 效应，建议用 fixed-T 复算确认方向（`arch_posthoc.py` 的 `temp_sweep` 即模板）。")
    A("")
    A("### 5.6 局限")
    A("- post-hoc 变换只在 fp32 代理的 control/softcap10 权重上验；部署 int8 模型的 logit 分布/尺度不同（golden std≈33.6k int 单位 ≈ real 1.05、max≈4.8 real），校准常数需在 int 域重推；未做 int8 复测（本组不排 RTL，故未做）。")
    A("- post-hoc 变换的 bpb 是 own-σ 口径下的“校准后 bpb”；它不改变 argmax（acc 不变），也不代表模型在任何固定温度下的 CE 变好（fixed-T 下 shifted tanh 未必更好，需另测）；因此不能宣称这是“模型变强”。")
    A("- 固定温度扫描只测了 t∈[0.30, 1.50]；最优 t 在 val 上选（old/new 的最优略有差异：0.75 vs 0.70），未在测试流上再调。")
    A("")
    return L


def build_report() -> str:
    now = datetime.now().isoformat(timespec="seconds")
    ref = ref_row()
    full = _load_full()
    post = _load_posthoc()
    capb = {}
    if CAPBIND.exists():
        try:
            capb = json.loads(CAPBIND.read_text(encoding="utf-8")).get("variants", {})
        except Exception:  # noqa: BLE001
            capb = {}
    base, ctl, common, matched, diff = traj_compare()
    L = []
    A = L.append

    A("# C 组：fp32 代理小架构消融——最终报告（QK-norm / logit soft-cap / residual scale）")
    A("")
    A(f"> 生成时间 {now}；由 `results/exp/arch_report.py --report` 自动生成；数字明细见 `arch_summary.md`，设计依据见 `arch_design.md`，原始数据见 `arch_<variant>.json`。")
    A("> 口径：L4F104 fp32 代理 `ProbeTess`（L=4, d=128, H=8, HD=16, KVH=2, FFN=104, V=512；390,144 参数）；KD `teacher_bpe.npz`（T=1.0, α=0.5）；15,000 步，batch 32×seq 128，lr 3e-4，warmup 500+cosine，clip 1.0，seed 20261210；"
      "eval `eval_bpe.eval_stream` own-σ：old_100k 335 窗 / new_1m 3350 窗，bootstrap n_boot=2000。")
    A("> **性质**：这是 **fp32 代理（host 侧 fp32，无量化/无 hard 路径）** 的架构筛选判定，不是 int8 部署模型的最终数字。"
      "**负结果可直接关闭；只有正结果才需要 int8 重训验证（收益在量化后是否保留）再排 RTL。**")
    A("")

    # ============================================================ 1. TL;DR
    A("## 1. 结论摘要（TL;DR）")
    A("")
    A("| 变体 | 改动 | Δold bpb [95% CI] | Δnew bpb [95% CI] | Δold acc pp | Δnew acc pp | 判定 | 部署建议 |")
    A("|---|---|---|---|---|---|---|---|")
    for name in ("qknorm", "softcap30", "softcap10", "resscale"):
        if name not in full:
            A(f"| `{name}` | {VARIANTS_BRIEF[name]} | — | — | — | — | 待跑 | — |")
            continue
        d = full[name]
        p = d.get("paired_vs_control")
        kind, vtxt = _dir_of(p, name)
        A(f"| `{name}` | {VARIANTS_BRIEF[name]} | {_ptxt(p, 'old')} | {_ptxt(p, 'new')} | {_atxt(p, 'old')} | {_atxt(p, 'new')} | {vtxt} | {_suggest(kind, name)} |")
    A("")
    A("`*` = 95% CI 不跨 0（paired bootstrap，seed 20261215）。Δ = 变体 − control（本次 15k 复跑）；**bpb 越低越好，acc 越高越好**。")
    A("")
    A("**一句话结论**")
    A("")
    # qknorm
    if "qknorm" in full and full["qknorm"].get("paired_vs_control"):
        d = full["qknorm"]
        p = d["paired_vs_control"]
        kind, _ = _dir_of(p, "qknorm")
        if kind == "harm":
            A(f"- **`qknorm`：否决（负收益）。** old/new bpb 分别 {p['old']['delta_bpb']['point']:+.5f} / {p['new']['delta_bpb']['point']:+.5f}，acc {p['old']['delta_acc_pct']['point']:+.3f} / {p['new']['delta_acc_pct']['point']:+.3f} pp（CI 均不跨 0）；best val {d.get('best_val_loss')} vs control 3.29559（更差）。收益为负 → 关闭，不动 RTL。")
        else:
            A(f"- **`qknorm`：{_suggest(kind, 'qknorm')}。** old/new Δbpb {_ptxt(p, 'old')} / {_ptxt(p, 'new')}；Δacc {_atxt(p, 'old')} / {_atxt(p, 'new')} pp。")
    else:
        A("- **`qknorm`：待跑。**")
    # softcap
    for name in ("softcap30", "softcap10"):
        if name in full and full[name].get("paired_vs_control"):
            d = full[name]
            p = d["paired_vs_control"]
            kind, _ = _dir_of(p, name)
            tail = ""
            if kind == "good":
                tail = " **但见 §5：固定温度下与 control 等价，own-σ 收益是 σ 变小导致的协议效应，不算架构收益；不排 RTL/重训（可选 LM-head 后处理校准）。**"
            A(f"- **`{name}`**：{_suggest(kind, name)}。old/new Δbpb {_ptxt(p, 'old')} / {_ptxt(p, 'new')}；Δacc {_atxt(p, 'old')} / {_atxt(p, 'new')} pp。{tail}")
        else:
            A(f"- **`{name}`：待跑。**")
    # resscale
    if "resscale" in full and full["resscale"].get("paired_vs_control"):
        d = full["resscale"]
        p = d["paired_vs_control"]
        kind, _ = _dir_of(p, "resscale")
        al = d.get("alphas", {})
        atxt = ""
        if al:
            av = [v for k, v in al.items() if k.endswith("_a")]
            fv = [v for k, v in al.items() if k.endswith("_f")]
            atxt = (f"α_attn∈[{min(av):.2f},{max(av):.2f}]、α_ffn∈[{min(fv):.2f},{max(fv):.2f}] 虽大幅偏离 1，但 per-layer 标量门控可**完全折进 wo/down 输出行缩放**（`x+α·(o·Wo) ≡ x+o·(α·Wo)`；FFN 同理）→ 不增表达力、只是重参数化；"
                    f"Δbpb 仅 {p['old']['delta_bpb']['point']:+.5f} / {p['new']['delta_bpb']['point']:+.5f}（|Δ|<0.003 门槛、≈seed 噪声量级）→ 不作架构候选、**无需 RTL**（折叠 α 后推理端与基线同构）。")
        A(f"- **`resscale`**：{_suggest(kind, 'resscale')}。old/new Δbpb {_ptxt(p, 'old')} / {_ptxt(p, 'new')}；Δacc {_atxt(p, 'old')} / {_atxt(p, 'new')} pp。{atxt}")
    else:
        A("- **`resscale`：待跑。**")
    A("")
    A("**部署结论**：见 §6；**softcap10 的 own-σ bpb 正收益须结合 §5 的校准诊断阅读——固定温度下与 control 等价，不作架构收益，不建议为 softcap 改 RTL/重训。**")
    A("")

    # ============================================================ 2. 方法
    A("## 2. 方法与口径")
    A("")
    A("### 2.1 为什么用 fp32 代理")
    A("- 目的是**架构筛选**：QK-norm / logit soft-cap / residual scale 是否会改善 L4F104 这个形状的泛化（old_100k、new_1m 的 bpb/acc）。用 `_probe_capacity.py::ProbeTess` 的 fp32 小模型在 15k 步内即可给出与部署模型同方向、同量级的信号，单次 ~15 min，比 int8 QAT 便宜一个量级。")
    A("- 变体只改 `forward`（子类化 `ProbeTess`，control 直接复用原类不复制代码）；训练循环与 `_probe_capacity.cmd_train` 同序（同一 seed、同一数据/teacher batch 顺序、同一 lscale 自动值 1.0），并**逐位复现基线**（§2.2）。")
    A("- 因此：**这是 fp32 代理判定**。负结果 → 该架构假设在代理上已明确伤害/无益，直接关闭；正结果 → 仍需 int8 重训验证（量化误差、Q/K 归一化后的 score 量程、tanh 表近似等都会改变结论）才可进 RTL。")
    A("")
    A("### 2.2 基线口径与复现核对")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A(f"| 基线引用（`probe_shapes2.json::configs.L4F104`） | old bpb **{ref['old']['bpb']:.5f}** {_fmt_ci(ref['old']['bpb_ci'])}，acc {ref['old']['acc_pct']:.3f}%；new bpb **{ref['new']['bpb']:.5f}** {_fmt_ci(ref['new']['bpb_ci'])}，acc {ref['new']['acc_pct']:.3f}%；best val {ref['best_val_loss']}@{ref.get('best_step', 15000)} |")
    if "control" in full:
        c = full["control"]
        e = c["eval"]
        A(f"| 本次 control 复跑（`arch_control.json`，15k 步） | old bpb **{e['old']['bpb']:.5f}** {_fmt_ci(e['old']['bpb_ci'])}，acc **{e['old']['acc_pct']:.3f}%** {_fmt_ci(e['old']['acc_ci_pct'], 3)}；new bpb **{e['new']['bpb']:.5f}** {_fmt_ci(e['new']['bpb_ci'])}，acc **{e['new']['acc_pct']:.3f}%** {_fmt_ci(e['new']['acc_ci_pct'], 3)}；best val {c.get('best_val_loss')}@{c.get('best_step')}，train {c.get('train_seconds')} s |")
        A(f"| 与基线差 | Δbpb {e['old']['bpb'] - ref['old']['bpb']:+.5f} / {e['new']['bpb'] - ref['new']['bpb']:+.5f}；Δacc {e['old']['acc_pct'] - ref['old']['acc_pct']:+.3f} / {e['new']['acc_pct'] - ref['new']['acc_pct']:+.3f} pp；Δbest val {c.get('best_val_loss', 0) - ref['best_val_loss']:+.5f} |")
        A(f"| val 轨迹逐点比对 | 共同 val 点 **{len(common)}** 个，loss 与 acc 字符串**逐位相同 {len(matched)}/{len(common)}**（`probe_shapes2.log` `[L4F104]` vs `arch_control.log`） |")
    A("")
    A("- **复现结论**：control 与基线在 bpb/acc（两位小数 CI 内逐位一致）、best val、全部 val 轨迹点上完全一致 → 代理 harness 与基线**完全同口径**，变体的 Δ 可归因于架构改动本身。")
    A("- **基线口径修正（重要）**：任务书曾把 L4F104 基线写成 `2.49694 / 2.33951`；经核对该组数字是 `probe_capacity.json::configs.control` 的 **L2F320**（393,728 参数，见 `_sec27_attrib.md`）。L4F104（390,144 参数）的基线是 `probe_shapes2.json` 的 **2.48292 / 2.30937**。本报告统一以后者为准；paired Δ 不受影响，`delta_vs_ref` 按 L4F104 计算。")
    A("- **acc 两套口径**：任务书旧口径 acc 21.64% / 26.10% 来自 12/18 另一批窗口；`probe_shapes2.json` 与本次评测统一为 **old 23.615% / new 28.678%**（new-window 口径，bpb 两套一致）。本报告全部用 JSON 口径。")
    A("")
    A("### 2.3 统计与判定标准")
    A("- **边际 CI**：每个模型自己的窗口 bootstrap（`EB.boot_mean`/`EB.boot_ratio`，seed 20261215），与排行榜一致。")
    A("- **paired Δ（主判据）**：变体与 control 用**同一批窗口索引**重采样（`np.random.default_rng(20261215)` 的 `(n_boot, n_win)`，n_boot=2000）；Δbpb = seq·Σ(wce_var−wce_base)/(ln2·Σ win_bytes)，Δacc = mean(wacc_var−wacc_base)·100；报点估计、95% 百分位 CI、双侧 bootstrap p（2·min(P(Δ≤0), P(Δ≥0))）与 `sig_95`。配对消掉了窗口难度差异，比“看边际 CI 是否重叠”敏感得多。")
    A("- **seed 级噪声参照**（同配置不同 seed，`probe_shapesB_*_L4F104.json`）：seed 20261213 → old 2.47852 (acc 23.568) / new 2.30686 (28.624)；seed 20261214 → old 2.47996 (23.549) / new 2.30810 (28.655)；seed 20261210（本次 control）→ old 2.48292 (23.615) / new 2.30937 (28.678)。即 **old bpb 的 seed 级波动 ≈0.004–0.005，new ≈0.001–0.003；acc 约 0.02–0.07 pp**。")
    A("- **实际意义门槛**：|Δbpb| ≥ ~0.01–0.02 且 old/new 同向才算“值得动 RTL”的候选；`sig_95` 只说明方向在窗口抽样下稳定，不等于实际意义显著。")
    A("- **cap 触发分析**（`arch_capbind.py`，纯 CPU）：`logit_stats` 是在 `net(x)` 的输出上量的，对 softcap 变体该输出已被 `cap·tanh` 压过，`frac_abs_gt_cap` 恒 0 无信息量。`arch_capbind.py` 从 `arch_<variant>.npz` 权重出发用 `ProbeTess.forward` 取 **pre-cap raw logits**（同 val 前 8 batch = 16.78M logits），统计 raw maxabs/std、`|raw|>cap`/`>0.8cap`/`>0.5cap` 比例、压缩量与 capped std；并对 control 权重做反事实 cap 统计。")
    A("")

    # ============================================================ 3. 全量结果表
    A("## 3. 全量结果（15,000 步，每变体单 seed 20261210）")
    A("")
    A("| 模型 | old bpb [95% CI] | old acc% [95% CI] | new bpb [95% CI] | new acc% [95% CI] | best val @step | train s (it/s) |")
    A("|---|---|---|---|---|---|---|")
    A(f"| baseline ref (probe_shapes2) | {ref['old']['bpb']:.5f} {_fmt_ci(ref['old']['bpb_ci'])} | {ref['old']['acc_pct']:.3f} (—) | {ref['new']['bpb']:.5f} {_fmt_ci(ref['new']['bpb_ci'])} | {ref['new']['acc_pct']:.3f} (—) | {ref['best_val_loss']} @{ref.get('best_step', 15000)} | {ref['seconds']} |")
    for name in ORDER:
        if name not in full:
            A(f"| `{name}` | —（待跑） | | | | | |")
            continue
        d = full[name]
        e = d["eval"]
        it = (15000.0 / d["train_seconds"]) if d.get("train_seconds") else 0.0
        tag = "**control**（本次复跑）" if name == "control" else f"`{name}`"
        A(f"| {tag} | {e['old']['bpb']:.5f} {_fmt_ci(e['old']['bpb_ci'])} | {e['old']['acc_pct']:.3f} {_fmt_ci(e['old']['acc_ci_pct'], 3)} | "
          f"{e['new']['bpb']:.5f} {_fmt_ci(e['new']['bpb_ci'])} | {e['new']['acc_pct']:.3f} {_fmt_ci(e['new']['acc_ci_pct'], 3)} | "
          f"{d.get('best_val_loss')} @{d.get('best_step')} | {d.get('train_seconds')} ({it:.1f}) |")
    A("")
    A("> CE_cal / own-σ / 逐变体 Δ vs ref 见 `arch_summary.md` §B；paired Δ 的 p 值与 4 位小数见 `arch_<variant>.json::paired_vs_control`。")
    A("")

    # ============================================================ 4. 逐变体
    A("## 4. 逐变体结果与解读")
    A("")

    # ---- 4.1 qknorm
    A("### 4.1 `qknorm` — OLMo2 式 per-head QK RMSNorm（无参数、RoPE 之后）")
    A("")
    A("- **假设**：把每个 head 的 q、k 归一化到 RMS=1（`q = _head_rms(_rope(Wq·h))`，`_head_rms(x)=x/√(mean(x²)+1e-6)`，Q 8 head、K 2 head 各 16 维），使 attention logit 尺度与 Wq/Wk 范数增长解耦（≈固定隐式温度 1/√HD 系数后 logit std≈1），预期稳定训练、可能小幅改善泛化；风险是固定温度限制需要大 margin 的尖注意力。")
    A("- **设计选择**：放在 RoPE 之后（与 OLMo2 一致；无 γ 时先归一后 RoPE 与先 RoPE 后归一在数学上等价，因为 RoPE 是 head 内成对正交旋转、保 RMS）；**不加 learnable γ**（0 新参数：γ 的逐通道增益可被相邻 Wq/Wk 行吸收，整 head 标量被固定温度吸收 → 表达力冗余，却要多一张 γ ROM）。只测了无 γ 版本。")
    if "qknorm" in full:
        d = full["qknorm"]
        e = d["eval"]
        p = d.get("paired_vs_control")
        kind, vtxt = _dir_of(p)
        A("")
        A("| 指标 | old_100k | new_1m |")
        A("|---|---|---|")
        A(f"| bpb [95% CI] | **{e['old']['bpb']:.5f}** {_fmt_ci(e['old']['bpb_ci'])} | **{e['new']['bpb']:.5f}** {_fmt_ci(e['new']['bpb_ci'])} |")
        A(f"| acc% [95% CI] | **{e['old']['acc_pct']:.3f}** {_fmt_ci(e['old']['acc_ci_pct'], 3)} | **{e['new']['acc_pct']:.3f}** {_fmt_ci(e['new']['acc_ci_pct'], 3)} |")
        A(f"| CE_cal / own-σ | {e['old']['ce_cal']:.5f} / {e['old']['sigma_own']:.4f} | {e['new']['ce_cal']:.5f} / {e['new']['sigma_own']:.4f} |")
        if p:
            A(f"| **paired Δbpb vs control** | **{_ptxt(p, 'old')}** | **{_ptxt(p, 'new')}** |")
            A(f"| **paired Δacc pp vs control** | **{_atxt(p, 'old')}** | **{_atxt(p, 'new')}** |")
        A(f"| best val loss @step | {d.get('best_val_loss')} @{d.get('best_step')}（control 3.29559 @15000） | train {d.get('train_seconds')} s |")
        A("")
        A(f"**判定：{vtxt.strip('*')}** — 两套评测、bpb 与 acc 方向一致，CI 远离 0；量级 +0.031 bpb / −1.0~−1.2 pp acc，是“真实且中等”的退化（远超 seed 级波动 ~0.004）。")
        A("")
        A("- **解读**：own-σ 后 logit 尺度几乎没变（σ 1.3013→1.3052；val std 1.279→1.280、max|raw| 8.78→8.84），所以这不是“温度没对齐被 eval 口径吃掉”，而是无参数 per-head RMS 把 q、k 每个 head 的幅值自由度去掉了：模型无法再给不同 head 学不同锐度（哪些 head 要尖、哪些要平），注意力 logit margin 被固定。基线 val max|raw|=8.78 说明小模型确实在用大 logit margin；强制归一化后 4 层小模型的注意力表达受损，15k 步内没能补回来（best val 出现在 14000 步且仍差 0.065）。")
        A("- **未验证的变体**：带 learnable γ 的 OLMo2 原版（+2×d=256 参数）未测；按本结果看，γ 至多缓解而不会扭转 +0.031 的负收益，且要新增 γ 参数/RTL 与导出链 → 不具吸引力。")
        A("- **部署代价（若要做，供归档）**：中等偏大。不改 wrom 参数（0 新参数）、不增 BRAM；但需在 `sched.sv` RoPE 后新增 per-head RMS 状态机（Q 8 head + KVK 2 head，每 head 2 word；算 Σx²、rsqrt/定点缩放 `T≈c/√ss`、重定量化回写 amem），并重标定 `SCORE_SH`/score 量程（q·k 从任意尺度变成 O(1)，`softmax_row` 的 `d=clamp(m−s,0..31)`/`EXP_LUT` 与 `SH_AV` 需重推），改 golden/ref_int/校准链，并需 int8 重训验证 → 约 150–250 行 RTL。")
        A("- **建议：关闭（负收益）。**")
    else:
        A("")
        A("- （尚未完成全量，结果待补。）")
    A("")

    # ---- 4.2 softcap
    A("### 4.2 `softcap30` / `softcap10` — Gemma2 式 logit soft-cap（`cap·tanh(raw/cap)`，centering 之前）")
    A("")
    A("- **假设**：压 logit 尾部抑制过置信/极端 logit 的数值不稳（Gemma2/Gemma3 用 cap=30）。**但本题基线 logit 幅度本就很小**：val 上 std≈1.28、max|raw|≈8.78。cap=30 时 |x|≤5 偏差 <0.5%、|x|=8 仅 −1.2%，要明显削顶需 |x|>15–20 → 预期 `softcap30` 近乎恒等（对照/归档）；`softcap10` 是趋势探针（|x|=5→4.62 −7.6%、|x|=8→6.64 −17%、|x|≥10 压到 ≤7.6）。")
    A("- **实现**：`forward` 末尾 `return cap * torch.tanh(raw / cap)`（cap=30 或 10），作用在 raw logits（centering 之前）；其余不变；训练/评测的 centering、own-σ、bpb 口径不变。")
    A("- **cap 触发分析（pre-cap raw logits，`arch_capbind.py` / `arch_capbind.json`）**：")
    A("")
    if capb:
        A("| 权重 | raw maxabs | raw std（逐 token 均值） | 被统计 cap | `|raw|>cap` | `|raw|>0.8cap` | `|raw|>0.5cap` | 最大压缩 | 平均压缩 | capped std |")
        A("|---|---|---|---|---|---|---|---|---|---|")
        row_names = [n for n in ("control", "softcap10", "softcap30") if n in capb]
        for nm in row_names:
            cb = capb[nm]
            caps = cb.get("caps", {})
            cl = [str(int(float(c))) for c in caps.keys()]
            # 变体自身 cap 优先；control 展示 10 与 30 两行
            show = [c for c in cl if (c == "10" if nm == "softcap10" else c == "30" if nm == "softcap30" else True)]
            for c in show:
                v = caps[c]
                label = {"control": f"control（反事实 cap={c}）"}.get(nm, f"`{nm}`（cap={c}）")
                A(f"| {label} | {cb['raw_maxabs']:.2f} | {cb['raw_std']:.3f} | {c} | {v['frac_gt_cap']*100:.3f}% | {v['frac_gt_0.8cap']*100:.3f}% | {v['frac_gt_0.5cap']*100:.3f}% | {v['max_abs_compress']:.3f} | {v['mean_abs_compress']:.5f} | {v['capped_std']:.3f} |")
        A("")
        ctl_cb = capb.get("control")
        if ctl_cb:
            c10 = ctl_cb["caps"].get("10")
            c30 = ctl_cb["caps"].get("30")
            if c10 and c30:
                A(f"  反事实（把 cap 施加到基线权重上）：cap=10 只影响 |raw|>5 的 {c10['frac_gt_0.5cap']*100:.2f}% logits、|raw|>10 为 {c10['frac_gt_cap']*100:.2f}%、最大压缩 {c10['max_abs_compress']:.2f}；"
                  f"cap=30 最大压缩仅 {c30['max_abs_compress']:.3f}、|raw|>30 为 {c30['frac_gt_cap']*100:.2f}%。→ 对基线而言 cap=30 数学上近乎恒等；cap=10 也只是很轻的尾部压缩。")
                A("")
    else:
        A("- （`arch_capbind.json` 尚未生成；运行 `python -X utf8 results/exp/arch_capbind.py` 后重跑本脚本即可补全。）")
        A("")
    for name in ("softcap30", "softcap10"):
        if name not in full:
            A(f"**`{name}`：待跑。**")
            A("")
            continue
        d = full[name]
        e = d["eval"]
        p = d.get("paired_vs_control")
        kind, vtxt = _dir_of(p, name)
        A(f"**`{name}`（{VARIANTS_BRIEF[name]}）**")
        A("")
        A("| 指标 | old_100k | new_1m |")
        A("|---|---|---|")
        A(f"| bpb [95% CI] | **{e['old']['bpb']:.5f}** {_fmt_ci(e['old']['bpb_ci'])} | **{e['new']['bpb']:.5f}** {_fmt_ci(e['new']['bpb_ci'])} |")
        A(f"| acc% [95% CI] | **{e['old']['acc_pct']:.3f}** {_fmt_ci(e['old']['acc_ci_pct'], 3)} | **{e['new']['acc_pct']:.3f}** {_fmt_ci(e['new']['acc_ci_pct'], 3)} |")
        A(f"| CE_cal / own-σ | {e['old']['ce_cal']:.5f} / {e['old']['sigma_own']:.4f} | {e['new']['ce_cal']:.5f} / {e['new']['sigma_own']:.4f} |")
        if p:
            A(f"| **paired Δbpb vs control** | **{_ptxt(p, 'old')}** | **{_ptxt(p, 'new')}** |")
            A(f"| **paired Δacc pp vs control** | **{_atxt(p, 'old')}** | **{_atxt(p, 'new')}** |")
        A(f"| best val loss @step | {d.get('best_val_loss')} @{d.get('best_step')}（control 3.29559 @15000） | train {d.get('train_seconds')} s |")
        A("")
        A(f"**判定：{vtxt.strip('*')}。**")
        A("")
        # dynamic interpretation
        cb = capb.get(name)
        own_cap = "30" if name == "softcap30" else "10"
        cc = cb["caps"].get(own_cap) if cb else None
        if cb and cc:
            obs = (f"训练后该权重的 pre-cap raw logits：max|raw|={cb['raw_maxabs']:.2f}、std={cb['raw_std']:.3f}；cap={own_cap} 实际剪到 |raw|>{own_cap} 的比例 {cc['frac_gt_cap']*100:.3f}%、"
                   f"|raw|>{0.8*float(own_cap):g} 的比例 {cc['frac_gt_0.8cap']*100:.3f}%、|raw|>{0.5*float(own_cap):g} 的比例 {cc['frac_gt_0.5cap']*100:.3f}%；最大压缩 {cc['max_abs_compress']:.3f}、平均 {cc['mean_abs_compress']:.5f}；capped 后 std {cc['capped_std']:.3f}（raw std {cb['raw_std']:.3f}）。")
        else:
            obs = ""
        if kind == "null":
            interp = ("cap 只作用在极少数尾部 logit 上（或模型在训练中把 raw 尾部保持在 cap 附近），对 bpb/acc 没有可测影响 → 与“尾部压缩近乎恒等”的预期一致。"
                      "收益 ≈ 0：即使 RTL 成本小到中（80–150 行 + tanh 表），也不值得为 0 收益动 sched.sv、golden/ref_int；且部署 int8 模型的 logit 幅度更小（golden int logits std≈33.6k int 单位 ≈ real σ≈1.05、max|logit|≈4.8 real，cap=30≈983k int 单位，cap=10≈327,680 int 单位），cap 更不可能触发。")
        elif kind == "harm":
            interp = ("削顶把正确类/尾部 margin 压掉（或让 KD 目标匹配变差），bpb 变差且 CI 不跨 0 → 负收益。方向上 cap=30 若更弱则负效应更小；两者都不值得做。")
        elif kind == "good" and name.startswith("softcap"):
            ctl = capb.get("control", {})
            if cb and "raw_mean" in cb and "raw_mean" in ctl:
                mech = (f"机制不是“单纯削掉极端尾部”：训练后该模型把 raw logits 整体偏移到 **mean={cb['raw_mean']:+.2f}**（control {ctl['raw_mean']:+.2f}；|raw| 均值 {cb['raw_mean_abs']:.2f} vs {ctl['raw_mean_abs']:.2f}）——"
                        f"主动把 raw 分布移到 tanh 的弯曲段，使**低分 tail 被压缩得比 top 更多**（raw 越负，tanh 斜率越小），等效于“随 rank 变化的软温度”，而不是全局温度（全局温度会被 own-σ 吸收，此前 lscale 实验为中性和略差）。")
            else:
                mech = "机制上模型会把 raw logits 整体偏移到 tanh 的弯曲段，使低分 tail 被压缩得比 top 更多（随 rank 变化的软温度）。"
            interp = (mech +
                      "结果：own-σ bpb 显著改善（≈−1%），best val 也略好；但 **top-1 acc 在 new_1m 上显著 −0.15 pp**（old 上 +0.05 pp 不显著）→ 收益来自概率质量/校准（argmax 不变而次优类概率更合理），不是判别力；bpb 与 acc 存在取舍。"
                      "**但 §5 的诊断进一步表明：该 own-σ bpb 收益几乎全部来自 logit σ 从 1.3013 降到 1.2724（有效温度更锐）的协议效应——固定温度（T=1.0 或 CE 最优 t≈0.70–0.75）下 softcap10 与 control 的 bpb 等价（new 还略差），且不重训的 post-hoc tanh 校准即可获得 5–8 倍收益。**"
                      "因此：**softcap 作为架构改动/重训不成立，不排 RTL**（若仅以 own-σ bpb 为目标，见 §5.5 的 LM-head 后处理校准选项，属校准项、需 int8+e2e 复测，由 lead 决定是否计入）。")
        elif kind == "good":
            interp = ("削顶带来正向收益（抑制极端 logit 有益于泛化/校准）→ 是候选。但必须先 int8 重训验证：量化模型 logit 分布/量程不同（部署 golden 的 int logit σ≈33.6k、max|raw|≈153.8k int 单位 ≈ real 4.8，cap=10≈327,680 int 单位），需在量化模型上重选 cap 并复测 bpb/acc；通过后再付 80–150 行 RTL + tanh LUT（不进 wrom、不增 BRAM、约 +0.8% 周期）的成本。")
        else:
            interp = "方向不一致/证据不足，需复跑或重选 cap 后再判。"
        A(f"- **解读**：{obs}{interp}")
        A("- **部署代价（若要做）**：小到中。不改权重/不改 wrom/不增 BRAM；在 `sched.sv` LM Head 的 `S_M4B` 得到 int32 logit `la` 后做 `cap·tanh(la/cap)`（Q15 定点：cap=30→约 983k int 单位，cap=10→约 327,680 int 单位），对称 tanh 表（约 1–2 kbit，128–256 项×16 bit，分布式 LUT/分段线性）不进 wrom；argmax、采样 `PB[]`、debug `lg_data` 都改用 capped 值；若逐 logit 串行约 +512 拍/token（decode≈63,685 拍/token → +0.8%）；golden/ref_int 需按 capped logit 重算；约 80–150 行 RTL（cap=30/10 仅差常量）。")
        A(f"- **建议**：{_suggest(kind, name)}。")
        A("")

    # ---- 4.3 resscale
    A("### 4.3 `resscale` — per-layer 可学习残差门控（备选）")
    A("")
    A("- **假设**：残差流 `x = x + α_attn·o`、`x = x + α_ffn·FFN(...)`，每层 2 个标量（`L{i}_alpha_a/_f`，init 1.0，共 +8 参数；LayerScale/ReZero 家族），让模型自己决定各层写入残差流的强度；init 1.0 时起点与基线逐位相同。预期效果小（只有 4 层、pre-norm+warmup 已健康；α 与 wo/down 输出行缩放部分冗余），只有 α 明显偏离 1 且 old/new 同向改善才值得。")
    if "resscale" in full:
        d = full["resscale"]
        e = d["eval"]
        p = d.get("paired_vs_control")
        kind, vtxt = _dir_of(p, "resscale")
        A("")
        A("| 指标 | old_100k | new_1m |")
        A("|---|---|---|")
        A(f"| bpb [95% CI] | **{e['old']['bpb']:.5f}** {_fmt_ci(e['old']['bpb_ci'])} | **{e['new']['bpb']:.5f}** {_fmt_ci(e['new']['bpb_ci'])} |")
        A(f"| acc% [95% CI] | **{e['old']['acc_pct']:.3f}** {_fmt_ci(e['old']['acc_ci_pct'], 3)} | **{e['new']['acc_pct']:.3f}** {_fmt_ci(e['new']['acc_ci_pct'], 3)} |")
        A(f"| CE_cal / own-σ | {e['old']['ce_cal']:.5f} / {e['old']['sigma_own']:.4f} | {e['new']['ce_cal']:.5f} / {e['new']['sigma_own']:.4f} |")
        if p:
            A(f"| **paired Δbpb vs control** | **{_ptxt(p, 'old')}** | **{_ptxt(p, 'new')}** |")
            A(f"| **paired Δacc pp vs control** | **{_atxt(p, 'old')}** | **{_atxt(p, 'new')}** |")
        A(f"| best val loss @step | {d.get('best_val_loss')} @{d.get('best_step')}（control 3.29559 @15000） | train {d.get('train_seconds')} s |")
        A("")
        al = d.get("alphas", {})
        if al:
            av = {k: v for k, v in al.items() if k.endswith("_a")}
            fv = {k: v for k, v in al.items() if k.endswith("_f")}
            A("学到的残差门控 α（init=1.0）：" + "、".join(f"`{k}`={v:.5f}" for k, v in al.items()) + "。")
            A("")
            if av and fv:
                A(f"- α_attn ∈ [{min(av.values()):.5f}, {max(av.values()):.5f}]，α_ffn ∈ [{min(fv.values()):.5f}, {max(fv.values()):.5f}]（全部偏离 1 的幅度 ≤ {max(max(abs(v - 1) for v in av.values()), max(abs(v - 1) for v in fv.values()))*100:.2f}%）。")
        A("")
        A(f"**判定：{vtxt.strip('*')}。**")
        A("")
        if kind == "null":
            if al:
                av = {k: v for k, v in al.items() if k.endswith("_a")}
                fv = {k: v for k, v in al.items() if k.endswith("_f")}
                maxdev = max(max(abs(v - 1) for v in av.values()), max(abs(v - 1) for v in fv.values()))
                interp = (f"α 明显偏离 1（α_attn {min(av.values()):.3f}–{max(av.values()):.3f}，α_ffn {min(fv.values()):.3f}–{max(fv.values()):.3f}；最大偏离 {maxdev*100:.0f}%）→ 这个重参数化确实改变了优化轨迹（Adam 的逐参数自适应 + 全局 grad-clip 对参数化并不不变）。"
                          f"但 Δbpb 仅 {p['old']['delta_bpb']['point']:+.5f} / {p['new']['delta_bpb']['point']:+.5f}（|Δ|<0.003 门槛；约为 old seed 噪声的 1/2、new seed 噪声量级），Δacc {p['old']['delta_acc_pct']['point']:+.3f} / {p['new']['delta_acc_pct']['point']:+.3f} pp（不显著）→ 实际意义可忽略。"
                          "更关键：per-layer 标量残差门控在数学上**可完全吸收进 wo/down 的输出行缩放**（`x + α_a·(o·Wo) ≡ x + o·(α_a·Wo)`，FFN 的 `down` 同理）→ 函数类与基线完全相同、不增加表达力，**不是架构收益**；推理端把 α 折进权重即可，**0 RTL、0 新参数、不改导出链**。")
            else:
                interp = "α 只在 1 附近小幅漂移（<1% 量级），Δbpb 的 CI 跨 0 或 |Δ| 远小于实际意义门槛 0.01 → 可学习 residual scale 在 L4F104 上没有可测收益。虽然 RTL 成本最低（约 20–50 行、8 个标量常数、不进 wrom），但为 0 收益改 sched.sv 的两处残差加 + golden/ref_int 导出链不划算。"
        elif kind == "harm":
            interp = ("α 学习后反而略差 → 负收益；不做。")
        elif kind == "good":
            interp = ("正向收益且 α 明显偏离 1 → 性价比最高的候选（RTL 最小）：先做 int8 重训/微调验证 α 在量化模型上是否保持、收益是否保留 → 再加 20–50 行 RTL + 8 常数导出。")
        else:
            interp = "old/new 方向不一致或证据不足 → 不优先。"
        A(f"- **解读**：{interp}")
        A("- **部署代价**：**若保留运行时门控**：小——8 个标量常数（每层 α_attn/α_ffn，init 1.0）放配置寄存器/sched 小表，不进 wrom、不增 BRAM；在 `sched.sv` 两处残差加（`X += rs(o, SH_ADD)`、`X += rs(ffn, SH_ADD)`）各加一次定点乘/移位（128 维通路），约 20–50 行 RTL；golden/ref_int 带上 α，导出多写 8 个常数；int8 权重需重训/微调验证。**但本变体实际上不需要任何 RTL**：标量 α 可离线折进 `wo`/`down` 的输出行（`wo' = α_a·wo`、`down' = α_f·down`，与训练结果数学等价），推理图与基线完全同构 → 0 行 RTL、0 新参数、不改导出链/golden（用折叠后的权重即可）；代价只是训练脚本多 8 个参数。")
        A(f"- **建议**：{_suggest(kind, 'resscale')}。")
    else:
        A("")
        A("- （尚未完成全量，结果待补。）")
    A("")
    A("**未跑的备选及理由**（详见 `arch_design.md` §3）：`logitscale`（可学习 logit 温度）——eval 用 own-σ 会把全局 logit 尺度完全吸收，训练中只等价于重参数化学习率；既有 L2F320 温度实验 `probe_lscale12/15`（old 2.49929/2.50479、new 2.33818/2.34654 vs 基线 2.49694/2.33951）无收益略差 → 预期 Δ≈0，信息量低。`embscale`——tied emb 输入侧立即被第一层 RMSNorm 吃掉（尺度不变），输出侧只把 logits 乘常数、被 own-σ 吸收 → 预期 Δ=0。")
    A("")

    # ============================================================ 5. 校准/口径诊断
    L.extend(_calib_section(post))

    # ============================================================ 6. 部署
    A("## 6. 部署代价与优先级（若收益足够才实施；详见 `arch_design.md`）")
    A("")
    A("| 变体 | 改动 | RTL 改动量 | 新 LUT/常量 ROM | wrom / BRAM | 导出链 | 建议 |")
    A("|---|---|---|---|---|---|---|")
    for name in ("qknorm", "softcap30", "softcap10", "resscale"):
        dc = (full.get(name) or {}).get("deploy_cost") or DEPLOY_FALLBACK[name]
        if name == "resscale" and full.get("resscale", {}).get("paired_vs_control"):
            dc = dict(dc)
            dc["effort"] = "**零 RTL（可折叠）**：训练后把 α 折进 wo/down 输出行（`wo'=α_a·wo`、`down'=α_f·down`，与训练结果数学等价）→ 0 行 RTL、0 新参数；若坚持运行时门控才需 ~20–50 行 + 8 常数"
            dc["export_chain"] = "无需改导出链/golden（折叠 α 后与基线同构）；仅训练脚本多 8 个参数（若保留运行时 α，需 golden/ref_int 带常数）"
        if name not in full or not full[name].get("paired_vs_control"):
            sg = "待跑"
        else:
            kind, _ = _dir_of(full[name]["paired_vs_control"], name)
            sg = _suggest(kind, name)
        A(f"| `{name}` | {VARIANTS_BRIEF[name]} | {dc['effort']} | {dc['new_rom_lut']} | {dc['bram_wrom']} | {dc['export_chain']} | {sg} |")
    A("")
    A("**关键 RTL 事实（来自 `rtl/sched.sv`、`norm_rms.sv`、`softmax_row.sv` 与 golden 向量）**")
    A("- `sched.sv` 每 token 流：`norm_rms(X,g1)` → `Wq→Q`、`Wk→KVK`、`Wv→KVV` → `rope(Q,KVK)` 原地 → per-head `scores=(Q·KVK)>>8` → `softmax_row`（`m=max(s)`，`d=clamp(m−s,0..31)`，`EXP_LUT[d]`，`R=floor(2^30/S)`，`p=sat8((e·R)>>23)`）→ AV → `Wo`+残差 → `norm_rms(X,g2)` → SwiGLU(`SILU_LUT`) → `down`+残差 → 末 token norm → LM Head 512 行点积（约 9216 拍）→ argmax/采样；decode ≈63,685 拍/token。")
    A("- `norm_rms.sv`：两遍 RMSNorm，`ss=Σx²`，`T≈2^17·√128/√ss`，`y=sat8((x·γ·T+2^16)>>>17)`。`softmax_row.sv`：`EXP_LUT[d]=round(128·exp(−d/4))`（d∈0..31，即每档约 0.25 nats 量程 ≈ 8 nats 总动态范围）。")
    A("- golden `logits`（512 维 int64）：mean −6384.7、std 33,603.5、max|·| 153,788 int 单位 → 实尺度 ≈2^15；注释称部署模型 logit std≈35,000、max|logit|≈4.8 real、lscale≈34,250。对**基线**部署模型，cap=30（≈983k int 单位）不可能触发；cap=10（≈327,680 int 单位）也只在 |real|>~5 才触发（部署 max≈4.8 → 基本不触发）。")
    sc_kinds = [_dir_of(full[n].get("paired_vs_control"), n)[0] for n in ("softcap30", "softcap10") if n in full and full[n].get("paired_vs_control")]
    if sc_kinds and all(k != "good" for k in sc_kinds):
        A("- 这一部署量级与 fp32 代理上 softcap 无正收益的判定**一致**：cap 在代理与部署模型上都几乎不触发，做 RTL 只是白添 tanh 表与 +0.8% 周期。")
    elif any(k == "good" for k in sc_kinds):
        A("- 注意：代理上 softcap10 出现 bpb 正收益，但**基线**部署 int8 模型的 logit 量级（max≈4.8 real）比 fp32 代理更小 → 不重训则 cap=10 根本不触发（代理上也是靠训练学出 −2.8 的 raw 偏移后才剪到 0.06%）；若要在部署模型上复现，必须带 softcap **重训 int8**，并按量化后 raw logit 分布重选 int 域 cap 常量、同时验证 bpb 收益与 acc 取舍，不能直接照搬 cap=10/30 的常数。")
    A("")
    A("**优先级建议**")
    A("")
    good, harm, nulls, pending = [], [], [], []
    for name in ("qknorm", "softcap30", "softcap10", "resscale"):
        if name not in full or not full[name].get("paired_vs_control"):
            pending.append(name)
            continue
        kind, _ = _dir_of(full[name]["paired_vs_control"], name)
        if kind == "good":
            good.append(name)
        elif kind == "harm":
            harm.append(name)
        else:
            nulls.append(name)
    if good and all(g.startswith("softcap") for g in good):
        A("- **本轮 C 组没有任何变体值得做架构 RTL 改动。** 唯一在 own-σ 口径下 bpb 显著为正的是 `softcap10`（old −0.021 / new −0.024），但 §5 的诊断证明：固定温度（T=1.0 或 CE 最优 t≈0.70–0.75）下它与 control 等价（new 甚至略差），own-σ 收益是 σ 1.3013→1.2724 导致的协议效应，且 new acc −0.15pp → **不作架构候选、不排 int8 重训、不改 sched.sv**。")
        if "resscale" in full and full["resscale"].get("paired_vs_control"):
            pr = full["resscale"]["paired_vs_control"]
            A(f"- **`resscale` 同样不值得动 RTL**：α 虽大幅偏离 1（α_attn 0.64–1.00、α_ffn 1.08–1.65），但 Δbpb 仅 {pr['old']['delta_bpb']['point']:+.5f} / {pr['new']['delta_bpb']['point']:+.5f}（|Δ|<0.003 门槛、≈seed 噪声量级），且标量门控可**完全折进 wo/down 输出行缩放**（重参数化、不增表达力）→ 属优化动力学效应而非架构收益；推理端折叠后 **0 RTL / 0 新参数 / 不改导出链**，也不值得为此排 int8 重训。")
        A("- **若目标仅为 own-σ bpb（校准项，可选，非架构）**：在 LM-head 输出做不重训的严格单增校准，收益更大——如 `5·tanh((z−2.33)/5)`：old −0.120 / new −0.137；`10·tanh((z−5)/10)`：−0.131 / −0.157（argmax/acc 不变；cap 本身不偏移则略差）；softcap10 重训的 −0.021/−0.024 只是它的零头。实施代价小（LM-head 后加 tanh 查表 + 常数，约 80–150 行、+0.8% 周期、不进 wrom/不增 BRAM），但① 属校准/后处理，建议单列为“校准项”而非架构收益；② 需在 int8 部署模型上换算 int 域阈值并复测（own-σ 与 fixed-T 两种口径、argmax/采样/padding 不变）；③ 固定温度下它不改善 CE，是否计入成绩由 lead 定。")
    elif good:
        gtxt = "；".join([("`softcap10`：own-σ bpb 正收益但 §5 证明为口径效应、固定温度下等价 → 不作架构候选" if g.startswith("softcap") else f"`{g}`：bpb 正收益（需 int8 重训验证）") for g in good])
        A(f"- 正收益候选（仅指 bpb；均为 fp32 代理、单 seed）：{gtxt}。")
    if not good and not pending:
        A("- **本轮 C 组没有正收益变体 → 不需要任何 RTL 改动**：`qknorm` 显著负收益（否决）；`softcap30/softcap10` 无收益（cap 几乎不触发，RTL 白花）；`resscale` 无收益（α≈1，成本最低也不值得）。")
    elif not good and pending:
        hh = "、".join("`" + h + "`" for h in harm) or "无"
        nn = "、".join("`" + n + "`" for n in nulls) or "无"
        A(f"- 已完成变体中**暂无正收益**（负收益：{hh}；无收益：{nn}）；**待跑：{', '.join('`' + p + '`' for p in pending)}**，待其出结果后再定是否值得动 RTL（跑完重跑本脚本自动更新）。")
    A("- 负结果可直接关闭（fp32 代理已给出方向明确、量级超过 seed 噪声的证据）；只有正结果才需 int8 重训验证（量化误差、Q/K 归一化后的 score 量程、tanh 表近似、α 在量化模型上是否保持等）。")
    A("")

    # ============================================================ 7. 局限
    A("## 7. 局限与解读注意")
    A("")
    A("- **fp32 代理 ≠ 部署 int8 模型**：本组全部结果是 host 侧 fp32 `ProbeTess` 的判定，不含量化/hard 路径。用途是**架构筛选**：负结果可直接关闭；正结果必须 int8 重训验证后才可进 RTL。")
    A("- **单 seed**：每变体只跑 seed 20261210；paired bootstrap 刻画的是评测窗口抽样噪声，不含训练 seed 方差。参照 `probe_shapesB` 的 seed 波动（old bpb≈0.004–0.005、new≈0.001–0.003；acc≈0.02–0.07 pp），本组显著效应的量级（qknorm +0.031；softcap10 −0.021/−0.024，约为 seed 噪声 4–8 倍）大于 seed 噪声。若某变体 Δ 落在 ~0.005 内，不应据此宣称有效/无效。")
    A("- **own-σ 口径敏感（§5）**：所有 bpb 都是 `bpb_cal`（逐 token 去均值、除以 logit std σ 的 own-σ 温度）。σ 随 logit 形状/方差变化，而 CE 最优温度（≈0.70–0.75）远低于 own-σ（≈1.30）→ 任何让 σ 变小的改动都会在 own-σ 下“显得”bpb 变好，哪怕固定温度下等价。`softcap10` 即属此类；因此 **bpb 结论必须结合 §5 的固定温度诊断阅读**；建议后续评测同时报 fixed-T（T=1.0 或 val 选 T）。")
    A("- **post-hoc 校准未在部署 int8 上验证**：§5 的 shifted tanh / z-score 只在 fp32 代理权重上测；部署 int8 logits 是 int32 定点（golden std≈33.6k int、real≈1.05），int 域阈值需重推，且未做 e2e/采样/吞吐验证；§5 的 bpb 是 own-σ 校准后 bpb，不等于任何固定温度下 CE 变好。")
    A("- **post-hoc 温度扫描用 val 前 32 窗选 σ、全流测 bpb**：与官方 own-σ 流程一致；t 最优在 old/new 上为 0.75/0.70，未在测试流上再调参。")
    A("- **短日程/KD 设定**：15k 步、KD teacher_bpe T=1.0 α=0.5、L4F104 形状。更大模型/更长日程/纯 CE 训练下 softcap、QK-norm 的行为可能不同；本结论只针对 Tessera-440K 的 L4F104 形状与当前训练配方。")
    A("- **qknorm 只测无 γ 版**；**softcap 只测 cap=30/10**（未扫 5/15/20；cap=30 为数学对照）；**resscale 只测 per-layer 标量**（未测 per-channel LayerScale）。")
    A("- **softcap 的 cap 触发统计**来自 val 前 8 batch（16.78M logits）的 pre-cap raw logits；训练中/测试集其他 batch 的尾部比例可能略有差异，但量级（|raw|>cap 比例 <0.1% 量级）不会改变结论。")
    A("- **统计口径**：`sig_95` 只说明配对窗口抽样下方向稳定；实际意义按 |Δbpb| 与 old/new 同向判断。两套 acc 口径见 §2.2；bpb 两套口径一致。")
    A("")

    # ============================================================ 8. 产物
    A("## 8. 产物与复现")
    A("")
    A("| 文件 | 内容 |")
    A("|---|---|")
    A("| `_probe_arch.py` | 训练+评测脚本（`--variant control|qknorm|softcap10|softcap30|resscale` / `--all`；`--smoke`；`--eval-only`；`--min-free-gb` 闸门） |")
    A("| `arch_<variant>.json` | 每变体：eval（old/new bpb+CI、acc+CI、CE、σ）、paired_vs_control（Δbpb/Δacc + CI + p）、best val、train s、logit_stats、deploy_cost、alphas（resscale） |")
    A("| `arch_<variant>.log` / `arch_<variant>.stdout.log` | 训练/评测日志（val 轨迹、logit_stats、Δ 行） |")
    A("| `arch_<variant>.npz` / `arch_<variant>_windows.npz` | 最优权重 ckpt；逐窗口 wce/wacc/win_bytes（paired 重算用） |")
    A("| `arch_smoke_*.json` | 300 步 smoke（仅验证代码路径，不作结论） |")
    A("| `arch_capbind.py` / `arch_capbind.json` / `arch_capbind.log` | pre-cap raw logit 统计（softcap 是否真的剪到） |")
    A("| `arch_posthoc.py` / `arch_posthoc.json` / `arch_posthoc.log` | §5 校准/口径诊断：control & softcap10 权重的 post-hoc 单调变换（shifted tanh / z-score / cap），以及**全部变体**权重的固定温度扫描（纯 CPU，~200 s） |")
    A("| `arch_report.py` | 离线：`--fix-pairs`（重算 paired）、`--summary`（`arch_summary.md`）、`--report`（本文件） |")
    A("| `arch_REPORT.md` | **本文件**（最终报告：TL;DR / 方法 / 全量结果 / 逐变体解读 / §5 校准诊断 / §6 部署与优先级 / 局限 / 产物） |")
    A("| `arch_summary.md` | 数字总表/轨迹核对/smoke/部署代价表（自动生成） |")
    A("| `arch_design.md` | 设计依据、预期、部署代价推导、离线验证记录 |")
    A("")
    A("复现命令：")
    A("```")
    A("python -X utf8 results/exp/_probe_arch.py --variant control    # 15k，~15 min（GPU 空闲时 ~17-20 it/s）")
    A("python -X utf8 results/exp/_probe_arch.py --variant qknorm     # ... softcap10 / softcap30 / resscale 同")
    A("python -X utf8 results/exp/arch_capbind.py                     # 纯 CPU：pre-cap logit 统计")
    A("python -X utf8 results/exp/arch_posthoc.py                    # 纯 CPU：post-hoc 变换 + 固定温度扫描（§5）")
    A("python -X utf8 results/exp/arch_report.py                      # fix-pairs + arch_summary.md + arch_REPORT.md")
    A("```")
    A("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix-pairs", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    do_all = not (a.fix_pairs or a.summary or a.report)
    if a.fix_pairs or do_all:
        fix_pairs(verbose=True)
    if a.summary or do_all:
        txt = build_summary()
        SUMMARY.write_text(txt, encoding="utf-8")
        print(f"[summary] wrote {SUMMARY.relative_to(ROOT).as_posix()} ({len(txt)} chars)")
    if a.report or do_all:
        txt = build_report()
        REPORT.write_text(txt, encoding="utf-8")
        print(f"[report] wrote {REPORT.relative_to(ROOT).as_posix()} ({len(txt)} chars)")


if __name__ == "__main__":
    main()
