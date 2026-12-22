# -*- coding: utf-8 -*-
"""abl_b_summarize.py — B 组训练侧便宜实验汇总（纯离线，不 import torch）。

读 results/exp/abl_fp_base.json（基线）与 abl_b_<tag>.json（变体全量 run），
校验口径一致性后打印表格并写 results/exp/abl_b_summary.md。

口径：Δbpb = 变体 - 基线（负 = 变体更好）；paired bootstrap（基线与变体 ckpt 用同一批
重采样窗口索引，n_boot=2000，seed=20261215）；CI = 2.5%/97.5% 分位；CI 不含 0 判显著。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_JSON = HERE / "abl_fp_base.json"
SMOKE_KEYS = ("smoke",)
VARIANTS = ("wd", "dropout", "cosine", "ema")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def fmt_ci(ci, nd=5):
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]" if ci[0] < 0 or ci[1] < 0 or ci[0] > 0 else f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def verdict(d):
    lo, hi = d["dbpb_ci"]
    if hi < 0:
        return "显著更好"
    if lo > 0:
        return "显著更差"
    return "无显著差异"


def rel(d, base_bpb):
    return d["dbpb"] / base_bpb * 100.0


def main():
    out_md = HERE / "abl_b_summary.md"
    base = load(BASE_JSON)
    be = base["eval"]
    b_sha = base.get("ckpt_sha256")
    lines = []
    warn = []

    def emit(s=""):
        print(s)
        lines.append(s)

    emit("# B 组：训练侧便宜实验 15k 消融汇总（自动生成，勿手改）")
    emit()
    emit("- 生成：`python -X utf8 results/exp/abl_b_summarize.py`")
    emit(f"- 基线：`abl_fp_base.json`（L4F104 15k，ckpt sha256 `{b_sha}`）")
    emit("- 配方：batch 32 / seq 128 / lr 3e-4 / warmup 500 / recal 250 / KD alpha 0.5 T=1.0 / "
         "teacher_bpe / seed 20261210 / 5-token calib / phase float（hard=False 训练）/ init fresh；"
         "评测 hard=True（deploy 口径）。")
    emit("- Δbpb = 变体 − 基线（负 = 变体更好）；Δacc 单位 pp（百分点）；CI 为 paired bootstrap "
         "95% CI（同一批重采样窗口索引，n_boot=2000，seed=20261215）；CI 不含 0 → 显著。")
    emit("- 基线值（旧评测 / 新评测）：")
    for ev in ("old", "new"):
        e = be[ev]
        emit(f"  - {ev}: bpb **{e['bpb']:.5f}** CI [{e['bpb_ci'][0]:.5f}, {e['bpb_ci'][1]:.5f}]，"
             f"acc **{e['acc_pct']:.3f}%** CI [{e['acc_ci_pct'][0]:.3f}, {e['acc_ci_pct'][1]:.3f}]，sigma {e['sigma']:.1f}")
    emit()

    rows = []  # (group, name, rec, eval_dict, delta_dict)
    details = []
    for v in VARIANTS:
        p = HERE / f"abl_b_{v}.json"
        if not p.exists():
            continue
        r = load(p)
        if any(k in r.get("variant", "") for k in SMOKE_KEYS):
            continue
        if r.get("steps") != 15000:
            warn.append(f"{p.name}: steps={r.get('steps')} != 15000，跳过")
            continue
        # 口径校验
        rec = r.get("recipe", {})
        exp = {"seq": 128, "batch": 32, "warmup": 500, "recal": 250, "T": 1.0, "alpha": 0.5,
               "phase": "float", "sanitize": 1}
        bad = {k: (rec.get(k), x) for k, x in exp.items() if rec.get(k) != x}
        if bad:
            warn.append(f"{p.name}: recipe 与基线不一致 {bad}")
        if r.get("lr") != 3e-4 or r.get("seed") != 20261210:
            warn.append(f"{p.name}: lr/seed 与基线不一致 lr={r.get('lr')} seed={r.get('seed')}")
        b = r.get("base") or {}
        if not b:
            warn.append(f"{p.name}: 无 paired base（delta_vs_base 为空）")
        else:
            if b.get("ckpt_sha256") != b_sha:
                warn.append(f"{p.name}: paired 基线 ckpt sha 与 abl_fp_base.json 不一致")
            for ev in ("old", "new"):
                ms = (b.get("matches_stored_json") or {}).get(ev)
                if ms and not (ms.get("bpb_equal") and ms.get("acc_equal") and ms.get("ci_equal")):
                    warn.append(f"{p.name}: 基线重评与 abl_fp_base.json[{ev}] 不一致 {ms}")
            if "base_eval_reproduces_json" in b and not b["base_eval_reproduces_json"]:
                warn.append(f"{p.name}: base_eval_reproduces_json=false")
        cfg = r.get("config", {})
        cfg_s = ", ".join(f"{k}={v}" for k, v in cfg.items()) or "（无）"
        rows.append((v, "main(best-val)", r, r.get("eval"), r.get("delta_vs_base"), cfg_s, True))
        for a in r.get("avg_runs", []) or []:
            rows.append((v, f"{a['kind']}:{a.get('param')}", r, a.get("eval"), a.get("delta_vs_base"), cfg_s, False))
        details.append((v, r, cfg_s))

    emit("## 结果总表")
    emit()
    emit("| 变体 | 权重 | old bpb [95%CI] | Δold bpb [95%CI] | old acc% [95%CI] | Δold acc pp | new bpb [95%CI] | Δnew bpb [95%CI] | new acc% [95%CI] | Δnew acc pp | 判定(old/new) |")
    emit("|---|---|---|---|---|---|---|---|---|---|---|")
    emit(f"| base | best-val | {be['old']['bpb']:.5f} [{be['old']['bpb_ci'][0]:.5f}, {be['old']['bpb_ci'][1]:.5f}] | — | {be['old']['acc_pct']:.3f} [{be['old']['acc_ci_pct'][0]:.3f}, {be['old']['acc_ci_pct'][1]:.3f}] | — | {be['new']['bpb']:.5f} [{be['new']['bpb_ci'][0]:.5f}, {be['new']['bpb_ci'][1]:.5f}] | — | {be['new']['acc_pct']:.3f} [{be['new']['acc_ci_pct'][0]:.3f}, {be['new']['acc_ci_pct'][1]:.3f}] | — | 基线 |")
    for v, name, r, ev, d, cfg_s, is_main in rows:
        if not ev:
            continue
        cols = [v if is_main else "", name]
        c = []
        for e in ("old", "new"):
            x = ev.get(e)
            if x is None:
                c += ["—", "—", "—", "—"]
                continue
            c.append(f"{x['bpb']:.5f} [{x['bpb_ci'][0]:.5f}, {x['bpb_ci'][1]:.5f}]")
            if d and e in d:
                dd = d[e]
                c.append(f"**{dd['dbpb']:+.5f}** [{dd['dbpb_ci'][0]:+.5f}, {dd['dbpb_ci'][1]:+.5f}] ({rel(dd, be[e]['bpb']):+.2f}%)")
            else:
                c.append("—")
            c.append(f"{x['acc_pct']:.3f} [{x['acc_ci_pct'][0]:.3f}, {x['acc_ci_pct'][1]:.3f}]")
            if d and e in d:
                dd = d[e]
                c.append(f"**{dd['dacc_pct']:+.3f}** [{dd['dacc_ci_pct'][0]:+.3f}, {dd['dacc_ci_pct'][1]:+.3f}]")
            else:
                c.append("—")
        vd = "—"
        if d and "old" in d and "new" in d:
            vd = f"{verdict(d['old'])} / {verdict(d['new'])}"
        emit(f"| {cols[0]} | {cols[1]} | " + " | ".join(c) + f" | {vd} |")
    emit()

    emit("## 各 run 配置与校验")
    emit()
    for v, r, cfg_s in details:
        m = r.get("meta") or {}
        emit(f"### {v}（tag `{r['variant']}`）")
        emit(f"- 配置（非默认 flag）：{cfg_s}")
        emit(f"- ckpt：`{r['ckpt']}`，sha256 `{r['ckpt_sha256']}`")
        emit(f"- 训练：{m.get('seconds_this_run', m.get('seconds'))}s，{m.get('steps')} 步，"
             f"val_loss {m.get('val_loss')}，val_acc {m.get('val_acc')}，lscale {m.get('lscale')}，tscale {m.get('tscale')}")
        b = r.get("base") or {}
        ms = b.get("matches_stored_json")
        if ms:
            allok = all(x.get("bpb_equal") and x.get("acc_equal") and x.get("ci_equal") for x in ms.values())
            emit(f"- 基线重评复现 `abl_fp_base.json`：{'逐位一致 ✓' if allok else '不一致 ✗ ' + json.dumps(ms, ensure_ascii=False)}")
        for a in r.get("avg_runs", []) or []:
            emit(f"- 平均权重 `{a['kind']}:{a.get('param')}`：`{Path(a['path']).name}`，sha256 `{a['sha256']}`")
        emit()
    if warn:
        emit("## ⚠ 校验警告")
        emit()
        for w in warn:
            emit(f"- {w}")
    else:
        emit("## 校验")
        emit()
        emit("- 所有已汇总 run：recipe / lr / seed 与基线一致；paired 基线 ckpt sha 一致；基线重评与 `abl_fp_base.json` 逐位一致。")
    emit()
    emit("## 口径备注")
    emit()
    emit("- 基线 `train_distill.run_distill` 默认 LR 已是 warmup 500 → cosine 3e-4→3e-5（末段 10% lr）全程衰减，"
         "所以候选③ cosine 已含在基线里；B 组另实现 `const_then_cosine`（前段平台、后段余弦）作为可选 flag，未单独跑全量。")
    emit("- 平均权重（EMA/SWA/last）取自同一次 15k 训练最后一步时的权重路径；`main(best-val)` 是 run_distill "
         "按验证集 loss 选出的 best 权重（与基线同规则）。平均权重 ckpt 同样经 `load_student(hard=True)` 重标定后评测。")
    emit("- 每个 ckpt 的官方数是 `bpb = total CE / (ln2 × total bytes)`（`eval_bpe.eval_stream` 同一套原语、"
         "`boot_ratio`/`boot_mean`/`ci_of`，n_boot=2000，seed=20261215）。")
    emit()
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[summarize] wrote {out_md}")
    if warn:
        print("[summarize] WARNINGS:")
        for w in warn:
            print("  -", w)


if __name__ == "__main__":
    main()
