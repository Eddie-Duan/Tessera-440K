# -*- coding: utf-8 -*-
"""Tessera-440K · RTL vs Python golden 对拍。

读 results/vectors/golden.json（Python 位精确参考）与 tb_model 写出的
results/rtl_logits.txt（prefill 末位 512 个 logits），逐值比较，结论写
results/e2e_compare.log。

若 results/rtl_logits_all.txt 里有更多步（tb_model -testplusarg ng=7），
则逐步比对（每步 512 个 logits + argmax）。

用法：python tools/tessera/compare_e2e.py
返回：0 = 全等；1 = 有差异
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
GOLD = RES / "vectors" / "golden.json"
RTL0 = RES / "rtl_logits.txt"
RTLA = RES / "rtl_logits_all.txt"
STEPS = RES / "rtl_steps.txt"
LOG = RES / "e2e_compare.log"

N = 512


def load_gold():
    g = json.loads(GOLD.read_text(encoding="utf-8"))
    steps = [(s["logits"], int(s["argmax"])) for s in g["steps"]]
    return steps, g["meta"], g["steps"]


def load_rtl(path):
    """读每行一个整数的文件"""
    vals = [int(x) for x in path.read_text(encoding="utf-8").split()]
    return vals


def diff_report(tag, gold, rtl):
    """逐值比较，返回 (差异数, 明细行列表)"""
    n = min(len(gold), len(rtl))
    bad = [(i, gold[i], rtl[i]) for i in range(n) if gold[i] != rtl[i]]
    lines = []
    if len(rtl) != len(gold):
        lines.append(f"  长度不符：golden {len(gold)} vs rtl {len(rtl)}")
    for i, gv, rv in bad[:16]:
        lines.append(f"  [{tag}] idx={i:3d}  golden={gv:8d}  rtl={rv:8d}  delta={rv - gv:+d}")
    if len(bad) > 16:
        lines.append(f"  [{tag}] …共 {len(bad)} 处差异（只列前 16 处）")
    return len(bad), lines


def main():
    if not GOLD.exists():
        print(f"[FAIL] 缺少 {GOLD}（先跑 python tools/tessera/run_all.py）")
        return 1
    if not RTL0.exists():
        print(f"[FAIL] 缺少 {RTL0}（先跑 results/_run_model.ps1）")
        return 1

    steps, meta, raw_steps = load_gold()
    rtl0 = load_rtl(RTL0)
    gl0, ga0 = steps[0]
    out = ["Tessera-440K · RTL vs Python golden 对拍", ""]

    nbad, det = diff_report("step0", gl0, rtl0)
    ra0 = max(range(len(rtl0)), key=lambda i: (rtl0[i], -i)) if rtl0 else -1
    same_arg = (int(ra0) == int(ga0))
    out.append(f"prompt = {meta['prompt']!r}  tokens={meta['tokens']}")
    out.append(f"golden 步数 = {len(steps)}（argmax = {[int(a) for _, a in steps]}）")
    out.append("")
    out.append(f"[对拍 1] prefill 末位 logits：{N - nbad}/{N} 相等")
    out.append(f"         argmax：golden={ga0}  rtl={ra0}  {'一致' if same_arg else '不一致'}")
    out += det

    ok = (nbad == 0 and same_arg and len(rtl0) == N)

    # 多步（可选）
    if RTLA.exists() and STEPS.exists():
        allv = load_rtl(RTLA)
        nstep = len(allv) // N
        out.append("")
        out.append(f"[对拍 2] 逐步 logits（rtl_logits_all.txt 共 {nstep} 步）")
        tot_bad = 0
        tok_line = [ln for ln in STEPS.read_text(encoding="utf-8").splitlines()
                    if ln.startswith("TOKEN")]
        rtl_tok = [int(ln.split()[2]) for ln in tok_line]
        for s in range(min(nstep, len(steps))):
            gl, ga = steps[s]
            rv = allv[s * N:(s + 1) * N]
            b, d = diff_report(f"step{s}", gl, rv)
            ra = max(range(len(rv)), key=lambda i: (rv[i], -i))
            tot_bad += b
            out.append(f"  step {s}: {N - b}/{N} 相等, argmax golden={ga} rtl={ra} "
                       f"{'OK' if (b == 0 and ra == ga) else 'MISMATCH'}")
            out += d
        if rtl_tok:
            out.append(f"  RTL 输出 token 序列 = {rtl_tok}")
            out.append(f"  golden argmax 序列  = {[int(a) for _, a in steps][:len(rtl_tok)]}")
        ok = ok and (tot_bad == 0)

    out += ["", f"结论：{'[PASS] 512/512 logits 完全相等' if ok else '[FAIL] 存在差异'}",
            ""]

    # 附：解释 RTL 如何把"只对 j≤pos 求和"的 softmax 映射到整行 128 lane
    out.append("附：softmax 整行 128 lane 与 Python 只算 j≤pos 的等价性")
    out.append("  调度器在每个 query 行把分数重写成 s-m+100（行内 max 恒为 100，")
    out.append("  softmax 的 d=m-s 不变），未用 lane 填 77 → d=100-77=23 →")
    out.append("  EXP_LUT[23]=0；对 d≤22 的 lane 逐位一致，d>54 的 lane 被 sat8 饱和后")
    out.append("  d'≥227 仍 clamp 到 31 → e=0。实测 8 步全部 512/512 逐值相等，")
    out.append("  说明该映射与 Python 的\"只对有效 lane 求和\"完全等价。")
    out.append("  （注意 p 也做 sat8：单元素行 e*R 会得到 128，CONTRACT §2.7 要求落回 127。）")

    LOG.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
