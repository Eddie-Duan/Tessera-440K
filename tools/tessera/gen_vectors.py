# -*- coding: utf-8 -*-
"""Tessera-440K 对拍向量生成。

输出（results/vectors/）：
  prompt.mem   8 个字节级 token（ASCII "tessera!"），一行一个
  golden.json  prefill 后 8 步的 logits（每步 512 个整数）+ argmax +
               第 0 层注意力分数/概率 + KV 内容 + 各算子中间量，供 RTL 逐步对拍

单独运行：python tools/tessera/gen_vectors.py（SH 从 rtl/params.svh 读回）
"""

from __future__ import annotations

import json
from pathlib import Path

import quantize
import ref_int as R

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "vectors"

# 演示 prompt（8 个字节级 token）：板上 NGEN=48，所以这 8 字节后面会接 48 个生成 token。
# 用英文开头而不是 b"tessera!"：训练语料是英文，"tessera!" 不在分布内，训练后的模型
# 会把它当"一段话结束"，接着连发换行（屏幕上看起来是空白）；换成 ENGLISH SEED 之后
# 能直接看到训练出来的英文续写。
PROMPT = b"First:\n\n"      # 8 个字节级 token
N_STEPS = 8                 # prefill 后取 8 个 logits 向量


def _arr(dbg):
    """把中间量字典转成可 JSON 的嵌套 list"""
    return {k: v.tolist() for k, v in dbg.items()}


def _kv(model):
    """KV 内容快照（只取已经写过的位置）"""
    pos = model.pos
    return {f"L{i}": {"k": model.kv_k[i][:pos].tolist(),
                      "v": model.kv_v[i][:pos].tolist()} for i in range(R.L)}


def build(weights, luts, sh, tables=None, trace=True):
    """跑 prompt 的 8 步，返回 golden 字典（tables = per-channel MUL/SH）"""
    tables = tables or {}
    model = R.Tessera(weights, luts, sh,
                      {k: v[0] for k, v in tables.items()},
                      {k: v[1] for k, v in tables.items()})
    steps = []
    for s in range(N_STEPS):
        model.trace = [] if trace else None       # 每步只保留自己的注意力中间量
        dbg = {}
        if s == 0:
            logits = model.prefill(PROMPT, dbg=dbg)[-1]     # 只取末位（预测下一 token）
            note = "prefill 末位(pos=7)"
        else:
            logits = model.decode_one(steps[-1]["argmax"], dbg=dbg)
            note = "decode 单 token"
        steps.append(_step(s, logits, dbg, model, note))
    return {
        "meta": {
            "prompt": PROMPT.decode("ascii"),
            "tokens": list(PROMPT),
            "n_steps": N_STEPS,
            "TMAX": R.TMAX,
            "seed": quantize.SEED,
            "sh": {k: int(sh[k]) for k in R.SH_KEYS},
            "说明": "step0 的 logits 来自 prefill 的第 7 位（预测第 9 个 token）；"
                    "step s 的输入是 step s-1 的 argmax。logits 为 int32。",
        },
        "steps": steps,
    }


def _step(idx, logits, dbg, model, note):
    """打包一步的全部对拍数据"""
    tr = model.trace or []
    return {
        "step": idx,
        "note": note,
        "logits": logits.tolist(),
        "argmax": int(logits.argmax()),
        "argmax_rule": "并列取最小下标",
        "attn_L0": [t for t in tr if t["layer"] == 0],
        "kv_after": _kv(model),
        "dbg": {k: _arr(v) for k, v in dbg.items()},
    }


def main(weights=None, luts=None, sh=None, tables=None):
    luts = luts or R.default_luts()
    if weights is None or sh is None or tables is None:
        # 单跑：权重缺省 = trained.npz（int8 量化）；SH/表必须与 mem/ 同一套
        # （per-channel 表不在 params.svh 里，所以用 quantize.calibrate 重算而不是只 read_sh）
        weights = weights if weights is not None else quantize.build_weights()[0]
        _sh, _ma, _p, _e, _tb = quantize.calibrate(weights, luts)
        sh = sh or _sh
        tables = tables or _tb
    OUT.mkdir(parents=True, exist_ok=True)
    golden = build(weights, luts, sh, tables)

    (OUT / "prompt.mem").write_text(
        "\n".join(str(t) for t in PROMPT) + "\n", encoding="utf-8")
    (ROOT / "mem" / "prompt.mem").write_text(
        "\n".join(str(t) for t in PROMPT) + "\n", encoding="utf-8")
    (OUT / "golden.json").write_text(
        json.dumps(golden, ensure_ascii=False) + "\n", encoding="utf-8")
    am = [s["argmax"] for s in golden["steps"]]
    print(f"[vectors] prompt={PROMPT!r} 8 步 argmax={am} -> {OUT}")
    return golden


if __name__ == "__main__":
    main()
