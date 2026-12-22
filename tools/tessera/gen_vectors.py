# -*- coding: utf-8 -*-
"""Tessera-440K 对拍向量生成（v21 BPE 9-bit 协议）。

输出（results/vectors/）：
  prompt.mem   默认 prompt 的 12 个 BPE token（9-bit：0..511，0=EOS），一行一个十进制
  golden.json  prefill 后 8 步的 logits（每步 512 个整数）+ argmax +
                第 0 层注意力分数/概率 + KV 内容 + 各算子中间量，供 RTL 逐步对拍

单独运行：python tools/tessera/gen_vectors.py（SH 从 rtl/params.svh 读回）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import quantize
import ref_int as R

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "vectors"

# BPE 辅助（prompt 口径唯一来源）：tools/tessera/bpe/emit_rtl_tables.py
_BPE_DIR = Path(__file__).resolve().parent / "bpe"
if str(_BPE_DIR) not in sys.path:
    sys.path.insert(0, str(_BPE_DIR))
import emit_rtl_tables as BPE  # noqa: E402

# 演示 prompt（BPE 9-bit）："It was the best of times, it was" → 12 个 token。
# 板上 NGEN=48，所以这 12 个 prompt token 后面会接 48 个生成 token。
PROMPT = BPE.encode_text(BPE.DEFAULT_TEXT)
assert PROMPT == [39, 93, 162, 121, 62, 409, 149, 287, 355, 170, 83, 135], PROMPT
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
    """跑 prompt 的 8 步，返回 golden 字典（tables = per-channel MUL/SH；prompt 为 BPE 9-bit）"""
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
            note = f"prefill 末位(pos={len(PROMPT) - 1})"
        else:
            logits = model.decode_one(steps[-1]["argmax"], dbg=dbg)
            note = "decode 单 token"
        steps.append(_step(s, logits, dbg, model, note))
    return {
        "meta": {
            "prompt": BPE.DEFAULT_TEXT,
            "tokens": list(PROMPT),
            "n_steps": N_STEPS,
            "TMAX": R.TMAX,
            "seed": quantize.SEED,
            "sh": {k: int(sh[k]) for k in R.SH_KEYS},
            "token_bits": 9,
            "vocab": BPE.V,
            "eos_id": BPE.EOS_ID,
            "calib_tokens": list(quantize.CALIB_PROMPT),
        "calib_text": quantize.CALIB_TEXT,
            "说明": f"step0 的 logits 来自 prefill 的第 {len(PROMPT) - 1} 位"
                    f"（预测第 {len(PROMPT) + 1} 个 token）；"
                    "step s 的输入是 step s-1 的 argmax。logits 为 int32；token 为 9-bit（0..511，0=EOS）。",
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
    print(f"[vectors] prompt={PROMPT!r}（{len(PROMPT)} token，BPE 9-bit）"
          f" {N_STEPS} 步 argmax={am} -> {OUT}")
    return golden


if __name__ == "__main__":
    main()
