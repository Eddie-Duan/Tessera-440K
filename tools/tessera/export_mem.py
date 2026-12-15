# -*- coding: utf-8 -*-
"""Tessera-440K 权重与 LUT 落盘工具。

输出（全部在 mem/ 下）：
  w.mem          197,120 行 = 1 字节/行：前 196,608 行是 int4 打包（每字节 2 个，
                 低半字节在前）；尾部 512 行是 int8 的 4 个 γ（不能塞进 int4）
  <tensor>.mem   每个张量单独一个文件（元素值，未打包，便于人看/定点载入）
  rope_cos.mem / rope_sin.mem   1024 行 int16 Q15
  exp_lut.mem    33 行 8 位（EXP_LUT[0]=128，统一 8 位，d>32 记 0）
  silu_lut.mem   256 行 int8
  params.json    偏移表（字地址，16 权重/字）+ SH + scale + LUT 说明

单独运行：python tools/tessera/export_mem.py（SH 从 rtl/params.svh 读回）
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import quantize
import ref_int as R

ROOT = Path(__file__).resolve().parents[2]
MEM = ROOT / "mem"

NOTES = [
    "w.mem 的行单位 = 1 字节。权重区每字节装 2 个 int4（低半字节在前，"
    "即 w[2i] 在 bits[3:0]、w[2i+1] 在 bits[7:4]）；一个 64 位字 = 16 个权重。",
    "尾部 512 字节是 4 个 γ 的 int8 原值（γ=127 超出 int4 值域，不能打包）；"
    "因此 w.mem = 196,608 + 512 = 197,120 行（24,640 个 64 位字），比"
    "“纯 int4 的 196,864 行”多 512 字节，这是把 γ 留在 int8 的必然代价。",
    "params.json 的 offset 单位 = 16 权重字（wmem 64 位字地址）；elem_off 是"
    "解包后的元素下标（393,728 个），供 ref_int.from_mem 回读切片。",
    "L1 块起始按 0x38000 而非 CONTRACT 写的 0x36000：L0.down 占到 0x2E000+0xA000="
    "0x38000，若用 0x36000 会与 L0.down 重叠 8192 元素且总长只有 385,536≠393,728。"
    "本布局紧密打包，终点 0x60200 = 393,728（打包后 196,608 字节）。",
    "SH_ADD 由 quantize.RMS_TARGET 决定（int4 权重下残差 rms 自动变小，见"
    "results/python_selftest.log 备注 1/2）；quantize.RMS_TARGET=None 可退回纯公式。",
    "EXP_LUT[d] = round(128*exp(-d/4))，d=0..32；统一 8 位（128 = 1.0），DSP/ROM "
    "按 8 位字节存，d>32 记 0（softmax 里 d 先 clamp 到 31）。",
    "softmax 的 p = sat8((e*R)>>23)，R = floor(2^30/S)；p 上限自然是 128→sat8 127",
    "（AV 增益已由 SH_AV 吸收）。",
    "SILU_LUT[g+128] = sat8(round(silu(g)))，用 g 的整数单位（silu(127)≈127）。",
    "γ 初值 127（Q7≈1.0）；末层 norm 复用 L1.g2（CONTRACT 未定义独立末层 γ）。",
    "GQA：q 头 h 使用 kv 头 h//4（每 kv 头服务 4 个连续 q 头）。",
    "RoPE：头内相邻维成对 (2i, 2i+1)，表索引 pos*8+i。",
    "prompt.mem 由 gen_vectors.py 生成（8 个字节级 token）。",
]


def pack4(weights):
    """int4 元素流 → 打包字节（低半字节在前）；emb 不进这条流（它是 int8）"""
    elems = np.concatenate([np.asarray(weights[nm]).reshape(-1)
                            for nm, _o, r, c in R.LAYOUT
                            if not R.is_gamma(nm) and nm not in R.I8_TENSORS])
    assert elems.size == R.I4_PARAMS
    assert elems.size % 2 == 0
    pair = elems.reshape(-1, 2)
    return ((pair[:, 0] & 0xF) | ((pair[:, 1] & 0xF) << 4)).astype(np.int64)


def pack(weights):
    """整条 w.mem 字节流：int8 emb 区 + int4 权重区 + int8 γ 区（每行 1 字节）"""
    emb = np.concatenate([np.asarray(weights[nm]).reshape(-1) & 0xFF
                          for nm, _o, r, c in R.LAYOUT if nm in R.I8_TENSORS])
    gvals = np.concatenate([np.asarray(weights[nm]).reshape(-1) & 0xFF
                            for nm, _o, r, c in R.LAYOUT if R.is_gamma(nm)])
    assert emb.size == R.EMB_PARAMS and gvals.size == R.GAMMA_PARAMS
    buf = np.concatenate([emb, pack4(weights), gvals]).astype(np.int64)
    assert buf.size == R.WMEM_BYTES, buf.size
    return buf


def write_mem(path, arr):
    """一个文件一行一个十进制整数（权重字节是无符号 0..255；张量表是有符号值）"""
    flat = np.asarray(arr).reshape(-1)
    path.write_text("\n".join(str(int(v)) for v in flat) + "\n", encoding="utf-8")
    return flat.size


def main(weights=None, scales=None, luts=None, sh=None, tables=None):
    if weights is None or scales is None:
        q = quantize.main()
        weights, scales = q["weights"], q["scales"]
        tables = tables or q["tables"]
    luts = luts or R.default_luts()
    sh = sh or quantize.read_sh()
    MEM.mkdir(parents=True, exist_ok=True)

    buf = pack(weights)
    n = write_mem(MEM / "w.mem", buf)
    assert n == R.WMEM_BYTES, n
    for name, _, rows, cols in R.LAYOUT:
        write_mem(MEM / (name.replace(".", "_") + ".mem"), weights[name])
    write_mem(MEM / "rope_cos.mem", luts["cos"])
    write_mem(MEM / "rope_sin.mem", luts["sin"])
    write_mem(MEM / "exp_lut.mem", luts["exp"])
    write_mem(MEM / "silu_lut.mem", luts["silu"])

    # ---- per-channel 重量化表（MUL：Q7 尾数；SH：右移量）
    tables = tables or {}
    per_row, mul_all, sh_all = {}, [], []
    for name, rows in R.table_rows():
        if name == "lm":                       # LM Head 恒等（见 NOTES）
            mul = np.full(rows, 127, dtype=np.int64)
            shq = np.zeros(rows, dtype=np.int64)
        elif name in tables:
            mul, shq = tables[name]
        else:
            continue
        mf, sf = f"mul_{name.replace('.', '_')}.mem", f"sh_{name.replace('.', '_')}.mem"
        write_mem(MEM / mf, mul)
        write_mem(MEM / sf, shq)
        per_row[name] = {"mul": mf, "sh": sf, "rows": rows}
        mul_all.append(mul)
        sh_all.append(shq)
    # 行基址（顺序 = table_rows()），RTL 用 T_<NAME> 索引
    base, per_row2 = 0, {}
    for name, rows in R.table_rows():
        t = per_row.get(name)
        if t is not None:
            t["base"] = base
            per_row2[name] = t
        base += rows
    per_row = per_row2
    write_mem(MEM / "mul_all.mem", np.concatenate(mul_all))
    write_mem(MEM / "sh_all.mem", np.concatenate(sh_all))

    notes = list(NOTES)
    if R.F != 320:
        tiers = (R.WMEM_WORDS + 32767) // 32768   # 每 32,768 字 = 64 个 RAMB36（64 位宽 × 512 深）
        notes.append(
            f"FFN 扩容实验（FFN={R.F}，默认 320）：参数 {R.TOTAL_PARAMS:,} 元素；"
            f"w.mem {R.WMEM_BYTES:,} 字节 = {R.WMEM_WORDS:,} 字（{tiers} 个 32K 字档，"
            f"约 {tiers * 64} 个 RAMB36 等效）；per-row 表 {R.TABLE_TOTAL} 行；"
            f"L0/L1 的 gate/up 行数与 down 列数 = {R.F}。")
    params = {
        "ffn": int(R.F),
        "total": int(R.EMB_PARAMS + R.I4_PARAMS + R.GAMMA_PARAMS),  # 393,728 元素
        "lines": int(buf.size),                        # 197,120：w.mem 行数（字节）
        "wmem_words": R.WMEM_WORDS,                    # 24,640：64 位字数
        "packing": "int4 低半字节在前，每字节 2 个；64 位字 = 16 个权重；"
                   "尾部 512 字节为 int8 γ",
        "offset_unit": "16 权重（wmem 64 位字地址）",
        "table_unit": "行（每行一组 MUL/SH，MUL∈[64,127] Q7，SH∈[0,15]）",
        "seed": quantize.SEED,
        "layout": [{"name": nm, "offset": off // 16, "offset_hex": f"0x{bo:05X}",
                    "elem_off": off, "words": (r * c + 15) // 16,
                    "rows": r, "cols": c, "size": r * c,
                    "file": nm.replace(".", "_") + ".mem"}
                   for nm, off, bo, r, c in R.packed_layout()],
        "per_row": per_row,
        "table_total": R.TABLE_TOTAL,
        "sh": {k: int(sh[k]) for k in R.SH_KEYS},
        "scales": {k: float(v) for k, v in scales.items()},
        "luts": {
            "exp_lut": {"file": "exp_lut.mem", "len": 33, "q": "8bit", "one": 128,
                        "step": R.EXP_STEP, "prob_sh": 23},
            "silu_lut": {"file": "silu_lut.mem", "len": 256, "q": "int8"},
            "rope_cos": {"file": "rope_cos.mem", "len": 1024, "q": "Q15", "shape": [128, 8]},
            "rope_sin": {"file": "rope_sin.mem", "len": 1024, "q": "Q15", "shape": [128, 8]},
        },
        "notes": notes,
    }
    (MEM / "params.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[export] mem/w.mem = {n} 行（{R.WMEM_WORDS} 字）；张量文件 {len(R.LAYOUT)} 个；"
          f"LUT 4 个；per-row 表 {len(per_row)} 张 / {R.TABLE_TOTAL} 行")
    return buf, params


if __name__ == "__main__":
    main()
