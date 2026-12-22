# -*- coding: utf-8 -*-
"""Tessera-440K 权重与 LUT 落盘工具（int8 权重口径，docs/66 §2；v21 BPE 9-bit 协议）。

输出（全部在 mem/ 下）：
  w.mem          393,216 行 = 1 字节/行：连续 int8 平铺流（= ROM 容量 A_TOTAL）
                 L=2,F=320：emb(65,536) → L0.wq/.../down → L1.wq/.../down，共 393,216 B；
                 L=4,F=104：emb(65,536) → L0..L3（每层 80,896 B），共 389,120 B，
                 尾部补 4,096 个零到 393,216 B（容量不变，6 个 16,384 深数组不变）。
                 行主序、无 padding（每行 128/104/320 B）；每行一个十进制字节 0..255。
  gamma.mem      GAMMA_BYTES 行 = 1 字节/行：γ 2L×128（L=2: 512 B；L=4: 1,024 B），不在 w.mem 里。
  <tensor>.mem   每个张量单独一个文件（有符号元素值，未打包，便于人看/定点载入）
  rope_cos.mem / rope_sin.mem   1024 行 int16 Q15
  exp_lut.mem    33 行 8 位（EXP_LUT[0]=128，统一 8 位，d>32 记 0）
  silu_lut.mem   256 行 int8
  prompt.mem     12 行（BPE 9-bit，默认 prompt "It was the best of times, it was"）
  hex/detok.mem  512 行 × 64-bit hex（BPE detok 表：word={b6..b0,len}，id0=EOS len=0）
  params.json    偏移表（A_* 字节偏移 / AN_* = byte/4 的 32-bit 字偏移）+ SH + scale + LUT 说明

单独运行：python tools/tessera/export_mem.py（SH 从 rtl/params.svh 读回）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import quantize
import ref_int as R

ROOT = Path(__file__).resolve().parents[2]
MEM = ROOT / "mem"

# BPE 辅助（prompt 口径）：tools/tessera/bpe/emit_rtl_tables.py
_BPE_DIR = Path(__file__).resolve().parent / "bpe"
if str(_BPE_DIR) not in sys.path:
    sys.path.insert(0, str(_BPE_DIR))
import emit_rtl_tables as BPE  # noqa: E402

NOTES = [
    "int8 平铺（docs/66 §2）：w.mem 每行 = 1 个 int8 权重（十进制字节 0..255），"
    "顺序 = emb(65,536 B) → L0.wq 16,384 → L0.wk 4,096 → L0.wv 4,096 → L0.wo 16,384 → "
    "L0.gate 40,960 → L0.up 40,960 → L0.down 40,960 → L1 同 L0；总 393,216 B。",
    "每行 128 B（wq/wk/wv/wo、gate/up）或 320 B（down）都是 4 的倍数，无 padding。",
    "64-bit 权重口（v28+）：w0..w5 六个 16,384×32 数组，同址读 w_{2p}/w_{2p+1} 拼 64-bit 字"
    "（低 32 = w_{2p}，高 32 = w_{2p+1}）；64-bit 字下标 k → pair = k>>14（0/1/2）、"
    "off = k&0x3fff；各 16,384 行 × 8 hex。",
    "γ 4×128 = 512 B 单独放 gamma.mem（行号 = elem_off − 393,216）；"
    "hex 为 mem/hex/gram.mem：64 行 × 16 hex，gram[r*16+q] = γ 行 r 的第 q 个 64-bit 字"
    "（r=0..3 → L0.g1,L0.g2,L1.g1,L1.g2；字节 8q 在 bit[7:0]）。",
    "A_* = 字节偏移（w.mem 行号）；AN_* = 32-bit 字偏移（= A_*/4，RTL 的 wbase 用这个）。"
    "elem_off 是 LAYOUT 元素流下标（权重 byte_off == elem_off；γ byte_off = elem_off − 393,216）。",
    "L1 块起始按 0x38000 而非 CONTRACT 写的 0x36000：L0.down 占到 0x2E000+0xA000="
    "0x38000，若用 0x36000 会与 L0.down 重叠 8192 元素且总长只有 385,536≠393,728。"
    "本布局紧密打包，终点 0x60200 = 393,728（权重区 393,216 B）。",
    "权重量化：per-tensor denom=127,qmin=-127（emb 与全部线性权重同规则）；"
    "γ 为 round+clamp(-127,127)（Q7，127≈1.0）。SH_ADD 由 quantize.RMS_TARGET 决定。",
    "EXP_LUT[d] = round(128*exp(-d/4))，d=0..32；统一 8 位（128 = 1.0），DSP/ROM "
    "按 8 位字节存，d>32 记 0（softmax 里 d 先 clamp 到 31）。",
    "softmax 的 p = sat8((e*R)>>23)，R = floor(2^30/S)；p 上限自然是 128→sat8 127"
    "（AV 增益已由 SH_AV 吸收）。",
    "SILU_LUT[g+128] = sat8(round(silu(g)))，用 g 的整数单位（silu(127)≈127）。",
    "γ 初值 127（Q7≈1.0）；末层 norm 复用 L1.g2（CONTRACT 未定义独立末层 γ）。",
    "GQA：q 头 h 使用 kv 头 h//4（每 kv 头服务 4 个连续 q 头）。",
    "RoPE：头内相邻维成对 (2i, 2i+1)，表索引 pos*8+i。",
    "v21 BPE 9-bit 协议：token id ∈ [0,511]（9-bit），0 = EOS（detokenize 输出 0 字节）。"
    "prompt.mem 由 gen_vectors.py 生成（默认 BPE prompt \"It was the best of times, it was\" 的 12 个 token），"
    "mem/hex/prompt.mem 每行 3 hex；mem/hex/detok.mem 512 行 × 16 hex（64-bit："
    "word={b6..b0,len}，len=bits[7:0]∈[0,7]，byte i=bits[8*(i+1)+:8]，id0 len=0）。",
]


def pack(weights):
    """整条 int8 平铺流 → (w.mem 字节流, gamma.mem 字节流)

    * w.mem：LAYOUT 顺序里除 γ 外的全部张量（emb + 7L 个线性矩阵），每元素 1 字节，
      共 WEIGHT_PARAMS 字节；然后补零到 ROM 容量 WMEM_BYTES（L=4 时 +4,096 B）。
    * gamma.mem：γ 2L×128（LAYOUT 顺序），每元素 1 字节，共 GAMMA_BYTES。
    """
    wvals = np.concatenate([np.asarray(weights[nm]).reshape(-1) & 0xFF
                            for nm, _o, _r, _c in R.LAYOUT if not R.is_gamma(nm)])
    gvals = np.concatenate([np.asarray(weights[nm]).reshape(-1) & 0xFF
                            for nm, _o, _r, _c in R.LAYOUT if R.is_gamma(nm)])
    assert wvals.size == R.WEIGHT_PARAMS, (wvals.size, R.WEIGHT_PARAMS)
    assert gvals.size == R.GAMMA_BYTES, (gvals.size, R.GAMMA_BYTES)
    if wvals.size < R.WMEM_BYTES:                 # L=4：尾部零填充到 ROM 容量
        wvals = np.concatenate([wvals, np.zeros(R.WMEM_BYTES - wvals.size, dtype=wvals.dtype)])
    assert wvals.size == R.WMEM_BYTES, (wvals.size, R.WMEM_BYTES)
    return wvals.astype(np.int64), gvals.astype(np.int64)


def write_mem(path, arr):
    """一个文件一行一个十进制整数（权重字节是无符号 0..255；张量表是有符号值）"""
    flat = np.asarray(arr).reshape(-1)
    path.write_text("\n".join(str(int(v)) for v in flat) + "\n", encoding="utf-8")
    return flat.size


def _layout_entry(nm, off, bo, r, c):
    e = {"name": nm, "elem_off": off, "byte_off": bo,
         "offset_hex": f"0x{bo:05X}", "rows": r, "cols": c, "size": r * c,
         "file": nm.replace(".", "_") + ".mem"}
    if R.is_gamma(nm):
        e.update({"region": "gamma.mem", "gram_word0": bo // 8})
    else:
        e.update({"region": "w.mem", "offset": bo, "an_word": bo // 4,
                  "words": (r * c + 3) // 4})
    return e


def main(weights=None, scales=None, luts=None, sh=None, tables=None):
    if weights is None or scales is None:
        q = quantize.main()
        weights, scales = q["weights"], q["scales"]
        tables = tables or q["tables"]
    luts = luts or R.default_luts()
    sh = sh or quantize.read_sh()
    MEM.mkdir(parents=True, exist_ok=True)

    wbuf, gbuf = pack(weights)
    n = write_mem(MEM / "w.mem", wbuf)
    assert n == R.WMEM_BYTES, n
    ng = write_mem(MEM / "gamma.mem", gbuf)
    assert ng == R.GAMMA_BYTES, ng
    for name, _, rows, cols in R.LAYOUT:
        write_mem(MEM / (name.replace(".", "_") + ".mem"), weights[name])
    write_mem(MEM / "rope_cos.mem", luts["cos"])
    write_mem(MEM / "rope_sin.mem", luts["sin"])
    write_mem(MEM / "exp_lut.mem", luts["exp"])
    write_mem(MEM / "silu_lut.mem", luts["silu"])

    # ---- per-channel 重量化表（MUL：Q7 尾数或 Q15 16-bit；SH：右移量，Q15 时存 SH+8）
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

    if (R.L, R.F) == (2, 320):
        notes = list(NOTES)
    else:
        notes = [
            f"P1 形状 L={R.L}, FFN={R.F}：{R.TOTAL_PARAMS:,} 参数。w.mem 数据 "
            f"{R.WEIGHT_PARAMS:,} B（emb 65,536 B + 每层 80,896 B × {R.L} 层），"
            f"尾部零填充 {R.WMEM_BYTES - R.WEIGHT_PARAMS:,} B 到 ROM 容量 {R.WMEM_BYTES:,} B"
            f"（A_TOTAL 不变；6 个 16,384×32-bit 数组 / 98,304 字不变）。",
            "每层 80,896 B（10,112 个 64-bit 字）：wq 16,384 → wk 4,096 → wv 4,096 → wo 16,384 → "
            "gate 13,312 → up 13,312 → down 13,312；行 128/32/32/128/104/104/128 B 都是 4 的倍数，"
            "无 padding；层 l 起始 A = 65,536 + l×80,896（L0=65536, L1=146432, L2=227328, L3=308224）。",
            f"γ {2*R.L}×128 = {R.GAMMA_BYTES:,} B 单独放 gamma.mem（byte_off = elem_off − {R.WEIGHT_PARAMS:,}）；"
            f"hex 为 mem/hex/gram.mem：{R.GAMMA_WORDS} 行 × 16 hex（r=0..{2*R.L-1} → "
            + ",".join(f"L{l}.g{k}" for l in range(R.L) for k in (1, 2)) + "）。",
            "64-bit 权重口（v28+）：w0..w5 六个 16,384×32 数组，同址读 w_{2p}/w_{2p+1} 拼 64-bit 字"
            "（低 32 = w_{2p}，高 32 = w_{2p+1}）。",
            "A_* = 字节偏移（w.mem 行号）；AN_* = 32-bit 字偏移（= A_*/4，RTL 的 wbase 用这个）。"
            "elem_off 是 LAYOUT 元素流下标（权重 byte_off == elem_off；γ byte_off = elem_off − WEIGHT_PARAMS）。",
            "per-channel 表 T_*：每层 656 行（wq@0, wk@128, wv@160, wo@192, gate@320, up@424, down@528），"
            f"T_LM = {R.TABLE_TOTAL - 512}，T_TOTAL = {R.TABLE_TOTAL}；mul.mem/sh.mem 各 {R.TABLE_TOTAL} 行。"
            "LM Head 恒等行（MUL=127, SH=0，512 行）。",
            "末层 norm 复用 L3.g2（CONTRACT 未定义独立末层 γ）。GQA/RoPE/LUT/协议说明同 L2F320 版本。",
        ]
    params = {
        "layout_version": "p1",
        "layers": int(R.L),
        "ffn": int(R.F),
        "total": int(R.TOTAL_PARAMS),                  # 393,728 参数（= w.mem + gamma.mem）
        "weight_params": int(R.WEIGHT_PARAMS),         # w.mem 数据字节（L=2: 393,216；L=4: 389,120）
        "gamma_params": int(R.GAMMA_PARAMS),           # γ 参数/字节（L=2: 512；L=4: 1,024）
        "wmem_capacity": int(R.WMEM_BYTES),            # ROM 容量 393,216 B（= A_TOTAL）
        "wmem_data": int(R.WEIGHT_PARAMS),
        "wmem_pad": int(R.WMEM_BYTES - R.WEIGHT_PARAMS),   # L=2: 0；L=4: 4,096（尾部零填充）
        "layer_stride_bytes": int(R.LAYER_STRIDE_BYTES),   # L=2: 163,840；L=4: 80,896
        "layer_stride_words": int(R.LAYER_STRIDE_WORDS),   # 64-bit 字（L=4: 10,112）
        "lines": int(wbuf.size),                       # 393,216：w.mem 行数（字节，含零填充）
        "gamma_lines": int(gbuf.size),                 # γ 字节数（L=2: 512；L=4: 1,024）
        "gram_words": int(R.GAMMA_WORDS),              # gram.mem 行数（L=2: 64；L=4: 128）
        "wmem_words": int(R.WMEM_WORDS),               # 98,304：32-bit 字数（= AN_TOTAL）
        "n_arrays": 6, "array_depth": int(R.WROM_DEPTH), "word_bits": 32,
        "packing": "int8 平铺：1 字节/权重；w.mem = emb + 全部 linears（行主序无 padding）+ 尾部零填充到 ROM 容量；"
                   "γ 单独 gamma.mem；每 4 字节 = 1 个 32-bit 小端字",
        "offset_unit": "字节（A_* = w.mem 行号）；AN_* = byte/4（32-bit 字偏移）",
        "table_unit": ("行（每行一组 MUL/SH；MUL 为 16-bit Q15 尾数，SH 存 SH+8 —— 语义仍是 shift=7+SH，即 15+SH_raw）"
                       if getattr(quantize, "Q15", False) else
                       "行（每行一组 MUL/SH，MUL∈[64,127] Q7，SH∈[0,15]）"),
        "q15": bool(getattr(quantize, "Q15", False)),
        "seed": quantize.SEED,
        "layout": [_layout_entry(nm, off, bo, r, c)
                   for nm, off, bo, r, c in R.an_layout()],
        "per_row": per_row,
        "table_total": R.TABLE_TOTAL,
        "protocol": {
            "name": "BPE 9-bit",
            "token_bits": 9,
            "vocab": BPE.V,
            "eos_id": BPE.EOS_ID,
            "prompt_file": "prompt.mem",
            "prompt_hex": "hex/prompt.mem",
            "default_prompt_text": BPE.DEFAULT_TEXT,
            "default_prompt_tokens": BPE.encode_text(BPE.DEFAULT_TEXT),
            "detok_file": "hex/detok.mem",
            "detok_lines": BPE.V,
            "detok_word_bits": 64,
            "detok_format": "word={b6..b0,len}: len=bits[7:0] (0..7), byte i=bits[8*(i+1)+:8]; id0=EOS len=0",
        },
        "calib": {
            "prompt_text": quantize.CALIB_TEXT,
            "tokens": list(quantize.CALIB_PROMPT),
            "n": len(quantize.CALIB_PROMPT),
        },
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
    print(f"[export] mem/w.mem = {n} 行（{R.WMEM_WORDS} 个 32-bit 字）；"
          f"mem/gamma.mem = {ng} 行；张量文件 {len(R.LAYOUT)} 个；"
          f"LUT 4 个；per-row 表 {len(per_row)} 张 / {R.TABLE_TOTAL} 行")
    return wbuf, params


if __name__ == "__main__":
    main()
