# -*- coding: utf-8 -*-
"""Tessera-440K（v21：int8 权重 + BPE 9-bit 协议）一条命令跑完：
quantize → export_mem → gen_vectors → make_hexmem → gen_board_prompts → 自检。

用法：TESS_FFN=320 python tools/tessera/run_all.py
结论写进 results/python_selftest.log（PASS / WARN / FAIL）。

自检项：
  1. 参数量 = 393,728（FFN=320；int8 部署只支持 320）
  2. BFP 量化往返相对误差 < 2%
  3. 两次运行完全一致（确定性）
  4. int 模型 vs fp32 对照模型 logits 余弦 > 0.98（实数口径 + 同网格口径）
  5. prefill / decode 两条路径结果完全一致（同一段计算代码，只有 T 不同）
  6. 标定得到的 |y32| 不溢出 int32
  7. 从 mem/ 回读的模型与内存模型逐位一致
  8. int8 数据契约（docs/66 §2）：总字节 393,216 + 512 = 393,728、3×32-bit 平铺数组
     边界（AN_TOTAL=98,304，6 数组 × 16,384 字，k>>14=pair、k&0x3fff=addr）、A/AN 单位
     一致（AN = byte/4，params.svh 与 params.json 逐块对齐）、per-tensor 文件与
     hexmem（w0..w5/gram）打包自洽
  9. golden 重算：results/vectors/golden.json 与重算逐 logit 一致、from_mem 回读复现、
     golden_board_prompts.json 三 prompt 的 48 token 序列与 from_mem 贪心一致
 10. ref_int vs Torch TessNet(hard=True + int8 权重) 逐 logit 相等（check_i8_torch）
 11. v21 BPE 9-bit 协议：token ∈ [0,511]、默认 prompt 12 token、prompt.mem 12 行 3 hex、
     detok.mem 512 行 × 16 hex（{b6..b0,len}，id0 len=0）、board 三 prompt 编码/text 一致
"""

from __future__ import annotations

import os

# v34 生产默认：q15 重量化尾数（16-bit MUL）+ 长标定 128-token 窗，与 mem/ 里已提交的产物一致。
# 回退 v33（L4F104，Q7 + 5-token）或 v27/L2F320 口径：显式设 TESS_Q15=0 / TESS_CALIB_LONG=0（见 README §5）。
os.environ.setdefault("TESS_Q15", "1")
os.environ.setdefault("TESS_CALIB_LONG", "1")

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

# BPE 辅助（tokenizer/prompt 口径）：tools/tessera/bpe/emit_rtl_tables.py
_BPE_DIR = Path(__file__).resolve().parent / "bpe"
if str(_BPE_DIR) not in sys.path:
    sys.path.insert(0, str(_BPE_DIR))
import emit_rtl_tables as BPE  # noqa: E402

import check_i8_torch
import export_mem
import gen_board_prompts
import gen_vectors
import make_hexmem
import quantize
import ref_int as R

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
VEC = RESULTS / "vectors"
LOG = RESULTS / "python_selftest.log"
COS_MIN = 0.98              # 任务给的 fp32 对照阈值
PROMPT = gen_vectors.PROMPT


def _cos(a, b):
    """余弦相似度（只用于 fp32 对照，不进整数通路）"""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _fmt(r):
    """把布尔结果统一成 (状态, 说明)"""
    return r if isinstance(r[0], str) else ("PASS" if r[0] else "FAIL", r[1])


# ------------------------------------------------------------------- 自检
def check_params():
    """1. 参数量（L=2,F=320：393,728；P1 L=4,F=104：390,144）"""
    n = sum(r * c for _, _, r, c in R.LAYOUT)
    ok = ((R.L, R.F) in R.ALLOWED_SHAPES) and (n == R.TOTAL_PARAMS)
    ok = ok and (n == R.WEIGHT_PARAMS + R.GAMMA_PARAMS) and (R.TOTAL_PARAMS in (393728, 390144))
    return ok, (f"参数量 = {n:,}（L={R.L}, FFN={R.F}；w.mem 数据 {R.WEIGHT_PARAMS:,} B + "
                f"γ {R.GAMMA_PARAMS:,} B = {R.WEIGHT_PARAMS + R.GAMMA_PARAMS:,}；"
                f"ROM 容量 {R.WMEM_BYTES:,} B）")


def check_bfp():
    """2. BFP 往返：整数向量量化再反量化，向量 L2 相对误差"""
    rng = np.random.default_rng(7)
    worst, detail = 0.0, []
    for kind, v in (("normal×1000", np.rint(rng.normal(0, 1000, 128))),
                    ("uniform×200", np.rint(rng.uniform(-200, 200, 128)))):
        v = v.astype(np.int64)
        q, k = R.bfp_quantize_k(v)
        rel = float(np.linalg.norm(R.bfp_dequantize(q, k) - v) / np.linalg.norm(v))
        worst = max(worst, rel)
        detail.append(f"{kind}: k={int(k[0])}, rel={rel * 100:.3f}%")
    probe = np.array([-127, -3, 0, 5, 127], dtype=np.int64)
    ident = np.array_equal(R.bfp_quantize(probe), probe)
    return (worst < 0.02 and ident), \
        f"BFP 往返相对误差 max = {worst * 100:.3f}% (< 2%)；" + \
        "；".join(detail) + f"；int8 输入恒等 = {ident}"


def _mk(q, sh=None, tables=None):
    """按当前 int8 权重 + per-channel 表构造整数参考模型"""
    tables = tables if tables is not None else q["tables"]
    mul = {k: v[0] for k, v in tables.items()}
    shq = {k: v[1] for k, v in tables.items()}
    return R.Tessera(q["weights"], q["luts"], sh or q["sh"], mul, shq)


def _logits_only(g):
    return [(s["logits"], s["argmax"]) for s in g["steps"]]


def check_determinism(q, golden1):
    """3. 确定性：重新生成权重 + 重跑向量，逐字节比较"""
    w2 = quantize.build_weights()[0]
    same_w = all(np.array_equal(q["weights"][k], w2[k]) for k in q["weights"])
    golden2 = gen_vectors.build(w2, q["luts"], q["sh"], q["tables"], trace=False)
    h1 = hashlib.md5(json.dumps(_logits_only(golden1)).encode()).hexdigest()
    h2 = hashlib.md5(json.dumps(_logits_only(golden2)).encode()).hexdigest()
    return (same_w and h1 == h2), \
        f"两次运行 logits 完全一致 = {h1 == h2}（md5 {h1[:12]}），权重一致 = {same_w}"


def diag_fp32(q):
    """4 的数据：int 模型 vs fp32 对照（实数口径 / 同网格口径）"""
    m = _mk(q)
    li = m.prefill(PROMPT)
    f_real = R.TesseraFP32(m)                       # 纯实数（不取整）
    f_grid = R.TesseraFP32(m)
    f_grid.round_to_grid = True                     # 激活落到同一量化网格
    lr = f_real.prefill(PROMPT)
    lg = f_grid.prefill(PROMPT)
    return {
        "li": li,
        "cos_real": _cos(li[-1], lr[-1]),
        "cos_grid": _cos(li[-1], lg[-1]),
        "worst": min(_cos(li[i], lr[i]) for i in range(len(li))),
        "agree": sum(int(np.argmax(a) == np.argmax(b)) for a, b in zip(li, lr)),
    }


def check_fp32(fd):
    """4. int 模型 vs fp32 对照：实数口径（主）与同网格口径（结构证据）"""
    ok = fd["cos_real"] > COS_MIN
    return ok, (f"末位余弦：实数口径 {fd['cos_real']:.4f}、同网格口径 {fd['cos_grid']:.4f}"
                f"（阈值 {COS_MIN}，{'达标' if ok else '未达标'}）；"
                f"逐位最小余弦 {fd['worst']:.4f}；"
                f"逐位 argmax 与 fp32 一致 {fd['agree']}/{len(fd['li'])}")


def check_paths(q):
    """5. prefill(T=len(PROMPT)) 与 prefill(T=4)+decode 逐步，末位 logits 必须完全相同"""
    a = _mk(q)
    la = a.prefill(PROMPT)[-1]
    b = _mk(q)
    b.prefill(PROMPT[:4])
    lb = None
    for tok in PROMPT[4:]:
        lb = b.decode_one(tok)
    same = np.array_equal(la, lb)
    n = len(PROMPT)
    return (same and a.pos == b.pos == n), \
        (f"prefill({n}) 与 prefill(4)+decode×{n - 4} 的末位 logits 完全一致 = {same}，"
         f"pos={a.pos}/{b.pos}")


def check_i32(q):
    """6. 标定记录的 max|y32| 全部在 int32 范围内"""
    top = max(q["maxabs"].values())
    return top < 2 ** 31, f"标定 max|y32| 上界 = {top:,}（int32 上限 2,147,483,647）"


def check_mem(q):
    """7. 从 mem/ 回读（w.mem + gamma.mem + params.json + LUT）跑出同样的 logits"""
    a = _mk(q)
    la = a.prefill(PROMPT)
    b = R.Tessera.from_mem(ROOT / "mem")
    lb = b.prefill(PROMPT)
    same = (np.array_equal(la, lb) and b.sh == a.sh
            and all(np.array_equal(a.mul[k], b.mul[k]) and np.array_equal(a.shq[k], b.shq[k])
                    for k in a.mul))
    return same, f"mem/（w.mem+gamma.mem）回读后 logits/SH/per-channel 表与内存模型完全一致 = {same}"


def _svh_ints(text):
    """解析 params.svh 的 `localparam int NAME = N;` → {NAME: N}"""
    out = {}
    for m in re.finditer(r"localparam\s+int\s+([A-Za-z0-9_]+)\s*=\s*(-?\d+)\s*;", text):
        out[m.group(1)] = int(m.group(2))
    return out


def _read_dec(path):
    return np.loadtxt(path, dtype=np.int64).reshape(-1)


def check_i8_contract(q, params, buf, gbuf):
    """8. int8 数据契约（docs/66 §2）：总字节 / 数组边界 / A-AN 单位一致 / 打包自洽"""
    msgs, ok = [], True

    def req(cond, text):
        nonlocal ok
        cond = bool(cond)
        ok = ok and cond
        msgs.append(("✓" if cond else "✗") + text)

    a = R.an_layout()
    wblocks = [e for e in a if not R.is_gamma(e[0])]
    gblocks = [e for e in a if R.is_gamma(e[0])]

    # ---- 总字节账：w.mem 恒 393,216 B（容量；L=4 含 4,096 B 零填充）+ gamma 2L×128 B = 参数量
    pad = R.WMEM_BYTES - R.WEIGHT_PARAMS
    req(R.WMEM_BYTES == R.A_TOTAL == 393216 and R.GAMMA_BYTES == R.G_TOTAL == R.GAMMA_PARAMS
        and R.WEIGHT_PARAMS + R.GAMMA_PARAMS == R.TOTAL_PARAMS and buf.size == R.WMEM_BYTES
        and gbuf.size == R.GAMMA_BYTES and pad >= 0 and pad % 4 == 0,
        f"总字节 = w.mem {buf.size:,} B（数据 {R.WEIGHT_PARAMS:,} B + 零填充 {pad:,} B）"
        f" + γ {R.GAMMA_BYTES} B（gamma.mem {gbuf.size} 行）= 数据 {R.WEIGHT_PARAMS + R.GAMMA_BYTES:,} B"
        f" = 参数量 {R.TOTAL_PARAMS:,}")
    req(R.AN_TOTAL == 98304 and R.AN_TOTAL * 4 == R.A_TOTAL
        and R.WMEM_WORDS == R.AN_TOTAL,
        f"AN_TOTAL = {R.AN_TOTAL:,} = A_TOTAL/4 = {R.A_TOTAL:,}/4（每字 4 个 int8）")

    # ---- 数组边界：6 个 32-bit 数组 × 16,384 字 = 98,304 字；k>>14=pair、k&0x3fff=addr
    req(R.N_ARRAYS == 6 and R.ARRAY_DEPTH == 16384
        and R.N_ARRAYS * R.ARRAY_DEPTH == R.AN_TOTAL,
        f"数组 {R.N_ARRAYS}×{R.ARRAY_DEPTH:,} 字 = {R.N_ARRAYS * R.ARRAY_DEPTH:,} 字 = AN_TOTAL"
        "（字下标 k → pair=k>>14∈{0,1,2}、addr=k&0x3fff∈[0,16384)；v28+ 同址拼 64-bit）")

    # ---- 布局：权重紧排 [0,WEIGHT_PARAMS)，γ 紧排 [0,GAMMA_BYTES)；每块 4 字节对齐
    wend = gend = 0
    cont = al4 = True
    for name, off, bo, rows, cols in a:
        size = rows * cols
        if R.is_gamma(name):
            cont = cont and (bo == gend)
            gend = bo + size
        else:
            cont = cont and (bo == wend)
            wend = bo + size
            al4 = al4 and (bo % 4 == 0) and (size % 4 == 0)
    req(cont and wend == R.WEIGHT_PARAMS and gend == R.G_TOTAL,
        f"布局紧排连续无重叠：w.mem 0..{wend:,}、gamma.mem 0..{gend}；"
        f"权重块 {len(wblocks)} + γ 块 {len(gblocks)}；w.mem 尾部零填充 {pad:,} B 到 {R.A_TOTAL:,} B")
    req(al4, "每个权重块 byte_off 与 size 均为 4 的倍数（天然 32-bit 字对齐）")

    # ---- 数组边界：每块 32-bit 字区间 [an_word, an_word+words) ⊂ [0, AN_TOTAL)（容量 98,304 字）
    bad = []
    for name, off, bo, rows, cols in wblocks:
        words = (rows * cols + 3) // 4
        w0, w1 = bo // 4, bo // 4 + words
        if not (0 <= w0 < w1 <= R.AN_TOTAL):
            bad.append(f"{name}[{w0},{w1}) 越界")
        if w0 // R.ARRAY_DEPTH not in (0, 1, 2, 3, 4, 5) or (w1 - 1) // R.ARRAY_DEPTH not in (0, 1, 2, 3, 4, 5):
            bad.append(f"{name} 数组号越界")
        if words * 4 != rows * cols:
            bad.append(f"{name} 字数非整")
    req(not bad, f"数组边界：全部权重字区间 ⊂ [0, {R.AN_TOTAL:,})，无块越界/跨到第 7 数组"
        + ("" if not bad else "；" + "; ".join(bad[:3])))

    # ---- A/AN 单位一致：AN_* = byte_off//4；params.svh 与 params.json 逐块对齐
    svh = _svh_ints((ROOT / "rtl" / "params.svh").read_text(encoding="utf-8"))
    entries = {e["name"]: e for e in params["layout"]}
    bad2, bad3 = [], []
    for name, off, bo, rows, cols in a:
        key = name.upper().replace(".", "_")
        e = entries.get(name)
        if e is None:
            bad2.append(f"{name} 不在 params.json")
            continue
        if R.is_gamma(name):
            idx = [n for n, *_ in gblocks].index(name)
            if not (e["byte_off"] == bo == idx * 128 and e["gram_word0"] == idx * 16
                    and e["region"] == "gamma.mem"):
                bad2.append(f"{name} gram 定位错")
            continue
        A, AN = svh.get(f"A_{key}"), svh.get(f"AN_{key}")
        words = (rows * cols + 3) // 4
        if A != bo or AN != bo // 4:
            bad2.append(f"{name}: svh A={A} AN={AN} 期望 {bo}/{bo // 4}")
        if not (e["offset"] == bo and e["byte_off"] == bo and e["an_word"] == bo // 4
                and e["words"] == words and e["an_word"] * 4 == e["offset"]
                and e["an_word"] == e["offset"] // 4):
            bad3.append(f"{name}: params.json an_word/offset 不一致")
    for k, want in (("A_TOTAL", R.A_TOTAL), ("AN_TOTAL", R.AN_TOTAL),
                    ("G_TOTAL", R.G_TOTAL), ("GN_TOTAL", R.GN_TOTAL)):
        if svh.get(k) != want:
            bad2.append(f"svh {k}={svh.get(k)} 期望 {want}")
    req(not bad2, "A_*/AN_* 逐块对齐：params.svh 的 A_*=byte_off、AN_*=byte_off/4、"
        "A_TOTAL/AN_TOTAL/G_TOTAL/GN_TOTAL 全部正确"
        + ("" if not bad2 else "；" + "; ".join(bad2[:3])))
    req(not bad3, "params.json 的 offset/an_word/words 与 LAYOUT 一致，且 an_word*4 == offset"
        + ("" if not bad3 else "；" + "; ".join(bad3[:3])))
    if "sh" in params:
        req(all(int(params["sh"][k]) == int(q["sh"][k]) for k in R.SH_KEYS),
            "params.json 的 sh 与标定 SH 一致")

    # ---- per-tensor 文件（len(LAYOUT)=19/37 个）与 w.mem/gamma.mem 字节自洽
    bad4 = []
    for name, off, bo, rows, cols in a:
        f = ROOT / "mem" / (name.replace(".", "_") + ".mem")
        if not f.exists():
            bad4.append(f"{name}: 缺 {f.name}")
            continue
        vals = _read_dec(f)
        size = rows * cols
        if vals.size != size or vals.min() < -127 or vals.max() > 127:
            bad4.append(f"{name}: 行数/取值越界")
            continue
        src = gbuf if R.is_gamma(name) else buf
        if not np.array_equal((vals & 0xFF).astype(np.int64), src[bo:bo + size].astype(np.int64)):
            bad4.append(f"{name}: 字节流与 w.mem/gamma.mem 不一致")
    req(not bad4, f"per-tensor 文件 {len(a)} 个与 w.mem/gamma.mem 字节逐位自洽（有符号 -127..127）"
        + ("" if not bad4 else "；" + "; ".join(bad4[:3])))

    # ---- mem/ 真源：w.mem / gamma.mem 行数与取值（w.mem 数据之后全为 0 填充）
    wf = _read_dec(ROOT / "mem" / "w.mem")
    gf = _read_dec(ROOT / "mem" / "gamma.mem")
    pad_zero = (pad == 0) or bool((wf[R.WEIGHT_PARAMS:] == 0).all())
    req(wf.size == R.WMEM_BYTES and wf.min() >= 0 and wf.max() <= 255
        and np.array_equal(wf[:R.WEIGHT_PARAMS], buf[:R.WEIGHT_PARAMS].astype(np.int64))
        and np.array_equal(wf, buf.astype(np.int64)) and pad_zero and gf.size == R.GAMMA_BYTES
        and gf.min() >= 0 and gf.max() <= 255 and np.array_equal(gf, gbuf.astype(np.int64)),
        f"mem/w.mem {wf.size:,} 行（0..255；数据 {R.WEIGHT_PARAMS:,} B + 尾部零填充 {pad:,} B）、"
        f"mem/gamma.mem {gf.size} 行，与 pack() 字节流一致")

    # ---- hexmem 打包自洽：w0..w5（6 数组 × 16,384 行 × 8 hex 小端；同址拼 64-bit 字）+ gram
    bad5 = []
    hexdir = ROOT / "mem" / "hex"
    arrs = []
    for ai in range(6):
        f = hexdir / f"w{ai}.mem"
        if not f.exists():
            bad5.append(f"缺 {f.name}")
            continue
        lines = [ln for ln in f.read_text(encoding="ascii").splitlines() if ln.strip()]
        if len(lines) != 16384 or any(not re.fullmatch(r"[0-9a-f]{8}", ln) for ln in lines):
            bad5.append(f"{f.name}: {len(lines)} 行/格式错")
            continue
        arrs.append(np.array([int(ln, 16) for ln in lines], dtype=np.uint32))
    if len(arrs) == 6:
        w64 = np.frombuffer(np.asarray(buf, dtype=np.uint8).tobytes(), dtype="<u8")
        if w64.size != 49152:
            bad5.append(f"w.mem 64-bit 字数 {w64.size} != 49,152")
        else:
            lo = (w64 & np.uint64(0xFFFFFFFF)).astype(np.uint32).reshape(3, 16384)
            hi = (w64 >> np.uint64(32)).astype(np.uint32).reshape(3, 16384)
            for pp in range(3):
                if not np.array_equal(arrs[2 * pp], lo[pp]) or not np.array_equal(arrs[2 * pp + 1], hi[pp]):
                    bad5.append(f"w{2 * pp}/w{2 * pp + 1} 还原字节流 != w.mem")
    gpath = hexdir / "gram.mem"
    if not gpath.exists():
        bad5.append("缺 gram.mem")
    else:
        glines = [ln for ln in gpath.read_text(encoding="ascii").splitlines() if ln.strip()]
        if len(glines) != R.GAMMA_WORDS or any(not re.fullmatch(r"[0-9a-f]{16}", ln) for ln in glines):
            bad5.append(f"gram.mem: {len(glines)} 行/格式错")
        else:
            gw = np.array([int(ln, 16) for ln in glines], dtype=np.uint64)
            g8 = np.empty(R.GAMMA_BYTES, dtype=np.uint8)
            for j in range(8):
                g8[j::8] = ((gw >> np.uint64(8 * j)) & np.uint64(0xFF)).astype(np.uint8)
            if not np.array_equal(g8.astype(np.int64), gbuf.astype(np.int64)):
                bad5.append("gram.mem 还原字节流 != gamma.mem")
    # 旧 hex/w.mem 不应再存在
    if (hexdir / "w.mem").exists():
        bad5.append("旧的 mem/hex/w.mem 仍存在（int8 不再使用）")
    req(not bad5, f"hexmem 自洽：w0..w5 各 16,384 行×8 hex（32-bit 小端；同址拼 64-bit 字）、gram {R.GAMMA_WORDS} 行×16 hex"
        "（64-bit 小端），还原字节流 == w.mem/gamma.mem；旧 hex/w.mem 已删"
        + ("" if not bad5 else "；" + "; ".join(bad5[:3])))
    return ok, "；".join(msgs)


def check_golden(q, golden):
    """9. golden 重算：stored golden.json == 本次重算；from_mem 复现 golden 与 board 贪心"""
    stored = json.loads((VEC / "golden.json").read_text(encoding="utf-8"))
    same_logits = all(
        s1["logits"] == s2["logits"] and s1["argmax"] == s2["argmax"]
        for s1, s2 in zip(stored["steps"], golden["steps"]))
    same_meta = (stored["meta"]["prompt"] == golden["meta"]["prompt"]
                 and stored["meta"]["tokens"] == golden["meta"]["tokens"]
                 and stored["meta"]["n_steps"] == golden["meta"]["n_steps"]
                 and stored["meta"].get("token_bits") == golden["meta"].get("token_bits") == 9
                 and stored["meta"].get("vocab") == golden["meta"].get("vocab") == 512
                 and stored["meta"]["sh"] == golden["meta"]["sh"])
    # from_mem 回读复现 golden.json（step0 = prefill 末位，step s 输入 = step s-1 argmax）
    m = R.Tessera.from_mem(ROOT / "mem")
    logits = m.prefill(PROMPT)[-1]
    ok_mem = (logits.tolist() == stored["steps"][0]["logits"])
    for s in range(1, len(stored["steps"])):
        lg = m.decode_one(stored["steps"][s - 1]["argmax"])
        ok_mem = ok_mem and (lg.tolist() == stored["steps"][s]["logits"])
    # board prompts：from_mem 贪心 48 token 与 golden_board_prompts.json 一致
    bp = json.loads((VEC / "golden_board_prompts.json").read_text(encoding="utf-8"))
    ok_board, bad_bp = True, []
    for name, prompt in gen_board_prompts.PROMPTS.items():
        got = gen_board_prompts.greedy(m, prompt, 48)
        if got != bp[name]["tokens"]:
            ok_board = False
            bad_bp.append(name)
    ok = same_logits and same_meta and ok_mem and ok_board
    return ok, (f"golden.json 与重算逐 logit/argmax 一致 = {same_logits}（meta 一致 = {same_meta}）；"
                f"from_mem 回读复现 {len(stored['steps'])} 步 logits = {ok_mem}；"
                f"board 三 prompt 48-token 贪心与 golden_board_prompts.json 一致 = {ok_board}"
                f"（First:\\n\\n tokens[0]={bp['First:\\n\\n']['tokens'][0]}、"
                f"ROMEO: tokens[0]={bp['ROMEO:']['tokens'][0]}、"
                f"zzzzzzzz tokens[0..7]={bp['zzzzzzzz']['tokens'][:8]}）"
                + ("" if ok_board else f"；不一致 {bad_bp}"))


def check_bpe(q, golden, params):
    """11. v21 BPE 9-bit 协议：token 域、prompt/detok 文件、标定 prompt、board 编码与文本"""
    msgs, ok = [], True

    def req(cond, text):
        nonlocal ok
        cond = bool(cond)
        ok = ok and cond
        msgs.append(("✓" if cond else "✗") + text)

    tz = BPE.load_tz()
    exp = {"It was the best of times, it was": [39, 93, 162, 121, 62, 409, 149, 287, 355, 170, 83, 135],
           "First:\n\n": [36, 152, 155, 27, 1, 1],
           "ROMEO:": [48, 45, 43, 35, 45, 27],
           "zzzzzzzz": [86] * 8,
           "tessera!": [80, 388, 96, 61, 3],
           "the ": [121]}
    enc_ok = all(BPE.encode_text(t) == v for t, v in exp.items())
    dec_ok = all(BPE.decode_display(v) == t for t, v in exp.items())
    req(tz["vocab_size"] == 512 and tz["eos_id"] == 0 and enc_ok and dec_ok,
        "tokenizer：V=512、EOS=0；6 条契约 prompt 的 BPE 编码/解码往返一致")

    # ---- 默认 prompt（12 token，9-bit）与标定 prompt（5 token，与 bpe 训练 recal 同尺）
    req(PROMPT == exp["It was the best of times, it was"] and len(PROMPT) == 12
        and all(0 <= int(t) < 512 for t in PROMPT),
        f"默认 prompt = {len(PROMPT)} 个 BPE 9-bit token：{list(PROMPT)}"
        f"（{BPE.DEFAULT_TEXT!r}）")
    req((not quantize.CALIB_LONG and quantize.CALIB_PROMPT == [80, 388, 96, 61, 3])
        or (quantize.CALIB_LONG and len(quantize.CALIB_PROMPT) == 128),
        f"标定 token = {quantize._cal_desc()}（{quantize.CALIB_TEXT!r}）")

    # ---- golden.json meta：原文本 / tokens / 9-bit 域 / 标定 token
    md = golden["meta"]
    req(md.get("prompt") == BPE.DEFAULT_TEXT and md.get("tokens") == list(PROMPT)
        and md.get("token_bits") == 9 and md.get("vocab") == 512 and md.get("eos_id") == 0
        and md.get("calib_tokens") == list(quantize.CALIB_PROMPT),
        "golden.json meta：prompt=原文本、tokens=12 个 BPE token、token_bits=9、"
        f"vocab=512、eos_id=0、calib_tokens=标定 {len(quantize.CALIB_PROMPT)} token")

    # ---- params.json：protocol + calib 字段
    prot = params.get("protocol", {})
    cal = params.get("calib", {})
    req(prot.get("token_bits") == 9 and prot.get("vocab") == 512 and prot.get("eos_id") == 0
        and prot.get("default_prompt_text") == BPE.DEFAULT_TEXT
        and prot.get("default_prompt_tokens") == list(PROMPT)
        and prot.get("detok_lines") == 512
        and cal.get("tokens") == list(quantize.CALIB_PROMPT)
        and cal.get("prompt_text") == quantize.CALIB_TEXT
        and cal.get("n") == len(quantize.CALIB_PROMPT)
        and params.get("sh") == {k: int(q["sh"][k]) for k in R.SH_KEYS},
        "params.json：protocol（9-bit/V=512/EOS=0/默认 12 token/detok 512 行）、"
        f"calib（{len(quantize.CALIB_PROMPT)} token）与标定结果一致")

    # ---- prompt.mem 三处（mem/hex 3 hex/行；mem/ 与 results/vectors/ 十进制）
    hexlines = [ln for ln in (ROOT / "mem" / "hex" / "prompt.mem")
                .read_text(encoding="ascii").splitlines() if ln.strip()]
    hex_ok = len(hexlines) == 12 and all(re.fullmatch(r"[0-9a-f]{3}", ln) for ln in hexlines)
    hx = [int(ln, 16) for ln in hexlines] if hex_ok else []
    dec_mem = [int(s) for s in (ROOT / "mem" / "prompt.mem").read_text(encoding="utf-8").split()]
    dec_vec = [int(s) for s in (VEC / "prompt.mem").read_text(encoding="utf-8").split()]
    req(hex_ok and hx == list(PROMPT) and dec_mem == list(PROMPT) and dec_vec == list(PROMPT),
        f"prompt.mem：mem/hex/prompt.mem = {len(hexlines)} 行 × 3 hex（9-bit）；"
        f"mem/prompt.mem 与 results/vectors/prompt.mem 各 12 行十进制；三处同值 {hx}")

    # ---- detok.mem：512 行 × 16 hex，word={b6..b0,len}，id0=EOS len=0
    dlines = [ln for ln in (ROOT / "mem" / "hex" / "detok.mem")
              .read_text(encoding="ascii").splitlines() if ln.strip()]
    d_ok = len(dlines) == 512 and all(re.fullmatch(r"[0-9a-f]{16}", ln) for ln in dlines)
    bad = []
    if d_ok:
        for i, ln in enumerate(dlines):
            w = int(ln, 16)
            n = w & 0xFF
            bs = bytes((w >> (8 * (j + 1))) & 0xFF for j in range(n))
            want = b"" if i == 0 else bytes.fromhex(tz["id_to_bytes_hex"][i])
            if n > 7 or bs != want:
                bad.append(i)
    req(d_ok and not bad and int(dlines[0], 16) == 0,
        "detok.mem：512 行 × 16 hex（64-bit：word={b6..b0,len}）；id0=EOS → len=0；"
        "其余 511 个 id 的 len/bytes 与 tokenizer.json 逐字节一致"
        + ("" if not bad else f"；异常 id {bad[:5]}"))

    # ---- board：三 prompt 编码、48 token 在 9-bit 域、text=detok 解码
    bp = json.loads((VEC / "golden_board_prompts.json").read_text(encoding="utf-8"))
    badb = []
    for name, text in BPE.BOARD_PROMPTS.items():
        e = bp.get(name)
        if not e:
            badb.append(f"{name}: 缺失")
            continue
        want = BPE.encode_text(text)
        toks = [int(t) for t in e.get("tokens", [])]
        if (e.get("prompt") != want or len(toks) != 48
                or not all(0 <= t < 512 for t in toks)
                or e.get("text") != BPE.decode_display(toks)):
            badb.append(name)
    req(set(bp) == set(BPE.BOARD_PROMPTS) and not badb,
        "golden_board_prompts.json：三 prompt 键齐全、prompt=BPE 编码、48 token ∈ [0,511]、"
        "text=detok 解码"
        + ("" if not badb else f"；异常 {badb}"))

    # ---- golden 8 步 argmax 全在 9-bit 域
    am = [int(s["argmax"]) for s in golden["steps"]]
    req(len(am) == gen_vectors.N_STEPS and all(0 <= a < 512 for a in am),
        f"golden {len(am)} 步 argmax = {am}（全在 0..511，9-bit）")

    return ok, "；".join(msgs)


def check_torch(q):
    """10. ref_int vs Torch TessNet(hard=True + int8 权重) 逐 logit 相等"""
    res = check_i8_torch.run(weights=q["weights"], luts=q["luts"], sh=q["sh"],
                             tables=q["tables"], verbose=False)
    return res["ok"], res["detail"]


def diag_resolution(q):
    """附：量化有效位诊断（fp32 余弦的解释性数据）"""
    rows = {}
    last = R.L - 1
    for tag, v in (("formula", 0), ("chosen", q["sh"]["SH_ADD_L0"])):
        sh = dict(q["sh"])
        for l in range(R.L):
            sh[f"SH_ADD_L{l}"] = v
        m = _mk(q, sh=sh)
        dbg = {}
        li = m.prefill(PROMPT, dbg=dbg)
        lf = R.TesseraFP32(m).prefill(PROMPT)
        d = dbg[f"L{last}"]
        rows[tag] = {
            "sh_add": v,
            "cos": _cos(li[-1], lf[-1]),
            "xn1": float(np.sqrt((d["xn1"] ** 2).mean())),
            "x": float(np.sqrt((d["x_out"] ** 2).mean())),
            "sat": float((np.abs(d["x_out"]) >= 127).mean()) * 100.0,
        }
    return rows


# ------------------------------------------------------------------- 主流程
def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    q = quantize.main()
    t1 = time.perf_counter()
    buf, params = export_mem.main(q["weights"], q["scales"], q["luts"], q["sh"], q["tables"])
    gbuf = export_mem.pack(q["weights"])[1]
    t2 = time.perf_counter()
    golden = gen_vectors.main(q["weights"], q["luts"], q["sh"], q["tables"])
    make_hexmem.main()
    gen_board_prompts.main()
    t3 = time.perf_counter()

    fd = diag_fp32(q)
    checks = [("参数量", check_params()),
              ("BFP 量化往返", check_bfp()),
              ("确定性", check_determinism(q, golden)),
              ("fp32 对照", check_fp32(fd)),
              ("prefill/decode 等价", check_paths(q)),
              ("int32 不溢出", check_i32(q)),
              ("mem 回读一致", check_mem(q)),
              ("int8 数据契约", check_i8_contract(q, params, buf, gbuf)),
              ("golden 重算", check_golden(q, golden)),
              ("BPE 9-bit 协议", check_bpe(q, golden, params)),
              ("Torch int8 对拍", check_torch(q))]
    checks = [(n, _fmt(r)) for n, r in checks]
    dg = diag_resolution(q)
    t4 = time.perf_counter()
    # 注意：checks 的每一项是 (名字, (状态, 说明))，所以解包要写成 *_n, (s, _m)
    ok = all(s != "FAIL" for _n, (s, _m) in checks)
    nwarn = sum(1 for _n, (s, _m) in checks if s == "WARN")

    f, c = dg["formula"], dg["chosen"]
    bp = json.loads((VEC / "golden_board_prompts.json").read_text(encoding="utf-8"))
    lines = [
        "Tessera-440K · Python 整数参考模型自检（v21：int8 权重 + BPE 9-bit 协议）",
        f"生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"CONTRACT: V=512 D=128 L={R.L} H=8 HD=16 KVH=2 F={R.F} TMAX=128；参数量 {R.TOTAL_PARAMS:,}；"
        f"int8 权重平铺 w.mem {R.WMEM_BYTES:,} B（数据 {R.WEIGHT_PARAMS:,} B + 零填充 {R.WMEM_BYTES - R.WEIGHT_PARAMS:,} B）"
        f" + gamma.mem {R.GAMMA_BYTES} B",
        "",
        f"SH 标定（{q['iters']} 趟前向，标定 prompt={quantize.CALIB_TEXT!r} → "
        f"{quantize._cal_desc()}；与 bpe 训练 recal 同尺）：",
        "  " + " ".join(f"{k}={v}" for k, v in q["sh"].items()),
        "",
    ]
    lines += [f"[{s}] {n}：{m}" for n, (s, m) in checks]
    lines += [
        "",
        "备注 1（SH_ADD 的取值）：CONTRACT §2.3 的加数是 §2.2 已经 sat8 的 y_q，"
        "按 max|y| 套同一公式必然得到 SH_ADD=0（等价写法：加数取 y32 则得到 "
        "max(SH_WO,SH_DOWN)，算术结果相同）。本次在公式值之上按"
        f"“残差 rms ≤ {quantize.RMS_TARGET:g}”的准则再加 "
        f"{c['sh_add']} 位，理由是下面备注 2 的量化有效位问题；"
        "把 quantize.RMS_TARGET 置 None 可退回纯公式标定。",
        "备注 2（SH_ADD=0 时的量化有效位，这是 fp32 余弦的诊断数据）：",
        f"  SH_ADD={f['sh_add']}（公式值）：残差 rms {f['x']:.1f}、L{R.L-1} norm 输出 rms "
        f"{f['xn1']:.2f}、残差饱和 {f['sat']:.1f}%、末位余弦 {f['cos']:.4f}",
        f"  SH_ADD={c['sh_add']}（本次采用）：残差 rms {c['x']:.1f}、L{R.L-1} norm 输出 rms "
        f"{c['xn1']:.2f}、残差饱和 {c['sat']:.1f}%、末位余弦 {c['cos']:.4f}",
        "  原因：Pow2-RMSNorm 的 k=max(0,bitlen(ss)-7) 等效于除以 r²，输出幅度 ≈ γ/r；"
        "残差 r 越大，后一层 norm 输出越少 bit，1 LSB 的相对误差就越大。",
        "备注 3（int8 契约与布局，docs/66 §2）：",
        f"  * 全部权重（emb + 线性层 + γ）int8；w.mem = emb + linears 紧排 {R.WEIGHT_PARAMS:,} B"
        f"（每元素 1 字节、行主序无 padding），γ {2*R.L}×128={R.GAMMA_BYTES} B 单独放 gamma.mem；"
        f"{R.WEIGHT_PARAMS:,} + {R.GAMMA_BYTES} = {R.WEIGHT_PARAMS + R.GAMMA_BYTES:,} = 参数量"
        + (f"；w.mem 尾部补零 {R.WMEM_BYTES - R.WEIGHT_PARAMS:,} B 到 ROM 容量 {R.WMEM_BYTES:,} B。"
           if R.WMEM_BYTES > R.WEIGHT_PARAMS else "。"),
        "  * 64-bit 权重口（v28+）：w0..w5 六个 16,384×32 数组，同址读 w_{2p}/w_{2p+1} 拼 64-bit 字"
        "（低 32 = w_{2p}、高 32 = w_{2p+1}），共 49,152 个 64-bit 字 = 393,216 B；"
        "64-bit 字下标 k → pair=k>>14（0/1/2）、off=k&0x3fff；A_*=字节偏移、AN_*=A_*/4。",
        f"  * gram ROM：γ {2*R.L} 行 × 128 B → {R.GAMMA_WORDS} 个 64-bit 字（每行 16 字，小端）；"
        f"gram[r*16+q]，r=0..{2*R.L-1} → "
        + ",".join(f"L{l}.g{k}" for l in range(R.L) for k in (1, 2)) + "。",
        "  * 权重量化：per-tensor 对称 int8，scale=max|w|/127、q=clamp(round(w/scale),-127,127)"
        "（float32 口径，与 Torch q_ste 逐位一致）；γ = round+clamp(-127,127) 不缩放。",
        f"  * 标定：SH 8 趟前向（+2 趟 SH_ADD），per-channel 表 {R.TABLE_TOTAL:,} 行不变；"
        "SH_* 是 int8 权重下的重标定值（见上）。",
        "  * 旧的 int4 权重布局（L1.wq 0x36000 重叠等）已废弃；int4 产物备份在 "
        "results/mem_v16_backup/、results/mem_v18_backup/。",
        "  * per-tensor 文件 mem/<tensor>.mem 仍保留（有符号十进制、未打包，tb 可用）；"
        "ROM 真源为 mem/w.mem、mem/gamma.mem、mem/hex/w0..w2.mem、mem/hex/gram.mem。",
        f"  * 末层 Norm 无独立 γ，复用 L{R.L-1}.g2；GQA 映射 q 头 h → kv 头 h//4；"
        "RoPE 头内相邻维成对 (2i,2i+1)，索引 pos*8+i；",
        "  * EXP_LUT[d]=round(128*exp(-d/4))、SILU_LUT[g+128]=sat8(round(silu(g)))；"
        "softmax 的 p 上限天然是 64（2^30/2^24），AV 增益已由 SH_AV 吸收。",
        "",
        "备注 4（精度：int8 权重 + per-channel 重量化，任务书要求 cosine ≥ 0.98）：",
        "  语义：y_q[n] = sat8(rs(y32[n]*MUL[n], 7+SH[n]))，MUL∈[64,127]（Q7 尾数；"
        "TESS_Q15=1 时 16-bit Q15 尾数、SH 存 SH+8）"
        "SH∈[0,15]（Q15 时 [8,23]）；每行一组，由标定给出（见 quantize.row_tables）。",
        f"  本版（全 int8 权重 + per-channel + emb int8）：实数口径余弦 {fd['cos_real']:.4f}、"
        f"同网格口径 {fd['cos_grid']:.4f}，argmax 与 fp32 一致 {fd['agree']}/{len(fd['li'])}。",
        "  LM Head 的逐行表恒为 (127,0) 且 RTL 不消费 —— logits 是 int32、跨行必须可比；",
        "  AV 仍用全局 SH（AV 上逐行表实测更差）。",
        "",
        "备注 5（int8 数据自检补充）：",
        f"  * 总字节 w.mem {R.WMEM_BYTES:,} B（数据 {R.WEIGHT_PARAMS:,} + 零填充 "
        f"{R.WMEM_BYTES - R.WEIGHT_PARAMS:,}）+ γ {R.GAMMA_BYTES} = 数据 "
        f"{R.WEIGHT_PARAMS + R.GAMMA_BYTES:,}；数组边界 6×16,384 字；AN = A/4；"
        f"per-tensor {len(R.LAYOUT)} 张与 hexmem 打包还原逐位自洽（见 [int8 数据契约]）。",
        f"  * golden：prompt {len(PROMPT)} token（BPE 9-bit）、{len(golden['steps'])} 步 "
        f"argmax = {[s['argmax'] for s in golden['steps']]}；"
        f"board golden（48 token）：First:\\n\\n tokens[0]={bp['First:\\n\\n']['tokens'][0]}、"
        f"ROMEO: tokens[0]={bp['ROMEO:']['tokens'][0]}、"
        f"zzzzzzzz tokens[0..7]={bp['zzzzzzzz']['tokens'][:8]}。",
        f"  * check_i8_torch：ref_int vs Torch(hard=True + int8 权重) "
        f"{(len(PROMPT) + gen_vectors.N_STEPS) * 512} logits（prefill {len(PROMPT)}×512 + "
        f"{gen_vectors.N_STEPS} 步×512）逐 logit 相等"
        f"（int 权重/SH/per-channel 表一致），见 [Torch int8 对拍]。",
        "",
        "备注 6（v21 BPE 9-bit 协议，results/exp/_v21_bpe_plan.md §3/§4）：",
        "  * token id = 9-bit（0..511），0 = EOS（detokenize 输出 0 字节）；prompt 全部 BPE 编码："
        f"默认 prompt={BPE.DEFAULT_TEXT!r} → {list(PROMPT)}（12 token）；"
        f"标定 prompt={quantize.CALIB_TEXT!r} → {quantize._cal_desc()}。",
        "  * mem/prompt.mem（十进制）、results/vectors/prompt.mem（十进制）、mem/hex/prompt.mem"
        "（3 hex/行）三处同值，均 12 行；tb_model 直接 $readmemh mem/hex/prompt.mem。",
        "  * mem/hex/detok.mem：512 行 × 16 hex（64-bit：word={b6..b0,len}，len=bits[7:0]∈[0,7]，"
        "byte i=bits[8*(i+1)+:8]，id0 len=0）；数据来自 bpe/tokenizer.json。",
        "  * golden_board_prompts.json：三 prompt 为 BPE 编码（zzzzzzzz=[86]*8、"
        "First:\\n\\n=[36,152,155,27,1,1]、ROMEO:=[48,45,43,35,45,27]），text=detok 解码。",
        "",
        f"输出：mem/w.mem {buf.size:,} 行、mem/gamma.mem {gbuf.size} 行、mem/hex/w0..w5 各 16,384 行 + "
        f"gram {R.GAMMA_WORDS} 行、mem/hex/prompt.mem 12 行 + detok.mem 512 行、mem/params.json、"
        f"rtl/params.svh、results/vectors/golden.json、golden_board_prompts.json",
        f"耗时：quantize {t1 - t0:.2f}s，export {t2 - t1:.2f}s，"
        f"vectors+hexmem+board {t3 - t2:.2f}s，自检 {t4 - t3:.2f}s，合计 {t4 - t0:.2f}s",
        f"结论：{'全部通过' if ok else '存在 FAIL'}"
        + (f"（{nwarn} 项 WARN）" if nwarn else ""),
    ]
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
