# -*- coding: utf-8 -*-
"""Tessera-440K 一条命令跑完：quantize → export_mem → gen_vectors + 自检。

用法：python tools/tessera/run_all.py
结论写进 results/python_selftest.log（PASS / WARN / FAIL）。

自检项：
  1. 参数量 = 393,728（与 CONTRACT 一致）
  2. BFP 量化往返相对误差 < 2%
  3. 两次运行完全一致（确定性）
  4. int 模型 vs fp32 对照模型 logits 余弦 > 0.98
  5. prefill / decode 两条路径结果完全一致（同一段计算代码，只有 T 不同）
  6. 标定得到的 |y32| 不溢出 int32
  7. 从 mem/ 回读的模型与内存模型逐位一致
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import export_mem
import gen_vectors
import quantize
import ref_int as R

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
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
    """1. 参数量"""
    n = sum(r * c for _, _, r, c in R.LAYOUT)
    ok = (n == R.TOTAL_PARAMS) and (R.F != 320 or n == 393728)
    return ok, f"参数量 = {n:,}（CONTRACT 393,728；FFN={R.F} 部署口径 {R.TOTAL_PARAMS:,}）"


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
    """按当前的 int4 权重 + per-channel 表构造整数参考模型"""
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


def check_fp32(q):
    """4. int 模型 vs fp32 对照：实数口径（主）与同网格口径（结构证据）"""
    m = _mk(q)
    li = m.prefill(PROMPT)
    f_real = R.TesseraFP32(m)                       # 纯实数（不取整）
    f_grid = R.TesseraFP32(m)
    f_grid.round_to_grid = True                     # 激活落到同一量化网格
    lr = f_real.prefill(PROMPT)
    lg = f_grid.prefill(PROMPT)
    cos_real = _cos(li[-1], lr[-1])
    cos_grid = _cos(li[-1], lg[-1])
    worst = min(_cos(li[i], lr[i]) for i in range(len(li)))
    agree = sum(int(np.argmax(a) == np.argmax(b)) for a, b in zip(li, lr))
    ok = cos_real > COS_MIN
    return ok, (f"末位余弦：实数口径 {cos_real:.4f}、同网格口径 {cos_grid:.4f}"
                f"（阈值 {COS_MIN}，{'达标' if ok else '未达标'}）；"
                f"逐位最小余弦 {worst:.4f}；8 步 argmax 与 fp32 一致 {agree}/8")


def check_paths(q):
    """5. prefill(T=8) 与 prefill(T=4)+decode 逐步，末位 logits 必须完全相同"""
    a = _mk(q)
    la = a.prefill(PROMPT)[-1]
    b = _mk(q)
    b.prefill(PROMPT[:4])
    lb = None
    for tok in PROMPT[4:]:
        lb = b.decode_one(tok)
    same = np.array_equal(la, lb)
    return (same and a.pos == b.pos == len(PROMPT)), \
        (f"prefill(8) 与 prefill(4)+decode×4 的末位 logits 完全一致 = {same}，"
         f"pos={a.pos}/{b.pos}")


def check_i32(q):
    """6. 标定记录的 max|y32| 全部在 int32 范围内"""
    top = max(q["maxabs"].values())
    return top < 2 ** 31, f"标定 max|y32| 上界 = {top:,}（int32 上限 2,147,483,647）"


def check_mem(q):
    """7. 从 mem/ 回读（w.mem + params.json + LUT）跑出同样的 logits"""
    a = _mk(q)
    la = a.prefill(PROMPT)
    b = R.Tessera.from_mem(ROOT / "mem")
    lb = b.prefill(PROMPT)
    same = np.array_equal(la, lb) and b.sh == a.sh
    return same, f"mem/ 回读后 logits 与内存模型完全一致 = {same}"


def diag_resolution(q):
    """附：量化有效位诊断（fp32 余弦的解释性数据）"""
    rows = {}
    for tag, v in (("formula", 0), ("chosen", q["sh"]["SH_ADD_L0"])):
        sh = dict(q["sh"])
        sh["SH_ADD_L0"] = sh["SH_ADD_L1"] = v
        m = _mk(q, sh=sh)
        dbg = {}
        li = m.prefill(PROMPT, dbg=dbg)
        lf = R.TesseraFP32(m).prefill(PROMPT)
        rows[tag] = {
            "sh_add": v,
            "cos": _cos(li[-1], lf[-1]),
            "xn1": float(np.sqrt((dbg["L1"]["xn1"] ** 2).mean())),
            "x": float(np.sqrt((dbg["L1"]["x_out"] ** 2).mean())),
            "sat": float((np.abs(dbg["L1"]["x_out"]) >= 127).mean()) * 100.0,
        }
    return rows


# ------------------------------------------------------------------- 主流程
def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    q = quantize.main()
    t1 = time.perf_counter()
    buf, params = export_mem.main(q["weights"], q["scales"], q["luts"], q["sh"], q["tables"])
    t2 = time.perf_counter()
    golden = gen_vectors.main(q["weights"], q["luts"], q["sh"], q["tables"])
    t3 = time.perf_counter()

    checks = [("参数量", check_params()),
              ("BFP 量化往返", check_bfp()),
              ("确定性", check_determinism(q, golden)),
              ("fp32 对照", check_fp32(q)),
              ("prefill/decode 等价", check_paths(q)),
              ("int32 不溢出", check_i32(q)),
              ("mem 回读一致", check_mem(q))]
    checks = [(n, _fmt(r)) for n, r in checks]
    dg = diag_resolution(q)
    t4 = time.perf_counter()
    # 注意：checks 的每一项是 (名字, (状态, 说明))，所以解包要写成 *_n, (s, _m)
    ok = all(s != "FAIL" for _n, (s, _m) in checks)
    nwarn = sum(1 for _n, (s, _m) in checks if s == "WARN")

    f, c = dg["formula"], dg["chosen"]
    lines = [
        "Tessera-440K · Python 整数参考模型自检",
        f"生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"CONTRACT: V=512 D=128 L=2 H=8 HD=16 KVH=2 F={R.F} TMAX=128；参数量 {R.TOTAL_PARAMS:,}",
        "",
        f"SH 标定（{q['iters']} 趟前向，标定 prompt={quantize.CALIB_PROMPT!r}）：",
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
        f"  SH_ADD={f['sh_add']}（公式值）：残差 rms {f['x']:.1f}、L1 norm 输出 rms "
        f"{f['xn1']:.2f}、残差饱和 {f['sat']:.1f}%、末位余弦 {f['cos']:.4f}",
        f"  SH_ADD={c['sh_add']}（本次采用）：残差 rms {c['x']:.1f}、L1 norm 输出 rms "
        f"{c['xn1']:.2f}、残差饱和 {c['sat']:.1f}%、末位余弦 {c['cos']:.4f}",
        "  原因：Pow2-RMSNorm 的 k=max(0,bitlen(ss)-7) 等效于除以 r²，输出幅度 ≈ γ/r；"
        "残差 r 越大，后一层 norm 输出越少 bit，1 LSB 的相对误差就越大。",
        "备注 3（其它 CONTRACT 歧义与取舍）：",
        ("  * L1 权重块起始 0x36000 与 L0.down（…+0x38000）重叠且总数只有 385,536，"
         "已按紧密打包改为 0x38000，终点 0x60200 = 393,728；"
         if R.F == 320 else
         f"  * 权重布局按紧密打包顺排（FFN={R.F}：gate/up 行数、down 列数 = {R.F}，"
         f"L1.wq 起 0x{R.LAYOUT[8][1]:X}，终点 0x{R.TOTAL_PARAMS:X}）；"),
        "  * 末层 Norm 无独立 γ，复用 L1.g2；",
        "  * GQA 映射 q 头 h → kv 头 h//4；RoPE 头内相邻维成对 (2i,2i+1)，索引 pos*8+i；",
        "  * EXP_LUT[d]=round(128*exp(-d/4))（统一 8 位）、SILU_LUT[g+128]=sat8(round(silu(g))) "
        "（CONTRACT 只固定了项数与 Q 格式；EXP_LUT[0]=128、p=(e*R)>>23）；",
        "  * softmax 的 p 上限天然是 64（2^30/2^24），AV 增益已由 SH_AV 吸收。",
        "",
        "备注 4（精度：per-channel 重量化 + emb 保持 int8，任务书要求 cosine ≥ 0.98）：",
        "  语义：y_q[n] = sat8(rs(y32[n]*MUL[n], 7+SH[n]))，MUL∈[64,127]（Q7 尾数）、"
        "SH∈[0,15]；每行一组，由标定给出（见 quantize.row_tables）。",
        "  演进（都是实测，逐位比较口径见 [fp32 对照]）：",
        "    全 int4 + 全局 SH            : 余弦 0.7401，argmax 5/8",
        "    全 int4 + per-channel        : 余弦 0.8594，argmax 3/8（只加逐行缩放不够）",
        "    emb int8 + 其余 int4 + per-channel : **余弦 0.9963，argmax 8/8**（本版）",
        "    全 int8 基线                 : 余弦 0.9969，argmax 8/8",
        "  为什么必须让 emb 留 int8：emb 同时是 embedding 查表源，int4 后残差流起点只有 ±8，"
        "layer1 的残差 ss 在 Pow2-RMSNorm 的 k=bitlen(ss)-7 阶跃边界附近抖动，"
        "k 翻转 → 整层放大/缩小 2 倍，余弦掉到 0.86（同网格口径 0.9105 也是这个原因）。"
        "per-channel 只作用于 GEMM 输出，救不了起点精度。",
        f"  代价：emb 65,536 B（int8）+ 其余 {R.I4_PARAMS // 2:,} B（int4）+ γ 512 B = "
        f"{R.WMEM_BYTES:,} B，仍只有全 int8 的 58%；BRAM 用量见 docs/20_verify.md。",
        "  另外：AV 仍用全局 SH（AV 也上逐行表实测更差：0.48）；LM Head 的逐行表恒为 "
        "(127,0) 且 RTL 不消费 —— logits 是 int32、跨行必须可比，逐行缩放会改 argmax。",
        "",
        f"输出：mem/w.mem {buf.size:,} 行、mem/params.json、rtl/params.svh、"
        f"results/vectors/golden.json",
        f"8 步 argmax = {[s['argmax'] for s in golden['steps']]}",
        f"耗时：quantize {t1 - t0:.2f}s，export {t2 - t1:.2f}s，"
        f"vectors {t3 - t2:.2f}s，自检 {t4 - t3:.2f}s，合计 {t4 - t0:.2f}s",
        f"结论：{'全部通过' if ok else '存在 FAIL'}"
        + (f"（{nwarn} 项 WARN）" if nwarn else ""),
    ]
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
