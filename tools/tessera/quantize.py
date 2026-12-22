# -*- coding: utf-8 -*-
"""Tessera-440K 权重/查找表生成 + SH 标定。

流程：
  1. 权重来源二选一：
     * 若存在 tools/tessera/trained.npz（v21 BPE-int8 训练 ckpt），加载训练权重；
     * 否则退回固定 seed=20261207 生成 N(0, 0.02) 随机权重（向后兼容旧流程）。
     两种来源都做 per-tensor 对称量化（docs/66 §2）：
       - emb + 全部线性权重：**int8**（scale=max|w|/127，q=clamp(round(w/scale), -127, 127)），
         与训练 q_ste(p,127,-127) 同一规则；
       - γ：round+clamp(-127,127)（Q7，127 ≈ 1.0；与训练 q_gamma 一致）；
  2. 生成 EXP_LUT(33,8 位，EXP_LUT[0]=128)、SILU_LUT(256,int8)、RoPE Q15 表；
  3. 跑前向标定每个矩阵输出的 SH = max(0, bitlen(max|y32|) - 7)，
     以及 SH_ADD / SH_AV / SH_G / SH_U，结果写进 rtl/params.svh。

注意：权重值的类型在这里就变成"值域 [-127,127] 的普通整数"（int8），ref_int.py 的算术
（int8 激活 × int8 权重 → int32）完全不用改 —— int8 只是存储/量化方式。

单独运行：python tools/tessera/quantize.py
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np

# BPE 辅助（prompt 口径唯一来源）：tools/tessera/bpe/emit_rtl_tables.py
_BPE_DIR = Path(__file__).resolve().parent / "bpe"
if str(_BPE_DIR) not in sys.path:
    sys.path.insert(0, str(_BPE_DIR))
import emit_rtl_tables as BPE  # noqa: E402

import ref_int as R

SEED = 20261207
W_SIGMA = 0.02
# 标定用 prompt（BPE 9-bit 协议）：b"tessera!" → [80, 388, 96, 61, 3]
# TESS_CALIB_LONG=1：改用自然文本 128-token 窗（bpe/calib_long_128.npy，与 _ablate_struct
# calib_long / _run_abc_train.py 的 TD.load_tokens()[100000:100128] 同一序列；id 0..255 =
# 原始字节值，" was really because he knew fairies..."）——部署长标定训练的 ckpt 时必须用它。
CALIB_LONG = os.environ.get("TESS_CALIB_LONG", "0") == "1"
if CALIB_LONG:
    CALIB_TEXT = "calib_long_128: natural-text 128-token window (train corpus bytes [100000:100128])"
    CALIB_PROMPT = [int(x) for x in np.load(Path(__file__).resolve().parent / "bpe" / "calib_long_128.npy").tolist()]
    assert len(CALIB_PROMPT) == 128, len(CALIB_PROMPT)
else:
    CALIB_TEXT = BPE.CALIB_TEXT
    CALIB_PROMPT = BPE.encode_text(CALIB_TEXT)
    assert CALIB_PROMPT == [80, 388, 96, 61, 3], CALIB_PROMPT


def _cal_desc():
    """日志/注释用的标定 token 描述（短列表直接打印；128 长标定只给长度）。"""
    if len(CALIB_PROMPT) <= 8:
        return f"BPE {CALIB_PROMPT}, {len(CALIB_PROMPT)} token"
    return f"{len(CALIB_PROMPT)} token (calib_long_128)"
# 残差加数额外右移的选取准则：残差流 rms 上限。
# Pow2-RMSNorm 的指数取半之后（k=(bitlen-7)>>1，CONTRACT §2.4），norm 输出幅度 ≈ γ，
# 后级 per-channel 表又把分支输出归一化到满量程，所以残差 add 仍然需要一点压缩：
#   实测（v2 权重 + 新 norm 语义，8 val batch 口径）：
#     RMS_TARGET=None（纯公式，SH_ADD=0）→ 残差饱和率最大 38.09%（>1%，不达标）
#     RMS_TARGET=48/64（SH_ADD 额外 +2）  → 残差饱和率最大 0.05%（<1%，达标）
#     RMS_TARGET=32（SH_ADD 额外 +3）     → 0.00%（更保守，但残差只剩 1/8 分辨率）
# 取 64：在满足 <1% 的前提下让残差多留 1 bit 分辨率。若以后残差分布变化，
# 往小调（32）是安全方向。
#
# v3 实测（**不要**为了追指标把这里改小）：v3 权重下 64 给出 SH_ADD 额外 +2，
# 与训练时 recalibrate() 的取值一致（训练每 250 步重标定，末段就是 extra=2）；
# 部署口径（hard=True）24 val batch 准确率 40.65%、演示 prompt 生成 "The so t"。
# 试过 48（额外 +3）：int vs fp32 的 8 步 argmax 反而 8/8，但**部署准确率塌到
# 6.26%**、贪心解码变成 "::::::::" —— 因为训练看到的是 SH_ADD=2，改 3 等于换了
# 一个模型。int-vs-fp32 一致只说明两个参考模型彼此接近，不代表贴近训练语义。
RMS_TARGET = 64.0
ROOT = Path(__file__).resolve().parents[2]
SVH = ROOT / "rtl" / "params.svh"


# ------------------------------------------------------------- 权重与量化
W_QMAX = 127                # int8 权重量化：denom=127, qmin=-127（docs/66 §2）


def quantize_tensor(w, denom=W_QMAX, qmin=-W_QMAX):
    """per-tensor 对称量化：scale = max|w|/denom，q = clamp(round(w/scale), qmin, denom)

    int8 口径（docs/66 §2）：denom=127、qmin=-127（对称、负向比正向少一个电平 -128，
    与 sat8 的 [-127,127] 一致）；emb 与线性权重同规则（训练 q_ste(p,127,-127)）。
    """
    # 必须按 float32 复刻 Torch 的量化口径（trained_i8.npz 是 float32 ckpt，q_ste 用
    # float32 算 scale 与除法）：float64 会在大约 0.5 边界处与 Torch 差 1 个 LSB
    # （实测 emb[360,40]/L1.gate[164,118]/L1.down[58,95] 恰好 3 处），导致 ref_int 与
    # Torch 参考不再逐 logit 相等。float32 的 numpy / torch 在同一舍入模式下逐位一致。
    w32 = np.asarray(w, dtype=np.float32)
    amax = np.float32(np.abs(w32).max())
    scale = np.float32(amax / np.float32(denom))
    if scale < np.float32(1e-12):
        scale = np.float32(1e-12)
    q = np.clip(np.rint(w32 / scale), qmin, denom).astype(np.int64)
    return q, float(scale)


# 权重来源默认 tools/tessera/trained.npz（= trained_i8.npz 的 int8 副本；trained_i8.npz
# 原件不动，int4 旧权重在 trained_v16.npz，产物备份在 results/mem_v16_backup/、mem_v18_backup/）。
# 可用环境变量 TESS_WEIGHTS 覆盖（export_mem / run_all / gen_vectors 都经 build_weights 读）。
TRAINED = Path(os.environ.get("TESS_WEIGHTS", str(Path(__file__).with_name("trained.npz"))))
WEIGHT_SOURCE = ""          # build_weights() 填，write_svh() 写进 params.svh 注释


def build_weights():
    """权重来源：优先 tools/tessera/trained.npz（训练权重），否则随机种子兜底。

    两种来源走同一套 int8 量化（docs/66 §2）：
      * emb + 全部线性权重：per-tensor int8：quantize_tensor(a, 127, -127)；
      * γ：round+clamp(-127,127)（Q7，127 ≈ 1.0；与训练 q_gamma 一致，不做 per-tensor 缩放）。

    返回 (weights: dict[name]->int64 二维数组, scales: dict[name]->float)。
    """
    global WEIGHT_SOURCE
    trained = np.load(TRAINED) if TRAINED.exists() else None
    if trained is not None:
        missing = [n for n, _o, _r, _c in R.LAYOUT if n not in trained]
        if missing:
            raise KeyError(f"{TRAINED.name} 缺少权重 {missing}")
        WEIGHT_SOURCE = f"训练权重 {TRAINED.name}"
    else:
        rng = np.random.default_rng(SEED)
        WEIGHT_SOURCE = f"随机权重 seed={SEED}"
    weights, scales = {}, {}
    for name, _, rows, cols in R.LAYOUT:
        if name.endswith(("g1", "g2")):                 # γ：round+clamp（q_gamma 口径）
            if trained is not None:
                g = np.asarray(trained[name], dtype=np.float64).reshape(rows, cols)
                weights[name] = np.clip(np.rint(g), -127, 127).astype(np.int64)
            else:
                weights[name] = np.full((1, cols), R.GAMMA_INIT, dtype=np.int64)
            scales[name] = 1.0
            continue
        if trained is not None:
            a = np.asarray(trained[name], dtype=np.float64).reshape(rows, cols)
        else:
            a = rng.normal(0.0, W_SIGMA, (rows, cols))
        q, sc = quantize_tensor(a, 127, -127)           # int8（全张量同规则）
        weights[name], scales[name] = q, sc
    return weights, scales


# ---------------------------------------------------------------- SH 标定
# Q15 尾数模式（TESS_Q15=1）：MUL 用 16-bit 尾数（≈127·2^(15+SH)/M），SH 字段存 SH+8，
# 这样 ref_int/训练的 "7+SH" 语义不变（7+(SH+8) = 15+SH）；RTL gemm_row 的乘法为 32×16→48 位。
# 默认 0 = Q7 尾数（8-bit，MUL∈[64,127]）——与 v21–v33 完全一致。
Q15 = os.environ.get("TESS_Q15", "0") == "1"


def row_tables(m):
    """逐输出行的 (MUL, SH) 表：把 127/M 表示成 MUL·2^-(7+SH)。

    Q7（默认）：MUL ∈ [64,127] 8-bit 尾数；SH = max(0, bitlen(M)-8)，
      MUL = round(127·2^(7+SH)/M) 再 clamp 到 [64,127]。
    Q15（TESS_Q15=1）：MUL ∈ [1,65535] 16-bit 尾数（同 SH 起点），
      MUL = round(127·2^(15+SH)/M) clamp [1,65535]，SH 字段存 SH+8（使 7+SH_q15 = 15+SH）。
    有效增益 MUL/2^(7+SH) ≈ 127/M，与"per-row 浮点 scale"等价，但只需一次整数乘
    加一次移位；M=0（整行全零）时退化成 (127,0)（Q7）/(65535,8)（Q15），输出恒为 0。
    """
    M = np.maximum(np.asarray(m, dtype=np.int64), 1)
    SH = np.array([max(0, R.bitlen(int(v)) - 8) for v in M], dtype=np.int64)
    one = np.int64(1)
    if Q15:
        num = 127 * np.left_shift(one, 15 + SH)     # 127 * 2^(15+SH)
        MUL = (num + (M >> 1)) // M                 # round-half-up
        return (np.clip(MUL, 1, 65535).astype(np.int64),
                (SH + 8).astype(np.int64))
    num = 127 * np.left_shift(one, 7 + SH)          # 127 * 2^(7+SH)
    MUL = (num + (M >> 1)) // M                     # round-half-up
    return np.clip(MUL, 64, 127).astype(np.int64), SH.astype(np.int64)


def _residual_rms(model, tokens, sh, extra):
    """在给定 SH（SH_ADD 再 +extra）下跑一遍，返回各层残差流 rms 的最大值"""
    model.sh, model.freeze, model.pos = dict(sh), set(R.SH_KEYS), 0
    for k in (f"SH_ADD_L{l}" for l in range(R.L)):
        model.sh[k] += extra
    dbg = {}
    model._run(list(tokens), dbg=dbg)
    return max(float(np.sqrt((dbg[f"L{i}"]["x_out"] ** 2).mean())) for i in range(R.L))


def calibrate(weights, luts, tokens=CALIB_PROMPT):
    """标定 SH 与 per-channel 慢表（确定性，逐趟前进，不做可能发散的迭代）。

    第 1 趟：auto_sh（全局 SH 兜底值），边跑边记录每个矩阵的**逐行** max|y32|；
              SH_AV 暂按 0 处理，只记录 max|AV y32|。
    第 2 趟：冻结 SH_AV，其余重新 auto —— 让下游 SH 在正确的 SH_AV 下重算。
    第 3 趟：按第 1+2 趟的逐行 max 生成 (MUL, SH) 表并实跑一遍；
    第 4 趟：用前三趟累计的逐行 max 重算表再跑一遍（防"换表后幅值变大→饱和"）。
    第 5 趟：按 RMS_TARGET 选最小的 SH_ADD 额外右移；
    第 6 趟：全部冻结，作为最终校核趟（记录 svh 注释里的 max|y32|）。
    """
    model = R.Tessera(weights, luts, dict.fromkeys(R.SH_KEYS, 0))
    model.auto_sh = True
    model.cal_rows = {}                 # 逐行 max|y32| 累加器（跨趟取最大）
    passes = 0
    cal1 = {}
    model._run(list(tokens), cal1)
    passes += 1
    sh = dict(model.sh)
    av = tuple(f"SH_AV_L{l}" for l in range(R.L))
    for k in av:
        sh[k] = max(0, R.bitlen(cal1.get(k, 0)) - R.POW2_SHIFT)

    model.sh, model.freeze, model.pos = dict(sh), set(av), 0
    cal2 = {}
    model._run(list(tokens), cal2)
    passes += 1
    sh.update(model.sh)

    # ---- per-channel 慢表：两轮定表（第 2 轮用累计 max，避免换表后饱和）
    tables = {nm: row_tables(model.cal_rows[nm])
              for nm, _k in R.MAT_SH if nm in model.cal_rows}
    for nm, (mul, shq) in tables.items():
        model.mul[nm], model.shq[nm] = mul, shq
    model.pos = 0
    cal3 = {}
    model._run(list(tokens), cal3)
    passes += 1
    tables = {nm: row_tables(model.cal_rows[nm])
              for nm, _k in R.MAT_SH if nm in model.cal_rows}
    for nm, (mul, shq) in tables.items():
        model.mul[nm], model.shq[nm] = mul, shq
    model.pos = 0
    cal4 = {}
    model._run(list(tokens), cal4)
    passes += 1
    model.cal_rows = None

    if RMS_TARGET is not None:                  # 残差分辨率修正
        extra = next((e for e in range(8)
                      if _residual_rms(model, tokens, sh, e) <= RMS_TARGET), 7)
        passes += extra + 1
        for k in (f"SH_ADD_L{l}" for l in range(R.L)):
            sh[k] += extra
    else:
        extra = 0

    model.sh, model.freeze, model.pos = dict(sh), set(R.SH_KEYS), 0
    cal5 = {}
    model._run(list(tokens), cal5)
    passes += 1
    return sh, cal5, passes, extra, tables


def write_svh(sh, maxabs, iters, extra=0, tables=None, path=SVH):
    """把 SH 与 per-channel 表地址写成 rtl/params.svh（localparam int，一层一组）"""
    lines = [
        "// Tessera-440K 量化参数 —— 由 tools/tessera/quantize.py 自动生成，勿手改",
        "`ifndef TESS_PARAMS_SVH",
        "`define TESS_PARAMS_SVH",
        f"// {WEIGHT_SOURCE or f'seed={SEED}'}, 标定 prompt={CALIB_TEXT!r} "
        f"({_cal_desc()}), 标定前向 {iters} 趟",
        "// 语义（有 per-channel 表时）：y_q[n] = sat8(rs(y32[n]*MUL[n], 7+SH[n]))",
        f"// per-channel MUL：{'16-bit Q15 尾数（TESS_Q15=1）' if Q15 else '8-bit Q7 尾数（MUL∈[64,127]）'}",
        "// 语义（无表 / 兜底）：y_q = sat8(rs(y32, SH))；SH = max(0, bitlen(max|y32|) - 7)",
        "// 残差：r = sat8(x + rs(y_q, SH_ADD))，加数就是上一步的 y_q",
        "",
    ]
    for _, key in R.MAT_SH:
        lines.append(f"localparam int {key:<13s} = {sh[key]:2d};"
                     f"   // max|y32| = {maxabs.get(key, 0)}")
    lines.append("")
    for k in (f"SH_AV_L{l}" for l in range(R.L)):
        lines.append(f"localparam int {k:<13s} = {sh[k]:2d};"
                     f"   // max|AV y32| = {maxabs.get(k, 0)}")
    for k in (f"SH_ADD_L{l}" for l in range(R.L)):
        lines.append(f"localparam int {k:<13s} = {sh[k]:2d};"
                     f"   // 公式值 0 + 残差分辨率修正 {extra}（加数 max|y_q| = "
                     f"{maxabs.get(k, 0)}）")
    lines += ["", "// CONTRACT 2.9 的命名（与上面对应项等值）"]
    for alias, base in R.SH_ALIAS.items():
        lines.append(f"localparam int {alias:<13s} = {base};")
    gamma_names = ",".join(f"L{l}.g{k}" for l in range(R.L) for k in (1, 2))
    lines += ["", f"// int8 平铺布局（docs/66 §2）：w.mem = 连续 int8 字节流（emb → L0... → L{R.L-1}.down），",
              "// 每行 1 字节（1 个权重），行主序、无 padding；A_* = 字节偏移（w.mem 行号），",
              "// AN_* = 32-bit 字偏移（= A_*/4，RTL 的 wbase 用这个；每字 4 个 int8 权重）。",
              f"// γ {2*R.L}×128 不在 w.mem 里：mem/gamma.mem（{R.GAMMA_BYTES} B）→ mem/hex/gram.mem（{R.GAMMA_WORDS}×64-bit），",
              f"// gram[r*16+q]：r=0..{2*R.L-1} → {gamma_names}；q=0..15 为行内第 q 个 64-bit 字。"]
    for name, elem_off, byte_off, rows, cols in R.an_layout():
        if R.is_gamma(name):
            continue            # γ 走 gram ROM，不给 A_*/AN_*
        key = name.replace('.', '_').upper()
        lines.append(f"localparam int A_{key:<9s} = {byte_off:6d};"
                     f"   // 0x{byte_off:05X}  {rows}x{cols} int8")
        lines.append(f"localparam int AN_{key:<8s} = {byte_off // 4:6d};"
                     f"   // 0x{byte_off // 4:05X}  32-bit 字地址（4 权重/字）")
    lines.append(f"localparam int A_TOTAL   = {R.WMEM_BYTES};   // w.mem 行数（字节）= emb+linears")
    lines.append(f"localparam int AN_TOTAL  = {R.WMEM_WORDS};   // 32-bit 字数（= A_TOTAL/4）")
    lines.append(f"localparam int G_TOTAL   = {R.GAMMA_BYTES};   // gamma.mem 行数（字节）= γ {2*R.L}×128")
    lines.append(f"localparam int GN_TOTAL  = {R.GAMMA_WORDS};   // gram ROM 行数（64-bit 字）")
    lines += ["", "// per-channel 重量化表的行基址（MUL/SH 两张表共用；表长 = 权重行数）",
              "// y_q[n] = sat8(rs(y32[n] * MUL[T_<名> + n], 7 + SH[T_<名> + n]))"]
    b = 0
    for nm, rows in R.table_rows():
        key = nm.replace('.', '_').upper()
        lines.append(f"localparam int T_{key:<9s} = {b:5d};   // +{rows} 行")
        b += rows
    lines.append(f"localparam int T_TOTAL   = {R.TABLE_TOTAL};   // 表行数（MUL/SH 各这么多行；MUL 16-bit 时 hex 每行 4 hex）")
    lines.append(f"// LM Head 不用 per-channel（logits 跨行必须可比，逐行缩放会改 argmax）；"
                 f"T_LM 那 512 行在表里恒为 (MUL=127, SH=0)，RTL 不消费。")
    lines += ["", "`endif  // TESS_PARAMS_SVH"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_sh(path=SVH):
    """从 params.svh 读回 SH（供 export_mem.py / gen_vectors.py 单跑时使用）"""
    txt = Path(path).read_text(encoding="utf-8")
    sh = {k: int(v) for k, v in re.findall(r"localparam int (\w+)\s*=\s*(\d+);", txt)}
    for alias, base in R.SH_ALIAS.items():
        if alias in sh:
            sh[base] = sh[alias]
    return sh


# ------------------------------------------------------------------- 入口
def main():
    weights, scales = build_weights()
    luts = R.default_luts()
    sh, maxabs, passes, extra, tables = calibrate(weights, luts)
    write_svh(sh, maxabs, passes, extra, tables)
    print(f"[quantize] 权重来源={WEIGHT_SOURCE}；参数量="
          f"{sum(v.size for v in weights.values())} "
          f"标定前向={passes} 趟（SH_ADD 额外 +{extra}）-> {SVH}")
    print("[quantize] SH:", " ".join(f"{k}={v}" for k, v in sh.items()))
    print("[quantize] per-channel 表行数="
          f"{sum(t[0].size for t in tables.values())}，"
          f"MUL 范围 {min(int(t[0].min()) for t in tables.values())}"
          f"..{max(int(t[0].max()) for t in tables.values())}")
    return {"weights": weights, "scales": scales, "luts": luts, "sh": sh,
            "maxabs": maxabs, "iters": passes, "extra": extra, "tables": tables}


if __name__ == "__main__":
    main()
