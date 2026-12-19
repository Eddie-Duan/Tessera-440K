# -*- coding: utf-8 -*-
"""Tessera-440K 位精确整数参考模型（纯 Python + numpy，无 torch、无 GPU）。

严格按 CONTRACT.md 第 2 节的整数语义实现：rs / sat8 / bitlen / BFP 量化 /
GEMV·GEMM（int8×int8→int32）/ Pow2-RMSNorm / RoPE(Q15) / 注意力分数(>>9) /
softmax(EXP_LUT + R + (e*R)>>23) / AV / SwiGLU / 残差 / LM Head + argmax。

约定：
  * 整数通路里没有任何浮点运算，全部是精确整数（numpy int64 只用于向量化加速，
    绝不引入浮点；|y32| ≤ 320*127*127，远小于 int32 上限，但用 int64 更保险）。
  * 右移一律用 `>>`：Python 与 numpy 对负数都是算术右移（向下取整），与 RTL 一致。
  * 规格里用 `rs()` 显式表达"加半个 LSB 再右移"的 round-half-up。
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

import norm_exact as NX          # 精确 RMSNorm 整数配方（v27，见 docs/90 §21）

# ---------------------------------------------------------------- 模型常量
V, D, H, HD = 512, 128, 8, 16
KVH, TMAX = 2, 128
QPG = H // KVH            # 每个 KV 头服务的 q 头数（GQA 分组 = 4）
GAMMA_INIT = 127          # γ 初值（Q7：127 ≈ 1.0）
POW2_SHIFT = 7            # BFP / Pow2-RMSNorm 的目标位宽
SILU_SH = 7               # SwiGLU：h = rs(SILU_LUT[g+128] * u, 7)
ROPE_Q = 15               # cos/sin 为 Q15
SCORE_SH = 9              # 注意力分数 s=(Q·K)>>SCORE_SH（原为 2=除 √HD=4；int8 q/k
                          # 均值 ~65、16 维点积可达 10⁴，>>2 后仍几乎全部 sat8 饱和，
                          # 梯度为 0、注意力学不动）。
                          # 先按任务书试 6：实测饱和率 70.7%/68.1%（仍 >20%），
                          # 加到 8 后标定权重上 12.7%/9.6%，但训练 3000 步后回升到
                          # 21.2%/35.3%（L1 未达标）；v3 再挪到 9 → 标定权重探针
                          # 0.22%/0.07%（results/_probe_sat.log），留足训练余量。
EXP_STEP = 4.0            # EXP_LUT[d] = round(128*exp(-d/4))，8 位可存（见 make_exp_lut）

# ------------------------------------------------ 权重内存布局（int8 平铺，docs/66 §2）
# 2026-12-15 int8 部署（docs/66）：所有权重（emb + 线性层 + γ）都是 int8（1 字节/元素）。
#   * mem/w.mem     = 连续 int8 字节流：emb → L0.wq ... L1.down（行主序、无 padding），
#                     393,216 B = WEIGHT_PARAMS；每行 1 个十进制字节（0..255）。
#   * mem/gamma.mem = γ 4×128 = 512 B（单独 ROM；RTL 放 gram ROM，不进 wmem）。
# A_* = 字节偏移（w.mem 行号，= 元素流下标，1 元素 1 字节）；AN_* = 32-bit 字偏移
# （= byte_off // 4，每行 128/320 B 都是 4 的倍数，天然对齐；RTL 的 wbase 用这个）。
# 形状可参数化（P1：L=2,FFN=320（393,728 参数）↔ L=4,FFN=104（390,144 参数））。
# 默认 = 生产形状 L=4,FFN=104（v30）；L2F320 回归用 TESS_LAYERS=2 TESS_FFN=320
# （并 TESS_WEIGHTS 指向 v27 ckpt）。TESS_LAYERS / TESS_FFN 在 import 时生效；
# 进程内切换用 configure_shape(layers, ffn)。
# 两种形状的权重 ROM 容量相同：w.mem 恒为 393,216 B（L=4 时尾部零填充 4,096 B）。
ALLOWED_SHAPES = ((2, 320), (3, 176), (4, 104))
WMEM_CAPACITY_BYTES = 393216     # Zynq-7020 权重 ROM 容量（w.mem 行数 = A_TOTAL = 393,216）
WROM_DEPTH = 16384               # 每个 32-bit 数组的深度（6 数组同址拼 64-bit）
N_ARRAYS = 6


def _build_layout(layers: int, ffn: int):
    """LAYOUT 顺序：emb；每层 L{l}.wq/wk/wv/wo/gate/up/down；最后 γ L{l}.g1, L{l}.g2（逐层）。

    γ 全部排在权重之后（LAYOUT 末尾），因此前面权重张量的 elem_off == byte_off。
    """
    shapes = [("emb", 512, 128)]
    for l in range(layers):
        shapes += [(f"L{l}.wq", 128, 128), (f"L{l}.wk", 32, 128), (f"L{l}.wv", 32, 128),
                   (f"L{l}.wo", 128, 128), (f"L{l}.gate", ffn, 128), (f"L{l}.up", ffn, 128),
                   (f"L{l}.down", 128, ffn)]
    for l in range(layers):
        shapes += [(f"L{l}.g1", 1, 128), (f"L{l}.g2", 1, 128)]
    out, off = [], 0
    for name, rows, cols in shapes:
        out.append((name, off, rows, cols))
        off += rows * cols
    return out


def _mat_sh(layers: int):
    """[(tensor, SH key)]：每层 wq/wk/wv/wo/gate/up/down 七个矩阵（顺序固定）。"""
    out = []
    for l in range(layers):
        for t in ("wq", "wk", "wv", "wo", "gate", "up", "down"):
            out.append((f"L{l}.{t}", f"SH_{t.upper()}_L{l}"))
    return out


def _sh_alias(layers: int):
    """CONTRACT 2.9 的短名 → 规范名（SH_G/SH_U/SH_DN 是 gate/up/down 的别名）。"""
    out = {}
    for l in range(layers):
        out[f"SH_G_L{l}"] = f"SH_GATE_L{l}"
        out[f"SH_U_L{l}"] = f"SH_UP_L{l}"
        out[f"SH_DN_L{l}"] = f"SH_DOWN_L{l}"
    return out


def _shape_state(layers: int, ffn: int) -> dict:
    """给定形状 → 全部派生常量（不改全局；供 import 初始化与 configure_shape 共用）。"""
    lay = _build_layout(layers, ffn)
    total = sum(r * c for _, _, r, c in lay)
    wp = sum(r * c for nl, _o, r, c in lay if not is_gamma(nl))
    gp = total - wp
    assert wp <= WMEM_CAPACITY_BYTES, (layers, ffn, wp)
    assert wp % 4 == 0 and gp % 8 == 0, (layers, ffn, wp, gp)
    mat_sh = _mat_sh(layers)
    trows = [(nm, r) for nm, _o, r, _c in lay if not is_gamma(nm) and nm != "emb"] + [("lm", 512)]
    return dict(
        LAYERS=layers, L=layers, FFN=ffn, F=ffn, LAYOUT=lay,
        TOTAL_PARAMS=total,
        I8_TENSORS=tuple(nm for nm, _o, _r, _c in lay),
        EMB_PARAMS=512 * 128,
        WEIGHT_PARAMS=wp, GAMMA_PARAMS=gp,
        WMEM_BYTES=WMEM_CAPACITY_BYTES, WROM_BYTES=WMEM_CAPACITY_BYTES,
        WMEM_WORDS=WMEM_CAPACITY_BYTES // 4, WROM_WORDS=WMEM_CAPACITY_BYTES // 4,
        W_PAD_BYTES=WMEM_CAPACITY_BYTES - wp,
        LAYER_STRIDE_BYTES=(wp - 512 * 128) // layers,
        LAYER_STRIDE_WORDS=((wp - 512 * 128) // layers) // 8,   # 64-bit 权重口字（L4: 10,112）
        LAYER_STRIDE_32=((wp - 512 * 128) // layers) // 4,      # 32-bit 字（L4: 20,224）
        GAMMA_BYTES=gp, GAMMA_WORDS=gp // 8,
        WROM_DEPTH=WROM_DEPTH,
        A_TOTAL=WMEM_CAPACITY_BYTES, AN_TOTAL=WMEM_CAPACITY_BYTES // 4,
        G_TOTAL=gp, GN_TOTAL=gp // 8,
        N_ARRAYS=N_ARRAYS, ARRAY_DEPTH=WROM_DEPTH,
        TABLE_TOTAL=sum(r for _n, r in trows),
        MAT_SH=mat_sh,
        SH_KEYS=[k for _, k in mat_sh] + [f"SH_AV_L{l}" for l in range(layers)]
                + [f"SH_ADD_L{l}" for l in range(layers)],
        SH_ALIAS=_sh_alias(layers),
    )


def _resolve_shape(layers, ffn):
    """None → 环境变量 TESS_LAYERS(默认 4) / TESS_FFN(默认 104)；只接受 ALLOWED_SHAPES。"""
    if layers is None:
        layers = int(os.environ.get("TESS_LAYERS", "4"))
    if ffn is None:
        ffn = int(os.environ.get("TESS_FFN", "104"))
    layers, ffn = int(layers), int(ffn)
    if (layers, ffn) not in ALLOWED_SHAPES:
        raise ValueError(
            f"只支持形状 {ALLOWED_SHAPES}（收到 TESS_LAYERS={layers}, TESS_FFN={ffn}）；"
            "L=2,FFN=320 是 393,728 参数基线，L=3,FFN=176 是 391,936 参数候选（P2），"
            "L=4,FFN=104 是 390,144 参数 P1 形状")
    return layers, ffn


def configure_shape(layers=None, ffn=None) -> tuple[int, int]:
    """进程内切换形状：configure_shape(2, 320) / configure_shape(3, 176) / configure_shape(4, 104)。

    layers/ffn 为 None 时读环境变量 TESS_LAYERS / TESS_FFN（默认 4 / 104 = 生产 v30）。
    只允许 ALLOWED_SHAPES；其它组合抛 ValueError。返回 (layers, ffn)。
    注意：已构造的 Tessera/TessNet 实例不会自动改形状，切换后需重新构造。
    """
    st = _shape_state(*_resolve_shape(layers, ffn))
    globals().update(st)
    return st["LAYERS"], st["FFN"]


def configure_ffn(ffn: int) -> None:
    """兼容旧接口：固定两层，只切 FFN（(2,320) 合法；其它 FFN 抛 ValueError）。"""
    configure_shape(2, ffn)


def is_gamma(name: str) -> bool:
    """γ（Pow2-RMSNorm 的 scale）也是 int8（初值 127），单独放 mem/gamma.mem"""
    return name.endswith(("g1", "g2"))


globals().update(_shape_state(*_resolve_shape(None, None)))


# int8 权重口径（docs/66 §2）：per-tensor denom=127, qmin=-127；emb/γ 同规则。
# 保留 I8_TENSORS 名字（现在 = 全部张量）；旧 int4 的 I4_PARAMS 已不存在。
I8_TENSORS = tuple(nm for nm, _o, _r, _c in LAYOUT)
EMB_PARAMS = 512 * 128                                  # 65,536
WEIGHT_PARAMS = sum(r * c for nl, _o, r, c in LAYOUT if not is_gamma(nl))  # 393,216
GAMMA_PARAMS = TOTAL_PARAMS - WEIGHT_PARAMS             # 512


def an_layout():
    """int8 平铺布局 → [(name, elem_off, byte_off, rows, cols)]

    * 权重（emb + linears）在 mem/w.mem 里连续排列：1 元素 = 1 字节，byte_off == elem_off，
      总长 WEIGHT_PARAMS = 393,216 B。
    * γ 不在 w.mem 里：byte_off = elem_off - WEIGHT_PARAMS（即 mem/gamma.mem 的行号），
      总长 GAMMA_PARAMS = 512 B。
    * AN_*（32-bit 字偏移）= byte_off // 4；每行 128 或 320 B 都是 4 的倍数。
    """
    out = []
    for name, off, rows, cols in LAYOUT:
        byte_off = off - WEIGHT_PARAMS if is_gamma(name) else off
        out.append((name, off, byte_off, rows, cols))
    return out


# 兼容旧名（外部脚本可能还引用 packed_layout；语义已换成 an_layout）
packed_layout = an_layout

# 说明（形状相关常量由 _shape_state 设置，见上）：
#   * WEIGHT_PARAMS = emb + 全部线性层（= w.mem 的数据字节数）；L=2: 393,216；L=4: 389,120。
#   * WMEM_BYTES = ROM 容量 393,216（w.mem 行数 = A_TOTAL）；L=4 时 w.mem 尾部补零
#     W_PAD_BYTES = 4,096 B，6 个 16,384×32-bit 数组的寻址范围不变（AN_TOTAL = 98,304）。
#   * GAMMA_BYTES = 全部 γ（L=2: 512；L=4: 1,024）；GAMMA_WORDS = GAMMA_BYTES // 8（gram ROM 行数）。
#   * A_*/AN_* 仍是字节 / 32-bit 字偏移；γ 的 byte_off = elem_off − WEIGHT_PARAMS。
#   * N_ARRAYS × ARRAY_DEPTH == AN_TOTAL（6 × 16,384 = 98,304，容量不随形状变）。
assert N_ARRAYS * ARRAY_DEPTH == AN_TOTAL


def table_rows():
    """per-channel 表的行布局 [(name, rows)]（顺序固定，RTL 用行基址索引）

    只有"输出要 sat8 重量化"的 14 个权重矩阵需要表（emb 只做查表/LM Head，
    不重量化，所以不在表里）；最后一项 LM Head 是恒等行（见 params.svh 注释）。
    MUL 与 SH 两张表共用同一套行号。
    """
    out = [(nm, r) for nm, _o, r, _c in LAYOUT
           if not is_gamma(nm) and nm != "emb"]
    out.append(("lm", 512))
    return out


# 矩阵 → SH 键 / SH_KEYS / SH_ALIAS / TABLE_TOTAL 均由 _shape_state 按层数生成：
#   SH_KEYS = [每层 7 个 SH_*_L{l}] + [SH_AV_L0..] + [SH_ADD_L0..]（顺序固定）。


# ------------------------------------------------------------------ 整数原语
def bitlen(x: int) -> int:
    """bitlen(x) = x==0 ? 0 : floor(log2|x|)+1（CONTRACT 2 节）"""
    x = abs(int(x))
    return 0 if x == 0 else x.bit_length()


def rs(x: int, s: int) -> int:
    """标量算术右移，round-half-up：rs(x,s) = (x + (1<<(s-1))) >> s；s=0 时等于 x"""
    x = int(x)
    return x if s == 0 else (x + (1 << (s - 1))) >> s


def sat8(x: int) -> int:
    """饱和到 int8 对称范围 [-127, 127]"""
    x = int(x)
    return -127 if x < -127 else (127 if x > 127 else x)


def rs_arr(x, s):
    """rs 的数组版；s 可以是标量，也可以是每行一个的 (T,1) 数组"""
    x = np.asarray(x, dtype=np.int64)
    if np.isscalar(s) or np.ndim(s) == 0:
        s = int(s)
        return x if s == 0 else (x + (1 << (s - 1))) >> s
    s = np.asarray(s, dtype=np.int64)
    add = np.where(s > 0, np.int64(1) << np.maximum(s - 1, 0), np.int64(0))
    return (x + add) >> s


def sat8_arr(x):
    """sat8 的数组版"""
    return np.clip(np.asarray(x, dtype=np.int64), -127, 127)


# ------------------------------------------------------------------- 查表生成
def make_exp_lut() -> np.ndarray:
    """EXP_LUT：33 项 8 位（128 = 1.0），EXP_LUT[0]=128，指数底数见 EXP_STEP。

    统一成 8 位的原因：DSP 的 ROM 端口只存 8 位字节，256 需要 9 bit 存不下。
    d>32 的位置（softmax 里 d 先 clamp 到 31）恒为 0，不进表。
    """
    return np.array([int(round(128.0 * math.exp(-d / EXP_STEP)))
                     for d in range(33)], dtype=np.int64)


def make_silu_lut() -> np.ndarray:
    """SILU_LUT：256 项 int8，SILU_LUT[g+128] = sat8(round(silu(g)))，g∈[-128,127]。

    取值范围即 g 的整数单位（silu(127)≈127），所以 rs(LUT*u,7) 相当于乘一个
    Q7 的门控系数。
    """
    return np.array([sat8(int(round(g * 0.5 * (1.0 + math.tanh(g / 2.0)))))
                     for g in range(-128, 128)], dtype=np.int64)


def make_rope_tables():
    """RoPE cos/sin：int16 Q15，形状 (TMAX, HD/2)，索引 [pos, dim/2]"""
    cos = np.zeros((TMAX, HD // 2), dtype=np.int64)
    sin = np.zeros((TMAX, HD // 2), dtype=np.int64)
    for i in range(HD // 2):
        theta = 10000.0 ** (-2.0 * i / HD)          # 频率
        for p in range(TMAX):
            ang = p * theta
            cos[p, i] = int(round(math.cos(ang) * 32767))
            sin[p, i] = int(round(math.sin(ang) * 32767))
    return cos, sin


def default_luts() -> dict:
    """默认参数表（quantize.py 会把它落盘成 .mem）"""
    cos, sin = make_rope_tables()
    return {"exp": make_exp_lut(), "silu": make_silu_lut(), "cos": cos, "sin": sin}


# --------------------------------------------------------------- BFP 块量化
def bfp_quantize_k(x):
    """向量（或若干行）→ int8 块浮点，返回 (q, k)。k 随向量走，不存盘。"""
    X = np.atleast_2d(np.asarray(x, dtype=np.int64))
    m = np.abs(X).max(axis=1)
    k = np.array([max(0, bitlen(int(v)) - POW2_SHIFT) for v in m], dtype=np.int64)
    return sat8_arr(rs_arr(X, k[:, None])), k


def bfp_quantize(x):
    """BFP 量化（只要 q）。注意：输入若已在 int8 范围内，则 k=0、输出恒等于输入。"""
    q, k = bfp_quantize_k(x)
    return q if np.ndim(x) == 2 else q[0]


def bfp_dequantize(q, k) -> np.ndarray:
    """BFP 反量化：xd = q << k（自检用）"""
    return np.asarray(q, dtype=np.int64) << np.asarray(k, dtype=np.int64)


def need_sh(x) -> int:
    """SH = max(0, bitlen(max|x|) - 7)：把满量程压到 ≤127 所需的最小右移量"""
    return max(0, bitlen(int(np.abs(x).max())) - POW2_SHIFT)


# =============================================================== 整数参考模型
class Tessera:
    """位精确整数参考模型。prefill 与 decode 共用 _run，只有 T 不同。"""

    def __init__(self, weights: dict, luts: dict | None = None, sh: dict | None = None,
                 mul: dict | None = None, shq: dict | None = None):
        self.w = {k: np.asarray(v, dtype=np.int64) for k, v in weights.items()}
        luts = luts or default_luts()
        self.cos, self.sin = luts["cos"], luts["sin"]
        self.exp_lut, self.silu_lut = luts["exp"], luts["silu"]
        self.sh = {k: 0 for k in SH_KEYS}
        self.sh.update({k: int(v) for k, v in (sh or {}).items()})
        # per-channel（逐输出行）重量化表：y_q[n] = sat8(rs(y32[n]*MUL[n], 7+SH[n]))
        self.mul = {k: np.asarray(v, dtype=np.int64) for k, v in (mul or {}).items()}
        self.shq = {k: np.asarray(v, dtype=np.int64) for k, v in (shq or {}).items()}
        self.cal_rows = None              # 标定时记录每个矩阵的逐行 max|y32|
        self.auto_sh = False              # True 时边跑边按 need_sh 标定 SH
        self.freeze = set()               # auto_sh 下不重算的 SH 键
        self.trace = None                 # 非 None 时记录注意力中间量
        self.reset()

    # ---- 构造 / 复位
    @classmethod
    def from_mem(cls, mem_dir) -> "Tessera":
        """从 mem/ 目录（params.json + w.mem + gamma.mem + LUT）加载

        int8 平铺（docs/66 §2）：
          * mem/w.mem     = WEIGHT_PARAMS 行十进制字节（0..255）：emb + 全部 linears 连续，
                            每行 1 个 int8 权重（byte_off == elem_off），行主序、无 padding；
          * mem/gamma.mem = GAMMA_PARAMS 行（512）：γ 4×128，行号 = elem_off − WEIGHT_PARAMS；
          * params.json 的 elem_off 是"元素流"下标（= LAYOUT 顺序），byte_off 是所在文件的行号。
        直接按 int8 signed 还原（字节 ≥128 减 256），不再做 nibble 解包。
        """
        d = Path(mem_dir)
        params = json.loads((d / "params.json").read_text(encoding="utf-8"))
        raw = np.loadtxt(d / "w.mem", dtype=np.int64).reshape(-1)
        assert raw.size == params["lines"], "w.mem 行数与 params.json 不符"
        assert raw.size == WMEM_BYTES, f"w.mem 行数 {raw.size} != {WMEM_BYTES}（int8 平铺）"
        assert raw.min() >= 0 and raw.max() <= 255, "w.mem 必须是字节 0..255"
        gray = np.loadtxt(d / "gamma.mem", dtype=np.int64).reshape(-1)
        assert gray.size == GAMMA_BYTES, f"gamma.mem 行数 {gray.size} != {GAMMA_BYTES}"
        assert gray.min() >= 0 and gray.max() <= 255, "gamma.mem 必须是字节 0..255"
        wstream = np.where(raw >= 128, raw - 256, raw)        # w.mem：int8 signed
        gstream = np.where(gray >= 128, gray - 256, gray)     # gamma.mem：int8 signed
        flat = np.empty(TOTAL_PARAMS, dtype=np.int64)         # 元素流（= LAYOUT 顺序）
        for t in params["layout"]:
            off = int(t["elem_off"])
            n = int(t["rows"]) * int(t["cols"])
            bo = int(t["byte_off"])
            src = gstream if is_gamma(t["name"]) else wstream
            flat[off:off + n] = src[bo:bo + n]
        assert flat.size == params["total"], "w.mem 解包后元素数与 params.json 不符"
        w = {t["name"]: flat[t["elem_off"]:t["elem_off"] + t["rows"] * t["cols"]]
             .reshape(t["rows"], t["cols"]) for t in params["layout"]}
        luts = {
            "exp": np.loadtxt(d / "exp_lut.mem", dtype=np.int64),
            "silu": np.loadtxt(d / "silu_lut.mem", dtype=np.int64),
            "cos": np.loadtxt(d / "rope_cos.mem", dtype=np.int64).reshape(TMAX, HD // 2),
            "sin": np.loadtxt(d / "rope_sin.mem", dtype=np.int64).reshape(TMAX, HD // 2),
        }
        mul, shq = {}, {}
        for name, t in (params.get("per_row") or {}).items():
            mul[name] = np.loadtxt(d / t["mul"], dtype=np.int64).reshape(-1)
            shq[name] = np.loadtxt(d / t["sh"], dtype=np.int64).reshape(-1)
        return cls(w, luts, params["sh"], mul, shq)

    def reset(self):
        """清空 KV cache 与位置计数"""
        self.pos = 0
        self.kv_k = [np.zeros((TMAX, KVH, HD), np.int64) for _ in range(L)]
        self.kv_v = [np.zeros((TMAX, KVH, HD), np.int64) for _ in range(L)]

    # ---- 单算子
    def _lin(self, A, name, sh_key, cal=None):
        """矩阵乘 + 重量化：y32 = A·wᵀ（int8×int8→int32）

        * 有逐行表（self.mul[name]）时用 per-channel 公式
          y_q[n] = sat8(rs(y32[n]*MUL[n], 7+SH[n]))；
        * 否则退回全局 SH：y_q = sat8(rs(y32, SH))。
        """
        y32 = A @ self.w[name].T
        _bump(cal, sh_key, y32)
        if self.cal_rows is not None:                 # 标定：逐行最大幅值
            r = np.abs(y32).max(axis=0)
            old = self.cal_rows.get(name)
            self.cal_rows[name] = r if old is None else np.maximum(old, r)
        if self.auto_sh and sh_key not in self.freeze:
            self.sh[sh_key] = need_sh(y32)            # 全局 SH 始终当兜底维护
        if name in self.mul:
            m = self.mul[name][None, :]
            s = 7 + self.shq[name][None, :]
            return sat8_arr(rs_arr(y32 * m, s))
        return sat8_arr(rs_arr(y32, self.sh[sh_key]))

    def _add_res(self, X, y, layer, cal=None):
        """残差：r = sat8(x + rs(y, SH_ADD))"""
        key = f"SH_ADD_L{layer}"
        _bump(cal, key, y)
        if self.auto_sh and key not in self.freeze:
            self.sh[key] = need_sh(y)
        return sat8_arr(X + rs_arr(y, self.sh[key]))

    def _norm(self, X, gname):
        """精确 RMSNorm（v27，docs/90 §21）：y = sat8((x·γ·T + 2^16) >> 17)，
        T ≈ 2^17·√128/√ss（见 norm_exact.py；RTL 的 norm_rms.sv / tb_norm 用同一配方）。

        旧口径（v≤26）是 Pow2-RMSNorm：y=sat8(rs(x·γ, k))，2^k 近似 rms（误差可达 ×√2）。
        """
        ss = (X * X).sum(axis=1)
        T = NX.t_of_ss(ss)
        return sat8_arr(rs_arr(X * self.w[gname] * T[:, None], NX.S))

    def _rope(self, X, pos0, heads):
        """RoPE：按 (pos, dim/2) 查 Q15 表，对每个头的相邻维对做复数旋转

        注意 sat8：|x*cos-y*sin|>>15 最大 (2*127*32767)>>15 = 254，必须饱和回
        int8（激活是 int8 存储；rtl/rope.sv 的 f_rope8 也是 f_sat8）。
        """
        T = X.shape[0]
        pos = np.arange(pos0, pos0 + T)
        idx = np.arange(HD // 2)[None, :]
        c = self.cos[pos[:, None], idx][:, None, :]
        s = self.sin[pos[:, None], idx][:, None, :]
        Xh = X.reshape(T, heads, HD)
        a = Xh[:, :, 0::2].copy()
        b = Xh[:, :, 1::2].copy()
        Xh[:, :, 0::2] = sat8_arr(rs_arr(a * c - b * s, ROPE_Q))
        Xh[:, :, 1::2] = sat8_arr(rs_arr(a * s + b * c, ROPE_Q))
        return Xh.reshape(T, heads * HD)

    def _softmax(self, s):
        """softmax：d=m-s（>31 记 31）→ EXP_LUT → S → R=floor(2^30/S) → sat8((e*R)>>23)

        注意 sat8：e[0]=128 时单元素行的 p=(128*2^23)>>23=128，超出 int8，
        CONTRACT §2.7 规定 p 落回 [-127,127]，RTL 的 f_prob8 也做同样的饱和。
        """
        m = int(s.max())
        d = np.minimum(m - s, 31)
        e = self.exp_lut[d]
        R = (1 << 30) // int(e.sum())
        return sat8_arr((e * R) >> 23)

    def _av(self, layer, q, pos0, T, cal=None):
        """注意力分数 + softmax + AV（逐 q 头；GQA：kvh = h//4）"""
        K, Vv = self.kv_k[layer], self.kv_v[layer]
        key = f"SH_AV_L{layer}"
        out = np.zeros((T, D), np.int64)
        for ti in range(T):
            t = pos0 + ti                       # 当前 query 的绝对位置（因果）
            for h in range(H):
                kh = h // QPG
                s32 = K[:t + 1, kh] @ q[ti, h * HD:(h + 1) * HD]
                s = sat8_arr(rs_arr(s32, SCORE_SH))    # 除以 2^SCORE_SH（6）
                p = self._softmax(s)
                y32 = Vv[:t + 1, kh].T @ p
                _bump(cal, key, y32)
                if self.auto_sh and key not in self.freeze:
                    self.sh[key] = max(self.sh[key], need_sh(y32))
                out[ti, h * HD:(h + 1) * HD] = sat8_arr(rs_arr(y32, self.sh[key]))
                if self.trace is not None:
                    self.trace.append({"layer": layer, "pos": t, "head": h,
                                       "s32": s32.tolist(), "scores": s.tolist(),
                                       "p": p.tolist()})
        return out

    # ---- 主干（prefill 与 decode 共用这一段）
    def _run(self, tokens, cal=None, dbg=None):
        T = len(tokens)
        pos0 = self.pos
        assert T > 0 and pos0 + T <= TMAX, f"上下文越界：{pos0}+{T} > {TMAX}"
        X = bfp_quantize(self.w["emb"][np.asarray(tokens)])        # (T,D) 残差流
        for layer in range(L):
            p = f"L{layer}"
            db = dbg.setdefault(p, {}) if dbg is not None else None
            # ---- 注意力分支
            xn = self._norm(X, f"{p}.g1")
            q = self._lin(xn, f"{p}.wq", f"SH_WQ_L{layer}", cal)
            k = self._lin(xn, f"{p}.wk", f"SH_WK_L{layer}", cal)
            v = self._lin(xn, f"{p}.wv", f"SH_WV_L{layer}", cal)
            q = self._rope(q, pos0, H)
            k = self._rope(k, pos0, KVH)
            self.kv_k[layer][pos0:pos0 + T] = k.reshape(T, KVH, HD)
            self.kv_v[layer][pos0:pos0 + T] = v.reshape(T, KVH, HD)
            att = self._av(layer, q, pos0, T, cal)
            o = self._lin(att, f"{p}.wo", f"SH_WO_L{layer}", cal)
            x1 = self._add_res(X, o, layer, cal)                       # 残差 1
            X = x1
            # ---- FFN 分支（SwiGLU）
            xn2 = self._norm(X, f"{p}.g2")
            g = self._lin(xn2, f"{p}.gate", f"SH_GATE_L{layer}", cal)
            u = self._lin(xn2, f"{p}.up", f"SH_UP_L{layer}", cal)
            h = sat8_arr(rs_arr(self.silu_lut[g + 128] * u, SILU_SH))
            d = self._lin(h, f"{p}.down", f"SH_DOWN_L{layer}", cal)
            X = self._add_res(X, d, layer, cal)                        # 残差 2
            if db is not None:
                db.update({"xn1": xn, "q": q, "k": k, "v": v, "attn": att, "o": o,
                           "x1": x1, "xn2": xn2, "gate": g, "up": u, "h": h,
                           "down": d, "x_out": X})
        xn = self._norm(X, f"L{L - 1}.g2")     # 末层 norm 复用最后一层的 g2（无独立 γ）
        logits = xn @ self.w["emb"].T          # LM Head（与 embedding 共享权重）
        self.pos += T
        return logits, xn

    # ---- 对外接口
    def prefill(self, tokens, dbg=None):
        """整段 prompt 一次算完，返回 (T,V) logits（每行一个位置）"""
        logits, _ = self._run(list(tokens), dbg=dbg)
        return logits

    def decode_one(self, token, dbg=None):
        """单 token 增量解码（与 prefill 同一段代码，只有 T=1）"""
        logits, _ = self._run([int(token)], dbg=dbg)
        return logits[0]

    def forward(self, tokens, n_steps=0):
        """prefill + n_steps 步自回归解码，返回 [(logits(512), argmax), ...]"""
        lg = self.prefill(tokens)
        steps = [(lg[-1].copy(), int(np.argmax(lg[-1])))]
        for _ in range(n_steps):
            lg = self.decode_one(steps[-1][1])
            steps.append((lg, int(np.argmax(lg))))
        return steps


def _bump(cal, key, y32):
    """标定：记录某个中间量的 max|x|（cal 为 None 时什么都不做）"""
    if cal is not None:
        cal[key] = max(cal.get(key, 0), int(np.abs(y32).max()))


# ================================================================ fp32 对照模型
class TesseraFP32:
    """"同一结构"的 float32 版，用于结构正确性抽查。

    两种口径（round_to_grid 开关）：
      * False（默认）：纯实数前向，只在 ±127 处裁剪 —— 与整数模型的差异 = 量化噪声；
      * True：在所有激活边界按整数模型的网格取整（rs/rnd-half-up），
              exp/silu 仍用精确实数 —— 与整数模型的差异只剩 LUT 近似，
              用来判定"整数实现 == 同一结构的实数实现"，即结构/算术正确性。
    两者都不共用 _run（独立写一遍），这样同一处结构 bug 要两边都写错才会漏掉。
    """

    def __init__(self, m: Tessera):
        self.w = {k: v.astype(np.float32) for k, v in m.w.items()}
        self.sh = m.sh
        self.mul = m.mul
        self.shq = m.shq
        self.cos = m.cos.astype(np.float32) / 32768.0
        self.sin = m.sin.astype(np.float32) / 32768.0
        self.round_to_grid = False      # True：把激活也落到整数模型的量化网格上
        self.reset()

    def reset(self):
        self.pos = 0
        self.kv_k = [np.zeros((TMAX, KVH, HD), np.float32) for _ in range(L)]
        self.kv_v = [np.zeros((TMAX, KVH, HD), np.float32) for _ in range(L)]

    @staticmethod
    def _clip(x):
        return np.clip(x, -127.0, 127.0)

    def _q(self, x, clip=True):
        """输出落到激活网格：round_to_grid 时按 rs(x,0) 的 round-half-up 取整"""
        x = np.floor(x + 0.5) if self.round_to_grid else x
        return self._clip(x) if clip else x

    def _lin(self, A, name, sh_key):
        y = A @ self.w[name].T
        if name in self.mul:                          # per-channel：乘 MUL/2^(7+SH)
            y = y * self.mul[name] / np.float32(2.0) ** (7 + self.shq[name])
        else:
            y = y / np.float32(2.0 ** self.sh[sh_key])
        return self._q(y)

    def _norm(self, X, gname):
        # v27 精确 RMSNorm 的实数版（与 train.TessNet.norm 非硬口径一致）：
        #   y = sat8(x·γ / sqrt(mean(x²)))＝x·γ·√128/√ss（ss=0 → 0）
        ss = (X * X).sum(axis=1)
        rms = np.sqrt(ss / np.float32(D))
        inv = np.where(rms > 0, np.float32(1.0) / np.maximum(rms, np.float32(1e-12)),
                       np.float32(0.0)).astype(np.float32)
        return self._q(X * self.w[gname] * inv[:, None])

    def _rope(self, X, pos0, heads):
        T = X.shape[0]
        pos = np.arange(pos0, pos0 + T)
        idx = np.arange(HD // 2)[None, :]
        c = self.cos[pos[:, None], idx][:, None, :]
        s = self.sin[pos[:, None], idx][:, None, :]
        Xh = X.reshape(T, heads, HD)
        a = Xh[:, :, 0::2].copy()
        b = Xh[:, :, 1::2].copy()
        Xh[:, :, 0::2] = self._q(a * c - b * s, clip=True)
        Xh[:, :, 1::2] = self._q(a * s + b * c, clip=True)
        return Xh.reshape(T, heads * HD)

    def _softmax(self, s):
        """与 EXP_LUT 同一指数的实数版：p ≈ 128*e_i/Σe（128 = 2^30/2^23）"""
        m = float(s.max())
        e = np.exp(-np.minimum(m - s, 31.0) / EXP_STEP)
        return (128.0 * e / e.sum()).astype(np.float32)

    def _av(self, layer, q, pos0, T):
        K, Vv = self.kv_k[layer], self.kv_v[layer]
        sh = np.float32(2.0 ** self.sh[f"SH_AV_L{layer}"])
        out = np.zeros((T, D), np.float32)
        for ti in range(T):
            t = pos0 + ti
            for h in range(H):
                kh = h // QPG
                s = self._clip((K[:t + 1, kh] @ q[ti, h * HD:(h + 1) * HD]) / (2.0 ** SCORE_SH))
                p = self._softmax(s.astype(np.float32))
                out[ti, h * HD:(h + 1) * HD] = self._q(
                    (Vv[:t + 1, kh].T @ p) / sh)
        return out

    def _run(self, tokens, dbg=None):
        T = len(tokens)
        pos0 = self.pos
        assert T > 0 and pos0 + T <= TMAX
        X = self.w["emb"][np.asarray(tokens)].astype(np.float32)
        for layer in range(L):
            p = f"L{layer}"
            db = dbg.setdefault(p, {}) if dbg is not None else None
            xn = self._norm(X, f"{p}.g1")
            q = self._rope(self._lin(xn, f"{p}.wq", f"SH_WQ_L{layer}"), pos0, H)
            k = self._rope(self._lin(xn, f"{p}.wk", f"SH_WK_L{layer}"), pos0, KVH)
            v = self._lin(xn, f"{p}.wv", f"SH_WV_L{layer}")
            self.kv_k[layer][pos0:pos0 + T] = k.reshape(T, KVH, HD)
            self.kv_v[layer][pos0:pos0 + T] = v.reshape(T, KVH, HD)
            att = self._av(layer, q, pos0, T)
            o = self._lin(att, f"{p}.wo", f"SH_WO_L{layer}")
            x1 = self._q(X + o / np.float32(2.0 ** self.sh[f"SH_ADD_L{layer}"]))
            X = x1
            xn2 = self._norm(X, f"{p}.g2")
            g = self._lin(xn2, f"{p}.gate", f"SH_GATE_L{layer}")
            u = self._lin(xn2, f"{p}.up", f"SH_UP_L{layer}")
            sig = 1.0 / (1.0 + np.exp(-np.clip(g, -80.0, 80.0)))   # silu 的精确版
            h = self._q(g * sig * u / np.float32(2.0 ** SILU_SH))
            d = self._lin(h, f"{p}.down", f"SH_DOWN_L{layer}")
            X = self._q(X + d / np.float32(2.0 ** self.sh[f"SH_ADD_L{layer}"]))
            if db is not None:
                db.update({"xn1": xn, "q": q, "k": k, "v": v, "attn": att, "o": o,
                           "x1": x1, "xn2": xn2, "gate": g, "up": u, "h": h,
                           "down": d, "x_out": X})
        xn = self._norm(X, f"L{L - 1}.g2")
        self.pos += T
        return xn @ self.w["emb"].T

    def prefill(self, tokens, dbg=None):
        return self._run(list(tokens), dbg=dbg)

    def decode_one(self, token):
        return self._run([int(token)])[0]
