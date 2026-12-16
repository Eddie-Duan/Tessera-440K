# -*- coding: utf-8 -*-
"""v27 docs patch part 1: docs/90 §21.6; docs/70 §4/§18/§19; docs/66 §15. (12/17 00:40)"""
import io, re, sys
from pathlib import Path
T = Path(__file__).resolve().parents[2]
def rd(p): return (T/p).read_text(encoding="utf-8")
def wr(p, s): (T/p).write_text(s, encoding="utf-8")

# ---------------- docs/90: append §21.6 ----------------
p = "docs/90_experiment_report.md"
s = rd(p)
if "### 21.6" not in s:
    s = s.rstrip() + """

### 21.6 部署口径复现的 Torch 陷阱：float32 里的「精确整数」除法（12/17 00:20–00:29）

- **现象**：v27 权重（精确 RMSNorm 重训）部署后 `run_all.py` 的 `Torch int8 对拍` FAIL：10,240 logits 不等 4,074 个、max|diff|=2,272；但 int 权重 / SH / per-channel 表 / argmax(8/8) 全一致。v21 权重时同一检查通过（数据巧合）。
- **定位**：`results/exp/_diag_torch_vs_ref.py` 逐层比较 ref_int vs `TessNet(hard=True)` → 首个分歧 **`L0.attn` 11/1536（max 1）**，此前 `xn1/q/k/v` 全 0，之后逐层放大；`_diag_softmax.py` 定位到唯一一行：pos 6、head 5、heads_kv 1，`S=176`、`e=11` → 整型 `R=⌊2³⁰/S⌋=6100805`（`p=7`），而 Torch float32 的 `2^30/S` 算出 `6100806`（`p=8`）。
- **根因**：`tools/tessera/train.py` 的 hard 软区把 `R=2³⁰/S` 与 `p=⌊e·R/2²³⌋` 放在 float32 里做——`2³⁰`、`2²³` 超出 float32 的 24-bit 有效位，大整数取整误差 ±1，再被饱和/累加放大。ref_int/RTL 一直是 int64/int32，未受影响。
- **修**（`train.py:273-279`）：`e = exp_lut[d.long()]`（整数 LUT，float32 存 ≤128 精确）、`S = e.sum`（≤2048 精确）、`Rr = torch.div(full_like(S, 1<<30), S, rounding_mode="floor")`、`p = sat8(torch.div(e*Rr, 1<<23, rounding_mode="floor"))`。实测 `torch.div(..., rounding_mode="floor")` 对 float 也给出精确 floor（6100805、7）✓。
- **验证**：`_diag` total bad 0、prefill logits 0/6144；`check_i8_torch` PASS（10,240 logits 全等、max|diff|=0、argmax 8/8，4.3s）；`run_all.py` exit 0「全部通过」。修后重评 v27（`bpe_i8_eval_v27b.json`）：old 17.113% / 2.6793、new 20.143% / 2.5695——与修前 4 位小数一致（旧 17.101 / 40.997 也仅差 0.01 pt）。
- **教训**：任何整型协议的参考实现不要用 float32 算 `2^30/S`、`e·R`、大乘累加；用 `rounding_mode="floor"` 的整数除法或 int64。
"""
    wr(p, s)
    print("docs/90 §21.6 appended")

# ---------------- docs/70: §4 rewrite + §18/§19 notes ----------------
p = "docs/70_architecture.md"
s = rd(p)
old4 = s[s.index("## 4. RMSNorm（Pow2 近似）"):s.index("**实测电平数（v3）：**")]
new4 = """## 4. RMSNorm（精确整数 rsqrt，v27 起）

> v27 起数值语义换成**精确 RMSNorm**（消融显示旧 Pow2 近似是精度主因，见 `docs/90` §21）；`rtl/norm_pow2.sv` 已删除，由 `rtl/norm_rms.sv` 取代。历史 Pow2 口径保留在本文底部「历史」段。

标准写法：

```
y[j] = x[j] / sqrt(mean(x²) + ε) × γ[j]
```

硬件实现（`rtl/norm_rms.sv`，与 `tools/tessera/norm_exact.py` 逐位一致）：

```
ss   = Σ x[j]²                          （int32，128 项；v27 实测 163,840 行：10,176 .. 630,750）
S    = 17
T    = ⌊2^17 · √128 / √ss⌋              （由 256 项 LUT + 移位给出；相对误差 ≤ 0.24%）
y[j] = sat8( (x[j]·γ[j]·T + 2^16) >> 17 )（round-half-up）
```

| 项 | 值 |
|---|---|
| `T` 位宽 | 22-bit（0..1,483,024；进 DSP48E1 的 25×18 中 18-bit 有效） |
| `T` 计算 | `K=bitlen(ss)−1`、`u=K−16`、`p=u&1`、`w=u>>1`；`tbl=⌊2^(5+w)·2^24/√(2^(1+p)·(64+m))⌋`，`m`=归一化高 6 位 → `T=tbl>>(5+w)`；`T[0]=0`；ss<128 时左移（RTL 支持，实测不出现） |
| `ss` 位宽 | int32（128×127² ≈ 2.07M，安全） |
| `γ` 精度 | **int8**（每层 2 个），共 512 B |
| 输出 | int8，`sat8` 到 ±127 |
| 与 float 精确参考（`√(mean+1e-12)`）差 | mean|Δ|=0.143、max=1（γ=1）；旧 Pow2 口径 mean 6.93、max 37、rel RMS 12.8% |
| 流水 | pass1 4 拍/字（同旧）→ `S_T` 1 拍 → pass2 4 拍/字（旧 3 拍）：每 norm 约 +17 拍，每 token 5 次 norm ≈ **+85 拍/token** |

**历史（Pow2 近似，v2–v26）：** `k = (nbl − 7) >> 1`、`y[j] = sat8(rsh(x[j]·γ[j], k))`；v1 时 `k=nbl−7`（等效除 **r²** 而非 r，norm 输出只剩 3~4 个电平），v2 加 `>>1` 后升到 30~82 电平，准确率 27.9%→40.3%。v3 实测 rms 80.2~97.0。

"""
s = s.replace(old4, new4, 1)
s = s.replace("（§4–§13 的 BFP、Pow2-RMSNorm、RoPE、softmax、SwiGLU、int8 重量化）",
              "（§4–§13 的 BFP、RMSNorm、RoPE、softmax、SwiGLU、int8 重量化；其中 RMSNorm 在 v27 起由 Pow2 近似换成精确整数 rsqrt，§4）", 1)
s = s.replace("| Pow2-RMSNorm（`2^-k` 代替 `1/rms`） | 归一化精度 ~6 位 | 换精确 rsqrt：LUT + 牛顿迭代，约 +40 LUT |",
              "| ~~Pow2-RMSNorm~~（v27 已换精确 rsqrt） | 旧口径归一化精度 ~6 位；v27 起误差 ≤0.24% | **已做**（LUT 256×22b + 移位；成本见 `docs/20` §16） |", 1)
wr(p, s)
print("docs/70 §4/§18/§19 updated")

# ---------------- docs/66: append §15 ----------------
p = "docs/66_int8.md"
s = rd(p)
if "## 15. v27" not in s:
    s = s.rstrip() + """

## 15. v27：精确 RMSNorm（12/16 23:14–12/17；数值语义改动）

> 部署侧配方；实验/消融依据见 `docs/90` §21，完整链见 `docs/90` §22。旧 Pow2-RMSNorm 在 v27 起废除。

### 15.1 整数配方（`tools/tessera/norm_exact.py`）

- `ss = Σ x²`（int64 in Python / int32 in RTL，128 项）；`S = 17`；`T = ⌊2^17·√128 / √ss⌋`。
- `y = sat8( (x·γ·T + 2^16) >> 17 )`（round-half-up；γ int8，初值 127≈1.0）。
- `T` 用 256 项 LUT + 移位（`tools/tessera/gen_norm_lut.py` → `rtl/norm_lut.svh`）：`K=bitlen(ss)−1`、`u=K−16`、`p=u&1`、`w=u>>1`、`m`=归一化高 6 位；`T=tbl>>(5+w)`；`T[0]=0`；ss<128 左移。
- 精度：T 相对误差 ≤0.24%；与 float 精确参考 mean|Δ|=0.143、max=1；旧口径 mean 6.93、max 37、rel RMS 12.8%。
- 三方一致：`check_i8_torch` 10,240 logits 逐值相等（max|diff|=0）；`tb_norm` 84/84（含 13 个 T 边界）；RTL `norm_rms.sv` ↔ `ref_int.py` ↔ `train.py` hard/soft。

### 15.2 RTL/回归

- `rtl/norm_rms.sv`（新）替换 `rtl/norm_pow2.sv`（删）；`tess_pkg.svh` 加 `norm_lut.svh`、`f_rms_T()`、新 `f_norm8(x,g,T)`；`sched.sv` 例化改名 `norm_rms u_norm`。
- 回归：`sim.ps1` 10/10 ALL PASS；`run_all.py` exit 0；`tb_axil` DBG slot48 改为 `T`（`{10'd0,T[21:0]}`，113→118 checks）。
- 重训后权重 = `tools/tessera/bpe/trained_bpe_i8_v27.npz`（30k 步，best_step=27000，val8 3.8528/20.52%，full-val 3.8451/20.58%，sha256 `EDD0AFA2…`）；评测 old 17.113%/2.6793、new 20.143%/2.5695（较 v21 部署 −0.1372/−0.1669 bpb）。
- **踩坑（必须记住）**：改数值语义后不能只跑 `gen_vectors.py`（golden 会用新语义重算，但 `mem/hex`/`params.json`/`SH` 仍是旧标定 → tb_model/tb_sample 假 FAIL）；必须整链 `run_all.py`。
"""
    wr(p, s)
    print("docs/66 §15 appended")
