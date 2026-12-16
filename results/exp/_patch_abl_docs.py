# -*- coding: utf-8 -*-
"""Append docs/90 §21 (part 1: ablation + exact RMSNorm design/impl) + ledger rows 69-70."""
import io, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
p = REPO / "docs" / "90_experiment_report.md"
s = p.read_text(encoding="utf-8")

ledger = (
"| 69 | 结构消融（6 变体 ×15k 步，12/16 23:07–23:51） | `results/exp/_ablate_struct.py`：`TessNet(hard=False)` 单结构 monkeypatch（`norm_exact`/`attn_nat`/`attn_exp2`/`score_wide`/`sat_off`）+ `base`；同 seed/teacher/配方；eval hard/soft × old_100k/new_1M | 5 变体完成：**`norm_exact` −0.107/−0.130 bpb（old/new 硬口径）**；`score_wide` +0.022/+0.024、`attn_exp2` +0.027/+0.031、`attn_nat` +0.058/+0.065 均变差；`base` 复现部署（2.81674/2.7365 vs 部署 2.8165/2.7364 ✓）；`sat_off` 连崩 2 次（RAM 争抢 `fatal : Memory allocation failure`）后单跑重试 | ✅ 主因 = pow2-RMSNorm | `results/exp/abl_*.json`、`docs/90` §21.2 |\n"
"| 70 | 精确 RMSNorm 全链路实现（12/16 23:14–23:40） | `tools/tessera/norm_exact.py`（新）、`gen_norm_lut.py`（新）、`rtl/norm_lut.svh`（新）、`rtl/norm_rms.sv`（新，删 `norm_pow2.sv`）、`tess_pkg.svh`、`ref_int.py`、`train.py`、`tb_norm`、`tb_axil`、`tb_sample` | `check_i8_torch` 10,240 logits 逐值相等；`run_all` 余弦 0.9996/0.9997、argmax 11/12；sim **10/10 ALL PASS**（tb_norm 84/84 cycles=387、tb_model E2E PASS）；T LUT max rel err 0.236%（ss∈[128,2^21)）；实测 ss min=10,176（163,840 行）→ T 恒 ≤18-bit | ✅ 可部署；fp32 前向 cosine 修后达标 | `docs/90` §21.5、`rtl/norm_rms.sv` |\n"
)
anchor = "| — | **未执行/未做** |"
assert anchor in s, "ledger anchor not found"
assert "| 69 | 结构消融" not in s, "already patched"
s = s.replace(anchor, ledger + anchor, 1)

sec = r'''

## 21. 精度主因：结构消融 → 精确 RMSNorm（12/16 23:00–12/17）

> 背景：§19 证明 int8 格点代价≈0；§20 证明加宽/加深/温度/权重格点都不能解释 fp32 探针与部署的 0.32/0.40 bpb 差距（剩余指向 `TesseraFP32` 结构前向本身）。用户 12/16 23:02 授权 **(a) 结构消融**、**(b) 更大教师/语料/容量**，并允许「改硬件、榨干 7Z-020 资源」。本节做 (a)：先单结构消融锁定主因，再把胜出项做成可部署的整数配方 + RTL。

### 21.1 消融设计（`results/exp/_ablate_struct.py`）

- 被测对象与部署同源：`TessNet(hard=False)`（`train.py` 的 **TesseraFP32** 前向）；每次只 monkeypatch **一个**结构，其余与 `base` 完全相同。
- 6 变体定义：
  - `base`：原样（对照；应复现部署学生 2.8165/2.7364）；
  - `norm_exact`：RMSNorm 由 pow2 近似改为**精确 RMSNorm**——非硬口径用 `1/rms` 实数缩放，硬口径用 `norm_exact.py` 整数配方 `y=sat8((x·γ·T+2^16)>>17)`、`T≈2^17·√128/√ss`；
  - `attn_nat`：注意力分数缩放改自然 `1/√HD`（原本 `SCORE_SH=9`，等价 ×4）；
  - `attn_exp2`：softmax `EXP_STEP` 4→2（更尖）；
  - `score_wide`：分数右移 9→7（×4 更宽，验证是否饱和）；
  - `sat_off`：关闭全部 `sat8` 钳位（仅消融，不可部署）。
- 共同配方：15k 步 from scratch、seed 20261210、teacher `teacher_bpe.npz`（10.8M）、α=0.5、T=1.0、lr 3e-4（warmup 500，cos 到 0.1×）、batch 32×seq 128、int8 权重格点（`W_QMAX=127`，`q_ste` 下界 −127）、recal 250、calib 固定 `[80,388,96,61,3]`、`lscale` auto（初始 logits std：base 31954.3 / norm_exact 32093.5 / attn_nat 30857.0 / attn_exp2 31074.2 / score_wide 31629.7）。
- 评测：`eval_bpe.eval_stream(net, tokens, lens, seq=128, batch=32, n_boot=300)`，两套集（old_100k / new_1M）× 两口径（`hard=True` 部署硬格点、`hard=False` 同权重 fp32 前向）；bpb 用各自 σ 标定（BPE 平均 2.33 B/token）。
- 运行：5 个变体并行 23:07–23:51（共享 RTX 5070 Laptop，~6.0 it/s，单变体 15k 步约 2470–2490 s）；`sat_off` 因 5 进程争抢系统 RAM（16 GB 仅余 ~0.9 GB）连续两次 `fatal : Memory allocation failure`（`train_distill.py:434 opt.step()`），另起单独重跑。

### 21.2 消融结果（15k 步；bpb 越小越好，粗体=胜出）

| 变体 | old_100k hard | old_100k soft | new_1M hard | new_1M soft | Δhard old | Δhard new | acc old/new（hard） |
|---|---|---|---|---|---|---|---|
| `base`（对照） | 2.81674 | 2.81957 | 2.73650 | 2.73967 | — | — | 14.31% / 16.51% |
| **`norm_exact`** | **2.70956** | **2.69304** | **2.60701** | **2.58918** | **−0.1072** | **−0.1295** | **16.57% / 19.37%** |
| `score_wide` | 2.83863 | 2.81257 | 2.76024 | 2.72918 | +0.0219 | +0.0237 | 13.11% / 15.36% |
| `attn_exp2` | 2.84400 | 2.84637 | 2.76736 | 2.76964 | +0.0273 | +0.0309 | 12.26% / 14.76% |
| `attn_nat` | 2.87484 | 2.85426 | 2.80166 | 2.78037 | +0.0581 | +0.0652 | 11.87% / 14.29% |
| `sat_off` | 见 21.4 | | | | | | |

- **`base` 复现部署**：2.81674/2.7365 vs 部署 v21 学生 2.8165/2.7364（差 ≤0.0003）→ 消融框架保真、可外推到部署。
- **主因 = pow2-RMSNorm**：单改这一项即 **−0.1072 / −0.1295 bpb（硬口径）**、soft 口径 −0.1265/−0.1505（2.69304 vs 2.81957、2.58918 vs 2.73967）；acc 同步 +2.3 / +2.9 pt。部署 2.82/2.74 的差距里约 **0.13 bpb（~1/3）** 可由这一项直接拿回。
- 注意力三项（`attn_nat`/`attn_exp2`/`score_wide`）**全部变差**（+0.02~+0.07）：分数×4、EXP_STEP=2、分数位宽都不是瓶颈，现有配方已与它们匹配；改它们无益甚至有害。
- 机理：`k=(bitlen(ss)−7)>>1` 后缩放只能取 2^k 的粒度（相对误差最大 ×√2≈1.41，−29%/+41%），且每 token 要做 5 次（每层 2 次 + 末 1 次），与 per-row SH 表叠加后造成全动态范围的系统性失配；换成 `x/rms` 精确缩放即消掉这一项。

### 21.3 精确 RMSNorm 的整数配方（`tools/tessera/norm_exact.py`）

```
ss = Σ x²
e  = floor(log2(ss))                 # ss>0
u  = e - 15,  w = floor(u/2),  par = u & 1
m  = ss << (15-e) 或 ss >> (e-15)    # m ∈ [2^15, 2^16)
idx = m[14:8]  (偏移 128)  → 表下标 0..127
T  = LUT[par][idx] >> (6+w)          # ≈ 2^17·√128/√ss
y  = sat8( (x·γ·T + 2^16) >> 17 )
```

- 表：`m_c=(2·(idx+128)+1)·128`（区间中点）；`LUT0=round(√(2^53/m_c))`、`LUT1=round(√(2^52/m_c))`（对应 par=0/1 的半指数）；各 128 项。
- 位宽选择：`S=17` 使 `T≤2^17`（18-bit 有符号）；`LUT ≤ 2^23`；实测 163,840 行 ss（部署学生 5 处 norm）：min **10,176**、p0.1% 14,425、p1% 21,232、p50% 155,894、max **630,750**，`ss<128` 计数 0、`ss=0` 计数 0 → 实际 T 恒在 18-bit 内，但 RTL 仍按 21-bit 处理 `ss<128` 的左移路径（`s=6+w<0` 时左移）。
- 精度：`T` 相对误差 max **0.236%**（ss∈[128,2^21) 全扫）；标量/向量两条实现逐位一致。
- 与旧 pow2 对比（原型统计，γ=1）：精确整数 vs 精确实数 mean|Δ|=0.143、max 1；pow2 mean|Δ|=6.93、max 37（相对 RMS 12.8% → 0.25%）。

### 21.4 实现与验证（12/16 23:14–23:40）

- Python：新增 `norm_exact.py`；`ref_int.py::_norm` 换向量化 `T=t_of_ss(ss)`；`train.py::TessNet.norm` 非硬 `X·g/sqrt(mean+ε)`、硬口径走 `norm_exact_int` + STE（同 `_RS` 风格）；`check_i8_torch.py` → **10,240 logits 逐值相等**（12-token prompt prefill + 8 decode 步、argmax 8/8、权重/SH/表相等，8.5 s CPU）。
- RTL：`rtl/norm_rms.sv`（新，状态 0..10；pass1 4 拍/字；`S_T` 算 T；pass2 4 拍/字：P2A 地址 / P2B / P2C 寄存 `px=x·γ` / P2D 拆位乘法 `T[15:0]`(17b) + `T[20:16]`(6b，`>>17` 即 `>>1`) → 饱和写）；`rtl/norm_lut.svh`（`gen_norm_lut.py` 生成，256 项 case，7,952 B）；`tess_pkg.svh` 加 `f_rms_T()` 与新版 `f_norm8(x,g,T)`；删除 `rtl/norm_pow2.sv`；`sched.sv` 例化 `norm_rms u_norm`；`tess_axil.sv` DBG 槽 48 改 `{10'd0,T}`（tb_axil 113/113 通过）。
- 回归：`tb_norm` 重写为精确参考（84/84，cycles=387，含 13 个 T 边界：0→0、1→1480024、7→559862、127→131457、128→130816、129→130310、255→92772、256→92501、1000→46846、10176→14677、155894→3752、630750→1870、2097151→1025）；`tb_model` E2E PASS（8 步×512 logits 逐值相等）；`tb_sample` 金标改 `[108,95,207,68,187,93,106,207]`；**全量 sim 10/10 ALL PASS**。
- `run_all.py`（旧权重 BPE v21，重标定+重导+hex）：exit 0，**fp32 对照余弦 0.9996/0.9997**、argmax 11/12；golden 8 步 argmax `[80,179,79,193,90,121,68,187]`；板级 golden：First `[39,117,65,65,15,0,378,63,…]`、ROMEO `[2,39,39,39,39,39,2,2,…]`、zzzzzzzz `[108,95,207,68,187,93,106,207,…]`。
- **两个坑（台账）**：① 改数值语义后只跑 `gen_vectors.py` 会让 golden 与 `mem/hex`/`params.json` 的旧标定不同套 → 首轮 sim `tb_model`/`tb_sample` 假 FAIL；正确顺序 = `run_all.py` 全套（重标定→导出→hexmem→golden）再 sim。② `TesseraFP32._norm` 必须同步改实数精确 RMSNorm，否则 fp32 对照余弦 0.9778/0.9819 低于阈值 0.98 → `run_all` exit 1。
- 成本预估：每 token 5 次 norm，pass2 每字 +1 拍、S_T +1 拍 → 约 **+85 拍/token**（decode ~0.08%、prefill ~0.4%），待 v27 重训后实测（§21.6）。

'''
assert "## 21. 精度主因" not in s
s = s.rstrip() + "\n" + sec
p.write_text(s, encoding="utf-8")
print("patched docs/90: lines =", s.count("\n") + 1)
