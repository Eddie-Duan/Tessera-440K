# -*- coding: utf-8 -*-
"""回填 12/23：v35ema（EMA 0.997 30k）结果 → docs/90 §35.4/§35.5 + ledger 105 + README 候选行。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRY = "--dry" in sys.argv


def load(p):
    return (ROOT / p).read_text(encoding="utf-8")


def save(p, t):
    if not DRY:
        (ROOT / p).write_text(t, encoding="utf-8")


def rep(t, old, new, cnt=1, label=""):
    n = t.count(old)
    if n != cnt:
        raise AssertionError(f"rep[{label}]: expect {cnt} got {n}: {old[:70]!r}")
    return t.replace(old, new)


# ============================================================ docs/90
t = load("docs/90_experiment_report.md")

OLD_354 = """### 35.4 v35ema：q15clong + EMA 0.997 30k（12/22 22:44 起，进行中）
- 命令：`_run_abc_train.py --mode q15clong --tag v35ema --ema 0.997 --steps 30000`（`TESS_LAYERS=4 TESS_FFN=104 TESS_Q15=1 TESS_CALIB_LONG=1`；`--tag/--ema/--swa-last/--save-last` 为 12/22 夜新增）；ckpt `tools/tessera/bpe/trained_bpe_i8_v35ema.npz` + 影子 `trained_bpe_i8_v35ema_997.npz`；日志 `results/exp/abc_train_v35ema.log`。
- 22:56 步 4,000 @5.8 it/s；**结果待补**（见 35.5 / ledger 105）。
"""
NEW_354 = """### 35.4 v35ema：q15clong + EMA 0.997 30k（12/22 22:44 – 12/23 08:38）
- 命令：`_run_abc_train.py --mode q15clong --tag v35ema --ema 0.997 --steps 30000`（`TESS_LAYERS=4 TESS_FFN=104 TESS_Q15=1 TESS_CALIB_LONG=1`；`--tag/--ema/--swa-last/--save-last` 为 12/22 夜新增）；ckpt `tools/tessera/bpe/trained_bpe_i8_v35ema.npz`（best-val）+ EMA 影子 `trained_bpe_i8_v35ema_997.npz`；日志 `results/exp/abc_train_v35ema.log`、`abc_train_v35ema.json`。
- 训练 wall 35,582 s（含 12/22 23:2x–12/23 07:5x 机器睡眠 ~8 h；实际 ~6–7 it/s 共约 90 min）；best val 3.7493/24.00%（= q15clong，EMA 不改训练轨迹）；EMA 影子在训练结束时落盘（`train_distill.py`：恢复 best 权重前写 `{stem}_997.npz`）。
- **官方评测（`eval_bpe_i8`，EMA 影子）**：`eval_abc_v35ema.json`：old **2.58117** [2.5623,2.5991]、acc **20.459%** [20.03,20.91]；new **2.45150** [2.4459,2.4572]、acc **23.728%** [23.58,23.87]；σ_own 36656.8/36601.2。
- **配对窗口 bootstrap（`_paired_ema.py`、`ema_paired.json`；vs v34 = q15clong，同窗口）**：old Δbpb **−0.00866 [−0.01041,−0.00694]**（显著）、Δacc −0.086 pp [−0.350,+0.180]（不显著）；new Δbpb **−0.01444 [−0.01504,−0.01386]**（显著）、Δacc **+0.202 pp [+0.126,+0.279]**（显著）；`main` 对照 Δ=0（与 v34 逐位相同，验证管线）。
- 幅度约为 15k 消融中 EMA 收益（old −0.023 / new −0.024，§35.1）的 40–60%：30k 后 EMA 增益减半但仍为真（配对 CI 窄、不跨 0）。
- 结论：EMA 0.997 在 **30k q15clong** 上仍显著为正（old −0.0087、new −0.0144 bpb、new acc +0.20 pp）→ **v35 部署候选**（= 换权重 `trained.npz`/`trained_distill.npz` → `trained_bpe_i8_v35ema_997.npz`，重导 mem/golden/tb golden + sim + 构建）；**待授权 + 板卡接入**（板卡自 12/22 21:30 起未接；v34 上板也待验）。
"""
t = rep(t, OLD_354, NEW_354, 1, "sec354")
t = rep(t, "### 35.5 事故记录（12/22 晚，GPU/commit 资源）", "### 35.6 事故记录（12/22 晚，GPU/commit 资源）", 1, "sec356")

# ledger row 105：插在未执行行前
lines = t.split("\n")
idx = [i for i, s in enumerate(lines) if s.startswith("| — | **未执行/未做** |")]
assert len(idx) == 1
row = ("| 105 | v35ema：q15clong + EMA 0.997 30k（12/22 22:44–12/23 08:38；评测 + 配对 CI） | "
       "`abc_train_v35ema.log/.json`、`eval_abc_v35ema.json/.log`、`ema_paired.json/.log`、`_paired_ema.py`、"
       "`bpe/trained_bpe_i8_v35ema{,_997}.npz` | EMA 影子 old 2.58117 [2.5623,2.5991] acc 20.459%、new 2.45150 [2.4459,2.4572] acc 23.728%；"
       "配对 vs v34：Δold −0.00866 [−0.01041,−0.00694]、Δnew −0.01444 [−0.01504,−0.01386]、new acc +0.202 pp [+0.126,+0.279]（均显著）；"
       "main=v34 逐位同（Δ=0）；EMA 0.997 30k 仍显著正（约 15k 收益一半）→ v35 部署候选，待授权+板卡 | `docs/90` §35.4/§35.5 | 12/23 09:00 |")
lines[idx[0]:idx[0]] = [row]
t = "\n".join(lines)
t = rep(t, "v35ema（EMA 0.997 30k）运行中；v34 上板待板卡接入** |",
        "v35ema 已出结果（正：−0.0087/−0.0144 bpb，§35.4）；**v34 上板待板卡接入；v35 部署候选待授权** |", 1, "unexec")
save("docs/90_experiment_report.md", t)
print("docs/90 OK", len(t.split("\n")), "lines")

# ============================================================ README：候选行
t = load("README.md")
CAND = ("| **v35ema 候选（12/22 22:44–12/23 08:38，EMA 0.997 + q15clong 30k；未部署）** | "
        "训练：q15clong 30k 配方 + EMA decay 0.997（影子权重 `trained_bpe_i8_v35ema_997.npz`；best-val ckpt 与 v34 逐位相同，EMA 不改轨迹；wall 35,582 s 含夜间机器睡眠 ~8 h）。"
        "**官方评测（EMA 影子）**：old **2.58117** [2.5623,2.5991] / acc 20.459%、new **2.45150** [2.4459,2.4572] / acc 23.728%；"
        "**配对窗口 CI（vs v34）**：Δold **−0.00866** [−0.01041,−0.00694]（显著）、Δnew **−0.01444** [−0.01504,−0.01386]（显著）、"
        "Δacc old −0.086 pp（不显著）/ new **+0.202 pp** [+0.126,+0.279]（显著）；约为 15k 消融中 EMA 收益（−0.023/−0.024）的 40–60%。"
        "**未部署**（待授权 + 板卡；部署 = 换 `trained.npz`/`trained_distill.npz` 为 `_997` 权重 + 重导 mem/golden + 构建 v35）；`docs/90` §35.4 |")
i = t.find("| **v33（12/21 21:26–21:58，P3 提频：请求 55 → 实际 54.545456 MHz，生产）** |")
assert i > 0
t = t[:i] + CAND + "\n" + t[i:]
save("README.md", t)
print("README OK", len(t.split("\n")), "lines")
print("PATCH_OK" + (" (DRY)" if DRY else ""))
