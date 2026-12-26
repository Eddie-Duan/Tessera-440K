# -*- coding: utf-8 -*-
"""12/26：v34 上板验收结果回填（README §0 + docs/90 §34.7/ledger 103/未执行行）。"""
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


NEW_ROW = ("| **v34 上板（12/26 19:10–19:14）** | ✅ **5/5 贪心 48/48（无 RETRY）**、T1 两次逐位一致、T1/T2 = tb RUN1/RUN3；"
           "E1/E2（COM11，20 次全确定）：TTFT **1.037–8.095 ms**、TPOT **1.094–1.169 ms/tok**、e2e ItWas **55.596 ms / 863.3 tok/s**、"
           "NP32 **63.059 ms / 761.1 tok/s**；板级 `[5] cycles` ItWas(NP=12) **3,032,423**（tessera 2,910,281 / FirstNL 2,922,635 / "
           "ROMEO 3,360,793 / zzz 3,178,819）；`hw_measure.csv` 共 **233** 行（v34 +21）；详 `docs/20` §23 / `docs/30` §24 / `docs/90` §34.7 |")

NEW_347 = """### 34.7 上板验收（12/26 19:10–19:14）：✅ 通过
- 12/22 21:30–22:52 轮询 COM11 缺席（板未接）；12/26 19:10 板卡上电（COM11/COM14 出现）。
- 首跑 `run_v34_board.ps1` 在 [2/5] 失败：`_v34_board_all.tcl` 仍引用 `prj/tessera_ps/tessera_ps_v34.bit`（v34 构建走了隔离工程 `prj/tessera_ps_v34`）→ 改指 `results/bit_v34/tessera_ps_v34.bit`（并同步 `_mk_v34_scripts.py` 生成逻辑）；重跑全绿。
- `run_v34_board.ps1` 5 步：`_program_v34.tcl`（HALTED EARLY/PS7 INIT OK/BIT OK/ELF OK/RUN）→ `_v34_board_all.tcl`（5 greedy 48/48 + T1/T2，**无 RETRY**）→ `_v34_verify_board.py`（5/5 贪心 48/48、T1 deterministic、T1/T2 == tb RUN1/RUN3、T1/T2 differs greedy、tokens 0..511）→ 重烧 → `run_e1e2_v34.ps1`（20 次全确定）→ `_merge_hw_measure_v34.py`（`hw_measure.csv` 233 行，v34 +21）。
- 板级数字：`[5] cycles` ItWas(NP=12) **3,032,423**（tessera 2,910,281 / FirstNL 2,922,635 / ROMEO 3,360,793 / zzz 3,178,819）≈ v33（q15 不改拍数）；E1/E2 **TTFT 1.037–8.095 ms**（NP 1→32）、**TPOT 1.094–1.169 ms/tok**、**e2e ItWas 55.596 ms / 863.3 tok/s**、**NP32 63.059 ms / 761.1 tok/s**（与 v33 逐项一致）。
- 产物：`results/hw_v34_all.log`、`results/exp/hw_v34_verify.log`、`results/hw_measure_v34.{csv,log}`、`results/exp/_run_v34_board_console.log`、`results/exp/_v34_tb_runs.json`；`docs/90` ledger 103 同步。

"""

# ============================================================ README
t = load("README.md")
t = rep(t, "## 0. 当前状态（2026-12-22，", "## 0. 当前状态（2026-12-26，", 1, "readme_date")
t = rep(t, "**上板待板卡接入**（12/22 21:30 起 COM11 缺席））",
        "**上板已验**（12/26 19:10–19:14：5/5 贪心 48/48 无 RETRY、E1/E2 20 次确定））", 1, "readme_head")
lines = t.split("\n")
idx = [i for i, s in enumerate(lines) if s.startswith("| **v34 上板（待板卡接入）** |")]
assert len(idx) == 1, ("readme row", len(idx))
lines[idx[0]] = NEW_ROW
t = "\n".join(lines)
save("README.md", t)
print("README OK", len(t.split("\n")), "lines")

# ============================================================ docs/90
t = load("docs/90_experiment_report.md")
t = rep(t, "；构建/仿真完，上板待板卡接入）", "；构建/仿真完，**12/26 上板验收通过**）", 1, "h34")
lines = t.split("\n")
i0 = [i for i, s in enumerate(lines) if s.startswith("### 34.7 上板")]
assert len(i0) == 1
i1 = [i for i, s in enumerate(lines) if s.startswith("## 35.")]
assert len(i1) == 1 and i1[0] > i0[0]
head = lines[:i0[0]]
tail = lines[i1[0]:]
t = "\n".join(head + NEW_347.rstrip("\n").split("\n") + [""] + tail)
t = rep(t, "；**上板待板卡**）", "；**上板已验 12/26**）", 1, "l103a")
t = rep(t, "；**上板待板卡（COM11 缺席）** | `docs/90` §34 | 12/22 22:58 |",
        "；**上板已验（12/26 19:10–19:14：5/5 贪心 48/48 无 RETRY、E1/E2 20 次确定）** | `docs/90` §34.7 | 12/26 19:15 |", 1, "l103b")
t = rep(t, "**v34 上板待板卡接入；v35 部署候选待授权**",
        "**v34 上板已验证（12/26 19:10：5/5 48/48 + E1/E2）；v35 部署候选待授权**", 1, "unexec")
save("docs/90_experiment_report.md", t)
print("docs/90 OK", len(t.split("\n")), "lines")
print("PATCH_OK" + (" (DRY)" if DRY else ""))
