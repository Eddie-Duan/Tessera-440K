# -*- coding: utf-8 -*-
"""把 §27 定点税归因实验 追加进 docs/90_experiment_report.md 并在台账插行 89。幂等。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "90_experiment_report.md"
SEC = ROOT / "results" / "exp" / "_sec27_attrib.md"
s = DOC.read_text(encoding="utf-8")

if "## 27. 定点税归因实验" not in s:
    s = s.rstrip() + "\n" + SEC.read_text(encoding="utf-8").rstrip() + "\n"
    print("[sec] appended §27")

if "| 89 |" not in s:
    row89 = ("| 89 | 定点税归因：口径/清单/队列（12/18 08:00–11:10） | 读 `train.py` soft 口径、"
             "`quantize.calibrate`、`_ablate_struct.py`、docs/90 §19–§21；`_ablate_struct.py` 加 "
             "`calib_closure`/`calib_long_closure`/`sat_ste` 变体；`_recal_long_v27.py` | 后验重标定**崩**"
             "（val8 4.1189/20.04%、full 4.1154/20.13% → long-train128 4.8418/7.30%、long-val128 4.7126/8.90%）；"
             "L3F128 ≈ control（2.49927/2.33611 vs 2.49694/2.33951）；L3F160 val best 3.3365 ≈ control 3.3351 | "
             "进行中：`calib_closure`/`calib_long_closure` 15k 训练中（10:44 起，~11:20 完）；`sat_ste` 排队"
             "（3 个 zombie 吃 ~11 GB → 只能 2 训练进程） | `results/exp/recal_long.log`、`abl_calib_*.log`、"
             "`probe_shapes.json`、`docs/90` §27 |")
    lines = s.split("\n")
    idx = None
    for i, ln in enumerate(lines):
        if ln.startswith("| 88 |"):
            idx = i
            break
    if idx is None:
        raise SystemExit("[err] row 88 not found")
    lines.insert(idx + 1, row89)
    s = "\n".join(lines)
    print("[ledger] row 89 inserted")

DOC.write_text(s, encoding="utf-8")
print("[ok] lines:", s.count("\n") + 1)
