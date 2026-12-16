# -*- coding: utf-8 -*-
from pathlib import Path
p = Path("docs/90_experiment_report.md"); s = p.read_text(encoding="utf-8")
old_row = "| `sat_off` | 见 21.4 | | | | | | |"
new_row = "| `sat_off` | 3.19718 | 2.85398 | 3.12370 | 2.79317 | +0.3804 | +0.3872 | 4.41% / 5.38% |"
assert old_row in s; s = s.replace(old_row, new_row, 1)
old_b = "- 注意力三项（`attn_nat`/`attn_exp2`/`score_wide`）**全部变差**（+0.02~+0.07）：分数×4、EXP_STEP=2、分数位宽都不是瓶颈，现有配方已与它们匹配；改它们无益甚至有害。"
new_b = (old_b + "\n- **`sat_off` 最差**（硬 +0.3804/+0.3872、soft +0.0344/+0.0535）：`sat8` 钳位是必要项——去掉后硬口径直接崩（3.20/3.12，acc 4.4%/5.4%），soft 也明显变差；不能为了「更精确」去关饱和。")
assert old_b in s; s = s.replace(old_b, new_b, 1)
old_l = "`sat_off` 连崩 2 次（RAM 争抢 `fatal : Memory allocation failure`）后单跑重试"
new_l = "`sat_off` 连崩 2 次（RAM 争抢 `fatal : Memory allocation failure`）后单跑完成：硬 3.197/3.124、soft 2.854/2.793（**去掉 sat8 最差**）"
assert old_l in s; s = s.replace(old_l, new_l, 1)
p.write_text(s, encoding="utf-8"); print("ok")
