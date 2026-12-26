# -*- coding: utf-8 -*-
"""docs/20 §23/§24 与 docs/30 §24/§25 的 v34/v35 上板状态回填（12/26 19:10 v34、20:00 v35 均已验）。"""
import io, os, glob

REPO = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"
def rd(p): return io.open(os.path.join(REPO, p), encoding="utf-8").read()
def wr(p, s): io.open(os.path.join(REPO, p), "w", encoding="utf-8", newline="\n").write(s)

# ---- docs/20_verify.md ----
p = "docs/20_verify.md"; t = rd(p)
old = "## 23. v34（q15 重量化 + 128-token 自然窗标定）仿真 + 构建（12/22 15:00–21:28；上板待板卡接入）"
new = "## 23. v34（q15 重量化 + 128-token 自然窗标定）仿真 + 构建（12/22 15:00–21:28；**上板已验 12/26 19:10–19:13**）"
assert t.count(old) == 1; t = t.replace(old, new)
old = "- 上板：⏳ 待板卡接入（12/22 21:30 起 COM11 缺席；`run_v34_board.ps1` 就绪）。"
new = ("- 上板（**已验 12/26 19:10–19:13**）：`run_v34_board.ps1` exit 0 → **5/5 贪心 48/48**（无 RETRY）、sample T1 first8 `[75,98,248,121,73,109,71,94]`、T2 `[144,76,215,94,169,72,176,85]`、T1==tb RUN1、T2==tb RUN3、T1/T2≠贪心、tokens 0..511；"
      "E1/E2 20 次全确定：TTFT 1.037–8.095 ms、TPOT 1.094–1.169 ms/tok、e2e NP1 52.474 ms（914.7 tok/s）/ ItWas 55.596 ms（863.3）/ NP32 63.059 ms（761.1）；`hw_measure.csv` +21 → 233 行；证据 `results/hw_v34_all.log`、`results/exp/hw_v34_verify.log`、`results/hw_measure_v34.csv`。")
assert t.count(old) == 1; t = t.replace(old, new)
old = "## 24. v35（v34 权重 + EMA 0.997 影子权重）仿真 + 构建（12/26 19:27–19:54；上板待板卡接入）"
new = "## 24. v35（v34 权重 + EMA 0.997 影子权重）仿真 + 构建（12/26 19:27–19:54；**上板已验 12/26 20:00–20:02**）"
assert t.count(old) == 1; t = t.replace(old, new)
old = "- 上板：⏳ 待板卡接入（19:40/19:55 COM11 缺席；`run_v35_board.ps1` 就绪）。"
new = ("- 上板（**已验 12/26 20:00–20:02**）：`run_v35_board.ps1` exit 0 → **5/5 贪心 48/48**（无 RETRY）、sample T1 first8 `[150,94,149,66,135,80,137,121]` 确定、T2 `[157,69,389,78,129,90,143,111]`、T1==tb RUN1、T2==tb RUN3、T1/T2≠贪心、tokens 0..511；"
      "E1/E2 20 次全确定且与 v34 逐项一致（TTFT 1.037–8.095 ms、TPOT 1.094–1.169 ms/tok、e2e NP1 52.474 ms（914.7 tok/s）/ ItWas 55.596 ms（863.3）/ NP32 63.059 ms（761.1））；`hw_measure.csv` +21 → 254 行；证据 `results/hw_v35_all.log`、`results/exp/hw_v35_verify.log`、`results/hw_measure_v35.csv`。")
assert t.count(old) == 1; t = t.replace(old, new)
wr(p, t)

# ---- docs/30_build.md ----
p = "docs/30_build.md"; t = rd(p)
old = "## 24. v34（q15 重量化 + 长标定）构建与上板（12/22 15:00–21:28；上板待板卡）"
new = "## 24. v34（q15 重量化 + 长标定）构建与上板（12/22 15:00–21:28；**上板已验 12/26 19:10–19:13**）"
assert t.count(old) == 1; t = t.replace(old, new)
lines = t.split("\n")
i = next(k for k, l in enumerate(lines) if l.startswith("## 24. v34（q15"))
j = next(k for k in range(i, len(lines)) if lines[k].startswith("- 上板（待板卡）"))
lines[j] = ("- 上板（**已验 12/26 19:10–19:13**；先修 `_v34_board_all.tcl` 的 bit 路径：v34 用隔离工程 `tessera_ps_v34`，须指 `results/bit_v34/tessera_ps_v34.bit` 并同步 `_mk_v34_scripts.py`）："
            "`_program_v34.tcl`（source `results\\exp\\ps7_init_v34.tcl`）→ `_v34_board_all.tcl` → `_v34_verify_board.py` → 重烧 → `run_e1e2_v34.ps1 -Port COM11` → `_merge_hw_measure_v34.py`；"
            "**5/5 贪心 48/48**、T1/T2 与 tb 一致、E1/E2 与 v33 逐项一致（TTFT 1.037–8.095 ms、TPOT 1.094–1.169 ms/tok）；`hw_measure.csv` +21 → 233 行；结果见 docs/20 §23 与 docs/90 §34.7。")
t = "\n".join(lines)

old = "## 25. v35（v34 权重 + EMA 0.997 影子权重）构建与上板（12/26 19:27–19:54；上板待板卡）"
new = "## 25. v35（v34 权重 + EMA 0.997 影子权重）构建与上板（12/26 19:27–19:54；**上板已验 12/26 20:00–20:02**）"
assert t.count(old) == 1; t = t.replace(old, new)
lines = t.split("\n")
i = next(k for k, l in enumerate(lines) if l.startswith("## 25. v35（v34 权重"))
j = next(k for k in range(i, len(lines)) if lines[k].startswith("- 上板（待板卡）"))
lines[j] = ("- 上板（**已验 12/26 20:00–20:02**）：`run_v35_board.ps1`（`_program_v35.tcl` source `results\\exp\\ps7_init_v35.tcl` → `_v35_board_all.tcl` → `_v35_verify_board.py` → 重烧 → `run_e1e2_v35.ps1` → `_merge_hw_measure_v35.py`）；"
            "**5/5 贪心 48/48**、T1/T2 与 tb 一致、E1/E2 与 v34 逐项一致；`hw_measure.csv` +21 → 254 行；结果见 docs/20 §24 与 docs/90 §36.5。")
t = "\n".join(lines)
wr(p, t)

# 残留检查（只关心 v34/v35 段落）
for f in glob.glob(os.path.join(REPO, "docs", "*.md")) + [os.path.join(REPO, "README.md")]:
    s = rd(os.path.relpath(f, REPO))
    hits = [(k + 1, l[:100]) for k, l in enumerate(s.split("\n")) if ("待板卡接入" in l or "待板卡重连" in l or "待板" in l and ("v34" in l or "v35" in l or "待板卡" in l))]
    # 仅打印 v34/v35 相关
    v = [h for h in hits if "v34" in h[1] or "v35" in h[1]]
    if v:
        print(os.path.basename(f), "残留 v34/v35 待板:", v[:4])
print("PATCH2_OK")
