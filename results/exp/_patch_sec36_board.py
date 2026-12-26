# -*- coding: utf-8 -*-
"""v35 上板验收回填（12/26 20:00–20:02）：README + docs/90 §36.5/§36.6/ledger 106。
证据：results/hw_v35_all.log、results/exp/hw_v35_verify.log、results/hw_measure_v35.csv/log、results/hw_measure.csv（254 行）。
"""
import io, sys, os

REPO = r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K"

def rd(p):
    return io.open(os.path.join(REPO, p), encoding="utf-8").read()
def wr(p, s):
    io.open(os.path.join(REPO, p), "w", encoding="utf-8", newline="\n").write(s)

# ---------------- README ----------------
p = "README.md"
t = rd(p)
old12 = "仿真 10/10 ALL PASS；**v35 上板待板卡接入**（12/26 19:40 起 COM11 缺席））"
new12 = "仿真 10/10 ALL PASS；**v35 上板已验**（12/26 20:00–20:02：5/5 贪心 48/48、T1/T2 与 tb 一致、E1/E2 与 v34 一致））"
assert t.count(old12) == 1, ("R12", t.count(old12))
t = t.replace(old12, new12)

lines = t.split("\n")
idx = [i for i, l in enumerate(lines) if l.startswith("| **v35 上板（待板卡接入）**")]
assert len(idx) == 1, idx
lines[idx[0]] = ("| **v35 上板（已验，12/26 20:00–20:02）** | **5/5 贪心 48/48**（FirstNL/ROMEO/zzzzzzzz/ItWas/tessera，无 RETRY；`hw_v35_all.log`/`hw_v35_verify.log`）；"
                 "sample T1 确定 first8 `[150,94,149,66,135,80,137,121]`、T2 `[157,69,389,78,129,90,143,111]`；T1==tb RUN1、T2==tb RUN3、T1/T2≠贪心、tokens 0..511；"
                 "E1/E2 20 次全确定（`hw_measure_v35.csv`）：TTFT **1.037 / 1.037 / 1.14 / 1.246 / 1.577 / 1.985 / 2.907 / 2.673 / 5.122 / 8.095 ms**（NP 1/1/2/3/6/8/12/11/21/32）、"
                 "TPOT **1.094–1.169 ms/tok**、e2e NP1 **52.474 ms（914.7 tok/s）** / ItWas **55.596 ms（863.3）** / NP32 **63.059 ms（761.1）**，与 v34 逐项一致；"
                 "`hw_measure.csv` +21 → **254 行**；注：tcl 的 CYCLES 读数（`0x14` lo16/`0x18` hi16 分两次读）有拆读伪影（同 prompt 两次不同），以固件 `[5] done cycles` 为准（2,862,145–3,439,487，与 v34 逐项一致） |")
wr(p, "\n".join(lines))

# ---------------- docs/90 ----------------
p = "docs/90_experiment_report.md"
t = rd(p)

old_h = "## 36. v35：v34 权重 + EMA 0.997 影子权重部署（12/26 19:27–19:54；构建/仿真完，上板待板卡接入）"
new_h = "## 36. v35：v34 权重 + EMA 0.997 影子权重部署（12/26 19:27–19:54 重导/sim/构建；20:00 上板已验）"
assert t.count(old_h) == 1, ("H36", t.count(old_h))
t = t.replace(old_h, new_h)

old_led = "（12/26 19:27–19:54；重导 + sim + 构建）"
new_led = "（12/26 19:27–19:54 重导/sim/构建；**20:00 上板已验**）"
assert t.count(old_led) == 1, ("LED106", t.count(old_led))
t = t.replace(old_led, new_led)

old5 = """### 36.5 上板验收：⏳ 待板卡
- 12/26 19:14 v34 上板验收完成后板卡断电（19:40 / 19:55 两次检查 COM11 缺席、`GetPortNames()` 空）；`run_v35_board.ps1`（5 步：烧写 → 5 greedy 48/48 + T1/T2 → 校验 → 重烧 + E1/E2 → 合并 hw_measure）已就绪，板回电即跑。
- 待回填：5/5 贪心 48/48、T1/T2 对拍、`hw_measure.csv` v35 行、板级 cycles。"""
new5 = """### 36.5 上板验收：已验（12/26 20:00–20:02，v35 权重）
- 20:00:07 COM11/COM14 回电 → `run_v35_board.ps1`（job pwsh-3bec05d7c9ed4b87）20:00:34–20:01:54 **exit 0**：烧写（`_prog_v35.log`）→ `_v35_board_all.tcl`（`hw_v35_all.log`，无 RETRY）→ `_v35_verify_board.py`（`hw_v35_verify.log`）→ 重烧 + E1/E2（`hw_measure_v35.csv/log`）→ `_merge_hw_measure_v35.py`（`hw_measure.csv` +21 → 254 行）。
- 对拍：**5/5 贪心 48/48**（FirstNL/ROMEO/zzzzzzzz/ItWas/tessera）；sample T1 确定 first8 `[150,94,149,66,135,80,137,121]`、T2 `[157,69,389,78,129,90,143,111]`；T1==tb RUN1、T2==tb RUN3、T1/T2≠贪心、tokens 0..511。
- E1/E2（20 次全确定，与 v34 逐项一致）：TTFT 1.037 / 1.037 / 1.14 / 1.246 / 1.577 / 1.985 / 2.907 / 2.673 / 5.122 / 8.095 ms（NP 1/1/2/3/6/8/12/11/21/32）、TPOT 1.094–1.169 ms/tok；e2e NP1 52.474 ms（914.7 tok/s）、ItWas 55.596 ms（863.3）、NP32 63.059 ms（761.1）；固件 `[5] done cycles` 2,862,145（NP1）… 3,439,487（NP32），与 v34 逐项一致。
- 注：`hw_v35_all.log` 的 tcl `CYCLES` 读数（`0x14` lo16 / `0x18` hi16 分两次 mrd）出现拆读伪影：FirstNL 6,990,691、ItWas 3,631,235、zzz 3,803,190、sample1 两次 3,018,655 vs 4,446,489（逐位同 token 也读出不同值），而 TOKENS 全对、golden 全对；以固件 `[5] done cycles` 为准（与 v34 一致）。待后续把 0x14/0x18 改一次 32-bit 读或加锁存（不动 RTL 也可在 tcl 里加 double-read 校验）。"""
assert t.count(old5) == 1, ("S365", t.count(old5))
t = t.replace(old5, new5)

old6 = "拍数/时序/资源同 v34；上板待板卡。"
new6 = "拍数/时序/资源同 v34；**上板已验 12/26 20:00**（5/5 贪心 48/48、T1/T2 与 tb 一致、E1/E2 与 v34 一致）。"
assert t.count(old6) == 1, ("S366", t.count(old6))
t = t.replace(old6, new6)
wr(p, t)

# 报告剩余"待板|待卡"
for f in ["README.md", "docs/90_experiment_report.md", "docs/20_verify.md", "docs/30_build.md", "docs/50_technique.md", "docs/66_int8_quantization.md", "docs/70_architecture.md"]:
    s = rd(f)
    hits = [(i + 1, l[:90]) for i, l in enumerate(s.split("\n")) if ("待板" in l or "待卡" in l)]
    if hits:
        print(f"[{f}] 残留 待板/待卡:", hits[:6])
print("PATCH_OK")
