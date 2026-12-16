# -*- coding: utf-8 -*-
"""docs/50 收尾补丁（v26 上板 + 安静固件口径）。"""
import io, os

p = "docs/50_technique.md"
s = io.open(p, encoding="utf-8").read()

def rep(old, new, tag):
    global s
    assert old in s, "MISS: " + tag
    s = s.replace(old, new, 1)

rep("**LM Head 流水已做**（v25：2 拍/切片，decode −8,191 拍/token = −6.9%，已仿真+构建、上板待重连）；剩余：attn 行并行、E7 合并。",
    "**LM Head 流水已做**（v25：2 拍/切片，decode −8,191 拍/token = −6.9%，已被 v26 取代）；**softmax 流水已做**（v26：prefill −6.6% / decode −1.3%，**已上板**：TTFT(12) 4.890 ms、TPOT 2.191–2.294 ms、48-token e2e 105–121 ms）；剩余：attn 行并行、E7 合并。", "50-8")

rep("仿真 10/10 + 构建通过（WNS +2.719），上板待板卡重连；",
    "仿真 10/10 + 构建通过（WNS +2.719）+ **上板通过**（v26 拍数 −8.0~8.1%、TTFT(12) 4.890 ms、TPOT 2.191–2.294 ms、e2e(ItWas) 109.6 ms；固件改安静模式消除 `[tok]` 打印瓶颈，`docs/90` §18.4）；", "50-9note")

rep("| 已完成（12/16 14:09–14:16；仿真 10/10 + 构建通过；上板待重连） |",
    "| 已完成并上板（12/16 14:09–14:44 + 15:17–15:35；仿真 10/10、构建 WNS +2.719、板级 −8.0~8.1%；`docs/90` §18.4） |", "50-9A")

rep("**前提纪律**：v25/v26 先上板对拍（板卡重连后）；不变量是整数语义/权重/固件/golden 不变，回退只换 bit（v24→v26 仅 bit 不同）。",
    "**前提纪律**：不变量是整数语义/权重/golden 不变（v26 回退只换 bit）；测 E1/E2 必须用安静固件（`TESS_TOK_LOG 0`，ELF `ACC60341…AB17`），否则 TPOT/e2e 被 `[tok]` 打印封顶（`docs/90` §18.4）。", "50-recon")

tmp = p + ".tmp"
io.open(tmp, "w", encoding="utf-8", newline="\n").write(s)
os.replace(tmp, p)
print("docs/50 ok")
