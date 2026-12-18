# -*- coding: utf-8 -*-
"""v30 收尾：工具链默认形状切到生产 L4F104 + docs §29.12 / 台账行 97 / README / docs/66 / tools 日志附注。"""
import pathlib

ROOT = pathlib.Path(r"C:\Users\DUANboyang\Desktop\HNLPU\Tessera-440K")


def sub(path, pairs):
    p = ROOT / path
    s = p.read_text(encoding="utf-8")
    for old, new in pairs:
        n = s.count(old)
        if n != 1:
            print(f"  WARN {path}: count={n} for {old[:50]!r}")
            continue
        s = s.replace(old, new, 1)
    p.write_text(s, encoding="utf-8", newline="\n")
    print(f"  patched {path} ({len(s)} chars)")


# ---------- README ----------
sub("README.md", [
    (
        "# 1) 重新生成权重/表/golden/hex（可选，产物已在仓库里；v30 = L4F104 默认）\n"
        "$env:TESS_LAYERS=4; $env:TESS_FFN=104; $env:TESS_WEIGHTS=\"tools\\tessera\\bpe\\trained_bpe_i8_l4f104.npz\"\n"
        "python tools\\tessera\\run_all.py",
        "# 1) 重新生成权重/表/golden/hex（可选，产物已在仓库里；**默认形状 = v30 L4F104**，权重 = tools\\tessera\\trained.npz）\n"
        "python tools\\tessera\\run_all.py\n"
        "#    L2F320 回归（可选）：cmd /c \"git show 4c9b4b5:tools/tessera/trained.npz > tools\\tessera\\trained_v27.npz\" 取回 v27 权重，\n"
        "#    再 $env:TESS_LAYERS=2; $env:TESS_FFN=320; $env:TESS_WEIGHTS=\"tools\\tessera\\trained_v27.npz\"",
    ),
    (
        "trained.npz（生产 int8-BPE 权重）",
        "trained.npz（生产 int8-BPE 权重 = v30 L4F104 ckpt，sha256 `7A322713…`；L2F320 回归权重见 §5 步骤 1）",
    ),
])

# ---------- docs/90 §29.3 口径 + §29.12 + 台账行 97 ----------
p90 = ROOT / "docs" / "90_experiment_report.md"
s = p90.read_text(encoding="utf-8")
old = "`TESS_FFN`（默认 2/320；只允许 `(4,104)` 与 `(2,320)`"
# 先按实际文本定位（避免猜错）
for cand in [
    "`TESS_FFN`（默认 2/320；只允许 `(2,320)` 与 `(4,104)`，其他 `ValueError`）",
    "TESS_FFN`（默认 2/320；只允许",
]:
    if cand in s:
        print("  found anchor:", cand[:40])
        break
else:
    # 打印该行上下文供人工核对
    for i, ln in enumerate(s.splitlines(), 1):
        if "默认 2/320" in ln:
            print("  ctx", i, ln[:160])
if "默认 2/320" in s:
    s = s.replace("（默认 2/320；只允许", "（**默认 4/104**（v30 生产；收尾时由 2/320 切换，§29.12）；只允许", 1)
    print("  patched default note")

sec = (
    "\n### 29.12 收尾：生产默认形状切换（12/18 23:58–12/19 00:05）\n"
    "- **动机**：部署收尾盘点发现 `ref_int` 默认仍是 `(2,320)`、`trained.npz/trained_distill.npz` 仍是 v27 L2F320 权重 → 裸跑 "
    "`python tools\\tessera\\run_all.py` 会把 `mem/` 与 `rtl/params.svh` 静默改回 L2F320（与生产 v30 不一致）。\n"
    "- **改动**：`tools/tessera/ref_int.py` 默认 `TESS_LAYERS=4` / `TESS_FFN=104`（`_resolve_shape` 两行 + 注释）；"
    "`tools/tessera/trained.npz` 与 `trained_distill.npz` 换为 `bpe/trained_bpe_i8_l4f104.npz`（sha256 `7A322713438C92D2…`，1,569,580 B）；"
    "L2F320 回归改用 env `TESS_LAYERS=2 TESS_FFN=320 TESS_WEIGHTS=<v27 ckpt>`（v27 ckpt 可用 `git show 4c9b4b5:tools/tessera/trained.npz` 取回）。\n"
    "- **验证（实测）**：\n"
    "  - 裸跑 `python -X utf8 tools\\tessera\\run_all.py`（无 env）→ **exit 0，11/11 PASS，8.42 s**（`results/exp/_p1_tools_runall_default_l4.log`）；"
    "产物与部署时逐字节一致：`mem/w.mem` `80DD6518…`、`mem/gamma.mem` `7A8C8003…`、`mem/params.json` `933B392E…`、"
    "`results/vectors/golden.json` `C996D12D…`、`golden_board_prompts.json` `F42EDD15…`、`mem/mul_L0_wq.mem` `800311AD…`；"
    "`rtl/params.svh` `3C44E383…`（与部署时的 `020FD5C5…` 只差注释里的权重来源路径 `trained.npz` vs `…/trained_bpe_i8_l4f104.npz`，"
    "SH/偏移数值相同；长度 10,536 vs 10,550 B）。\n"
    "  - L2F320 回归路径：`TESS_LAYERS=2 TESS_FFN=320 TESS_WEIGHTS=tools\\tessera\\bpe\\trained_bpe_i8_v27.npz python tools\\tessera\\run_all.py` "
    "→ **exit 0，全部通过**（`_p1_tools_runall_l2_after_default.log`）；`mem/w.mem` `36483128…`、`mem/gamma.mem` `91C2D101…`、"
    "`golden.json` `2F1A0C2D…`（= v27 基线，与 `_p1_tools_log.md` 的 sha 前缀一致）。\n"
    "  - 再用默认重跑恢复：各 sha 回到 L4F104 值（`_p1_tools_runall_default_l4_rerun.log`）。\n"
    "- **文档口径**：README §5 步骤 1 改为裸跑（L2F320 回归给出命令）；§4 `trained.npz` 注明 = v30 L4F104 ckpt；"
    "`docs/66` §17 注明默认 4/104；`_p1_tools_log.md` 末尾加附注说明其“(2,320) 默认回归”是切换前记录。\n"
)
if "### 29.12" not in s:
    s = s.rstrip("\n") + "\n" + sec
    print("  appended §29.12")

row97 = (
    "| 97 | v30 收尾：工具链默认形状切到生产 L4F104（12/18 23:58–12/19 00:05） | `_patch_sec29_default.py`、"
    "`_p1_tools_runall_default_l4.log`、`_p1_tools_runall_l2_after_default.log`、`_p1_tools_runall_default_l4_rerun.log` | "
    "`ref_int` 默认 4/104；`trained.npz`/`trained_distill.npz` = L4F104 ckpt（7A322713…）；裸 `run_all.py` exit 0 11/11、产物与部署逐字节同"
    "（w.mem 80DD6518…、golden C996D12D…；params.svh 3C44E383… 仅注释来源行差异）；L2F320 回归（env + trained_bpe_i8_v27.npz）exit 0"
    "（w.mem 36483128…）→ 恢复默认回 L4F104；docs §29.12 + README/66 口径 |\n"
)
marker = "| — | **未执行/未做** |"
if marker in s and "| 97 |" not in s:
    s = s.replace(marker, row97 + marker, 1)
    print("  inserted ledger row 97")
p90.write_text(s, encoding="utf-8", newline="\n")
print("  docs/90 lines:", len(s.splitlines()))

# ---------- docs/66 ----------
sub("docs/66_int8.md", [(
    "（只允许 (2,320)/(4,104)）。",
    "（只允许 (2,320)/(4,104)；**默认 4/104**（v30 生产），L2F320 回归用 env `TESS_LAYERS=2 TESS_FFN=320` + v27 权重）。",
)])

# ---------- tools 日志附注 ----------
pt = ROOT / "results" / "exp" / "_p1_tools_log.md"
t = pt.read_text(encoding="utf-8")
note = (
    "\n\n---\n\n## 附注（lead，12/18 23:59）：默认形状已切到生产 L4F104\n"
    "- 本日志的“**默认 (2,320) 逐字节回归**”是在 `ref_int` 默认仍为 2/320 时跑的（即上文记录）。\n"
    "- 部署收尾时 lead 把默认改为 `(4,104)`、`trained.npz`/`trained_distill.npz` 换为 L4F104 ckpt；之后：裸 `run_all.py` = v30 生产"
    "（exit 0、11/11 PASS、产物与部署逐字节一致，`_p1_tools_runall_default_l4.log`）；L2F320 回归用 "
    "`TESS_LAYERS=2 TESS_FFN=320 TESS_WEIGHTS=<v27 ckpt>`（exit 0，`_p1_tools_runall_l2_after_default.log`）。详见 `docs/90` §29.12。\n"
)
if "附注（lead，12/18 23:59）" not in t:
    pt.write_text(t.rstrip("\n") + note, encoding="utf-8", newline="\n")
    print("  appended tools-log note")

print("PATCH_OK")
