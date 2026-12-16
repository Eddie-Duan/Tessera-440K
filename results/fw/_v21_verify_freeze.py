#!/usr/bin/env python3
"""v21 数据冻结（2026-12-16 08:37）与固件表/默认 prompt/板 golden 的对齐校验。

校验项：
  1) sw/tess_tok.h 与 tokenizer.json 重新渲染结果逐字节一致；src 副本一致
  2) mem/hex/detok.mem == tokenizer 推导的 512×64-bit detok 字（sha16 5DE857E639E18787）
  3) mem/hex/prompt.mem / mem/prompt.mem / results/vectors/prompt.mem == 默认 prompt 12 token
  4) 板 golden（results/vectors/golden_board_prompts.json）== 当前 mem/ 贪心重算（tokens+text）
  5) 默认 prompt 在当前 mem/（冻结权重）下的贪心 48 token 与 [out]（更新离线预期用）
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "tessera"))
sys.path.insert(0, str(ROOT / "tools" / "tessera" / "bpe"))
import bpe  # noqa: E402
import emit_rtl_tables as E  # noqa: E402
import emit_fw_tables as F  # noqa: E402
import ref_int as R  # noqa: E402

ok = 0
bad = 0


def chk(cond, msg):
    global ok, bad
    if cond:
        ok += 1
        print(f"[ok] {msg}")
    else:
        bad += 1
        print(f"[FAIL] {msg}")


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16].upper()


tz_path = ROOT / "tools" / "tessera" / "bpe" / "tokenizer.json"
tz = json.loads(tz_path.read_text(encoding="utf-8"))
E.load_tz()
tok_mtime = tz_path.stat().st_mtime

# ---- 1) tess_tok.h == render(tokenizer) ----
render = F.render(tz)
for rel in ("sw/tess_tok.h", "prj/vitis_gui/tess_app/src/tess_tok.h"):
    p = ROOT / rel
    same = p.exists() and p.read_text(encoding="utf-8") == render
    chk(same, f"{rel} == emit_fw_tables.render(tokenizer.json) (sha16 {sha16(p) if p.exists() else '-'})")
chk(sha16(ROOT / "sw/tess_tok.h") == "8E232556B8930674",
    "sw/tess_tok.h sha16 仍为 8E232556B8930674（08:15 建 ELF 时所用，未变）")

# ---- 2) mem/hex/detok.mem ----
detok_p = ROOT / "mem" / "hex" / "detok.mem"
detok_lines = [ln.strip() for ln in detok_p.read_text(encoding="ascii").splitlines() if ln.strip()]
words = E.detok_words()
exp_lines = [f"{int(w):016x}" for w in words]
chk(sha16(detok_p) == "5DE857E639E18787", f"mem/hex/detok.mem sha16={sha16(detok_p)} == 5DE857E639E18787")
chk(len(detok_lines) == 512 and detok_lines == exp_lines,
    f"detok.mem({len(detok_lines)} 行) == detok_words(tokenizer)({len(exp_lines)} 行) 逐行一致")

# ---- 3) prompt.mem 三份 ----
default_ids = E.encode_text(E.DEFAULT_TEXT)
chk(default_ids == [39, 93, 162, 121, 62, 409, 149, 287, 355, 170, 83, 135],
    f"默认 prompt 编码 = {default_ids}")
for rel in ("mem/hex/prompt.mem", "mem/prompt.mem", "results/vectors/prompt.mem"):
    p = ROOT / rel
    txt = p.read_text(encoding="ascii")
    if rel.endswith("hex/prompt.mem"):
        vals = [int(ln.strip(), 16) for ln in txt.splitlines() if ln.strip()]
        chk(vals == default_ids, f"{rel} 3-hex 12 行 == 默认 prompt（sha16 {sha16(p)}）")
    else:
        vals = [int(ln.strip()) for ln in txt.splitlines() if ln.strip()]
        chk(vals == default_ids, f"{rel} 十进制 12 行 == 默认 prompt")
chk(sha16(ROOT / "mem" / "hex" / "prompt.mem") == "73771248280AF293",
    f"mem/hex/prompt.mem sha16={sha16(ROOT / 'mem' / 'hex' / 'prompt.mem')} == 73771248280AF293")

# ---- 4) 板 golden vs 当前 mem/ 贪心重算 ----
golden = json.loads((ROOT / "results" / "vectors" / "golden_board_prompts.json").read_text(encoding="utf-8"))
chk(set(golden) == set(E.BOARD_PROMPTS), f"golden 键 = {sorted(golden)}")
m = R.Tessera.from_mem(str(ROOT / "mem"))
for name, text in E.BOARD_PROMPTS.items():
    prompt = E.encode_text(text)
    assert golden[name]["prompt"] == prompt, (name, golden[name]["prompt"], prompt)
    m.reset()
    st = m.forward(prompt, n_steps=47)
    toks = [int(a) for _, a in st]
    m.reset()  # 防止状态串扰（gen_board_prompts.py 同注释）
    chk(toks == [int(t) for t in golden[name]["tokens"]],
        f"golden[{name!r}] tokens 48 个 == 重算（首 8 个 {toks[:8]}）")
    chk(E.decode_display(toks) == golden[name]["text"], f"golden[{name!r}] text == decode_display(重算)")

# ---- 5) 默认 prompt 在当前冻结 mem 下的贪心预期 ----
m.reset()
st = m.forward(default_ids, n_steps=47)
default_gen = [int(a) for _, a in st]
print("DEFAULT_ENC", default_ids)
print("DEFAULT_GEN", default_gen)
print("DEFAULT_GEN_LEN", len(default_gen), "HAS_EOS", 0 in default_gen)
outstr = E.decode_display(default_gen)
print("DEFAULT_OUT", repr(outstr))
print("DEFAULT_HAS_NONASCII", any(ord(c) > 0x7e or ord(c) < 0x20 for c in outstr))

print(f"[verify_freeze] {ok} passed, {bad} failed")
raise SystemExit(0 if bad == 0 else 1)
