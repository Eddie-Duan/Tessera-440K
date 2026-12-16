#!/usr/bin/env python3
"""v21 数据冻结（2026-12-16 08:37）后的上板对拍预期（贪心，当前 mem/ 冻结权重）。

输出（results/fw/v21_offline_expect.log）：
  * 5 条 prompt 的 BPE 编码（[enc]；不随权重变）
  * 每条 prompt 贪心 48 token（fresh reset；与 gen_board_prompts.py 同口径）
  * 对应固件 [out] 行（转义规则与 sw/tess_main.c 一致：\n/\r/\t → 两字符，不可打印 → ?）
  * 3 条 golden prompt 与 results/vectors/golden_board_prompts.json 的一致性
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "tessera"))
sys.path.insert(0, str(ROOT / "tools" / "tessera" / "bpe"))
import emit_rtl_tables as E  # noqa: E402
import ref_int as R  # noqa: E402

PROMPTS = [
    ("It was the best of times, it was", "It was the best of times, it was"),  # 默认 prompt
    ("tessera!", "tessera!"),                                                    # 标定 prompt（_v21_board_all greedy_tessera）
    ("zzzzzzzz", "zzzzzzzz"),
    ("First:\\n\\n", "First:\n\n"),
    ("ROMEO:", "ROMEO:"),
]
GOLDEN = json.loads((ROOT / "results" / "vectors" / "golden_board_prompts.json").read_text(encoding="utf-8"))


def esc_out(ids):
    """固件 [out] 的转义：\\n/\\r/\\t 两字符；0x20..0x7E 原样；其余 '?'；id 0 输出 0 字节。"""
    s = ""
    for t in ids:
        if t == 0:
            continue
        for b in bytes.fromhex(E.load_tz()["id_to_bytes_hex"][int(t)]):
            if b == 10:
                s += "\\n"
            elif b == 13:
                s += "\\r"
            elif b == 9:
                s += "\\t"
            elif 0x20 <= b < 0x7F:
                s += chr(b)
            else:
                s += "?"
    return s


m = R.Tessera.from_mem(str(ROOT / "mem"))
print("# v21 冻结数据（mem 08:37:31-32 快照；tokenizer.json 不变）贪心预期")
print("# 生成口径: m.reset(); m.forward(enc, n_steps=47) -> 48 token；与 gen_board_prompts.py / 板 JTAG 同口径")
print()
for label, text in PROMPTS:
    enc = E.encode_text(text)
    m.reset()
    st = m.forward(enc, n_steps=47)
    gen = [int(a) for _, a in st]
    eos = [i + 1 for i, t in enumerate(gen) if t == 0]
    print(f"PROMPT {label!r} np={len(enc)}")
    print(f"  [enc] ids=[" + ",".join(map(str, enc)) + "]")
    print(f"  greedy 48 = {gen}")
    print(f"  EOS_AT_TOKEN = {eos if eos else 'none'}")
    print(f"  [out] {esc_out(gen)}")
    if label in GOLDEN:
        g = GOLDEN[label]
        same_t = gen == [int(t) for t in g["tokens"]]
        same_x = E.decode_display(gen) == g["text"]   # golden text = detok 解码（含真实换行）；[out] 行见上（转义）
        print(f"  golden_match: tokens={same_t} text={same_x}")
    else:
        print("  golden_match: (该 prompt 不在 golden_board_prompts.json 中；JTAG 对拍需按本行 48 token)")
    print()
