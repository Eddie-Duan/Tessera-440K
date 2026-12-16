"""生成板上对拍用的 golden：results/vectors/golden_board_prompts.json（v21 BPE 9-bit）

从 mem/ 回读（R.Tessera.from_mem），贪心生成三组 prompt 的 token 序列：
  - "zzzzzzzz" : prompt [86]*8（8×'z' 的 BPE token），48 tokens（板上 NP=8）
  - "First:\n\n" : prompt [36,152,155,27,1,1]，48 tokens（板上 NP=6）
  - "ROMEO:"   : prompt [48,45,43,35,45,27]，48 tokens（板上 NP=6）
token 为 9-bit（0..511，0=EOS）；text 为 detok 解码（id 0 输出 0 字节）。
输出格式与 v20 一致（含 prompt/tokens/text）。

用法：python tools/tessera/gen_board_prompts.py [--n 48] [--out 路径]
"""
import argparse
import json
import sys
from pathlib import Path

import ref_int as R

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "vectors" / "golden_board_prompts.json"

# BPE 辅助（prompt 口径唯一来源）：tools/tessera/bpe/emit_rtl_tables.py
_BPE_DIR = Path(__file__).resolve().parent / "bpe"
if str(_BPE_DIR) not in sys.path:
    sys.path.insert(0, str(_BPE_DIR))
import emit_rtl_tables as BPE  # noqa: E402

# 三个板上 prompt：名字（= JSON 键）→ BPE 编码后的 9-bit token 列表
PROMPTS = {name: BPE.encode_text(text) for name, text in BPE.BOARD_PROMPTS.items()}
assert PROMPTS["zzzzzzzz"] == [86] * 8
assert PROMPTS["First:\\n\\n"] == [36, 152, 155, 27, 1, 1]
assert PROMPTS["ROMEO:"] == [48, 45, 43, 35, 45, 27]


def greedy(m, prompt, n):
    # 注意：ref_int 的 _run 不会自动清 KV/pos（prefill/forward 假定模型是新的或已 reset）。
    # 同一 model 对象连跑多个 prompt 会串状态（v16 实测：zzzzzzzz 后再跑 ROMEO: 从第 14 个
    # token 起不同，fresh model 才与板上 golden 一致），所以每个 prompt 前先 reset。
    m.reset()
    st = m.forward(prompt, n_steps=n - 1)
    return [int(a) for _, a in st]


def main(n=48, out=None):
    out = Path(out) if out else OUT
    m = R.Tessera.from_mem(ROOT / "mem")
    res = {}
    for name, prompt in PROMPTS.items():
        toks = greedy(m, prompt, n)
        res[name] = {
            "prompt": prompt,
            "tokens": toks,
            "text": BPE.decode_display(toks),
        }
        print(f"[board_prompts] {name}: {toks[:8]} ... text={res[name]['text']!r}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print(f"[board_prompts] -> {out}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.n, a.out)
