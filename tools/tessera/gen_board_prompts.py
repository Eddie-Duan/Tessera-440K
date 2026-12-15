"""生成板上对拍用的 golden：results/vectors/golden_board_prompts.json

从 mem/ 回读（R.Tessera.from_mem），贪心生成三组 prompt 的 token 序列：
  - "zzzzzzzz" : prompt 8×'z'(122)，48 tokens（板上 NP=8）
  - "First:\n\n" : prompt [70,105,114,115,116,58,10,10]，48 tokens（板上 NP=8）
  - "ROMEO:"   : prompt [82,79,77,69,79,58]，48 tokens（板上 NP=6）
输出格式与 v16 的 golden_board_prompts.json 一致（含 prompt/tokens/text）。

用法：python tools/tessera/gen_board_prompts.py [--n 48] [--out 路径]
"""
import argparse
import json
from pathlib import Path

import ref_int as R

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "vectors" / "golden_board_prompts.json"

PROMPTS = {
    "zzzzzzzz": [122] * 8,
    "First:\\n\\n": list(b"First:\n\n"),
    "ROMEO:": list(b"ROMEO:"),
}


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
            "text": "".join(chr(t) if 32 <= t < 127 else "." for t in toks),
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
