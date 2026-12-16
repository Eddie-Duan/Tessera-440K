"""生成板上对拍用的 golden（v21 BPE 9-bit 别名入口）。

与 `gen_board_prompts.py` 完全等价（薄封装，供 `results/_v21_board_all.tcl` 等
按 9b 名字调用）：从 mem/ 回读 int8 权重，贪心生成三组 prompt 的 9-bit token
序列，写 `results/vectors/golden_board_prompts.json`。

用法：python tools/tessera/gen_board_prompts_9b.py [--n 48] [--out 路径]
"""
import argparse

import gen_board_prompts as G


def main(n=48, out=None):
    return G.main(n, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.n, a.out)
