"""对比仿真与板上的 amem 内存窗口 dump（region 0..6 各 16 字），逐区域找第一个分叉点。
用法: python cmp_win.py <sim.txt> <board.txt>
  sim 行:   SIMWIN r=<r> off=<o> lo=<hex> hi=<hex>
  board 行: BOARDWIN r=<r> off=<o> lo=<hex> hi=<hex>
"""
import re
import sys
from pathlib import Path

REGION = {0: "X", 1: "Q", 2: "KVK", 3: "KVV", 4: "P", 5: "H", 6: "G"}


def load(path, tag):
    out = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        m = re.search(rf"{tag} r=(\d+) off=(\d+) lo=([0-9a-fx]+) hi=([0-9a-fx]+)", line)
        if m:
            r, o = int(m.group(1)), int(m.group(2))
            lo, hi = m.group(3), m.group(4)
            if "x" in (lo + hi).lower():
                out[(r, o)] = None
            else:
                out[(r, o)] = int(lo, 16) | (int(hi, 16) << 32)
    return out


def main():
    sim = load(sys.argv[1], "SIMWIN")
    brd = load(sys.argv[2], "BOARDWIN")
    print(f"sim words={len(sim)} board words={len(brd)}")
    for r in range(7):
        rows = [(o, sim.get((r, o)), brd.get((r, o))) for o in range(16)]
        comparable = [(o, s, b) for o, s, b in rows if s is not None]
        diff = [(o, s, b) for o, s, b in comparable if b is not None and s != b]
        skip = [(o, s, b) for o, s, b in comparable if b is None]
        tag = "一致" if comparable and not diff else ("无数据" if not comparable else f"分叉 {len(diff)}/{len(comparable)}")
        print(f"\nregion {r} ({REGION[r]}): {tag}")
        for o, s, b in rows:
            if s is None:
                continue
            mark = "OK " if s == b else "DIFF"
            bs = "----" if b is None else format(b, "016x")
            print(f"  off={o:2d} sim={s:016x} board={bs} {mark}")
        if skip:
            print(f"  (板上缺 {len(skip)} 字)")


if __name__ == "__main__":
    main()
