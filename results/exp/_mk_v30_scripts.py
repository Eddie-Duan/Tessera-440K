# -*- coding: utf-8 -*-
"""v30 上板脚本生成器（L4F104 新权重；在 export + sim 之后运行）。

生成：
  results/vectors/golden_v30_board.json     5 个 prompt 的 48-token 贪心 golden（从 mem/ 参考模型回读）
  results/exp/_v30_tb_runs.json             tb_sample RUN1/RUN3 首 8 token（从 results/xsim_tb_sample.log 解析）
  results/_program_v30.tcl                  v30 bit + 现有 ELF 烧录
  results/_v30_board_all.tcl                5 greedy + 采样 T=1×2/T=2（JTAG FIFO 读）
  results/_v30_verify_board.py              对拍 hw_v30_all.log vs golden + tb RUN1/RUN3
  results/exp/run_e1e2_v30.ps1              串口 E1/E2（COM11 安静固件）
  results/exp/_merge_hw_measure_v30.py      E1/E2 并入 results/hw_measure.csv

形状由 env TESS_LAYERS=4 TESS_FFN=104 传给 ref_int（与 mem/ 导出时一致）。
用法：TESS_LAYERS=4 TESS_FFN=104 python results/exp/_mk_v30_scripts.py
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TD = REPO / "tools" / "tessera"
BPE_DIR = TD / "bpe"
for p in (str(TD), str(BPE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("TESS_LAYERS", "4")
os.environ.setdefault("TESS_FFN", "104")

import ref_int as R  # noqa: E402
import emit_rtl_tables as BPE  # noqa: E402

P = REPO / "results" / "vectors"
T = REPO / "results"
EXP = T / "exp"

PROMPTS = {
    "zzzzzzzz": "zzzzzzzz",
    "First:\n\n": "First:\n\n",
    "ROMEO:": "ROMEO:",
    "tessera!": "tessera!",
    "It was the best of times, it was": "It was the best of times, it was",
}


def sub_bytes(src, dst):
    b = Path(src).read_bytes()
    Path(dst).write_bytes(b.replace(b"v29", b"v30").replace(b"V29", b"V30"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden-only", action="store_true",
                    help="只生成 golden_v30_board.json（导出后、tb 填 golden 前用；不解析 xsim log）")
    a = ap.parse_args()

    # ---- 1) golden from new mem/
    m = R.Tessera.from_mem(REPO / "mem")
    res = {}
    for name, text in PROMPTS.items():
        pr = BPE.encode_text(text)
        m.reset()
        st = m.forward(pr, n_steps=47)
        toks = [int(a) for _, a in st]
        assert len(toks) == 48, (name, len(toks))
        res[name] = {"prompt": pr, "tokens": toks, "text": BPE.decode_display(toks)}
        print(f"[v30-golden] {name}: prompt={pr} first8={toks[:8]}")
    (P / "golden_v30_board.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if a.golden_only:
        print("[v30] golden-only done")
        return

    # ---- 2) tb_sample RUN1/RUN3 first8 from sim log
    log = (T / "xsim_tb_sample.log").read_text(encoding="utf-8", errors="ignore")
    runs = re.findall(r"tokens: ([0-9 ]+)", log)
    assert len(runs) == 4, len(runs)
    toks = [[int(x) for x in r.split()] for r in runs]
    tb_runs = {
        "source": "results/xsim_tb_sample.log (v30 sim, L4F104)",
        "greedy_first8": toks[0][:8],
        "t1_first8": toks[1][:8],
        "t2_first8": toks[3][:8],
    }
    (EXP / "_v30_tb_runs.json").write_text(
        json.dumps(tb_runs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[v30] _v30_tb_runs.json:", tb_runs)

    # ---- 3) tcl/ps1 from v29 versions
    sub_bytes(T / "_program_v29.tcl", T / "_program_v30.tcl")
    sub_bytes(T / "_v29_board_all.tcl", T / "_v30_board_all.tcl")
    sub_bytes(EXP / "run_e1e2_v29.ps1", EXP / "run_e1e2_v30.ps1")
    print("[v30] scripts written: _program_v30.tcl, _v30_board_all.tcl, run_e1e2_v30.ps1")

    # ---- 4) verify script (itwas/tessera from new golden)
    itwas = res["It was the best of times, it was"]["tokens"]
    tess = res["tessera!"]["tokens"]
    ver = '''# -*- coding: utf-8 -*-
"""v30 上板对拍：hw_v30_all.log vs golden_v30_board.json（5 greedy 48/48）+ 采样 T=1/T=2。"""
import json, re
log = open('results/hw_v30_all.log', encoding='utf-8', errors='ignore').read()
board = {}
for m in re.finditer(r'TOKENS (\\S+) ctrl=(\\d+)(?: done=(\\d+))? n=(\\d+) : ([0-9 ]+)', log):
    board[m.group(1)] = [int(x) for x in m.group(5).split()]
g = json.load(open('results/vectors/golden_v30_board.json', encoding='utf-8'))
itwas = %r
tessera = %r
exp = {'greedy_FirstNL': g['First:\\n\\n']['tokens'], 'greedy_ROMEO': g['ROMEO:']['tokens'],
       'greedy_zzzzzzzz': g['zzzzzzzz']['tokens'], 'greedy_ItWas': itwas, 'greedy_tessera': tessera}
ok = 0
for k, e in exp.items():
    b = board.get(k)
    match = (b == e)
    ok += match
    print(f'{k}: {"OK 48/48" if match else "MISMATCH"}  n={len(b) if b else 0}')
    if not match and b:
        for i, (x, y) in enumerate(zip(b, e)):
            if x != y:
                print(f'  first diff at {i}: board={x} exp={y}')
                break
print(f'greedy: {ok}/5 -> {"ALL 48/48" if ok == 5 else "FAIL"}')
s1 = board.get('sample1_zzzzzzzz'); s1a = board.get('sample1_zzzzzzzz_again'); s2 = board.get('sample2_zzzzzzzz')
print('sample T1 deterministic:', s1 == s1a, 'first8:', s1[:8] if s1 else None)
print('sample T2 first8:', s2[:8] if s2 else None)
try:
    tb = json.load(open('results/exp/_v30_tb_runs.json', encoding='utf-8'))
    print('T1 == tb RUN1:', (s1[:8] if s1 else []) == tb['t1_first8'], '| T2 == tb RUN3:', (s2[:8] if s2 else []) == tb['t2_first8'])
except OSError:
    print('T1/T2 vs tb: (_v30_tb_runs.json 缺失，跳过)')
print('T1 differs greedy:', s1 != board.get('greedy_zzzzzzzz'), '| T2 differs greedy:', s2 != board.get('greedy_zzzzzzzz'))
print('all tokens 0..511:', all(0 <= t <= 511 for lst in board.values() for t in lst))
''' % (itwas, tess)
    (T / "_v30_verify_board.py").write_text(ver, encoding="utf-8")
    print("[v30] _v30_verify_board.py written")

    # ---- 5) merge script from v29 merge
    mg = (EXP / "_merge_hw_measure_v29.py").read_text(encoding="utf-8").replace("v29", "v30")
    (EXP / "_merge_hw_measure_v30.py").write_text(mg, encoding="utf-8")
    print("[v30] _merge_hw_measure_v30.py written")


if __name__ == "__main__":
    main()
