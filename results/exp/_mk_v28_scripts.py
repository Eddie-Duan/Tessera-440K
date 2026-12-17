# -*- coding: utf-8 -*-
"""v28 上板脚本生成器（随 run_all 后 mem/ 重导运行）。

生成：
  results/vectors/golden_v28_board.json     5 个 prompt 的 48-token 贪心 golden（从 mem/ 参考模型回读）
  results/_program_v28.tcl                  v28 bit + 现有 ELF 烧录
  results/_v28_board_all.tcl                5 greedy + 采样 T=1×2/T=2（JTAG FIFO 读）
  results/_v28_verify_board.py              对拍 hw_v28_all.log vs golden + tb RUN1/RUN3（若 _v28_tb_runs.json 存在）
  results/exp/run_e1e2_v28.ps1              串口 E1/E2（COM11 安静固件）

用法：python results/exp/_mk_v28_scripts.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TD = REPO / "tools" / "tessera"
BPE_DIR = TD / "bpe"
for p in (str(TD), str(BPE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ref_int as R  # noqa: E402
import emit_rtl_tables as BPE  # noqa: E402

P = REPO / "results" / "vectors"
T = REPO / "results"

PROMPTS = {
    "zzzzzzzz": "zzzzzzzz",
    "First:\n\n": "First:\n\n",
    "ROMEO:": "ROMEO:",
    "tessera!": "tessera!",
    "It was the best of times, it was": "It was the best of times, it was",
}


def main():
    m = R.Tessera.from_mem(REPO / "mem")
    res = {}
    for name, text in PROMPTS.items():
        pr = BPE.encode_text(text)
        m.reset()
        st = m.forward(pr, n_steps=47)
        toks = [int(a) for _, a in st]
        assert len(toks) == 48, (name, len(toks))
        res[name] = {"prompt": pr, "tokens": toks, "text": BPE.decode_display(toks)}
        print(f"[v28-golden] {name}: prompt={pr} first8={toks[:8]} text={res[name]['text']!r}")
    (P / "golden_v28_board.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # --- program script
    prog = (T / "_program_v26.tcl").read_text(encoding="utf-8").replace("v26", "v28")
    (T / "_program_v28.tcl").write_text(prog, encoding="utf-8")

    # --- board all script
    ba = (T / "_v26_board_all.tcl").read_text(encoding="utf-8").replace("v26", "v28")
    (T / "_v28_board_all.tcl").write_text(ba, encoding="utf-8")

    # --- verify script
    itwas = res["It was the best of times, it was"]["tokens"]
    tess = res["tessera!"]["tokens"]
    ver = '''# -*- coding: utf-8 -*-
"""v28 上板对拍：hw_v28_all.log vs golden_v28_board.json（5 greedy 48/48）+ 采样 T=1/T=2。"""
import json, re
log = open('results/hw_v28_all.log', encoding='utf-8', errors='ignore').read()
board = {}
for m in re.finditer(r'TOKENS (\\S+) ctrl=(\\d+)(?: done=(\\d+))? n=(\\d+) : ([0-9 ]+)', log):
    board[m.group(1)] = [int(x) for x in m.group(5).split()]
g = json.load(open('results/vectors/golden_v28_board.json', encoding='utf-8'))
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
    tb = json.load(open('results/exp/_v28_tb_runs.json', encoding='utf-8'))
    print('T1 == tb RUN1:', (s1[:8] if s1 else []) == tb['t1_first8'], '| T2 == tb RUN3:', (s2[:8] if s2 else []) == tb['t2_first8'])
except OSError:
    print('T1/T2 vs tb: (_v28_tb_runs.json 缺失，跳过)')
print('T1 differs greedy:', s1 != board.get('greedy_zzzzzzzz'), '| T2 differs greedy:', s2 != board.get('greedy_zzzzzzzz'))
print('all tokens 0..511:', all(0 <= t <= 511 for lst in board.values() for t in lst))
''' % (itwas, tess)
    (T / "_v28_verify_board.py").write_text(ver, encoding="utf-8")

    # --- E1/E2 ps1
    ps1 = (T / "exp" / "run_e1e2_v26.ps1").read_text(encoding="utf-8").replace("v26", "v28")
    (T / "exp" / "run_e1e2_v28.ps1").write_text(ps1, encoding="utf-8")
    print("[v28] scripts written: _program_v28.tcl, _v28_board_all.tcl, _v28_verify_board.py, run_e1e2_v28.ps1")


if __name__ == "__main__":
    main()
