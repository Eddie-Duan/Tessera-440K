# -*- coding: utf-8 -*-
"""v28 上板对拍：hw_v28_all.log vs golden_v28_board.json（5 greedy 48/48）+ 采样 T=1/T=2。"""
import json, re
log = open('results/hw_v28_all.log', encoding='utf-8', errors='ignore').read()
board = {}
for m in re.finditer(r'TOKENS (\S+) ctrl=(\d+)(?: done=(\d+))? n=(\d+) : ([0-9 ]+)', log):
    board[m.group(1)] = [int(x) for x in m.group(5).split()]
g = json.load(open('results/vectors/golden_v28_board.json', encoding='utf-8'))
itwas = [98, 121, 73, 109, 163, 108, 79, 343, 106, 66, 96, 108, 95, 1, 121, 73, 138, 183, 94, 106, 117, 75, 100, 96, 98, 121, 73, 486, 79, 96, 82, 108, 95, 1, 121, 73, 138, 183, 94, 149, 63, 180, 79, 164, 121, 73, 109, 163]
tessera = [4, 0, 4, 39, 93, 162, 165, 66, 163, 340, 94, 83, 65, 65, 71, 94, 149, 63, 180, 79, 164, 121, 73, 486, 79, 120, 118, 1, 79, 104, 338, 107, 79, 120, 118, 98, 125, 128, 210, 482, 114, 277, 466, 108, 269, 296, 2, 104]
exp = {'greedy_FirstNL': g['First:\n\n']['tokens'], 'greedy_ROMEO': g['ROMEO:']['tokens'],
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
