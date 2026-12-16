import re, json, sys
log = open('results/hw_v24_all.log', encoding='utf-8', errors='ignore').read()
board = {}
for m in re.finditer(r'TOKENS (\S+) ctrl=(\d+)(?: done=(\d+))? n=(\d+) : ([0-9 ]+)', log):
    board[m.group(1)] = [int(x) for x in m.group(5).split()]
g = json.load(open('results/vectors/golden_board_prompts.json', encoding='utf-8'))
itwas = [98,121,73,486,73,486,79,193,90,149,66,61,166,121,73,75,75,63,63,96,80,215,108,107,79,193,90,121,73,75,75,80,80,103,106,117,75,130,65,113,2,39,93,162,165,64,202,94]
tessera = [0,39,93,162,79,193,90,121,73,109,67,90,106,207,68,187,92,106,117,75,130,65,113,2,39,93,162,79,193,90,121,73,486,73,486,106,117,75,130,65,113,2,39,93,162,165,66,61]
exp = {'greedy_FirstNL': g['First:\\n\\n']['tokens'], 'greedy_ROMEO': g['ROMEO:']['tokens'], 'greedy_zzzzzzzz': g['zzzzzzzz']['tokens'], 'greedy_ItWas': itwas, 'greedy_tessera': tessera}
ok = 0
for k, e in exp.items():
    b = board.get(k)
    match = (b == e)
    ok += match
    print(f'{k}: {"OK 48/48" if match else "MISMATCH"}  n={len(b) if b else 0}')
    if not match and b:
        for i,(x,y) in enumerate(zip(b, e)):
            if x != y: print(f'  first diff at {i}: board={x} exp={y}'); break
print(f'greedy: {ok}/5 -> {"ALL 48/48" if ok==5 else "FAIL"}')
s1 = board.get('sample1_zzzzzzzz'); s1a = board.get('sample1_zzzzzzzz_again'); s2 = board.get('sample2_zzzzzzzz')
print('sample T1 deterministic:', s1 == s1a, 'first8:', s1[:8] if s1 else None)
print('sample T2 first8:', s2[:8] if s2 else None)
print('T1 == tb RUN1:', (s1[:8] if s1 else []) == [108,95,207,68,187,92,149,66], '| T2 == tb RUN3:', (s2[:8] if s2 else []) == [135,27,2,39,119,201,226,79])
print('T1 differs greedy:', s1 != board.get('greedy_zzzzzzzz'), '| T2 differs greedy:', s2 != board.get('greedy_zzzzzzzz'))
print('all tokens 0..511:', all(0 <= t <= 511 for lst in board.values() for t in lst))
