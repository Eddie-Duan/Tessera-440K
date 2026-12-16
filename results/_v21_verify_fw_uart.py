import re, json, sys, io
t = open('results/hw_v21_fw_uart.log', encoding='utf-8', errors='ignore').read()
g = json.load(open('results/vectors/golden_board_prompts.json', encoding='utf-8'))
ok = True
# default prompt tokens/text
exp_def = ", the most most side of fave the mooccertained and side the mootty of so me.  It was a days "
tok_ids = [int(x) for x in re.findall(r'\[tok\] \d+ id=(\d+)', t)][:48]
def_toks = [98,121,73,486,73,486,79,193,90,149,66,61,166,121,73,75,75,63,63,96,80,215,108,107,79,193,90,121,73,75,75,80,80,103,106,117,75,130,65,113,2,39,93,162,165,64,202,94]
r = (tok_ids == def_toks)
ok &= r; print(f'default [tok] ids 48/48: {r}')
encs = re.findall(r'\[enc\] ids=(\[[^\]]+\])', t)
r = encs[0] == '[39,93,162,121,62,409,149,287,355,170,83,135]' and encs[1] == '[48,45,43,35,45,27]' and encs[2] == '[80,388,96,61,3]'
ok &= r; print(f'[enc] x3: {r} {encs}')
outs = [m.group(1) for m in re.finditer(r'\[out\] (.+)', t)]
print('outs:', [o[:50] for o in outs])
r = outs[0].rstrip() == exp_def.rstrip(); ok &= r; print(f'default [out] match: {r}')
r = outs[1].rstrip() == g['ROMEO:']['text'].rstrip(); ok &= r; print(f'ROMEO [out] match: {r} (len {len(outs[1])} vs {len(g["ROMEO:"]["text"])})')
r = '[eos] id=0 at token 1' in t; ok &= r; print(f'tessera! EOS early stop: {r}')
r = '[perf] TTFT=' in t; ok &= r; print(f'[perf] present: {r}')
print('ALL OK' if ok else 'FAIL')

