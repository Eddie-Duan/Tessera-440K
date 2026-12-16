import sys, json
sys.path.insert(0, 'tools/tessera'); sys.path.insert(0, 'tools/tessera/bpe')
import bpe, ref_int, emit_rtl_tables as E
tz = bpe.load_tokenizer('tools/tessera/bpe/tokenizer.json')
prompt = b'It was the best of times, it was'
ids = [int(x) for x in bpe.encode(prompt, tz)]
m = ref_int.Tessera.from_mem('mem'); m.reset()
out = [int(a) for _, a in m.forward(ids, n_steps=47)]
print('enc', ids)
print('gen', out)
print('genlen', len(out), 'hasEOS', 0 in out)
print('display', E.decode_display(ids + out))
print('tokbytes', [len(bpe.decode([t], tz)) for t in out[:6]])
g = json.load(open('results/vectors/golden_board_prompts.json', encoding='utf-8'))
print('golden type', type(g).__name__)
if isinstance(g, dict):
    for k in g:
        v = g[k]
        print(k, '->', (list(v.keys()) if isinstance(v, dict) else str(v)[:80]))
