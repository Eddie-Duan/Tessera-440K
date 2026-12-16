import sys
sys.path.insert(0, 'tools/tessera'); sys.path.insert(0, 'tools/tessera/bpe')
import bpe, ref_int
tz = bpe.load_tokenizer('tools/tessera/bpe/tokenizer.json')
table = tz['id_to_bytes_hex']
prompt = b'It was the best of times, it was'
ids = [int(x) for x in bpe.encode(prompt, tz)]
m = ref_int.Tessera.from_mem('mem'); m.reset()
out = [int(a) for _, a in m.forward(ids, n_steps=47)]
print('EXPECTED [enc]:', '[enc] ids=[' + ','.join(map(str, ids)) + ']')
def esc(bs):
    r = ''
    for b in bs:
        if b == 10: r += '\\n'
        elif b == 13: r += '\\r'
        elif b == 9: r += '\\t'
        elif 0x20 <= b < 0x7f: r += chr(b)
        else: r += '\\x%02x' % b
    return r
for i, t in enumerate(out[:8], 1):
    bs = b'' if t == 0 else bytes.fromhex(table[t])
    print("[tok] %d id=%d '%s' (%d B)" % (i, t, esc(bs), len(bs)))
print('... (48 tokens total)')
outstr = ''
for t in out:
    bs = b'' if t == 0 else bytes.fromhex(table[t])
    for b in bs:
        if b == 10: outstr += '\\n'
        elif b == 13: outstr += '\\r'
        elif b == 9: outstr += '\\t'
        elif 0x20 <= b < 0x7f: outstr += chr(b)
        else: outstr += '?'
print('EXPECTED [out]: [out] ' + outstr)
