import os
p = 'results/exp/_probe_capacity.py'
s = open(p, encoding='utf-8').read()
if '--lscale' not in s:
    old = '    ap.add_argument("--configs", default="control:2:320,L3:3:320,F384:2:384")\n'
    new = old + ('    ap.add_argument("--lscale", type=float, default=0.0,\n'
                 '                    help="override fixed CE scale (0=auto from init ~0.2, sharper than natural T; 1.3=natural T~1)")\n')
    assert old in s
    s = s.replace(old, new)
    open(p + '.tmp', 'w', encoding='utf-8').write(s)
    os.replace(p + '.tmp', p)
print('lscale in file:', '--lscale' in open(p, encoding='utf-8').read())
