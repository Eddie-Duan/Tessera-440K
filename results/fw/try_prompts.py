import sys
sys.path.insert(0, "tools/tessera")
import train as T
net, info = T.load_net_from_npz("tools/tessera/trained_distill.npz", hard=True)
net.eval()
cands = [
 "The sun rose over the quiet town",
 "When the old man woke that morn",
 "She opened the door and saw the ",
 "There was once a young girl who ",
 "The little town had one main road",
 "Every morning the old man walked ",
 "It was a dark and stormy night, ",
 "ROMEO:",
 "First:",
 "The wind blew across the empty ",
 "He looked at her and said, \"I ",
 "A long time ago, in a land far ",
 "The old house stood at the end ",
 "On a cold winter morning, the ",
 "The river ran slowly through the ",
 "Mr. Bennet was among the earliest",
 "It is a truth universally ackno",
 "Happy families are all alike; ",
]
for p in cands:
    pb=p.encode()
    if len(pb)>32:
        print(f"SKIP len={len(pb)} {p!r}"); continue
    g = T.generate(net, pb, n=48, ctx=128)
    out = g[len(pb):]
    shown = out.replace(b"\x02", b"<EOS>").replace(b"\n", b"\\n")
    print(f"P({len(pb):2d}) {p!r:38s} -> {shown.decode('utf-8','replace')!r}")
