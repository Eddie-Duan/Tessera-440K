import re
txt = open("results/fw/_try_board_sampling2.log", encoding="utf-8", errors="replace").read()
for m in re.finditer(r"TOKENS (\S+) ctrl=(\d+) done=(\d+) n=(\d+) : ([0-9 ]+)", txt):
    name, ctrl, done, n, toks = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
    bs = bytes(int(x) for x in toks.split())
    s = bs.replace(b"\x02", b"<EOS>").decode("latin1")
    print(f"{name:4s} n={n:2s} -> {s!r}")
