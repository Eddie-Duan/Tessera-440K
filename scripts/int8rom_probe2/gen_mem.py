"""Generate zero ROM init files for int8rom_probe2 (run from project root).

MODE 0: 32768 x 96-bit  (12 bytes/word; 96 x 32K = 393,216 B = int8 emb+linears exactly)
MODE 1: 30287 x 104-bit (13 bytes/word; incl. gamma)
MODE 2: 24608 x 128-bit (16 bytes/word; wide-word int8)
MODE 3: 49216 x 64-bit  (8 bytes/word;  current int8 probe MODE 0 = 128 RAMB36)
MODE 4: 43748 x 72-bit  (9 bytes/word;  depth > 32K -> bit-slice would be 144)
MODE 5: 512 x 128-bit   (single 512-deep tile test)
"""
import os

d = "scripts/int8rom_probe2/"
os.makedirs(d, exist_ok=True)
specs = [
    ("m96.mem",  32768, 24),   # hex digits = bits/4
    ("m104.mem", 30287, 26),
    ("m128.mem", 24608, 32),
    ("m64.mem",  49216, 16),
    ("m72.mem",  43748, 18),
    ("m512.mem", 512,   32),
]
import random
random.seed(1)
for name, depth, digits in specs:
    with open(d + name, "w") as f:
        for _ in range(depth):
            f.write(("%0" + str(digits) + "x") % random.getrandbits(4 * digits) + "\n")
    print(name, depth, "x", digits * 4, "bits", os.path.getsize(d + name), "B")
