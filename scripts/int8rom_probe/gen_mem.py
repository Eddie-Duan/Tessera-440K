"""Generate deterministic ROM init files for int8rom_probe (run from project root).

MODE=2 -> rom64c.mem : 28,736 x 64-bit  (current int4 packing)
MODE=0 -> rom64.mem  : 49,216 x 64-bit  (int8 weights, 8 bytes/word)
MODE=1 -> rom72.mem  : 43,748 x 72-bit  (int8 weights, 9 bytes/word)
"""
import random

random.seed(1)
d = "scripts/int8rom_probe/"
for name, w, digits in [("rom64.mem", 49216, 16), ("rom72.mem", 43748, 18), ("rom64c.mem", 28736, 16)]:
    with open(d + name, "w") as f:
        for _ in range(w):
            f.write(("%0" + str(digits) + "x") % random.getrandbits(4 * digits) + "\n")
print("written", d)
