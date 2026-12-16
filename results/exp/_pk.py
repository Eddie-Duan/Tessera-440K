import numpy as np, sys
sys.path.insert(0, "tools/tessera")
sd = np.load("tools/tessera/bpe/trained_bpe_i8.npz")
print("keys:", len(sd.files))
for k in sd.files[:22]:
    print(" ", k, sd[k].shape)
import train_distill as TD
for mod in ("train.py",):
    pass
