"""Compare two safetensors files by tensor content, ignoring names."""
import sys
from safetensors import safe_open
import torch

def sig(path):
    f = safe_open(path, "pt")
    out = {}
    for k in f.keys():
        t = f.get_tensor(k).float()
        out[k] = (t.numel(), round(t.sum().item(), 2), round(t.norm().item(), 2))
    return out

a, b = sig(sys.argv[1]), sig(sys.argv[2])
sa = sorted(a.values())
sb = sorted(b.values())
bset = {}
for v in sb:
    bset[v] = bset.get(v, 0) + 1
miss = []
for k, v in a.items():
    if bset.get(v, 0) > 0:
        bset[v] -= 1
    else:
        miss.append((k, v))
print(f"{len(a)} vs {len(b)} tensors, unmatched: {len(miss)}")
for k, v in miss[:15]:
    print("  ", k, v)
print("CONTENT MATCHES" if not miss else "CONTENT DIFFERS")
