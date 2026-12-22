"""Compare the official ACE-Step 1.5 turbo weights with ComfyUI's repackaged copy.

    python tools\\compare_music_weights.py --comfy acestep_v1.5_turbo.safetensors

Reads both files tensor by tensor (little memory) and reports which match.
"""
import argparse, os, sys, pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pydeps"))
import torch
from safetensors import safe_open

# where the models are: VSRS_MODELS_DIR, or a models folder beside this project
MODELS = os.environ.get("VSRS_MODELS_DIR") or str(pathlib.Path(__file__).resolve().parents[2] / "models")
ap = argparse.ArgumentParser()
ap.add_argument("--official", default=os.path.join(MODELS, "Ace-Step1.5", "acestep-v15-turbo", "model.safetensors"))
ap.add_argument("--comfy", required=True)
args = ap.parse_args()

a = safe_open(args.official, "pt")
b = safe_open(args.comfy, "pt")
ka, kb = list(a.keys()), list(b.keys())
print(f"official: {len(ka)} tensors, comfy: {len(kb)} tensors")
print("official sample keys:", ka[:3])
print("comfy sample keys:   ", kb[:3])

# find the prefix comfy adds (if any) by matching the first official key's tail
def strip(k):
    for p in ("model.diffusion_model.", "diffusion_model.", "model."):
        if k.startswith(p):
            return k[len(p):]
    return k

bmap = {strip(k): k for k in kb}
same = differ = missing = shape_bad = 0
worst = []
for k in ka:
    kk = strip(k)
    if kk not in bmap and k not in bmap:
        missing += 1
        if missing <= 5:
            print("  not in comfy file:", k)
        continue
    ta = a.get_tensor(k).float()
    tb = b.get_tensor(bmap.get(kk, bmap.get(k))).float()
    if ta.shape != tb.shape:
        shape_bad += 1
        if shape_bad <= 5:
            print(f"  shape differs: {k} {tuple(ta.shape)} vs {tuple(tb.shape)}")
        continue
    d = (ta - tb).abs().max().item()
    rel = d / (ta.abs().max().item() + 1e-12)
    if rel < 1e-2:
        same += 1
    else:
        differ += 1
        worst.append((rel, k))
worst.sort(reverse=True)
print(f"\nmatching: {same}, different: {differ}, shape differs: {shape_bad}, missing in comfy: {missing}")
for rel, k in worst[:10]:
    print(f"  differs: {k} (relative {rel:.3f})")
extra = [k for k in kb if strip(k) not in {strip(x) for x in ka}]
print(f"only in comfy file: {len(extra)}", extra[:5])
print("WEIGHTS MATCH" if differ == 0 and shape_bad == 0 else "WEIGHTS DIFFER")
