"""Run the official MOSS-SoundEffect v2 pipeline once and save what the Rust
port must match: token ids, prompt features, noise, the first velocity, the
final latents and the audio.

    python tools\\dump_sfx_reference.py

First time only, install the few extra packages next to this script (this
does not touch VoiceStudio's own packages):

    python -m pip install --no-deps --target tools\\pydeps diffusers einops ftfy wcwidth importlib_metadata zipp

The reference code in tools/moss_sfx_ref is OpenMOSS's (Apache-2.0).
"""
import argparse, json, os, sys, types, pathlib

HERE = pathlib.Path(__file__).resolve().parent
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # plain eager PyTorch, no compiling
sys.path.insert(0, str(HERE / "pydeps"))
sys.path.insert(0, str(HERE))

import numpy as np
_np_save = np.save
np.save = lambda f, a, *k, **kw: _np_save(f, np.ascontiguousarray(a), *k, **kw)
import torch

# audiotools is only used to load the VAE checkpoint: a small stand-in.
at = types.ModuleType("audiotools")
at_ml = types.ModuleType("audiotools.ml")

class BaseModel(torch.nn.Module):
    @classmethod
    def load(cls, location, *args, strict=False, **kwargs):
        ckpt = torch.load(location, map_location="cpu", weights_only=False)
        kw = dict(ckpt["metadata"]["kwargs"]); kw.update(kwargs)
        model = cls(*args, **kw)
        model.load_state_dict(ckpt["state_dict"], strict=strict)
        model.metadata = ckpt["metadata"]
        return model

class AudioSignal:  # never used for generation
    pass

at_ml.BaseModel = BaseModel
at.ml = at_ml
at.AudioSignal = AudioSignal
sys.modules["audiotools"] = at
sys.modules["audiotools.ml"] = at_ml

from moss_sfx_ref import MossSoundEffectPipeline  # noqa: E402

# where the models are: VSRS_MODELS_DIR, or a models folder beside this project
MODELS = os.environ.get("VSRS_MODELS_DIR") or str(pathlib.Path(__file__).resolve().parents[2] / "models")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(MODELS, "MOSS-SoundEffect-v2.0"))
ap.add_argument("--out", default=str(HERE.parent / "reference" / "sfx"))
ap.add_argument("--prompt", default="Heavy rain falling on a tin roof, with distant thunder.")
ap.add_argument("--seconds", type=float, default=5.0)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--cfg", type=float, default=4.0)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {dev}")

pipe = MossSoundEffectPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16, device=dev)
eng = pipe.engine

# record what the pipeline computes
seen = {"ctx": [], "vel": [], "noise": None}
orig_encode = eng.prompter.encode_prompt
def encode_prompt(prompt, positive=True, device="cuda"):
    emb = orig_encode(prompt, positive=positive, device=device)
    seen["ctx"].append((prompt, emb.detach().float().cpu().numpy()))
    if len(seen["ctx"]) == 2 and dev == "cuda":
        # Both prompts are encoded: move the text encoder off the GPU so the
        # DiT and VAE fit on a 12 GB card.
        eng.text_encoder.to("cpu")
        torch.cuda.empty_cache()
        print("  text encoder moved to CPU to free GPU memory")
    return emb
eng.prompter.encode_prompt = encode_prompt

orig_noise = eng.generate_noise
def generate_noise(shape, **kw):
    n = orig_noise(shape, **kw)
    seen["noise"] = n.detach().float().cpu().numpy()
    return n
eng.generate_noise = generate_noise

orig_fn = eng.model_fn
def model_fn(*a, **kw):
    y = orig_fn(*a, **kw)
    if len(seen["vel"]) < 2:
        seen["vel"].append(y.detach().float().cpu().numpy())
    return y
eng.model_fn = model_fn

orig_decode = eng.vae.decode
def vae_decode(z, *a, **kw):
    if dev == "cuda" and next(eng.dit.parameters()).is_cuda:
        # Denoising is done: free the DiT's GPU memory for the VAE decode.
        eng.dit.to("cpu")
        torch.cuda.empty_cache()
        print("  DiT moved to CPU to free GPU memory for decoding")
    return orig_decode(z, *a, **kw)
eng.vae.decode = vae_decode

orig_step = eng.scheduler.step
latents_box = {}
def step(model_output, timestep, sample, **kw):
    r = orig_step(model_output, timestep, sample, **kw)
    latents_box["x"] = r
    return r
eng.scheduler.step = step

with torch.no_grad():
    audio = pipe(prompt=args.prompt, seconds=args.seconds, num_inference_steps=args.steps,
                 cfg_scale=args.cfg, seed=args.seed)

full = f"{args.prompt.strip()} duration: {round(args.seconds, 1):.1f}s"
tok = eng.prompter.tokenizer
ids, mask = tok(full, return_mask=True, add_special_tokens=True)
n = int(mask.sum())
np.save(out / "noise.npy", seen["noise"])
np.save(out / "ctx_pos.npy", seen["ctx"][0][1][0, :n])
np.save(out / "ctx_neg.npy", seen["ctx"][1][1][0])
np.save(out / "vel_pos0.npy", seen["vel"][0])
np.save(out / "vel_neg0.npy", seen["vel"][1])
np.save(out / "latents.npy", latents_box["x"].detach().float().cpu().numpy())
np.save(out / "audio.npy", audio.detach().float().cpu().numpy()[0, 0])
meta = {"prompt": args.prompt, "full_prompt": full, "seconds": args.seconds, "steps": args.steps,
        "cfg": args.cfg, "seed": args.seed, "ids": ids[0, :n].tolist(),
        "timesteps": [float(t) for t in eng.scheduler.timesteps],
        "sample_rate": pipe.sample_rate, "vae_hop": int(eng.vae.hop_length),
        "vae_kwargs": getattr(eng.vae, "metadata", {}).get("kwargs", {})}
(out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
try:
    import soundfile as sf
    sf.write(str(out / "reference.wav"), np.load(out / "audio.npy"), pipe.sample_rate)
except Exception:
    import wave
    a = np.clip(np.load(out / "audio.npy"), -1, 1)
    with wave.open(str(out / "reference.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(pipe.sample_rate)
        w.writeframes((a * 32767).astype("<i2").tobytes())
# Safety net for the Rust app: the same VAE weights as plain safetensors, in
# case candle can't read the .pth pickle. The app prefers this file if present.
try:
    from safetensors.torch import save_file
    sd = {k: v.detach().float().contiguous().cpu() for k, v in eng.vae.state_dict().items()}
    vae_st = pathlib.Path(args.model) / "vae" / "vae_128d_48k.safetensors"
    if not vae_st.exists():
        save_file(sd, str(vae_st))
        print(f"wrote {vae_st}")
except Exception as e:
    print(f"(could not write VAE safetensors: {e})")
print(f"saved to {out}")
print(f"tokens {n}, noise {seen['noise'].shape}, latents {latents_box['x'].shape}, audio {audio.shape}")
print("now run:  cargo run --release -p vs-sfx --features cuda --example check_sfx")
