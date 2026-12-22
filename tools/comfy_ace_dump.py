"""Run ComfyUI's own ACE-Step 1.5 code outside the server (no planner) and save
everything it feeds the music model, so it can be compared with ours.

    python tools\\comfy_ace_dump.py COMFYUI_FOLDER

with ComfyUI's own Python. The four ACE-Step files are looked for in its models folder.

Writes reference/comfy_dump/*.npy and comfy_dump.wav.
"""
import os, sys, pathlib, json, wave

if len(sys.argv) != 2:
    sys.exit("usage: comfy_ace_dump.py COMFYUI_FOLDER")
COMFY = os.path.abspath(sys.argv[1])
OUT = pathlib.Path(__file__).resolve().parent.parent / "reference" / "comfy_dump"
OUT.mkdir(parents=True, exist_ok=True)
sys.argv = ["main.py"]
sys.path.insert(0, COMFY)
os.chdir(COMFY)

import numpy as np
import torch
import comfy.options
comfy.options.enable_args_parsing()
import comfy.sd, comfy.utils, comfy.sample, comfy.samplers, comfy.model_management
import comfy.ldm.ace.ace_step15 as ace

UNET = os.path.join(COMFY, "models", "unet", "acestep_v1.5_turbo.safetensors")
TE06 = os.path.join(COMFY, "models", "clip", "qwen_0.6b_ace15.safetensors.safetensors")
TE17 = os.path.join(COMFY, "models", "clip", "qwen_1.7b_ace15.safetensors.safetensors")
VAE = os.path.join(COMFY, "models", "vae", "ace_1.5_vae.safetensors.safetensors")
SECONDS, SEED = 60.0, 31
CAPTION = "gentle acoustic guitar ballad, warm and intimate, light percussion"

f32 = lambda t: np.ascontiguousarray(t.detach().float().cpu().numpy())
seen = {}
orig_prep = ace.AceStepConditionGenerationModel.prepare_condition
def prep(self, *a, **kw):
    r = orig_prep(self, *a, **kw)
    if "enc" not in seen:
        names = ["text_hidden", "text_mask", "lyric_hidden", "lyric_mask", "refer", "refer_order", "src", "chunk", "is_covers"]
        for n, v in zip(names, a):
            if torch.is_tensor(v):
                seen["in_" + n] = f32(v)
            else:
                seen["in_" + n] = np.array(str(v))
        seen["enc"], seen["ctx"] = f32(r[0]), f32(r[2])
    return r
ace.AceStepConditionGenerationModel.prepare_condition = prep
orig_fwd = ace.AceStepConditionGenerationModel.forward
def fwd(self, x, timestep, context, *a, **kw):
    y = orig_fwd(self, x, timestep, context, *a, **kw)
    if "vel_x" not in seen:
        seen["vel_x"], seen["vel_t"], seen["vel_out"] = f32(x), f32(timestep), f32(y)
    return y
ace.AceStepConditionGenerationModel.forward = fwd

model = comfy.sd.load_diffusion_model(UNET)
clip = comfy.sd.load_clip(ckpt_paths=[TE06, TE17], clip_type=comfy.sd.CLIPType.ACE)
vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE))

# ModelSamplingAuraFlow(shift=3)
import comfy.model_sampling as ms
class MS(ms.ModelSamplingDiscreteFlow, ms.CONST):
    pass
m = model.clone()
s = MS(model.model.model_config); s.set_parameters(shift=3.0, multiplier=1.0)
m.add_object_patch("model_sampling", s)

tokens = clip.tokenize(CAPTION, lyrics="[Instrumental]", bpm=120, duration=SECONDS, timesignature=4, language="en",
                       keyscale="C major", seed=SEED, generate_audio_codes=False, cfg_scale=2.0, temperature=0.85,
                       top_p=0.9, top_k=0, min_p=0.0)
ids = {k: [t[0] for t in v[0]] for k, v in tokens.items() if isinstance(v, list)}
(OUT / "token_ids.json").write_text(json.dumps({k: [int(i) if not torch.is_tensor(i) else int(i.item()) for i in v] for k, v in ids.items()}))
pos = clip.encode_from_tokens_scheduled(tokens)
neg = [[torch.zeros_like(c[0]), {k: (torch.zeros_like(v) if torch.is_tensor(v) else v) for k, v in c[1].items()}] for c in pos]

latent = torch.zeros([1, 64, int(SECONDS * 44100 / 1764)])
noise = comfy.sample.prepare_noise(latent, SEED)
np.save(OUT / "noise.npy", f32(noise))
samples = comfy.sample.sample(m, noise, 8, 1.0, "euler", "simple", pos, neg, latent, denoise=1.0, seed=SEED)
sig = comfy.samplers.calculate_sigmas(m.get_model_object("model_sampling"), "simple", 8)
np.save(OUT / "sigmas.npy", f32(sig))
np.save(OUT / "latents.npy", f32(samples))
for k, v in seen.items():
    np.save(OUT / f"{k}.npy", v)
audio = vae.decode(samples).movedim(-1, 1)[0] if vae.decode(samples).shape[-1] == 2 else vae.decode(samples)[0]
a = audio.float().cpu().numpy()
if a.shape[0] != 2:
    a = a.T
a = np.clip(a.T, -1, 1)
with wave.open(str(OUT / "comfy_dump.wav"), "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(48000)
    w.writeframes((a * 32767).astype("<i2").tobytes())
print("sigmas", [round(float(x), 4) for x in sig])
print({k: v.shape for k, v in seen.items()})
print("saved to", OUT)
