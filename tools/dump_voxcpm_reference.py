"""Run the official VoxCPM2 code once and save what the Rust port is checked against.

    python tools\\dump_voxcpm_reference.py --ref path\\to\\voice.wav --ref-text "its transcript"

Uses the vendored code in tools/voxcpm_ref (Apache-2.0, OpenBMB). Writes
reference/voxcpm/*.npy, meta.json and reference.wav. Then run
    powershell -ExecutionPolicy Bypass -File build-gpu.ps1 -CheckVoxcpm
"""
import argparse, json, os, sys, types, pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pydeps"))
sys.path.insert(0, str(HERE / "voxcpm_ref"))
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
_np_save = np.save
np.save = lambda f, a, *k, **kw: _np_save(f, np.ascontiguousarray(a), *k, **kw)
import torch
# import transformers before any librosa stand-in, so it never sees the stub
from transformers import LlamaTokenizerFast  # noqa: F401

# librosa is only used to load and resample the reference; stand in if missing
try:
    import librosa  # noqa: F401
except ImportError:
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd

    def _load(path, sr=None, mono=True):
        x, r = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(axis=1) if mono else x.T
        if sr and sr != r:
            g = gcd(sr, r)
            x = resample_poly(x, sr // g, r // g).astype(np.float32)
            r = sr
        return x, r

    import importlib.machinery
    librosa = types.ModuleType("librosa")
    librosa.__spec__ = importlib.machinery.ModuleSpec("librosa", None)
    librosa.load = _load
    librosa.effects = types.SimpleNamespace(trim=None)
    sys.modules["librosa"] = librosa

from voxcpm.model.voxcpm2 import VoxCPM2Model  # noqa: E402

# where the models are: VSRS_MODELS_DIR, or a models folder beside this project
MODELS = os.environ.get("VSRS_MODELS_DIR") or str(pathlib.Path(__file__).resolve().parents[2] / "models")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(MODELS, "VoxCPM2"))
ap.add_argument("--out", default=str(HERE.parent / "reference" / "voxcpm"))
ap.add_argument("--voice", default="", help="name of a saved app voice (default: the first one); used when --ref is not given")
ap.add_argument("--ref", default="", help="reference recording of the voice")
ap.add_argument("--ref-text", default=None, help="exact transcript of the reference (enables continuation cloning)")
ap.add_argument("--text", default="Pagi itu langit masih kelabu ketika aku membuka jendela. Angin membawa aroma tanah basah.")
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--cfg", type=float, default=2.0)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

if not args.ref:
    # use a voice saved in the app (%APPDATA%\voxatelier\voices, or the folder of its old name)
    data = pathlib.Path(os.environ.get("APPDATA", pathlib.Path.home() / ".config"))
    vdir = next((d for d in (data / "voxatelier" / "voices", data / "VoiceStudio-rs" / "voices") if d.is_dir()), data / "voxatelier" / "voices")
    voices = []
    for d in sorted(vdir.glob("*")):
        try:
            v = json.loads((d / "voice.json").read_text(encoding="utf-8"))
            voices.append((v, d))
        except Exception:
            pass
    if args.voice:
        voices = [x for x in voices if x[0].get("name", "").lower() == args.voice.lower()]
    if not voices:
        sys.exit(f"no saved voice found in {vdir}; pass --ref and --ref-text")
    v, d = voices[0]
    args.ref = str(d / v.get("audio_file", "reference.wav"))
    if args.ref_text is None:
        args.ref_text = v.get("transcript", "")
    print(f"voice: {v.get('name')} ({args.ref})")
if args.ref_text is None:
    args.ref_text = ""

out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {dev}")
model = VoxCPM2Model.from_local(args.model, optimize=False, device=dev)
model.eval()
f32 = lambda t: t.detach().float().cpu().numpy()

# 1. tokens
ids = model.text_tokenizer(args.text)
# 2. reference encodings (and the exact 16 kHz audio used)
ref16, _ = librosa.load(args.ref, sr=model._encode_sample_rate, mono=True)
np.save(out / "ref16k.npy", ref16.astype(np.float32))
with torch.no_grad():
    ref_feat = model._encode_wav(args.ref, padding_mode="right")
    prompt_feat = model._encode_wav(args.ref, padding_mode="left")
np.save(out / "ref_feat.npy", f32(ref_feat))
np.save(out / "prompt_feat.npy", f32(prompt_feat))

# 3. hooks on the generation
seen = {"inputs": None, "vel": None, "dec_in": None, "dec_out": None}
orig_inf = model._inference
def _inference(text, text_mask, feat, feat_mask, *a, **kw):
    if seen["inputs"] is None:
        seen["inputs"] = (text.clone(), text_mask.clone(), feat.clone(), feat_mask.clone())
    return orig_inf(text, text_mask, feat, feat_mask, *a, **kw)
model._inference = _inference

est = model.feat_decoder.estimator
orig_est = est.forward
def est_forward(x, mu, t, cond, dt):
    y = orig_est(x, mu, t, cond, dt)
    if seen["vel"] is None and x.shape[0] == 2:
        seen["vel"] = [f32(v) for v in (x, mu, t, cond, dt, y)]
    return y
est.forward = est_forward

vae = model.audio_vae
orig_dec = vae.decode
def vae_decode(z, *a, **kw):
    y = orig_dec(z, *a, **kw)
    seen["dec_in"], seen["dec_out"] = f32(z), f32(y)
    return y
vae.decode = vae_decode

cache = model.build_prompt_cache(
    prompt_text=args.ref_text or None,
    prompt_wav_path=args.ref if args.ref_text else None,
    reference_wav_path=args.ref,
)
with torch.no_grad():
    wav, _, gen_feat = model.generate_with_prompt_cache(
        target_text=args.text, prompt_cache=cache, inference_timesteps=args.steps,
        cfg_value=args.cfg, retry_badcase=False, seed=args.seed,
    )

text, text_mask, feat, feat_mask = seen["inputs"]
np.save(out / "in_tokens.npy", text[0].cpu().numpy().astype(np.int64))
np.save(out / "in_text_mask.npy", f32(text_mask[0]))
np.save(out / "in_audio_mask.npy", f32(feat_mask[0]))
np.save(out / "in_feats.npy", f32(feat[0]))

# 4. prefill outputs with the official modules (same steps as _inference)
with torch.no_grad():
    fe = model.enc_to_lm_proj(model.feat_encoder(feat))
    te = model.base_lm.embed_tokens(text)
    tm, am = text_mask.unsqueeze(-1), feat_mask.unsqueeze(-1)
    comb = tm * te + am * fe
    enc, _ = model.base_lm(inputs_embeds=comb, is_causal=True)
    enc = model.fsq_layer(enc) * am + enc * tm
    res, _ = model.residual_lm(inputs_embeds=model.fusion_concat_proj(torch.cat((enc, am * fe), dim=-1)), is_causal=True)
    np.save(out / "loc_enc.npy", f32(fe[0]))
    np.save(out / "prefill_enc.npy", f32(enc[0]))
    np.save(out / "prefill_res.npy", f32(res[0]))

for name, v in zip(("x", "mu", "t", "cond", "dt", "out"), seen["vel"]):
    np.save(out / f"vel_{name}.npy", v)
np.save(out / "dec_in.npy", seen["dec_in"])
np.save(out / "dec_out.npy", seen["dec_out"])
audio = wav.squeeze().float().cpu().numpy()
np.save(out / "audio.npy", audio)
meta = {"text": args.text, "ref_text": args.ref_text, "ids": list(map(int, ids)), "steps": args.steps,
        "cfg": args.cfg, "seed": args.seed, "patches": int(gen_feat.shape[0]), "sample_rate": int(model.sample_rate)}
(out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
import wave
a = np.clip(audio, -1, 1)
with wave.open(str(out / "reference.wav"), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(model.sample_rate)
    w.writeframes((a * 32767).astype("<i2").tobytes())
print(f"saved to {out}: {len(ids)} tokens, {gen_feat.shape[0]} patches, {len(audio) / model.sample_rate:.2f} s")
