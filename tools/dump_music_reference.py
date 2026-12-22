"""Run the official ACE-Step 1.5 turbo model once (text-to-music, no LM planner)
and save what the Rust port is checked against.

    python tools\\dump_music_reference.py

Uses the vendored model code in tools/acestep_ref (MIT, ACE Studio / StepFun).
Writes reference/music/*.npy, meta.json and reference.wav. Then:
    powershell -ExecutionPolicy Bypass -File build-gpu.ps1 -CheckMusic
"""
import argparse, json, os, sys, types, pathlib, logging

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pydeps"))
sys.path.insert(0, str(HERE / "acestep_ref"))
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
_np_save = np.save
np.save = lambda f, a, *k, **kw: _np_save(f, np.ascontiguousarray(a), *k, **kw)
import torch
from transformers import AutoModel, AutoTokenizer  # noqa: E402

# stand-ins for packages only used by parts we don't run
if "loguru" not in sys.modules:
    try:
        import loguru  # noqa: F401
    except ImportError:
        m = types.ModuleType("loguru")
        m.logger = logging.getLogger("acestep")
        sys.modules["loguru"] = m
try:
    import vector_quantize_pytorch  # noqa: F401
except ImportError:
    m = types.ModuleType("vector_quantize_pytorch")

    class ResidualFSQ(torch.nn.Module):
        # Text-to-music runs the audio tokenizer but discards its output
        # (is_covers is False), so a pass-through is enough here.
        def __init__(self, **kw):
            super().__init__()

        def forward(self, x):
            return x, torch.zeros(x.shape[:-1] + (1,), dtype=torch.long, device=x.device)

    m.ResidualFSQ = ResidualFSQ
    sys.modules["vector_quantize_pytorch"] = m
try:
    import pytorch_wavelets  # noqa: F401
    HAVE_WAVELETS = True
except ImportError:
    HAVE_WAVELETS = False

from acestep.models.turbo.modeling_acestep_v15_turbo import AceStepConditionGenerationModel  # noqa: E402

# where the models are: VSRS_MODELS_DIR, or a models folder beside this project
MODELS = os.environ.get("VSRS_MODELS_DIR") or str(pathlib.Path(__file__).resolve().parents[2] / "models")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(MODELS, "Ace-Step1.5"))
ap.add_argument("--out", default=str(HERE.parent / "reference" / "music"))
ap.add_argument("--caption", default="calm lo-fi hip hop with warm piano, soft vinyl crackle and a relaxed drum groove")
ap.add_argument("--lyrics", default="[Instrumental]")
ap.add_argument("--language", default="unknown")
ap.add_argument("--seconds", type=float, default=10.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--chunk", type=float, default=1.0, help="chunk mask value: 1.0 works (ComfyUI); the official script's 2.0 gives noise")
args = ap.parse_args()

out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dt = torch.bfloat16 if dev == "cuda" else torch.float32
root = pathlib.Path(args.model)
dit_dir = root / "acestep-v15-turbo"
f32 = lambda t: t.detach().float().cpu().numpy()

model = AceStepConditionGenerationModel.from_pretrained(str(dit_dir), torch_dtype=dt).to(dev).eval()
# the real FSQ quantizer works in f32; keep it there and hand bf16 back to the model
_q = model.tokenizer.quantizer.float()
_q.register_forward_hook(lambda m, i, o: tuple(x.to(dt) if torch.is_tensor(x) and x.is_floating_point() else x for x in o) if isinstance(o, tuple) else o.to(dt))
_q.register_forward_pre_hook(lambda m, i: tuple(x.float() if torch.is_tensor(x) and x.is_floating_point() else x for x in i))
tok = AutoTokenizer.from_pretrained(str(root / "Qwen3-Embedding-0.6B"))
te = AutoModel.from_pretrained(str(root / "Qwen3-Embedding-0.6B"), torch_dtype=dt).to(dev).eval()
silence = torch.load(str(dit_dir / "silence_latent.pt"), weights_only=True).transpose(1, 2).to(dev).to(dt)

metas = f"- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: {int(args.seconds)} seconds\n"
text_prompt = (
    "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n"
    f"# Caption\n{args.caption}\n\n# Metas\n{metas}<|endoftext|>\n"
)
lyrics_text = f"# Languages\n{args.language}\n\n# Lyric\n{args.lyrics}<|endoftext|>"
ti = tok(text_prompt, padding="longest", truncation=True, max_length=256, return_tensors="pt")
li = tok(lyrics_text, padding="longest", truncation=True, max_length=2048, return_tensors="pt")
text_ids, lyric_ids = ti.input_ids.to(dev), li.input_ids.to(dev)
T = max(128, int(args.seconds * 48000) // 1920)

with torch.inference_mode():
    text_h = te(input_ids=text_ids).last_hidden_state.to(dt)
    lyric_h = te.embed_tokens(lyric_ids).to(dt)
    refer = silence[:, :750, :]
    src = silence[:, :T, :]
    chunk = torch.full((1, T, 64), args.chunk, device=dev, dtype=dt)
    seen = {}
    orig_prep = model.prepare_condition
    def prepare_condition(**kw):
        r = orig_prep(**kw)
        seen["enc"], seen["ctx"] = f32(r[0]), f32(r[2])
        return r
    model.prepare_condition = prepare_condition
    orig_noise = model.prepare_noise
    def prepare_noise(ctx, seed=None):
        n = orig_noise(ctx, seed)
        seen["noise"] = f32(n)
        return n
    model.prepare_noise = prepare_noise
    dec = model.decoder
    orig_fwd = dec.forward
    def dec_forward(*a, **kw):
        y = orig_fwd(*a, **kw)
        if "vel_x" not in seen:
            seen["vel_x"] = f32(kw["hidden_states"])
            seen["vel_t"] = float(kw["timestep"][0].float())
            seen["vel_out"] = f32(y[0])
        return y
    dec.forward = dec_forward
    res = model.generate_audio(
        text_hidden_states=text_h, text_attention_mask=ti.attention_mask.to(dev).bool(),
        lyric_hidden_states=lyric_h, lyric_attention_mask=li.attention_mask.to(dev).bool(),
        refer_audio_acoustic_hidden_states_packed=refer, refer_audio_order_mask=torch.tensor([0], device=dev),
        src_latents=src, chunk_masks=chunk, is_covers=torch.tensor([False], device=dev),
        silence_latent=silence, seed=args.seed, infer_steps=8, shift=3.0, dcw_enabled=HAVE_WAVELETS,
    )
    lat = res["target_latents"]
    del model, te, dec, orig_fwd, res
    import gc; gc.collect()
    torch.cuda.empty_cache()
    from diffusers import AutoencoderOobleck
    vae = AutoencoderOobleck.from_pretrained(str(root / "vae")).to(dev).float().eval()
    # decode in overlapping pieces so long music fits in graphics memory
    z = lat.transpose(1, 2).float()
    n, chunk, margin, hop = z.shape[2], 256, 32, 1920
    parts, a0 = [], 0
    while a0 < n:
        b0 = min(a0 + chunk, n)
        wa, wb = max(0, a0 - margin), min(n, b0 + margin)
        y = vae.decode(z[:, :, wa:wb]).sample
        parts.append(y[:, :, (a0 - wa) * hop:(b0 - wa) * hop].cpu())
        del y; torch.cuda.empty_cache()
        a0 = b0
    audio = torch.cat(parts, 2)

np.save(out / "text_ids.npy", text_ids[0].cpu().numpy().astype(np.int64))
np.save(out / "lyric_ids.npy", lyric_ids[0].cpu().numpy().astype(np.int64))
np.save(out / "text_h.npy", f32(text_h[0]))
np.save(out / "lyric_h.npy", f32(lyric_h[0]))
for k in ("enc", "ctx", "noise", "vel_x", "vel_out"):
    np.save(out / f"{k}.npy", seen[k])
np.save(out / "latents.npy", f32(lat))
np.save(out / "audio.npy", f32(audio[0]))
meta = {"caption": args.caption, "lyrics": args.lyrics, "language": args.language, "seconds": args.seconds,
        "seed": args.seed, "frames": T, "vel_t": seen["vel_t"], "dcw": HAVE_WAVELETS}
(out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
a = np.clip(f32(audio[0]).T, -1, 1)
import wave
with wave.open(str(out / ("reference.wav" if args.chunk == 1.0 else f"reference_chunk{args.chunk:g}.wav")), "wb") as w:
    w.setnchannels(a.shape[1]); w.setsampwidth(2); w.setframerate(48000)
    w.writeframes((a * 32767).astype("<i2").tobytes())
print(f"saved to {out}: {T} frames, dcw={'on' if HAVE_WAVELETS else 'off (pytorch_wavelets not installed)'}")
