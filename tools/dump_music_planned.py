"""Run the official ACE-Step 1.5 pipeline WITH its planner (the 5Hz LM), the
way the official app does by default, so we can hear what it adds.

    python tools\\dump_music_planned.py --seconds 60 --caption "..."

1. The planner (acestep-5Hz-lm-1.7B) writes a detailed caption, bpm, key,
   time signature, language and the song's outline as audio codes (5 a second).
2. The planner is freed, then the music model turns that plan into audio.

Writes reference/music_planned/: plan.json (everything the planner made),
reference.wav, and the .npy files the Rust port will be checked against.
Uses the vendored official code in tools/acestep_ref (MIT, ACE Studio / StepFun).
"""
import argparse, gc, json, os, sys, pathlib, time, wave

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pydeps"))
sys.path.insert(0, str(HERE / "acestep_ref"))
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import torch
import transformers  # noqa: F401  (import before the acestep code, as in the other tools)

# where the models are: VSRS_MODELS_DIR, or a models folder beside this project
MODELS = os.environ.get("VSRS_MODELS_DIR") or str(pathlib.Path(__file__).resolve().parents[2] / "models")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(MODELS, "Ace-Step1.5"))
ap.add_argument("--lm", default="acestep-5Hz-lm-1.7B")
ap.add_argument("--out", default=str(HERE.parent / "reference" / "music_planned"))
ap.add_argument("--caption", default="gentle acoustic guitar ballad, warm and intimate, light percussion")
ap.add_argument("--lyrics", default="")
ap.add_argument("--seconds", type=float, default=60.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--fp32", action="store_true", help="run the music model in full float32 (slower, more memory)")
ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"], help="attention implementation")
ap.add_argument("--replan", action="store_true", help="run the planner again even if a matching plan.json exists")
args = ap.parse_args()

out = pathlib.Path(args.out)
out.mkdir(parents=True, exist_ok=True)
root = pathlib.Path(args.model)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dt = torch.bfloat16 if dev == "cuda" else torch.float32
f32 = lambda t: np.ascontiguousarray(t.detach().float().cpu().numpy())
lyrics = args.lyrics.strip() or "[Instrumental]"

def free():
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()

# ---------------------------------------------------------------- 1. planner
import re  # noqa: E402

plan_file = out / "plan.json"
old = json.loads(plan_file.read_text(encoding="utf-8")) if plan_file.exists() else None
if old and not args.replan and old.get("user_caption") == args.caption and old.get("seconds") == args.seconds and old.get("lyrics") == lyrics:
    plan = old
    print("reusing the saved plan (add --replan for a new one)")
else:
    plan = None

if plan is None:
  from acestep.llm_inference import LLMHandler  # noqa: E402

  torch.manual_seed(args.seed)
  llm = LLMHandler()
  status, ok = llm.initialize(checkpoint_dir=str(root), lm_model_path=args.lm, backend="pt", device=dev)
  if not ok:
      sys.exit(f"planner failed to load: {status}")
  t0 = time.time()
  res = llm.generate_with_stop_condition(
      caption=args.caption, lyrics=lyrics, infer_type="llm_dit",
      temperature=0.85, cfg_scale=2.0, negative_prompt="NO USER INPUT", top_k=None, top_p=0.9,
      target_duration=args.seconds, user_metadata={"duration": int(args.seconds)},
      use_cot_caption=True, use_cot_language=True, use_cot_metas=True, use_constrained_decoding=True,
  )
  if not res.get("success"):
      sys.exit(f"planner failed: {res.get('error')}")
  meta, codes_str = res["metadata"], res["audio_codes"]
  plan_time = time.time() - t0
  llm.unload()
  del llm
  free()

  codes = [max(0, min(63999, int(x))) for x in re.findall(r"<\|audio_code_(\d+)\|>", codes_str)]
  caption = meta.get("caption") or args.caption
  language = meta.get("vocal_language") or meta.get("language") or "unknown"
  bpm = meta.get("bpm") or "N/A"
  key = meta.get("keyscale") or "N/A"
  tsig = meta.get("timesignature") or "N/A"
  plan = {"user_caption": args.caption, "caption": caption, "bpm": bpm, "keyscale": key, "timesignature": tsig,
          "language": language, "lyrics": lyrics, "seconds": args.seconds, "codes": codes,
          "planner_seconds": round(plan_time, 1), "planner_metadata": {k: str(v) for k, v in meta.items()}}
  (out / "plan.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")
  print(f"planner: {len(codes)} codes ({len(codes) / 5:.0f} s) in {plan_time:.0f} s")
codes, caption, language = plan["codes"], plan["caption"], plan["language"]
bpm, key, tsig = plan["bpm"], plan["keyscale"], plan["timesignature"]
print(f"  caption: {caption}")
print(f"  bpm {bpm}, key {key}, time {tsig}, language {language}")

# ---------------------------------------------------------------- 2. music
from acestep.models.turbo.modeling_acestep_v15_turbo import AceStepConditionGenerationModel  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

dit_dir = root / "acestep-v15-turbo"
if args.fp32:
    dt = torch.float32
tok = AutoTokenizer.from_pretrained(str(root / "Qwen3-Embedding-0.6B"))
te = AutoModel.from_pretrained(str(root / "Qwen3-Embedding-0.6B"), torch_dtype=dt).to(dev).eval()
silence = torch.load(str(dit_dir / "silence_latent.pt"), weights_only=True).transpose(1, 2).to(dev).to(dt)

dur = f"{int(args.seconds)} seconds"
metas = f"- bpm: {bpm}\n- timesignature: {tsig}\n- keyscale: {key}\n- duration: {dur}\n"
text_prompt = (
    "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n"
    f"# Caption\n{caption}\n\n# Metas\n{metas}<|endoftext|>\n"
)
lyrics_text = f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>"
ti = tok(text_prompt, padding="longest", truncation=True, max_length=256, return_tensors="pt")
li = tok(lyrics_text, padding="longest", truncation=True, max_length=2048, return_tensors="pt")
T = max(128, int(args.seconds * 48000) // 1920)

with torch.inference_mode():
    text_h = te(input_ids=ti.input_ids.to(dev)).last_hidden_state.to(dt)
    lyric_h = te.embed_tokens(li.input_ids.to(dev)).to(dt)
    del te
    free()
    # load the music model only after the text encoder is gone (room for --fp32)
    model = AceStepConditionGenerationModel.from_pretrained(str(dit_dir), torch_dtype=dt, attn_implementation=args.attn).to(dev).to(dt).eval()
    model.config._attn_implementation = args.attn
    print(f"music model: {dt}, attention {args.attn}, torch {torch.__version__}")
    # planner codes -> 25 Hz hints, padded with silence like the official handler
    idx = torch.tensor(codes, device=dev, dtype=torch.long).view(1, -1, 1)
    quant = model.tokenizer.quantizer.float()  # its codes come out in f32
    q = quant.get_output_from_indices(idx).to(dt)
    hints = model.detokenizer(q)
    if hints.shape[1] < T:
        hints = torch.cat([hints, silence[:, : T - hints.shape[1], :]], 1)
    hints = hints[:, :T, :]
    chunk = torch.full((1, T, 64), 1.0, device=dev, dtype=dt)
    res = model.generate_audio(
        text_hidden_states=text_h, text_attention_mask=ti.attention_mask.to(dev).bool(),
        lyric_hidden_states=lyric_h, lyric_attention_mask=li.attention_mask.to(dev).bool(),
        refer_audio_acoustic_hidden_states_packed=silence[:, :750, :], refer_audio_order_mask=torch.tensor([0], device=dev),
        src_latents=silence[:, :T, :], chunk_masks=chunk, is_covers=torch.tensor([True], device=dev),
        silence_latent=silence, precomputed_lm_hints_25Hz=hints,
        seed=args.seed, infer_steps=8, shift=3.0, dcw_enabled=True,
    )
    lat = res["target_latents"]
    np.save(out / "codes.npy", np.array(codes, dtype=np.int64))
    np.save(out / "hints.npy", f32(hints[0]))
    np.save(out / "latents.npy", f32(lat))
    del model, res
    free()
    from diffusers import AutoencoderOobleck
    vae = AutoencoderOobleck.from_pretrained(str(root / "vae")).to(dev).float().eval()
    z = lat.transpose(1, 2).float()
    n, step, margin, hop = z.shape[2], 256, 32, 1920
    parts, a0 = [], 0
    while a0 < n:
        b0 = min(a0 + step, n)
        wa, wb = max(0, a0 - margin), min(n, b0 + margin)
        y = vae.decode(z[:, :, wa:wb]).sample
        parts.append(y[:, :, (a0 - wa) * hop:(b0 - wa) * hop].cpu())
        del y
        free()
        a0 = b0
    audio = torch.cat(parts, 2)[0].float().numpy()

# the official app normalizes every track to -1 dB peak
peak = float(np.abs(audio).max())
if peak > 1e-6:
    audio = audio * (10 ** (-1 / 20) / peak)
a = np.clip(audio.T, -1, 1)
name = "reference" + ("_fp32" if args.fp32 else "") + ("_eager" if args.attn == "eager" else "") + ".wav"
with wave.open(str(out / name), "wb") as w:
    w.setnchannels(a.shape[1]); w.setsampwidth(2); w.setframerate(48000)
    w.writeframes((a * 32767).astype("<i2").tobytes())
print(f"saved to {out}: {name} ({args.seconds:.0f} s)")
