"""Queue ACE-Step 1.5 in the running ComfyUI (split files) and wait for the audio.

    python tools/comfy_ace_run.py --comfy path/to/ComfyUI --seconds 60 --caption "..." [--no-codes] [--bpm 90 --key "D major"]
"""
import argparse, json, time, urllib.request, pathlib, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8999")
ap.add_argument("--comfy", required=True, help="ComfyUI folder")
ap.add_argument("--caption", default="gentle acoustic guitar ballad, warm and intimate, light percussion")
ap.add_argument("--lyrics", default="[Instrumental]")
ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--bpm", type=int, default=120)
ap.add_argument("--key", default="C major")
ap.add_argument("--tsig", default="4")
ap.add_argument("--language", default="en")
ap.add_argument("--seed", type=int, default=31)
ap.add_argument("--no-codes", action="store_true")
ap.add_argument("--name", default="comfy")
args = ap.parse_args()

p = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "unet\\acestep_v1.5_turbo.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": "qwen_0.6b_ace15.safetensors.safetensors",
          "clip_name2": "qwen_1.7b_ace15.safetensors.safetensors", "type": "ace", "device": "default"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ace_1.5_vae.safetensors.safetensors"}},
    "4": {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": args.seconds, "batch_size": 1}},
    "5": {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {
        "clip": ["2", 0], "tags": args.caption, "lyrics": args.lyrics, "seed": args.seed, "bpm": args.bpm,
        "duration": args.seconds, "timesignature": args.tsig, "language": args.language, "keyscale": args.key,
        "generate_audio_codes": not args.no_codes, "cfg_scale": 2.0, "temperature": 0.85, "top_p": 0.9, "top_k": 0, "min_p": 0.0}},
    "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
    "7": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}},
    "8": {"class_type": "KSampler", "inputs": {"model": ["7", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["4", 0],
          "seed": args.seed, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
    "9": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
    "10": {"class_type": "SaveAudio", "inputs": {"audio": ["9", 0], "filename_prefix": f"audio/vsrs_{args.name}"}},
}
req = urllib.request.Request(args.url + "/prompt", data=json.dumps({"prompt": p}).encode(), headers={"Content-Type": "application/json"})
try:
    pid = json.load(urllib.request.urlopen(req))["prompt_id"]
except urllib.error.HTTPError as e:
    raise SystemExit(e.read().decode())
print("queued", pid)
t0 = time.time()
while True:
    time.sleep(2)
    h = json.load(urllib.request.urlopen(f"{args.url}/history/{pid}"))
    if pid in h:
        st = h[pid].get("status", {})
        if st.get("status_str") == "error":
            raise SystemExit(json.dumps(st, indent=1)[:3000])
        outs = h[pid]["outputs"]
        if outs:
            break
    if time.time() - t0 > 900:
        raise SystemExit("timed out")
f = outs["10"]["audio"][0]
src = pathlib.Path(args.comfy) / "output" / f["subfolder"] / f["filename"]
dst_dir = pathlib.Path(__file__).resolve().parent.parent / "reference" / "comfy"
dst_dir.mkdir(parents=True, exist_ok=True)
dst = dst_dir / f"{args.name}{src.suffix}"
shutil.copy(src, dst)
print(f"done in {time.time() - t0:.0f} s -> {dst}")
