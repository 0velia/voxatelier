"""Write crates/vs-download/src/models.json: the files the app loads from each
model's official repository, at a pinned commit, with sizes and SHA-256.

    python3 tools/make_model_manifest.py MODELS_FOLDER

Sizes and hashes come from Hugging Face. It gives a SHA-256 only for large files,
so small ones are hashed from MODELS_FOLDER after checking them against their git
hash. Large files found there are checked too.
"""
import hashlib, json, pathlib, sys, urllib.request

MODELS = [
    dict(id="omnivoice", name="OmniVoice", repo="k2-fsa/OmniVoice", commit="3fc979d1cd72492cd679c5ac2611e0d7ac047ba1", folder="OmniVoice",
         files="config.json tokenizer.json model.safetensors audio_tokenizer/config.json audio_tokenizer/model.safetensors audio_tokenizer/LICENSE",
         licence="CC-BY-NC: non-commercial use only. Its audio tokenizer is under the Boson Higgs Audio 2 Community License",
         non_commercial=True, instead={}),
    dict(id="voxcpm2", name="VoxCPM2", repo="openbmb/VoxCPM2", commit="7936080b41163874f38610f46f438e2c0757f9fd", folder="VoxCPM2",
         files="config.json tokenizer.json audiovae.pth model.safetensors",
         licence="Apache 2.0", non_commercial=False, instead={"audiovae.pth": "audiovae.safetensors"}),
    dict(id="music", name="ACE-Step 1.5", repo="ACE-Step/Ace-Step1.5", commit="19671f406d603126926c1b7e2adc169acbcade22", folder="Ace-Step1.5",
         files="acestep-v15-turbo/config.json acestep-v15-turbo/silence_latent.pt acestep-v15-turbo/model.safetensors vae/config.json "
               "vae/diffusion_pytorch_model.safetensors Qwen3-Embedding-0.6B/config.json Qwen3-Embedding-0.6B/tokenizer.json "
               "Qwen3-Embedding-0.6B/model.safetensors acestep-5Hz-lm-1.7B/config.json acestep-5Hz-lm-1.7B/model.safetensors",
         licence="MIT", non_commercial=False, instead={}),
    dict(id="sfx", name="MOSS-SoundEffect v2", repo="OpenMOSS-Team/MOSS-SoundEffect-v2.0", commit="517659da401f2702565ddafda9379efc7ccfc6ab",
         folder="MOSS-SoundEffect-v2.0",
         files="model_index.json scheduler/scheduler_config.json transformer/config.json transformer/diffusion_pytorch_model.safetensors "
               "text_encoder/config.json text_encoder/model-00001-of-00002.safetensors text_encoder/model-00002-of-00002.safetensors "
               "tokenizer/tokenizer.json vae/vae_128d_48k.pth",
         licence="Apache 2.0", non_commercial=False, instead={"vae/vae_128d_48k.pth": "vae/vae_128d_48k.safetensors"}),
    dict(id="whisper", name="Whisper large-v3-turbo", repo="openai/whisper-large-v3-turbo", commit="41f01f3fe87f28c78e2fbf8b568835947dd65ed9", folder="whisper-large-v3-turbo",
         files="config.json generation_config.json tokenizer.json model.safetensors",
         licence="MIT", non_commercial=False, instead={}),
]


def digest(path, kind, prefix=b""):
    h = hashlib.new(kind, prefix)
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


root = pathlib.Path(sys.argv[1])
out = []
for m in MODELS:
    url = f"https://huggingface.co/api/models/{m['repo']}/revision/{m['commit']}?blobs=true"
    info = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "model-manifest"}), timeout=60))
    assert info["sha"] == m["commit"] and not info.get("gated"), m["repo"]
    remote = {s["rfilename"]: s for s in info["siblings"]}
    local = [root / m["folder"], root / f"models--{m['repo'].replace('/', '--')}/snapshots/{m['commit']}"]
    files = []
    for f in m["files"].split():
        r = remote[f]
        here = next((d / f for d in local if (d / f).is_file()), None)
        if r.get("lfs"):
            sha = r["lfs"]["sha256"]
            note = "not here" if here is None else "matches" if digest(here, "sha256") == sha else sys.exit(f"{here} differs")
        else:
            assert here, f"{f} is needed in {root}"
            assert digest(here, "sha1", b"blob %d\0" % r["size"]) == r["blobId"], f"{here} differs"
            sha, note = digest(here, "sha256"), "matches (git hash)"
        assert here is None or here.stat().st_size == r["size"]
        files.append({"path": f, "size": r["size"], "sha256": sha, **({"instead": m["instead"][f]} if f in m["instead"] else {})})
        print(f"{m['name']}: {f} {r['size']} {note}")
    out.append({k: m[k] for k in ("id", "name", "repo", "commit", "folder", "licence", "non_commercial")} | {"files": files})
dst = pathlib.Path(__file__).parent.parent / "crates/vs-download/src/models.json"
dst.write_text(json.dumps(out, indent=1) + "\n")
print("wrote", dst, {m["name"]: round(sum(f["size"] for f in m["files"]) / 1e9, 2) for m in out})
