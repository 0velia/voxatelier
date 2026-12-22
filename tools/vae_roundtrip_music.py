"""Check the ACE-Step VAE on its own: encode a real recording, decode it back.

    python tools\\vae_roundtrip_music.py --input some.wav

A healthy VAE gives back nearly the same sound (well over 10 dB SNR).
Writes reference/vae_roundtrip/{input,decoded,decoded_no_mean}.wav.
"""
import argparse, os, sys, pathlib, wave

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pydeps"))
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np
import torch

# where the models are: VSRS_MODELS_DIR, or a models folder beside this project
MODELS = os.environ.get("VSRS_MODELS_DIR") or str(pathlib.Path(__file__).resolve().parents[2] / "models")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(MODELS, "Ace-Step1.5"))
ap.add_argument("--input", required=True)
ap.add_argument("--seconds", type=float, default=15.0)
args = ap.parse_args()
out = HERE.parent / "reference" / "vae_roundtrip"
out.mkdir(parents=True, exist_ok=True)


def read_wav(p):
    with wave.open(str(p), "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        x = ((b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)) << 8 >> 8) / 8388608
        x = x.astype(np.float32)
    else:
        sys.exit("unsupported wav sample width")
    return x.reshape(-1, ch).T, sr


def write_wav(p, a, sr=48000):
    a = np.clip(a.T, -1, 1)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(a.shape[1]); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((a * 32767).astype("<i2").tobytes())


x, sr = read_wav(args.input)
if x.shape[0] == 1:
    x = np.concatenate([x, x])
x = x[:2, : int(sr * args.seconds)]
if sr != 48000:  # plain linear resampling is fine for this check
    n = int(x.shape[1] * 48000 / sr)
    t = np.linspace(0, x.shape[1] - 1, n)
    x = np.stack([np.interp(t, np.arange(x.shape[1]), c) for c in x]).astype(np.float32)
hop = 1920
x = x[:, : x.shape[1] // hop * hop]
write_wav(out / "input.wav", x)

from diffusers import AutoencoderOobleck  # noqa: E402
import diffusers  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
vae = AutoencoderOobleck.from_pretrained(str(pathlib.Path(args.model) / "vae")).to(dev).float().eval()
print(f"diffusers {diffusers.__version__}, torch {torch.__version__}")
with torch.inference_mode():
    xt = torch.from_numpy(x).unsqueeze(0).to(dev)
    post = vae.encode(xt).latent_dist
    z = post.mean
    print(f"latents {tuple(z.shape)}: mean {z.mean():.3f}, std {z.std():.3f}")
    y = vae.decode(z).sample[0].float().cpu().numpy()

n = min(x.shape[1], y.shape[1])
err = x[:, :n] - y[:, :n]
snr = 10 * np.log10((x[:, :n] ** 2).sum() / max((err ** 2).sum(), 1e-12))
print(f"round trip: {snr:.1f} dB SNR  (input rms {np.sqrt((x ** 2).mean()):.3f}, decoded rms {np.sqrt((y ** 2).mean()):.3f})")
write_wav(out / "decoded.wav", y)

# also compare with the silence latent the music model starts from
sil = torch.load(str(pathlib.Path(args.model) / "acestep-v15-turbo" / "silence_latent.pt"), weights_only=True)
print(f"silence_latent {tuple(sil.shape)}: mean {sil.mean():.3f}, std {sil.std():.3f}")
print("VAE LOOKS HEALTHY" if snr > 10 else "VAE ROUND TRIP IS BAD")
print(f"saved to {out}")
