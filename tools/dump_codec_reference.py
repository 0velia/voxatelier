"""Decode the reference audio codes with VoiceStudio's Higgs codec, for checking the Rust port.

Run with VoiceStudio's Python after dump_omnivoice_reference.py:

    python tools\\dump_codec_reference.py

For every reference/<case>.safetensors it writes reference/<case>.audio.safetensors
(the decoded waveform and the decoder input latent) and reference/<case>_python.wav.
"""
import argparse
import glob
import os
import sys

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dump_omnivoice_reference import find_model  # noqa: E402


def write_wav(path, samples, rate):
    import wave
    pcm = (samples.clamp(-1, 1) * 32767).round().to(torch.int16).numpy().tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="k2-fsa/OmniVoice snapshot folder (found automatically if omitted)")
    ap.add_argument("--ref", default="reference")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from transformers import HiggsAudioV2TokenizerModel

    codec_dir = os.path.join(find_model(args.model), "audio_tokenizer")
    print(f"loading codec {codec_dir} on {args.device} (float32)")
    codec = HiggsAudioV2TokenizerModel.from_pretrained(codec_dir, dtype=torch.float32).to(args.device).eval()
    rate = codec.config.sample_rate

    cases = sorted(p for p in glob.glob(os.path.join(args.ref, "*.safetensors")) if not p.endswith(".audio.safetensors"))
    if not cases:
        sys.exit(f"No reference cases in {args.ref}; run dump_omnivoice_reference.py first.")
    for path in cases:
        name = os.path.basename(path)[: -len(".safetensors")]
        codes = load_file(path)["codes"].to(args.device)  # [K, T]
        with torch.inference_mode():
            audio = codec.decode(codes.unsqueeze(0)).audio_values[0, 0].float().cpu()
            q = codec.quantizer.decode(codes.unsqueeze(1))  # [1, hidden, T]
            latent = codec.fc2(q.transpose(1, 2)).transpose(1, 2)[0].float().cpu()
        save_file({"audio": audio.contiguous(), "latent": latent.contiguous()},
                  os.path.join(args.ref, name + ".audio.safetensors"))
        write_wav(os.path.join(args.ref, name + "_python.wav"), audio, rate)
        print(f"{name}: {audio.numel()} samples ({audio.numel() / rate:.2f}s)")
    print("done")


if __name__ == "__main__":
    sys.exit(main())
