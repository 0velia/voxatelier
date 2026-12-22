"""Record how VoiceStudio turns a reference clip into cloning codes, for checking the Rust port.

    python tools\\dump_clone_reference.py

Uses VoiceStudio's bundled demo voice by default (--ref-wav/--ref-text for another
WAV/FLAC clip). Writes reference/clone_ref.safetensors and reference/clone_ref.json with
the prepared audio, HuBERT features, encoder embeddings and the final codes.
"""
import argparse
import json
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dump_omnivoice_reference import DEMO_TEXT, find_model  # noqa: E402

from omnivoice import OmniVoice  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--out", default="reference")
    ap.add_argument("--ref-wav")
    ap.add_argument("--ref-text")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if not args.ref_wav:
        args.ref_wav = os.path.join(os.environ.get("APPDATA", ""), "OmniVoice", "voices", "demo0001.wav")
        args.ref_text = DEMO_TEXT
    if not os.path.isfile(args.ref_wav):
        sys.exit(f"Reference clip not found: {args.ref_wav}")
    os.makedirs(args.out, exist_ok=True)

    model_dir = find_model(args.model)
    print(f"loading {model_dir} on {args.device} (float32)")
    model = OmniVoice.from_pretrained(model_dir, device_map=args.device, dtype=torch.float32)
    tok = model.audio_tokenizer
    cap = {}

    orig_encode = tok.encode

    def encode(input_values, *a, **kw):
        cap["prepared"] = input_values[0, 0].float().cpu().clone()
        return orig_encode(input_values, *a, **kw)

    orig_sem = tok._extract_semantic_features

    def sem(input_values):
        out = orig_sem(input_values)
        cap["feats"] = out[0].float().cpu().clone()
        return out

    orig_q = tok.quantizer.encode

    def qenc(embeddings, *a, **kw):
        cap["emb"] = embeddings[0].transpose(0, 1).float().cpu().clone()
        return orig_q(embeddings, *a, **kw)

    tok.encode = encode
    tok._extract_semantic_features = sem
    tok.quantizer.encode = qenc

    prompt = model.create_voice_clone_prompt(ref_audio=args.ref_wav, ref_text=args.ref_text)
    tensors = {k: v.contiguous() for k, v in cap.items()}
    tensors["codes"] = prompt.ref_audio_tokens.cpu().to(torch.int64).contiguous()
    save_file(tensors, os.path.join(args.out, "clone_ref.safetensors"))
    meta = {"ref_wav": os.path.abspath(args.ref_wav), "ref_text_in": args.ref_text,
            "ref_text": prompt.ref_text, "ref_rms": float(prompt.ref_rms)}
    with open(os.path.join(args.out, "clone_ref.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    n = tensors["prepared"].numel()
    print(f"prepared {n} samples ({n / 24000:.2f}s), {tensors['codes'].shape[1]} frames, rms {meta['ref_rms']:.4f}")
    print("done")


if __name__ == "__main__":
    sys.exit(main())
