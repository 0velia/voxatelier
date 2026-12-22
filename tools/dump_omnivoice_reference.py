"""Record OmniVoice reference outputs for checking the Rust port.

Run this with VoiceStudio's own Python (it already has torch + omnivoice):

    python tools\\dump_omnivoice_reference.py --clone-demo

The OmniVoice model is found in VoiceStudio's model cache automatically
(override with --model <snapshot dir>). --clone-demo adds a cloning test with
VoiceStudio's bundled demo voice; --ref-wav/--ref-text use another clip.

It writes, per test case, into the --out folder:
  <case>.json          inputs, prompt token ids, target length
  <case>.safetensors   step-0 cond/uncond logits [K,T,V], final greedy codes [K,T],
                       and (cloning) the reference codes [K,Tref]

Decoding is greedy (no randomness) so the Rust result can be compared
code-for-code. Nothing is sent anywhere.
"""
import argparse
import glob
import json
import os
import re
import sys

import torch
from safetensors.torch import save_file

from omnivoice import OmniVoice
from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

CASES = [
    {"name": "auto_id", "text": "Halo semuanya, selamat datang di bab pertama.", "language": "Indonesian",
     "instruct": None, "duration": 3.0},
    {"name": "design_en", "text": "The quick brown fox jumps over the lazy dog.", "language": "English",
     "instruct": "female, young adult, low pitch", "duration": 3.0},
    {"name": "tags_id", "text": "Onii-chan, kamu lama sekali! [sigh] Ya sudahlah.", "language": "id",
     "instruct": "male, teenager", "duration": 3.5},
]
CLONE_CASE = {"name": "clone_id", "text": "Ini adalah suaraku yang dikloning untuk buku audio.",
              "language": "Indonesian", "instruct": None, "duration": 3.5}


DEMO_TEXT = ("Hey. I'm the VoiceStudio demo voice. I was made right here, on your machine: "
             "private, local, and ready whenever you are.")


def find_model(given):
    """Return an existing OmniVoice snapshot folder."""
    if given:
        path = re.sub(r"[\r\n]+\s*", "", given).strip().strip('"')
        if os.path.isdir(path):
            return path
        sys.exit(f"Model folder not found: {path!r}")
    here = os.path.dirname(os.path.abspath(__file__))
    roots = [os.environ.get("HF_HUB_CACHE"), os.environ.get("HF_HOME"), os.environ.get("OMNIVOICE_CACHE_DIR"),
             os.path.join(os.path.dirname(sys.executable), "..", "..", ".cache"),
             os.path.expanduser("~/.cache/huggingface/hub"),
             os.path.join(os.environ.get("LOCALAPPDATA", ""), "OmniVoice", "hf_cache"), here]
    for root in filter(None, roots):
        for snap in sorted(glob.glob(os.path.join(root, "**", "models--k2-fsa--OmniVoice", "snapshots", "*"),
                                     recursive=True)):
            if os.path.isfile(os.path.join(snap, "config.json")):
                return os.path.abspath(snap)
    sys.exit("Could not find the OmniVoice model; pass --model <snapshot folder>.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="k2-fsa/OmniVoice snapshot folder (found automatically if omitted)")
    ap.add_argument("--clone-demo", action="store_true", help="add a cloning test with VoiceStudio's demo voice")
    ap.add_argument("--out", default="reference")
    ap.add_argument("--ref-wav")
    ap.add_argument("--ref-text")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model_dir = find_model(args.model)
    if args.clone_demo and not args.ref_wav:
        args.ref_wav = os.path.join(os.environ.get("APPDATA", ""), "OmniVoice", "voices", "demo0001.wav")
        args.ref_text = DEMO_TEXT
    if args.ref_wav and not os.path.isfile(args.ref_wav):
        sys.exit(f"Reference clip not found: {args.ref_wav}")

    print(f"loading {model_dir} on {args.device} (float32)")
    model = OmniVoice.from_pretrained(model_dir, device_map=args.device, dtype=torch.float32)
    model.eval()

    cfg = OmniVoiceGenerationConfig(position_temperature=0.0, class_temperature=0.0)

    captured = {}
    orig_predict = model._predict_tokens_with_scoring

    def predict_hook(c_logits, u_logits, gen_config):
        if "c" not in captured:
            captured["c"] = c_logits[0].float().cpu().clone()
            captured["u"] = u_logits[0].float().cpu().clone()
        return orig_predict(c_logits, u_logits, gen_config)

    model._predict_tokens_with_scoring = predict_hook

    orig_prepare = model._prepare_inference_inputs

    def prepare_hook(*a, **kw):
        out = orig_prepare(*a, **kw)
        captured["input_ids"] = out["input_ids"][0].cpu().clone()
        captured["audio_mask"] = out["audio_mask"][0].cpu().clone()
        return out

    model._prepare_inference_inputs = prepare_hook

    cases = list(CASES)
    clone_prompt = None
    if args.ref_wav:
        clone_prompt = model.create_voice_clone_prompt(ref_audio=args.ref_wav, ref_text=args.ref_text)
        cases.append(CLONE_CASE)

    for case in cases:
        captured.clear()
        is_clone = case["name"] == CLONE_CASE["name"]
        task = model._preprocess_all(
            text=case["text"], language=case["language"], instruct=case["instruct"],
            voice_clone_prompt=clone_prompt if is_clone else None,
            duration=case["duration"], preprocess_prompt=True,
        )
        with torch.inference_mode():
            tokens = model._generate_iterative(task, cfg)[0].cpu()

        input_ids = captured["input_ids"]          # [K, c_len]
        audio_mask = captured["audio_mask"]        # [c_len]
        n_text = int((~audio_mask).sum())
        tensors = {
            "cond_logits_step0": captured["c"].contiguous(),
            "uncond_logits_step0": captured["u"].contiguous(),
            "codes": tokens.to(torch.int64).contiguous(),
        }
        meta = {
            "text": case["text"], "language": case["language"], "instruct": case["instruct"],
            "duration": case["duration"], "target_len": int(task.target_lens[0]),
            "prompt_ids": input_ids[0, :n_text].tolist(),
            "resolved_language": task.langs[0], "resolved_instruct": task.instructs[0],
        }
        if is_clone:
            tensors["ref_codes"] = clone_prompt.ref_audio_tokens.cpu().to(torch.int64).contiguous()
            meta["ref_text"] = clone_prompt.ref_text
            meta["ref_rms"] = float(clone_prompt.ref_rms)
        save_file(tensors, os.path.join(args.out, case["name"] + ".safetensors"))
        with open(os.path.join(args.out, case["name"] + ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print(f"{case['name']}: {meta['target_len']} frames, prompt {len(meta['prompt_ids'])} tokens")

    print(f"done -> {os.path.abspath(args.out)}")
    print(f"model folder for the Rust check: {model_dir}")


if __name__ == "__main__":
    sys.exit(main())
