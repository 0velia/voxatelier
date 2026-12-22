"""Reference for the Rust planner port: run the official 5 Hz LM (as plain
Qwen3, tied embeddings) on a fixed plan and save what the check compares.

    python tools\\dump_planner_reference.py

Writes reference/planner/: ids, prefill audio logits for the plan prompt and
the empty-plan prompt, and 40 greedy (temperature 0) guided codes.
"""
import json, os, sys, pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pydeps"))
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

# where the models are: VSRS_MODELS_DIR, or a models folder beside this project
MODELS = os.environ.get("VSRS_MODELS_DIR") or str(pathlib.Path(__file__).resolve().parents[2] / "models")
ROOT = pathlib.Path(MODELS) / "Ace-Step1.5"
OUT = HERE.parent / "reference" / "planner"
OUT.mkdir(parents=True, exist_ok=True)
AUDIO_START, N_CODES, STEPS, CFG = 151669, 64000, 40, 2.0
INSTR = "Generate audio semantic tokens based on the given conditions:"

def chat(user):
    return f"<|im_start|>system\n# Instruction\n{INSTR}\n\n<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"

caption = "gentle acoustic guitar ballad, warm and intimate, light percussion"
think = "<think>\nbpm: 120\nduration: 30\nkeyscale: C major\ntimesignature: 4\n</think>"
pos_text = chat(f"# Caption\n{caption}\n\n# Lyric\n[Instrumental]\n") + think + "\n\n"
neg_text = chat("NO USER INPUT") + "<think>\n\n</think>\n\n"

tok_emb = AutoTokenizer.from_pretrained(str(ROOT / "Qwen3-Embedding-0.6B"))
tok_lm = AutoTokenizer.from_pretrained(str(ROOT / "acestep-5Hz-lm-1.7B"))
ids = {}
for name, t in (("pos", pos_text), ("neg", neg_text)):
    a = tok_emb(t, add_special_tokens=False).input_ids
    b = tok_lm(t, add_special_tokens=False).input_ids
    print(f"{name}: {len(a)} ids, same with the planner's own tokenizer: {a == b}")
    ids[name] = b

dev = "cuda"
model = AutoModel.from_pretrained(str(ROOT / "acestep-5Hz-lm-1.7B"), dtype=torch.bfloat16).to(dev).eval()
head = model.embed_tokens.weight[AUDIO_START:AUDIO_START + N_CODES]

def last_hidden(input_ids, past=None):
    o = model(input_ids=torch.tensor([input_ids], device=dev), past_key_values=past, use_cache=True)
    return o.last_hidden_state[0, -1], o.past_key_values

with torch.inference_mode():
    hp, pp = last_hidden(ids["pos"])
    hn, pn = last_hidden(ids["neg"])
    lp, ln = (head @ hp).float(), (head @ hn).float()
    np.save(OUT / "logits_pos.npy", lp.cpu().numpy())
    np.save(OUT / "logits_neg.npy", ln.cpu().numpy())
    codes = []
    for step in range(STEPS):
        lp, ln = (head @ hp).float(), (head @ hn).float()
        if 1 <= step <= 3:
            np.save(OUT / f"step{step}_pos.npy", lp.cpu().numpy())
            np.save(OUT / f"step{step}_neg.npy", ln.cpu().numpy())
        c = int(torch.argmax(ln + CFG * (lp - ln)))
        codes.append(c)
        hp, pp = last_hidden([AUDIO_START + c], pp)
        hn, pn = last_hidden([AUDIO_START + c], pn)

(OUT / "planner.json").write_text(json.dumps({"pos_ids": ids["pos"], "neg_ids": ids["neg"], "greedy_codes": codes,
                                              "caption": caption, "seconds": 30, "bpm": 120, "key": "C major", "tsig": "4", "cfg": CFG}))
print("greedy codes:", codes[:12], "...")
print("saved to", OUT)
