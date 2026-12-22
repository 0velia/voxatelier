"""Tiny random Whisper model and log-mel values from the transformers library.
The Rust tests load these and compare.

    python tools/make_whisper_tiny_reference.py crates/vs-whisper/tests/data
"""
import json, pathlib, sys
import numpy as np, torch
from safetensors.torch import save_file
from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "crates/vs-whisper/tests/data")
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(7)

cfg = dict(d_model=24, encoder_layers=2, encoder_attention_heads=3, encoder_ffn_dim=40, decoder_layers=2, decoder_attention_heads=4,
           decoder_ffn_dim=36, num_mel_bins=8, vocab_size=60, max_source_positions=25, max_target_positions=16)
m = WhisperForConditionalGeneration(WhisperConfig(**cfg, pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=3)).eval()
with torch.no_grad():
    for p in m.parameters():
        p.copy_(torch.randn_like(p) * 0.3)
    mel = torch.randn(1, 8, 50)
    ids = torch.tensor([[3, 17, 41, 5, 58, 9, 30]])
    heard = m.model.encoder(mel).last_hidden_state
    logits = m(input_features=mel, decoder_input_ids=ids).logits[0]
save_file({k: v.contiguous().clone() for k, v in m.state_dict().items() if k != "proj_out.weight"}, out / "tiny.safetensors")
(out / "tiny.json").write_text(json.dumps(cfg))
save_file({"mel": mel, "ids": ids[0].to(torch.uint32), "heard": heard.contiguous(), "logits": logits.contiguous()}, out / "tiny_io.safetensors")

# a sound that changes pitch and gets louder, with some noise; every 41st value is kept
n = 16000 * 3
t = np.arange(n) / 16000
x = 0.6 * (t / 3) * np.sin(2 * np.pi * (120 * t + 900 * t * t)) + 0.01 * np.random.default_rng(3).standard_normal(n)
x = torch.tensor(x, dtype=torch.float32)
want = WhisperFeatureExtractor(feature_size=128)(x.numpy(), sampling_rate=16000, return_tensors="pt").input_features[0]
assert want.shape == (128, 3000)
save_file({"sound": x, "mel": want.flatten()[::41].contiguous().float()}, out / "mel.safetensors")
