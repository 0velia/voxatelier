"""Write a tiny random VoxCPM2-shaped model (for shape/smoke tests of the Rust port).

python tools/make_voxcpm_tiny.py OUT_DIR   (needs numpy + safetensors; copies tokenizer.json if given --tok)
"""
import json, sys, os, shutil
import numpy as np
from safetensors.numpy import save_file

out = sys.argv[1]
tok = sys.argv[2] if len(sys.argv) > 2 else None
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
H, HD, KV, HEADS = 32, 8, 2, 4
V = 73448
D, P = 8, 4
cfg = {
    "lm_config": {"bos_token_id": 1, "eos_token_id": 2, "hidden_size": H, "intermediate_size": 48,
                  "max_position_embeddings": 32768, "num_attention_heads": HEADS, "num_hidden_layers": 2,
                  "num_key_value_heads": KV, "rms_norm_eps": 1e-5, "rope_theta": 10000, "kv_channels": HD,
                  "rope_scaling": {"type": "longrope", "long_factor": [1.0] * (HD // 2), "short_factor": list(np.linspace(1, 2, HD // 2)),
                                   "original_max_position_embeddings": 32768},
                  "vocab_size": V, "use_mup": False, "scale_emb": 12, "dim_model_base": 256, "scale_depth": 1.4},
    "patch_size": P, "feat_dim": D, "scalar_quantization_latent_dim": 16, "scalar_quantization_scale": 9,
    "residual_lm_num_layers": 1, "residual_lm_no_rope": True,
    "encoder_config": {"hidden_dim": 16, "ffn_dim": 24, "num_heads": 4, "num_layers": 1, "kv_channels": 8},
    "dit_config": {"hidden_dim": 16, "ffn_dim": 24, "num_heads": 4, "num_layers": 1, "kv_channels": 8,
                   "mean_mode": False, "cfm_config": {"sigma_min": 1e-6, "solver": "euler", "t_scheduler": "log-norm", "inference_cfg_rate": 2.0}},
    "audio_vae_config": {"encoder_dim": 4, "encoder_rates": [2, 2], "latent_dim": D, "decoder_dim": 16, "decoder_rates": [2, 2],
                         "sr_bin_boundaries": [20000, 30000, 40000], "sample_rate": 16000, "out_sample_rate": 48000},
}
json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)
W = {}
def lin(name, i, o, bias=True):
    W[f"{name}.weight"] = (rng.standard_normal((o, i)) / np.sqrt(i)).astype(np.float32)
    if bias:
        W[f"{name}.bias"] = (rng.standard_normal(o) * 0.1).astype(np.float32)
def lm(prefix, h, ffn, heads, layers, vocab):
    if vocab:
        W[f"{prefix}.embed_tokens.weight"] = rng.standard_normal((vocab, h)).astype(np.float32) * 0.5
    for l in range(layers):
        p = f"{prefix}.layers.{l}"
        lin(f"{p}.self_attn.q_proj", h, heads * HD, False)
        lin(f"{p}.self_attn.k_proj", h, KV * HD, False)
        lin(f"{p}.self_attn.v_proj", h, KV * HD, False)
        lin(f"{p}.self_attn.o_proj", heads * HD, h, False)
        lin(f"{p}.mlp.gate_proj", h, ffn, False)
        lin(f"{p}.mlp.up_proj", h, ffn, False)
        lin(f"{p}.mlp.down_proj", ffn, h, False)
        W[f"{p}.input_layernorm.weight"] = (1 + 0.1 * rng.standard_normal(h)).astype(np.float32)
        W[f"{p}.post_attention_layernorm.weight"] = (1 + 0.1 * rng.standard_normal(h)).astype(np.float32)
    W[f"{prefix}.norm.weight"] = (1 + 0.1 * rng.standard_normal(h)).astype(np.float32)
lm("base_lm", H, 48, HEADS, 2, V)
lm("residual_lm", H, 48, HEADS, 1, 0)
lm("feat_encoder.encoder", 16, 24, 4, 1, 0)
lm("feat_decoder.estimator.decoder", 16, 24, 4, 1, 0)
W["feat_encoder.special_token"] = rng.standard_normal((1, 1, 1, 16)).astype(np.float32)
lin("feat_encoder.in_proj", D, 16)
e = "feat_decoder.estimator"
lin(f"{e}.in_proj", D, 16); lin(f"{e}.cond_proj", D, 16); lin(f"{e}.out_proj", 16, D)
for m in ("time_mlp", "delta_time_mlp"):
    lin(f"{e}.{m}.linear_1", 16, 16); lin(f"{e}.{m}.linear_2", 16, 16)
lin("fsq_layer.in_proj", H, 16); lin("fsq_layer.out_proj", 16, H)
lin("enc_to_lm_proj", 16, H); lin("lm_to_dit_proj", H, 16); lin("res_to_dit_proj", H, 16)
lin("fusion_concat_proj", 2 * H, H); lin("stop_proj", H, H); lin("stop_head", H, 2, False)
save_file(W, f"{out}/model.safetensors")

# VAE (weight-normed convs)
A = {}
def wn(name, o, i, k):
    v = rng.standard_normal((o, i, k)).astype(np.float32) / np.sqrt(i * k)
    A[f"{name}.weight_v"] = v
    A[f"{name}.weight_g"] = (np.sqrt((v ** 2).sum(axis=(1, 2), keepdims=True)) * (1 + 0.1 * rng.standard_normal((o, 1, 1)))).astype(np.float32)
    A[f"{name}.bias"] = (0.05 * rng.standard_normal(o)).astype(np.float32)
def alpha(name, c):
    A[f"{name}.alpha"] = (1 + 0.2 * rng.random((1, c, 1))).astype(np.float32)
def res(p, c):
    alpha(f"{p}.block.0", c); wn(f"{p}.block.1", c, 1, 7); alpha(f"{p}.block.2", c); wn(f"{p}.block.3", c, c, 1)
vc = cfg["audio_vae_config"]
d = vc["encoder_dim"]; wn("encoder.block.0", d, 1, 7)
for i, s in enumerate(vc["encoder_rates"]):
    p = f"encoder.block.{i+1}.block"
    for j in range(3):
        res(f"{p}.{j}", d)
    alpha(f"{p}.3", d); wn(f"{p}.4", 2 * d, d, 2 * s); d *= 2
wn("encoder.fc_mu", D, d, 3); wn("encoder.fc_logvar", D, d, 3)
ch = vc["decoder_dim"]
wn("decoder.model.0", D, 1, 7); wn("decoder.model.1", ch, D, 1)
idx = 2
for i, s in enumerate(vc["decoder_rates"]):
    ci, co = ch // 2 ** i, ch // 2 ** (i + 1)
    p = f"decoder.model.{idx}.block"
    alpha(f"{p}.0", ci)
    v = rng.standard_normal((ci, co, 2 * s)).astype(np.float32) / np.sqrt(ci)
    A[f"{p}.1.weight_v"] = v
    A[f"{p}.1.weight_g"] = np.sqrt((v ** 2).sum(axis=(1, 2), keepdims=True)).astype(np.float32)
    A[f"{p}.1.bias"] = (0.05 * rng.standard_normal(co)).astype(np.float32)
    for j in range(3):
        res(f"{p}.{j+2}", co)
    A[f"decoder.sr_cond_model.{idx}.scale_embed.weight"] = (1 + 0.1 * rng.standard_normal((4, ci))).astype(np.float32)
    A[f"decoder.sr_cond_model.{idx}.bias_embed.weight"] = (0.1 * rng.standard_normal((4, ci))).astype(np.float32)
    idx += 1
alpha(f"decoder.model.{idx}", co); wn(f"decoder.model.{idx+1}", 1, co, 7)
save_file(A, f"{out}/audiovae.safetensors")
if tok:
    shutil.copy(tok, f"{out}/tokenizer.json")
print("wrote", out)
