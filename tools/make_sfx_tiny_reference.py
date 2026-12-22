"""Tiny random MOSS-SoundEffect v2 DiT and DAC VAE decoder with NumPy
reference outputs, written straight from the reference PyTorch code
(wan_video_dit.DiTBlock, wan_audio_dit.Head/WanAudioModel, model_fn_wan_video,
dac_vae.Decoder). The Rust tests load these and compare.

    python tools/make_sfx_tiny_reference.py crates/vs-sfx/tests/data
"""
import json, sys, pathlib
import numpy as np
from safetensors.numpy import save_file

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "crates/vs-sfx/tests/data")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1234)

def rnd(*shape, s=0.2):
    return (rng.standard_normal(shape) * s).astype(np.float32)

# ---------------------------------------------------------------- DiT
cfg = dict(in_dim=6, out_dim=6, text_dim=10, freq_dim=16, eps=1e-6, patch_size=[2],
           dim=24, ffn_dim=40, num_heads=3, num_layers=2, has_image_input=False)
D, P, H = cfg["dim"], cfg["patch_size"][0], cfg["num_heads"]
w = {}
w["patch_embedding.weight"] = rnd(D, cfg["in_dim"], P); w["patch_embedding.bias"] = rnd(D)
ce = "condition_embedder."
w[ce+"text_embedder.linear_1.weight"] = rnd(D, cfg["text_dim"]); w[ce+"text_embedder.linear_1.bias"] = rnd(D)
w[ce+"text_embedder.linear_2.weight"] = rnd(D, D); w[ce+"text_embedder.linear_2.bias"] = rnd(D)
w[ce+"time_embedder.linear_1.weight"] = rnd(D, cfg["freq_dim"]); w[ce+"time_embedder.linear_1.bias"] = rnd(D)
w[ce+"time_embedder.linear_2.weight"] = rnd(D, D); w[ce+"time_embedder.linear_2.bias"] = rnd(D)
w[ce+"time_proj.weight"] = rnd(6*D, D); w[ce+"time_proj.bias"] = rnd(6*D)
for i in range(cfg["num_layers"]):
    b = f"blocks.{i}."
    for a in ("attn1", "attn2"):
        for n in ("to_q", "to_k", "to_v", "to_out.0"):
            w[b+f"{a}.{n}.weight"] = rnd(D, D); w[b+f"{a}.{n}.bias"] = rnd(D)
        w[b+f"{a}.norm_q.weight"] = 1 + rnd(D); w[b+f"{a}.norm_k.weight"] = 1 + rnd(D)
    w[b+"norm2.weight"] = 1 + rnd(D); w[b+"norm2.bias"] = rnd(D)
    w[b+"ffn.net.0.proj.weight"] = rnd(cfg["ffn_dim"], D); w[b+"ffn.net.0.proj.bias"] = rnd(cfg["ffn_dim"])
    w[b+"ffn.net.2.weight"] = rnd(D, cfg["ffn_dim"]); w[b+"ffn.net.2.bias"] = rnd(D)
    w[b+"scale_shift_table"] = rnd(1, 6, D)
w["scale_shift_table"] = rnd(1, 2, D)
w["proj_out.weight"] = rnd(cfg["out_dim"] * P, D); w["proj_out.bias"] = rnd(cfg["out_dim"] * P)

T, L = 10, 7
latents = rnd(2, cfg["in_dim"], T, s=1.0)
ctx = rnd(2, L, cfg["text_dim"], s=1.0)
timestep = 731.5

def lin(x, name): return x @ w[name+".weight"].T + w[name+".bias"]
def silu(x): return x / (1 + np.exp(-x))
def gelu_tanh(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))
def ln(x, eps, wt=None, bs=None):
    m = x.mean(-1, keepdims=True); v = ((x - m)**2).mean(-1, keepdims=True)
    y = (x - m) / np.sqrt(v + eps)
    return y * wt + bs if wt is not None else y
def rms(x, wt, eps): return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps) * wt
def sinus(dim, t):
    s = t * np.power(10000.0, -np.arange(dim//2, dtype=np.float64) / (dim//2))
    return np.concatenate([np.cos(s), np.sin(s)]).astype(np.float32)
def softmax(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)
def attn(q, k, v):
    b, s, wd = q.shape; d = wd // H
    q = q.reshape(b, s, H, d).transpose(0, 2, 1, 3)
    k = k.reshape(b, -1, H, d).transpose(0, 2, 1, 3)
    v = v.reshape(b, -1, H, d).transpose(0, 2, 1, 3)
    p = softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(d))
    return (p @ v).transpose(0, 2, 1, 3).reshape(b, s, wd)
def rope_apply(x, f):
    b, s, wd = x.shape; d = wd // H
    x = x.reshape(b, s, H, d // 2, 2)
    inv = 1.0 / (10000 ** (np.arange(0, d, 2)[: d // 2].astype(np.float64) / d))
    ang = np.outer(np.arange(f), inv)[:, None, :]  # [f, 1, d/2]
    c, sn = np.cos(ang), np.sin(ang)
    xe, xo = x[..., 0], x[..., 1]
    return np.stack([xe * c - xo * sn, xe * sn + xo * c], -1).reshape(b, s, wd).astype(np.float32)

t = lin(silu(lin(sinus(cfg["freq_dim"], timestep)[None], ce+"time_embedder.linear_1")), ce+"time_embedder.linear_2")
t_mod = lin(silu(t), ce+"time_proj").reshape(1, 6, D)
c = lin(gelu_tanh(lin(ctx, ce+"text_embedder.linear_1")), ce+"text_embedder.linear_2")
# patchify: Conv1d k=stride=P
B = latents.shape[0]; F = T // P
x = np.einsum("bcfp,dcp->bfd", latents.reshape(B, cfg["in_dim"], F, P), w["patch_embedding.weight"]) + w["patch_embedding.bias"]
for i in range(cfg["num_layers"]):
    b = f"blocks.{i}."
    m = w[b+"scale_shift_table"] + t_mod
    sh_msa, sc_msa, g_msa, sh_mlp, sc_mlp, g_mlp = [m[:, j:j+1] for j in range(6)]
    inp = ln(x, cfg["eps"]) * (1 + sc_msa) + sh_msa
    q = rope_apply(rms(lin(inp, b+"attn1.to_q"), w[b+"attn1.norm_q.weight"], cfg["eps"]), F)
    k = rope_apply(rms(lin(inp, b+"attn1.to_k"), w[b+"attn1.norm_k.weight"], cfg["eps"]), F)
    v = lin(inp, b+"attn1.to_v")
    x = x + g_msa * lin(attn(q, k, v), b+"attn1.to_out.0")
    inp = ln(x, cfg["eps"], w[b+"norm2.weight"], w[b+"norm2.bias"])
    q = rms(lin(inp, b+"attn2.to_q"), w[b+"attn2.norm_q.weight"], cfg["eps"])
    k = rms(lin(c, b+"attn2.to_k"), w[b+"attn2.norm_k.weight"], cfg["eps"])
    v = lin(c, b+"attn2.to_v")
    x = x + lin(attn(q, k, v), b+"attn2.to_out.0")
    inp = ln(x, cfg["eps"]) * (1 + sc_mlp) + sh_mlp
    x = x + g_mlp * lin(gelu_tanh(lin(inp, b+"ffn.net.0.proj")), b+"ffn.net.2")
hm = w["scale_shift_table"] + t[:, None, :]
shift, scale = hm[:, 0:1], hm[:, 1:2]
x = lin(ln(x, cfg["eps"]) * (1 + scale) + shift, "proj_out")  # [B, F, P*C]
dit_out = x.reshape(B, F, P, cfg["out_dim"]).transpose(0, 3, 1, 2).reshape(B, cfg["out_dim"], F * P)

save_file(w, str(out / "tiny_dit.safetensors"))
(out / "tiny_dit.json").write_text(json.dumps(cfg))
np.save(out / "tiny_dit_latents.npy", latents)
np.save(out / "tiny_dit_ctx.npy", ctx)
np.save(out / "tiny_dit_out.npy", dit_out.astype(np.float32))
(out / "tiny_dit_t.json").write_text(json.dumps({"timestep": timestep}))

# ---------------------------------------------------------------- DAC VAE decoder
lat, ch, rates = 6, 16, [2, 3]
v = {}
def wn(prefix, shape):
    v[prefix+".weight_v"] = rnd(*shape, s=0.3)
    v[prefix+".weight_g"] = (0.5 + rng.random((shape[0], 1, 1))).astype(np.float32)
    v[prefix+".bias"] = rnd(shape[0], s=0.1)
def wn_t(prefix, cin, cout, k):
    v[prefix+".weight_v"] = rnd(cin, cout, k, s=0.3)
    v[prefix+".weight_g"] = (0.5 + rng.random((cin, 1, 1))).astype(np.float32)
    v[prefix+".bias"] = rnd(cout, s=0.1)
def alpha(prefix, c): v[prefix+".alpha"] = (0.5 + rng.random((1, c, 1))).astype(np.float32)
v["post_quant_conv.weight"] = rnd(lat, lat, 1); v["post_quant_conv.bias"] = rnd(lat, s=0.1)
wn("decoder.model.0", (ch, lat, 7))
for i, s in enumerate(rates):
    p = f"decoder.model.{i+1}.block"
    cin, cout = ch // 2**i, ch // 2**(i+1)
    alpha(p+".0", cin)
    wn_t(p+".1", cin, cout, 2*s)
    for j in range(3):
        r = f"{p}.{j+2}.block"
        alpha(r+".0", cout); wn(r+".1", (cout, cout, 7)); alpha(r+".2", cout); wn(r+".3", (cout, cout, 1))
n = len(rates) + 1
alpha(f"decoder.model.{n}", ch // 2**len(rates))
wn(f"decoder.model.{n+1}", (1, ch // 2**len(rates), 7))

def W(prefix):
    g, vv = v[prefix+".weight_g"], v[prefix+".weight_v"]
    return g * vv / np.sqrt((vv**2).sum(axis=(1, 2), keepdims=True))
def conv1d(x, wt, b, pad=0, dil=1):
    B_, C, Tn = x.shape; O, I, K = wt.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)))
    To = Tn + 2*pad - dil*(K-1)
    y = np.zeros((B_, O, To), np.float64)
    for k in range(K):
        y += np.einsum("oi,bit->bot", wt[:, :, k], xp[:, :, k*dil:k*dil+To])
    return (y + b[None, :, None]).astype(np.float32)
def conv_t1d(x, wt, b, stride, pad, out_pad):
    B_, I, Tn = x.shape; _, O, K = wt.shape
    full = (Tn - 1) * stride + K
    y = np.zeros((B_, O, full + out_pad), np.float64)
    for t_ in range(Tn):
        y[:, :, t_*stride:t_*stride+K] += np.einsum("bi,iok->bok", x[:, :, t_], wt)
    Lo = (Tn - 1) * stride - 2*pad + K + out_pad
    y = y[:, :, pad:pad+Lo]
    return (y + b[None, :, None]).astype(np.float32)
def snake(x, a): return x + 1.0 / (a + 1e-9) * np.sin(a * x)**2

z = rnd(1, lat, 5, s=1.0)
h = conv1d(z, v["post_quant_conv.weight"], v["post_quant_conv.bias"])
h = conv1d(h, W("decoder.model.0"), v["decoder.model.0.bias"], pad=3)
for i, s in enumerate(rates):
    p = f"decoder.model.{i+1}.block"
    h = snake(h, v[p+".0.alpha"])
    h = conv_t1d(h, W(p+".1"), v[p+".1.bias"], s, (s + 1) // 2, s % 2)
    for j, d in enumerate([1, 3, 9]):
        r = f"{p}.{j+2}.block"
        y = conv1d(snake(h, v[r+".0.alpha"]), W(r+".1"), v[r+".1.bias"], pad=3*d, dil=d)
        y = conv1d(snake(y, v[r+".2.alpha"]), W(r+".3"), v[r+".3.bias"])
        h = h + y
h = conv1d(snake(h, v[f"decoder.model.{n}.alpha"]), W(f"decoder.model.{n+1}"), v[f"decoder.model.{n+1}.bias"], pad=3)
audio = np.tanh(h)[:, 0]
save_file(v, str(out / "tiny_vae.safetensors"))
np.save(out / "tiny_vae_z.npy", z)
np.save(out / "tiny_vae_out.npy", audio.astype(np.float32))
print("dit out", dit_out.shape, "vae out", audio.shape)
