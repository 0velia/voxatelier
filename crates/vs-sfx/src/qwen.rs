//! Qwen3 used as a text encoder: the last hidden state (after the final
//! norm) of a causal pass over the prompt, as `Qwen3TextEncoder` does with
//! `output_hidden_states=True` and `hidden_states[-1]`.
//!
//! The reference pads the prompt on the right to 512 tokens; with causal
//! attention the real tokens never see the padding, and the padded rows are
//! zeroed afterwards. So we run only the real tokens and pad with zeros.

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{embedding, linear_no_bias, rms_norm, Embedding, Linear, RmsNorm, VarBuilder};

use crate::config::QwenConfig;

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn load(c: &QwenConfig, vb: VarBuilder) -> Result<Self> {
        let d = c.head_dim();
        Ok(Self {
            q: linear_no_bias(c.hidden_size, c.num_attention_heads * d, vb.pp("q_proj"))?,
            k: linear_no_bias(c.hidden_size, c.num_key_value_heads * d, vb.pp("k_proj"))?,
            v: linear_no_bias(c.hidden_size, c.num_key_value_heads * d, vb.pp("v_proj"))?,
            o: linear_no_bias(c.num_attention_heads * d, c.hidden_size, vb.pp("o_proj"))?,
            q_norm: rms_norm(d, c.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: rms_norm(d, c.rms_norm_eps, vb.pp("k_norm"))?,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads,
            head_dim: d,
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let d = self.head_dim;
        let q = self.q.forward(x)?.reshape((b, s, self.heads, d))?;
        let k = self.k.forward(x)?.reshape((b, s, self.kv_heads, d))?;
        let v = self.v.forward(x)?.reshape((b, s, self.kv_heads, d))?;
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let q = candle_nn::rotary_emb::rope(&q, cos, sin)?;
        let k = candle_nn::rotary_emb::rope(&k, cos, sin)?;
        let rep = self.heads / self.kv_heads;
        let (k, v) = if rep > 1 {
            (
                k.unsqueeze(2)?.expand((b, self.kv_heads, rep, s, d))?.reshape((b, self.heads, s, d))?,
                v.unsqueeze(2)?.expand((b, self.kv_heads, rep, s, d))?.reshape((b, self.heads, s, d))?,
            )
        } else {
            (k, v)
        };
        let scores = (q.matmul(&k.t()?)?.to_dtype(DType::F32)? * (1.0 / (d as f64).sqrt()))?;
        let scores = scores.broadcast_add(mask)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(v.dtype())?;
        let out = probs.matmul(&v)?.transpose(1, 2)?.reshape((b, s, self.heads * d))?;
        self.o.forward(&out)
    }
}

struct Layer {
    ln1: RmsNorm,
    attn: Attention,
    ln2: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Layer {
    fn load(c: &QwenConfig, vb: VarBuilder) -> Result<Self> {
        let m = vb.pp("mlp");
        Ok(Self {
            ln1: rms_norm(c.hidden_size, c.rms_norm_eps, vb.pp("input_layernorm"))?,
            attn: Attention::load(c, vb.pp("self_attn"))?,
            ln2: rms_norm(c.hidden_size, c.rms_norm_eps, vb.pp("post_attention_layernorm"))?,
            gate: linear_no_bias(c.hidden_size, c.intermediate_size, m.pp("gate_proj"))?,
            up: linear_no_bias(c.hidden_size, c.intermediate_size, m.pp("up_proj"))?,
            down: linear_no_bias(c.intermediate_size, c.hidden_size, m.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let h = (x + self.attn.forward(&self.ln1.forward(x)?, cos, sin, mask)?)?;
        let n = self.ln2.forward(&h)?;
        let g = candle_nn::ops::silu(&self.gate.forward(&n)?)?;
        &h + self.down.forward(&(g * self.up.forward(&n)?)?)?
    }
}

pub struct TextEncoder {
    embed: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    inv_freq: Vec<f32>,
    pub hidden: usize,
}

impl TextEncoder {
    pub fn load(c: &QwenConfig, vb: VarBuilder) -> Result<Self> {
        // Qwen3ForCausalLM keeps everything under "model."
        let vb = if vb.contains_tensor("model.embed_tokens.weight") { vb.pp("model") } else { vb };
        let layers = (0..c.num_hidden_layers)
            .map(|i| Layer::load(c, vb.pp(format!("layers.{i}"))))
            .collect::<Result<Vec<_>>>()?;
        let d = c.head_dim();
        let theta = c.theta();
        let inv_freq = (0..d).step_by(2).map(|i| 1.0 / (theta.powf(i as f64 / d as f64)) as f32).collect();
        Ok(Self {
            embed: embedding(c.vocab_size, c.hidden_size, vb.pp("embed_tokens"))?,
            layers,
            norm: rms_norm(c.hidden_size, c.rms_norm_eps, vb.pp("norm"))?,
            inv_freq,
            hidden: c.hidden_size,
        })
    }

    pub fn device(&self) -> &Device {
        self.embed.embeddings().device()
    }

    /// Hidden states [len, hidden] for the token ids (no padding).
    pub fn encode(&self, ids: &[u32]) -> Result<Tensor> {
        let dev = self.device().clone();
        let s = ids.len();
        let dtype = self.embed.embeddings().dtype();
        let x = self.embed.forward(&Tensor::new(ids, &dev)?.unsqueeze(0)?)?;
        let half = self.inv_freq.len();
        let freqs: Vec<f32> = (0..s).flat_map(|p| self.inv_freq.iter().map(move |f| p as f32 * f)).collect();
        let freqs = Tensor::from_vec(freqs, (s, half), &dev)?;
        let (cos, sin) = (freqs.cos()?.to_dtype(dtype)?, freqs.sin()?.to_dtype(dtype)?);
        let mask: Vec<f32> = (0..s).flat_map(|i| (0..s).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 })).collect();
        let mask = Tensor::from_vec(mask, (1, 1, s, s), &dev)?;
        let mut h = x;
        for l in &self.layers {
            h = l.forward(&h, &cos, &sin, &mask)?;
        }
        self.norm.forward(&h)?.squeeze(0)?.to_dtype(DType::F32)?.contiguous()
    }

    /// Token embeddings [len, hidden] (f32) without running the transformer.
    pub fn embed_ids(&self, ids: &[u32]) -> Result<Tensor> {
        let dev = self.device().clone();
        self.embed.forward(&Tensor::new(ids, &dev)?)?.to_dtype(DType::F32)
    }

    /// The reference context: `[text_len, hidden]` with real tokens first and
    /// zero rows after them. Empty ids give all zeros (the negative prompt "").
    pub fn context(&self, ids: &[u32], text_len: usize) -> Result<Tensor> {
        let dev = self.device().clone();
        let ids = &ids[..ids.len().min(text_len)];
        if ids.is_empty() {
            return Tensor::zeros((text_len, self.hidden), DType::F32, &dev);
        }
        let h = self.encode(ids)?;
        if ids.len() == text_len {
            return Ok(h);
        }
        let pad = Tensor::zeros((text_len - ids.len(), self.hidden), DType::F32, &dev)?;
        Tensor::cat(&[&h, &pad], 0)
    }
}

