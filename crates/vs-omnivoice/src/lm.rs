//! OmniVoice language model: a Qwen3 transformer run with full
//! (bidirectional) attention, plus per-codebook audio embeddings and heads.
//!
//! Port of `OmniVoice.forward` / `_prepare_embed_inputs` (k2-fsa/OmniVoice).
//! The reference stacks the guided (cond) and unguided (uncond) rows into one
//! padded batch with an attention mask. Padding positions only attend to
//! themselves and real positions never attend to padding, so running each row
//! as its own unpadded sequence gives the same logits; that is what we do.

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{embedding, linear_no_bias, rms_norm, Embedding, Linear, RmsNorm, VarBuilder};

use crate::config::OmniVoiceConfig;

struct Rotary {
    inv_freq: Vec<f32>,
}

impl Rotary {
    fn new(head_dim: usize, theta: f64) -> Self {
        let inv_freq = (0..head_dim)
            .step_by(2)
            .map(|i| 1.0f32 / (theta as f32).powf(i as f32 / head_dim as f32))
            .collect();
        Self { inv_freq }
    }

    /// cos/sin tables of shape [seq, head_dim/2].
    fn tables(&self, seq: usize, dtype: DType, dev: &Device) -> Result<(Tensor, Tensor)> {
        let half = self.inv_freq.len();
        let mut freqs = Vec::with_capacity(seq * half);
        for p in 0..seq {
            for &f in &self.inv_freq {
                freqs.push(p as f32 * f);
            }
        }
        let freqs = Tensor::from_vec(freqs, (seq, half), dev)?;
        Ok((freqs.cos()?.to_dtype(dtype)?, freqs.sin()?.to_dtype(dtype)?))
    }
}

struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn load(cfg: &OmniVoiceConfig, vb: VarBuilder) -> Result<Self> {
        let c = &cfg.llm_config;
        let (h, d) = (c.hidden_size, c.head_dim);
        Ok(Self {
            q_proj: linear_no_bias(h, c.num_attention_heads * d, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(h, c.num_key_value_heads * d, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(h, c.num_key_value_heads * d, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(c.num_attention_heads * d, h, vb.pp("o_proj"))?,
            q_norm: rms_norm(d, c.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: rms_norm(d, c.rms_norm_eps, vb.pp("k_norm"))?,
            n_heads: c.num_attention_heads,
            n_kv_heads: c.num_key_value_heads,
            head_dim: d,
        })
    }

    /// x: [1, S, H]
    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let d = self.head_dim;
        let q = self.q_proj.forward(x)?.reshape((b, s, self.n_heads, d))?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, s, self.n_kv_heads, d))?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, s, self.n_kv_heads, d))?;
        // Qwen3: per-head RMSNorm on q and k before RoPE.
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let q = candle_nn::rotary_emb::rope(&q, cos, sin)?;
        let k = candle_nn::rotary_emb::rope(&k, cos, sin)?;
        // grouped-query attention: repeat kv heads
        let rep = self.n_heads / self.n_kv_heads;
        let (k, v) = if rep > 1 {
            let k = k
                .unsqueeze(2)?
                .expand((b, self.n_kv_heads, rep, s, d))?
                .reshape((b, self.n_heads, s, d))?;
            let v = v
                .unsqueeze(2)?
                .expand((b, self.n_kv_heads, rep, s, d))?
                .reshape((b, self.n_heads, s, d))?;
            (k, v)
        } else {
            (k, v)
        };
        let scale = 1.0 / (d as f64).sqrt();
        // full bidirectional attention, softmax in f32
        let scores = (q.matmul(&k.t()?)? * scale)?;
        let probs =
            candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?.to_dtype(v.dtype())?;
        let out = probs.matmul(&v)?; // [b, heads, s, d]
        let out = out.transpose(1, 2)?.reshape((b, s, self.n_heads * d))?;
        self.o_proj.forward(&out)
    }
}

struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Mlp {
    fn load(cfg: &OmniVoiceConfig, vb: VarBuilder) -> Result<Self> {
        let c = &cfg.llm_config;
        Ok(Self {
            gate_proj: linear_no_bias(c.hidden_size, c.intermediate_size, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(c.hidden_size, c.intermediate_size, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(c.intermediate_size, c.hidden_size, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = candle_nn::ops::silu(&self.gate_proj.forward(x)?)?;
        self.down_proj.forward(&(g * self.up_proj.forward(x)?)?)
    }
}

struct Layer {
    input_layernorm: RmsNorm,
    self_attn: Attention,
    post_attention_layernorm: RmsNorm,
    mlp: Mlp,
}

impl Layer {
    fn load(cfg: &OmniVoiceConfig, vb: VarBuilder) -> Result<Self> {
        let c = &cfg.llm_config;
        Ok(Self {
            input_layernorm: rms_norm(c.hidden_size, c.rms_norm_eps, vb.pp("input_layernorm"))?,
            self_attn: Attention::load(cfg, vb.pp("self_attn"))?,
            post_attention_layernorm: rms_norm(
                c.hidden_size,
                c.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: Mlp::load(cfg, vb.pp("mlp"))?,
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let h = (x + self
            .self_attn
            .forward(&self.input_layernorm.forward(x)?, cos, sin)?)?;
        &h + self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&h)?)?
    }
}

/// The OmniVoice LM. Weights are named as in `model.safetensors`.
pub struct OmniVoiceLm {
    embed_tokens: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    audio_embeddings: Embedding,
    audio_heads: Linear,
    rotary: Rotary,
    num_codebooks: usize,
    audio_vocab: usize,
    dtype: DType,
    device: Device,
}

impl OmniVoiceLm {
    pub fn load(cfg: &OmniVoiceConfig, vb: VarBuilder) -> Result<Self> {
        let c = &cfg.llm_config;
        let llm = vb.pp("llm");
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for i in 0..c.num_hidden_layers {
            layers.push(Layer::load(cfg, llm.pp(format!("layers.{i}")))?);
        }
        let k = cfg.num_audio_codebook;
        let v = cfg.audio_vocab_size;
        Ok(Self {
            embed_tokens: embedding(c.vocab_size, c.hidden_size, llm.pp("embed_tokens"))?,
            layers,
            norm: rms_norm(c.hidden_size, c.rms_norm_eps, llm.pp("norm"))?,
            audio_embeddings: embedding(k * v, c.hidden_size, vb.pp("audio_embeddings"))?,
            audio_heads: linear_no_bias(c.hidden_size, k * v, vb.pp("audio_heads"))?,
            rotary: Rotary::new(c.head_dim, c.rope_theta()),
            num_codebooks: k,
            audio_vocab: v,
            dtype: vb.dtype(),
            device: vb.device().clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Run one sequence and return audio logits for its last `t_out`
    /// positions, shape [K, t_out, V] in f32.
    ///
    /// * `text_ids`: text/style token ids at the start of the sequence.
    /// * `audio`: [K, A] audio token ids following the text (reference
    ///   audio and/or the target window), `A >= t_out`.
    pub fn audio_logits(&self, text_ids: &[u32], audio: &Tensor, t_out: usize) -> Result<Tensor> {
        let (k, a) = audio.dims2()?;
        debug_assert_eq!(k, self.num_codebooks);
        let mut parts = Vec::with_capacity(2);
        if !text_ids.is_empty() {
            let ids = Tensor::new(text_ids, &self.device)?;
            parts.push(self.embed_tokens.forward(&ids)?);
        }
        if a > 0 {
            // shift each codebook into its own slice of the shared table, then sum
            let offsets: Vec<u32> = (0..k).map(|i| (i * self.audio_vocab) as u32).collect();
            let offsets = Tensor::from_vec(offsets, (k, 1), &self.device)?;
            let shifted = audio.broadcast_add(&offsets)?; // [K, A]
            let emb = self.audio_embeddings.forward(&shifted)?; // [K, A, H]
            parts.push(emb.sum(0)?);
        }
        let x = Tensor::cat(&parts, 0)?.to_dtype(self.dtype)?.unsqueeze(0)?; // [1, S, H]
        let s = x.dim(1)?;
        let (cos, sin) = self.rotary.tables(s, self.dtype, &self.device)?;
        let mut h = x;
        for layer in &self.layers {
            h = layer.forward(&h, &cos, &sin)?;
        }
        let h = self.norm.forward(&h)?;
        let h = h.narrow(1, s - t_out, t_out)?.squeeze(0)?; // [T, H]
        let logits = self.audio_heads.forward(&h)?; // [T, K*V]
        logits
            .reshape((t_out, self.num_codebooks, self.audio_vocab))?
            .transpose(0, 1)?
            .to_dtype(DType::F32)?
            .contiguous()
    }
}

/// Log-softmax over the last dimension.
pub fn log_softmax(x: &Tensor) -> Result<Tensor> {
    let max = x.max_keepdim(D::Minus1)?;
    let shifted = x.broadcast_sub(&max)?;
    let lse = shifted.exp()?.sum_keepdim(D::Minus1)?.log()?;
    shifted.broadcast_sub(&lse)
}
