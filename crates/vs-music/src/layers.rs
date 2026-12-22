//! Transformer pieces shared by ACE-Step's condition encoder and DiT:
//! Qwen3-style RMSNorm, attention with per-head q/k RMSNorm, RoPE, GQA and
//! optional sliding-window masks, and the SwiGLU MLP.

/// Most attention scores (f32) computed at once: about 128 MB.
pub static ATT_BUDGET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(32 * 1024 * 1024);

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{linear_b, Linear, VarBuilder};

use crate::config::AceConfig;

/// Qwen3RMSNorm: normalise in f32, cast back, then scale.
pub struct RmsNorm {
    w: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn load(n: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self { w: vb.get(n, "weight")?, eps })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
        let y = xf.broadcast_div(&(var + self.eps)?.sqrt()?)?.to_dtype(dt)?;
        y.broadcast_mul(&self.w.to_dtype(dt)?)
    }
}

/// RoPE tables (cos, sin) as [len, head_dim/2] in `dtype`.
pub fn rope_tables(head_dim: usize, theta: f64, len: usize, dtype: DType, dev: &Device) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let inv: Vec<f32> = (0..half).map(|i| 1.0 / (theta.powf((2 * i) as f64 / head_dim as f64)) as f32).collect();
    let f: Vec<f32> = (0..len).flat_map(|p| inv.iter().map(move |v| p as f32 * v)).collect();
    let f = Tensor::from_vec(f, (len, half), dev)?;
    Ok((f.cos()?.to_dtype(dtype)?, f.sin()?.to_dtype(dtype)?))
}

/// Additive mask [len, len]: 0 where |i-j| <= window, -inf elsewhere.
pub fn sliding_mask(len: usize, window: usize, dev: &Device) -> Result<Tensor> {
    let v: Vec<f32> = (0..len)
        .flat_map(|i| (0..len).map(move |j| if i.abs_diff(j) <= window { 0.0 } else { f32::NEG_INFINITY }))
        .collect();
    Tensor::from_vec(v, (len, len), dev)
}

pub struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    qn: RmsNorm,
    kn: RmsNorm,
    heads: usize,
    kv_heads: usize,
    hd: usize,
}

impl Attention {
    pub fn load(c: &AceConfig, hidden: usize, vb: VarBuilder) -> Result<Self> {
        let hd = c.head_dim;
        let b = c.attention_bias;
        Ok(Self {
            q: linear_b(hidden, c.num_attention_heads * hd, b, vb.pp("q_proj"))?,
            k: linear_b(hidden, c.num_key_value_heads * hd, b, vb.pp("k_proj"))?,
            v: linear_b(hidden, c.num_key_value_heads * hd, b, vb.pp("v_proj"))?,
            o: linear_b(c.num_attention_heads * hd, hidden, b, vb.pp("o_proj"))?,
            qn: RmsNorm::load(hd, c.rms_norm_eps, vb.pp("q_norm"))?,
            kn: RmsNorm::load(hd, c.rms_norm_eps, vb.pp("k_norm"))?,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads,
            hd,
        })
    }

    /// Keys and values [B, H_kv, L, D] for a key/value source (normed keys).
    pub fn kv(&self, src: &Tensor, rope: Option<&(Tensor, Tensor)>) -> Result<(Tensor, Tensor)> {
        let (b, l, _) = src.dims3()?;
        let k = self.kn.forward(&self.k.forward(src)?.reshape((b, l, self.kv_heads, self.hd))?)?.transpose(1, 2)?;
        let v = self.v.forward(src)?.reshape((b, l, self.kv_heads, self.hd))?.transpose(1, 2)?;
        let k = match rope {
            Some((c, s)) => candle_nn::rotary_emb::rope(&k.contiguous()?, c, s)?,
            None => k,
        };
        Ok((k, v))
    }

    /// Self-attention (with RoPE) when `kv` is None, else attention over the given keys/values.
    pub fn forward(&self, x: &Tensor, rope: Option<&(Tensor, Tensor)>, mask: Option<&Tensor>, kv: Option<&(Tensor, Tensor)>) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let dt = x.dtype();
        let q = self.qn.forward(&self.q.forward(x)?.reshape((b, t, self.heads, self.hd))?)?.transpose(1, 2)?;
        let own;
        let (q, k, v) = match kv {
            Some((k, v)) => (q, k, v),
            None => {
                let q = match rope {
                    Some((c, s)) => candle_nn::rotary_emb::rope(&q.contiguous()?, c, s)?,
                    None => q,
                };
                own = self.kv(x, rope)?;
                (q, &own.0, &own.1)
            }
        };
        let rep = self.heads / self.kv_heads;
        let expand = |x: &Tensor| -> Result<Tensor> {
            if rep == 1 {
                return Ok(x.clone());
            }
            let (b, h, l, d) = x.dims4()?;
            x.unsqueeze(2)?.expand((b, h, rep, l, d))?.reshape((b, h * rep, l, d))
        };
        let k = expand(k)?.to_dtype(DType::F32)?;
        let v = expand(v)?.to_dtype(DType::F32)?;
        let q = q.to_dtype(DType::F32)?.contiguous()?;
        let kt = k.t()?.contiguous()?;
        let v = v.contiguous()?;
        let scale = 1.0 / (self.hd as f64).sqrt();
        let kl = kt.dim(3)?;
        // long music: score the queries in slices so the attention table stays small
        let rows = (ATT_BUDGET.load(std::sync::atomic::Ordering::Relaxed) / (b * self.heads * kl).max(1)).clamp(64, t.max(64));
        let mut parts = Vec::new();
        let mut i = 0;
        while i < t {
            let n = rows.min(t - i);
            let qi = if n == t { q.clone() } else { q.narrow(2, i, n)? };
            let mut att = (qi.matmul(&kt)? * scale)?;
            if let Some(m) = mask {
                let mi = if m.dim(m.rank() - 2)? == t && n != t { m.narrow(m.rank() - 2, i, n)? } else { m.clone() };
                att = att.broadcast_add(&mi)?;
            }
            let att = candle_nn::ops::softmax_last_dim(&att)?;
            parts.push(att.matmul(&v)?);
            i += n;
        }
        let y = if parts.len() == 1 { parts.pop().unwrap() } else { Tensor::cat(&parts, 2)? }.to_dtype(dt)?;
        self.o.forward(&y.transpose(1, 2)?.reshape((b, t, self.heads * self.hd))?)
    }
}

pub struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    pub fn load(hidden: usize, inter: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate: linear_b(hidden, inter, false, vb.pp("gate_proj"))?,
            up: linear_b(hidden, inter, false, vb.pp("up_proj"))?,
            down: linear_b(inter, hidden, false, vb.pp("down_proj"))?,
        })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.down.forward(&(candle_nn::ops::silu(&self.gate.forward(x)?)? * self.up.forward(x)?)?)
    }
}

/// Pre-norm transformer layer used by the lyric and timbre encoders.
pub struct EncoderLayer {
    ln1: RmsNorm,
    attn: Attention,
    ln2: RmsNorm,
    mlp: Mlp,
    pub sliding: bool,
}

impl EncoderLayer {
    pub fn load(c: &AceConfig, i: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            ln1: RmsNorm::load(c.hidden_size, c.rms_norm_eps, vb.pp("input_layernorm"))?,
            attn: Attention::load(c, c.hidden_size, vb.pp("self_attn"))?,
            ln2: RmsNorm::load(c.hidden_size, c.rms_norm_eps, vb.pp("post_attention_layernorm"))?,
            mlp: Mlp::load(c.hidden_size, c.intermediate_size, vb.pp("mlp"))?,
            sliding: c.is_sliding(i),
        })
    }
    pub fn forward(&self, x: &Tensor, rope: &(Tensor, Tensor), full: Option<&Tensor>, sliding: Option<&Tensor>) -> Result<Tensor> {
        let mask = if self.sliding { sliding } else { full };
        let h = (x + self.attn.forward(&self.ln1.forward(x)?, Some(rope), mask, None)?)?;
        &h + self.mlp.forward(&self.ln2.forward(&h)?)?
    }
}
