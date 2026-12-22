//! The MiniCPM-4 transformer VoxCPM2 is built from: the text-semantic LM, the
//! residual acoustic LM, the local encoder and the local DiT all use it.

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{embedding, linear_no_bias, Embedding, Linear, VarBuilder};

use crate::config::LmConfig;

/// RMSNorm in f32, result cast back to the input dtype, then scaled (as the
/// reference does it).
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn load(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self { weight: vb.get(size, "weight")?, eps })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
        let y = xf.broadcast_div(&(var + self.eps)?.sqrt()?)?.to_dtype(dt)?;
        y.broadcast_mul(&self.weight.to_dtype(dt)?)
    }
}

/// LongRoPE tables (MiniCPMLongRoPE).
pub struct Rope {
    inv_freq: Vec<f32>,
    factors: Vec<f32>,
    scaling: f32,
}

impl Rope {
    pub fn new(cfg: &LmConfig) -> Self {
        let dim = cfg.head_dim();
        let inv_freq: Vec<f32> =
            (0..dim / 2).map(|i| 1.0 / (cfg.rope_theta as f32).powf((2 * i) as f32 / dim as f32)).collect();
        let (factors, scaling) = match &cfg.rope_scaling {
            Some(rs) => {
                let long = cfg.max_position_embeddings > rs.original_max_position_embeddings;
                let f = if long { &rs.long_factor } else { &rs.short_factor };
                let scale = cfg.max_position_embeddings as f64 / rs.original_max_position_embeddings as f64;
                let s = (1.0 + scale.ln() / (rs.original_max_position_embeddings as f64).ln()).sqrt();
                (f.iter().map(|&x| x as f32).collect(), s as f32)
            }
            None => (vec![1.0; dim / 2], 1.0),
        };
        Self { inv_freq, factors, scaling }
    }

    /// cos, sin as [len, dim/2] f32 for positions start..start+len.
    pub fn tables(&self, start: usize, len: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
        let half = self.inv_freq.len();
        let mut c = Vec::with_capacity(len * half);
        let mut s = Vec::with_capacity(len * half);
        for p in start..start + len {
            for i in 0..half {
                let f = (p as f32 * (1.0 / self.factors[i])) * self.inv_freq[i];
                c.push(f.cos() * self.scaling);
                s.push(f.sin() * self.scaling);
            }
        }
        Ok((Tensor::from_vec(c, (len, half), dev)?, Tensor::from_vec(s, (len, half), dev)?))
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn load(cfg: &LmConfig, vb: VarBuilder) -> Result<Self> {
        let hd = cfg.head_dim();
        let h = cfg.hidden_size;
        Ok(Self {
            q: linear_no_bias(h, cfg.num_attention_heads * hd, vb.pp("q_proj"))?,
            k: linear_no_bias(h, cfg.num_key_value_heads * hd, vb.pp("k_proj"))?,
            v: linear_no_bias(h, cfg.num_key_value_heads * hd, vb.pp("v_proj"))?,
            o: linear_no_bias(cfg.num_attention_heads * hd, h, vb.pp("o_proj"))?,
            heads: cfg.num_attention_heads,
            kv_heads: cfg.num_key_value_heads,
            head_dim: hd,
        })
    }

    /// x [b, t, h]. With a cache, new keys are appended and attention covers
    /// the whole cache (the new positions see everything before them).
    fn forward(
        &self,
        x: &Tensor,
        rope: Option<&(Tensor, Tensor)>,
        causal: bool,
        cache: Option<&mut Option<(Tensor, Tensor)>>,
    ) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let dt = x.dtype();
        let q = self.q.forward(x)?.reshape((b, t, self.heads, self.head_dim))?.transpose(1, 2)?;
        let k = self.k.forward(x)?.reshape((b, t, self.kv_heads, self.head_dim))?.transpose(1, 2)?;
        let v = self.v.forward(x)?.reshape((b, t, self.kv_heads, self.head_dim))?.transpose(1, 2)?;
        let (q, k) = match rope {
            Some((cos, sin)) => {
                let q = candle_nn::rotary_emb::rope(&q.to_dtype(DType::F32)?.contiguous()?, cos, sin)?.to_dtype(dt)?;
                let k = candle_nn::rotary_emb::rope(&k.to_dtype(DType::F32)?.contiguous()?, cos, sin)?.to_dtype(dt)?;
                (q, k)
            }
            None => (q, k),
        };
        let (k, v) = match cache {
            Some(c) => {
                let (k, v) = match c.take() {
                    Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
                    None => (k.contiguous()?, v.contiguous()?),
                };
                *c = Some((k.clone(), v.clone()));
                (k, v)
            }
            None => (k, v),
        };
        let total = k.dim(2)?;
        // grouped-query attention: repeat the key/value heads
        let rep = self.heads / self.kv_heads;
        let expand = |x: Tensor| -> Result<Tensor> {
            if rep == 1 {
                return Ok(x);
            }
            let (b, h, l, d) = x.dims4()?;
            x.unsqueeze(2)?.expand((b, h, rep, l, d))?.reshape((b, h * rep, l, d))
        };
        let k = expand(k)?.to_dtype(DType::F32)?;
        let v = expand(v)?.to_dtype(DType::F32)?;
        let q = q.to_dtype(DType::F32)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut att = (q.contiguous()?.matmul(&k.t()?.contiguous()?)? * scale)?;
        if causal && t > 1 {
            // query i (absolute position total - t + i) sees keys 0..=that
            let off = total - t;
            let mask: Vec<f32> = (0..t)
                .flat_map(|i| (0..total).map(move |j| if j <= off + i { 0.0 } else { f32::NEG_INFINITY }))
                .collect();
            let mask = Tensor::from_vec(mask, (t, total), x.device())?;
            att = att.broadcast_add(&mask)?;
        }
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&v.contiguous()?)?.to_dtype(dt)?;
        let y = y.transpose(1, 2)?.reshape((b, t, self.heads * self.head_dim))?;
        self.o.forward(&y)
    }
}

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn load(cfg: &LmConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate: linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("gate_proj"))?,
            up: linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("up_proj"))?,
            down: linear_no_bias(cfg.intermediate_size, cfg.hidden_size, vb.pp("down_proj"))?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = candle_nn::ops::silu(&self.gate.forward(x)?)?;
        self.down.forward(&(g * self.up.forward(x)?)?)
    }
}

struct Layer {
    attn: Attention,
    mlp: Mlp,
    ln1: RmsNorm,
    ln2: RmsNorm,
}

pub struct MiniCpm {
    pub cfg: LmConfig,
    embed: Option<Embedding>,
    layers: Vec<Layer>,
    norm: RmsNorm,
    rope: Option<Rope>,
    residual_scale: f64,
    cache: Vec<Option<(Tensor, Tensor)>>,
}

impl MiniCpm {
    pub fn load(cfg: &LmConfig, vb: VarBuilder) -> Result<Self> {
        let embed = if cfg.vocab_size > 0 { Some(embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))?) } else { None };
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let l = vb.pp(format!("layers.{i}"));
                Ok(Layer {
                    attn: Attention::load(cfg, l.pp("self_attn"))?,
                    mlp: Mlp::load(cfg, l.pp("mlp"))?,
                    ln1: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, l.pp("input_layernorm"))?,
                    ln2: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, l.pp("post_attention_layernorm"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let residual_scale =
            if cfg.use_mup { cfg.scale_depth / (cfg.num_hidden_layers as f64).sqrt() } else { 1.0 };
        Ok(Self {
            cfg: cfg.clone(),
            embed,
            norm: RmsNorm::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?,
            rope: if cfg.no_rope { None } else { Some(Rope::new(cfg)) },
            residual_scale,
            cache: (0..cfg.num_hidden_layers).map(|_| None).collect(),
            layers,
        })
    }

    pub fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        let e = self.embed.as_ref().ok_or_else(|| candle_core::Error::Msg("this transformer has no embeddings".into()))?;
        let x = e.forward(ids)?;
        if self.cfg.use_mup {
            x * self.cfg.scale_emb
        } else {
            Ok(x)
        }
    }

    pub fn cache_len(&self) -> usize {
        self.cache[0].as_ref().map(|(k, _)| k.dim(2).unwrap_or(0)).unwrap_or(0)
    }

    pub fn clear_cache(&mut self) {
        for c in &mut self.cache {
            *c = None;
        }
    }

    /// x [b, t, hidden] -> [b, t, hidden] after the final norm.
    /// `use_cache`: positions continue after the cache and keys are stored.
    pub fn forward(&mut self, x: &Tensor, causal: bool, use_cache: bool) -> Result<Tensor> {
        let t = x.dim(1)?;
        let start = if use_cache { self.cache_len() } else { 0 };
        let rope = match &self.rope {
            Some(r) => Some(r.tables(start, t, x.device())?),
            None => None,
        };
        let mut h = x.clone();
        for (i, l) in self.layers.iter().enumerate() {
            let cache = if use_cache { Some(&mut self.cache[i]) } else { None };
            let a = l.attn.forward(&l.ln1.forward(&h)?, rope.as_ref(), causal, cache)?;
            h = (h + (a * self.residual_scale)?)?;
            let m = l.mlp.forward(&l.ln2.forward(&h)?)?;
            h = (h + (m * self.residual_scale)?)?;
        }
        self.norm.forward(&h)
    }
}
