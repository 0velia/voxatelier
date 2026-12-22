//! The Wan-style audio diffusion transformer of MOSS-SoundEffect v2
//! (`WanAudioModel` + `model_fn_wan_video`), with diffusers weight names.
//!
//! Like the reference under bf16 autocast, the residual stream, norms and
//! timestep modulation stay in f32 while the large matrix products run in the
//! weights' dtype (bf16 on the GPU).

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{conv1d, linear, Conv1d, Conv1dConfig, Linear, VarBuilder};

use crate::config::DitConfig;

/// Linear that takes and returns f32 but computes in the weight dtype.
enum Lin {
    Plain { inner: Linear, dtype: DType },
    Metal(metal::Lin),
}

impl Lin {
    fn load(i: usize, o: usize, vb: VarBuilder) -> Result<Self> {
        if vb.device().is_metal() {
            return Ok(Self::Metal(metal::Lin::load(i, o, vb)?));
        }
        let dtype = vb.dtype();
        Ok(Self::Plain { inner: linear(i, o, vb)?, dtype })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Plain { inner, dtype } => inner.forward(&x.to_dtype(*dtype)?)?.to_dtype(DType::F32),
            Self::Metal(l) if x.rank() == 2 => l.forward(&x.unsqueeze(0)?)?.squeeze(0),
            Self::Metal(l) => l.forward(x),
        }
    }
}

/// LayerNorm in f32, optionally with weight and bias.
fn layer_norm(x: &Tensor, eps: f64, affine: Option<(&Tensor, &Tensor)>) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let y = xc.broadcast_div(&(var + eps)?.sqrt()?)?;
    match affine {
        Some((w, b)) => y.broadcast_mul(w)?.broadcast_add(b),
        None => Ok(y),
    }
}

/// torch.nn.RMSNorm over the whole width, in f32.
struct Rms {
    weight: Tensor,
    eps: f64,
}

impl Rms {
    fn load(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self { weight: vb.get(dim, "weight")?.to_dtype(DType::F32)?, eps })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
        x.broadcast_div(&(ms + self.eps)?.sqrt()?)?.broadcast_mul(&self.weight)
    }
}

/// The same layers for Metal, where candle's broadcasting and transposing
/// kernels cost more than the model's own maths. Same formulas, fused kernels.
mod metal {
    use super::*;

    /// `Lin` with the bias as an extra weight column, fed by a column of ones.
    pub struct Lin {
        weight_t: Tensor, // [in + 1, out]
        dtype: DType,
    }

    impl Lin {
        pub fn load(i: usize, o: usize, vb: VarBuilder) -> Result<Self> {
            // joined on the CPU: a tensor made on the GPU gets a buffer rounded
            // up to a power of two, which would cost over 1 GB in this model
            let (dtype, gpu) = (vb.dtype(), vb.device().clone());
            let vb = vb.set_device(Device::Cpu);
            let (w, b) = (vb.get((o, i), "weight")?, vb.get(o, "bias")?);
            let weight_t = Tensor::cat(&[&w, &b.reshape((o, 1))?], 1)?.to_device(&gpu)?.t()?;
            Ok(Self { weight_t, dtype })
        }
        /// [B, S, in] f32 -> [B, S, out] f32
        pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
            let (b, s, i) = x.dims3()?;
            let x = x.to_dtype(self.dtype)?.reshape((b * s, i))?;
            let ones = Tensor::ones((b * s, 1), self.dtype, x.device())?;
            Tensor::cat(&[&x, &ones], 1)?.matmul(&self.weight_t)?.to_dtype(DType::F32)?.reshape((b, s, ()))
        }
    }

    /// Can candle's fused attention kernel take heads this wide?
    pub fn fits(head_dim: usize) -> bool {
        matches!(head_dim, 32 | 64 | 72 | 80 | 96 | 128 | 256)
    }

    /// The kernel keeps its scores and softmax in f32, like the plain version.
    pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize, dtype: DType) -> Result<Tensor> {
        let (b, sq, w) = q.dims3()?;
        let d = w / heads;
        // the kernel reads strided heads, so nothing is copied here
        let split = |t: &Tensor| t.to_dtype(dtype)?.reshape((b, t.dim(1)?, heads, d))?.transpose(1, 2);
        let y = candle_nn::ops::sdpa(&split(q)?, &split(k)?, &split(v)?, None, false, 1.0 / (d as f32).sqrt(), 1.0)?;
        // back to [B, S, W] with plain column copies, far quicker than a transpose
        let one = |i: usize| -> Result<Tensor> {
            let y = y.get(i)?;
            Tensor::cat(&(0..heads).map(|j| y.get(j)).collect::<Result<Vec<_>>>()?, 1)
        };
        let y = Tensor::stack(&(0..b).map(one).collect::<Result<Vec<_>>>()?, 0)?;
        debug_assert_eq!(y.dims(), [b, sq, w]);
        y.to_dtype(DType::F32)
    }

    /// x [B, F, dim] f32, ctx [B, L, dim] f32, t_mod [1, 6, dim] f32.
    #[allow(clippy::too_many_arguments)]
    pub fn block(blk: &Block, x: &Tensor, ctx: &Tensor, t_mod: &Tensor, cos: &Tensor, sin: &Tensor, c: &DitConfig, dtype: DType) -> Result<Tensor> {
        let m = blk.modulation.add(t_mod)?.squeeze(0)?; // [6, dim]
        let part = |i: usize| m.narrow(0, i, 1)?.squeeze(0);
        let (h, eps) = (c.num_heads, c.eps as f32);
        // scale and shift are the norm's own weight and bias
        let norm = |x: &Tensor, shift: usize, scale: usize| candle_nn::ops::layer_norm(x, &(part(scale)? + 1.0)?, &part(shift)?, eps);
        let rms = |n: &Rms, x: &Tensor| candle_nn::ops::rms_norm(x, &n.weight, n.eps as f32);
        // every head turns by the same angles, so all heads go through as one wide head
        let rope = |x: &Tensor| candle_nn::rotary_emb::rope_i(&x.unsqueeze(1)?, cos, sin)?.squeeze(1);

        let inp = norm(x, 0, 1)?;
        let a = &blk.self_attn;
        let (q, k) = (rope(&rms(&a.norm_q, &a.q.forward(&inp)?)?)?, rope(&rms(&a.norm_k, &a.k.forward(&inp)?)?)?);
        let y = a.o.forward(&attention(&q, &k, &a.v.forward(&inp)?, h, dtype)?)?;
        let x = (x + y.broadcast_mul(&part(2)?)?)?;

        let inp = candle_nn::ops::layer_norm(&x, &blk.norm3_w, &blk.norm3_b, eps)?;
        let a = &blk.cross_attn;
        let (q, k) = (rms(&a.norm_q, &a.q.forward(&inp)?)?, rms(&a.norm_k, &a.k.forward(ctx)?)?);
        let x = (&x + a.o.forward(&attention(&q, &k, &a.v.forward(ctx)?, h, dtype)?)?)?;

        let y = blk.ffn2.forward(&blk.ffn1.forward(&norm(&x, 3, 4)?)?.gelu()?)?;
        &x + y.broadcast_mul(&part(5)?)?
    }
}

/// [B, S, H*D] f32 -> attention over heads -> [B, S, H*D] f32.
fn attention(q: &Tensor, k: &Tensor, v: &Tensor, heads: usize, dtype: DType) -> Result<Tensor> {
    let (b, sq, w) = q.dims3()?;
    let sk = k.dim(1)?;
    let d = w / heads;
    let split = |t: &Tensor, s: usize| -> Result<Tensor> {
        t.reshape((b, s, heads, d))?.transpose(1, 2)?.contiguous()?.to_dtype(dtype)
    };
    let (q, k, v) = (split(q, sq)?, split(k, sk)?, split(v, sk)?);
    let scores = (q.matmul(&k.t()?)?.to_dtype(DType::F32)? * (1.0 / (d as f64).sqrt()))?;
    let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(dtype)?;
    probs.matmul(&v)?.transpose(1, 2)?.reshape((b, sq, w))?.to_dtype(DType::F32)
}

struct SelfAttn {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    norm_q: Rms,
    norm_k: Rms,
}

struct CrossAttn {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    norm_q: Rms,
    norm_k: Rms,
}

struct Block {
    self_attn: SelfAttn,
    cross_attn: CrossAttn,
    norm3_w: Tensor,
    norm3_b: Tensor,
    ffn1: Lin,
    ffn2: Lin,
    modulation: Tensor, // [1, 6, dim] f32
}

fn load_attn(dim: usize, eps: f64, vb: VarBuilder) -> Result<(Lin, Lin, Lin, Lin, Rms, Rms)> {
    Ok((
        Lin::load(dim, dim, vb.pp("to_q"))?,
        Lin::load(dim, dim, vb.pp("to_k"))?,
        Lin::load(dim, dim, vb.pp("to_v"))?,
        Lin::load(dim, dim, vb.pp("to_out.0"))?,
        Rms::load(dim, eps, vb.pp("norm_q"))?,
        Rms::load(dim, eps, vb.pp("norm_k"))?,
    ))
}

impl Block {
    fn load(c: &DitConfig, vb: VarBuilder) -> Result<Self> {
        let (q, k, v, o, norm_q, norm_k) = load_attn(c.dim, c.eps, vb.pp("attn1"))?;
        let self_attn = SelfAttn { q, k, v, o, norm_q, norm_k };
        let (q, k, v, o, norm_q, norm_k) = load_attn(c.dim, c.eps, vb.pp("attn2"))?;
        let cross_attn = CrossAttn { q, k, v, o, norm_q, norm_k };
        Ok(Self {
            self_attn,
            cross_attn,
            norm3_w: vb.get(c.dim, "norm2.weight")?.to_dtype(DType::F32)?,
            norm3_b: vb.get(c.dim, "norm2.bias")?.to_dtype(DType::F32)?,
            ffn1: Lin::load(c.dim, c.ffn_dim, vb.pp("ffn.net.0.proj"))?,
            ffn2: Lin::load(c.ffn_dim, c.dim, vb.pp("ffn.net.2"))?,
            modulation: vb.get((1, 6, c.dim), "scale_shift_table")?.to_dtype(DType::F32)?,
        })
    }

    /// x [B, F, dim] f32, ctx [B, L, dim] f32, t_mod [B, 6, dim] f32.
    #[allow(clippy::too_many_arguments)]
    fn forward(&self, x: &Tensor, ctx: &Tensor, t_mod: &Tensor, cos: &Tensor, sin: &Tensor, c: &DitConfig, dtype: DType) -> Result<Tensor> {
        let m = self.modulation.broadcast_add(t_mod)?; // [B, 6, dim]
        let part = |i: usize| m.narrow(1, i, 1); // [B, 1, dim]
        let (shift_msa, scale_msa, gate_msa) = (part(0)?, part(1)?, part(2)?);
        let (shift_mlp, scale_mlp, gate_mlp) = (part(3)?, part(4)?, part(5)?);
        let h = c.num_heads;

        // self-attention with RoPE
        let inp = layer_norm(x, c.eps, None)?.broadcast_mul(&(scale_msa + 1.0)?)?.broadcast_add(&shift_msa)?;
        let a = &self.self_attn;
        let q = rope(&a.norm_q.forward(&a.q.forward(&inp)?)?, cos, sin, h)?;
        let k = rope(&a.norm_k.forward(&a.k.forward(&inp)?)?, cos, sin, h)?;
        let v = a.v.forward(&inp)?;
        let y = a.o.forward(&attention(&q, &k, &v, h, dtype)?)?;
        let x = (x + y.broadcast_mul(&gate_msa)?)?;

        // cross-attention to the prompt
        let inp = layer_norm(&x, c.eps, Some((&self.norm3_w, &self.norm3_b)))?;
        let a = &self.cross_attn;
        let q = a.norm_q.forward(&a.q.forward(&inp)?)?;
        let k = a.norm_k.forward(&a.k.forward(ctx)?)?;
        let v = a.v.forward(ctx)?;
        let x = (&x + a.o.forward(&attention(&q, &k, &v, h, dtype)?)?)?;

        // feed-forward
        let inp = layer_norm(&x, c.eps, None)?.broadcast_mul(&(scale_mlp + 1.0)?)?.broadcast_add(&shift_mlp)?;
        let y = self.ffn2.forward(&self.ffn1.forward(&inp)?.gelu()?)?; // tanh approximation, like the reference
        &x + y.broadcast_mul(&gate_mlp)?
    }
}

/// Interleaved RoPE per head on [B, S, H*D] f32 with cos/sin [S, D/2].
fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor, heads: usize) -> Result<Tensor> {
    let (b, s, w) = x.dims3()?;
    let d = w / heads;
    let xh = x.reshape((b, s, heads, d))?.transpose(1, 2)?.contiguous()?; // [B, H, S, D]
    let y = candle_nn::rotary_emb::rope_i(&xh, cos, sin)?;
    y.transpose(1, 2)?.reshape((b, s, w))
}

/// [cos(t * w_k), sin(t * w_k)] with w_k = 10000^(-k / (dim/2)), in f64 then f32.
pub fn sinusoidal(dim: usize, t: f64) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0f32; dim];
    for k in 0..half {
        let w = 10000f64.powf(-(k as f64) / half as f64);
        out[k] = (t * w).cos() as f32;
        out[half + k] = (t * w).sin() as f32;
    }
    out
}

pub struct Dit {
    patch: Conv1d,
    text1: Lin,
    text2: Lin,
    time1: Lin,
    time2: Lin,
    time_proj: Lin,
    blocks: Vec<Block>,
    head: Lin,
    head_mod: Tensor, // [1, 2, dim]
    pub cfg: DitConfig,
    dtype: DType,
    device: Device,
}

impl Dit {
    pub fn load(cfg: DitConfig, vb: VarBuilder) -> Result<Self> {
        let p = cfg.patch();
        let pc = Conv1dConfig { stride: p, ..Default::default() };
        let ce = vb.pp("condition_embedder");
        let blocks = (0..cfg.num_layers).map(|i| Block::load(&cfg, vb.pp(format!("blocks.{i}")))).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patch: conv1d(cfg.in_dim, cfg.dim, p, pc, vb.pp("patch_embedding"))?,
            text1: Lin::load(cfg.text_dim, cfg.dim, ce.pp("text_embedder.linear_1"))?,
            text2: Lin::load(cfg.dim, cfg.dim, ce.pp("text_embedder.linear_2"))?,
            time1: Lin::load(cfg.freq_dim, cfg.dim, ce.pp("time_embedder.linear_1"))?,
            time2: Lin::load(cfg.dim, cfg.dim, ce.pp("time_embedder.linear_2"))?,
            time_proj: Lin::load(cfg.dim, cfg.dim * 6, ce.pp("time_proj"))?,
            head: Lin::load(cfg.dim, cfg.out_dim * p, vb.pp("proj_out"))?,
            head_mod: vb.get((1, 2, cfg.dim), "scale_shift_table")?.to_dtype(DType::F32)?,
            blocks,
            dtype: vb.dtype(),
            device: vb.device().clone(),
            cfg,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Prompt features [B, L, text_dim] f32 -> [B, L, dim] f32. Done once per prompt.
    pub fn embed_text(&self, ctx: &Tensor) -> Result<Tensor> {
        self.text2.forward(&self.text1.forward(ctx)?.gelu()?)
    }

    /// Velocity for latents [B, in_dim, T] f32 at `timestep` (0..1000), given
    /// embedded prompts [B, L, dim]. Returns [B, out_dim, T] f32.
    pub fn forward(&self, latents: &Tensor, timestep: f64, ctx: &Tensor) -> Result<Tensor> {
        let c = &self.cfg;
        let (b, _, t_len) = latents.dims3()?;
        let dev = &self.device;
        // timestep embedding, f32
        let te = Tensor::from_vec(sinusoidal(c.freq_dim, timestep), (1, c.freq_dim), dev)?;
        let t = self.time2.forward(&candle_nn::ops::silu(&self.time1.forward(&te)?)?)?; // [1, dim]
        let t_mod = self.time_proj.forward(&candle_nn::ops::silu(&t)?)?.reshape((1, 6, c.dim))?;

        // patchify: Conv1d then [B, F, dim]
        let x = self.patch.forward(&latents.to_dtype(self.dtype)?)?.to_dtype(DType::F32)?;
        let f = x.dim(2)?;
        let mut x = x.transpose(1, 2)?.contiguous()?;

        // 1-D RoPE over frame positions, full head width
        let hd = c.head_dim();
        let inv: Vec<f64> = (0..hd).step_by(2).map(|i| 1.0 / 10000f64.powf(i as f64 / hd as f64)).collect();
        let half = inv.len();
        let ang: Vec<f32> = (0..f).flat_map(|p| inv.iter().map(move |w| (p as f64 * w) as f32)).collect();
        let ang = Tensor::from_vec(ang, (f, half), dev)?;
        let (cos, sin) = (ang.cos()?, ang.sin()?);

        if dev.is_metal() && metal::fits(hd) {
            let wide = |t: &Tensor| Tensor::cat(&vec![t; c.num_heads], 1);
            let (cos, sin) = (wide(&cos)?, wide(&sin)?);
            for blk in &self.blocks {
                x = metal::block(blk, &x, ctx, &t_mod, &cos, &sin, c, self.dtype)?;
            }
            return self.finish(x, &t, b, f, t_len);
        }
        let t_mod = t_mod.broadcast_as((b, 6, c.dim))?.contiguous()?;
        for blk in &self.blocks {
            x = blk.forward(&x, ctx, &t_mod, &cos, &sin, c, self.dtype)?;
        }
        self.finish(x, &t, b, f, t_len)
    }

    /// The output layer: [B, F, dim] f32 -> [B, out_dim, T] f32.
    fn finish(&self, x: Tensor, t: &Tensor, b: usize, f: usize, t_len: usize) -> Result<Tensor> {
        let c = &self.cfg;
        // head: modulation from t (not t_mod)
        let hm = self.head_mod.broadcast_add(&t.unsqueeze(1)?)?; // [1, 2, dim]
        let (shift, scale) = (hm.narrow(1, 0, 1)?, hm.narrow(1, 1, 1)?);
        let x = layer_norm(&x, c.eps, None)?.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(&shift)?;
        let x = self.head.forward(&x)?; // [B, F, p * out]
        // unpatchify: b f (p c) -> b c (f p)
        let p = c.patch();
        let x = x.reshape((b, f, p, c.out_dim))?.permute((0, 3, 1, 2))?.reshape((b, c.out_dim, f * p))?;
        debug_assert_eq!(f * p, t_len);
        Ok(x)
    }
}
