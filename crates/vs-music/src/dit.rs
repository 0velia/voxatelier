//! ACE-Step 1.5 diffusion transformer (AceStepDiTModel): patchified latents,
//! AdaLN-modulated self-attention (alternating sliding / full), cross-
//! attention to the condition sequence, SwiGLU MLP.

use candle_core::{DType, Module, Result, Tensor, D};
use candle_nn::{linear, Linear, VarBuilder};

use crate::config::AceConfig;
use crate::layers::{rope_tables, sliding_mask, Attention, Mlp, RmsNorm};

/// Round through bf16 (the reference does its time arithmetic in the model dtype).
pub fn bf16r(x: f64) -> f64 {
    half::bf16::from_f64(x).to_f64()
}

struct TimeEmbed {
    l1: Linear,
    l2: Linear,
    proj: Linear,
}

impl TimeEmbed {
    fn load(h: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self { l1: linear(256, h, vb.pp("linear_1"))?, l2: linear(h, h, vb.pp("linear_2"))?, proj: linear(h, 6 * h, vb.pp("time_proj"))? })
    }

    /// t (already in the model dtype's precision) -> (temb [1, H], proj [1, 6, H])
    fn forward(&self, t: f64, dtype: DType, dev: &candle_core::Device) -> Result<(Tensor, Tensor)> {
        let st = if dtype == DType::BF16 { bf16r(t * 1000.0) } else { (t * 1000.0) as f32 as f64 } as f32;
        let half = 128;
        let mut e = Vec::with_capacity(256);
        let freqs: Vec<f32> = (0..half).map(|i| (-(10000f32).ln() * i as f32 / half as f32).exp()).collect();
        e.extend(freqs.iter().map(|f| (st * f).cos()));
        e.extend(freqs.iter().map(|f| (st * f).sin()));
        let x = Tensor::from_vec(e, (1, 256), dev)?.to_dtype(dtype)?;
        let temb = self.l2.forward(&candle_nn::ops::silu(&self.l1.forward(&x)?)?)?;
        let p = self.proj.forward(&candle_nn::ops::silu(&temb)?)?;
        let h = temb.dim(1)?;
        Ok((temb, p.reshape((1, 6, h))?))
    }
}

struct Layer {
    sa_norm: RmsNorm,
    sa: Attention,
    ca_norm: RmsNorm,
    ca: Attention,
    mlp_norm: RmsNorm,
    mlp: Mlp,
    table: Tensor,
    sliding: bool,
}

pub struct Dit {
    layers: Vec<Layer>,
    proj_in_w: Tensor,
    proj_in_b: Tensor,
    proj_out_w: Tensor,
    proj_out_b: Tensor,
    time: TimeEmbed,
    time_r: TimeEmbed,
    cond: Linear,
    norm_out: RmsNorm,
    table: Tensor,
    cfg: AceConfig,
}

/// Cross-attention keys/values per layer, computed once per song.
pub struct CrossCache(Vec<(Tensor, Tensor)>);

impl Dit {
    pub fn load(c: &AceConfig, vb: VarBuilder) -> Result<Self> {
        let h = c.hidden_size;
        let layers = (0..c.num_hidden_layers)
            .map(|i| {
                let v = vb.pp(format!("layers.{i}"));
                Ok(Layer {
                    sa_norm: RmsNorm::load(h, c.rms_norm_eps, v.pp("self_attn_norm"))?,
                    sa: Attention::load(c, h, v.pp("self_attn"))?,
                    ca_norm: RmsNorm::load(h, c.rms_norm_eps, v.pp("cross_attn_norm"))?,
                    ca: Attention::load(c, h, v.pp("cross_attn"))?,
                    mlp_norm: RmsNorm::load(h, c.rms_norm_eps, v.pp("mlp_norm"))?,
                    mlp: Mlp::load(h, c.intermediate_size, v.pp("mlp"))?,
                    table: v.get((1, 6, h), "scale_shift_table")?,
                    sliding: c.is_sliding(i),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let p = c.patch_size;
        let enc = c.encoder_hidden_size.unwrap_or(h);
        Ok(Self {
            layers,
            proj_in_w: vb.get((h, c.in_channels, p), "proj_in.1.weight")?,
            proj_in_b: vb.get(h, "proj_in.1.bias")?,
            proj_out_w: vb.get((h, c.audio_acoustic_hidden_dim, p), "proj_out.1.weight")?,
            proj_out_b: vb.get(c.audio_acoustic_hidden_dim, "proj_out.1.bias")?,
            time: TimeEmbed::load(h, vb.pp("time_embed"))?,
            time_r: TimeEmbed::load(h, vb.pp("time_embed_r"))?,
            cond: linear(enc, h, vb.pp("condition_embedder"))?,
            norm_out: RmsNorm::load(h, c.rms_norm_eps, vb.pp("norm_out"))?,
            table: vb.get((1, 2, h), "scale_shift_table")?,
            cfg: c.clone(),
        })
    }

    /// Precompute the cross-attention keys/values for a condition sequence [1, L, H_enc].
    pub fn cross_cache(&self, enc: &Tensor) -> Result<CrossCache> {
        let e = self.cond.forward(enc)?;
        Ok(CrossCache(self.layers.iter().map(|l| l.ca.kv(&e, None)).collect::<Result<Vec<_>>>()?))
    }

    /// Velocity for noisy latents x [1, T, 64] at time t, with context [1, T, 128].
    pub fn forward(&self, x: &Tensor, t: f64, ctx: &Tensor, cross: &CrossCache) -> Result<Tensor> {
        let dtype = x.dtype();
        let dev = x.device().clone();
        let (t1, p1) = self.time.forward(t, dtype, &dev)?;
        let (t2, p2) = self.time_r.forward(0.0, dtype, &dev)?;
        let temb = (t1 + t2)?;
        let tproj = (p1 + p2)?;

        let mut h = Tensor::cat(&[ctx, x], D::Minus1)?; // [1, T, C]
        let orig = h.dim(1)?;
        let p = self.cfg.patch_size;
        if orig % p != 0 {
            h = h.pad_with_zeros(1, 0, p - orig % p)?;
        }
        let h0 = h.transpose(1, 2)?.contiguous()?.conv1d(&self.proj_in_w, 0, p, 1, 1)?;
        let mut h = h0.broadcast_add(&self.proj_in_b.reshape((1, (), 1))?)?.transpose(1, 2)?.contiguous()?;
        let n = h.dim(1)?;
        let rope = rope_tables(self.cfg.head_dim, self.cfg.rope_theta, n, dtype, &dev)?;
        let window = self.cfg.window();
        let smask = if n > window + 1 { Some(sliding_mask(n, window, &dev)?) } else { None };

        for (l, kv) in self.layers.iter().zip(&cross.0) {
            let m = l.table.broadcast_add(&tproj)?; // [1, 6, H]
            let part = |i: usize| m.narrow(1, i, 1);
            let (sh, sc, g) = (part(0)?, part(1)?, part(2)?);
            let (csh, csc, cg) = (part(3)?, part(4)?, part(5)?);
            let a_in = l.sa_norm.forward(&h)?.broadcast_mul(&(sc + 1.0)?)?.broadcast_add(&sh)?;
            let mask = if l.sliding { smask.as_ref() } else { None };
            let a = l.sa.forward(&a_in, Some(&rope), mask, None)?;
            h = (h + a.broadcast_mul(&g)?)?;
            let c = l.ca.forward(&l.ca_norm.forward(&h)?, None, None, Some(kv))?;
            h = (h + c)?;
            let f_in = l.mlp_norm.forward(&h)?.broadcast_mul(&(csc + 1.0)?)?.broadcast_add(&csh)?;
            h = (h + l.mlp.forward(&f_in)?.broadcast_mul(&cg)?)?;
        }
        let m = self.table.broadcast_add(&temb.unsqueeze(1)?)?;
        let (sh, sc) = (m.narrow(1, 0, 1)?, m.narrow(1, 1, 1)?);
        let h = self.norm_out.forward(&h)?.broadcast_mul(&(sc + 1.0)?)?.broadcast_add(&sh)?;
        let y = h.transpose(1, 2)?.contiguous()?.conv_transpose1d(&self.proj_out_w, 0, 0, p, 1, 1)?;
        let y = y.broadcast_add(&self.proj_out_b.reshape((1, (), 1))?)?.transpose(1, 2)?;
        y.narrow(1, 0, orig)?.contiguous()
    }
}
