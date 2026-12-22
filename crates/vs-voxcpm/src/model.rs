//! VoxCPM2: text-semantic LM + residual acoustic LM + local encoder + local
//! DiT (flow matching), generating one 4-frame latent patch per step.

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{linear, linear_no_bias, Linear, VarBuilder};

use crate::config::Config;
use crate::minicpm::MiniCpm;

/// Round an f64 through bf16 (to mirror the reference's bf16 scalar maths).
pub fn bf16r(x: f64) -> f64 {
    half::bf16::from_f64(x).to_f64()
}

struct LocEnc {
    in_proj: Linear,
    special: Tensor,
    encoder: MiniCpm,
}

impl LocEnc {
    /// [B, T, P, D] -> [B, T, H]
    fn forward(&mut self, x: &Tensor) -> Result<Tensor> {
        let (b, t, p, _) = x.dims4()?;
        let x = self.in_proj.forward(x)?;
        let h = x.dim(3)?;
        let sp = self.special.to_dtype(x.dtype())?.expand((b, t, 1, h))?;
        let x = Tensor::cat(&[&sp, &x], 2)?.reshape((b * t, p + 1, h))?;
        let out = self.encoder.forward(&x, false, false)?;
        out.narrow(1, 0, 1)?.reshape((b, t, h))
    }
}

struct TimeMlp {
    l1: Linear,
    l2: Linear,
}

impl TimeMlp {
    fn load(h: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self { l1: linear(h, h, vb.pp("linear_1"))?, l2: linear(h, h, vb.pp("linear_2"))? })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.l2.forward(&candle_nn::ops::silu(&self.l1.forward(x)?)?)
    }
}

struct LocDit {
    in_proj: Linear,
    cond_proj: Linear,
    out_proj: Linear,
    time_mlp: TimeMlp,
    delta_time_mlp: TimeMlp,
    decoder: MiniCpm,
    hidden: usize,
}

impl LocDit {
    /// Sinusoidal embedding [N, H] of scalar times, mirroring the reference's
    /// arithmetic in the model dtype (bf16 rounding at each step when bf16).
    fn sinusoid(&self, ts: &[f64], dtype: DType, dev: &Device) -> Result<Tensor> {
        let half = self.hidden / 2;
        let r = |x: f64| if dtype == DType::BF16 { bf16r(x) } else { x as f32 as f64 };
        let emb = (10000f64).ln() / (half as f64 - 1.0);
        let freqs: Vec<f64> = (0..half).map(|i| r((r(i as f64) * -emb).exp())).collect();
        let mut out = Vec::with_capacity(ts.len() * self.hidden);
        for &t in ts {
            let st = r(1000.0 * t);
            let args: Vec<f64> = freqs.iter().map(|&f| r(st * f)).collect();
            out.extend(args.iter().map(|&a| r(a.sin()) as f32));
            out.extend(args.iter().map(|&a| r(a.cos()) as f32));
        }
        Tensor::from_vec(out, (ts.len(), self.hidden), dev)?.to_dtype(dtype)
    }

    /// x [N, C, P], mu [N, 2H], t [N], cond [N, C, P'], dt [N] -> [N, C, P]
    fn forward(&mut self, x: &Tensor, mu: &Tensor, t: &[f64], cond: &Tensor, dt: &[f64]) -> Result<Tensor> {
        let dtype = x.dtype();
        let dev = x.device().clone();
        let n = x.dim(0)?;
        let xe = self.in_proj.forward(&x.transpose(1, 2)?.contiguous()?)?;
        let ce = self.cond_proj.forward(&cond.transpose(1, 2)?.contiguous()?)?;
        let prefix = ce.dim(1)?;
        let te = self.time_mlp.forward(&self.sinusoid(t, dtype, &dev)?)?;
        let de = self.delta_time_mlp.forward(&self.sinusoid(dt, dtype, &dev)?)?;
        let te = (te + de)?;
        let mu = mu.reshape((n, (), self.hidden))?;
        let m = mu.dim(1)?;
        let seq = Tensor::cat(&[&mu, &te.unsqueeze(1)?, &ce, &xe], 1)?;
        let h = self.decoder.forward(&seq, false, false)?;
        let h = h.narrow(1, prefix + m + 1, h.dim(1)? - prefix - m - 1)?;
        self.out_proj.forward(&h)?.transpose(1, 2)?.contiguous()
    }
}

struct Fsq {
    in_proj: Linear,
    out_proj: Linear,
    scale: f64,
}

impl Fsq {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.in_proj.forward(x)?.tanh()?;
        let h = ((h * self.scale)?.round()? / self.scale)?;
        self.out_proj.forward(&h)
    }
}

pub struct Model {
    pub cfg: Config,
    base_lm: MiniCpm,
    residual_lm: MiniCpm,
    enc: LocEnc,
    dit: LocDit,
    fsq: Fsq,
    enc_to_lm: Linear,
    lm_to_dit: Linear,
    res_to_dit: Linear,
    fusion: Linear,
    stop_proj: Linear,
    stop_head: Linear,
    pub dtype: DType,
    pub device: Device,
}

/// Sampler settings for one patch.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub steps: usize,
    pub cfg: f64,
    pub sway: f64,
}

impl Default for Sampling {
    fn default() -> Self {
        Self { steps: 10, cfg: 2.0, sway: 1.0 }
    }
}

/// Source of standard normal noise for the sampler.
pub trait NoiseSource {
    fn normal(&mut self, n: usize) -> Vec<f32>;
}

impl Model {
    pub fn load(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let h = cfg.lm_config.hidden_size;
        let enc_cfg = cfg.sub_lm(&cfg.encoder_config);
        let dit_cfg = cfg.sub_lm(&cfg.dit_config);
        let eh = cfg.encoder_config.hidden_dim;
        let dh = cfg.dit_config.hidden_dim;
        let ev = vb.pp("feat_encoder");
        let enc = LocEnc {
            in_proj: linear(cfg.feat_dim, eh, ev.pp("in_proj"))?,
            special: ev.get((1, 1, 1, eh), "special_token")?,
            encoder: MiniCpm::load(&enc_cfg, ev.pp("encoder"))?,
        };
        let dv = vb.pp("feat_decoder.estimator");
        let dit = LocDit {
            in_proj: linear(cfg.feat_dim, dh, dv.pp("in_proj"))?,
            cond_proj: linear(cfg.feat_dim, dh, dv.pp("cond_proj"))?,
            out_proj: linear(dh, cfg.feat_dim, dv.pp("out_proj"))?,
            time_mlp: TimeMlp::load(dh, dv.pp("time_mlp"))?,
            delta_time_mlp: TimeMlp::load(dh, dv.pp("delta_time_mlp"))?,
            decoder: MiniCpm::load(&dit_cfg, dv.pp("decoder"))?,
            hidden: dh,
        };
        let sq = cfg.scalar_quantization_latent_dim;
        Ok(Self {
            base_lm: MiniCpm::load(&cfg.lm_config, vb.pp("base_lm"))?,
            residual_lm: MiniCpm::load(&cfg.residual_lm(), vb.pp("residual_lm"))?,
            enc,
            dit,
            fsq: Fsq {
                in_proj: linear(h, sq, vb.pp("fsq_layer.in_proj"))?,
                out_proj: linear(sq, h, vb.pp("fsq_layer.out_proj"))?,
                scale: cfg.scalar_quantization_scale as f64,
            },
            enc_to_lm: linear(eh, h, vb.pp("enc_to_lm_proj"))?,
            lm_to_dit: linear(h, dh, vb.pp("lm_to_dit_proj"))?,
            res_to_dit: linear(h, dh, vb.pp("res_to_dit_proj"))?,
            fusion: linear(2 * h, h, vb.pp("fusion_concat_proj"))?,
            stop_proj: linear(h, h, vb.pp("stop_proj"))?,
            stop_head: linear_no_bias(h, 2, vb.pp("stop_head"))?,
            dtype: vb.dtype(),
            device: vb.device().clone(),
            cfg: cfg.clone(),
        })
    }

    pub fn patch(&self) -> usize {
        self.cfg.patch_size
    }

    pub fn feat_dim(&self) -> usize {
        self.cfg.feat_dim
    }

    /// Local encoder + projection: patches [B, T, P, D] -> [B, T, H_lm].
    pub fn encode_patches(&mut self, feats: &Tensor) -> Result<Tensor> {
        let e = self.enc.forward(&feats.to_dtype(self.dtype)?)?;
        self.enc_to_lm.forward(&e)
    }

    /// One DiT velocity call (exposed for the checks).
    pub fn dit_velocity(&mut self, x: &Tensor, mu: &Tensor, t: &[f64], cond: &Tensor, dt: &[f64]) -> Result<Tensor> {
        self.dit.forward(x, mu, t, cond, dt)
    }

    /// The sampler's time grid, as the reference computes it in the model dtype.
    pub fn t_span(&self, steps: usize, sway: f64) -> Vec<f64> {
        let r = |x: f64| if self.dtype == DType::BF16 { bf16r(x) } else { x as f32 as f64 };
        (0..=steps)
            .map(|i| {
                let t = r(1.0 - i as f64 / steps as f64);
                let a = r(std::f64::consts::FRAC_PI_2 * t);
                let c = r(a.cos());
                let d = r(c - 1.0);
                let e = r(d + t);
                let f = r(sway * e);
                r(t + f)
            })
            .collect()
    }

    /// Flow-matching sampler for one patch. mu [1, 2*H_dit], cond [1, D, P] -> [1, D, P].
    pub fn sample_patch(&mut self, mu: &Tensor, cond: &Tensor, s: Sampling, noise: &mut dyn NoiseSource) -> Result<Tensor> {
        let r = |x: f64| if self.dtype == DType::BF16 { bf16r(x) } else { x as f32 as f64 };
        let (d, p) = (self.cfg.feat_dim, self.cfg.patch_size);
        let mut x = Tensor::from_vec(noise.normal(d * p), (1, d, p), &self.device)?.to_dtype(self.dtype)?;
        let span = self.t_span(s.steps, s.sway);
        let mut t = span[0];
        let mut dt = r(span[0] - span[1]);
        let zero_init = ((span.len() as f64 * 0.04) as usize).max(1);
        let mu2 = Tensor::cat(&[mu, &mu.zeros_like()?], 0)?;
        let cond2 = Tensor::cat(&[cond, cond], 0)?;
        for step in 1..span.len() {
            if step > zero_init {
                let x2 = Tensor::cat(&[&x, &x], 0)?;
                let v = self.dit.forward(&x2, &mu2, &[t, t], &cond2, &[0.0, 0.0])?;
                let (pos, neg) = (v.narrow(0, 0, 1)?, v.narrow(0, 1, 1)?);
                // CFG-zero*: scale the unconditional branch by the optimal projection
                let pf = pos.flatten_all()?.to_dtype(DType::F32)?;
                let nf = neg.flatten_all()?.to_dtype(DType::F32)?;
                let dot = r((&pf * &nf)?.sum_all()?.to_scalar::<f32>()? as f64);
                let nn = r(r(nf.sqr()?.sum_all()?.to_scalar::<f32>()? as f64) + 1e-8);
                let st = r(dot / nn);
                let ns = (&neg * st)?;
                let dphi = (&ns + ((pos - &ns)? * s.cfg)?)?;
                x = (x - (dphi * dt)?)?;
            }
            t = r(t - dt);
            if step < span.len() - 1 {
                dt = r(t - span[step + 1]);
            }
        }
        Ok(x)
    }

    fn stop(&self, lm_hidden: &Tensor) -> Result<bool> {
        let l = self.stop_head.forward(&candle_nn::ops::silu(&self.stop_proj.forward(lm_hidden)?)?)?;
        let l: Vec<f32> = l.flatten_all()?.to_dtype(DType::F32)?.to_vec1()?;
        Ok(l.len() >= 2 && l[1] > l[0])
    }

    /// Run generation. `tokens`, `text_mask`, `audio_mask` have length T;
    /// `feats` is [T, P, D] (zeros where there is text). Returns generated
    /// patches [N, P, D] (f32). `progress(n)` may return false to cancel.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        tokens: &[u32],
        text_mask: &[f32],
        audio_mask: &[f32],
        feats: &Tensor,
        min_len: usize,
        max_len: usize,
        s: Sampling,
        noise: &mut dyn NoiseSource,
        progress: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Option<Tensor>> {
        let dev = self.device.clone();
        let dt = self.dtype;
        let t = tokens.len();
        let ids = Tensor::from_vec(tokens.to_vec(), (1, t), &dev)?;
        let tm = Tensor::from_vec(text_mask.to_vec(), (1, t, 1), &dev)?.to_dtype(dt)?;
        let am = Tensor::from_vec(audio_mask.to_vec(), (1, t, 1), &dev)?.to_dtype(dt)?;
        let feats = feats.to_device(&dev)?.to_dtype(dt)?.unsqueeze(0)?; // [1, T, P, D]

        let feat_embed = self.encode_patches(&feats)?;
        let text_embed = self.base_lm.embed(&ids)?;
        let combined = (text_embed.broadcast_mul(&tm)? + feat_embed.broadcast_mul(&am)?)?;

        self.base_lm.clear_cache();
        self.residual_lm.clear_cache();
        let enc_out = self.base_lm.forward(&combined, true, true)?;
        let enc_out = (self.fsq.forward(&enc_out)?.broadcast_mul(&am)? + enc_out.broadcast_mul(&tm)?)?;
        let mut lm_hidden = enc_out.narrow(1, t - 1, 1)?.squeeze(1)?;
        let res_in = self.fusion.forward(&Tensor::cat(&[&enc_out, &feat_embed.broadcast_mul(&am)?], D::Minus1)?)?;
        let res_out = self.residual_lm.forward(&res_in, true, true)?;
        let mut res_hidden = res_out.narrow(1, t - 1, 1)?.squeeze(1)?;
        let mut prefix_cond = feats.narrow(1, t - 1, 1)?.squeeze(1)?; // [1, P, D]

        let mut out = Vec::new();
        for i in 0..max_len {
            let _pool = vs_device::Pool::new();
            if !progress(i) {
                return Ok(None);
            }
            let mu = Tensor::cat(&[&self.lm_to_dit.forward(&lm_hidden)?, &self.res_to_dit.forward(&res_hidden)?], D::Minus1)?;
            let cond = prefix_cond.transpose(1, 2)?.contiguous()?;
            let pred = self.sample_patch(&mu, &cond, s, noise)?.transpose(1, 2)?.contiguous()?; // [1, P, D]
            let curr = self.encode_patches(&pred.unsqueeze(1)?)?.squeeze(1)?; // [1, H]
            out.push(pred.to_dtype(DType::F32)?);
            prefix_cond = pred;
            if i > min_len && self.stop(&lm_hidden)? {
                break;
            }
            let h = self.base_lm.forward(&curr.unsqueeze(1)?, true, true)?.squeeze(1)?;
            lm_hidden = self.fsq.forward(&h)?;
            let r_in = self.fusion.forward(&Tensor::cat(&[&lm_hidden, &curr], D::Minus1)?)?;
            res_hidden = self.residual_lm.forward(&r_in.unsqueeze(1)?, true, true)?.squeeze(1)?;
        }
        self.base_lm.clear_cache();
        self.residual_lm.clear_cache();
        Ok(Some(Tensor::cat(&out, 0)?))
    }

    /// Prefill only (for the checks): returns (enc_out after fsq mix, residual out).
    pub fn prefill_for_check(&mut self, tokens: &[u32], text_mask: &[f32], audio_mask: &[f32], feats: &Tensor) -> Result<(Tensor, Tensor)> {
        let dev = self.device.clone();
        let dt = self.dtype;
        let t = tokens.len();
        let ids = Tensor::from_vec(tokens.to_vec(), (1, t), &dev)?;
        let tm = Tensor::from_vec(text_mask.to_vec(), (1, t, 1), &dev)?.to_dtype(dt)?;
        let am = Tensor::from_vec(audio_mask.to_vec(), (1, t, 1), &dev)?.to_dtype(dt)?;
        let feats = feats.to_device(&dev)?.to_dtype(dt)?.unsqueeze(0)?;
        let feat_embed = self.encode_patches(&feats)?;
        let text_embed = self.base_lm.embed(&ids)?;
        let combined = (text_embed.broadcast_mul(&tm)? + feat_embed.broadcast_mul(&am)?)?;
        let enc_out = self.base_lm.forward(&combined, true, false)?;
        let enc_out = (self.fsq.forward(&enc_out)?.broadcast_mul(&am)? + enc_out.broadcast_mul(&tm)?)?;
        let res_in = self.fusion.forward(&Tensor::cat(&[&enc_out, &feat_embed.broadcast_mul(&am)?], D::Minus1)?)?;
        let res_out = self.residual_lm.forward(&res_in, true, false)?;
        Ok((enc_out, res_out))
    }
}
