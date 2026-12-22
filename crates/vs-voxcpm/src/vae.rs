//! AudioVAE V2: a causal, depthwise DAC-style VAE. The encoder takes 16 kHz
//! audio to 64-dim latents at 25 Hz; the decoder makes 48 kHz audio from
//! them, conditioned on the output sample rate.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Result, Tensor, D};

use crate::config::VaeConfig;

pub struct Weights {
    map: HashMap<String, Tensor>,
}

impl Weights {
    /// audiovae.safetensors or audiovae.pth (plain or {"state_dict": ...}).
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let list: Vec<(String, Tensor)> = if path.extension().is_some_and(|e| e == "safetensors") {
            candle_core::safetensors::load(path, &Device::Cpu)?.into_iter().collect()
        } else {
            match candle_core::pickle::read_all_with_key(path, Some("state_dict")) {
                Ok(v) if !v.is_empty() => v,
                _ => candle_core::pickle::read_all(path)?,
            }
        };
        let mut map = HashMap::new();
        for (k, t) in list {
            map.insert(k, t.to_dtype(DType::F32)?.to_device(device)?);
        }
        Ok(Self { map })
    }

    pub fn from_map(map: HashMap<String, Tensor>) -> Self {
        Self { map }
    }

    fn get(&self, k: &str) -> Result<&Tensor> {
        self.map.get(k).ok_or_else(|| candle_core::Error::Msg(format!("AudioVAE weight {k} not found")))
    }

    fn has(&self, k: &str) -> bool {
        self.map.contains_key(k)
    }

    /// Weight of a (possibly weight-normed) conv: g * v / ||v|| over all dims but 0.
    fn conv_weight(&self, p: &str) -> Result<Tensor> {
        let (g, v) = if self.has(&format!("{p}.weight_g")) {
            (self.get(&format!("{p}.weight_g"))?, self.get(&format!("{p}.weight_v"))?)
        } else if self.has(&format!("{p}.parametrizations.weight.original0")) {
            (self.get(&format!("{p}.parametrizations.weight.original0"))?, self.get(&format!("{p}.parametrizations.weight.original1"))?)
        } else {
            return Ok(self.get(&format!("{p}.weight"))?.clone());
        };
        let norm = v.sqr()?.sum_keepdim(D::Minus1)?.sum_keepdim(1)?.sqrt()?;
        v.broadcast_mul(&g.broadcast_div(&norm)?)
    }

    fn bias(&self, p: &str) -> Option<Tensor> {
        self.map.get(&format!("{p}.bias")).cloned()
    }
}

/// Causal 1-D conv (left padding only). Depthwise convs (groups == channels)
/// are done tap by tap, which is far faster than one conv per channel.
struct Conv {
    w: Tensor, // [out, in/groups, k]
    b: Option<Tensor>,
    stride: usize,
    dilation: usize,
    left: usize,
    depthwise: bool,
}

impl Conv {
    fn load(w: &Weights, p: &str, stride: usize, dilation: usize, left: usize) -> Result<Self> {
        let weight = w.conv_weight(p)?;
        let depthwise = weight.dim(1)? == 1 && weight.dim(0)? > 1;
        Ok(Self { w: weight, b: w.bias(p), stride, dilation, left, depthwise })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = if self.left > 0 { x.pad_with_zeros(2, self.left, 0)? } else { x.clone() };
        let k = self.w.dim(2)?;
        let y = if self.depthwise && x.dim(1)? == self.w.dim(0)? && self.stride == 1 {
            let t_out = x.dim(2)? - (k - 1) * self.dilation;
            let mut acc: Option<Tensor> = None;
            for j in 0..k {
                let tap = self.w.narrow(2, j, 1)?.reshape((1, (), 1))?; // [1, C, 1]
                let term = x.narrow(2, j * self.dilation, t_out)?.broadcast_mul(&tap)?;
                acc = Some(match acc {
                    Some(a) => (a + term)?,
                    None => term,
                });
            }
            acc.unwrap()
        } else {
            x.conv1d(&self.w, 0, self.stride, self.dilation, 1)?
        };
        match &self.b {
            Some(b) => y.broadcast_add(&b.reshape((1, (), 1))?),
            None => Ok(y),
        }
    }
}

/// Causal transposed conv: kernel 2*stride, output trimmed by `stride` on the right.
struct ConvT {
    w: Tensor, // [in, out, k]
    b: Option<Tensor>,
    stride: usize,
}

impl ConvT {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        let weight = w.conv_weight(p)?;
        let stride = weight.dim(2)? / 2;
        Ok(Self { w: weight, b: w.bias(p), stride })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv_transpose1d(&self.w, 0, 0, self.stride, 1, 1)?;
        let trim = 2 * self.stride.div_ceil(2) - self.stride % 2;
        let y = y.narrow(2, 0, y.dim(2)? - trim)?;
        match &self.b {
            Some(b) => y.broadcast_add(&b.reshape((1, (), 1))?),
            None => Ok(y),
        }
    }
}

fn snake(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    let s = x.broadcast_mul(alpha)?.sin()?.sqr()?;
    x + s.broadcast_mul(&(alpha + 1e-9)?.recip()?)?
}

struct ResUnit {
    a1: Tensor,
    c1: Conv,
    a2: Tensor,
    c2: Conv,
}

impl ResUnit {
    fn load(w: &Weights, p: &str, dilation: usize) -> Result<Self> {
        Ok(Self {
            a1: w.get(&format!("{p}.block.0.alpha"))?.clone(),
            c1: Conv::load(w, &format!("{p}.block.1"), 1, dilation, 6 * dilation)?,
            a2: w.get(&format!("{p}.block.2.alpha"))?.clone(),
            c2: Conv::load(w, &format!("{p}.block.3"), 1, 1, 0)?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.c1.forward(&snake(x, &self.a1)?)?;
        let y = self.c2.forward(&snake(&y, &self.a2)?)?;
        x + y
    }
}

struct EncBlock {
    res: Vec<ResUnit>,
    alpha: Tensor,
    down: Conv,
}

struct DecBlock {
    /// sample-rate conditioning (scale, bias) for the block's input, [1, C, 1]
    sr: Option<(Tensor, Tensor)>,
    alpha: Tensor,
    up: ConvT,
    res: Vec<ResUnit>,
}

pub struct AudioVae {
    enc_first: Conv,
    enc_blocks: Vec<EncBlock>,
    enc_mu: Conv,
    dec_first: Vec<Conv>,
    dec_blocks: Vec<DecBlock>,
    dec_alpha: Tensor,
    dec_last: Conv,
    pub latent_dim: usize,
    /// input samples (16 kHz) per latent frame
    pub enc_hop: usize,
    /// output samples (48 kHz) per latent frame
    pub dec_hop: usize,
    pub sample_rate: u32,
    pub out_sample_rate: u32,
}

impl AudioVae {
    pub fn load(cfg: &VaeConfig, w: &Weights) -> Result<Self> {
        let enc_first = Conv::load(w, "encoder.block.0", 1, 1, 6)?;
        let mut enc_blocks = Vec::new();
        for (i, &s) in cfg.encoder_rates.iter().enumerate() {
            let p = format!("encoder.block.{}.block", i + 1);
            let res = [1usize, 3, 9].iter().enumerate().map(|(j, &d)| ResUnit::load(w, &format!("{p}.{j}"), d)).collect::<Result<Vec<_>>>()?;
            enc_blocks.push(EncBlock {
                res,
                alpha: w.get(&format!("{p}.3.alpha"))?.clone(),
                down: Conv::load(w, &format!("{p}.4"), s, 1, s)?,
            });
        }
        let enc_mu = Conv::load(w, "encoder.fc_mu", 1, 1, 2)?;

        // decoder.model: [dw conv, pw conv] or [conv], blocks..., snake, conv, tanh
        let mut idx = 0;
        let mut dec_first = vec![Conv::load(w, "decoder.model.0", 1, 1, 6)?];
        idx += 1;
        if cfg.depthwise {
            dec_first.push(Conv::load(w, "decoder.model.1", 1, 1, 0)?);
            idx += 1;
        }
        let bucket = match &cfg.sr_bin_boundaries {
            // torch.bucketize(sr, boundaries), right=False: boundaries[i-1] < sr <= boundaries[i]
            Some(b) => Some(b.iter().filter(|&&x| x < cfg.out_sample_rate).count()),
            None => None,
        };
        let mut dec_blocks = Vec::new();
        for _ in &cfg.decoder_rates {
            let p = format!("decoder.model.{idx}.block");
            let sr = match bucket {
                Some(bk) => {
                    let sp = format!("decoder.sr_cond_model.{idx}");
                    let scale = w.get(&format!("{sp}.scale_embed.weight"))?.narrow(0, bk, 1)?.unsqueeze(2)?;
                    let bias = w.get(&format!("{sp}.bias_embed.weight"))?.narrow(0, bk, 1)?.unsqueeze(2)?;
                    Some((scale, bias))
                }
                None => None,
            };
            let res = [1usize, 3, 9].iter().enumerate().map(|(j, &d)| ResUnit::load(w, &format!("{p}.{}", j + 2), d)).collect::<Result<Vec<_>>>()?;
            dec_blocks.push(DecBlock {
                sr,
                alpha: w.get(&format!("{p}.0.alpha"))?.clone(),
                up: ConvT::load(w, &format!("{p}.1"))?,
                res,
            });
            idx += 1;
        }
        let dec_alpha = w.get(&format!("decoder.model.{idx}.alpha"))?.clone();
        let dec_last = Conv::load(w, &format!("decoder.model.{}", idx + 1), 1, 1, 6)?;
        Ok(Self {
            enc_first,
            enc_blocks,
            enc_mu,
            dec_first,
            dec_blocks,
            dec_alpha,
            dec_last,
            latent_dim: cfg.latent_dim,
            enc_hop: cfg.encoder_rates.iter().product(),
            dec_hop: cfg.decoder_rates.iter().product(),
            sample_rate: cfg.sample_rate,
            out_sample_rate: cfg.out_sample_rate,
        })
    }

    /// audio [B, 1, T] at 16 kHz (T a multiple of enc_hop) -> latents [B, D, T / hop].
    pub fn encode(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.enc_first.forward(&x.to_dtype(DType::F32)?)?;
        for b in &self.enc_blocks {
            for r in &b.res {
                h = r.forward(&h)?;
            }
            h = b.down.forward(&snake(&h, &b.alpha)?)?;
        }
        self.enc_mu.forward(&h)
    }

    /// latents [B, D, T] -> audio [B, T * dec_hop] at 48 kHz.
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let mut h = z.to_dtype(DType::F32)?;
        for c in &self.dec_first {
            h = c.forward(&h)?;
        }
        for b in &self.dec_blocks {
            if let Some((s, bias)) = &b.sr {
                h = h.broadcast_mul(s)?.broadcast_add(bias)?;
            }
            h = b.up.forward(&snake(&h, &b.alpha)?)?;
            for r in &b.res {
                h = r.forward(&h)?;
            }
        }
        let y = self.dec_last.forward(&snake(&h, &self.dec_alpha)?)?.tanh()?;
        y.squeeze(1)
    }

    /// How many latent frames of history one output sample depends on.
    pub fn reach_frames(&self) -> usize {
        // first convs: 6 frames; each block: transposed conv (~1 frame) and
        // residual units (6*(1+3+9) = 78 samples at the new rate); last conv 6 samples
        let mut reach = 6.0 + 1.0;
        let mut rate = 1.0;
        for b in &self.dec_blocks {
            reach += 1.0 / rate;
            rate *= b.up.stride as f64;
            reach += 78.0 / rate;
        }
        reach += 6.0 / rate;
        reach.ceil() as usize + 4
    }

    /// Decode in pieces of `chunk` frames so memory doesn't grow with length.
    /// The decoder is causal, so each piece only needs history on the left.
    pub fn decode_chunked(&self, z: &Tensor, chunk: usize) -> Result<Tensor> {
        let t = z.dim(2)?;
        if t <= chunk {
            return self.decode(z);
        }
        let m = self.reach_frames();
        let mut parts = Vec::new();
        let mut a = 0;
        while a < t {
            let _pool = vs_device::Pool::new();
            let b = (a + chunk).min(t);
            let wa = a.saturating_sub(m);
            let y = self.decode(&z.narrow(2, wa, b - wa)?)?;
            parts.push(y.narrow(1, (a - wa) * self.dec_hop, (b - a) * self.dec_hop)?);
            a = b;
        }
        Tensor::cat(&parts, 1)
    }
}
