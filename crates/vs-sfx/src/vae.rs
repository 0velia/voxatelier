//! The DAC VAE decoder of MOSS-SoundEffect v2 (`DAC.decode`, continuous):
//! latents [B, 128, T] -> post_quant_conv -> DAC decoder -> tanh -> audio.
//!
//! The layer sizes are read from the weights, so no extra config is needed.
//! Weight-normed convolutions are folded (w = g * v / |v|) at load time.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig};

pub struct Weights {
    map: HashMap<String, Tensor>,
}

impl Weights {
    /// Read `vae_128d_48k.pth` (audiotools save: {"state_dict": ...}) or a
    /// safetensors file, onto `device` in f32.
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let list: Vec<(String, Tensor)> = if path.extension().is_some_and(|e| e == "safetensors") {
            candle_core::safetensors::load(path, &Device::Cpu)?.into_iter().collect()
        } else {
            match candle_core::pickle::read_all_with_key(path, Some("state_dict")) {
                Ok(v) if !v.is_empty() => v,
                _ => candle_core::pickle::read_all(path).map_err(|e| {
                    candle_core::Error::Msg(format!(
                        "could not read {}: {e}. The file is probably damaged or unfinished: download the sound effect model again in Settings",
                        path.display()
                    ))
                })?,
            }
        };
        let mut map = HashMap::new();
        for (k, t) in list {
            // 1.2 GB that only making latents from audio would need
            if device.is_metal() && k.starts_with("encoder.") {
                continue;
            }
            map.insert(k, t.to_dtype(DType::F32)?.to_device(device)?);
        }
        Ok(Self { map })
    }

    pub fn from_map(map: HashMap<String, Tensor>) -> Self {
        Self { map }
    }

    fn get(&self, k: &str) -> Result<&Tensor> {
        self.map.get(k).ok_or_else(|| candle_core::Error::Msg(format!("VAE weight {k} not found")))
    }

    fn has(&self, k: &str) -> bool {
        self.map.contains_key(k)
    }

    /// The weight of a (possibly weight-normed) convolution `prefix`.
    fn conv_weight(&self, prefix: &str) -> Result<Tensor> {
        if let Ok(w) = self.get(&format!("{prefix}.weight")) {
            return Ok(w.clone());
        }
        let (g, v) = if self.has(&format!("{prefix}.weight_g")) {
            (self.get(&format!("{prefix}.weight_g"))?, self.get(&format!("{prefix}.weight_v"))?)
        } else {
            (
                self.get(&format!("{prefix}.parametrizations.weight.original0"))?,
                self.get(&format!("{prefix}.parametrizations.weight.original1"))?,
            )
        };
        // norm over every dim except 0, as torch weight_norm(dim=0)
        let norm = v.sqr()?.sum_keepdim(D::Minus1)?.sum_keepdim(1)?.sqrt()?;
        v.broadcast_div(&norm)?.broadcast_mul(g)
    }

    fn bias(&self, prefix: &str) -> Option<Tensor> {
        self.map.get(&format!("{prefix}.bias")).cloned()
    }

    fn conv(&self, prefix: &str, padding: usize, dilation: usize) -> Result<Conv1d> {
        let cfg = Conv1dConfig { padding, dilation, ..Default::default() };
        Ok(Conv1d::new(self.conv_weight(prefix)?, self.bias(prefix), cfg))
    }

    fn alpha(&self, prefix: &str) -> Result<Tensor> {
        self.get(&format!("{prefix}.alpha")).cloned()
    }
}

fn snake(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    let s = x.broadcast_mul(alpha)?.sin()?.sqr()?;
    x + s.broadcast_mul(&(alpha + 1e-9)?.recip()?)?
}

struct ResUnit {
    a1: Tensor,
    c1: Conv1d,
    a2: Tensor,
    c2: Conv1d,
}

impl ResUnit {
    fn load(w: &Weights, p: &str, dilation: usize) -> Result<Self> {
        Ok(Self {
            a1: w.alpha(&format!("{p}.block.0"))?,
            c1: w.conv(&format!("{p}.block.1"), 3 * dilation, dilation)?,
            a2: w.alpha(&format!("{p}.block.2"))?,
            c2: w.conv(&format!("{p}.block.3"), 0, 1)?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.c1.forward(&snake(x, &self.a1)?)?;
        let y = self.c2.forward(&snake(&y, &self.a2)?)?;
        x + y
    }
}

struct UpBlock {
    alpha: Tensor,
    up: ConvTranspose1d,
    res: Vec<ResUnit>,
}

pub struct VaeDecoder {
    post_quant: Option<Conv1d>,
    first: Conv1d,
    blocks: Vec<UpBlock>,
    last_alpha: Tensor,
    last: Conv1d,
    pub hop: usize,
    pub latent_dim: usize,
    strides: Vec<usize>,
}

impl VaeDecoder {
    pub fn load(w: &Weights) -> Result<Self> {
        let post_quant = if w.has("post_quant_conv.weight") { Some(w.conv("post_quant_conv", 0, 1)?) } else { None };
        let first = w.conv("decoder.model.0", 3, 1)?;
        let latent_dim = first.weight().dim(1)?;
        let mut blocks = Vec::new();
        let mut i = 1;
        let mut hop = 1;
        let mut strides = Vec::new();
        // decoder.model.{i}: DecoderBlock while it has a transposed conv
        loop {
            let p = format!("decoder.model.{i}");
            if !(w.has(&format!("{p}.block.1.weight_v"))
                || w.has(&format!("{p}.block.1.weight"))
                || w.has(&format!("{p}.block.1.parametrizations.weight.original1")))
            {
                break;
            }
            let weight = w.conv_weight(&format!("{p}.block.1"))?; // [in, out, 2*stride]
            let stride = weight.dim(2)? / 2;
            let cfg = ConvTranspose1dConfig {
                padding: stride.div_ceil(2),
                output_padding: stride % 2,
                stride,
                dilation: 1,
                groups: 1,
            };
            let up = ConvTranspose1d::new(weight, w.bias(&format!("{p}.block.1")), cfg);
            let res = [1usize, 3, 9]
                .iter()
                .enumerate()
                .map(|(j, &d)| ResUnit::load(w, &format!("{p}.block.{}", j + 2), d))
                .collect::<Result<Vec<_>>>()?;
            blocks.push(UpBlock { alpha: w.alpha(&format!("{p}.block.0"))?, up, res });
            hop *= stride;
            strides.push(stride);
            i += 1;
        }
        if blocks.is_empty() {
            return Err(candle_core::Error::Msg("VAE decoder blocks not found".into()));
        }
        Ok(Self {
            post_quant,
            first,
            blocks,
            last_alpha: w.alpha(&format!("decoder.model.{i}"))?,
            last: w.conv(&format!("decoder.model.{}", i + 1), 3, 1)?,
            hop,
            latent_dim,
            strides,
        })
    }

    /// How many latent frames each side one output sample depends on
    /// (rounded up, with some slack).
    pub fn reach_frames(&self) -> usize {
        // first conv k7: 3 frames; each block: transposed conv (~1 input
        // frame) + residual units k7 dilations 1,3,9 (39 samples at the new
        // rate); last conv k7 (3 samples at the output rate)
        let mut reach = 3.0 + 1.0;
        let mut rate = 1.0; // samples per latent frame
        for &s in &self.strides {
            reach += 1.0 / rate;
            rate *= s as f64;
            reach += 39.0 / rate;
        }
        reach += 3.0 / rate;
        reach.ceil() as usize + 4
    }

    /// Like `decode`, but a few seconds at a time, so memory use doesn't grow
    /// with the length. Each piece is decoded with enough extra frames on
    /// both sides that the joined result equals one big decode.
    pub fn decode_chunked(&self, z: &Tensor, chunk: usize) -> Result<Tensor> {
        let t = z.dim(2)?;
        let chunk = chunk.max(1);
        if t <= chunk {
            return self.decode(z);
        }
        let m = self.reach_frames();
        let mut parts = Vec::new();
        let mut a = 0;
        while a < t {
            let _pool = vs_device::Pool::new();
            let b = (a + chunk).min(t);
            let (wa, wb) = (a.saturating_sub(m), (b + m).min(t));
            let y = self.decode(&z.narrow(2, wa, wb - wa)?)?;
            parts.push(y.narrow(1, (a - wa) * self.hop, (b - a) * self.hop)?);
            a = b;
        }
        Tensor::cat(&parts, 1)
    }

    /// latents [B, latent_dim, T] -> audio [B, T * hop] in [-1, 1].
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let mut h = z.to_dtype(DType::F32)?;
        if let Some(pq) = &self.post_quant {
            h = pq.forward(&h)?;
        }
        h = self.first.forward(&h)?;
        for b in &self.blocks {
            h = vs_device::conv_transpose1d_layer(&b.up, &snake(&h, &b.alpha)?)?;
            for r in &b.res {
                h = r.forward(&h)?;
            }
        }
        let y = self.last.forward(&snake(&h, &self.last_alpha)?)?.tanh()?;
        y.squeeze(1)
    }
}
