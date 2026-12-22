//! MOSS-SoundEffect v2 (OpenMOSS, Apache-2.0) on candle: text -> sound effect.
//!
//! Pipeline (port of `MossSoundEffectPipeline` / `WanAudioPipeline`):
//! 1. prompt + " duration: X.Xs" -> Qwen3 hidden states, padded to 512 rows
//! 2. a fixed 30 s latent of Gaussian noise [1, 128, T]
//! 3. flow-matching Euler steps with classifier-free guidance (negative = "")
//! 4. DAC VAE decode to 48 kHz, cropped to the requested length

pub mod config;
pub mod dit;
pub mod qwen;
pub mod vae;

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};

pub use config::{is_model_dir, ModelConfig};

/// Prompt rows the reference pads to.
pub const TEXT_LEN: usize = 512;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("model: {0}")]
    Model(String),
    #[error("{0}")]
    Input(String),
    #[error("cancelled")]
    Cancelled,
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Generation settings (reference defaults).
#[derive(Debug, Clone)]
pub struct SfxRequest {
    pub prompt: String,
    pub seconds: f32,
    pub steps: usize,
    pub cfg_scale: f32,
    pub shift: Option<f64>,
    pub seed: u64,
    pub negative_prompt: String,
}

impl SfxRequest {
    pub fn new(prompt: impl Into<String>, seconds: f32) -> Self {
        Self { prompt: prompt.into(), seconds, steps: 100, cfg_scale: 4.0, shift: None, seed: 0, negative_prompt: String::new() }
    }
}

/// `whitespace_clean(basic_clean(text))`: unescape HTML entities and collapse
/// whitespace (ftfy's mojibake repair is not needed for typed prompts).
pub fn clean_prompt(text: &str) -> String {
    let mut s = text.to_string();
    for _ in 0..2 {
        s = unescape_html(&s);
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn unescape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        let end = after.find(';').filter(|&j| j <= 10);
        let decoded = end.and_then(|j| {
            let name = &after[..j];
            let c = match name {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" | "#39" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                _ => name.strip_prefix('#').and_then(|n| match n.strip_prefix(['x', 'X']) {
                    Some(h) => u32::from_str_radix(h, 16).ok(),
                    None => n.parse().ok(),
                }).and_then(char::from_u32),
            };
            c.map(|c| (c, j))
        });
        match decoded {
            Some((c, j)) => {
                out.push(c);
                rest = &after[j + 1..];
            }
            None => {
                out.push('&');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The text the model sees: "<prompt> duration: 10.0s".
pub fn full_prompt(prompt: &str, seconds: f32) -> String {
    let seconds = (seconds * 10.0).round() / 10.0;
    format!("{} duration: {seconds:.1}s", prompt.trim())
}

/// Flow-match sigmas for `steps` (sigma_min 0, extra_one_step), shifted.
/// Timesteps are sigma * 1000.
pub fn sigmas(steps: usize, shift: f64) -> Vec<f64> {
    // torch.linspace(1, 0, steps + 1)[:-1] in float32
    let n = steps + 1;
    let step = (0.0f32 - 1.0) / (n - 1) as f32;
    (0..steps)
        .map(|i| {
            let s = if i < n / 2 { 1.0f32 + step * i as f32 } else { 0.0f32 - step * (n - 1 - i) as f32 };
            // float32 tensor arithmetic, like the reference
            let sh = shift as f32;
            (sh * s / (1.0 + (sh - 1.0) * s)) as f64
        })
        .collect()
}

/// Small, fast Gaussian noise source (xoshiro256** + Box-Muller).
pub struct Noise {
    s: [u64; 4],
}

impl Noise {
    pub fn new(seed: u64) -> Self {
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self { s: [next(), next(), next(), next()] }
    }
    fn next_u64(&mut self) -> u64 {
        let r = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn gaussian(&mut self, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n + 1);
        while out.len() < n {
            let (u1, u2) = (self.uniform(), self.uniform());
            let r = (-2.0 * u1.ln()).sqrt();
            let a = 2.0 * std::f64::consts::PI * u2;
            out.push((r * a.cos()) as f32);
            out.push((r * a.sin()) as f32);
        }
        out.truncate(n);
        out
    }
}

/// Paths inside a model folder.
#[derive(Debug, Clone)]
pub struct ModelFiles {
    pub dir: PathBuf,
}

impl ModelFiles {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }
    fn safetensors_in(&self, sub: &str) -> Result<Vec<PathBuf>> {
        let d = self.dir.join(sub);
        let mut v: Vec<PathBuf> = std::fs::read_dir(&d)
            .map_err(|e| Error::Model(format!("{}: {e}", d.display())))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        v.sort();
        if v.is_empty() {
            return Err(Error::Model(format!("no .safetensors in {}", d.display())));
        }
        Ok(v)
    }
    pub fn tokenizer(&self) -> PathBuf {
        let t = self.dir.join("tokenizer/tokenizer.json");
        if t.is_file() { t } else { self.dir.join("text_encoder/tokenizer.json") }
    }
    pub fn vae(&self) -> Result<PathBuf> {
        let d = self.dir.join("vae");
        for name in ["vae_128d_48k.safetensors", "vae_128d_48k.pth", "diffusion_pytorch_model.safetensors"] {
            if d.join(name).is_file() {
                return Ok(d.join(name));
            }
        }
        std::fs::read_dir(&d)
            .ok()
            .and_then(|r| r.flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "pth" || x == "safetensors")))
            .ok_or_else(|| Error::Model(format!("no VAE weights in {}", d.display())))
    }
}

pub struct SoundEffects {
    pub config: ModelConfig,
    tokenizer: vs_text::tokenizer::Tokenizer,
    text: Option<qwen::TextEncoder>,
    files: ModelFiles,
    dit: dit::Dit,
    vae: vae::VaeDecoder,
    device: Device,
    dtype: DType,
    /// Recent prompt features, so new versions of the same prompt skip the
    /// text encoder.
    ctx_cache: Vec<(String, Tensor)>,
    /// Free the text encoder after each prompt (saves ~4 GB of GPU memory;
    /// it is read back from disk for the next new prompt).
    pub free_text_encoder: bool,
}

impl SoundEffects {
    /// Load everything. `dtype` is used for the text encoder and DiT
    /// (bf16 on a GPU, f32 on the CPU); the VAE always runs in f32.
    pub fn load(dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let files = ModelFiles::new(dir);
        let config = ModelConfig::load(dir)?;
        let tokenizer = vs_text::tokenizer::Tokenizer::from_file(files.tokenizer())
            .map_err(|e| Error::Model(format!("tokenizer: {e}")))?;
        let dit_vb = unsafe { vs_device::load_weights(&files.safetensors_in("transformer")?, dtype, device)? };
        let dit = dit::Dit::load(config.dit.clone(), dit_vb)?;
        let vae = vae::VaeDecoder::load(&vae::Weights::load(&files.vae()?, device)?)?;
        vs_device::release_memory(); // the VAE's encoder half is not kept
        if vae.latent_dim != config.dit.out_dim {
            return Err(Error::Model(format!("VAE takes {} channels but the DiT makes {}", vae.latent_dim, config.dit.out_dim)));
        }
        // load it once now so a broken download shows up straight away
        let mut me = Self {
            config,
            tokenizer,
            text: None,
            files,
            dit,
            vae,
            device: device.clone(),
            dtype,
            ctx_cache: Vec::new(),
            free_text_encoder: !device.is_cpu(),
        };
        me.load_text_encoder()?;
        if me.free_text_encoder {
            me.unload_text_encoder();
        }
        Ok(me)
    }

    fn load_text_encoder(&mut self) -> Result<()> {
        if self.text.is_none() {
            let vb = unsafe { vs_device::load_weights(&self.files.safetensors_in("text_encoder")?, self.dtype, &self.device)? };
            self.text = Some(qwen::TextEncoder::load(&self.config.text, vb)?);
        }
        Ok(())
    }

    /// Free the text encoder's memory (it is reloaded on the next prompt).
    pub fn unload_text_encoder(&mut self) {
        self.text = None;
        vs_device::release_memory();
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    pub fn max_seconds(&self) -> f32 {
        self.config.max_seconds as f32
    }

    pub fn hop(&self) -> usize {
        self.vae.hop
    }

    /// Latent frames for the fixed full-length window.
    pub fn latent_len(&self) -> usize {
        let samples = self.config.sample_rate as usize * self.config.max_seconds as usize;
        let samples = samples / self.vae.hop * self.vae.hop;
        samples / self.vae.hop
    }

    pub fn token_ids(&self, prompt: &str) -> Vec<u32> {
        self.tokenizer.encode(&clean_prompt(prompt))
    }

    /// Qwen3 features [TEXT_LEN, hidden] for a full prompt ("" -> zeros).
    pub fn text_context(&mut self, full_prompt: &str) -> Result<Tensor> {
        let hidden = self.config.text.hidden_size;
        if full_prompt.trim().is_empty() {
            return Ok(Tensor::zeros((TEXT_LEN, hidden), DType::F32, &self.device)?);
        }
        if let Some((_, t)) = self.ctx_cache.iter().find(|(p, _)| p == full_prompt) {
            return Ok(t.clone());
        }
        self.load_text_encoder()?;
        let ids = self.token_ids(full_prompt);
        let t = self.text.as_ref().unwrap().context(&ids, TEXT_LEN)?;
        self.ctx_cache.push((full_prompt.to_string(), t.clone()));
        if self.ctx_cache.len() > 8 {
            self.ctx_cache.remove(0);
        }
        Ok(t)
    }

    /// Generate a sound. `progress(step, steps)` may return false to cancel.
    pub fn generate(&mut self, req: &SfxRequest, progress: &mut dyn FnMut(usize, usize) -> bool) -> Result<Vec<f32>> {
        let shape = (1, self.config.dit.in_dim, self.latent_len());
        let noise = Noise::new(req.seed).gaussian(shape.0 * shape.1 * shape.2);
        let noise = Tensor::from_vec(noise, shape, &self.device)?;
        self.generate_from_noise(req, noise, progress)
    }

    /// Same, starting from given noise [1, in_dim, T] (used by the checks).
    pub fn generate_from_noise(&mut self, req: &SfxRequest, noise: Tensor, progress: &mut dyn FnMut(usize, usize) -> bool) -> Result<Vec<f32>> {
        let latents = self.denoise(req, noise, progress)?;
        self.decode(&latents, req.seconds)
    }

    /// Run the sampler; returns the final latents [1, C, T] f32.
    pub fn denoise(&mut self, req: &SfxRequest, noise: Tensor, progress: &mut dyn FnMut(usize, usize) -> bool) -> Result<Tensor> {
        let max = self.max_seconds();
        if !(req.seconds > 0.0) || req.seconds > max {
            return Err(Error::Input(format!("length must be between 0.1 and {max} seconds")));
        }
        if req.prompt.trim().is_empty() {
            return Err(Error::Input("describe the sound first".into()));
        }
        let pos = self.text_context(&full_prompt(&req.prompt, req.seconds))?;
        let neg = self.text_context(&req.negative_prompt)?;
        if self.free_text_encoder {
            self.unload_text_encoder();
        }
        let guided = (req.cfg_scale - 1.0).abs() > 1e-6;
        // cond and uncond as one batch of two
        let ctx = if guided { Tensor::stack(&[&pos, &neg], 0)? } else { pos.unsqueeze(0)? };
        let ctx = self.dit.embed_text(&ctx)?;

        // the reference rounds the noise to the model dtype once
        let mut x = noise.to_dtype(DType::BF16)?.to_dtype(DType::F32)?;
        let sig = sigmas(req.steps, req.shift.unwrap_or(self.config.shift));
        for (i, &s) in sig.iter().enumerate() {
            let _pool = vs_device::Pool::new();
            if !progress(i, sig.len()) {
                return Err(Error::Cancelled);
            }
            let input = if guided { Tensor::cat(&[&x, &x], 0)? } else { x.clone() };
            let v = self.dit.forward(&input, (s as f32 * 1000.0) as f64, &ctx)?;
            let v = if guided {
                let (vp, vn) = (v.narrow(0, 0, 1)?, v.narrow(0, 1, 1)?);
                (&vn + ((vp - &vn)? * req.cfg_scale as f64)?)?
            } else {
                v
            };
            let next = sig.get(i + 1).copied().unwrap_or(0.0);
            x = (x + (v * (next - s))?)?;
            // hand back this step's working memory (Metal only); it also keeps
            // the progress in step with the GPU, so Cancel answers quickly
            vs_device::release_memory();
        }
        progress(sig.len(), sig.len());
        Ok(x)
    }

    /// Latents -> mono samples, cropped to `seconds`.
    pub fn decode(&self, latents: &Tensor, seconds: f32) -> Result<Vec<f32>> {
        // The decoder is convolutional with a short reach, so decoding only the
        // frames we keep (plus a margin) gives the same samples while using far
        // less memory than decoding the whole 30 s window.
        let need = ((self.config.sample_rate as f32 * seconds) as usize).div_ceil(self.vae.hop) + self.vae.reach_frames();
        let frames = latents.dim(2)?;
        let latents = if need < frames { latents.narrow(2, 0, need)? } else { latents.clone() };
        // ~2.5 s pieces keep the decoder's memory small at any length
        let chunk = (self.config.sample_rate as usize * 5 / 2).div_ceil(self.vae.hop);
        let audio = self.vae.decode_chunked(&latents, chunk)?; // [1, T * hop]
        let mut v: Vec<f32> = audio.squeeze(0)?.to_vec1()?;
        let keep = (self.config.sample_rate as f32 * seconds) as usize;
        v.truncate(keep);
        vs_device::release_memory();
        Ok(v)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dit(&self) -> &dit::Dit {
        &self.dit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts() {
        assert_eq!(clean_prompt("  heavy&amp;amp; rain\n on   a roof "), "heavy& rain on a roof");
        assert_eq!(full_prompt("Rain on a roof. ", 10.0), "Rain on a roof. duration: 10.0s");
        assert_eq!(full_prompt("x", 2.25), "x duration: 2.3s");
    }

    #[test]
    fn schedule() {
        let s = sigmas(100, 5.0);
        assert_eq!(s.len(), 100);
        assert!((s[0] - 1.0).abs() < 1e-7);
        // sigma 0.01 shifted by 5: 0.05 / 1.04
        assert!((s[99] - 0.05 / 1.04).abs() < 1e-6, "{}", s[99]);
        assert!(s.windows(2).all(|w| w[1] < w[0]));
    }

    #[test]
    fn noise_is_standard_normal() {
        let v = Noise::new(7).gaussian(200_000);
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / v.len() as f64;
        assert!(mean.abs() < 0.01 && (var - 1.0).abs() < 0.02, "{mean} {var}");
        assert_eq!(Noise::new(7).gaussian(10), Noise::new(7).gaussian(10));
    }
}
