//! VoxCPM2 text-to-speech (OpenBMB, Apache-2.0) in pure Rust with candle.
//!
//! 2B parameters: a MiniCPM-4 text-semantic LM, a residual acoustic LM, a
//! local encoder and a local flow-matching DiT produce 64-dim latent patches
//! at 6.25 Hz, which AudioVAE V2 turns into 48 kHz audio. Voices are cloned
//! from a reference recording, optionally with its transcript ("ultimate
//! cloning"), or designed from a description in parentheses.

pub mod config;
pub mod minicpm;
pub mod model;
pub mod tokenizer;
pub mod vae;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use candle_core::{DType, Device, Tensor};
use vs_engine::{
    Audio, EngineError, EngineId, EngineInfo, GenerateRequest, Language, LanguageSupport, Progress, TtsEngine,
    VoiceMode, VoicePrompt,
};

pub use config::{is_model_dir, Config};
pub use model::{NoiseSource, Sampling};

pub const AUDIO_START: u32 = 101;
pub const REF_START: u32 = 103;
pub const REF_END: u32 = 104;
/// Patches of the prompt audio kept as decoder context in continuation modes.
const CONTEXT_PATCHES: usize = 3;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("model files: {0}")]
    Model(String),
    #[error("{0}")]
    Input(String),
    #[error("cancelled")]
    Cancelled,
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

/// xoshiro256** + Box-Muller, seeded.
pub struct Rng {
    s: [u64; 4],
    spare: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
            x ^ (x >> 31)
        };
        Self { s: [next(), next(), next(), next()], spare: None }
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
}

impl NoiseSource for Rng {
    fn normal(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                if let Some(v) = self.spare.take() {
                    return v as f32;
                }
                let (u1, u2) = (self.uniform(), self.uniform());
                let r = (-2.0 * u1.ln()).sqrt();
                let th = std::f64::consts::TAU * u2;
                self.spare = Some(r * th.sin());
                (r * th.cos()) as f32
            })
            .collect()
    }
}

/// A prepared voice: reference patches (right-padded) and/or a continuation
/// prompt (left-padded patches + their transcript). Patches are [N, P, D] f32.
#[derive(Clone, Default)]
pub struct Voice {
    pub reference: Option<Tensor>,
    pub prompt: Option<(String, Tensor)>,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub sampling: Sampling,
    pub seed: u64,
    pub retries: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { sampling: Sampling::default(), seed: 0, retries: 3 }
    }
}

pub struct VoxCpm {
    pub tokenizer: tokenizer::Tokenizer,
    pub model: model::Model,
    pub vae: vae::AudioVae,
    pub dir: PathBuf,
}

/// Collapse whitespace the way the reference does before generating.
pub fn clean_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl VoxCpm {
    /// `dtype`: BF16 on a GPU (as the model was trained), F32 on the CPU.
    pub fn load(dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let cfg = Config::load(dir).map_err(Error::Model)?;
        let tokenizer = tokenizer::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(Error::Model)?;
        let weights = dir.join("model.safetensors");
        if !weights.is_file() {
            return Err(Error::Model(format!("{} is missing", weights.display())));
        }
        let vb = unsafe { vs_device::load_weights(&[weights], dtype, device)? };
        let model = model::Model::load(&cfg, vb)?;
        let vae_path = ["audiovae.safetensors", "audiovae.pth"]
            .iter()
            .map(|n| dir.join(n))
            .find(|p| p.is_file())
            .ok_or_else(|| Error::Model("audiovae.safetensors / audiovae.pth is missing".into()))?;
        let vae = vae::AudioVae::load(&cfg.vae(), &vae::Weights::load(&vae_path, device)?)?;
        Ok(Self { tokenizer, model, vae, dir: dir.to_path_buf() })
    }

    pub fn sample_rate(&self) -> u32 {
        self.vae.out_sample_rate
    }

    /// Audio -> latent patches [N, P, D] (f32, on the model device).
    /// `pad_left`: pad at the start (continuation prompts) instead of the end.
    pub fn encode_audio(&self, samples: &[f32], rate: u32, pad_left: bool) -> Result<Tensor> {
        let x = vs_audio::resample::resample(samples, rate, self.vae.sample_rate);
        self.encode_16k(&x, pad_left)
    }

    /// Same, for audio already at the VAE's input rate.
    pub fn encode_16k(&self, x: &[f32], pad_left: bool) -> Result<Tensor> {
        let p = self.model.patch();
        let patch_len = p * self.vae.enc_hop;
        let mut x = x.to_vec();
        if x.len() % patch_len != 0 {
            let pad = patch_len - x.len() % patch_len;
            if pad_left {
                let mut v = vec![0.0; pad];
                v.extend_from_slice(&x);
                x = v;
            } else {
                x.extend(std::iter::repeat_n(0.0, pad));
            }
        }
        if x.is_empty() {
            return Err(Error::Input("the recording is empty".into()));
        }
        let n = x.len();
        let t = Tensor::from_vec(x, (1, 1, n), &self.model.device)?;
        let z = self.vae.encode(&t)?; // [1, D, T]
        let d = z.dim(1)?;
        let frames = z.dim(2)?;
        Ok(z.reshape((d, frames / p, p))?.permute((1, 2, 0))?.contiguous()?)
    }

    pub fn prepare_voice(&self, samples: &[f32], rate: u32, transcript: &str) -> Result<Voice> {
        let reference = Some(self.encode_audio(samples, rate, false)?);
        let prompt = if transcript.trim().is_empty() {
            None
        } else {
            Some((transcript.trim().to_string(), self.encode_audio(samples, rate, true)?))
        };
        Ok(Voice { reference, prompt })
    }

    /// Token / mask / feature layout for a request, as the reference builds it.
    /// Returns (tokens, text_mask, audio_mask, feats [T, P, D], continuation patches).
    pub fn layout(&self, target: &str, voice: &Voice) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, Tensor, usize)> {
        let (p, d) = (self.model.patch(), self.model.feat_dim());
        let dev = &self.model.device;
        let text = match &voice.prompt {
            Some((pt, _)) => format!("{pt}{target}"),
            None => target.to_string(),
        };
        let mut text_ids = self.tokenizer.encode(&text);
        text_ids.push(AUDIO_START);
        let tl = text_ids.len();
        let mut tokens = Vec::new();
        let mut tm = Vec::new();
        let mut am = Vec::new();
        let mut feats: Vec<Tensor> = Vec::new();
        let zeros = |n: usize| Tensor::zeros((n, p, d), DType::F32, dev);
        if let Some(r) = &voice.reference {
            let n = r.dim(0)?;
            tokens.push(REF_START);
            tokens.extend(std::iter::repeat_n(0, n));
            tokens.push(REF_END);
            tm.push(1.0);
            tm.extend(std::iter::repeat_n(0.0, n));
            tm.push(1.0);
            am.push(0.0);
            am.extend(std::iter::repeat_n(1.0, n));
            am.push(0.0);
            feats.push(zeros(1)?);
            feats.push(r.to_dtype(DType::F32)?.to_device(dev)?);
            feats.push(zeros(1)?);
        }
        tokens.extend_from_slice(&text_ids);
        tm.extend(std::iter::repeat_n(1.0, tl));
        am.extend(std::iter::repeat_n(0.0, tl));
        feats.push(zeros(tl)?);
        let mut cont = 0;
        if let Some((_, pf)) = &voice.prompt {
            let n = pf.dim(0)?;
            tokens.extend(std::iter::repeat_n(0, n));
            tm.extend(std::iter::repeat_n(0.0, n));
            am.extend(std::iter::repeat_n(1.0, n));
            feats.push(pf.to_dtype(DType::F32)?.to_device(dev)?);
            cont = n;
        }
        Ok((tokens, tm, am, Tensor::cat(&feats, 0)?, cont))
    }

    /// Generate speech for `text` (one piece; no pause markers). Returns 48 kHz samples.
    pub fn generate(&mut self, text: &str, voice: &Voice, opt: Options, progress: &mut dyn FnMut(f32) -> bool) -> Result<Vec<f32>> {
        let target = clean_text(text);
        if target.is_empty() {
            return Ok(Vec::new());
        }
        let (tokens, tm, am, feats, cont) = self.layout(&target, voice)?;
        let target_len = self.tokenizer.encode(&target).len().max(1);
        let max_len = (target_len * 6 + 10).min(4096);
        let mut seed = opt.seed;
        let mut patches = None;
        for attempt in 0..opt.retries.max(1) {
            let mut rng = Rng::new(seed);
            let mut cb = |i: usize| progress((i as f32 / (target_len as f32 * 2.2)).min(0.98));
            let out = self
                .model
                .generate(&tokens, &tm, &am, &feats, 2, max_len, opt.sampling, &mut rng, &mut cb)?
                .ok_or(Error::Cancelled)?;
            let n = out.dim(0)?;
            let bad = n >= target_len * 6;
            patches = Some(out);
            if !bad || attempt + 1 == opt.retries.max(1) {
                break;
            }
            seed = seed.wrapping_add(1);
        }
        let gen = patches.unwrap();
        // continuation: decode with the last prompt patches in front for a smooth start
        let ctx = cont.min(CONTEXT_PATCHES);
        let seq = if ctx > 0 {
            let total = feats.dim(0)?;
            Tensor::cat(&[&feats.narrow(0, total - ctx, ctx)?.to_device(gen.device())?, &gen], 0)?
        } else {
            gen
        };
        let mut audio = self.decode_patches(&seq)?;
        let drop = ctx * self.model.patch() * self.vae.dec_hop;
        audio.drain(..drop.min(audio.len()));
        progress(1.0);
        Ok(audio)
    }

    /// Patches [N, P, D] -> 48 kHz samples.
    pub fn decode_patches(&self, patches: &Tensor) -> Result<Vec<f32>> {
        let (n, p, d) = patches.dims3()?;
        let z = patches.to_dtype(DType::F32)?.reshape((1, n * p, d))?.transpose(1, 2)?.contiguous()?;
        // ~4 s pieces keep the decoder's memory small
        let audio = self.vae.decode_chunked(&z, 100)?;
        Ok(audio.squeeze(0)?.to_vec1()?)
    }
}

// ------------------------------------------------------------------ engine

pub const LANGUAGES: &[(&str, &str)] = &[
    ("ar", "Arabic"), ("my", "Burmese"), ("zh", "Chinese"), ("da", "Danish"), ("nl", "Dutch"),
    ("en", "English"), ("fi", "Finnish"), ("fr", "French"), ("de", "German"), ("el", "Greek"),
    ("he", "Hebrew"), ("hi", "Hindi"), ("id", "Indonesian"), ("it", "Italian"), ("ja", "Japanese"),
    ("km", "Khmer"), ("ko", "Korean"), ("lo", "Lao"), ("ms", "Malay"), ("no", "Norwegian"),
    ("pl", "Polish"), ("pt", "Portuguese"), ("ru", "Russian"), ("es", "Spanish"), ("sw", "Swahili"),
    ("sv", "Swedish"), ("tl", "Tagalog"), ("th", "Thai"), ("tr", "Turkish"), ("vi", "Vietnamese"),
];

pub const ENGINE_ID: &str = "voxcpm2";

pub struct VoxCpmEngine {
    inner: Mutex<VoxCpm>,
    info: EngineInfo,
}

fn engine_err(e: Error) -> EngineError {
    match e {
        Error::Cancelled => EngineError::Cancelled,
        Error::Input(s) => EngineError::InvalidInput(s),
        Error::Model(s) => EngineError::Model(s),
        Error::Candle(e) => EngineError::Other(e.to_string()),
    }
}

fn tensor_bytes(t: &Tensor) -> Result<Vec<u8>> {
    let (n, p, d) = t.dims3()?;
    let v: Vec<f32> = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let mut out = Vec::with_capacity(12 + v.len() * 4);
    for x in [n as u32, p as u32, d as u32] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    Ok(out)
}

fn tensor_from_bytes(b: &[u8], dev: &Device) -> Option<(Tensor, usize)> {
    if b.len() < 12 {
        return None;
    }
    let u = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
    let (n, p, d) = (u(0), u(4), u(8));
    let len = 12 + n * p * d * 4;
    if b.len() < len {
        return None;
    }
    let v: Vec<f32> = b[12..len].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    Some((Tensor::from_vec(v, (n, p, d), dev).ok()?, len))
}

impl VoxCpmEngine {
    pub fn new(model: VoxCpm) -> Self {
        let info = EngineInfo {
            id: EngineId(ENGINE_ID.into()),
            display_name: "VoxCPM2".into(),
            languages: LanguageSupport::Listed(
                LANGUAGES.iter().map(|(id, name)| Language { id: id.to_string(), name: name.to_string() }).collect(),
            ),
            supports_cloning: true,
            supports_voice_design: true,
            sample_rate: model.sample_rate(),
        };
        Self { inner: Mutex::new(model), info }
    }

    fn voice_from_prompt(&self, m: &VoxCpm, p: &VoicePrompt) -> Option<Voice> {
        let dev = &m.model.device;
        let (reference, used) = tensor_from_bytes(&p.data, dev)?;
        let prompt = if p.ref_text.trim().is_empty() {
            None
        } else {
            let (t, _) = tensor_from_bytes(&p.data[used..], dev)?;
            Some((p.ref_text.trim().to_string(), t))
        };
        Some(Voice { reference: Some(reference), prompt })
    }
}

impl TtsEngine for VoxCpmEngine {
    fn info(&self) -> &EngineInfo {
        &self.info
    }

    fn create_voice(&self, reference: &Audio, transcript: &str) -> vs_engine::Result<VoicePrompt> {
        let m = self.inner.lock().map_err(|_| EngineError::Other("engine lock".into()))?;
        let v = m.prepare_voice(&reference.samples, reference.sample_rate, transcript).map_err(engine_err)?;
        let mut data = tensor_bytes(v.reference.as_ref().unwrap()).map_err(engine_err)?;
        if let Some((_, p)) = &v.prompt {
            data.extend(tensor_bytes(p).map_err(engine_err)?);
        }
        Ok(VoicePrompt { engine: self.info.id.clone(), ref_text: transcript.trim().to_string(), ref_rms: reference.rms(), data })
    }

    fn generate(&self, req: &GenerateRequest, progress: &mut dyn FnMut(Progress) -> bool) -> vs_engine::Result<Audio> {
        let mut m = self.inner.lock().map_err(|_| EngineError::Other("engine lock".into()))?;
        let rate = m.sample_rate();
        let (voice, mut style) = match &req.voice {
            VoiceMode::Auto => (Voice::default(), String::new()),
            VoiceMode::Design { instruct } => (Voice::default(), instruct.clone()),
            VoiceMode::Clone { prompt } => {
                if prompt.engine.0 != ENGINE_ID {
                    return Err(EngineError::InvalidInput("this voice was prepared for another engine".into()));
                }
                (self.voice_from_prompt(&m, prompt).ok_or_else(|| EngineError::InvalidInput("damaged voice data".into()))?, String::new())
            }
        };
        if let Some(s) = req.style.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if !style.is_empty() {
                style.push_str(", ");
            }
            style.push_str(s);
        }
        let e = req.expressiveness.unwrap_or(1.0).clamp(0.0, 2.0) as f64;
        let opt = Options {
            sampling: Sampling { steps: 10, cfg: 1.5 + 0.5 * e, sway: 1.0 },
            seed: req.seed.unwrap_or_else(|| {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
            }),
            retries: 3,
        };
        // split on [pause] markers, then into sentence-sized pieces
        let segments = vs_text::chunk::parse_pause_markers(&req.text);
        let pieces: Vec<(String, u32)> = segments
            .into_iter()
            .flat_map(|(t, pause)| {
                let mut parts = vs_text::chunk::chunk_text_punctuation(&t, 300, Some(20));
                if parts.is_empty() {
                    parts.push(String::new());
                }
                let last = parts.len() - 1;
                parts.into_iter().enumerate().map(move |(i, p)| (p, if i == last { pause } else { 0 })).collect::<Vec<_>>()
            })
            .collect();
        let total = pieces.len().max(1) as f32;
        let mut out = Vec::new();
        for (i, (text, pause)) in pieces.iter().enumerate() {
            if !text.trim().is_empty() {
                let t = if style.is_empty() { text.clone() } else { format!("({style}){text}") };
                let mut cb = |f: f32| progress(Progress { stage: "Generating", fraction: (i as f32 + f) / total });
                let a = m.generate(&t, &voice, opt, &mut cb).map_err(engine_err)?;
                out.extend(a);
            }
            out.extend(std::iter::repeat_n(0.0, (*pause as usize) * rate as usize / 1000));
        }
        if let Some(sp) = req.speed.filter(|s| (s - 1.0).abs() > 0.01 && *s > 0.2) {
            out = vs_audio::fx::time_stretch(&out, rate, 1.0 / sp);
        }
        Ok(Audio::new(out, rate))
    }
}

/// Where a downloaded model might be. `VSRS_VOXCPM_MODEL` wins.
pub fn find_model_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("VSRS_VOXCPM_MODEL") {
        let p = PathBuf::from(p);
        if is_model_dir(&p) {
            return Some(p);
        }
    }
    let mut cands = vs_device::model_dirs("VoxCPM2");
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let hub = PathBuf::from(home).join(".cache/huggingface/hub/models--openbmb--VoxCPM2/snapshots");
        if let Ok(rd) = std::fs::read_dir(hub) {
            cands.extend(rd.flatten().map(|e| e.path()));
        }
    }
    cands.into_iter().find(|p| is_model_dir(p))
}
