//! ACE-Step 1.5 music generation (MIT licence) in pure Rust with candle.
//!
//! Caption + lyrics + metadata -> Qwen3-Embedding text features and lyric
//! token embeddings -> condition encoder -> turbo DiT (8 flow-matching steps,
//! no guidance) -> Oobleck VAE -> 48 kHz stereo.

pub mod cond;
pub mod config;
pub mod dit;
pub mod hints;
pub mod layers;
pub mod planner;
pub mod vae;

use std::io::Read;
use std::path::Path;

use candle_core::{DType, Device, Tensor, D};

pub use config::{is_model_dir, AceConfig, ModelFiles, VaeConfig};

pub const ENDOFTEXT: u32 = 151643;
pub const INSTRUCTION: &str = "Fill the audio semantic mask based on the given conditions:";
pub const INSTRUMENTAL: &str = "[Instrumental]";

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

#[derive(Clone, Debug)]
pub struct MusicRequest {
    /// Style description ("dreamy lo-fi piano, soft rain, 70 bpm").
    pub caption: String,
    /// Lyrics with optional [Verse]/[Chorus] tags; empty = instrumental.
    pub lyrics: String,
    /// Vocal language code ("en", "id", …) or "unknown".
    pub language: String,
    pub seconds: f32,
    pub bpm: Option<u32>,
    pub key: Option<String>,
    pub time_signature: Option<String>,
    pub seed: u64,
    pub steps: usize,
    pub shift: f64,
    /// Wavelet-domain correction (on by default for turbo models).
    pub dcw: bool,
    /// Let the 5 Hz planner outline the song first (better structure).
    pub planner: bool,
    /// Planner codes (5 per second) to follow; filled in by `plan`.
    pub codes: Option<Vec<u32>>,
}

/// Which part of the work a progress report is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Loading the planner and choosing tempo/key (i/n not meaningful).
    PlannerLoad,
    /// Writing the outline: code i of n.
    Planning,
    /// Diffusion step i of n.
    Music,
}

impl MusicRequest {
    pub fn new(caption: impl Into<String>, seconds: f32) -> Self {
        Self {
            caption: caption.into(),
            lyrics: String::new(),
            language: "unknown".into(),
            seconds,
            bpm: None,
            key: None,
            time_signature: None,
            seed: 0,
            steps: 8,
            shift: 3.0,
            dcw: true,
            planner: false,
            codes: None,
        }
    }

    pub fn metas(&self) -> String {
        let na = |o: Option<String>| o.filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "N/A".into());
        format!(
            "- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n",
            na(self.bpm.map(|b| b.to_string())),
            na(self.time_signature.clone()),
            na(self.key.clone()),
            self.seconds as i64
        )
    }

    /// The caption prompt exactly as the reference builds it (SFT_GEN_PROMPT).
    pub fn text_prompt(&self) -> String {
        format!("# Instruction\n{INSTRUCTION}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n", self.caption, self.metas())
    }

    pub fn lyrics_text(&self) -> String {
        let l = if self.lyrics.trim().is_empty() { INSTRUMENTAL } else { self.lyrics.as_str() };
        let lang = if self.language.trim().is_empty() { "unknown" } else { self.language.as_str() };
        format!("# Languages\n{lang}\n\n# Lyric\n{l}<|endoftext|>")
    }
}

/// Timesteps for the turbo sampler: t_i = s(1-i/n) / (1 + (s-1)(1-i/n)).
pub fn schedule(steps: usize, shift: f64) -> Vec<f64> {
    let n = steps.clamp(1, 20);
    (0..n)
        .map(|i| {
            let t = 1.0 - i as f64 / n as f64;
            if shift != 1.0 { shift * t / (1.0 + (shift - 1.0) * t) } else { t }
        })
        .collect()
}

/// Haar DCW ("double" mode): push x's low band by `ls` and its high band by
/// `hs` away from the denoised estimate y, along time. x, y: [1, T, C].
pub fn dcw_double(x: &Tensor, y: &Tensor, ls: f64, hs: f64) -> candle_core::Result<Tensor> {
    if ls == 0.0 && hs == 0.0 {
        return Ok(x.clone());
    }
    let dt = x.dtype();
    let d = (x.to_dtype(DType::F32)? - y.to_dtype(DType::F32)?)?;
    let t = d.dim(1)?;
    // zero-pad odd lengths, as pytorch_wavelets does
    let dp = if t % 2 == 1 { d.pad_with_zeros(1, 0, 1)? } else { d };
    let (b, tp, c) = dp.dims3()?;
    let pairs = dp.reshape((b, tp / 2, 2, c))?;
    let (e, o) = (pairs.narrow(2, 0, 1)?, pairs.narrow(2, 1, 1)?);
    let low = ((&e + &o)? * 0.5)?; // projection onto the low band, per pair
    let high = ((&e - &o)? * 0.5)?;
    let corr = Tensor::cat(&[&((&low * ls)? + (&high * hs)?)?, &((&low * ls)? - (&high * hs)?)?], 2)?;
    let corr = corr.reshape((b, tp, c))?.narrow(1, 0, t)?;
    (x.to_dtype(DType::F32)? + corr)?.to_dtype(dt)
}

/// Read the [1, 64, T] silence latent from silence_latent.pt -> [T, 64] f32.
pub fn load_silence_latent(path: &Path, channels: usize) -> Result<Tensor> {
    let f = std::fs::File::open(path).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
    let mut z = zip::ZipArchive::new(f).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
    let name = (0..z.len())
        .filter_map(|i| z.by_index(i).ok().and_then(|f| f.name().ok().map(|n| n.to_string())))
        .find(|n| n.ends_with("/data/0"))
        .ok_or_else(|| Error::Model("silence_latent.pt: no tensor data".into()))?;
    let mut bytes = Vec::new();
    z.by_name(&name).map_err(|e| Error::Model(e.to_string()))?.read_to_end(&mut bytes).map_err(|e| Error::Model(e.to_string()))?;
    let v: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let t = v.len() / channels;
    Ok(Tensor::from_vec(v, (channels, t), &Device::Cpu)?.t()?.contiguous()?)
}

/// Source of standard normal noise.
pub trait NoiseSource {
    fn normal(&mut self, n: usize) -> Vec<f32>;
}

/// xoshiro256** + Box-Muller.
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
    pub fn uniform(&mut self) -> f64 {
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

/// Inputs to the DiT, prepared once per request (exposed for the checks).
pub struct Prepared {
    pub text_ids: Vec<u32>,
    pub lyric_ids: Vec<u32>,
    pub encoder: Tensor,
    pub context: Tensor,
    pub frames: usize,
}

pub struct Music {
    pub cfg: AceConfig,
    pub tokenizer: vs_text::Tokenizer,
    text: Option<vs_sfx::qwen::TextEncoder>,
    files: ModelFiles,
    core: Option<Core>,
    pub vae: vae::Decoder,
    pub silence: Tensor,
    pub device: Device,
    pub dtype: DType,
    /// Free the text encoder after each prompt (saves GPU memory).
    pub free_text_encoder: bool,
}

/// The main checkpoint (4.8 GB). On Metal it is put aside while the planner
/// (3.7 GB) works: both at once are too much for a 16 GB Mac.
pub struct Core {
    pub cond: cond::ConditionEncoder,
    pub dit: dit::Dit,
    pub hints: hints::Hints,
}

impl Music {
    pub fn load(root: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let files = ModelFiles::find(root).ok_or_else(|| Error::Model(format!("{} is not a complete ACE-Step 1.5 download", root.display())))?;
        let read = |p: &Path| std::fs::read_to_string(p).map_err(|e| Error::Model(format!("{}: {e}", p.display())));
        let cfg: AceConfig = serde_json::from_str(&read(&files.dit.join("config.json"))?).map_err(|e| Error::Model(e.to_string()))?;
        let vcfg: VaeConfig = serde_json::from_str(&read(&files.vae().join("config.json"))?).map_err(|e| Error::Model(e.to_string()))?;
        let tokenizer = vs_text::Tokenizer::from_file(files.text_encoder().join("tokenizer.json")).map_err(|e| Error::Model(e.to_string()))?;
        let vvb = unsafe { vs_device::load_weights(&[files.vae().join("diffusion_pytorch_model.safetensors")], DType::F32, device)? };
        let vae = vae::Decoder::load(&vcfg, vvb)?;
        let silence = load_silence_latent(&files.dit.join("silence_latent.pt"), cfg.audio_acoustic_hidden_dim)?;
        let mut me = Self {
            cfg,
            tokenizer,
            text: None,
            files,
            core: None,
            vae,
            silence,
            device: device.clone(),
            dtype,
            free_text_encoder: !device.is_cpu(),
        };
        if !device.is_metal() {
            me.load_core()?; // on Metal it waits for the first song, see `Core`
        }
        me.load_text_encoder()?;
        Ok(me)
    }

    fn load_core(&mut self) -> Result<()> {
        if self.core.is_none() {
            let vb = unsafe { vs_device::load_weights(&[self.files.dit.join("model.safetensors")], self.dtype, &self.device)? };
            self.core = Some(Core {
                cond: cond::ConditionEncoder::load(&self.cfg, vb.pp("encoder"))?,
                dit: dit::Dit::load(&self.cfg, vb.pp("decoder"))?,
                hints: hints::Hints::load(&self.cfg, vb.clone())?,
            });
        }
        Ok(())
    }

    /// The main model, once `prepare` (or, except on Metal, `load`) has loaded it.
    pub fn core(&self) -> Result<&Core> {
        self.core.as_ref().ok_or_else(|| Error::Model("the music model is not loaded yet".into()))
    }

    fn load_text_encoder(&mut self) -> Result<()> {
        if self.text.is_none() {
            let dir = self.files.text_encoder();
            let c: vs_sfx::config::QwenConfig = serde_json::from_str(
                &std::fs::read_to_string(dir.join("config.json")).map_err(|e| Error::Model(e.to_string()))?,
            )
            .map_err(|e| Error::Model(e.to_string()))?;
            let vb = unsafe { vs_device::load_weights(&[dir.join("model.safetensors")], self.dtype, &self.device)? };
            self.text = Some(vs_sfx::qwen::TextEncoder::load(&c, vb)?);
        }
        Ok(())
    }

    pub fn sample_rate(&self) -> u32 {
        self.vae.sample_rate
    }

    /// Token ids as the reference tokenizer gives them (EOS appended, truncated).
    pub fn ids(&self, text: &str, max: usize) -> Vec<u32> {
        let mut ids = self.tokenizer.encode(text);
        ids.truncate(max - 1);
        ids.push(ENDOFTEXT);
        ids
    }

    /// Silence latent frames [n, 64], tiled if longer than stored.
    pub fn silence(&self, n: usize) -> Result<Tensor> {
        let avail = self.silence.dim(0)?;
        let s = if n <= avail {
            self.silence.narrow(0, 0, n)?
        } else {
            let reps = n.div_ceil(avail);
            Tensor::cat(&vec![&self.silence; reps], 0)?.narrow(0, 0, n)?
        };
        Ok(s.to_device(&self.device)?.to_dtype(self.dtype)?)
    }

    pub fn prepare(&mut self, req: &MusicRequest) -> Result<Prepared> {
        if !(req.seconds >= 1.0) {
            return Err(Error::Input("length must be at least 1 second".into()));
        }
        let text_ids = self.ids(&req.text_prompt(), 256);
        let lyric_ids = self.ids(&req.lyrics_text(), 2048);
        self.load_text_encoder()?;
        let te = self.text.as_ref().unwrap();
        let text = te.encode(&text_ids)?.to_dtype(self.dtype)?.unsqueeze(0)?;
        let lyric = te.embed_ids(&lyric_ids)?.to_dtype(self.dtype)?.unsqueeze(0)?;
        if self.free_text_encoder {
            self.text = None;
            vs_device::release_memory();
        }
        self.load_core()?;
        let core = self.core()?;
        let refer = self.silence(self.cfg.timbre_fix_frame)?.unsqueeze(0)?;
        let encoder = core.cond.forward(&text, &lyric, &refer)?;
        let frames = ((req.seconds as f64 * 48000.0 / 1920.0) as usize).max(128);
        let src = match &req.codes {
            // follow the planner's outline (is_covers): its hints, padded with silence
            Some(codes) if !codes.is_empty() => {
                let h = core.hints.forward(codes)?.squeeze(0)?;
                let have = h.dim(0)?;
                if have >= frames {
                    h.narrow(0, 0, frames)?
                } else {
                    Tensor::cat(&[&h, &self.silence(frames - have)?], 0)?
                }
            }
            _ => self.silence(frames)?,
        };
        // 1.0 = "generate everything" (what ComfyUI uses). The official script's "auto"
        // value 2.0 makes the turbo model produce noise.
        let chunk = Tensor::full(1f32, (frames, self.cfg.audio_acoustic_hidden_dim), &self.device)?.to_dtype(self.dtype)?;
        let context = Tensor::cat(&[&src, &chunk], D::Minus1)?.unsqueeze(0)?;
        Ok(Prepared { text_ids, lyric_ids, encoder, context, frames })
    }

    /// Run the sampler from `noise` [1, T, 64]; returns latents [1, T, 64].
    pub fn denoise(&self, p: &Prepared, noise: Tensor, req: &MusicRequest, progress: &mut dyn FnMut(usize, usize) -> bool) -> Result<Tensor> {
        let dit = &self.core()?.dit;
        let cross = dit.cross_cache(&p.encoder)?;
        let bf = self.dtype == DType::BF16;
        let r = |x: f64| if bf { dit::bf16r(x) } else { x };
        let ts: Vec<f64> = schedule(req.steps, req.shift).into_iter().map(r).collect();
        let mut x = noise.to_dtype(self.dtype)?;
        for (i, &t) in ts.iter().enumerate() {
            let _pool = vs_device::Pool::new();
            if !progress(i, ts.len()) {
                return Err(Error::Cancelled);
            }
            let v = dit.forward(&x, t, &p.context, &cross)?;
            let before = x.clone();
            let denoised = (&before - (&v * t)?)?;
            if i + 1 == ts.len() {
                x = denoised.clone();
            } else {
                x = (&x - (&v * r(t - ts[i + 1]))?)?;
            }
            if req.dcw {
                x = dcw_double(&x, &denoised, t * 0.05, (1.0 - t) * 0.02)?;
            }
        }
        progress(ts.len(), ts.len());
        Ok(x)
    }

    /// Latents [1, T, 64] -> interleaved-free stereo: (left, right) at 48 kHz.
    pub fn decode(&self, latents: &Tensor, seconds: f32) -> Result<Vec<Vec<f32>>> {
        let z = latents.transpose(1, 2)?.contiguous()?;
        // Metal's convolutions need a scratch buffer 7x the size of their input;
        // shorter pieces keep it small in shared memory. The margin is the same,
        // so the samples are too.
        let chunk = if self.device.is_metal() { 64 } else { 256 };
        let audio = self.vae.decode_chunked(&z, chunk, 32)?.squeeze(0)?; // [C, N]
        let keep = ((seconds as f64) * self.sample_rate() as f64) as usize;
        let mut out = Vec::new();
        for c in 0..audio.dim(0)? {
            let mut v: Vec<f32> = audio.get(c)?.to_vec1()?;
            v.truncate(keep);
            out.push(v);
        }
        Ok(out)
    }

    /// Has the download got a planner model?
    pub fn has_planner(&self) -> bool {
        self.files.lm().is_some()
    }

    /// Run the planner: fills in tempo/key/time signature left on auto and
    /// the codes. The planner is loaded for this call only and freed after.
    pub fn plan(&mut self, req: &mut MusicRequest, progress: &mut dyn FnMut(Stage, usize, usize) -> bool) -> Result<()> {
        let dir = self.files.lm().ok_or_else(|| Error::Model("the planner model (acestep-5Hz-lm) is not in this download".into()))?;
        if !progress(Stage::PlannerLoad, 0, 1) {
            return Err(Error::Cancelled);
        }
        // make room: the text encoder is reloaded for the prompt afterwards
        if self.free_text_encoder {
            self.text = None;
            if self.device.is_metal() {
                self.core = None;
            }
            vs_device::release_memory();
        }
        let p = planner::Planner::load(&dir, &self.files.text_encoder().join("tokenizer.json"), &self.device, self.dtype)?;
        let instrumental = req.lyrics.trim().is_empty();
        let mut plan = planner::Plan {
            caption: req.caption.clone(),
            lyrics: if instrumental { INSTRUMENTAL.into() } else { req.lyrics.trim().to_string() },
            language: (!instrumental).then(|| req.language.clone()),
            seconds: req.seconds,
            bpm: req.bpm,
            key: req.key.clone(),
            time_signature: req.time_signature.clone(),
        };
        let mut rng = Rng::new(req.seed ^ 0x9E37_79B9_7F4A_7C15);
        if plan.bpm.is_none() || plan.key.is_none() || plan.time_signature.is_none() {
            p.choose_metas(&mut plan, &mut rng, &mut || !progress(Stage::PlannerLoad, 0, 1))?;
        }
        req.bpm = plan.bpm;
        req.key = plan.key.clone();
        req.time_signature = plan.time_signature.clone();
        let n = ((req.seconds * 5.0).round() as usize).max(1);
        req.codes = Some(p.codes(&plan, n, 2.0, 0.85, 0.9, &mut rng, &mut |i, n| progress(Stage::Planning, i, n))?);
        Ok(())
    }

    pub fn generate(&mut self, req: &mut MusicRequest, progress: &mut dyn FnMut(Stage, usize, usize) -> bool) -> Result<Vec<Vec<f32>>> {
        if req.planner && req.codes.is_none() {
            self.plan(req, progress)?;
            vs_device::release_memory(); // the planner is gone again
        }
        let req = &*req;
        let p = self.prepare(req)?;
        let noise = Rng::new(req.seed).normal(p.frames * self.cfg.audio_acoustic_hidden_dim);
        let noise = Tensor::from_vec(noise, (1, p.frames, self.cfg.audio_acoustic_hidden_dim), &self.device)?;
        let lat = self.denoise(&p, noise, req, &mut |i, n| progress(Stage::Music, i, n))?;
        let mut audio = self.decode(&lat, req.seconds)?;
        normalize_peak(&mut audio, -1.0);
        Ok(audio)
    }
}

/// Scale so the loudest sample sits at `db` dBFS, like the official app (-1 dB).
pub fn normalize_peak(channels: &mut [Vec<f32>], db: f32) {
    let peak = channels.iter().flat_map(|c| c.iter()).fold(0f32, |m, &x| m.max(x.abs()));
    if peak > 1e-6 {
        let g = 10f32.powf(db / 20.0) / peak;
        channels.iter_mut().for_each(|c| c.iter_mut().for_each(|x| *x *= g));
    }
}

/// Where a downloaded model might be. `VSRS_MUSIC_MODEL` wins.
pub fn find_model_dir() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    if let Ok(p) = std::env::var("VSRS_MUSIC_MODEL") {
        let p = PathBuf::from(p);
        if is_model_dir(&p) {
            return Some(p);
        }
    }
    let mut c = vs_device::model_dirs("Ace-Step1.5");
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let home = PathBuf::from(home);
        c.push(home.join("models/Ace-Step1.5"));
        let hub = home.join(".cache/huggingface/hub/models--ACE-Step--Ace-Step1.5/snapshots");
        if let Ok(rd) = std::fs::read_dir(hub) {
            c.extend(rd.flatten().map(|e| e.path()));
        }
    }
    c.into_iter().find(|p| is_model_dir(p))
}
