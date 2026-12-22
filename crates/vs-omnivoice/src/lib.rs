//! OmniVoice engine for voxatelier, running on candle.
//!
//! Text -> audio codes (Qwen3 backbone + masked decoding) -> waveform
//! (Higgs Audio v2 codec decoder). Encoding a reference clip (cloning) and the
//! full output post-processing come in later stages.

pub mod codec;
pub mod config;
mod engine;
pub mod hubert;
pub mod lm;
pub mod maskgit;
pub mod reference;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_core::{DType, Device};
use vs_text::prompt::{build_prompt_tokens, PromptSpec};
use vs_text::{chunk, duration, Tokenizer};

pub use codec::{CodecConfig, CodecDecoder, CodecEncoder, EncoderConfig};
pub use config::OmniVoiceConfig;
pub use engine::{OmniVoiceEngine, ENGINE_ID};
pub use lm::OmniVoiceLm;
pub use maskgit::{DecodeConfig, Rng};

/// Audio codes per second of the Higgs audio codec (24 kHz / 960).
pub const FRAME_RATE: f64 = 25.0;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("model files: {0}")]
    Model(String),
    #[error("tokenizer: {0}")]
    Tokenizer(#[from] vs_text::tokenizer::TokenizerError),
    #[error("{0}")]
    Instruct(#[from] vs_text::voice_design::InstructError),
    #[error("invalid input: {0}")]
    Input(String),
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
    #[error("cancelled")]
    Cancelled,
}

pub type Result<T> = std::result::Result<T, Error>;

/// Paths inside a k2-fsa/OmniVoice snapshot folder.
#[derive(Debug, Clone)]
pub struct ModelFiles {
    pub config: PathBuf,
    pub tokenizer: PathBuf,
    pub weights: PathBuf,
    pub codec_config: PathBuf,
    pub codec_weights: PathBuf,
}

impl ModelFiles {
    pub fn in_dir(dir: impl AsRef<Path>) -> Self {
        let d = dir.as_ref();
        Self {
            config: d.join("config.json"),
            tokenizer: d.join("tokenizer.json"),
            weights: d.join("model.safetensors"),
            codec_config: d.join("audio_tokenizer").join("config.json"),
            codec_weights: d.join("audio_tokenizer").join("model.safetensors"),
        }
    }
}

/// A reference voice already encoded as audio codes (cloning).
#[derive(Debug, Clone)]
pub struct ReferenceVoice {
    pub text: String,
    /// `K` rows of codes.
    pub codes: Vec<Vec<u32>>,
    /// RMS level of the original reference clip (before any input gain).
    pub rms: Option<f32>,
}

/// Everything needed to synthesize one text.
#[derive(Debug, Clone)]
pub struct Synthesis {
    pub text: String,
    pub language: Option<String>,
    pub instruct: Option<String>,
    pub reference: Option<ReferenceVoice>,
    pub speed: Option<f64>,
    /// Fixed duration in seconds; overrides `speed`.
    pub duration: Option<f64>,
    pub decode: DecodeConfig,
    /// Prepend `<|denoise|>` when cloning (reference default: true).
    pub denoise: bool,
    pub seed: u64,
    /// Split texts longer than this many seconds into chunks (reference: 30).
    pub chunk_threshold_secs: f64,
    /// Target length of each chunk in seconds (reference: 15).
    pub chunk_secs: f64,
    /// Apply the finishing pass (pause trimming, volume, fades).
    pub finish: bool,
    /// Pauses longer than this are shortened (ms, reference: 500; 0 = keep).
    pub max_pause_ms: i64,
}

impl Synthesis {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            language: None,
            instruct: None,
            reference: None,
            speed: None,
            duration: None,
            decode: DecodeConfig::default(),
            denoise: true,
            seed: 0,
            chunk_threshold_secs: 30.0,
            chunk_secs: 15.0,
            finish: true,
            max_pause_ms: 500,
        }
    }
}

/// Codes for one generated piece of text, `K` rows.
#[derive(Debug, Clone, PartialEq)]
pub struct CodeChunk {
    pub text: String,
    pub codes: Vec<Vec<u32>>,
}

/// One planned chunk: its text and how many frames to generate.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedChunk {
    pub text: String,
    pub target_len: usize,
    /// Effective speaking-rate factor (derived from `duration` when set).
    pub speed: f64,
}

/// Decide chunking and frame counts the way the reference does.
/// `ref_text`/`ref_len` describe the cloning reference, if any.
pub fn plan_chunks(
    s: &Synthesis,
    ref_text: Option<&str>,
    ref_len: Option<usize>,
) -> Vec<PlannedChunk> {
    let user_speed = s.speed.unwrap_or(1.0);
    let est_speed = if s.duration.is_some() {
        1.0
    } else {
        user_speed
    };
    let est = duration::estimate_target_tokens(&s.text, ref_text, ref_len, est_speed);
    // a fixed duration sets the frame count and implies a speed for chunks
    let (target, speed) = match s.duration {
        Some(d) => {
            let target = ((d * FRAME_RATE) as i64).max(1) as usize;
            (target, est as f64 / target as f64)
        }
        None => (est, user_speed),
    };
    let threshold = (s.chunk_threshold_secs * FRAME_RATE) as usize;
    if target <= threshold {
        return vec![PlannedChunk {
            text: s.text.clone(),
            target_len: target,
            speed,
        }];
    }
    let n_chars = s.text.chars().count().max(1);
    let per_char = target as f64 / n_chars as f64;
    let chunk_len = (s.chunk_secs * FRAME_RATE / per_char) as usize;
    let texts = chunk::chunk_text_punctuation(&s.text, chunk_len, Some(3));
    // chunk 0 of a voice without reference becomes the reference for the rest
    let first = texts.first().cloned();
    texts
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let (rt, rl) = match (ref_text, ref_len) {
                (Some(rt), Some(rl)) => (Some(rt.to_string()), Some(rl)),
                _ if i == 0 => (None, None),
                _ => (first.clone(), None), // length filled in at decode time
            };
            let target_len = duration::estimate_target_tokens(t, rt.as_deref(), rl, speed);
            PlannedChunk {
                text: t.clone(),
                target_len,
                speed,
            }
        })
        .collect()
}

pub struct OmniVoice {
    pub config: OmniVoiceConfig,
    pub tokenizer: Tokenizer,
    pub lm: OmniVoiceLm,
    /// Loaded when the model folder has `audio_tokenizer/`.
    pub codec: Option<CodecDecoder>,
    /// Codec encoder for cloning; loaded on first use.
    encoder: Mutex<Option<Arc<CodecEncoder>>>,
    files: Option<ModelFiles>,
    dtype: DType,
    device: Device,
}

impl OmniVoice {
    /// Load from a model folder. `dtype` F32 on CPU; BF16/F16 on GPU.
    pub fn load(files: &ModelFiles, device: &Device, dtype: DType) -> Result<Self> {
        let config = OmniVoiceConfig::from_file(&files.config).map_err(Error::Model)?;
        let tokenizer = Tokenizer::from_file(&files.tokenizer)?;
        // SAFETY: the weights file is memory-mapped read-only and must not be
        // modified while the model is loaded.
        let vb = unsafe { vs_device::load_weights(&[&files.weights], dtype, device)? };
        let lm = OmniVoiceLm::load(&config, vb)?;
        let codec = if files.codec_weights.exists() {
            Some(Self::load_codec(files, device, dtype)?)
        } else {
            None
        };
        Ok(Self {
            config,
            tokenizer,
            lm,
            codec,
            encoder: Mutex::new(None),
            files: Some(files.clone()),
            dtype,
            device: device.clone(),
        })
    }

    /// Load only the codec decoder (codes -> audio).
    pub fn load_codec(files: &ModelFiles, device: &Device, dtype: DType) -> Result<CodecDecoder> {
        let cfg = CodecConfig::from_file(&files.codec_config).map_err(Error::Model)?;
        // SAFETY: read-only memory map, see `load`.
        let vb =
            unsafe { vs_device::load_weights(&[&files.codec_weights], dtype, device)? };
        Ok(CodecDecoder::load(cfg, vb)?)
    }

    pub fn from_parts(config: OmniVoiceConfig, tokenizer: Tokenizer, lm: OmniVoiceLm) -> Self {
        let device = lm.device().clone();
        Self {
            config,
            tokenizer,
            lm,
            codec: None,
            encoder: Mutex::new(None),
            files: None,
            dtype: DType::F32,
            device,
        }
    }

    /// Load the codec encoder (HuBERT + DAC encoder + quantiser).
    pub fn load_encoder(files: &ModelFiles, device: &Device, dtype: DType) -> Result<CodecEncoder> {
        let cfg = CodecConfig::from_file(&files.codec_config).map_err(Error::Model)?;
        let text = std::fs::read_to_string(&files.codec_config)
            .map_err(|e| Error::Model(format!("{}: {e}", files.codec_config.display())))?;
        let enc: EncoderConfig = serde_json::from_str(&text)
            .map_err(|e| Error::Model(format!("{}: {e}", files.codec_config.display())))?;
        // SAFETY: read-only memory map, see `load`.
        let vb =
            unsafe { vs_device::load_weights(&[&files.codec_weights], dtype, device)? };
        Ok(CodecEncoder::load(&cfg, enc, vb)?)
    }

    fn encoder(&self) -> Result<Arc<CodecEncoder>> {
        let mut slot = self
            .encoder
            .lock()
            .map_err(|_| Error::Model("encoder lock poisoned".into()))?;
        if let Some(e) = slot.as_ref() {
            return Ok(e.clone());
        }
        let files = self
            .files
            .as_ref()
            .ok_or_else(|| Error::Model("model folder unknown".into()))?;
        let e = Arc::new(Self::load_encoder(files, &self.device, self.dtype)?);
        *slot = Some(e.clone());
        Ok(e)
    }

    /// Turn a recording and its exact transcript into a cloning reference.
    /// `samples` is mono audio at `sample_rate`.
    pub fn create_reference(
        &self,
        samples: &[f32],
        sample_rate: u32,
        transcript: &str,
    ) -> Result<ReferenceVoice> {
        let text = transcript.trim();
        if text.is_empty() {
            return Err(Error::Input(
                "type exactly what is said in the reference recording".into(),
            ));
        }
        let enc = self.encoder()?;
        let prepared = reference::prepare_reference(samples, sample_rate, enc.hop_length(), true)?;
        let codes = enc.encode(&prepared.audio)?;
        Ok(ReferenceVoice {
            text: vs_text::chunk::add_punctuation(text),
            codes,
            rms: Some(prepared.rms),
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.codec
            .as_ref()
            .map_or(24_000, CodecDecoder::sample_rate)
    }

    /// Text -> audio samples at `sample_rate()`: generate, decode, blend the
    /// pieces of a long text together, then (unless `finish` is off) shorten
    /// long pauses, set the volume and add fades.
    /// `[pause 1s]` markers in the text become exact silences between the
    /// parts, each part generated on its own.
    pub fn synthesize(
        &self,
        s: &Synthesis,
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Vec<f32>> {
        let segments = vs_text::chunk::parse_pause_markers(&s.text);
        if segments.len() <= 1 && segments.first().is_none_or(|x| x.1 == 0) {
            return self.synthesize_part(s, progress);
        }
        let rate = self.sample_rate();
        let spoken: Vec<usize> = (0..segments.len()).filter(|&i| !segments[i].0.trim().is_empty()).collect();
        if spoken.is_empty() {
            return Err(Error::Input("text is empty".into()));
        }
        let mut out: Vec<f32> = Vec::new();
        for (i, (text, pause_ms)) in segments.iter().enumerate() {
            if let Some(n) = spoken.iter().position(|&x| x == i) {
                let mut part = s.clone();
                part.text = text.trim().to_string();
                let total_parts = spoken.len();
                let audio = self.synthesize_part(&part, &mut |done, total| {
                    progress(n * 1000 + done * 1000 / total.max(1), total_parts * 1000)
                })?;
                out.extend_from_slice(&audio);
            }
            out.extend(std::iter::repeat_n(0.0, (*pause_ms as usize * rate as usize) / 1000));
        }
        Ok(out)
    }

    fn synthesize_part(
        &self,
        s: &Synthesis,
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Vec<f32>> {
        let codec = self
            .codec
            .as_ref()
            .ok_or_else(|| Error::Model("audio_tokenizer folder not found".into()))?;
        let chunks = self.generate_codes(s, progress)?;
        let mut pieces = Vec::with_capacity(chunks.len());
        for c in &chunks {
            pieces.push(codec.decode(&c.codes)?);
        }
        let rate = codec.sample_rate();
        let raw = vs_audio::post::join_chunks(&pieces, rate, 60);
        if !s.finish {
            return Ok(raw);
        }
        let ref_rms = s.reference.as_ref().and_then(|r| r.rms);
        let opts = vs_audio::post::FinishOptions {
            max_pause_ms: s.max_pause_ms,
            ref_rms,
        };
        let audio = vs_audio::post::finish(&raw, rate, opts);
        Ok(audio)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Generate audio codes for `s`. Long texts come back as several chunks.
    /// `progress(done, total)` counts decoding steps over all chunks and can
    /// return `false` to cancel.
    pub fn generate_codes(
        &self,
        s: &Synthesis,
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Vec<CodeChunk>> {
        if s.text.trim().is_empty() {
            return Err(Error::Input("text is empty".into()));
        }
        let k = self.config.num_audio_codebook;
        if let Some(r) = &s.reference {
            if r.codes.len() != k || r.codes.iter().any(|row| row.len() != r.codes[0].len()) {
                return Err(Error::Input(format!(
                    "reference codes must be {k} rows of equal length"
                )));
            }
        }
        let ref_text = s.reference.as_ref().map(|r| r.text.as_str());
        let ref_len = s.reference.as_ref().map(|r| r.codes[0].len());
        let plan = plan_chunks(s, ref_text, ref_len);

        let total_steps = plan.len() * s.decode.num_step;
        let mut done = 0usize;
        let mut rng = Rng::new(s.seed);
        let mut out: Vec<CodeChunk> = Vec::with_capacity(plan.len());

        for (i, chunk) in plan.iter().enumerate() {
            // reference for this chunk: the user's voice, or chunk 0's output
            let (reference, target_len): (Option<ReferenceVoice>, usize) =
                match (&s.reference, out.first()) {
                    (Some(r), _) => (Some(r.clone()), chunk.target_len),
                    (None, Some(first)) if i > 0 => {
                        let r = ReferenceVoice {
                            text: first.text.clone(),
                            codes: first.codes.clone(),
                            rms: None,
                        };
                        let len = duration::estimate_target_tokens(
                            &chunk.text,
                            Some(&r.text),
                            Some(r.codes[0].len()),
                            chunk.speed,
                        );
                        (Some(r), len)
                    }
                    _ => (None, chunk.target_len),
                };
            let tokens = build_prompt_tokens(
                &self.tokenizer,
                &PromptSpec {
                    text: &chunk.text,
                    language: s.language.as_deref(),
                    instruct: s.instruct.as_deref(),
                    ref_text: reference.as_ref().map(|r| r.text.as_str()),
                    has_ref_audio: reference.is_some(),
                    denoise: s.denoise,
                },
            )?;
            let mut text_ids = tokens.style;
            text_ids.extend(tokens.text);
            let empty: Vec<Vec<u32>> = Vec::new();
            let prompt = maskgit::ChunkPrompt {
                text_ids: &text_ids,
                ref_codes: reference.as_ref().map_or(&empty, |r| &r.codes),
                target_len,
            };
            let base = done;
            let mut step_cb = |step: usize, _n: usize| progress(base + step, total_steps);
            let codes = maskgit::decode(
                &self.lm,
                &prompt,
                &s.decode,
                self.config.audio_mask_id,
                k,
                &mut rng,
                &mut step_cb,
            )?
            .ok_or(Error::Cancelled)?;
            done += s.decode.num_step;
            out.push(CodeChunk {
                text: chunk.text.clone(),
                codes,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_is_one_chunk() {
        let s = Synthesis::new("Halo, apa kabar?");
        let plan = plan_chunks(&s, None, None);
        assert_eq!(plan.len(), 1);
        assert!(plan[0].target_len >= 1);
    }

    #[test]
    fn long_text_is_chunked_at_sentences() {
        let sentence =
            "Matahari mulai tenggelam ketika Haruto berdiri di depan gerbang sekolah yang sepi. ";
        let s = Synthesis::new(sentence.repeat(40));
        let plan = plan_chunks(&s, None, None);
        assert!(plan.len() > 1, "expected chunks, got {}", plan.len());
        assert!(plan.iter().all(|c| c.text.ends_with('.')));
    }

    #[test]
    fn duration_sets_frames() {
        let mut s = Synthesis::new("Halo.");
        s.duration = Some(2.0);
        assert_eq!(plan_chunks(&s, None, None)[0].target_len, 50);
    }
}
