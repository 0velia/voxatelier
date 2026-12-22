//! Shared interface every speech engine in voxatelier implements.
//!
//! The app only talks to engines through [`TtsEngine`], so OmniVoice and
//! (later) Qwen3-TTS can sit behind the same engine picker. A saved voice keeps
//! the user's original recording; each engine turns it into its own
//! [`VoicePrompt`] once and the app caches that per engine.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Mono audio buffer, samples in [-1, 1].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Audio {
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Self {
        Self {
            samples,
            sample_rate,
        }
    }
    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.samples.len() as f64 / self.sample_rate as f64
        }
    }
    /// Root-mean-square level of the whole buffer.
    pub fn rms(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum / self.samples.len() as f64).sqrt() as f32
    }
}

/// Stable identifier of an engine, e.g. `"omnivoice"` or `"qwen3-tts"`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EngineId(pub String);

impl fmt::Display for EngineId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// What languages an engine can speak.
#[derive(Clone, Debug)]
pub enum LanguageSupport {
    /// A fixed list of language ids the engine accepts.
    Listed(Vec<Language>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Language {
    /// Engine-facing id, e.g. `"id"` for Indonesian.
    pub id: String,
    /// Human-readable name, e.g. `"Indonesian"`.
    pub name: String,
}

/// Static description of an engine, shown in the engine picker.
#[derive(Clone, Debug)]
pub struct EngineInfo {
    pub id: EngineId,
    pub display_name: String,
    pub languages: LanguageSupport,
    pub supports_cloning: bool,
    pub supports_voice_design: bool,
    /// Native output sample rate.
    pub sample_rate: u32,
}

impl EngineInfo {
    pub fn speaks(&self, language_id: &str) -> bool {
        match &self.languages {
            LanguageSupport::Listed(list) => list.iter().any(|l| l.id == language_id),
        }
    }
}

/// An engine-specific encoding of a reference voice (e.g. OmniVoice RVQ codes).
/// Opaque to the app; it is cached per (saved voice, engine).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct VoicePrompt {
    pub engine: EngineId,
    /// Transcript of the reference recording.
    pub ref_text: String,
    /// RMS of the reference recording after the engine's input gain.
    pub ref_rms: f32,
    /// Engine-defined payload.
    pub data: Vec<u8>,
}

/// How the voice of the output is chosen.
#[derive(Clone, Debug)]
pub enum VoiceMode {
    /// The model picks a voice.
    Auto,
    /// Describe the voice with attribute keywords ("female, young adult, low pitch").
    Design { instruct: String },
    /// Clone a voice from a prepared prompt.
    Clone { prompt: VoicePrompt },
}

/// Engine-independent generation request.
#[derive(Clone, Debug)]
pub struct GenerateRequest {
    pub text: String,
    /// Language name or id; `None` lets the model decide.
    pub language: Option<String>,
    pub voice: VoiceMode,
    /// Speaking rate multiplier (> 1 faster). Ignored when `duration` is set.
    pub speed: Option<f32>,
    /// Fixed output length in seconds.
    pub duration: Option<f32>,
    /// Seed for reproducible sampling.
    pub seed: Option<u64>,
    /// Shorten pauses longer than this many ms in the finished audio
    /// (`None` = engine default, `Some(0)` = keep pauses as generated).
    pub max_pause_ms: Option<i64>,
    /// Extra style keywords added to any voice mode, e.g. "whisper" or
    /// "british accent" (engines ignore what they don't understand).
    pub style: Option<String>,
    /// How lively the delivery is; 1.0 = engine default, 0 = flat, 2 = very lively.
    pub expressiveness: Option<f32>,
}

impl GenerateRequest {
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            language: None,
            voice: VoiceMode::Auto,
            speed: None,
            duration: None,
            seed: None,
            max_pause_ms: None,
            style: None,
            expressiveness: None,
        }
    }
}

/// Progress callback payload. `fraction` is in [0, 1].
#[derive(Clone, Debug)]
pub struct Progress {
    pub stage: &'static str,
    pub fraction: f32,
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("the {engine} engine does not support {what}")]
    Unsupported { engine: EngineId, what: String },
    #[error("model files: {0}")]
    Model(String),
    #[error("generation was cancelled")]
    Cancelled,
    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, EngineError>;

/// A text-to-speech engine. Implementations must be usable from a worker
/// thread while the UI thread keeps running.
pub trait TtsEngine: Send + Sync {
    fn info(&self) -> &EngineInfo;

    /// Encode a reference recording into this engine's voice prompt.
    fn create_voice(&self, reference: &Audio, transcript: &str) -> Result<VoicePrompt>;

    /// Synthesize speech. `progress` may be called many times; returning
    /// `false` from it requests cancellation.
    fn generate(
        &self,
        request: &GenerateRequest,
        progress: &mut dyn FnMut(Progress) -> bool,
    ) -> Result<Audio>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_rms_and_duration() {
        let a = Audio::new(vec![0.5, -0.5, 0.5, -0.5], 4);
        assert!((a.rms() - 0.5).abs() < 1e-6);
        assert!((a.duration_secs() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn engine_language_check() {
        let info = EngineInfo {
            id: EngineId("x".into()),
            display_name: "X".into(),
            languages: LanguageSupport::Listed(vec![Language {
                id: "id".into(),
                name: "Indonesian".into(),
            }]),
            supports_cloning: true,
            supports_voice_design: false,
            sample_rate: 24000,
        };
        assert!(info.speaks("id"));
        assert!(!info.speaks("en"));
    }
}
