//! Config files of an ACE-Step 1.5 checkpoint folder.

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// acestep-v15-*/config.json
#[derive(Debug, Clone, Deserialize)]
pub struct AceConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub attention_bias: bool,
    pub rope_theta: f64,
    pub layer_types: Vec<String>,
    pub sliding_window: Option<usize>,
    pub num_hidden_layers: usize,
    pub num_lyric_encoder_hidden_layers: usize,
    pub num_timbre_encoder_hidden_layers: usize,
    pub text_hidden_dim: usize,
    pub timbre_hidden_dim: usize,
    #[serde(default = "fix_frame")]
    pub timbre_fix_frame: usize,
    pub in_channels: usize,
    pub audio_acoustic_hidden_dim: usize,
    pub patch_size: usize,
    #[serde(default)]
    pub is_turbo: bool,
    #[serde(default)]
    pub encoder_hidden_size: Option<usize>,
    #[serde(default = "fsq_levels")]
    pub fsq_input_levels: Vec<u32>,
    #[serde(default = "pool_window")]
    pub pool_window_size: usize,
    #[serde(default = "pooler_layers")]
    pub num_attention_pooler_hidden_layers: usize,
}

fn fix_frame() -> usize {
    750
}
fn fsq_levels() -> Vec<u32> {
    vec![8, 8, 8, 5, 5, 5]
}
fn pool_window() -> usize {
    5
}
fn pooler_layers() -> usize {
    2
}

impl AceConfig {
    pub fn is_sliding(&self, i: usize) -> bool {
        self.layer_types.get(i).is_some_and(|t| t == "sliding_attention")
    }
    pub fn window(&self) -> usize {
        self.sliding_window.unwrap_or(128)
    }
}

/// vae/config.json (diffusers AutoencoderOobleck)
#[derive(Debug, Clone, Deserialize)]
pub struct VaeConfig {
    pub audio_channels: usize,
    pub channel_multiples: Vec<usize>,
    pub decoder_channels: usize,
    pub decoder_input_channels: usize,
    pub downsampling_ratios: Vec<usize>,
    pub encoder_hidden_size: usize,
    pub sampling_rate: u32,
}

/// The files of one downloaded "ACE-Step/Ace-Step1.5" folder.
#[derive(Debug, Clone)]
pub struct ModelFiles {
    pub root: PathBuf,
    pub dit: PathBuf,
}

impl ModelFiles {
    /// `root` is the download folder; the DiT is the first acestep-v15-* folder
    /// (turbo preferred).
    pub fn find(root: &Path) -> Option<Self> {
        let mut dits: Vec<PathBuf> = std::fs::read_dir(root)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir() && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("acestep-v15")))
            .filter(|p| p.join("config.json").is_file() && p.join("model.safetensors").is_file())
            .collect();
        dits.sort_by_key(|p| (!p.to_string_lossy().ends_with("turbo"), p.clone()));
        let dit = dits.into_iter().next()?;
        let me = Self { root: root.to_path_buf(), dit };
        me.complete().then_some(me)
    }
    pub fn text_encoder(&self) -> PathBuf {
        self.root.join("Qwen3-Embedding-0.6B")
    }
    pub fn vae(&self) -> PathBuf {
        self.root.join("vae")
    }
    pub fn lm(&self) -> Option<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(&self.root)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("acestep-5Hz-lm")))
            .filter(|p| p.join("model.safetensors").is_file())
            .collect();
        v.sort();
        v.into_iter().next()
    }
    fn complete(&self) -> bool {
        self.dit.join("silence_latent.pt").is_file()
            && self.text_encoder().join("model.safetensors").is_file()
            && self.text_encoder().join("tokenizer.json").is_file()
            && self.vae().join("diffusion_pytorch_model.safetensors").is_file()
    }
}

pub fn is_model_dir(dir: &Path) -> bool {
    ModelFiles::find(dir).is_some()
}
