//! Settings read from the model folder (diffusers layout).

use std::path::Path;

use serde::Deserialize;

use crate::Error;

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, Error> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| Error::Model(format!("{}: {e}", path.display())))
}

/// `transformer/config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct DitConfig {
    pub in_dim: usize,
    pub out_dim: usize,
    pub text_dim: usize,
    pub freq_dim: usize,
    pub eps: f64,
    pub patch_size: Vec<usize>,
    pub dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    #[serde(default)]
    pub has_image_input: bool,
}

impl DitConfig {
    pub fn patch(&self) -> usize {
        self.patch_size.first().copied().unwrap_or(1)
    }
    pub fn head_dim(&self) -> usize {
        self.dim / self.num_heads
    }
}

/// `text_encoder/config.json` (Qwen3).
#[derive(Debug, Clone, Deserialize)]
pub struct QwenConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub rms_norm_eps: f64,
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    pub vocab_size: usize,
}

impl QwenConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)
    }
    pub fn theta(&self) -> f64 {
        self.rope_theta
            .or_else(|| self.rope_parameters.as_ref().and_then(|p| p.get("rope_theta")).and_then(|v| v.as_f64()))
            .unwrap_or(1_000_000.0)
    }
}

/// Everything about one MOSS-SoundEffect v2 folder.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub dit: DitConfig,
    pub text: QwenConfig,
    /// Flow-match shift from `scheduler/scheduler_config.json` (default 5).
    pub shift: f64,
    pub sample_rate: u32,
    pub max_seconds: u32,
}

impl ModelConfig {
    pub fn load(dir: &Path) -> Result<Self, Error> {
        let dit: DitConfig = read_json(&dir.join("transformer/config.json"))?;
        let text: QwenConfig = read_json(&dir.join("text_encoder/config.json"))?;
        let sched: serde_json::Value = read_json(&dir.join("scheduler/scheduler_config.json")).unwrap_or_default();
        let index: serde_json::Value = read_json(&dir.join("model_index.json")).unwrap_or_default();
        Ok(Self {
            dit,
            text,
            shift: sched.get("shift").and_then(|v| v.as_f64()).unwrap_or(5.0),
            sample_rate: index.get("sample_rate").and_then(|v| v.as_u64()).unwrap_or(48_000) as u32,
            max_seconds: index.get("max_inference_seconds").and_then(|v| v.as_u64()).unwrap_or(30) as u32,
        })
    }
}

/// Is `dir` a MOSS-SoundEffect v2 folder?
pub fn is_model_dir(dir: &Path) -> bool {
    dir.join("transformer/config.json").is_file()
        && dir.join("text_encoder/config.json").is_file()
        && dir.join("vae").is_dir()
        && (dir.join("tokenizer/tokenizer.json").is_file() || dir.join("text_encoder/tokenizer.json").is_file())
}
