//! config.json of a VoxCPM2 model folder.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct RopeScaling {
    #[serde(rename = "type", default)]
    pub kind: String,
    pub long_factor: Vec<f64>,
    pub short_factor: Vec<f64>,
    pub original_max_position_embeddings: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LmConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_scaling: Option<RopeScaling>,
    pub vocab_size: usize,
    #[serde(default = "yes")]
    pub use_mup: bool,
    #[serde(default = "one")]
    pub scale_emb: f64,
    #[serde(default = "one")]
    pub scale_depth: f64,
    #[serde(default = "theta")]
    pub rope_theta: f64,
    pub kv_channels: Option<usize>,
    #[serde(default)]
    pub no_rope: bool,
}

fn yes() -> bool {
    true
}
fn one() -> f64 {
    1.0
}
fn theta() -> f64 {
    10000.0
}

impl LmConfig {
    pub fn head_dim(&self) -> usize {
        self.kv_channels.unwrap_or(self.hidden_size / self.num_attention_heads)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct BlockConfig {
    pub hidden_dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub kv_channels: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VaeConfig {
    #[serde(default = "enc_dim")]
    pub encoder_dim: usize,
    #[serde(default = "enc_rates")]
    pub encoder_rates: Vec<usize>,
    #[serde(default = "latent")]
    pub latent_dim: usize,
    #[serde(default = "dec_dim")]
    pub decoder_dim: usize,
    #[serde(default = "dec_rates")]
    pub decoder_rates: Vec<usize>,
    #[serde(default = "yes")]
    pub depthwise: bool,
    #[serde(default = "sr_in")]
    pub sample_rate: u32,
    #[serde(default = "sr_out")]
    pub out_sample_rate: u32,
    #[serde(default = "bins")]
    pub sr_bin_boundaries: Option<Vec<u32>>,
}

fn enc_dim() -> usize {
    128
}
fn enc_rates() -> Vec<usize> {
    vec![2, 5, 8, 8]
}
fn latent() -> usize {
    64
}
fn dec_dim() -> usize {
    2048
}
fn dec_rates() -> Vec<usize> {
    vec![8, 6, 5, 2, 2, 2]
}
fn sr_in() -> u32 {
    16000
}
fn sr_out() -> u32 {
    48000
}
fn bins() -> Option<Vec<u32>> {
    Some(vec![20000, 30000, 40000])
}

impl Default for VaeConfig {
    fn default() -> Self {
        serde_json::from_str("{}").unwrap()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub lm_config: LmConfig,
    #[serde(default = "patch")]
    pub patch_size: usize,
    #[serde(default = "feat")]
    pub feat_dim: usize,
    #[serde(default = "res_layers")]
    pub residual_lm_num_layers: usize,
    #[serde(default)]
    pub residual_lm_no_rope: bool,
    #[serde(default = "sq_dim")]
    pub scalar_quantization_latent_dim: usize,
    #[serde(default = "sq_scale")]
    pub scalar_quantization_scale: usize,
    pub encoder_config: BlockConfig,
    pub dit_config: BlockConfig,
    #[serde(default)]
    pub audio_vae_config: Option<VaeConfig>,
}

fn patch() -> usize {
    4
}
fn feat() -> usize {
    64
}
fn res_layers() -> usize {
    8
}
fn sq_dim() -> usize {
    512
}
fn sq_scale() -> usize {
    9
}

impl Config {
    pub fn load(dir: &std::path::Path) -> Result<Self, String> {
        let p = dir.join("config.json");
        let s = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        serde_json::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))
    }

    pub fn vae(&self) -> VaeConfig {
        self.audio_vae_config.clone().unwrap_or_default()
    }

    /// A copy of the LM config reshaped for a sub-transformer, as the
    /// reference builds them.
    pub fn sub_lm(&self, b: &BlockConfig) -> LmConfig {
        let mut c = self.lm_config.clone();
        c.hidden_size = b.hidden_dim;
        c.intermediate_size = b.ffn_dim;
        c.num_attention_heads = b.num_heads;
        c.num_hidden_layers = b.num_layers;
        c.kv_channels = b.kv_channels;
        c.vocab_size = 0;
        c
    }

    pub fn residual_lm(&self) -> LmConfig {
        let mut c = self.lm_config.clone();
        c.num_hidden_layers = self.residual_lm_num_layers;
        c.vocab_size = 0;
        c.no_rope = self.residual_lm_no_rope;
        c
    }
}

pub fn is_model_dir(dir: &std::path::Path) -> bool {
    dir.join("config.json").is_file()
        && dir.join("tokenizer.json").is_file()
        && (dir.join("model.safetensors").is_file() || dir.join("pytorch_model.bin").is_file())
        && (dir.join("audiovae.safetensors").is_file() || dir.join("audiovae.pth").is_file())
}
