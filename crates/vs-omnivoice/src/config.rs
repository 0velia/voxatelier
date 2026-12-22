//! `config.json` of the k2-fsa/OmniVoice checkpoint.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct LlmConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub vocab_size: usize,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
}

impl LlmConfig {
    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(1_000_000.0)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct OmniVoiceConfig {
    pub audio_vocab_size: usize,
    pub audio_mask_id: u32,
    pub num_audio_codebook: usize,
    pub llm_config: LlmConfig,
}

impl OmniVoiceConfig {
    pub fn from_file(path: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_checkpoint_config() {
        let json = r#"{"audio_mask_id":1024,"audio_vocab_size":1025,"num_audio_codebook":8,
          "llm_config":{"hidden_size":1024,"intermediate_size":3072,"num_hidden_layers":28,
          "num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-6,
          "vocab_size":151676,"rope_parameters":{"rope_theta":1000000,"rope_type":"default"}}}"#;
        let c: OmniVoiceConfig = serde_json::from_str(json).unwrap();
        assert_eq!(c.llm_config.rope_theta(), 1e6);
        assert_eq!(c.num_audio_codebook, 8);
    }
}
