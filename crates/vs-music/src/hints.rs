//! Planner codes -> the music model's 25 Hz guide ("LM hints"):
//! residual FSQ code lookup + project_out, then the audio detokenizer that
//! expands each 5 Hz code into `pool_window_size` frames.

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{linear, Linear, VarBuilder};

use crate::config::AceConfig;
use crate::layers::{rope_tables, EncoderLayer, RmsNorm};

pub struct Hints {
    levels: Vec<u32>,
    basis: Vec<u32>,
    project_out: Linear,
    embed: Linear,
    special: Tensor,
    layers: Vec<EncoderLayer>,
    norm: RmsNorm,
    proj_out: Linear,
    pool: usize,
    head_dim: usize,
    theta: f64,
    dtype: DType,
    device: Device,
}

impl Hints {
    /// `vb` is the DiT checkpoint root (keys tokenizer.quantizer.* and detokenizer.*).
    pub fn load(c: &AceConfig, vb: VarBuilder) -> Result<Self> {
        let levels = c.fsq_input_levels.clone();
        let mut basis = vec![1u32; levels.len()];
        for i in 1..levels.len() {
            basis[i] = basis[i - 1] * levels[i - 1];
        }
        let h = c.hidden_size;
        let d = vb.pp("detokenizer");
        let layers = (0..c.num_attention_pooler_hidden_layers)
            .map(|i| EncoderLayer::load(c, i, d.pp(format!("layers.{i}"))))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            project_out: linear(levels.len(), h, vb.pp("tokenizer.quantizer.project_out"))?,
            embed: linear(h, h, d.pp("embed_tokens"))?,
            special: d.get((1, c.pool_window_size, h), "special_tokens")?,
            layers,
            norm: RmsNorm::load(h, c.rms_norm_eps, d.pp("norm"))?,
            proj_out: linear(h, c.audio_acoustic_hidden_dim, d.pp("proj_out"))?,
            pool: c.pool_window_size,
            head_dim: c.head_dim,
            theta: c.rope_theta,
            dtype: vb.dtype(),
            device: vb.device().clone(),
            levels,
            basis,
        })
    }

    /// FSQ codes for indices, in [-1, 1]: [n, levels.len()] f32.
    pub fn fsq_codes(&self, codes: &[u32]) -> Vec<f32> {
        codes
            .iter()
            .flat_map(|&c| {
                // symmetric FSQ (preserve_symmetry=True in ResidualFSQ): 0..l-1 -> [-1, 1]
                self.levels.iter().zip(&self.basis).map(move |(&l, &b)| ((c / b) % l) as f32 * (2.0 / (l - 1) as f32) - 1.0)
            })
            .collect()
    }

    /// Codes (5 Hz) -> hints [1, n*pool, 64] in the model dtype.
    pub fn forward(&self, codes: &[u32]) -> Result<Tensor> {
        let n = codes.len();
        let q = Tensor::from_vec(self.fsq_codes(codes), (1, n, self.levels.len()), &self.device)?;
        // the quantizer runs in f32 in the reference
        let w = self.project_out.weight().to_dtype(DType::F32)?;
        let b = self.project_out.bias().map(|b| b.to_dtype(DType::F32)).transpose()?;
        let x = Linear::new(w, b).forward(&q)?.to_dtype(self.dtype)?; // [1, n, H]
        let x = self.embed.forward(&x)?;
        let h = x.dim(2)?;
        // each code -> `pool` positions, plus the learned special tokens
        let x = x.unsqueeze(2)?.broadcast_add(&self.special.unsqueeze(0)?)?; // [1, n, pool, H]
        let mut x = x.reshape((n, self.pool, h))?;
        let rope = rope_tables(self.head_dim, self.theta, self.pool, self.dtype, &self.device)?;
        for l in &self.layers {
            x = l.forward(&x, &rope, None, None)?;
        }
        let x = self.proj_out.forward(&self.norm.forward(&x)?)?; // [n, pool, 64]
        let c = x.dim(2)?;
        x.reshape((1, n * self.pool, c))
    }
}
