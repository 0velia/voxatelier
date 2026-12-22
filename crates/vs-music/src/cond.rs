//! ACE-Step's condition encoder: projects the caption features, encodes the
//! lyric token embeddings and a reference-audio (timbre) latent, and packs
//! them into one sequence for the DiT's cross-attention.

use candle_core::{Module, Result, Tensor};
use candle_nn::{linear, linear_no_bias, Linear, VarBuilder};

use crate::config::AceConfig;
use crate::layers::{rope_tables, sliding_mask, EncoderLayer, RmsNorm};

struct Stack {
    embed: Linear,
    layers: Vec<EncoderLayer>,
    norm: RmsNorm,
    theta: f64,
    head_dim: usize,
    window: usize,
}

impl Stack {
    fn load(c: &AceConfig, n: usize, in_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            embed: linear(in_dim, c.hidden_size, vb.pp("embed_tokens"))?,
            layers: (0..n).map(|i| EncoderLayer::load(c, i, vb.pp(format!("layers.{i}")))).collect::<Result<Vec<_>>>()?,
            norm: RmsNorm::load(c.hidden_size, c.rms_norm_eps, vb.pp("norm"))?,
            theta: c.rope_theta,
            head_dim: c.head_dim,
            window: c.window(),
        })
    }

    /// x [1, L, in] -> [1, L, H] (bidirectional; sliding layers see ±window).
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.embed.forward(x)?;
        let l = h.dim(1)?;
        let rope = rope_tables(self.head_dim, self.theta, l, h.dtype(), h.device())?;
        let sliding = if self.layers.iter().any(|x| x.sliding) && l > self.window + 1 {
            Some(sliding_mask(l, self.window, h.device())?)
        } else {
            None
        };
        let mut h = h;
        for layer in &self.layers {
            h = layer.forward(&h, &rope, None, sliding.as_ref())?;
        }
        self.norm.forward(&h)
    }
}

pub struct ConditionEncoder {
    text_projector: Linear,
    lyric: Stack,
    timbre: Stack,
}

impl ConditionEncoder {
    pub fn load(c: &AceConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            text_projector: linear_no_bias(c.text_hidden_dim, c.hidden_size, vb.pp("text_projector"))?,
            lyric: Stack::load(c, c.num_lyric_encoder_hidden_layers, c.text_hidden_dim, vb.pp("lyric_encoder"))?,
            timbre: Stack::load(c, c.num_timbre_encoder_hidden_layers, c.timbre_hidden_dim, vb.pp("timbre_encoder"))?,
        })
    }

    /// text [1, Lt, 1024] (text encoder output), lyric [1, Ll, 1024] (token
    /// embeddings), refer [1, Lr, 64] (reference latents) -> [1, Ll + 1 + Lt, H].
    /// With a single unpadded item, packing is plain concatenation.
    pub fn forward(&self, text: &Tensor, lyric: &Tensor, refer: &Tensor) -> Result<Tensor> {
        let t = self.text_projector.forward(text)?;
        let l = self.lyric.forward(lyric)?;
        let r = self.timbre.forward(refer)?.narrow(1, 0, 1)?;
        Tensor::cat(&[&l, &r, &t], 1)
    }
}
