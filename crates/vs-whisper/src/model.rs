//! The Whisper encoder and decoder. Tensor names are those of the
//! transformers checkpoints on Hugging Face.

use candle_core::{IndexOp, Module, Result, Tensor};
use candle_nn::{conv1d, layer_norm, linear, linear_no_bias, Conv1d, Conv1dConfig, LayerNorm, Linear, VarBuilder};
use serde::Deserialize;

/// `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_layers: usize,
    pub decoder_attention_heads: usize,
    pub decoder_ffn_dim: usize,
    pub num_mel_bins: usize,
    pub vocab_size: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
}

type Cache = Option<(Tensor, Tensor)>;

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
}

impl Attention {
    fn load(d: usize, heads: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            q: linear(d, d, vb.pp("q_proj"))?,
            k: linear_no_bias(d, d, vb.pp("k_proj"))?,
            v: linear(d, d, vb.pp("v_proj"))?,
            out: linear(d, d, vb.pp("out_proj"))?,
            heads,
        })
    }

    fn split(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        x.reshape((b, t, self.heads, d / self.heads))?.transpose(1, 2)?.contiguous()
    }

    fn keys(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        Ok((self.split(&self.k.forward(x)?)?, self.split(&self.v.forward(x)?)?))
    }

    fn attend(&self, x: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let q = self.split(&self.q.forward(x)?)?;
        let scale = ((d / self.heads) as f64).powf(-0.5);
        let mut a = (q.matmul(&k.t()?.contiguous()?)? * scale)?;
        if let Some(m) = mask {
            a = a.broadcast_add(m)?;
        }
        let y = candle_nn::ops::softmax_last_dim(&a)?.matmul(v)?;
        self.out.forward(&y.transpose(1, 2)?.contiguous()?.reshape((b, t, d))?)
    }
}

struct Layer {
    attn: Attention,
    attn_norm: LayerNorm,
    /// Decoder only: looks at the encoder's output.
    cross: Option<(Attention, LayerNorm)>,
    fc1: Linear,
    fc2: Linear,
    norm: LayerNorm,
}

impl Layer {
    fn load(d: usize, heads: usize, ffn: usize, decoder: bool, vb: VarBuilder) -> Result<Self> {
        let cross = decoder
            .then(|| Ok::<_, candle_core::Error>((Attention::load(d, heads, vb.pp("encoder_attn"))?, layer_norm(d, 1e-5, vb.pp("encoder_attn_layer_norm"))?)))
            .transpose()?;
        Ok(Self {
            attn: Attention::load(d, heads, vb.pp("self_attn"))?,
            attn_norm: layer_norm(d, 1e-5, vb.pp("self_attn_layer_norm"))?,
            cross,
            fc1: linear(d, ffn, vb.pp("fc1"))?,
            fc2: linear(ffn, d, vb.pp("fc2"))?,
            norm: layer_norm(d, 1e-5, vb.pp("final_layer_norm"))?,
        })
    }

    fn feed_forward(&self, x: &Tensor) -> Result<Tensor> {
        x + self.fc2.forward(&self.fc1.forward(&self.norm.forward(x)?)?.gelu_erf()?)?
    }
}

pub struct Whisper {
    pub cfg: Config,
    conv1: Conv1d,
    conv2: Conv1d,
    enc_pos: Tensor,
    enc: Vec<Layer>,
    enc_norm: LayerNorm,
    embed: Tensor,
    dec_pos: Tensor,
    dec: Vec<Layer>,
    dec_norm: LayerNorm,
}

/// What the decoder keeps between steps.
pub struct State {
    cross: Vec<(Tensor, Tensor)>,
    own: Vec<Cache>,
    pub len: usize,
}

impl Whisper {
    pub fn load(cfg: Config, vb: VarBuilder) -> Result<Self> {
        let (d, e, c) = (cfg.d_model, vb.pp("model.encoder"), vb.pp("model.decoder"));
        let conv = |stride| Conv1dConfig { padding: 1, stride, ..Default::default() };
        let layers = |vb: &VarBuilder, n, heads, ffn, decoder| (0..n).map(|i| Layer::load(d, heads, ffn, decoder, vb.pp(format!("layers.{i}")))).collect::<Result<Vec<_>>>();
        Ok(Self {
            conv1: conv1d(cfg.num_mel_bins, d, 3, conv(1), e.pp("conv1"))?,
            conv2: conv1d(d, d, 3, conv(2), e.pp("conv2"))?,
            enc_pos: e.get((cfg.max_source_positions, d), "embed_positions.weight")?,
            enc: layers(&e, cfg.encoder_layers, cfg.encoder_attention_heads, cfg.encoder_ffn_dim, false)?,
            enc_norm: layer_norm(d, 1e-5, e.pp("layer_norm"))?,
            embed: c.get((cfg.vocab_size, d), "embed_tokens.weight")?,
            dec_pos: c.get((cfg.max_target_positions, d), "embed_positions.weight")?,
            dec: layers(&c, cfg.decoder_layers, cfg.decoder_attention_heads, cfg.decoder_ffn_dim, true)?,
            dec_norm: layer_norm(d, 1e-5, c.pp("layer_norm"))?,
            cfg,
        })
    }

    /// `mel` is [1, mel bands, frames], with two frames for each encoder position.
    pub fn encode(&self, mel: &Tensor) -> Result<Tensor> {
        let x = self.conv2.forward(&self.conv1.forward(mel)?.gelu_erf()?)?.gelu_erf()?;
        let mut x = x.transpose(1, 2)?.contiguous()?.broadcast_add(&self.enc_pos)?;
        for l in &self.enc {
            let n = l.attn_norm.forward(&x)?;
            let (k, v) = l.attn.keys(&n)?;
            x = (x + l.attn.attend(&n, &k, &v, None)?)?;
            x = l.feed_forward(&x)?;
        }
        self.enc_norm.forward(&x)
    }

    /// Start writing about what `encode` returned.
    pub fn start(&self, heard: &Tensor) -> Result<State> {
        let cross = self.dec.iter().map(|l| l.cross.as_ref().expect("a decoder layer").0.keys(heard)).collect::<Result<_>>()?;
        Ok(State { cross, own: self.dec.iter().map(|_| None).collect(), len: 0 })
    }

    /// Add tokens and return the scores after each of them, [tokens, vocabulary].
    pub fn decode(&self, tokens: &[u32], s: &mut State) -> Result<Tensor> {
        let (dev, n) = (self.embed.device(), tokens.len());
        let ids = Tensor::new(tokens, dev)?;
        let mut x = (self.embed.index_select(&ids, 0)? + self.dec_pos.narrow(0, s.len, n)?)?.unsqueeze(0)?;
        let mask = if n > 1 {
            let (done, all) = (s.len, s.len + n);
            let m: Vec<f32> = (0..n).flat_map(|i| (0..all).map(move |j| if j > done + i { f32::NEG_INFINITY } else { 0.0 })).collect();
            Some(Tensor::from_vec(m, (n, all), dev)?)
        } else {
            None
        };
        for ((l, own), cross) in self.dec.iter().zip(&mut s.own).zip(&s.cross) {
            let y = l.attn_norm.forward(&x)?;
            let (mut k, mut v) = l.attn.keys(&y)?;
            if let Some((pk, pv)) = own.take() {
                (k, v) = (Tensor::cat(&[&pk, &k], 2)?.contiguous()?, Tensor::cat(&[&pv, &v], 2)?.contiguous()?);
            }
            x = (x + l.attn.attend(&y, &k, &v, mask.as_ref())?)?;
            *own = Some((k, v));
            let (attn, norm) = l.cross.as_ref().expect("a decoder layer");
            x = (&x + attn.attend(&norm.forward(&x)?, &cross.0, &cross.1, None)?)?;
            x = l.feed_forward(&x)?;
        }
        s.len += n;
        self.dec_norm.forward(&x)?.i(0)?.contiguous()?.matmul(&self.embed.t()?.contiguous()?)
    }
}
