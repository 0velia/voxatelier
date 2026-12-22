//! Higgs Audio v2 codec, decoder side: audio codes -> 24 kHz waveform.
//!
//! Port of `HiggsAudioV2TokenizerModel.decode` (transformers) and the DAC
//! decoder it uses, with the two Higgs changes: ConvTranspose1d
//! `output_padding = stride % 2` and no final tanh.
//!
//! codes [K, T] -> sum_k project_out_k(embed_k[code]) [T, 1024]
//!              -> fc2 [T, 256] -> DAC decoder -> [T * 960] samples

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{
    conv1d, conv_transpose1d, linear, Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig,
    Linear, VarBuilder,
};

/// Codec settings read from `audio_tokenizer/config.json`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct CodecConfig {
    pub sample_rate: u32,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub acoustic_model_config: AcousticConfig,
    pub semantic_model_config: SemanticSize,
    pub target_bandwidths: Vec<f64>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct AcousticConfig {
    pub hidden_size: usize,
    pub decoder_hidden_size: usize,
    pub upsampling_ratios: Vec<usize>,
    pub downsampling_ratios: Vec<usize>,
    pub encoder_hidden_size: usize,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct SemanticSize {
    pub hidden_size: usize,
}

impl CodecConfig {
    pub fn from_file(path: &std::path::Path) -> std::result::Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }
    pub fn hop_length(&self) -> usize {
        self.acoustic_model_config
            .downsampling_ratios
            .iter()
            .product()
    }
    pub fn frame_rate(&self) -> f64 {
        (self.sample_rate as f64 / self.hop_length() as f64).ceil()
    }
    /// RVQ input width: acoustic + semantic features.
    pub fn hidden_size(&self) -> usize {
        self.acoustic_model_config.hidden_size + self.semantic_model_config.hidden_size
    }
    pub fn num_quantizers(&self) -> usize {
        let bits = (self.codebook_size as f64).log2().ceil();
        let bw = *self.target_bandwidths.last().unwrap_or(&2.0);
        ((1000.0 * bw) / (self.frame_rate() * bits)).floor() as usize
    }
}

/// DAC Snake activation: x + 1/(alpha + 1e-9) * sin(alpha * x)^2
struct Snake {
    alpha: Tensor, // [1, C, 1]
}

impl Snake {
    fn load(channels: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            alpha: vb.get((1, channels, 1), "alpha")?,
        })
    }
}

impl Module for Snake {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.broadcast_mul(&self.alpha)?.sin()?.sqr()?;
        let inv_alpha = (&self.alpha + 1e-9)?.recip()?;
        x + s.broadcast_mul(&inv_alpha)?
    }
}

struct ResidualUnit {
    snake1: Snake,
    conv1: Conv1d,
    snake2: Snake,
    conv2: Conv1d,
}

impl ResidualUnit {
    fn load(dim: usize, dilation: usize, vb: VarBuilder) -> Result<Self> {
        let c1 = Conv1dConfig {
            padding: 3 * dilation,
            dilation,
            ..Default::default()
        };
        Ok(Self {
            snake1: Snake::load(dim, vb.pp("snake1"))?,
            conv1: conv1d(dim, dim, 7, c1, vb.pp("conv1"))?,
            snake2: Snake::load(dim, vb.pp("snake2"))?,
            conv2: conv1d(dim, dim, 1, Default::default(), vb.pp("conv2"))?,
        })
    }
}

impl Module for ResidualUnit {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.conv1.forward(&self.snake1.forward(x)?)?;
        let y = self.conv2.forward(&self.snake2.forward(&y)?)?;
        // "same" padding keeps the length, so no cropping is needed
        x + y
    }
}

struct DecoderBlock {
    snake1: Snake,
    conv_t1: ConvTranspose1d,
    res: [ResidualUnit; 3],
}

impl DecoderBlock {
    fn load(in_dim: usize, out_dim: usize, stride: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = ConvTranspose1dConfig {
            padding: stride.div_ceil(2),
            output_padding: stride % 2, // Higgs change
            stride,
            dilation: 1,
            groups: 1,
        };
        Ok(Self {
            snake1: Snake::load(in_dim, vb.pp("snake1"))?,
            conv_t1: conv_transpose1d(in_dim, out_dim, 2 * stride, cfg, vb.pp("conv_t1"))?,
            res: [
                ResidualUnit::load(out_dim, 1, vb.pp("res_unit1"))?,
                ResidualUnit::load(out_dim, 3, vb.pp("res_unit2"))?,
                ResidualUnit::load(out_dim, 9, vb.pp("res_unit3"))?,
            ],
        })
    }
}

impl Module for DecoderBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = vs_device::conv_transpose1d_layer(&self.conv_t1, &self.snake1.forward(x)?)?;
        for r in &self.res {
            h = r.forward(&h)?;
        }
        Ok(h)
    }
}

struct DacDecoder {
    conv1: Conv1d,
    blocks: Vec<DecoderBlock>,
    snake1: Snake,
    conv2: Conv1d,
}

impl DacDecoder {
    fn load(c: &AcousticConfig, vb: VarBuilder) -> Result<Self> {
        let pad3 = Conv1dConfig {
            padding: 3,
            ..Default::default()
        };
        let ch = c.decoder_hidden_size;
        let mut blocks = Vec::new();
        for (i, &s) in c.upsampling_ratios.iter().enumerate() {
            blocks.push(DecoderBlock::load(
                ch >> i,
                ch >> (i + 1),
                s,
                vb.pp(format!("block.{i}")),
            )?);
        }
        let out_dim = ch >> c.upsampling_ratios.len();
        Ok(Self {
            conv1: conv1d(c.hidden_size, ch, 7, pad3, vb.pp("conv1"))?,
            blocks,
            snake1: Snake::load(out_dim, vb.pp("snake1"))?,
            conv2: conv1d(out_dim, 1, 7, pad3, vb.pp("conv2"))?,
        })
    }
}

impl Module for DacDecoder {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.conv1.forward(x)?;
        for b in &self.blocks {
            h = b.forward(&h)?;
        }
        self.conv2.forward(&self.snake1.forward(&h)?) // no tanh (Higgs)
    }
}

/// One RVQ codebook, decode side.
struct Codebook {
    embed: Tensor, // [codebook_size, codebook_dim]
    project_out: Linear,
}

/// The codec decoder.
pub struct CodecDecoder {
    pub config: CodecConfig,
    codebooks: Vec<Codebook>,
    fc2: Linear,
    decoder: DacDecoder,
    device: Device,
    dtype: DType,
}

impl CodecDecoder {
    /// `vb` points at the root of `audio_tokenizer/model.safetensors`.
    pub fn load(config: CodecConfig, vb: VarBuilder) -> Result<Self> {
        let hidden = config.hidden_size();
        let mut codebooks = Vec::new();
        for k in 0..config.num_quantizers() {
            let q = vb.pp(format!("quantizer.quantizers.{k}"));
            codebooks.push(Codebook {
                embed: q
                    .pp("codebook")
                    .get((config.codebook_size, config.codebook_dim), "embed")?,
                project_out: linear(config.codebook_dim, hidden, q.pp("project_out"))?,
            });
        }
        let fc2 = linear(
            hidden,
            config.acoustic_model_config.hidden_size,
            vb.pp("fc2"),
        )?;
        let decoder = DacDecoder::load(&config.acoustic_model_config, vb.pp("acoustic_decoder"))?;
        Ok(Self {
            config,
            codebooks,
            fc2,
            decoder,
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    pub fn num_codebooks(&self) -> usize {
        self.codebooks.len()
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    /// Codes -> latent fed to the DAC decoder, [1, 256, T]. Exposed for checks.
    pub fn latent(&self, codes: &[Vec<u32>]) -> Result<Tensor> {
        if codes.len() != self.codebooks.len() {
            candle_core::bail!(
                "expected {} code rows, got {}",
                self.codebooks.len(),
                codes.len()
            );
        }
        let mut sum: Option<Tensor> = None;
        for (cb, row) in self.codebooks.iter().zip(codes) {
            let idx = Tensor::new(row.as_slice(), &self.device)?;
            let q = cb.project_out.forward(&cb.embed.index_select(&idx, 0)?)?; // [T, hidden]
            sum = Some(match sum {
                None => q,
                Some(s) => (s + q)?,
            });
        }
        let quantized = sum.ok_or_else(|| candle_core::Error::Msg("no codes".into()))?;
        self.fc2
            .forward(&quantized)?
            .t()?
            .unsqueeze(0)?
            .contiguous()
    }

    /// Decode `K` rows of codes to mono samples at `sample_rate()`.
    pub fn decode(&self, codes: &[Vec<u32>]) -> Result<Vec<f32>> {
        let latent = self.latent(codes)?.to_dtype(self.dtype)?;
        let audio = self.decoder.forward(&latent)?; // [1, 1, T*960]
        audio
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec1()
    }
}

// ---------------------------------------------------------------------------
// Encoder side: 24 kHz waveform -> audio codes (used for voice cloning)
// ---------------------------------------------------------------------------

use crate::hubert::{Hubert, HubertConfig};

struct EncoderBlock {
    res: [ResidualUnit; 3],
    snake1: Snake,
    conv1: Conv1d,
}

impl EncoderBlock {
    fn load(dim: usize, stride: usize, vb: VarBuilder) -> Result<Self> {
        let half = dim / 2;
        let cfg = Conv1dConfig {
            stride,
            padding: stride.div_ceil(2),
            ..Default::default()
        };
        Ok(Self {
            res: [
                ResidualUnit::load(half, 1, vb.pp("res_unit1"))?,
                ResidualUnit::load(half, 3, vb.pp("res_unit2"))?,
                ResidualUnit::load(half, 9, vb.pp("res_unit3"))?,
            ],
            snake1: Snake::load(half, vb.pp("snake1"))?,
            conv1: conv1d(half, dim, 2 * stride, cfg, vb.pp("conv1"))?,
        })
    }
}

impl Module for EncoderBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for r in &self.res {
            h = r.forward(&h)?;
        }
        self.conv1.forward(&self.snake1.forward(&h)?)
    }
}

/// DAC encoder: [1, 1, samples] -> [1, 256, frames].
struct DacEncoder {
    conv1: Conv1d,
    blocks: Vec<EncoderBlock>,
    snake1: Snake,
    conv2: Conv1d,
    strides: Vec<usize>,
}

impl DacEncoder {
    fn load(c: &AcousticConfig, vb: VarBuilder) -> Result<Self> {
        let base = c.encoder_hidden_size;
        let mut blocks = Vec::new();
        for (i, &s) in c.downsampling_ratios.iter().enumerate() {
            blocks.push(EncoderBlock::load(
                base << (i + 1),
                s,
                vb.pp(format!("block.{i}")),
            )?);
        }
        let d_model = base << c.downsampling_ratios.len();
        Ok(Self {
            conv1: conv1d(
                1,
                base,
                7,
                Conv1dConfig {
                    padding: 3,
                    ..Default::default()
                },
                vb.pp("conv1"),
            )?,
            blocks,
            snake1: Snake::load(d_model, vb.pp("snake1"))?,
            conv2: conv1d(
                d_model,
                c.hidden_size,
                3,
                Conv1dConfig {
                    padding: 1,
                    ..Default::default()
                },
                vb.pp("conv2"),
            )?,
            strides: c.downsampling_ratios.clone(),
        })
    }

    /// Number of frames the encoder produces for `samples` input samples.
    fn output_len(&self, samples: usize) -> usize {
        let mut l = samples as i64;
        for &s in &self.strides {
            let (k, p) = (2 * s as i64, (s as i64 + 1) / 2);
            l = (l + 2 * p - k).div_euclid(s as i64) + 1;
        }
        l.max(0) as usize
    }
}

impl Module for DacEncoder {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.conv1.forward(x)?;
        for b in &self.blocks {
            h = b.forward(&h)?;
        }
        self.conv2.forward(&self.snake1.forward(&h)?)
    }
}

/// Higgs residual unit for the semantic encoder: ELU, dilated conv, ELU, 1x1 conv.
struct SemUnit {
    conv1: Conv1d,
    conv2: Conv1d,
}

impl Module for SemUnit {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.conv1.forward(&x.elu(1.0)?)?;
        let y = self.conv2.forward(&y.elu(1.0)?)?;
        x + y
    }
}

struct SemanticEncoder {
    conv: Conv1d,
    blocks: Vec<(Vec<SemUnit>, Conv1d)>,
}

impl SemanticEncoder {
    fn load(hidden: usize, n_blocks: usize, dilations: &[usize], vb: VarBuilder) -> Result<Self> {
        let p1 = Conv1dConfig {
            padding: 1,
            ..Default::default()
        };
        let conv = candle_nn::conv1d_no_bias(hidden, hidden, 3, p1, vb.pp("conv"))?;
        let mut blocks = Vec::new();
        for i in 0..n_blocks {
            let b = vb.pp(format!("conv_blocks.{i}"));
            let mut units = Vec::new();
            for (j, &d) in dilations.iter().enumerate() {
                let u = b.pp(format!("res_units.{j}"));
                let c1 = Conv1dConfig {
                    padding: d,
                    dilation: d,
                    ..Default::default()
                };
                units.push(SemUnit {
                    conv1: candle_nn::conv1d_no_bias(hidden, hidden, 3, c1, u.pp("conv1"))?,
                    conv2: candle_nn::conv1d_no_bias(
                        hidden,
                        hidden,
                        1,
                        Default::default(),
                        u.pp("conv2"),
                    )?,
                });
            }
            blocks.push((units, conv1d(hidden, hidden, 3, p1, b.pp("conv"))?));
        }
        Ok(Self { conv, blocks })
    }
}

impl Module for SemanticEncoder {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.conv.forward(x)?;
        for (units, conv) in &self.blocks {
            for u in units {
                h = u.forward(&h)?;
            }
            h = conv.forward(&h)?;
        }
        Ok(h)
    }
}

/// Extra settings the encoder needs from `audio_tokenizer/config.json`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct EncoderConfig {
    pub sample_rate: u32,
    pub semantic_sample_rate: u32,
    pub downsample_factor: usize,
    pub strides: Vec<usize>,
    pub block_dilations: Vec<usize>,
    pub semantic_model_config: HubertConfig,
}

/// The codec encoder (voice cloning).
pub struct CodecEncoder {
    cfg: EncoderConfig,
    hop: usize,
    acoustic: DacEncoder,
    semantic_enc: SemanticEncoder,
    hubert: Hubert,
    fc: Linear,
    project_in: Vec<Linear>,
    embeds: Vec<Tensor>,   // [size, dim]
    embed_sq: Vec<Tensor>, // [1, size]
    project_out: Vec<Linear>,
    device: Device,
    dtype: DType,
}

impl CodecEncoder {
    pub fn load(codec: &CodecConfig, enc: EncoderConfig, vb: VarBuilder) -> Result<Self> {
        let hidden = codec.hidden_size();
        let sem_hidden = enc.semantic_model_config.hidden_size;
        let mut project_in = Vec::new();
        let mut embeds = Vec::new();
        let mut embed_sq = Vec::new();
        let mut project_out = Vec::new();
        for k in 0..codec.num_quantizers() {
            let q = vb.pp(format!("quantizer.quantizers.{k}"));
            project_in.push(linear(hidden, codec.codebook_dim, q.pp("project_in"))?);
            let e = q
                .pp("codebook")
                .get((codec.codebook_size, codec.codebook_dim), "embed")?;
            embed_sq.push(e.to_dtype(DType::F32)?.sqr()?.sum_keepdim(1)?.t()?);
            embeds.push(e);
            project_out.push(linear(codec.codebook_dim, hidden, q.pp("project_out"))?);
        }
        Ok(Self {
            hop: codec.hop_length(),
            acoustic: DacEncoder::load(&codec.acoustic_model_config, vb.pp("acoustic_encoder"))?,
            semantic_enc: SemanticEncoder::load(
                sem_hidden,
                enc.strides.len(),
                &enc.block_dilations,
                vb.pp("encoder_semantic"),
            )?,
            hubert: Hubert::load(&enc.semantic_model_config, vb.pp("semantic_model"))?,
            fc: linear(hidden, hidden, vb.pp("fc"))?,
            project_in,
            embeds,
            embed_sq,
            project_out,
            device: vb.device().clone(),
            dtype: vb.dtype(),
            cfg: enc,
        })
    }

    pub fn hop_length(&self) -> usize {
        self.hop
    }

    /// Semantic branch input: 16 kHz audio, padded 160 samples each side.
    pub fn semantic_input(&self, wav24: &[f32]) -> Vec<f32> {
        let mut x = vec![0f32; 160];
        x.extend(vs_audio::resample(
            wav24,
            self.cfg.sample_rate,
            self.cfg.semantic_sample_rate,
        ));
        x.extend(std::iter::repeat(0f32).take(160));
        x
    }

    /// Semantic features after HuBERT averaging and downsampling, [1, frames, 768].
    pub fn semantic_features(&self, wav24: &[f32]) -> Result<Tensor> {
        let x = self.semantic_input(wav24);
        let n = x.len();
        let x = Tensor::from_vec(x, (1, n), &self.device)?.to_dtype(self.dtype)?;
        let feats = self.hubert.mean_hidden_states(&x)?;
        let rate_ratio = self.cfg.sample_rate as f64 / self.cfg.semantic_sample_rate as f64;
        let step = (self.hop as f64 / rate_ratio / self.cfg.downsample_factor as f64) as usize;
        if step > 1 {
            let t = feats.dim(1)?;
            let idx: Vec<u32> = (0..t).step_by(step).map(|i| i as u32).collect();
            let n = idx.len();
            feats.index_select(&Tensor::from_vec(idx, n, &self.device)?, 1)
        } else {
            Ok(feats)
        }
    }

    /// Encoder embeddings before quantisation, [T, 1024].
    pub fn embeddings(&self, wav24: &[f32]) -> Result<Tensor> {
        let sem = self
            .semantic_features(wav24)?
            .transpose(1, 2)?
            .contiguous()?;
        let e_sem = self.semantic_enc.forward(&sem)?; // [1, 768, T]
        let t_sem = e_sem.dim(2)?;
        let mut x = wav24.to_vec();
        if self.acoustic.output_len(x.len()) != t_sem {
            let pad = self.hop / 2;
            let mut p = vec![0f32; pad];
            p.extend(x);
            p.extend(std::iter::repeat(0f32).take(pad));
            x = p;
        }
        let n = x.len();
        let x = Tensor::from_vec(x, (1, 1, n), &self.device)?.to_dtype(self.dtype)?;
        let e_ac = self.acoustic.forward(&x)?; // [1, 256, T]
        let cat = Tensor::cat(&[&e_ac, &e_sem], 1)?.squeeze(0)?.t()?; // [T, 1024]
        self.fc.forward(&cat)
    }

    /// 24 kHz mono audio -> `K` rows of codes.
    pub fn encode(&self, wav24: &[f32]) -> Result<Vec<Vec<u32>>> {
        let mut residual = self.embeddings(wav24)?;
        let mut rows = Vec::with_capacity(self.embeds.len());
        for k in 0..self.embeds.len() {
            let x = self.project_in[k]
                .forward(&residual)?
                .to_dtype(DType::F32)?; // [T, dim]
            let e = self.embeds[k].to_dtype(DType::F32)?;
            // -(|x|^2 - 2 x.e + |e|^2), argmax, as in the reference
            let xx = x.sqr()?.sum_keepdim(1)?;
            let dist = (x.matmul(&e.t()?)? * 2.0)?
                .broadcast_sub(&xx)?
                .broadcast_sub(&self.embed_sq[k])?;
            let idx = dist.argmax(candle_core::D::Minus1)?;
            let quantized = self.project_out[k].forward(&self.embeds[k].index_select(&idx, 0)?)?;
            residual = (residual - quantized)?;
            rows.push(idx.to_vec1::<u32>()?);
        }
        Ok(rows)
    }
}
