//! HuBERT base (transformers `HubertModel`, `feat_extract_norm = "group"`,
//! post-norm encoder), used by the Higgs codec for semantic features.
//!
//! Only what the codec needs: run on 16 kHz audio and return the average of
//! all 13 hidden states (encoder input + 12 layers).

use candle_core::{DType, Module, Result, Tensor, D};
use candle_nn::{
    conv1d_no_bias, layer_norm, linear, Conv1d, Conv1dConfig, LayerNorm, Linear, VarBuilder,
};

#[derive(Debug, Clone, serde::Deserialize)]
pub struct HubertConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub conv_dim: Vec<usize>,
    pub conv_kernel: Vec<usize>,
    pub conv_stride: Vec<usize>,
    pub num_conv_pos_embeddings: usize,
    pub num_conv_pos_embedding_groups: usize,
    pub layer_norm_eps: f64,
    #[serde(default)]
    pub feat_extract_norm: Option<String>,
    #[serde(default)]
    pub do_stable_layer_norm: Option<bool>,
}

fn gelu(x: &Tensor) -> Result<Tensor> {
    x.gelu_erf()
}

/// GroupNorm with one group per channel, on [B, C, T].
struct ChannelNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f64,
}

impl ChannelNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mean = x.mean_keepdim(D::Minus1)?;
        let xc = x.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
        let y = xc.broadcast_div(&(var + self.eps)?.sqrt()?)?;
        let c = x.dim(1)?;
        y.broadcast_mul(&self.weight.reshape((1, c, 1))?)?
            .broadcast_add(&self.bias.reshape((1, c, 1))?)
    }
}

struct FeatureExtractor {
    convs: Vec<Conv1d>,
    norm0: ChannelNorm,
}

impl FeatureExtractor {
    fn load(c: &HubertConfig, vb: VarBuilder) -> Result<Self> {
        let mut convs = Vec::new();
        let mut in_ch = 1;
        for i in 0..c.conv_dim.len() {
            let cfg = Conv1dConfig {
                stride: c.conv_stride[i],
                ..Default::default()
            };
            convs.push(conv1d_no_bias(
                in_ch,
                c.conv_dim[i],
                c.conv_kernel[i],
                cfg,
                vb.pp(format!("conv_layers.{i}.conv")),
            )?);
            in_ch = c.conv_dim[i];
        }
        let n = vb.pp("conv_layers.0.layer_norm");
        let norm0 = ChannelNorm {
            weight: n.get(c.conv_dim[0], "weight")?,
            bias: n.get(c.conv_dim[0], "bias")?,
            eps: 1e-5,
        };
        Ok(Self { convs, norm0 })
    }

    /// [B, samples] -> [B, 512, frames]
    fn forward(&self, wav: &Tensor) -> Result<Tensor> {
        let mut h = wav.unsqueeze(1)?;
        for (i, conv) in self.convs.iter().enumerate() {
            h = conv.forward(&h)?;
            if i == 0 {
                h = self.norm0.forward(&h)?;
            }
            h = gelu(&h)?;
        }
        Ok(h)
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
}

impl Attention {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, h) = x.dims3()?;
        let d = h / self.heads;
        let split = |y: Tensor| -> Result<Tensor> {
            y.reshape((b, t, self.heads, d))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = split((self.q.forward(x)? * (d as f64).powf(-0.5))?)?;
        let k = split(self.k.forward(x)?)?;
        let v = split(self.v.forward(x)?)?;
        let att = candle_nn::ops::softmax_last_dim(&q.matmul(&k.t()?)?.to_dtype(DType::F32)?)?
            .to_dtype(v.dtype())?;
        let o = att.matmul(&v)?.transpose(1, 2)?.reshape((b, t, h))?;
        self.out.forward(&o)
    }
}

struct EncoderLayer {
    attn: Attention,
    ln1: LayerNorm,
    ff_in: Linear,
    ff_out: Linear,
    ln2: LayerNorm,
}

impl EncoderLayer {
    fn load(c: &HubertConfig, vb: VarBuilder) -> Result<Self> {
        let h = c.hidden_size;
        let a = vb.pp("attention");
        Ok(Self {
            attn: Attention {
                q: linear(h, h, a.pp("q_proj"))?,
                k: linear(h, h, a.pp("k_proj"))?,
                v: linear(h, h, a.pp("v_proj"))?,
                out: linear(h, h, a.pp("out_proj"))?,
                heads: c.num_attention_heads,
            },
            ln1: layer_norm(h, c.layer_norm_eps, vb.pp("layer_norm"))?,
            ff_in: linear(
                h,
                c.intermediate_size,
                vb.pp("feed_forward.intermediate_dense"),
            )?,
            ff_out: linear(c.intermediate_size, h, vb.pp("feed_forward.output_dense"))?,
            ln2: layer_norm(h, c.layer_norm_eps, vb.pp("final_layer_norm"))?,
        })
    }

    /// Post-norm layer (do_stable_layer_norm = false).
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.ln1.forward(&(x + self.attn.forward(x)?)?)?;
        let ff = self.ff_out.forward(&gelu(&self.ff_in.forward(&h)?)?)?;
        self.ln2.forward(&(h + ff)?)
    }
}

pub struct Hubert {
    features: FeatureExtractor,
    proj_norm: LayerNorm,
    projection: Linear,
    pos_conv: Conv1d,
    enc_norm: LayerNorm,
    layers: Vec<EncoderLayer>,
}

impl Hubert {
    /// `vb` points at the `semantic_model` prefix.
    pub fn load(c: &HubertConfig, vb: VarBuilder) -> Result<Self> {
        if c.feat_extract_norm.as_deref().unwrap_or("group") != "group"
            || c.do_stable_layer_norm.unwrap_or(false)
        {
            candle_core::bail!("only the group-norm, post-norm HuBERT variant is supported");
        }
        let h = c.hidden_size;
        let last = *c.conv_dim.last().unwrap();
        // positional conv: weight-normalised (dim=2) grouped conv
        let pc = vb.pp("encoder.pos_conv_embed.conv");
        let k = c.num_conv_pos_embeddings;
        let groups = c.num_conv_pos_embedding_groups;
        let weight = if pc.contains_tensor("weight") {
            pc.get((h, h / groups, k), "weight")?
        } else {
            let pw = pc.pp("parametrizations.weight");
            let g = pw.get((1, 1, k), "original0")?;
            let v = pw.get((h, h / groups, k), "original1")?;
            let norm = v.sqr()?.sum_keepdim(0)?.sum_keepdim(1)?.sqrt()?; // [1, 1, k]
            v.broadcast_mul(&g.broadcast_div(&norm)?)?
        };
        let bias = pc.get(h, "bias")?;
        let pos_conv = Conv1d::new(
            weight,
            Some(bias),
            Conv1dConfig {
                padding: k / 2,
                groups,
                ..Default::default()
            },
        );
        let mut layers = Vec::new();
        for i in 0..c.num_hidden_layers {
            layers.push(EncoderLayer::load(c, vb.pp(format!("encoder.layers.{i}")))?);
        }
        Ok(Self {
            features: FeatureExtractor::load(c, vb.pp("feature_extractor"))?,
            proj_norm: layer_norm(
                last,
                c.layer_norm_eps,
                vb.pp("feature_projection.layer_norm"),
            )?,
            projection: linear(last, h, vb.pp("feature_projection.projection"))?,
            pos_conv,
            enc_norm: layer_norm(h, c.layer_norm_eps, vb.pp("encoder.layer_norm"))?,
            layers,
        })
    }

    /// 16 kHz audio [B, samples] -> mean of all hidden states [B, frames, hidden].
    pub fn mean_hidden_states(&self, wav: &Tensor) -> Result<Tensor> {
        let feats = self.features.forward(wav)?.transpose(1, 2)?; // [B, T, 512]
        let h = self.projection.forward(&self.proj_norm.forward(&feats)?)?; // [B, T, 768]
                                                                            // positional conv embedding; even kernel -> drop the last frame (SamePad)
        let t = h.dim(1)?;
        let pos = self.pos_conv.forward(&h.transpose(1, 2)?.contiguous()?)?;
        let pos = gelu(&pos.narrow(2, 0, t)?)?.transpose(1, 2)?;
        let mut h = self.enc_norm.forward(&(h + pos)?)?;
        let mut sum = h.clone();
        for layer in &self.layers {
            h = layer.forward(&h)?;
            sum = (sum + &h)?;
        }
        sum / (self.layers.len() + 1) as f64
    }
}
