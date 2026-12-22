//! Oobleck VAE decoder (diffusers AutoencoderOobleck) used by ACE-Step:
//! 64-dim latents at 25 Hz -> 48 kHz stereo.

use candle_core::{DType, Result, Tensor, D};
use candle_nn::VarBuilder;

use crate::config::VaeConfig;

fn wn_weight(vb: &VarBuilder) -> Result<Tensor> {
    if vb.contains_tensor("weight_g") {
        let g = vb.get_unchecked_dtype("weight_g", DType::F32)?;
        let v = vb.get_unchecked_dtype("weight_v", DType::F32)?;
        let n = v.sqr()?.sum_keepdim(D::Minus1)?.sum_keepdim(1)?.sqrt()?;
        v.broadcast_mul(&g.broadcast_div(&n)?)
    } else if vb.contains_tensor("parametrizations.weight.original0") {
        let g = vb.get_unchecked_dtype("parametrizations.weight.original0", DType::F32)?;
        let v = vb.get_unchecked_dtype("parametrizations.weight.original1", DType::F32)?;
        let n = v.sqr()?.sum_keepdim(D::Minus1)?.sum_keepdim(1)?.sqrt()?;
        v.broadcast_mul(&g.broadcast_div(&n)?)
    } else {
        vb.get_unchecked_dtype("weight", DType::F32)
    }
}

struct Conv {
    w: Tensor,
    b: Option<Tensor>,
    pad: usize,
    dil: usize,
}

impl Conv {
    fn load(vb: VarBuilder, pad: usize, dil: usize) -> Result<Self> {
        let b = if vb.contains_tensor("bias") { Some(vb.get_unchecked_dtype("bias", DType::F32)?) } else { None };
        Ok(Self { w: wn_weight(&vb)?, b, pad, dil })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv1d(&self.w, self.pad, 1, self.dil, 1)?;
        match &self.b {
            Some(b) => y.broadcast_add(&b.reshape((1, (), 1))?),
            None => Ok(y),
        }
    }
}

struct ConvT {
    w: Tensor,
    b: Tensor,
    stride: usize,
}

impl ConvT {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let pad = self.stride.div_ceil(2);
        let y = vs_device::conv_transpose1d(x, &self.w, pad, 0, self.stride)?;
        y.broadcast_add(&self.b.reshape((1, (), 1))?)
    }
}

/// Snake with log-scale parameters: x + 1/(exp(beta)+1e-9) * sin(exp(alpha) x)^2
struct Snake {
    a: Tensor,
    inv_b: Tensor,
}

impl Snake {
    fn load(vb: VarBuilder) -> Result<Self> {
        let a = vb.get_unchecked_dtype("alpha", DType::F32)?.flatten_all()?.exp()?;
        let b = vb.get_unchecked_dtype("beta", DType::F32)?.flatten_all()?.exp()?;
        Ok(Self { a: a.reshape((1, (), 1))?, inv_b: (b + 1e-9)?.recip()?.reshape((1, (), 1))? })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x + x.broadcast_mul(&self.a)?.sin()?.sqr()?.broadcast_mul(&self.inv_b)?
    }
}

struct ResUnit {
    s1: Snake,
    c1: Conv,
    s2: Snake,
    c2: Conv,
}

impl ResUnit {
    fn load(vb: VarBuilder, dil: usize) -> Result<Self> {
        Ok(Self {
            s1: Snake::load(vb.pp("snake1"))?,
            c1: Conv::load(vb.pp("conv1"), 3 * dil, dil)?,
            s2: Snake::load(vb.pp("snake2"))?,
            c2: Conv::load(vb.pp("conv2"), 0, 1)?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.c2.forward(&self.s2.forward(&self.c1.forward(&self.s1.forward(x)?)?)?)?;
        x + y
    }
}

struct Block {
    snake: Snake,
    up: ConvT,
    res: [ResUnit; 3],
}

pub struct Decoder {
    conv1: Conv,
    blocks: Vec<Block>,
    snake: Snake,
    conv2: Conv,
    pub hop: usize,
    pub sample_rate: u32,
    pub channels: usize,
}

impl Decoder {
    pub fn load(c: &VaeConfig, vb: VarBuilder) -> Result<Self> {
        let vb = vb.pp("decoder");
        let mut blocks = Vec::new();
        let ratios: Vec<usize> = c.downsampling_ratios.iter().rev().copied().collect();
        for (i, &s) in ratios.iter().enumerate() {
            let b = vb.pp(format!("block.{i}"));
            let tb = b.pp("conv_t1");
            let b_ = tb.get_unchecked_dtype("bias", DType::F32)?;
            blocks.push(Block {
                snake: Snake::load(b.pp("snake1"))?,
                up: ConvT { w: wn_weight(&tb)?, b: b_, stride: s },
                res: [ResUnit::load(b.pp("res_unit1"), 1)?, ResUnit::load(b.pp("res_unit2"), 3)?, ResUnit::load(b.pp("res_unit3"), 9)?],
            });
        }
        Ok(Self {
            conv1: Conv::load(vb.pp("conv1"), 3, 1)?,
            blocks,
            snake: Snake::load(vb.pp("snake1"))?,
            conv2: Conv::load(vb.pp("conv2"), 3, 1)?,
            hop: c.downsampling_ratios.iter().product(),
            sample_rate: c.sampling_rate,
            channels: c.audio_channels,
        })
    }

    /// z [1, 64, T] -> audio [1, channels, T * hop]
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let mut h = self.conv1.forward(&z.to_dtype(DType::F32)?)?;
        for b in &self.blocks {
            h = b.up.forward(&b.snake.forward(&h)?)?;
            for r in &b.res {
                h = r.forward(&h)?;
            }
        }
        self.conv2.forward(&self.snake.forward(&h)?)
    }

    /// Decode in overlapping pieces of `chunk` latent frames (the convs see a
    /// few frames on each side), so memory stays small for long songs.
    pub fn decode_chunked(&self, z: &Tensor, chunk: usize, margin: usize) -> Result<Tensor> {
        let t = z.dim(2)?;
        if t <= chunk + 2 * margin {
            return self.decode(z);
        }
        let mut parts = Vec::new();
        let mut a = 0;
        while a < t {
            let _pool = vs_device::Pool::new();
            let b = (a + chunk).min(t);
            let (wa, wb) = (a.saturating_sub(margin), (b + margin).min(t));
            let y = self.decode(&z.narrow(2, wa, wb - wa)?)?;
            parts.push(y.narrow(2, (a - wa) * self.hop, (b - a) * self.hop)?);
            a = b;
        }
        Tensor::cat(&parts, 2)
    }
}
