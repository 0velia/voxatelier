//! Write vae_128d_48k.safetensors next to MOSS-SoundEffect's vae_128d_48k.pth,
//! with candle's weights-only pickle reader, and check the copy.
//!
//!     cargo run --release -p vs-sfx --example convert_vae -- MODEL_DIR/vae/vae_128d_48k.pth

use std::collections::HashMap;
use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let src = PathBuf::from(std::env::args().nth(1).ok_or("usage: convert_vae FILE.pth")?);
    let dst = src.with_extension("safetensors");
    if dst.exists() {
        return Err(format!("{} exists already", dst.display()).into());
    }
    let list = match candle_core::pickle::read_all_with_key(&src, Some("state_dict")) {
        Ok(v) if !v.is_empty() => v,
        _ => candle_core::pickle::read_all(&src)?,
    };
    let n = list.len();
    let map: HashMap<String, Tensor> =
        list.into_iter().map(|(k, t)| Ok((k, t.to_dtype(DType::F32)?.contiguous()?))).collect::<candle_core::Result<_>>()?;
    let tmp = dst.with_extension("tmp");
    candle_core::safetensors::save(&map, &tmp)?;
    let back = candle_core::safetensors::load(&tmp, &Device::Cpu)?;
    let mut values = 0;
    for (k, t) in &map {
        let b = back.get(k).ok_or_else(|| format!("{k} is missing in the copy"))?;
        let (x, y) = (t.flatten_all()?.to_vec1::<f32>()?, b.flatten_all()?.to_vec1::<f32>()?);
        if t.dims() != b.dims() || x.iter().zip(&y).any(|(a, b)| a.to_bits() != b.to_bits()) || x.iter().any(|v| !v.is_finite()) {
            return Err(format!("{k} differs or is not finite").into());
        }
        values += x.len();
    }
    if map.len() != n || back.len() != n {
        return Err("tensor count differs".into());
    }
    std::fs::rename(&tmp, &dst)?;
    let vae = vs_sfx::vae::VaeDecoder::load(&vs_sfx::vae::Weights::load(&dst, &Device::Cpu)?)?;
    println!("{n} tensors, {values} values, all identical; the decoder loads: {} channels, hop {}", vae.latent_dim, vae.hop);
    println!("wrote {}", dst.display());
    Ok(())
}
