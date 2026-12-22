//! Decode the silence latent with the real VAE (CPU): `vae_silence VAE_DIR SILENCE_PT`
use candle_core::{DType, Device};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    let c: vs_music::VaeConfig = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[dir.join("diffusion_pytorch_model.safetensors")], DType::F32, &Device::Cpu)? };
    let vae = vs_music::vae::Decoder::load(&c, vb)?;
    let s = vs_music::load_silence_latent(std::path::Path::new(&a[2]), 64)?.narrow(0, 0, 100)?;
    let z = s.t()?.unsqueeze(0)?.contiguous()?;
    let t0 = std::time::Instant::now();
    let y = vae.decode(&z)?;
    let v: Vec<f32> = y.flatten_all()?.to_vec1()?;
    let rms = (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
    println!("out {:?} in {:.1}s, rms {rms:.5}, peak {:.4}", y.dims(), t0.elapsed().as_secs_f32(), v.iter().fold(0f32, |m, x| m.max(x.abs())));
    let y2 = vae.decode_chunked(&z, 30, 32)?;
    let d = (y2 - &y)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    println!("chunked max diff {d:.2e}");
    Ok(())
}
