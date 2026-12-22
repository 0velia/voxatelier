//! Encode a recording with AudioVAE V2 and decode it again (CPU), to check
//! the VAE on real weights: `vae_roundtrip MODEL_DIR in.wav out.wav`.

use candle_core::{Device, Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    let cfg = vs_voxcpm::Config::load(&dir)?;
    let dev = Device::Cpu;
    let p = ["audiovae.safetensors", "audiovae.pth"].iter().map(|n| dir.join(n)).find(|p| p.is_file()).unwrap();
    let t0 = std::time::Instant::now();
    let vae = vs_voxcpm::vae::AudioVae::load(&cfg.vae(), &vs_voxcpm::vae::Weights::load(&p, &dev)?)?;
    println!("loaded in {:.1} s, enc hop {}, dec hop {}", t0.elapsed().as_secs_f32(), vae.enc_hop, vae.dec_hop);
    let w = vs_audio::load_audio(&a[2])?;
    let x = vs_audio::resample::resample(&w.samples, w.sample_rate, 16000);
    let n = x.len() / 2560 * 2560;
    let x = x[..n.min(16000 * 6 / 2560 * 2560)].to_vec();
    let len = x.len();
    let t0 = std::time::Instant::now();
    let z = vae.encode(&Tensor::from_vec(x, (1, 1, len), &dev)?)?;
    println!("latents {:?} in {:.1} s, std {:.3}", z.dims(), t0.elapsed().as_secs_f32(), z.flatten_all()?.to_vec1::<f32>()?.iter().map(|v| v * v).sum::<f32>().sqrt() / (z.elem_count() as f32).sqrt());
    let t0 = std::time::Instant::now();
    let y: Vec<f32> = vae.decode_chunked(&z, 100)?.flatten_all()?.to_vec1()?;
    println!("decoded {} samples in {:.1} s", y.len(), t0.elapsed().as_secs_f32());
    let yw: Vec<f32> = vae.decode(&z)?.flatten_all()?.to_vec1()?;
    let d: f32 = y.iter().zip(&yw).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    println!("chunked vs whole decode max diff {d:.2e}");
    vs_audio::write_wav_f32(&a[3], &y, vae.out_sample_rate)?;
    Ok(())
}
