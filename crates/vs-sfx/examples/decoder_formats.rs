//! Load the decoder the way the app does from two model folders and compare what
//! it makes of the same input: decoder_formats MODEL_DIR_A MODEL_DIR_B

use candle_core::{Device, Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut out: Vec<Vec<f32>> = Vec::new();
    for dir in &a[..2] {
        let file = vs_sfx::ModelFiles::new(std::path::Path::new(dir)).vae()?;
        let vae = vs_sfx::vae::VaeDecoder::load(&vs_sfx::vae::Weights::load(&file, &Device::Cpu)?)?;
        let n = vae.latent_dim * 4;
        let z = Tensor::from_iter((0..n).map(|i| (i as f32 * 0.7).sin()), &Device::Cpu)?.reshape((1, vae.latent_dim, 4))?;
        let y = vae.decode(&z)?.flatten_all()?.to_vec1::<f32>()?;
        println!("{}: {} samples, peak {:.4}", file.display(), y.len(), y.iter().fold(0f32, |m, v| m.max(v.abs())));
        out.push(y);
    }
    let same = out[0].len() == out[1].len() && out[0].iter().zip(&out[1]).all(|(x, y)| x.to_bits() == y.to_bits());
    println!("{}", if same { "identical" } else { "DIFFERENT" });
    Ok(())
}
