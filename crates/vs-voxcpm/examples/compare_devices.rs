//! Compare the real VoxCPM2 on the GPU (as the app runs it) with the CPU in f32,
//! part by part: both language models over a prompt, and the audio VAE.
//!
//!     cargo run --release -p vs-voxcpm --features metal --example compare_devices -- MODEL_DIR CLIP.wav

use std::path::Path;

use candle_core::{DType, Device, Tensor};
use vs_device::testing::{rel_diff, tensor};
use vs_voxcpm::VoxCpm;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let clip = vs_audio::load_audio(&a[2])?;
    let clip = &clip.samples[..clip.samples.len().min(clip.sample_rate as usize * 2)];
    let gpu = vs_device::try_pick()?;
    let mut all: Vec<Vec<Tensor>> = Vec::new();
    for (dev, dt) in [(Device::Cpu, DType::F32), (gpu.device.clone(), gpu.dtype)] {
        let _pool = vs_device::Pool::new();
        let t = std::time::Instant::now();
        let mut m = VoxCpm::load(Path::new(&a[1]), &dev, dt)?;
        let z = m.encode_16k(&clip[..clip.len() / 640 * 640 / 3], false)?.to_device(&Device::Cpu)?;
        let ids = m.tokenizer.encode("Malam itu hujan turun perlahan, dan ia berjalan sendirian menuju rumah tua di ujung desa.");
        let n = ids.len();
        let (p, d) = (m.model.patch(), m.model.feat_dim());
        let (h, r) = m.model.prefill_for_check(&ids, &vec![1.0; n], &vec![0.0; n], &Tensor::zeros((n, p, d), DType::F32, &Device::Cpu)?)?;
        let lat = tensor("latents", &[1, d, 24]).to_device(&dev)?;
        let y = m.vae.decode(&lat)?;
        all.push([z, h, r, y].into_iter().map(|t| t.to_dtype(DType::F32)?.to_device(&Device::Cpu)).collect::<candle_core::Result<_>>()?);
        println!("{dt:?} on {} done in {:.0} s", if dev.is_cpu() { "the CPU" } else { gpu.name }, t.elapsed().as_secs_f32());
    }
    for (name, (c, g)) in ["VAE encoder (f32)", "main language model", "acoustic language model", "VAE decoder (f32)"].iter().zip(all[0].iter().zip(&all[1])) {
        let e = (g - c)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt() / c.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        println!("{name}: average difference {e:.1e}, largest {:.1e}", rel_diff(g, c));
    }
    Ok(())
}
