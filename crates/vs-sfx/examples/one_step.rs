//! One DiT step with the real weights, to compare versions and time them.
//!
//!     one_step MODEL_DIR prompt "text" FILE        text features and noise -> FILE
//!     one_step MODEL_DIR f32|bf16 FILE OUT TIMES   velocities at three timesteps -> OUT
use std::{collections::HashMap, path::Path, time::Instant};

use candle_core::{safetensors, DType, Tensor};
use vs_sfx::Noise;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = Path::new(&a[0]);
    let vs_device::Backend { device, dtype, .. } = vs_device::try_pick()?;
    if a[1] == "prompt" {
        let mut m = vs_sfx::SoundEffects::load(dir, &device, dtype)?;
        let ctx = Tensor::stack(&[m.text_context(&a[2])?, m.text_context("")?], 0)?;
        let shape = (1, m.config.dit.in_dim, m.latent_len());
        let noise = Tensor::from_vec(Noise::new(7).gaussian(shape.0 * shape.1 * shape.2), shape, &device)?;
        safetensors::save(&HashMap::from([("ctx", ctx), ("noise", noise)]), &a[3])?;
        return Ok(());
    }
    let dtype = if a[1] == "f32" { DType::F32 } else { DType::BF16 };
    let cfg = serde_json::from_str(&std::fs::read_to_string(dir.join("transformer/config.json"))?)?;
    let mut files: Vec<_> = std::fs::read_dir(dir.join("transformer"))?.map(|f| f.unwrap().path()).collect();
    files.retain(|f| f.extension().is_some_and(|e| e == "safetensors") && !f.file_name().unwrap().to_string_lossy().starts_with('.'));
    let dit = vs_sfx::dit::Dit::load(cfg, unsafe { vs_device::load_weights(&files, dtype, &device)? })?;
    vs_device::release_memory();
    let t = safetensors::load(&a[2], &device)?;
    let ctx = dit.embed_text(&t["ctx"])?;
    let x = Tensor::cat(&[&t["noise"], &t["noise"]], 0)?;
    let mut out = HashMap::new();
    for ts in [990.0, 700.0, 200.0] {
        let _pool = vs_device::Pool::new();
        out.insert(format!("{ts}"), dit.forward(&x, ts, &ctx)?);
    }
    device.synchronize()?;
    let (n, start) = (a[4].parse::<usize>()?, Instant::now());
    for _ in 0..n {
        let _pool = vs_device::Pool::new();
        dit.forward(&x, 500.0, &ctx)?;
    }
    device.synchronize()?;
    println!("{:.2} s a step", start.elapsed().as_secs_f64() / n.max(1) as f64);
    safetensors::save(&out, &a[3])?;
    for other in &a[5..] {
        let o = safetensors::load(other, &device)?;
        for ts in ["990", "700", "200"] {
            let rms = |t: &Tensor| t.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>();
            println!("{ts}: differs from {other} by {:.2e} on average", rms(&(&out[ts] - &o[ts])?)? / rms(&o[ts])?);
        }
    }
    Ok(())
}
