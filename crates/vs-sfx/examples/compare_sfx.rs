//! The same prompt and seed at several step counts and window lengths, to judge by ear.
//!
//!     compare_sfx MODEL_DIR "prompt" SECONDS SEED OUT_PREFIX STEPSxWINDOW...     e.g. 100x30 50x30 100x10
use std::{path::Path, time::Instant};

use candle_core::Tensor;
use vs_sfx::{Noise, SfxRequest, SoundEffects};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [dir, prompt, secs, seed, prefix, settings @ ..] = a.as_slice() else {
        return Err("usage: compare_sfx MODEL_DIR PROMPT SECONDS SEED OUT_PREFIX STEPSxWINDOW...".into());
    };
    let vs_device::Backend { device, dtype, .. } = vs_device::try_pick()?;
    let t = Instant::now();
    let mut m = SoundEffects::load(Path::new(dir), &device, dtype)?;
    println!("loaded in {:.1} s", t.elapsed().as_secs_f32());
    let mut req = SfxRequest::new(prompt.as_str(), secs.parse()?);
    req.seed = seed.parse()?;
    let (ch, full) = (m.config.dit.in_dim, m.latent_len());
    let noise = Tensor::from_vec(Noise::new(req.seed).gaussian(ch * full), (1, ch, full), &device)?;
    for s in settings {
        let (steps, window) = s.split_once('x').ok_or("settings look like 100x30")?;
        req.steps = steps.parse()?;
        let frames = (window.parse::<f32>()? / m.max_seconds() * full as f32) as usize;
        // a shorter window starts from the first part of the same noise
        let n = noise.narrow(2, 0, frames)?.contiguous()?;
        let t = Instant::now();
        let lat = m.denoise(&req, n, &mut |_, _| true)?;
        device.synchronize()?;
        let sampling = t.elapsed().as_secs_f32();
        let x = m.decode(&lat, req.seconds)?;
        let total = t.elapsed().as_secs_f32();
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        println!(
            "{s}: {total:.1} s in all, {:.2} s a step, decoder {:.1} s, {:.1} s of audio, level {rms:.4}, not finite {}",
            sampling / req.steps as f32,
            total - sampling,
            x.len() as f32 / m.sample_rate() as f32,
            x.iter().filter(|v| !v.is_finite()).count()
        );
        vs_audio::write_wav_i16(format!("{prefix}-{steps}steps-{window}s.wav"), &x, m.sample_rate())?;
    }
    Ok(())
}
