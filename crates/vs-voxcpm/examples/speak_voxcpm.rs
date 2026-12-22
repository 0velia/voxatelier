//! Speak a text with VoxCPM2 and report speed, memory and whether the sound is sane.
//!
//!     cargo run --release -p vs-voxcpm --features metal --example speak_voxcpm -- MODEL_DIR OUT.wav "Text" [REF.wav ["Transcript"]]

use std::path::Path;
use std::time::Instant;

use vs_voxcpm::{Options, Voice, VoxCpm};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [dir, out, text, rest @ ..] = a.as_slice() else {
        return Err("usage: speak MODEL_DIR OUT.wav TEXT [REF.wav [TRANSCRIPT]]".into());
    };
    let _pool = vs_device::Pool::new();
    let vs_device::Backend { device, dtype, name } = vs_device::try_pick()?;
    println!("device: {name}, {dtype:?}");
    let t0 = Instant::now();
    let mut m = VoxCpm::load(Path::new(dir), &device, dtype)?;
    device.synchronize()?;
    println!("loaded in {:.1} s", t0.elapsed().as_secs_f32());
    let voice = match rest.first() {
        Some(r) => {
            let w = vs_audio::load_audio(r)?;
            m.prepare_voice(&w.samples, w.sample_rate, rest.get(1).map_or("", |s| s))?
        }
        None => Voice::default(),
    };
    let t1 = Instant::now();
    let x = m.generate(text, &voice, Options::default(), &mut |_| true)?;
    let took = t1.elapsed().as_secs_f32();
    let secs = x.len() as f32 / m.sample_rate() as f32;
    println!("made {secs:.2} s of audio in {took:.1} s ({:.2} s per second of audio)", took / secs);
    let bad = x.iter().filter(|v| !v.is_finite()).count();
    let peak = x.iter().fold(0f32, |p, v| p.max(v.abs()));
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt();
    println!("not finite: {bad}, peak {peak:.3}, rms {rms:.4}");
    vs_audio::write_wav_i16(out, &x, m.sample_rate())?;
    println!("wrote {out}");
    drop(m);
    #[cfg(feature = "metal")]
    if let Ok(d) = device.as_metal_device() {
        println!("GPU memory with the model: {} MB", d.metal_device().current_allocated_size() >> 20);
        vs_device::release_memory();
        println!("GPU memory after unloading: {} MB", d.metal_device().current_allocated_size() >> 20);
    }
    Ok(())
}
