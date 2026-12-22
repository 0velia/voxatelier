//! Make one sound effect, the way the app does.
//!
//!     cargo run --release -p vs-sfx --features metal --example gen_sfx -- MODEL_DIR "prompt" 5 OUT.wav [steps]

use std::path::Path;
use std::time::Instant;

use vs_sfx::{SfxRequest, SoundEffects};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [dir, prompt, secs, out, rest @ ..] = a.as_slice() else {
        return Err("usage: gen_sfx MODEL_DIR PROMPT SECONDS OUT.wav [STEPS]".into());
    };
    let vs_device::Backend { device, dtype, name } = vs_device::try_pick()?;
    println!("device: {name}, {dtype:?}");
    let t = Instant::now();
    let mut m = SoundEffects::load(Path::new(dir), &device, dtype)?;
    println!("loaded in {:.1} s", t.elapsed().as_secs_f32());
    let mut req = SfxRequest::new(prompt.as_str(), secs.parse()?);
    if let Some(s) = rest.first() {
        req.steps = s.parse()?;
    }
    let t = Instant::now();
    let x = m.generate(&req, &mut |i, n| {
        if i % 20 == 0 {
            println!("step {i}/{n} at {:.1} s", t.elapsed().as_secs_f32());
        }
        true
    })?;
    println!("made {:.1} s of audio in {:.1} s", x.len() as f32 / m.sample_rate() as f32, t.elapsed().as_secs_f32());
    println!("not finite: {}", x.iter().filter(|v| !v.is_finite()).count());
    vs_audio::write_wav_i16(out, &x, m.sample_rate())?;
    println!("wrote {out}");
    Ok(())
}
