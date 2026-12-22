//! Write down what is said in a recording.
//!
//!     cargo run --release -p vs-whisper --features metal --example transcribe -- MODEL_DIR FILE...

use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = args.next().ok_or("MODEL_DIR FILE...")?;
    let backend = vs_device::try_pick()?;
    let t = Instant::now();
    let w = vs_whisper::Transcriber::load(dir.as_ref(), &backend.device)?;
    println!("loaded on {} in {:.1} s", backend.name, t.elapsed().as_secs_f32());
    for file in args {
        let sound = vs_audio::load_audio(&file)?;
        let t = Instant::now();
        let r = w.transcribe(&sound.samples, sound.sample_rate, &|| true)?;
        let secs = sound.samples.len() as f32 / sound.sample_rate as f32;
        println!("{file}: {secs:.1} s of sound in {:.1} s, language {}\n{}", t.elapsed().as_secs_f32(), r.language, r.text);
    }
    Ok(())
}
