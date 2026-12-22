//! Make one track with the Rust port, the way the app does.
//!
//!     cargo run --release -p vs-music --features cuda --example gen_music -- "caption" 30 31 out.wav [plan]

use std::time::Instant;

use vs_music::{find_model_dir, Music, MusicRequest};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let caption = a.get(1).cloned().unwrap_or_else(|| "gentle acoustic guitar ballad, warm and intimate, light percussion".into());
    let seconds: f32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(30.0);
    let seed: u64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(31);
    let out = a.get(4).cloned().unwrap_or_else(|| "reference/music/gen.wav".into());
    let use_planner = a.get(5).is_some_and(|s| s == "plan");
    let vs_device::Backend { device, dtype, .. } = vs_device::try_pick()?;
    let dir = find_model_dir().ok_or("ACE-Step 1.5 not found")?;
    let mut m = Music::load(&dir, &device, dtype)?;
    let mut req = MusicRequest::new(&caption, seconds);
    req.seed = seed;
    req.planner = use_planner;
    let t0 = Instant::now();
    let mut last = None;
    let audio = m.generate(&mut req, &mut |stage, _, _| {
        if last != Some(stage) {
            println!("{stage:?} at {:.1} s", t0.elapsed().as_secs_f32());
            last = Some(stage);
        }
        true
    })?;
    if use_planner {
        println!("plan: bpm {:?}, key {:?}, time {:?}, {} codes", req.bpm, req.key, req.time_signature, req.codes.as_ref().map_or(0, |c| c.len()));
    }
    println!("{:.1} s of music in {:.1} s -> {out}", audio[0].len() as f32 / 48000.0, t0.elapsed().as_secs_f32());
    write_wav(std::path::Path::new(&out), &audio, 48000)?;
    Ok(())
}

fn write_wav(path: &std::path::Path, ch: &[Vec<f32>], rate: u32) -> std::io::Result<()> {
    use std::io::Write;
    let n = ch[0].len();
    let c = ch.len() as u16;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let data = (n * c as usize * 2) as u32;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&c.to_le_bytes())?;
    f.write_all(&rate.to_le_bytes())?;
    f.write_all(&(rate * c as u32 * 2).to_le_bytes())?;
    f.write_all(&(c * 2).to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data.to_le_bytes())?;
    for i in 0..n {
        for chn in ch {
            f.write_all(&((chn[i].clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())?;
        }
    }
    Ok(())
}
