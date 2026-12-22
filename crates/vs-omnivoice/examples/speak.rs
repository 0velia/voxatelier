//! Text to speech from the command line.
//!
//! cargo run --release -p vs-omnivoice --example speak -- <model dir> "Halo semuanya." \
//!     [--lang Indonesian] [--voice "female, young adult"] [--seed 1] [--speed 1.0] [--out speech.wav]
//!     [--ref my_voice.mp3 --ref-text "exact words spoken in the clip"]

use candle_core::{DType, Device};
use vs_omnivoice::{ModelFiles, OmniVoice, Synthesis};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: speak <model dir> <text> [--lang L] [--voice V] [--ref clip --ref-text T] [--seed N] [--speed X] [--out file.wav] [--gpu]");
        std::process::exit(2);
    }
    let opt = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let device = if args.iter().any(|a| a == "--cuda" || a == "--gpu") {
        vs_device::try_pick()?.device
    } else {
        Device::Cpu
    };

    let t0 = std::time::Instant::now();
    let model = OmniVoice::load(&ModelFiles::in_dir(&args[1]), &device, DType::F32)?;
    println!("model loaded in {:.1?}", t0.elapsed());

    let mut s = Synthesis::new(args[2].clone());
    s.language = opt("--lang");
    s.instruct = opt("--voice");
    s.seed = opt("--seed").and_then(|v| v.parse().ok()).unwrap_or(0);
    s.speed = opt("--speed").and_then(|v| v.parse().ok());
    let out = opt("--out").unwrap_or_else(|| "speech.wav".into());
    if let Some(clip) = opt("--ref") {
        let text = opt("--ref-text").unwrap_or_default();
        let wave = vs_audio::load_audio(&clip)?;
        let t0 = std::time::Instant::now();
        let r = model.create_reference(&wave.samples, wave.sample_rate, &text)?;
        println!(
            "reference voice prepared in {:.1?} ({} frames)",
            t0.elapsed(),
            r.codes[0].len()
        );
        s.reference = Some(r);
    }

    let t0 = std::time::Instant::now();
    let mut last = 0;
    let audio = model.synthesize(&s, &mut |done, total| {
        let pct = done * 100 / total.max(1);
        if pct >= last + 10 {
            println!("  {pct}%");
            last = pct;
        }
        true
    })?;
    let secs = audio.len() as f64 / model.sample_rate() as f64;
    println!("{secs:.1}s of audio in {:.1?}", t0.elapsed());
    vs_audio::write_wav_i16(&out, &audio, model.sample_rate())?;
    println!("wrote {out}");
    Ok(())
}
