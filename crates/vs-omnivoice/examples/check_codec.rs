//! Compare the Rust codec decoder with VoiceStudio's (tools/dump_codec_reference.py)
//! and write both versions as WAV files for listening.
//!
//! cargo run --release -p vs-omnivoice --example check_codec -- <model dir> <reference dir>

use std::path::PathBuf;

use candle_core::{DType, Device};
use vs_omnivoice::{ModelFiles, OmniVoice};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: check_codec <model dir> <reference dir>");
        std::process::exit(2);
    }
    let files = ModelFiles::in_dir(&args[1]);
    let ref_dir = PathBuf::from(&args[2]);
    let t0 = std::time::Instant::now();
    let codec = OmniVoice::load_codec(&files, &Device::Cpu, DType::F32)?;
    println!("codec loaded in {:.1?}", t0.elapsed());

    let mut cases: Vec<PathBuf> = std::fs::read_dir(&ref_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(".audio.safetensors"))
        .collect();
    cases.sort();
    if cases.is_empty() {
        eprintln!(
            "no *.audio.safetensors in {}; run tools/dump_codec_reference.py first",
            ref_dir.display()
        );
        std::process::exit(1);
    }
    let mut all_ok = true;
    for audio_path in cases {
        let name = audio_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .replace(".audio.safetensors", "");
        let codes_t = candle_core::safetensors::load(
            ref_dir.join(format!("{name}.safetensors")),
            &Device::Cpu,
        )?;
        let codes: Vec<Vec<u32>> = codes_t["codes"].to_dtype(DType::U32)?.to_vec2()?;
        let want = candle_core::safetensors::load(&audio_path, &Device::Cpu)?;
        let want_audio: Vec<f32> = want["audio"].to_vec1()?;

        let lat = codec.latent(&codes)?.squeeze(0)?;
        let lat_diff = (lat - &want["latent"])?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;

        let t0 = std::time::Instant::now();
        let audio = codec.decode(&codes)?;
        let elapsed = t0.elapsed();
        let n = audio.len().min(want_audio.len());
        let (mut err, mut sig, mut maxd) = (0f64, 0f64, 0f32);
        for i in 0..n {
            let d = audio[i] - want_audio[i];
            err += (d as f64).powi(2);
            sig += (want_audio[i] as f64).powi(2);
            maxd = maxd.max(d.abs());
        }
        let snr = 10.0 * (sig / err.max(1e-30)).log10();
        // The Python reference runs on the GPU, where PyTorch uses TF32 for
        // convolutions; that alone limits agreement to roughly 60 dB. Anything
        // above 50 dB is inaudible.
        let ok = audio.len() == want_audio.len() && snr > 50.0;
        all_ok &= ok;
        println!(
            "{name}: {} samples (python {}), latent max|diff| {lat_diff:.2e}, audio max|diff| {maxd:.2e}, SNR {snr:.1} dB, decoded in {elapsed:.1?} {}",
            audio.len(),
            want_audio.len(),
            if ok { "OK" } else { "MISMATCH" }
        );
        vs_audio::write_wav_i16(
            ref_dir.join(format!("{name}_rust.wav")),
            &audio,
            codec.sample_rate(),
        )?;
    }
    println!(
        "{}",
        if all_ok {
            "ALL CODEC CHECKS PASSED"
        } else {
            "SOME CODEC CHECKS FAILED"
        }
    );
    println!("Listen: {}\\*_rust.wav vs *_python.wav", ref_dir.display());
    Ok(())
}
