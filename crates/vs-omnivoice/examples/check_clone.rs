//! Compare Rust voice-cloning preparation and encoding with VoiceStudio's
//! (tools/dump_clone_reference.py), then clone the voice into a test sentence.
//!
//! cargo run --release -p vs-omnivoice --example check_clone -- <model dir> <reference dir>

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use vs_omnivoice::{reference, ModelFiles, OmniVoice, Synthesis};

fn max_diff(a: &Tensor, b: &Tensor) -> candle_core::Result<(f32, f32)> {
    let d = (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    let s = b.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    Ok((d, s))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: check_clone <model dir> <reference dir> [--gpu]");
        std::process::exit(2);
    }
    let files = ModelFiles::in_dir(&args[1]);
    let dir = PathBuf::from(&args[2]);
    let device = if args.iter().any(|a| a == "--cuda" || a == "--gpu") {
        vs_device::try_pick()?.device
    } else {
        Device::Cpu
    };
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("clone_ref.json"))?)?;
    let want = candle_core::safetensors::load(dir.join("clone_ref.safetensors"), &Device::Cpu)?;

    let t0 = std::time::Instant::now();
    let enc = OmniVoice::load_encoder(&files, &device, DType::F32)?;
    println!("encoder loaded in {:.1?}", t0.elapsed());
    let mut ok = true;

    // 1. preparation from the original file
    let wave = vs_audio::load_audio(meta["ref_wav"].as_str().unwrap())?;
    let prep =
        reference::prepare_reference(&wave.samples, wave.sample_rate, enc.hop_length(), true)?;
    let py_prep: Vec<f32> = want["prepared"].to_vec1()?;
    let n = prep.audio.len().min(py_prep.len());
    let prep_diff = (0..n)
        .map(|i| (prep.audio[i] - py_prep[i]).abs())
        .fold(0f32, f32::max);
    let same_len = prep.audio.len() == py_prep.len();
    ok &= same_len;
    println!(
        "1. prepared audio: rust {} samples, python {} ({}), max|diff| {prep_diff:.2e}, rms rust {:.4} python {:.4}",
        prep.audio.len(),
        py_prep.len(),
        if same_len { "same length" } else { "LENGTH DIFFERS" },
        prep.rms,
        meta["ref_rms"].as_f64().unwrap_or(0.0)
    );

    // 2-3. features and embeddings from Python's prepared audio (isolates the model)
    let feats = enc
        .semantic_features(&py_prep)?
        .squeeze(0)?
        .to_device(&Device::Cpu)?;
    let (d, s) = max_diff(&feats, &want["feats"])?;
    println!("2. HuBERT features: max|diff| {d:.2e} (values up to {s:.2})");
    let emb = enc.embeddings(&py_prep)?.to_device(&Device::Cpu)?;
    let (d, s) = max_diff(&emb, &want["emb"])?;
    println!("3. encoder embeddings: max|diff| {d:.2e} (values up to {s:.2})");

    // 4. codes, end to end from the original file
    let t0 = std::time::Instant::now();
    let codes = enc.encode(&prep.audio)?;
    let py_codes: Vec<Vec<u32>> = want["codes"].to_dtype(DType::U32)?.to_vec2()?;
    let total: usize = py_codes.iter().map(Vec::len).sum();
    let same: usize = codes
        .iter()
        .zip(&py_codes)
        .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count())
        .sum();
    let agree = same as f64 / total.max(1) as f64;
    // the first codebooks carry most of the voice; report them separately
    let first: usize = codes
        .iter()
        .zip(&py_codes)
        .take(2)
        .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count())
        .sum();
    let first_total: usize = py_codes.iter().take(2).map(Vec::len).sum();
    println!(
        "4. cloning codes: {same}/{total} identical ({:.1}%), first two codebooks {:.1}%, encoded in {:.1?}",
        agree * 100.0,
        first as f64 / first_total.max(1) as f64 * 100.0,
        t0.elapsed()
    );
    ok &= agree > 0.9;
    drop(enc);

    // 5. clone the voice into a sentence with the Rust-made reference
    println!("5. cloning the voice into a test sentence...");
    let model = OmniVoice::load(&files, &device, DType::F32)?;
    let text = meta["ref_text_in"].as_str().unwrap_or("");
    let r = model.create_reference(&wave.samples, wave.sample_rate, text)?;
    let mut s = Synthesis::new("Ini adalah suara yang dikloning untuk buku audio.");
    s.language = Some("Indonesian".into());
    s.reference = Some(r);
    s.seed = 1;
    let audio = model.synthesize(&s, &mut |_, _| true)?;
    let out = dir.join("clone_rust_full.wav");
    vs_audio::write_wav_i16(&out, &audio, model.sample_rate())?;
    println!("   wrote {}", out.display());
    println!(
        "{}",
        if ok {
            "CLONE CHECKS PASSED"
        } else {
            "SOME CLONE CHECKS FAILED"
        }
    );
    Ok(())
}
