//! Compare the Rust OmniVoice against reference outputs recorded with
//! `tools/dump_omnivoice_reference.py`.
//!
//! cargo run --release -p vs-omnivoice --example check_reference -- <model dir> <reference dir> [--gpu]

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor, D};
use vs_omnivoice::maskgit::{self, ChunkPrompt, DecodeConfig, Rng};
use vs_omnivoice::{ModelFiles, OmniVoice};
use vs_text::prompt::{build_prompt_tokens, PromptSpec};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: check_reference <model dir> <reference dir> [--gpu]");
        std::process::exit(2);
    }
    let model_dir = PathBuf::from(&args[1]);
    let ref_dir = PathBuf::from(&args[2]);
    let use_cuda = args.iter().any(|a| a == "--cuda" || a == "--gpu");
    let device = if use_cuda {
        vs_device::try_pick()?.device
    } else {
        Device::Cpu
    };

    let t0 = std::time::Instant::now();
    let model = OmniVoice::load(&ModelFiles::in_dir(&model_dir), &device, DType::F32)?;
    println!("model loaded in {:.1?} on {:?}", t0.elapsed(), device);

    let mut cases: Vec<PathBuf> = std::fs::read_dir(&ref_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    cases.sort();
    let mut all_ok = true;
    for meta_path in cases {
        all_ok &= check_case(&model, &meta_path, &device)?;
    }
    println!(
        "{}",
        if all_ok {
            "ALL CHECKS PASSED"
        } else {
            "SOME CHECKS FAILED (see above)"
        }
    );
    Ok(())
}

fn check_case(
    model: &OmniVoice,
    meta_path: &Path,
    device: &Device,
) -> Result<bool, Box<dyn std::error::Error>> {
    let name = meta_path.file_stem().unwrap().to_string_lossy().to_string();
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(meta_path)?)?;
    let tensors =
        candle_core::safetensors::load(meta_path.with_extension("safetensors"), &Device::Cpu)?;
    println!("\n== {name}: {:?}", meta["text"].as_str().unwrap_or(""));

    let k = model.config.num_audio_codebook;
    let ref_codes: Vec<Vec<u32>> = match tensors.get("ref_codes") {
        Some(t) => t.to_dtype(DType::U32)?.to_vec2()?,
        None => Vec::new(),
    };
    let ref_text = meta["ref_text"].as_str();

    // 1. prompt token ids
    let tokens = build_prompt_tokens(
        &model.tokenizer,
        &PromptSpec {
            text: meta["text"].as_str().unwrap(),
            language: meta["language"].as_str(),
            instruct: meta["instruct"].as_str(),
            ref_text,
            has_ref_audio: !ref_codes.is_empty(),
            denoise: true,
        },
    )?;
    let mut ids = tokens.style.clone();
    ids.extend(&tokens.text);
    let want: Vec<u32> = meta["prompt_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let prompt_ok = ids == want;
    println!(
        "  prompt tokens: {}",
        if prompt_ok {
            "identical".to_string()
        } else {
            format!("DIFFERENT\n    rust {ids:?}\n    py   {want:?}")
        }
    );

    // 2. step-0 logits
    let t = meta["target_len"].as_u64().unwrap() as usize;
    let mask = model.config.audio_mask_id;
    let ref_len = ref_codes.first().map_or(0, Vec::len);
    let mut cond = Vec::with_capacity(k * (ref_len + t));
    for row in 0..k {
        if ref_len > 0 {
            cond.extend_from_slice(&ref_codes[row]);
        }
        cond.extend(std::iter::repeat(mask).take(t));
    }
    let cond = Tensor::from_vec(cond, (k, ref_len + t), device)?;
    let uncond = Tensor::from_vec(vec![mask; k * t], (k, t), device)?;
    let c = model
        .lm
        .audio_logits(&want, &cond, t)?
        .to_device(&Device::Cpu)?;
    let u = model
        .lm
        .audio_logits(&[], &uncond, t)?
        .to_device(&Device::Cpu)?;
    let (c_diff, c_agree) = compare_logits(&c, &tensors["cond_logits_step0"])?;
    let (u_diff, u_agree) = compare_logits(&u, &tensors["uncond_logits_step0"])?;
    println!(
        "  step-0 logits: cond max|diff| {c_diff:.2e}, top-1 agree {:.2}%",
        c_agree * 100.0
    );
    println!(
        "                 uncond max|diff| {u_diff:.2e}, top-1 agree {:.2}%",
        u_agree * 100.0
    );
    let logits_ok = c_agree > 0.999 && u_agree > 0.999;

    // 3. full greedy decode
    let t0 = std::time::Instant::now();
    let codes = maskgit::decode(
        &model.lm,
        &ChunkPrompt {
            text_ids: &want,
            ref_codes: &ref_codes,
            target_len: t,
        },
        &DecodeConfig::greedy(),
        mask,
        k,
        &mut Rng::new(0),
        &mut |_, _| true,
    )?
    .expect("not cancelled");
    let elapsed = t0.elapsed();
    let ref_out: Vec<Vec<u32>> = tensors["codes"].to_dtype(DType::U32)?.to_vec2()?;
    let total = k * t;
    let same: usize = codes
        .iter()
        .zip(&ref_out)
        .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count())
        .sum();
    let agree = same as f64 / total as f64;
    println!(
        "  greedy codes: {same}/{total} identical ({:.2}%), decoded {t} frames in {elapsed:.1?}",
        agree * 100.0
    );
    Ok(prompt_ok && logits_ok && agree > 0.98)
}

/// (max abs difference, fraction of positions with the same argmax)
fn compare_logits(a: &Tensor, b: &Tensor) -> candle_core::Result<(f32, f64)> {
    let diff = (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    let am: Vec<u32> = a.argmax(D::Minus1)?.flatten_all()?.to_vec1()?;
    let bm: Vec<u32> = b.argmax(D::Minus1)?.flatten_all()?.to_vec1()?;
    let same = am.iter().zip(&bm).filter(|(x, y)| x == y).count();
    Ok((diff, same as f64 / am.len() as f64))
}
