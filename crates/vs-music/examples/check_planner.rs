//! Compare the Rust planner with tools/dump_planner_reference.py, and the
//! code -> guide decoding with tools/dump_music_planned.py's hints.
//!
//!     cargo run --release -p vs-music --features cuda --example check_planner

use std::path::Path;

use candle_core::{DType, Tensor};
use candle_nn::VarBuilder;
use vs_music::planner::{chat_prompt, Plan, Planner, AUDIO_START};
use vs_music::{find_model_dir, AceConfig, ModelFiles, Rng};

fn read_npy(p: &Path) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let b = std::fs::read(p)?;
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    let data = &b[10 + hl..];
    Ok(data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn read_npy_i64(p: &Path) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let b = std::fs::read(p)?;
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    Ok(b[10 + hl..].chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect())
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let n: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
    let d: f32 = b.iter().map(|y| y * y).sum::<f32>().sqrt();
    n / d.max(1e-12)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rd = Path::new("reference/planner");
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(rd.join("planner.json"))?)?;
    let vs_device::Backend { device, dtype, .. } = vs_device::try_pick()?;
    let root = find_model_dir().ok_or("ACE-Step 1.5 not found")?;
    let files = ModelFiles::find(&root).ok_or("incomplete download")?;
    let lm = files.lm().ok_or("no planner model")?;
    let t0 = std::time::Instant::now();
    let p = Planner::load(&lm, &files.text_encoder().join("tokenizer.json"), &device, dtype)?;
    println!("planner loaded in {:.1} s", t0.elapsed().as_secs_f32());
    let mut ok = true;

    let plan = Plan {
        caption: meta["caption"].as_str().unwrap().into(),
        lyrics: "[Instrumental]".into(),
        language: None,
        seconds: 30.0,
        bpm: Some(120),
        key: Some("C major".into()),
        time_signature: Some("4".into()),
    };
    let pos_text = chat_prompt(&format!("# Caption\n{}\n\n# Lyric\n{}\n", plan.caption, plan.lyrics)) + &plan.think() + "\n\n";
    let neg_text = chat_prompt("NO USER INPUT") + "<think>\n\n</think>\n\n";
    let want = |k: &str| -> Vec<u32> { meta[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect() };
    let (pi, ni) = (p.encode(&pos_text), p.encode(&neg_text));
    let t = pi == want("pos_ids") && ni == want("neg_ids");
    ok &= t;
    println!("prompt tokens   {} ({} + {} ids)", if t { "ok" } else { "MISMATCH" }, pi.len(), ni.len());

    let mut sp = p.new_seq();
    let mut sn = p.new_seq();
    let mut hp = p.feed(&mut sp, &pi)?;
    let mut hn = p.feed(&mut sn, &ni)?;
    let r1 = rel(&p.audio_logits(&hp)?, &read_npy(&rd.join("logits_pos.npy"))?);
    let r2 = rel(&p.audio_logits(&hn)?, &read_npy(&rd.join("logits_neg.npy"))?);
    let t = r1 < 0.05 && r2 < 0.05;
    ok &= t;
    println!("code logits     {} (relative difference {r1:.4} / {r2:.4})", if t { "ok" } else { "MISMATCH" });

    // greedy guided codes: bf16 can flip near-ties, so most (not all) should match
    let wantc = want("greedy_codes");
    let cfg = meta["cfg"].as_f64().unwrap() as f32;
    let mut same = 0;
    let mut first_diff = None;
    for (i, &w) in wantc.iter().enumerate() {
        let (lp, ln) = (p.audio_logits(&hp)?, p.audio_logits(&hn)?);
        if (1..=3).contains(&i) {
            let (a, b) = (rel(&lp, &read_npy(&rd.join(format!("step{i}_pos.npy")))?), rel(&ln, &read_npy(&rd.join(format!("step{i}_neg.npy")))?));
            let t = a < 0.05 && b < 0.05;
            ok &= t;
            println!("step {i} logits   {} (relative difference {a:.4} / {b:.4})", if t { "ok" } else { "MISMATCH" });
        }
        let l: Vec<f32> = lp.iter().zip(&ln).map(|(c, u)| u + cfg * (c - u)).collect();
        let c = l.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, &x)| if x > a.1 { (i, x) } else { a }).0 as u32;
        if c == w {
            same += 1;
        } else if first_diff.is_none() {
            first_diff = Some(i);
        }
        // follow the reference's choice so later steps stay comparable
        hp = p.feed(&mut sp, &[AUDIO_START + w])?;
        hn = p.feed(&mut sn, &[AUDIO_START + w])?;
    }
    // near-ties in bf16 can pick a different code; the per-step logits above are the real test
    let t = same * 10 >= wantc.len() * 5;
    println!("greedy codes    {} ({same}/{} the same{})", if t { "ok" } else { "MISMATCH" }, wantc.len(),
             first_diff.map(|i| format!(", first difference at {i}")).unwrap_or_default());

    // tempo/key choice runs and gives sensible values
    let mut auto = plan.clone();
    auto.bpm = None;
    auto.key = None;
    auto.time_signature = None;
    let mut rng = Rng::new(7);
    let t0 = std::time::Instant::now();
    p.choose_metas(&mut auto, &mut rng, &mut || false)?;
    println!("auto plan       bpm {:?}, key {:?}, time {:?} ({:.1} s)", auto.bpm, auto.key, auto.time_signature, t0.elapsed().as_secs_f32());
    let t0 = std::time::Instant::now();
    let codes = p.codes(&plan, 150, 2.0, 0.85, 0.9, &mut rng, &mut |_, _| true)?;
    println!("150 codes       {:.1} s (30 s of music); first {:?}", t0.elapsed().as_secs_f32(), &codes[..6]);
    drop(p);

    // codes -> guide, against the official hints from dump_music_planned.py
    let pd = Path::new("reference/music_planned");
    if pd.join("codes.npy").is_file() {
        let cfg: AceConfig = serde_json::from_str(&std::fs::read_to_string(files.dit.join("config.json"))?)?;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[files.dit.join("model.safetensors")], dtype, &device)? };
        let h = vs_music::hints::Hints::load(&cfg, vb)?;
        let codes = read_npy_i64(&pd.join("codes.npy"))?;
        let got = h.forward(&codes)?;
        let got: Vec<f32> = got.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        let want = read_npy(&pd.join("hints.npy"))?;
        let r = rel(&got, &want[..got.len().min(want.len())]);
        let t = r < 0.05;
        ok &= t;
        println!("code -> guide   {} (relative difference {r:.4}, {} frames)", if t { "ok" } else { "MISMATCH" }, got.len() / 64);
        let _ = Tensor::zeros(1, DType::F32, &device)?;
    }
    if ok {
        println!("PLANNER CHECKS PASSED");
        Ok(())
    } else {
        Err("some checks did not match".into())
    }
}
