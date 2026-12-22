//! Compare the Rust sound-effect pipeline with tools/dump_sfx_reference.py.
//!
//!     cargo run --release -p vs-sfx --features cuda --example check_sfx -- [model dir] [reference dir]

use std::path::PathBuf;
use std::time::Instant;

use candle_core::{Device, Tensor};
use vs_sfx::{SfxRequest, SoundEffects};

/// Minimal .npy reader (float32/float64, C or Fortran order). candle's own
/// reader refuses Fortran-ordered arrays, which numpy writes for transposed data.
fn read_npy(path: std::path::PathBuf) -> Result<Tensor, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(&path)?;
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(format!("{} is not a .npy file", path.display()).into());
    }
    let (hlen, start) = if bytes[6] == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
    };
    let header = std::str::from_utf8(&bytes[start..start + hlen])?;
    let data = &bytes[start + hlen..];
    let fortran = header.contains("'fortran_order': True");
    let shape_str = header.split("'shape':").nth(1).and_then(|r| r.split('(').nth(1)).and_then(|r| r.split(')').next()).ok_or("bad npy header")?;
    let shape: Vec<usize> = shape_str.split(',').map(str::trim).filter(|t| !t.is_empty()).map(|t| t.parse()).collect::<Result<_, _>>()?;
    let vals: Vec<f32> = if header.contains("'<f4'") {
        data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    } else if header.contains("'<f8'") {
        data.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect()
    } else {
        return Err(format!("{}: unsupported dtype in {header}", path.display()).into());
    };
    if !fortran {
        return Ok(Tensor::from_vec(vals, shape, &Device::Cpu)?);
    }
    let rev: Vec<usize> = shape.iter().rev().copied().collect();
    let t = Tensor::from_vec(vals, rev, &Device::Cpu)?;
    let perm: Vec<usize> = (0..shape.len()).rev().collect();
    Ok(t.permute(perm)?.contiguous()?)
}

fn rel(a: &Tensor, b: &Tensor) -> f32 {
    let d = (a - b).unwrap().sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap().sqrt();
    let n = b.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap().sqrt();
    d / n.max(1e-12)
}

fn snr_db(got: &[f32], want: &[f32]) -> f64 {
    let n = got.len().min(want.len());
    let sig: f64 = want[..n].iter().map(|&x| (x as f64).powi(2)).sum();
    let err: f64 = got[..n].iter().zip(&want[..n]).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
    10.0 * (sig / err.max(1e-30)).log10()
}

fn verdict(ok: bool) -> &'static str {
    if ok { "ok" } else { "MISMATCH" }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = PathBuf::from(args.first().cloned().unwrap_or_else(|| "models/MOSS-SoundEffect-v2.0".into()));
    let refdir = PathBuf::from(args.get(1).cloned().unwrap_or_else(|| "reference/sfx".into()));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(refdir.join("meta.json"))?)?;

    let vs_device::Backend { device, dtype, name } = vs_device::try_pick()?;
    println!("device: {name}, {dtype:?}");
    let t0 = Instant::now();
    let mut sfx = SoundEffects::load(&model, &device, dtype)?;
    println!("loaded in {:.1} s · sample rate {} · VAE hop {} · latent frames {}", t0.elapsed().as_secs_f32(), sfx.sample_rate(), sfx.hop(), sfx.latent_len());
    let mut all_ok = true;

    // 1. tokens
    let full = meta["full_prompt"].as_str().unwrap();
    let ids = sfx.token_ids(full);
    let want_ids: Vec<u32> = meta["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let ok = ids == want_ids;
    all_ok &= ok;
    println!("tokens          {} ({} ids)", verdict(ok), ids.len());
    if !ok {
        println!("  rust: {ids:?}\n  ref:  {want_ids:?}");
    }

    // 2. prompt features
    let ctx_pos = sfx.text_context(full)?;
    let want_pos = read_npy(refdir.join("ctx_pos.npy"))?.to_device(&device)?;
    let n = want_pos.dim(0)?;
    let r = rel(&ctx_pos.narrow(0, 0, n)?, &want_pos);
    let ok = r < 0.03;
    all_ok &= ok;
    println!("prompt features {} (relative difference {r:.4})", verdict(ok));
    let ctx_neg = sfx.text_context("")?;

    // 3. first velocity from the reference noise
    let noise = read_npy(refdir.join("noise.npy"))?.to_device(&device)?;
    let ts: Vec<f64> = meta["timesteps"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let ctx = sfx.dit().embed_text(&Tensor::stack(&[&ctx_pos, &ctx_neg], 0)?)?;
    let x2 = Tensor::cat(&[&noise, &noise], 0)?;
    let v = sfx.dit().forward(&x2, ts[0], &ctx)?;
    for (i, name) in ["vel_pos0", "vel_neg0"].iter().enumerate() {
        let want = read_npy(refdir.join(format!("{name}.npy")))?.to_device(&device)?;
        let r = rel(&v.narrow(0, i, 1)?, &want);
        let ok = r < 0.05;
        all_ok &= ok;
        println!("velocity {}  {} (relative difference {r:.4})", if i == 0 { "cond  " } else { "uncond" }, verdict(ok));
    }

    // 4. VAE decode of the reference latents
    let latents = read_npy(refdir.join("latents.npy"))?.to_device(&device)?;
    let want_audio: Vec<f32> = read_npy(refdir.join("audio.npy"))?.to_vec1()?;
    let secs = meta["seconds"].as_f64().unwrap() as f32;
    let dec = sfx.decode(&latents, secs)?;
    let s = snr_db(&dec, &want_audio);
    let ok = s > 30.0;
    all_ok &= ok;
    println!("VAE decode      {} ({s:.1} dB SNR)", verdict(ok));

    // 5. whole run from the reference noise
    let mut req = SfxRequest::new(meta["prompt"].as_str().unwrap(), secs);
    req.steps = meta["steps"].as_u64().unwrap() as usize;
    req.cfg_scale = meta["cfg"].as_f64().unwrap() as f32;
    let t1 = Instant::now();
    let lat = sfx.denoise(&req, noise.clone(), &mut |_, _| true)?;
    let r = rel(&lat, &latents);
    let audio = sfx.decode(&lat, secs)?;
    let s = snr_db(&audio, &want_audio);
    println!("full run        latents relative difference {r:.4}, audio {s:.1} dB SNR ({:.1} s for {} steps)", t1.elapsed().as_secs_f32(), req.steps);
    println!("  (bf16 rounding grows over the steps; listen to both files, they should sound alike)");
    write_wav(&refdir.join("rust.wav"), &audio, sfx.sample_rate())?;
    println!("wrote {}", refdir.join("rust.wav").display());

    println!("{}", if all_ok { "SFX CHECKS PASSED" } else { "SOME CHECKS FAILED - send me this output" });
    Ok(())
}

fn write_wav(path: &std::path::Path, x: &[f32], rate: u32) -> std::io::Result<()> {
    let mut b = Vec::with_capacity(44 + x.len() * 2);
    let data = (x.len() * 2) as u32;
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for &s in x {
        b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(path, b)
}
