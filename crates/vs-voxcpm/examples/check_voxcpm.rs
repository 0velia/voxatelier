//! Compare the Rust VoxCPM2 with the official code's outputs
//! (tools/dump_voxcpm_reference.py) and write reference/voxcpm/rust.wav.
//!
//!     cargo run --release -p vs-voxcpm --features cuda --example check_voxcpm

use std::path::PathBuf;
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use vs_voxcpm::{Options, Voice, VoxCpm};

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

fn npy_vec(p: PathBuf) -> Vec<f32> {
    read_npy(p).unwrap().flatten_all().unwrap().to_vec1().unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let refdir = PathBuf::from("reference/voxcpm");
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(refdir.join("meta.json"))?)?;
    let dir = std::env::var("VSRS_VOXCPM_MODEL").map(PathBuf::from).ok().or_else(vs_voxcpm::find_model_dir).ok_or("model folder not found (set VSRS_VOXCPM_MODEL)")?;
    let vs_device::Backend { device, dtype, name } = vs_device::pick(true);
    println!("device: {name}, {dtype:?}");
    let t0 = Instant::now();
    let mut m = VoxCpm::load(&dir, &device, dtype)?;
    println!("loaded in {:.1} s", t0.elapsed().as_secs_f32());
    let mut ok = true;

    // tokens
    let text = meta["text"].as_str().unwrap();
    let want: Vec<u32> = meta["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let got = m.tokenizer.encode(text);
    let good = got == want;
    ok &= good;
    println!("tokens          {} ({} ids)", verdict(good), got.len());

    // VAE encoder
    let ref16 = npy_vec(refdir.join("ref16k.npy"));
    for (name, left, file) in [("reference", false, "ref_feat.npy"), ("prompt", true, "prompt_feat.npy")] {
        let got = m.encode_16k(&ref16, left)?.to_device(&Device::Cpu)?;
        let want = read_npy(refdir.join(file))?;
        let good = got.dims() == want.dims() && rel(&got, &want) < 0.02;
        ok &= good;
        let r = if got.dims() == want.dims() { rel(&got, &want) } else { f32::NAN };
        println!("encode {name:<9} {} (relative difference {r:.4}, {:?})", verdict(good), got.dims());
    }

    // layout (from the official encodings)
    let ref_text = meta["ref_text"].as_str().unwrap_or("");
    let voice = Voice {
        reference: Some(read_npy(refdir.join("ref_feat.npy"))?.to_device(&device)?),
        prompt: if ref_text.is_empty() { None } else { Some((ref_text.to_string(), read_npy(refdir.join("prompt_feat.npy"))?.to_device(&device)?)) },
    };
    let (tokens, tm, am, feats, _) = m.layout(&vs_voxcpm::clean_text(text), &voice)?;
    let in_tokens: Vec<u32> = {
        let b = std::fs::read(refdir.join("in_tokens.npy"))?;
        let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
        b[10 + hl..].chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect()
    };
    let good = tokens == in_tokens && tm == npy_vec(refdir.join("in_text_mask.npy")) && am == npy_vec(refdir.join("in_audio_mask.npy"));
    ok &= good;
    println!("layout          {} ({} positions)", verdict(good), tokens.len());
    let in_feats = read_npy(refdir.join("in_feats.npy"))?;
    let good = rel(&feats.to_device(&Device::Cpu)?, &in_feats) < 0.01;
    ok &= good;
    println!("layout feats    {}", verdict(good));

    // local encoder + prefill on the official inputs
    let le = m.model.encode_patches(&in_feats.to_device(&device)?.unsqueeze(0)?)?.squeeze(0)?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let r = rel(&le, &read_npy(refdir.join("loc_enc.npy"))?);
    ok &= r < 0.05;
    println!("local encoder   {} (relative difference {r:.4})", verdict(r < 0.05));
    let (enc, res) = m.model.prefill_for_check(&in_tokens, &tm, &am, &in_feats.to_device(&device)?)?;
    for (name, t, file) in [("prefill LM", enc, "prefill_enc.npy"), ("residual LM", res, "prefill_res.npy")] {
        let t = t.squeeze(0)?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        let r = rel(&t, &read_npy(refdir.join(file))?);
        ok &= r < 0.1;
        println!("{name:<15} {} (relative difference {r:.4})", verdict(r < 0.1));
    }

    // one DiT velocity call
    let ld = |n: &str| -> Result<Tensor, Box<dyn std::error::Error>> { Ok(read_npy(refdir.join(format!("vel_{n}.npy")))?.to_device(&device)?.to_dtype(dtype)?) };
    let ts = npy_vec(refdir.join("vel_t.npy")).iter().map(|&x| x as f64).collect::<Vec<_>>();
    let dts = npy_vec(refdir.join("vel_dt.npy")).iter().map(|&x| x as f64).collect::<Vec<_>>();
    let v = m.model.dit_velocity(&ld("x")?, &ld("mu")?, &ts, &ld("cond")?, &dts)?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let r = rel(&v, &read_npy(refdir.join("vel_out.npy"))?);
    ok &= r < 0.1;
    println!("DiT velocity    {} (relative difference {r:.4})", verdict(r < 0.1));

    // VAE decoder on the official latents
    let z = read_npy(refdir.join("dec_in.npy"))?.to_device(&device)?;
    let got: Vec<f32> = m.vae.decode_chunked(&z, 100)?.flatten_all()?.to_vec1()?;
    let want = npy_vec(refdir.join("dec_out.npy"));
    let s = snr_db(&got, &want);
    let good = s > 30.0 && got.len() == want.len();
    ok &= good;
    println!("VAE decode      {} ({s:.1} dB SNR)", verdict(good));

    // full run with our own encodings
    let own = m.prepare_voice(&ref16, 16000, ref_text)?;
    let t0 = Instant::now();
    let opt = Options { seed: meta["seed"].as_u64().unwrap_or(0), retries: 1, ..Default::default() };
    let audio = m.generate(text, &own, opt, &mut |_| true)?;
    let secs = audio.len() as f32 / m.sample_rate() as f32;
    let el = t0.elapsed().as_secs_f32();
    let want_secs = npy_vec(refdir.join("audio.npy")).len() as f32 / m.sample_rate() as f32;
    println!("full run        {secs:.2} s of audio in {el:.1} s (official: {want_secs:.2} s); listen to both files");
    write_wav(&refdir.join("rust.wav"), &audio, m.sample_rate())?;
    println!("wrote {}", refdir.join("rust.wav").display());
    if ok {
        println!("VOXCPM CHECKS PASSED");
        Ok(())
    } else {
        Err("some checks did not match".into())
    }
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
