//! Compare the Rust ACE-Step 1.5 with the official code's outputs
//! (tools/dump_music_reference.py) and write reference/music/rust.wav.
//!
//!     cargo run --release -p vs-music --features cuda --example check_music

use std::path::PathBuf;
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use vs_music::{Music, MusicRequest};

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



fn ids(p: PathBuf) -> Vec<u32> {
    let b = std::fs::read(p).unwrap();
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    b[10 + hl..].chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect()
}

fn cpu(t: &Tensor) -> Tensor {
    t.to_dtype(DType::F32).unwrap().to_device(&Device::Cpu).unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rd = PathBuf::from("reference/music");
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(rd.join("meta.json"))?)?;
    let dir = std::env::var("VSRS_MUSIC_MODEL").map(PathBuf::from).ok().or_else(vs_music::find_model_dir).ok_or("model folder not found (set VSRS_MUSIC_MODEL)")?;
    let vs_device::Backend { device, dtype, name } = vs_device::pick(true);
    println!("device: {name}, {dtype:?}");
    let t0 = Instant::now();
    let mut m = Music::load(&dir, &device, dtype)?;
    m.free_text_encoder = false;
    println!("loaded in {:.1} s", t0.elapsed().as_secs_f32());
    let mut ok = true;
    let mut req = MusicRequest::new(meta["caption"].as_str().unwrap(), meta["seconds"].as_f64().unwrap() as f32);
    req.lyrics = meta["lyrics"].as_str().unwrap().to_string();
    if req.lyrics == vs_music::INSTRUMENTAL {
        req.lyrics.clear();
    }
    req.language = meta["language"].as_str().unwrap().to_string();
    req.dcw = meta["dcw"].as_bool().unwrap_or(false);
    let p = m.prepare(&req)?;
    let good = p.text_ids == ids(rd.join("text_ids.npy")) && p.lyric_ids == ids(rd.join("lyric_ids.npy"));
    ok &= good;
    println!("tokens          {} ({} + {} ids)", verdict(good), p.text_ids.len(), p.lyric_ids.len());
    let r = rel(&cpu(&p.encoder.squeeze(0)?), &read_npy(rd.join("enc.npy"))?.squeeze(0)?);
    ok &= r < 0.05;
    println!("conditions      {} (relative difference {r:.4})", verdict(r < 0.05));
    let r = rel(&cpu(&p.context), &read_npy(rd.join("ctx.npy"))?);
    ok &= r < 0.01;
    println!("context         {} (relative difference {r:.4})", verdict(r < 0.01));

    let enc = read_npy(rd.join("enc.npy"))?.to_device(&device)?.to_dtype(dtype)?;
    let cross = m.core()?.dit.cross_cache(&enc)?;
    let x = read_npy(rd.join("vel_x.npy"))?.to_device(&device)?.to_dtype(dtype)?;
    let ctx = read_npy(rd.join("ctx.npy"))?.to_device(&device)?.to_dtype(dtype)?;
    let v = m.core()?.dit.forward(&x, meta["vel_t"].as_f64().unwrap(), &ctx, &cross)?;
    let r = rel(&cpu(&v), &read_npy(rd.join("vel_out.npy"))?);
    ok &= r < 0.05;
    println!("DiT velocity    {} (relative difference {r:.4})", verdict(r < 0.05));

    let pr = vs_music::Prepared { text_ids: vec![], lyric_ids: vec![], encoder: enc, context: ctx, frames: p.frames };
    let noise = read_npy(rd.join("noise.npy"))?.to_device(&device)?;
    let t0 = Instant::now();
    let lat = m.denoise(&pr, noise, &req, &mut |_, _| true)?;
    let el = t0.elapsed().as_secs_f32();
    let r = rel(&cpu(&lat), &read_npy(rd.join("latents.npy"))?);
    println!("8 steps         relative difference {r:.4} ({el:.1} s)");
    ok &= r < 0.15;

    drop(lat);
    drop(pr);
    let t0 = Instant::now();
    req.seed = meta["seed"].as_u64().unwrap_or(0);
    let audio = m.generate(&mut req, &mut |_, _, _| true)?;
    println!("full run        {:.1} s of music in {:.1} s", audio[0].len() as f32 / 48000.0, t0.elapsed().as_secs_f32());
    write_wav(&rd.join("rust.wav"), &audio, 48000)?;
    println!("wrote {}", rd.join("rust.wav").display());
    let want = read_npy(rd.join("audio.npy"))?;
    let z = read_npy(rd.join("latents.npy"))?.to_device(&device)?;
    let got = m.decode(&z, 1e9)?;
    let w0: Vec<f32> = want.get(0)?.to_vec1()?;
    let s = snr_db(&got[0], &w0);
    ok &= s > 30.0;
    println!("VAE decode      {} ({s:.1} dB SNR)", verdict(s > 30.0));

    if ok {
        println!("MUSIC CHECKS PASSED");
        Ok(())
    } else {
        Err("some checks did not match".into())
    }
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
