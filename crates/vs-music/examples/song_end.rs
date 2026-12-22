//! Why does a song end in silence? Decodes one song's latents in two
//! piece sizes, and makes the same song without the planner.
//!
//!     song_end "caption" SECONDS SEED
use vs_music::{find_model_dir, Music, MusicRequest, NoiseSource, Rng};

/// Level of each of the last 16 half seconds.
fn tail(a: &[Vec<f32>]) -> String {
    let n = a[0].len();
    (0..16).map(|i| {
        let part = &a[0][n - (16 - i) * 24000..n - (15 - i) * 24000];
        format!("{:.4} ", (part.iter().map(|x| x * x).sum::<f32>() / 24000.0).sqrt())
    }).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let vs_device::Backend { device, dtype, .. } = vs_device::try_pick()?;
    let mut m = Music::load(&find_model_dir().ok_or("no model")?, &device, dtype)?;
    for planner in [true, false] {
        let mut req = MusicRequest::new(&a[0], a[1].parse()?);
        req.seed = a[2].parse()?;
        req.planner = planner;
        if planner {
            m.plan(&mut req, &mut |_, _, _| true)?;
            vs_device::release_memory();
            println!("last 60 planned codes (5 a second): {:?}", &req.codes.as_ref().unwrap()[req.codes.as_ref().unwrap().len() - 60..]);
        }
        let p = m.prepare(&req)?;
        let noise = candle_core::Tensor::from_vec(Rng::new(req.seed).normal(p.frames * 64), (1, p.frames, 64), &device)?;
        let lat = m.denoise(&p, noise, &req, &mut |_, _| true)?;
        println!("planner {planner}, app's decoding: {}", tail(&m.decode(&lat, req.seconds)?));
        if planner {
            let z = lat.transpose(1, 2)?.contiguous()?;
            for chunk in [32, 64] {
                vs_device::release_memory();
                let y = m.vae.decode_chunked(&z, chunk, 32)?.squeeze(0)?.to_vec2::<f32>()?;
                println!("planner true, pieces of {chunk}:    {}", tail(&y));
            }
        }
    }
    Ok(())
}
