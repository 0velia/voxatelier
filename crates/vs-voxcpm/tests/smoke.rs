//! Smoke test on a tiny random model (tools/make_voxcpm_tiny.py) when
//! VSRS_VOXCPM_TINY points at it: every voice mode runs and shapes line up.

use candle_core::{DType, Device};
use vs_voxcpm::{Options, VoxCpm};

#[test]
fn tiny_model_runs() {
    let Ok(dir) = std::env::var("VSRS_VOXCPM_TINY") else {
        eprintln!("VSRS_VOXCPM_TINY not set; skipped");
        return;
    };
    let mut m = VoxCpm::load(std::path::Path::new(&dir), &Device::Cpu, DType::F32).unwrap();
    let rate = 24000;
    let audio: Vec<f32> = (0..rate * 2).map(|i| (i as f32 * 0.03).sin() * 0.3).collect();
    let ref_only = m.prepare_voice(&audio, rate as u32, "").unwrap();
    let full = m.prepare_voice(&audio, rate as u32, "Halo semuanya.").unwrap();
    let r = ref_only.reference.as_ref().unwrap();
    assert_eq!(r.dims()[1..], [4, 8]);
    // 2 s at 16 kHz = 32000 samples -> padded to a multiple of 4*4=16 -> 8000 frames / 4 = 2000 patches
    assert_eq!(r.dims()[0], 2000);
    let opt = Options { retries: 1, ..Default::default() };
    for v in [vs_voxcpm::Voice::default(), ref_only, full] {
        let out = m.generate("Selamat pagi.", &v, opt, &mut |_| true).unwrap();
        assert!(!out.is_empty());
        assert_eq!(out.len() % (4 * 4), 0, "{}", out.len());
        assert!(out.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn tiny_engine_runs() {
    use vs_engine::{Audio, GenerateRequest, TtsEngine, VoiceMode};
    let Ok(dir) = std::env::var("VSRS_VOXCPM_TINY") else { return };
    let m = VoxCpm::load(std::path::Path::new(&dir), &Device::Cpu, DType::F32).unwrap();
    let e = vs_voxcpm::VoxCpmEngine::new(m);
    let audio = Audio::new((0..32000).map(|i| (i as f32 * 0.02).sin() * 0.2).collect(), 16000);
    let p = e.create_voice(&audio, "Halo.").unwrap();
    let mut req = GenerateRequest::new("Satu. [pause 0.5s] Dua tiga.");
    req.voice = VoiceMode::Clone { prompt: p };
    req.style = Some("whisper".into());
    req.speed = Some(1.2);
    req.seed = Some(3);
    let out = e.generate(&req, &mut |_| true).unwrap();
    assert_eq!(out.sample_rate, 48000);
    // the [pause 0.5s] alone is 0.5 s, shortened by the 1.2x speed
    assert!(out.samples.len() > 48000 * 2 / 5, "{}", out.samples.len());
}
