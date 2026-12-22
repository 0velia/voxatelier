//! Compare the DiT and the VAE decoder with NumPy references on tiny random
//! weights (tools/make_sfx_tiny_reference.py).

use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use vs_sfx::config::DitConfig;

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    (a - b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap()
}

#[test]
fn dit_matches_numpy() {
    let dev = Device::Cpu;
    let cfg: DitConfig = serde_json::from_str(&std::fs::read_to_string(data("tiny_dit.json")).unwrap()).unwrap();
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[data("tiny_dit.safetensors")], DType::F32, &dev).unwrap() };
    let dit = vs_sfx::dit::Dit::load(cfg, vb).unwrap();
    let lat = Tensor::read_npy(data("tiny_dit_latents.npy")).unwrap();
    let ctx = Tensor::read_npy(data("tiny_dit_ctx.npy")).unwrap();
    let want = Tensor::read_npy(data("tiny_dit_out.npy")).unwrap();
    let t: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(data("tiny_dit_t.json")).unwrap()).unwrap();
    let ctx = dit.embed_text(&ctx).unwrap();
    let got = dit.forward(&lat, t["timestep"].as_f64().unwrap(), &ctx).unwrap();
    assert_eq!(got.dims(), want.dims());
    let d = max_diff(&got, &want);
    assert!(d < 1e-4, "max diff {d}");
}

#[test]
fn vae_matches_numpy() {
    let dev = Device::Cpu;
    let w = vs_sfx::vae::Weights::load(&data("tiny_vae.safetensors"), &dev).unwrap();
    let vae = vs_sfx::vae::VaeDecoder::load(&w).unwrap();
    assert_eq!(vae.hop, 6);
    assert_eq!(vae.latent_dim, 6);
    let z = Tensor::read_npy(data("tiny_vae_z.npy")).unwrap();
    let want = Tensor::read_npy(data("tiny_vae_out.npy")).unwrap();
    let got = vae.decode(&z).unwrap();
    assert_eq!(got.dims(), want.dims());
    let d = max_diff(&got, &want);
    assert!(d < 1e-4, "max diff {d}");
}

#[test]
fn vae_chunked_equals_whole() {
    let dev = Device::Cpu;
    let w = vs_sfx::vae::Weights::load(&data("tiny_vae.safetensors"), &dev).unwrap();
    let vae = vs_sfx::vae::VaeDecoder::load(&w).unwrap();
    let z = Tensor::randn(0f32, 1.0, (1, vae.latent_dim, 157), &dev).unwrap();
    let whole = vae.decode(&z).unwrap();
    for chunk in [7, 20, 64] {
        let got = vae.decode_chunked(&z, chunk).unwrap();
        assert_eq!(got.dims(), whole.dims());
        let d = max_diff(&got, &whole);
        assert!(d < 1e-5, "chunk {chunk}: max diff {d}");
    }
}

/// The same references on Metal: f32, and bf16 for the DiT as the app runs it.
#[cfg(feature = "metal")]
#[test]
fn metal_matches_numpy() {
    use vs_device::testing::rel_diff;
    let dev = vs_device::try_pick().unwrap().device;
    assert!(dev.is_metal());
    let npy = |n: &str| Tensor::read_npy(data(n)).unwrap();
    let on = |n: &str| npy(n).to_device(&dev).unwrap();
    let cfg: DitConfig = serde_json::from_str(&std::fs::read_to_string(data("tiny_dit.json")).unwrap()).unwrap();
    let t: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(data("tiny_dit_t.json")).unwrap()).unwrap();
    for (dt, tol) in [(DType::F32, 1e-4), (DType::BF16, 0.1)] {
        let vb = unsafe { vs_device::load_weights(&[data("tiny_dit.safetensors")], dt, &dev).unwrap() };
        let dit = vs_sfx::dit::Dit::load(cfg.clone(), vb).unwrap();
        let ctx = dit.embed_text(&on("tiny_dit_ctx.npy")).unwrap();
        let got = dit.forward(&on("tiny_dit_latents.npy"), t["timestep"].as_f64().unwrap(), &ctx).unwrap();
        let d = rel_diff(&got, &npy("tiny_dit_out.npy"));
        println!("DiT {dt:?}: {d:.1e}");
        assert!(d < tol, "DiT {dt:?}: {d}");
    }
    let w = vs_sfx::vae::Weights::load(&data("tiny_vae.safetensors"), &dev).unwrap();
    let vae = vs_sfx::vae::VaeDecoder::load(&w).unwrap();
    let d = rel_diff(&vae.decode(&on("tiny_vae_z.npy")).unwrap(), &npy("tiny_vae_out.npy"));
    println!("VAE: {d:.1e}");
    assert!(d < 1e-4, "VAE {d}");
}

/// The fused Metal path (heads of 32 and wider) against the plain CPU path, on random weights.
#[cfg(feature = "metal")]
#[test]
fn metal_fast_path_matches_cpu() {
    use vs_device::testing::rel_diff;
    let gpu = vs_device::try_pick().unwrap().device;
    let mut j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(data("tiny_dit.json")).unwrap()).unwrap();
    let heads = 3;
    j["dim"] = (heads * 32).into();
    j["num_heads"] = heads.into();
    let cfg: DitConfig = serde_json::from_value(j).unwrap();
    assert_eq!(cfg.head_dim(), 32);
    let vars = candle_nn::VarMap::new();
    let cpu = vs_sfx::dit::Dit::load(cfg.clone(), VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu)).unwrap();
    let file = std::env::temp_dir().join(format!("vs-sfx-fast-{}.safetensors", std::process::id()));
    vars.save(&file).unwrap();
    let x = Tensor::randn(0f32, 1.0, (2, cfg.in_dim, 50 * cfg.patch()), &Device::Cpu).unwrap();
    let ctx = Tensor::randn(0f32, 1.0, (2, 17, cfg.text_dim), &Device::Cpu).unwrap();
    let want = cpu.forward(&x, 640.0, &cpu.embed_text(&ctx).unwrap()).unwrap();
    for (dt, tol) in [(DType::F32, 1e-4), (DType::BF16, 0.1)] {
        let dit = vs_sfx::dit::Dit::load(cfg.clone(), unsafe { vs_device::load_weights(&[&file], dt, &gpu).unwrap() }).unwrap();
        let ctx = dit.embed_text(&ctx.to_device(&gpu).unwrap()).unwrap();
        let d = rel_diff(&dit.forward(&x.to_device(&gpu).unwrap(), 640.0, &ctx).unwrap(), &want);
        println!("fast DiT {dt:?}: {d:.1e}");
        assert!(d < tol, "fast DiT {dt:?}: {d}");
    }
    std::fs::remove_file(&file).unwrap();
}
