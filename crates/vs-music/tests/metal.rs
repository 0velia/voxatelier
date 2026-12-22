//! Small random ACE-Step parts on Metal against the CPU. No model files.
#![cfg(feature = "metal")]

use vs_device::testing::{compare, tensor, weights};
use vs_music::config::{AceConfig, VaeConfig};

fn config() -> AceConfig {
    serde_json::from_value(serde_json::json!({
        "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "rms_norm_eps": 1e-6, "rope_theta": 1e6, "sliding_window": 16,
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention"], "num_hidden_layers": 3,
        "num_lyric_encoder_hidden_layers": 2, "num_timbre_encoder_hidden_layers": 2, "text_hidden_dim": 32,
        "timbre_hidden_dim": 8, "in_channels": 24, "audio_acoustic_hidden_dim": 8, "patch_size": 2
    }))
    .unwrap()
}

#[test]
fn transformer() {
    let c = config();
    compare("DiT step", 1e-3, 0.1, |dev, dt| {
        let m = vs_music::dit::Dit::load(&c, weights(&[], dt, dev)).unwrap();
        let on = |n: &str, s: &[usize]| tensor(n, s).to_dtype(dt).unwrap().to_device(dev).unwrap();
        let cross = m.cross_cache(&on("cond", &[1, 40, 64])).unwrap();
        vec![m.forward(&on("x", &[1, 251, 8]), 0.7, &on("ctx", &[1, 251, 16]), &cross).unwrap()]
    });
}

#[test]
fn conditions() {
    let c = config();
    compare("lyrics, timbre and text", 1e-3, 0.1, |dev, dt| {
        let m = vs_music::cond::ConditionEncoder::load(&c, weights(&[], dt, dev)).unwrap();
        let on = |n: &str, s: &[usize]| tensor(n, s).to_dtype(dt).unwrap().to_device(dev).unwrap();
        vec![m.forward(&on("text", &[1, 30, 32]), &on("lyric", &[1, 90, 32]), &on("ref", &[1, 100, 8])).unwrap()]
    });
    compare("planner hints", 1e-3, 0.1, |dev, dt| {
        let m = vs_music::hints::Hints::load(&c, weights(&[], dt, dev)).unwrap();
        vec![m.forward(&(0..40).map(|i| i * 1571 % 64000).collect::<Vec<u32>>()).unwrap()]
    });
}

#[test]
fn oobleck_decoder() {
    let c = VaeConfig {
        audio_channels: 2,
        channel_multiples: vec![1, 2, 4],
        decoder_channels: 8,
        decoder_input_channels: 8,
        downsampling_ratios: vec![2, 6, 4],
        encoder_hidden_size: 8,
        sampling_rate: 48000,
    };
    let mut s = Vec::new();
    let mut conv = |p: String, o: usize, i: usize, k: usize, bias: usize| {
        s.push((format!("decoder.{p}.weight"), vec![o, i, k]));
        s.push((format!("decoder.{p}.bias"), vec![bias]));
    };
    let chans = [32usize, 16, 8, 8];
    conv("conv1".into(), 32, 8, 7, 32);
    for (i, k) in [4usize, 6, 2].into_iter().enumerate() {
        conv(format!("block.{i}.conv_t1"), chans[i], chans[i + 1], 2 * k, chans[i + 1]);
        for r in 1..4 {
            conv(format!("block.{i}.res_unit{r}.conv1"), chans[i + 1], chans[i + 1], 7, chans[i + 1]);
            conv(format!("block.{i}.res_unit{r}.conv2"), chans[i + 1], chans[i + 1], 1, chans[i + 1]);
        }
    }
    conv("conv2".into(), 2, 8, 7, 2);
    let mut snake = |p: String, c: usize| {
        s.push((format!("decoder.{p}.alpha"), vec![c]));
        s.push((format!("decoder.{p}.beta"), vec![c]));
    };
    for i in 0..3 {
        snake(format!("block.{i}.snake1"), chans[i]);
        for r in 1..4 {
            snake(format!("block.{i}.res_unit{r}.snake1"), chans[i + 1]);
            snake(format!("block.{i}.res_unit{r}.snake2"), chans[i + 1]);
        }
    }
    snake("snake1".into(), 8);
    // the VAE always runs in f32
    compare("VAE whole and in Metal-sized pieces", 1e-4, 1e-4, |dev, dt| {
        let m = vs_music::vae::Decoder::load(&c, weights(&s, dt, dev)).unwrap();
        let z = tensor("z", &[1, 8, 200]).to_device(dev).unwrap();
        vec![m.decode(&z).unwrap(), m.decode_chunked(&z, if dev.is_metal() { 64 } else { 256 }, 32).unwrap()]
    });
}
