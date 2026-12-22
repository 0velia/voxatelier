//! A small random VoxCPM2 on Metal against the CPU. No model files.
#![cfg(feature = "metal")]

use std::collections::HashMap;

use candle_core::Tensor;
use vs_device::testing::{compare, normal, tensor, weight, weights};
use vs_voxcpm::config::Config;
use vs_voxcpm::model::{Model, NoiseSource, Sampling};
use vs_voxcpm::vae::{AudioVae, Weights};

struct Fixed(usize);
impl NoiseSource for Fixed {
    fn normal(&mut self, n: usize) -> Vec<f32> {
        self.0 += 1;
        normal(&format!("noise{}", self.0), n)
    }
}

fn config() -> Config {
    serde_json::from_value(serde_json::json!({
        "lm_config": {"hidden_size": 64, "intermediate_size": 96, "max_position_embeddings": 32768,
            "num_attention_heads": 4, "num_hidden_layers": 3, "num_key_value_heads": 2, "rms_norm_eps": 1e-5,
            "kv_channels": 16, "vocab_size": 300, "use_mup": false, "scale_emb": 12, "scale_depth": 1.4,
            "rope_scaling": {"type": "longrope", "long_factor": vec![1.0; 8], "short_factor": vec![1.2; 8],
                "original_max_position_embeddings": 32768}},
        "patch_size": 4, "feat_dim": 8, "scalar_quantization_latent_dim": 16, "scalar_quantization_scale": 9,
        "residual_lm_num_layers": 2, "residual_lm_no_rope": true,
        "encoder_config": {"hidden_dim": 32, "ffn_dim": 48, "num_heads": 4, "num_layers": 2, "kv_channels": 8},
        "dit_config": {"hidden_dim": 32, "ffn_dim": 48, "num_heads": 4, "num_layers": 2, "kv_channels": 8},
        "audio_vae_config": {"encoder_dim": 8, "encoder_rates": [2, 5], "latent_dim": 8, "decoder_dim": 32,
            "decoder_rates": [5, 2, 2]}
    }))
    .unwrap()
}

#[test]
fn language_model_and_sampler() {
    let cfg = config();
    let t = 120;
    let tokens: Vec<u32> = (0..t as u32).map(|i| i * 7 % 300).collect();
    let audio: Vec<f32> = (0..t).map(|i| if i > 70 { 1.0 } else { 0.0 }).collect();
    let text: Vec<f32> = audio.iter().map(|a| 1.0 - a).collect();
    let feats = tensor("feats", &[t, 4, 8]);
    // rounding in the quantiser can jump a whole step, hence the wider bf16 limit
    compare("prefill", 1e-3, 0.2, |dev, dt| {
        let mut m = Model::load(&cfg, weights(&[], dt, dev)).unwrap();
        let (a, b) = m.prefill_for_check(&tokens, &text, &audio, &feats).unwrap();
        vec![a, b]
    });
    compare("one patch, 10 steps", 1e-3, 0.2, |dev, dt| {
        let mut m = Model::load(&cfg, weights(&[], dt, dev)).unwrap();
        let on = |t: Tensor| t.to_dtype(dt).unwrap().to_device(dev).unwrap();
        let (mu, cond) = (on(tensor("mu", &[1, 64])), on(tensor("cond", &[1, 8, 4])));
        vec![m.sample_patch(&mu, &cond, Sampling::default(), &mut Fixed(0)).unwrap()]
    });
    // CPU bf16 is 0.02 to 0.09 away from CPU f32 here, Metal bf16 about the same
    compare("generate 4 patches", 5e-3, 0.3, |dev, dt| {
        let mut m = Model::load(&cfg, weights(&[], dt, dev)).unwrap();
        vec![m.generate(&tokens, &text, &audio, &feats, 4, 4, Sampling::default(), &mut Fixed(0), &mut |_| true).unwrap().unwrap()]
    });
}

fn vae_weights(cfg: &vs_voxcpm::config::VaeConfig) -> HashMap<String, Tensor> {
    let mut w = HashMap::new();
    let mut add = |n: String, s: &[usize]| {
        let t = weight(&n, s);
        w.insert(n, t);
    };
    let conv = |add: &mut dyn FnMut(String, &[usize]), p: &str, o: usize, i: usize, k: usize| {
        add(format!("{p}.weight"), &[o, i, k]);
        add(format!("{p}.bias"), &[o]);
    };
    let res = |add: &mut dyn FnMut(String, &[usize]), p: &str, c: usize| {
        add(format!("{p}.block.0.alpha"), &[1, c, 1]);
        conv(add, &format!("{p}.block.1"), c, 1, 7);
        add(format!("{p}.block.2.alpha"), &[1, c, 1]);
        conv(add, &format!("{p}.block.3"), c, c, 1);
    };
    let mut d = cfg.encoder_dim;
    conv(&mut add, "encoder.block.0", d, 1, 7);
    for (i, &s) in cfg.encoder_rates.iter().enumerate() {
        let p = format!("encoder.block.{}.block", i + 1);
        (0..3).for_each(|j| res(&mut add, &format!("{p}.{j}"), d));
        add(format!("{p}.3.alpha"), &[1, d, 1]);
        conv(&mut add, &format!("{p}.4"), 2 * d, d, 2 * s);
        d *= 2;
    }
    conv(&mut add, "encoder.fc_mu", cfg.latent_dim, d, 3);
    let mut c = cfg.decoder_dim;
    conv(&mut add, "decoder.model.0", cfg.latent_dim, 1, 7);
    conv(&mut add, "decoder.model.1", c, cfg.latent_dim, 1);
    for (i, &s) in cfg.decoder_rates.iter().enumerate() {
        let i = i + 2;
        let p = format!("decoder.model.{i}.block");
        add(format!("{p}.0.alpha"), &[1, c, 1]);
        add(format!("{p}.1.weight"), &[c, c / 2, 2 * s]);
        add(format!("{p}.1.bias"), &[c / 2]);
        (2..5).for_each(|j| res(&mut add, &format!("{p}.{j}"), c / 2));
        add(format!("decoder.sr_cond_model.{i}.scale_embed.weight"), &[4, c]);
        add(format!("decoder.sr_cond_model.{i}.bias_embed.weight"), &[4, c]);
        c /= 2;
    }
    let n = cfg.decoder_rates.len() + 2;
    add(format!("decoder.model.{n}.alpha"), &[1, c, 1]);
    conv(&mut add, &format!("decoder.model.{}", n + 1), 1, c, 7);
    w
}

#[test]
fn audio_vae() {
    let cfg = config().vae();
    let w = vae_weights(&cfg);
    // The VAE always runs in f32. These random weights amplify rounding: on the
    // CPU alone, changing the input by 1e-7 changes the output by 1.2e-4.
    compare("VAE encode, decode, chunked", 5e-4, 5e-4, |dev, _| {
        let map = w.iter().map(|(k, v)| (k.clone(), v.to_device(dev).unwrap())).collect();
        let vae = AudioVae::load(&cfg, &Weights::from_map(map)).unwrap();
        let x = tensor("audio", &[1, 1, 2000]).to_device(dev).unwrap();
        let z = tensor("latents", &[1, 8, 230]).to_device(dev).unwrap();
        vec![vae.encode(&x).unwrap(), vae.decode(&z).unwrap(), vae.decode_chunked(&z, 100).unwrap()]
    });
}
