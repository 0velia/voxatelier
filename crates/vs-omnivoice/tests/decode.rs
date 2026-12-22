//! End-to-end decoding on a tiny randomly initialised model (no weights needed).

use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use vs_omnivoice::maskgit::{decode, ChunkPrompt, DecodeConfig, Rng};
use vs_omnivoice::{OmniVoiceConfig, OmniVoiceLm};

const MASK: u32 = 12;
const K: usize = 3;

fn tiny() -> OmniVoiceLm {
    let cfg: OmniVoiceConfig = serde_json::from_str(
        r#"{"audio_mask_id":12,"audio_vocab_size":13,"num_audio_codebook":3,
      "llm_config":{"hidden_size":32,"intermediate_size":48,"num_hidden_layers":2,"num_attention_heads":4,
      "num_key_value_heads":2,"head_dim":8,"rms_norm_eps":1e-6,"vocab_size":50,"rope_parameters":{"rope_theta":10000}}}"#,
    )
    .unwrap();
    let vm = VarMap::new();
    OmniVoiceLm::load(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap()
}

fn run(lm: &OmniVoiceLm, refc: &[Vec<u32>], cfg: &DecodeConfig, seed: u64) -> Vec<Vec<u32>> {
    let prompt = ChunkPrompt {
        text_ids: &[1, 2, 3, 4],
        ref_codes: refc,
        target_len: 9,
    };
    decode(
        lm,
        &prompt,
        cfg,
        MASK,
        K,
        &mut Rng::new(seed),
        &mut |_, _| true,
    )
    .unwrap()
    .unwrap()
}

#[test]
fn fills_every_slot() {
    let lm = tiny();
    for refc in [
        vec![],
        vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8], vec![9, 10, 11, 0]],
    ] {
        let codes = run(&lm, &refc, &DecodeConfig::default(), 1);
        assert_eq!(codes.len(), K);
        assert!(codes.iter().all(|r| r.len() == 9));
        assert!(
            codes.iter().flatten().all(|&c| c < MASK),
            "mask left in {codes:?}"
        );
    }
}

#[test]
fn greedy_is_deterministic_and_seeds_are_reproducible() {
    let lm = tiny();
    let g = DecodeConfig::greedy();
    assert_eq!(run(&lm, &[], &g, 1), run(&lm, &[], &g, 99));
    let s = DecodeConfig {
        class_temperature: 1.0,
        ..DecodeConfig::default()
    };
    assert_eq!(run(&lm, &[], &s, 7), run(&lm, &[], &s, 7));
}

#[test]
fn no_guidance_path_works() {
    let lm = tiny();
    let cfg = DecodeConfig {
        guidance_scale: 0.0,
        num_step: 4,
        ..DecodeConfig::greedy()
    };
    assert!(run(&lm, &[], &cfg, 0).iter().flatten().all(|&c| c < MASK));
}

#[test]
fn cancellation_stops_early() {
    let lm = tiny();
    let prompt = ChunkPrompt {
        text_ids: &[1, 2],
        ref_codes: &[],
        target_len: 5,
    };
    let mut calls = 0;
    let out = decode(
        &lm,
        &prompt,
        &DecodeConfig::default(),
        MASK,
        K,
        &mut Rng::new(0),
        &mut |_, _| {
            calls += 1;
            calls < 3
        },
    )
    .unwrap();
    assert!(out.is_none());
    assert_eq!(calls, 3);
}
