//! Small random OmniVoice parts on Metal against the CPU. No model files.
#![cfg(feature = "metal")]

use candle_core::{DType, Device, Tensor};
use vs_device::testing::{compare, normal, weights};
use vs_omnivoice::codec::{CodecConfig, CodecDecoder, CodecEncoder, EncoderConfig};
use vs_omnivoice::{OmniVoiceConfig, OmniVoiceLm};

#[test]
fn language_model() {
    let cfg: OmniVoiceConfig = serde_json::from_str(
        r#"{"audio_mask_id":12,"audio_vocab_size":13,"num_audio_codebook":3,
      "llm_config":{"hidden_size":64,"intermediate_size":96,"num_hidden_layers":3,"num_attention_heads":4,
      "num_key_value_heads":2,"head_dim":16,"rms_norm_eps":1e-6,"vocab_size":50,"rope_parameters":{"rope_theta":10000}}}"#,
    )
    .unwrap();
    compare("logits", 1e-3, 0.1, |dev, dt| {
        let m = OmniVoiceLm::load(&cfg, weights(&[], dt, dev)).unwrap();
        let audio = Tensor::from_vec((0..3 * 80).map(|i| i * 5 % 13).collect::<Vec<u32>>(), (3, 80), dev).unwrap();
        vec![m.audio_logits(&(0..20).collect::<Vec<u32>>(), &audio, 50).unwrap()]
    });
}

#[test]
fn codec() {
    let c: CodecConfig = serde_json::from_value(serde_json::json!({
        "sample_rate": 24000, "codebook_size": 64, "codebook_dim": 8, "target_bandwidths": [0.45],
        "acoustic_model_config": {"hidden_size": 16, "decoder_hidden_size": 64, "encoder_hidden_size": 4,
            "upsampling_ratios": [8, 5, 4, 2, 3], "downsampling_ratios": [8, 5, 4, 2, 3]},
        "semantic_model_config": {"hidden_size": 32}
    }))
    .unwrap();
    let e = || -> EncoderConfig {
        serde_json::from_value(serde_json::json!({
            "sample_rate": 24000, "semantic_sample_rate": 16000, "downsample_factor": 320, "strides": [1, 1],
            "block_dilations": [1, 1], "semantic_model_config": {"hidden_size": 32, "intermediate_size": 48,
                "num_attention_heads": 4, "num_hidden_layers": 2, "conv_dim": [16, 16, 16, 16, 16, 16, 16],
                "conv_kernel": [10, 3, 3, 3, 3, 2, 2], "conv_stride": [5, 2, 2, 2, 2, 2, 2],
                "num_conv_pos_embeddings": 16, "num_conv_pos_embedding_groups": 4, "layer_norm_eps": 1e-5}
        }))
        .unwrap()
    };
    let k = c.num_quantizers();
    let codes: Vec<Vec<u32>> = (0..k as u32).map(|r| (0..60).map(|i| (i * 11 + r) % 64).collect()).collect();
    let wav: Vec<f32> = normal("speech", 48000).iter().map(|x| x * 0.1).collect();
    // the app always runs OmniVoice in f32
    compare("codec decode, encode", 1e-3, 1e-3, |dev, _| {
        let vb = weights(&[("semantic_model.encoder.pos_conv_embed.conv.weight_g".into(), vec![1, 1, 16]), ("semantic_model.encoder.pos_conv_embed.conv.weight_v".into(), vec![32, 8, 16])], DType::F32, dev);
        let dec = CodecDecoder::load(c.clone(), vb.clone()).unwrap().decode(&codes).unwrap();
        let emb = CodecEncoder::load(&c, e(), vb).unwrap().embeddings(&wav).unwrap();
        vec![Tensor::new(dec, &Device::Cpu).unwrap(), emb]
    });
}
