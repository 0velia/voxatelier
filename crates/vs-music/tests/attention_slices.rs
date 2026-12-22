//! Long music slices the attention; the result must match doing it in one go.
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use std::sync::atomic::Ordering;
use vs_music::config::AceConfig;
use vs_music::layers::{rope_tables, sliding_mask, Attention, ATT_BUDGET};

#[test]
fn sliced_attention_equals_whole() {
    let c: AceConfig = serde_json::from_value(serde_json::json!({
        "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "rms_norm_eps": 1e-6, "rope_theta": 1e6, "layer_types": ["sliding_attention"],
        "sliding_window": 8, "num_hidden_layers": 1, "num_lyric_encoder_hidden_layers": 1,
        "num_timbre_encoder_hidden_layers": 1, "text_hidden_dim": 32, "timbre_hidden_dim": 8,
        "in_channels": 16, "audio_acoustic_hidden_dim": 8, "patch_size": 2
    }))
    .unwrap();
    let dev = Device::Cpu;
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
    let a = Attention::load(&c, 64, vb).unwrap();
    let t = 300;
    let x = Tensor::randn(0f32, 1.0, (1, t, 64), &dev).unwrap();
    let rope = rope_tables(16, 1e6, t, DType::F32, &dev).unwrap();
    let mask = sliding_mask(t, 8, &dev).unwrap();
    for m in [None, Some(&mask)] {
        ATT_BUDGET.store(usize::MAX / 2, Ordering::Relaxed);
        let whole = a.forward(&x, Some(&rope), m, None).unwrap();
        ATT_BUDGET.store(4 * 64 * t, Ordering::Relaxed); // 64-row slices
        let sliced = a.forward(&x, Some(&rope), m, None).unwrap();
        let d = (whole - sliced).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(d < 1e-5, "difference {d}");
    }
}
