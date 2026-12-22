//! Compare with the transformers library on tiny random weights
//! (tools/make_whisper_tiny_reference.py).

use std::collections::HashMap;
use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use vs_whisper::{mel, Whisper};

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

fn load(name: &str) -> HashMap<String, Tensor> {
    candle_core::safetensors::load(data(name), &Device::Cpu).unwrap()
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims());
    (a - b).unwrap().abs().unwrap().flatten_all().unwrap().max(0).unwrap().to_scalar::<f32>().unwrap()
}

#[test]
fn model_matches_transformers() {
    let cfg = serde_json::from_str(&std::fs::read_to_string(data("tiny.json")).unwrap()).unwrap();
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[data("tiny.safetensors")], DType::F32, &Device::Cpu).unwrap() };
    let (m, io) = (Whisper::load(cfg, vb).unwrap(), load("tiny_io.safetensors"));
    let heard = m.encode(&io["mel"]).unwrap();
    let d = max_diff(&heard, &io["heard"]);
    assert!(d < 1e-4, "encoder: {d}");

    // all at once, and in steps as when writing
    let ids: Vec<u32> = io["ids"].to_vec1().unwrap();
    let whole = m.decode(&ids, &mut m.start(&heard).unwrap()).unwrap();
    let mut s = m.start(&heard).unwrap();
    let steps: Vec<Tensor> = [&ids[..1], &ids[1..4], &ids[4..5], &ids[5..]].iter().map(|i| m.decode(i, &mut s).unwrap()).collect();
    for (name, got) in [("whole", whole), ("steps", Tensor::cat(&steps, 0).unwrap())] {
        let d = max_diff(&got, &io["logits"]);
        assert!(d < 1e-4, "decoder, {name}: {d}");
    }
}

#[test]
fn mel_matches_transformers() {
    let io = load("mel.safetensors");
    let got = mel::log_mel(&io["sound"].to_vec1::<f32>().unwrap(), 128);
    let want: Vec<f32> = io["mel"].to_vec1().unwrap();
    assert_eq!(got.len(), 128 * mel::FRAMES);
    let d = got.iter().step_by(41).zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(d < 1e-3, "{d}");
}
