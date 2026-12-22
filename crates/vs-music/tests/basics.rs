use candle_core::{Device, Tensor};

#[test]
fn schedule_matches_reference_table() {
    let s = vs_music::schedule(8, 3.0);
    let want = [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3];
    for (a, b) in s.iter().zip(want) {
        assert!((a - b).abs() < 1e-12, "{a} {b}");
    }
    let s1 = vs_music::schedule(8, 1.0);
    assert!((s1[7] - 0.125).abs() < 1e-12);
}

#[test]
fn dcw_matches_haar_definition() {
    // x - y = d; low band of a pair = mean, high band = half difference
    let x = Tensor::new(&[[[1f32], [3.], [5.]]], &Device::Cpu).unwrap();
    let y = Tensor::zeros((1, 3, 1), candle_core::DType::F32, &Device::Cpu).unwrap();
    let out: Vec<f32> = vs_music::dcw_double(&x, &y, 0.5, 0.0).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    // pair (1,3): mean 2 -> +1 each; pair (5,0pad): mean 2.5 -> +1.25
    assert_eq!(out, vec![2.0, 4.0, 6.25]);
    let out: Vec<f32> = vs_music::dcw_double(&x, &y, 0.0, 1.0).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    // high: (1-3)/2=-1 -> 1-1=0, 3+1=4; (5-0)/2=2.5 -> 7.5
    assert_eq!(out, vec![0.0, 4.0, 7.5]);
}

/// A file of the downloaded model; these tests are skipped without it.
fn model_file(name: &str) -> Option<std::path::PathBuf> {
    vs_music::find_model_dir().map(|d| d.join(name)).filter(|p| p.is_file())
}

#[test]
fn silence_latent_loads() {
    let Some(p) = model_file("acestep-v15-turbo/silence_latent.pt") else { return };
    let s = vs_music::load_silence_latent(&p, 64).unwrap();
    assert_eq!(s.dims(), &[15000, 64]);
}

#[test]
fn tokenizer_matches_hf() {
    let Some(p) = model_file("Qwen3-Embedding-0.6B/tokenizer.json") else { return };
    let t = vs_text::Tokenizer::from_file(&p).unwrap();
    let cases: serde_json::Value = serde_json::from_str(include_str!("tok_cases.json")).unwrap();
    for c in cases.as_array().unwrap() {
        let mut ids = t.encode(c["text"].as_str().unwrap());
        ids.push(vs_music::ENDOFTEXT);
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(ids, want);
    }
}
