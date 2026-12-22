//! Compare with the HF `tokenizers` library (tests/data/tokenizer_cases.json).
//! The tokenizer itself (tokenizer.json) is read from the model folder given by
//! VSRS_VOXCPM_MODEL, or tests/data if present.

use std::path::PathBuf;

fn tok_path() -> Option<PathBuf> {
    let local = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tokenizer.json");
    if local.is_file() {
        return Some(local);
    }
    std::env::var("VSRS_VOXCPM_MODEL").ok().map(|d| PathBuf::from(d).join("tokenizer.json")).filter(|p| p.is_file())
}

#[test]
fn matches_hf_tokenizers() {
    let Some(p) = tok_path() else {
        eprintln!("tokenizer.json not available; skipped");
        return;
    };
    let t = vs_voxcpm::tokenizer::Tokenizer::from_file(p).unwrap();
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tokenizer_cases.json")).unwrap()).unwrap();
    for c in cases.as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(t.encode_plain(text), want, "{text:?}: {:?}", t.tokens(text));
    }
    // VoxCPM splits multi-character Chinese tokens
    let ids = t.encode("你好世界");
    assert_eq!(ids.len(), 5, "{ids:?}");
}
