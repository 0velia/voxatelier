//! VoxCPM2's text tokenizer: a SentencePiece-style BPE (Llama tokenizer.json:
//! "▁" for spaces, byte fallback), plus VoxCPM's rule that multi-character
//! Chinese tokens are split into single characters.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

const SPACE: char = '\u{2581}';

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    unk: u32,
}

impl Tokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let s = std::fs::read_to_string(path.as_ref()).map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
        Self::from_json_str(&s)
    }

    pub fn from_json_str(s: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(s).map_err(|e| e.to_string())?;
        let model = &v["model"];
        if model["type"].as_str() != Some("BPE") {
            return Err("tokenizer.json: expected a BPE model".into());
        }
        let vocab: HashMap<String, u32> = model["vocab"]
            .as_object()
            .ok_or("tokenizer.json: no vocab")?
            .iter()
            .map(|(k, v)| (k.clone(), v.as_u64().unwrap_or(0) as u32))
            .collect();
        let mut ranks = HashMap::new();
        for (i, m) in model["merges"].as_array().ok_or("tokenizer.json: no merges")?.iter().enumerate() {
            let pair = match m {
                Value::String(s) => {
                    let mut it = s.splitn(2, ' ');
                    (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string())
                }
                Value::Array(a) if a.len() == 2 => {
                    (a[0].as_str().unwrap_or("").to_string(), a[1].as_str().unwrap_or("").to_string())
                }
                _ => continue,
            };
            ranks.entry(pair).or_insert(i);
        }
        let unk = model["unk_token"].as_str().and_then(|u| vocab.get(u).copied()).unwrap_or(0);
        Ok(Self { vocab, ranks, unk })
    }

    /// BPE tokens for `text` (no BOS), as the HF tokenizer gives them.
    pub fn tokens(&self, text: &str) -> Vec<String> {
        let norm: String = std::iter::once(SPACE).chain(text.chars().map(|c| if c == ' ' { SPACE } else { c })).collect();
        let mut syms: Vec<String> = Vec::new();
        for c in norm.chars() {
            let s = c.to_string();
            if self.vocab.contains_key(&s) {
                syms.push(s);
            } else {
                let mut buf = [0u8; 4];
                for b in c.encode_utf8(&mut buf).bytes() {
                    syms.push(format!("<0x{b:02X}>"));
                }
            }
        }
        loop {
            let mut best: Option<(usize, usize)> = None; // (rank, index)
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.is_none_or(|(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms[i] = merged;
            syms.remove(i + 1);
        }
        syms
    }

    /// Plain BPE ids (as the HF tokenizer gives them).
    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        self.tokens(text).iter().map(|t| self.vocab.get(t).copied().unwrap_or(self.unk)).collect()
    }

    /// Ids as VoxCPM2 uses them: multi-character Chinese tokens split into
    /// single characters.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for t in self.tokens(text) {
            let clean: String = t.chars().filter(|&c| c != SPACE).collect();
            if clean.chars().count() >= 2 && clean.chars().all(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)) {
                for c in clean.chars() {
                    out.push(self.vocab.get(&c.to_string()).copied().unwrap_or(self.unk));
                }
            } else {
                out.push(self.vocab.get(&t).copied().unwrap_or(self.unk));
            }
        }
        out
    }
}
