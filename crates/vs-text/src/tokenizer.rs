//! Qwen2/Qwen3 byte-level BPE tokenizer, as used by OmniVoice.
//!
//! Reproduces the Hugging Face `tokenizers` pipeline from OmniVoice's
//! `tokenizer.json`:
//!
//! 1. added (special) tokens are matched verbatim and emitted as one id,
//! 2. the remaining text is NFC-normalized,
//! 3. split with the Qwen pre-tokenizer regex (`Split`, `Isolated`),
//! 4. mapped to GPT-2 byte-level symbols,
//! 5. merged with the BPE merge ranks.
//!
//! No special tokens are appended (the OmniVoice prompts are built with the
//! ByteLevel post-processor, which adds nothing).

use std::collections::HashMap;
use std::path::Path;

use fancy_regex::Regex;
use unicode_normalization::UnicodeNormalization;

/// The pre-tokenizer pattern from Qwen2/Qwen3 `tokenizer.json`.
pub const QWEN_PRETOKENIZE_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error("cannot read tokenizer file {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("invalid tokenizer.json: {0}")]
    Json(String),
    #[error("tokenizer is missing required token {0:?}")]
    MissingToken(String),
}

/// Byte-level BPE tokenizer.
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    /// (left id, right id) -> (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// byte -> id of its byte-level symbol
    byte_ids: [u32; 256],
    /// byte-level symbol char -> original byte (for decoding)
    char_to_byte: HashMap<char, u8>,
    /// Added tokens, sorted longest first so the longest match wins.
    added: Vec<(String, u32)>,
    pretokenizer: Regex,
}

/// The GPT-2 byte <-> unicode table (`bytes_to_unicode`).
pub fn byte_to_char_table() -> [char; 256] {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    bs.extend(u32::from(b'!')..=u32::from(b'~'));
    bs.extend(0xA1..=0xAC);
    bs.extend(0xAE..=0xFF);
    let mut table = ['\0'; 256];
    for &b in &bs {
        table[b as usize] = char::from_u32(b).unwrap();
    }
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            table[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

impl Tokenizer {
    /// Load from a Hugging Face `tokenizer.json`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| TokenizerError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&text)
    }

    /// Parse the contents of a Hugging Face `tokenizer.json`.
    pub fn from_json_str(json: &str) -> Result<Self, TokenizerError> {
        let root: serde_json::Value =
            serde_json::from_str(json).map_err(|e| TokenizerError::Json(e.to_string()))?;
        let model = &root["model"];
        if model["type"].as_str() != Some("BPE") {
            return Err(TokenizerError::Json("model.type is not BPE".into()));
        }
        let vocab_obj = model["vocab"]
            .as_object()
            .ok_or_else(|| TokenizerError::Json("model.vocab missing".into()))?;
        let mut vocab: Vec<(String, u32)> = Vec::with_capacity(vocab_obj.len());
        for (k, v) in vocab_obj {
            let id = v
                .as_u64()
                .ok_or_else(|| TokenizerError::Json(format!("bad id for {k:?}")))?;
            vocab.push((k.clone(), id as u32));
        }
        let merges_json = model["merges"]
            .as_array()
            .ok_or_else(|| TokenizerError::Json("model.merges missing".into()))?;
        let mut merges = Vec::with_capacity(merges_json.len());
        for m in merges_json {
            // Newer files store [left, right]; older ones store "left right".
            let pair = if let Some(arr) = m.as_array() {
                match (
                    arr.first().and_then(|x| x.as_str()),
                    arr.get(1).and_then(|x| x.as_str()),
                ) {
                    (Some(a), Some(b)) => (a.to_string(), b.to_string()),
                    _ => return Err(TokenizerError::Json("bad merge entry".into())),
                }
            } else if let Some(s) = m.as_str() {
                let (a, b) = s
                    .split_once(' ')
                    .ok_or_else(|| TokenizerError::Json(format!("bad merge {s:?}")))?;
                (a.to_string(), b.to_string())
            } else {
                return Err(TokenizerError::Json("bad merge entry".into()));
            };
            merges.push(pair);
        }
        let mut added = Vec::new();
        if let Some(arr) = root["added_tokens"].as_array() {
            for t in arr {
                let content = t["content"].as_str().unwrap_or_default().to_string();
                let id = t["id"].as_u64().unwrap_or(u64::MAX);
                if !content.is_empty() && id != u64::MAX {
                    added.push((content, id as u32));
                }
            }
        }
        Self::from_parts(vocab, merges, added)
    }

    /// Build from GGUF-style arrays: `tokens[i]` is the string of id `i`,
    /// `merges` are `"left right"` strings in rank order. Tokens that look
    /// like `<|...|>` plus `extra_specials` are matched verbatim.
    pub fn from_gguf_arrays(
        tokens: &[String],
        merges: &[String],
        extra_specials: &[String],
    ) -> Result<Self, TokenizerError> {
        let vocab: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut pairs = Vec::with_capacity(merges.len());
        for s in merges {
            let (a, b) = s
                .split_once(' ')
                .ok_or_else(|| TokenizerError::Json(format!("bad merge {s:?}")))?;
            pairs.push((a.to_string(), b.to_string()));
        }
        let mut added: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| t.starts_with("<|") && t.ends_with("|>") && t.len() > 4)
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        for s in extra_specials {
            if let Some(i) = tokens.iter().position(|t| t == s) {
                added.push((s.clone(), i as u32));
            }
        }
        Self::from_parts(vocab, pairs, added)
    }

    fn from_parts(
        vocab_pairs: Vec<(String, u32)>,
        merge_pairs: Vec<(String, String)>,
        mut added: Vec<(String, u32)>,
    ) -> Result<Self, TokenizerError> {
        let mut vocab: HashMap<String, u32> =
            HashMap::with_capacity(vocab_pairs.len() + added.len());
        let mut max_id = 0u32;
        for (k, id) in vocab_pairs {
            max_id = max_id.max(id);
            vocab.insert(k, id);
        }
        for (k, id) in &added {
            max_id = max_id.max(*id);
            vocab.entry(k.clone()).or_insert(*id);
        }
        let mut id_to_token = vec![String::new(); max_id as usize + 1];
        for (k, &id) in &vocab {
            id_to_token[id as usize] = k.clone();
        }

        let table = byte_to_char_table();
        let mut byte_ids = [0u32; 256];
        let mut char_to_byte = HashMap::with_capacity(256);
        for (b, &c) in table.iter().enumerate() {
            let s = c.to_string();
            byte_ids[b] = *vocab.get(&s).ok_or(TokenizerError::MissingToken(s))?;
            char_to_byte.insert(c, b as u8);
        }

        let mut merges = HashMap::with_capacity(merge_pairs.len());
        for (rank, (a, b)) in merge_pairs.into_iter().enumerate() {
            let (Some(&ia), Some(&ib)) = (vocab.get(&a), vocab.get(&b)) else {
                continue;
            };
            let merged = format!("{a}{b}");
            let Some(&im) = vocab.get(&merged) else {
                continue;
            };
            merges.entry((ia, ib)).or_insert((rank as u32, im));
        }

        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        added.dedup_by(|a, b| a.0 == b.0);

        let pretokenizer = Regex::new(QWEN_PRETOKENIZE_PATTERN)
            .map_err(|e| TokenizerError::Json(format!("pre-tokenizer regex: {e}")))?;

        Ok(Self {
            vocab,
            id_to_token,
            merges,
            byte_ids,
            char_to_byte,
            added,
            pretokenizer,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Id of an exact token string (e.g. `"<|text_start|>"`).
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize).map(String::as_str)
    }

    /// Encode text to ids (no special tokens added).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        let mut pos = 0;
        while pos < text.len() {
            // Leftmost added token; longest wins on ties (list is longest-first).
            let mut best: Option<(usize, &(String, u32))> = None;
            for entry in &self.added {
                if let Some(off) = text[pos..].find(entry.0.as_str()) {
                    let at = pos + off;
                    if best.is_none_or(|(b, _)| at < b) {
                        best = Some((at, entry));
                    }
                }
            }
            match best {
                None => {
                    self.encode_plain(&text[pos..], &mut ids);
                    break;
                }
                Some((at, (tok, id))) => {
                    if at > pos {
                        self.encode_plain(&text[pos..at], &mut ids);
                    }
                    ids.push(*id);
                    pos = at + tok.len();
                }
            }
        }
        ids
    }

    /// Encode a segment that contains no added tokens.
    fn encode_plain(&self, segment: &str, ids: &mut Vec<u32>) {
        if segment.is_empty() {
            return;
        }
        let normalized: String = segment.nfc().collect();
        let mut last = 0;
        for m in self.pretokenizer.find_iter(&normalized) {
            let Ok(m) = m else { break };
            if m.start() > last {
                self.encode_word(&normalized[last..m.start()], ids);
            }
            self.encode_word(m.as_str(), ids);
            last = m.end();
        }
        if last < normalized.len() {
            self.encode_word(&normalized[last..], ids);
        }
    }

    /// BPE-encode one pre-tokenized piece.
    fn encode_word(&self, word: &str, ids: &mut Vec<u32>) {
        let mut syms: Vec<u32> = word.bytes().map(|b| self.byte_ids[b as usize]).collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None; // (rank, pos, merged id)
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(syms[i], syms[i + 1])) {
                    if best.is_none_or(|(r, _, _)| rank < r) {
                        best = Some((rank, i, merged));
                    }
                }
            }
            let Some((_, i, merged)) = best else { break };
            syms[i] = merged;
            syms.remove(i + 1);
        }
        ids.extend_from_slice(&syms);
    }

    /// Decode ids back to text (byte-level reversal; invalid UTF-8 is replaced).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.id_to_token(id) else {
                continue;
            };
            if self.added.iter().any(|(s, i)| *i == id && s == tok) {
                bytes.extend_from_slice(tok.as_bytes());
                continue;
            }
            for c in tok.chars() {
                match self.char_to_byte.get(&c) {
                    Some(&b) => bytes.push(b),
                    None => bytes.extend_from_slice(c.to_string().as_bytes()),
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny hand-made vocab: every byte symbol plus a few merges.
    fn toy() -> Tokenizer {
        let table = byte_to_char_table();
        let mut vocab: Vec<(String, u32)> = table
            .iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), i as u32))
            .collect();
        let extra = ["he", "ll", "hell", "hello", "Ġw", "Ġwo"];
        for (i, t) in extra.iter().enumerate() {
            vocab.push((t.to_string(), 256 + i as u32));
        }
        let merges = vec![
            ("h".into(), "e".into()),
            ("l".into(), "l".into()),
            ("he".into(), "ll".into()),
            ("hell".into(), "o".into()),
            ("Ġ".into(), "w".into()),
            ("Ġw".into(), "o".into()),
        ];
        let added = vec![("<|x|>".to_string(), 300)];
        Tokenizer::from_parts(vocab, merges, added).unwrap()
    }

    #[test]
    fn byte_table_is_gpt2() {
        let t = byte_to_char_table();
        assert_eq!(t[b'a' as usize], 'a');
        assert_eq!(t[b' ' as usize], 'Ġ');
        assert_eq!(t[b'\n' as usize], 'Ċ');
        assert_eq!(t[0], 'Ā');
    }

    #[test]
    fn merges_and_specials() {
        let tok = toy();
        let ids = tok.encode("hello<|x|> wo");
        assert_eq!(ids, vec![259, 300, 261]);
        assert_eq!(tok.decode(&ids), "hello<|x|> wo");
    }

    #[test]
    fn pretokenizer_splits_like_qwen() {
        let re = Regex::new(QWEN_PRETOKENIZE_PATTERN).unwrap();
        let pieces: Vec<&str> = re
            .find_iter("Ini   tes 123.\nBaris")
            .map(|m| m.unwrap().as_str())
            .collect();
        assert_eq!(
            pieces,
            vec!["Ini", "  ", " tes", " ", "1", "2", "3", ".\n", "Baris"]
        );
    }
}
