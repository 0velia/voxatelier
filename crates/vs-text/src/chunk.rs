//! Splitting long text into model-sized chunks, end punctuation and inline
//! `[pause ...]` markers.
//!
//! Port of `omnivoice/utils/text.py`. Lengths are counted in Unicode
//! characters, like Python `len(str)`.

use regex::Regex;
use std::sync::OnceLock;

const SPLIT_PUNCTUATION: &[char] = &[
    '.', ',', ';', ':', '!', '?', '。', '，', '；', '：', '！', '？',
];
const CLOSING_MARKS: &[char] = &[
    '"', '\'', '\u{201d}', '\u{2019}', '）', ']', '》', '>', '」', '】',
];
const END_PUNCTUATION: &[char] = &[
    ';', ':', ',', '.', '!', '?', '…', ')', ']', '}', '"', '\'', '\u{201c}', '\u{201d}',
    '\u{2018}', '\u{2019}', '；', '：', '，', '。', '！', '？', '、', '）', '】',
];

const ABBREVIATIONS: &[&str] = &[
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "Rev.", "Fr.", "Hon.", "Pres.", "Gov.",
    "Capt.", "Gen.", "Sen.", "Rep.", "Col.", "Maj.", "Lt.", "Cmdr.", "Sgt.", "Cpl.", "Co.",
    "Corp.", "Inc.", "Ltd.", "Est.", "Dept.", "St.", "Ave.", "Blvd.", "Rd.", "Mt.", "Ft.", "No.",
    "Jan.", "Feb.", "Mar.", "Apr.", "Aug.", "Sep.", "Sept.", "Oct.", "Nov.", "Dec.", "i.e.",
    "e.g.", "vs.", "Vs.", "Etc.", "approx.", "fig.", "def.",
];

/// Python `str.isspace()` for one character.
pub(crate) fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

/// Split text at sentence punctuation (abbreviation aware), then pack
/// sentences into chunks of at most `chunk_len` characters. Chunks shorter
/// than `min_chunk_len` are merged into a neighbour.
pub fn chunk_text_punctuation(
    text: &str,
    chunk_len: usize,
    min_chunk_len: Option<usize>,
) -> Vec<String> {
    let tokens: Vec<char> = text.chars().collect();
    let n = tokens.len();

    let ends_token = |i: usize| -> bool {
        if !tokens[i].is_ascii() || i + 1 == n {
            return true;
        }
        let nxt = tokens[i + 1];
        if SPLIT_PUNCTUATION.contains(&nxt) {
            return false;
        }
        py_isspace(nxt) || CLOSING_MARKS.contains(&nxt) || !nxt.is_ascii()
    };

    // 1. sentences
    let mut sentences: Vec<Vec<char>> = Vec::new();
    let mut current: Vec<char> = Vec::new();
    for (index, &token) in tokens.iter().enumerate() {
        if current.is_empty()
            && !sentences.is_empty()
            && (SPLIT_PUNCTUATION.contains(&token) || CLOSING_MARKS.contains(&token))
        {
            sentences.last_mut().unwrap().push(token);
            continue;
        }
        current.push(token);
        if SPLIT_PUNCTUATION.contains(&token) && ends_token(index) {
            let mut is_abbreviation = false;
            if token == '.' {
                let s: String = current.iter().collect();
                let s = py_strip(&s);
                if let Some(last_word) = s.split(py_isspace).rfind(|w| !w.is_empty()) {
                    is_abbreviation = ABBREVIATIONS.contains(&last_word);
                }
            }
            if !is_abbreviation {
                sentences.push(std::mem::take(&mut current));
            }
        }
    }
    if !current.is_empty() {
        sentences.push(current);
    }

    // 2. pack sentences into chunks
    let mut merged: Vec<Vec<char>> = Vec::new();
    let mut chunk: Vec<char> = Vec::new();
    for sentence in sentences {
        if chunk.len() + sentence.len() <= chunk_len {
            chunk.extend(sentence);
        } else {
            if !chunk.is_empty() {
                merged.push(chunk);
            }
            chunk = sentence;
        }
    }
    if !chunk.is_empty() {
        merged.push(chunk);
    }

    // 3. merge undersized chunks
    let finals = match min_chunk_len {
        None => merged,
        Some(min_len) => {
            let first_short = merged.first().is_some_and(|c| c.len() < min_len);
            let mut finals: Vec<Vec<char>> = Vec::new();
            for (i, chunk) in merged.into_iter().enumerate() {
                if i == 1 && first_short {
                    finals.last_mut().unwrap().extend(chunk);
                } else if chunk.len() >= min_len || finals.is_empty() {
                    finals.push(chunk);
                } else {
                    finals.last_mut().unwrap().extend(chunk);
                }
            }
            finals
        }
    };

    finals
        .into_iter()
        .map(|c| py_strip(&c.into_iter().collect::<String>()).to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Append a full stop if the text does not end with punctuation
/// (`。` for Chinese text).
pub fn add_punctuation(text: &str) -> String {
    let t = py_strip(text);
    let Some(last) = t.chars().last() else {
        return String::new();
    };
    if END_PUNCTUATION.contains(&last) {
        return t.to_string();
    }
    let chinese = t.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
    format!("{t}{}", if chinese { "。" } else { "." })
}

pub const PAUSE_DEFAULT_MS: u32 = 350;
pub const PAUSE_MAX_MS: u32 = 10_000;

fn pause_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\[\s*pause(?:\s+(\d+(?:\.\d+)?)\s*(ms|s)?)?\s*\]").unwrap())
}

/// Python `round()` (half to even).
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

fn pause_ms(num: Option<&str>, unit: Option<&str>) -> u32 {
    let Some(num) = num else {
        return PAUSE_DEFAULT_MS;
    };
    let Ok(value) = num.parse::<f64>() else {
        return PAUSE_DEFAULT_MS;
    };
    let ms = if unit.is_some_and(|u| u.eq_ignore_ascii_case("s")) {
        value * 1000.0
    } else {
        value
    };
    (round_half_even(ms).max(0.0) as u64).min(PAUSE_MAX_MS as u64) as u32
}

/// Split text on `[pause]`, `[pause 500ms]`, `[pause 1.5s]` markers.
/// Returns `(text, silence_ms_after)` pairs; see VoiceStudio issue #276.
pub fn parse_pause_markers(text: &str) -> Vec<(String, u32)> {
    if text.is_empty() || !text.contains('[') {
        return vec![(text.to_string(), 0)];
    }
    let mut segments: Vec<(String, u32)> = Vec::new();
    let mut last = 0;
    let mut pending = String::new();
    for caps in pause_re().captures_iter(text) {
        let m = caps.get(0).unwrap();
        pending.push_str(&text[last..m.start()]);
        last = m.end();
        let p = pause_ms(
            caps.get(1).map(|m| m.as_str()),
            caps.get(2).map(|m| m.as_str()),
        );
        if pending.is_empty() && !segments.is_empty() {
            let prev = segments.last_mut().unwrap();
            prev.1 = (prev.1 + p).min(PAUSE_MAX_MS);
        } else {
            segments.push((std::mem::take(&mut pending), p));
        }
    }
    let tail = format!("{pending}{}", &text[last..]);
    if !tail.is_empty() || segments.is_empty() {
        segments.push((tail, 0));
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sentences_and_packs() {
        let t = "Halo semuanya. Ini kalimat kedua! Dan ketiga? Ya.";
        assert_eq!(
            chunk_text_punctuation(t, 20, Some(3)),
            vec!["Halo semuanya.", "Ini kalimat kedua!", "Dan ketiga? Ya."]
        );
    }

    #[test]
    fn keeps_abbreviations_and_decimals() {
        let t = "Dr. Rina membayar 3,5 juta. Selesai.";
        assert_eq!(
            chunk_text_punctuation(t, 10, None),
            vec!["Dr. Rina membayar 3,5 juta.", "Selesai."]
        );
    }

    #[test]
    fn closing_quote_stays_with_sentence() {
        let t = "\"Pergi!\" katanya.";
        assert_eq!(
            chunk_text_punctuation(t, 5, None),
            vec!["\"Pergi!\"", "katanya."]
        );
    }

    #[test]
    fn punctuation_added() {
        assert_eq!(add_punctuation(" halo "), "halo.");
        assert_eq!(add_punctuation("你好"), "你好。");
        assert_eq!(add_punctuation("halo!"), "halo!");
        assert_eq!(add_punctuation("   "), "");
    }

    #[test]
    fn pause_markers() {
        assert_eq!(parse_pause_markers("a b"), vec![("a b".to_string(), 0)]);
        assert_eq!(
            parse_pause_markers("Satu.[pause 1.5s] Dua [PAUSE][pause 200ms]tiga"),
            vec![
                ("Satu.".into(), 1500),
                (" Dua ".into(), 550),
                ("tiga".into(), 0)
            ]
        );
        assert_eq!(
            parse_pause_markers("[pause 20s]x"),
            vec![("".into(), 10_000), ("x".into(), 0)]
        );
        assert_eq!(pause_ms(Some("2.5"), None), 2); // banker's rounding like Python
    }
}
