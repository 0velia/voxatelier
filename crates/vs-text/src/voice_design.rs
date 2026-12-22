//! Voice-design instruct validation and normalisation.
//!
//! Port of `_resolve_instruct` and `omnivoice/utils/voice_design.py`.
//! English items are comma + space separated, Chinese items use the
//! full-width comma.

use std::fmt;

/// Mutually exclusive categories as (english, chinese) pairs.
const PAIRED: &[&[(&str, &str)]] = &[
    &[("male", "男"), ("female", "女")],
    &[
        ("child", "儿童"),
        ("teenager", "少年"),
        ("young adult", "青年"),
        ("middle-aged", "中年"),
        ("elderly", "老年"),
    ],
    &[
        ("very low pitch", "极低音调"),
        ("low pitch", "低音调"),
        ("moderate pitch", "中音调"),
        ("high pitch", "高音调"),
        ("very high pitch", "极高音调"),
    ],
    &[("whisper", "耳语")],
];

/// English-only accents (one category).
pub const ACCENTS: &[&str] = &[
    "american accent",
    "british accent",
    "australian accent",
    "chinese accent",
    "canadian accent",
    "indian accent",
    "korean accent",
    "portuguese accent",
    "russian accent",
    "japanese accent",
];

/// Chinese-only dialects (one category).
pub const DIALECTS: &[&str] = &[
    "河南话",
    "陕西话",
    "四川话",
    "贵州话",
    "云南话",
    "桂林话",
    "济南话",
    "石家庄话",
    "甘肃话",
    "宁夏话",
    "青岛话",
    "东北话",
];

/// Picker options for the UI, by category (English names).
pub fn categories() -> Vec<(&'static str, Vec<&'static str>)> {
    vec![
        ("Gender", PAIRED[0].iter().map(|p| p.0).collect()),
        ("Age", PAIRED[1].iter().map(|p| p.0).collect()),
        ("Pitch", PAIRED[2].iter().map(|p| p.0).collect()),
        ("Style", PAIRED[3].iter().map(|p| p.0).collect()),
        ("Accent", ACCENTS.to_vec()),
    ]
}

fn is_cjk(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

fn has_cjk(s: &str) -> bool {
    s.chars().any(is_cjk)
}

fn category_of(item: &str) -> Option<usize> {
    for (i, cat) in PAIRED.iter().enumerate() {
        if cat.iter().any(|(en, zh)| *en == item || *zh == item) {
            return Some(i);
        }
    }
    if ACCENTS.contains(&item) {
        return Some(PAIRED.len());
    }
    if DIALECTS.contains(&item) {
        return Some(PAIRED.len() + 1);
    }
    None
}

fn all_valid() -> Vec<&'static str> {
    let mut v: Vec<&str> = PAIRED
        .iter()
        .flat_map(|c| c.iter().flat_map(|(a, b)| [*a, *b]))
        .collect();
    v.extend_from_slice(ACCENTS);
    v.extend_from_slice(DIALECTS);
    v
}

fn en_to_zh(s: &str) -> &str {
    PAIRED
        .iter()
        .flat_map(|c| c.iter())
        .find(|(en, _)| *en == s)
        .map(|(_, zh)| *zh)
        .unwrap_or(s)
}

fn zh_to_en(s: &str) -> &str {
    PAIRED
        .iter()
        .flat_map(|c| c.iter())
        .find(|(_, zh)| *zh == s)
        .map(|(en, _)| *en)
        .unwrap_or(s)
}

#[derive(Debug, Clone, PartialEq)]
pub enum InstructError {
    Unsupported(Vec<(String, Option<String>)>),
    DialectAndAccent,
    Conflict(Vec<Vec<String>>),
}

impl fmt::Display for InstructError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InstructError::Unsupported(items) => {
                write!(f, "Unsupported voice description items:")?;
                for (item, sug) in items {
                    match sug {
                        Some(s) => write!(f, " '{item}' (did you mean '{s}'?)")?,
                        None => write!(f, " '{item}'")?,
                    }
                }
                Ok(())
            }
            InstructError::DialectAndAccent => write!(
                f,
                "Cannot mix a Chinese dialect and an English accent in one voice description."
            ),
            InstructError::Conflict(groups) => {
                let parts: Vec<String> = groups.iter().map(|g| g.join(" vs ")).collect();
                write!(
                    f,
                    "Conflicting items in the same category: {}",
                    parts.join("; ")
                )
            }
        }
    }
}

impl std::error::Error for InstructError {}

/// Validate and normalise an instruct string. `use_zh` is true when the
/// text to speak contains Chinese. Returns `Ok(None)` for empty input.
pub fn resolve_instruct(
    instruct: Option<&str>,
    use_zh: bool,
) -> Result<Option<String>, InstructError> {
    let Some(raw) = instruct else { return Ok(None) };
    let s = raw.trim();
    if s.is_empty() {
        return Ok(None);
    }
    let items: Vec<&str> = s
        .split([',', '，'])
        .map(str::trim)
        .filter(|x| !x.is_empty() && x.to_lowercase() != "[object object]")
        .collect();

    let valid = all_valid();
    let mut unknown = Vec::new();
    let mut normalised: Vec<String> = Vec::new();
    for item in items {
        let n = item.to_lowercase();
        if valid.contains(&n.as_str()) {
            normalised.push(n);
        } else {
            let sug = close_match(&n, &valid, 0.6).map(str::to_string);
            unknown.push((item.to_string(), sug));
        }
    }
    if !unknown.is_empty() {
        return Err(InstructError::Unsupported(unknown));
    }

    let has_dialect = normalised.iter().any(|n| n.ends_with('话'));
    let has_accent = normalised.iter().any(|n| n.contains(" accent"));
    if has_dialect && has_accent {
        return Err(InstructError::DialectAndAccent);
    }
    let use_zh = if has_dialect {
        true
    } else if has_accent {
        false
    } else {
        use_zh
    };

    let normalised: Vec<String> = normalised
        .iter()
        .map(|n| {
            if use_zh {
                en_to_zh(n).to_string()
            } else {
                zh_to_en(n).to_string()
            }
        })
        .collect();

    let n_cats = PAIRED.len() + 2;
    let mut conflicts = Vec::new();
    for cat in 0..n_cats {
        let hits: Vec<String> = normalised
            .iter()
            .filter(|n| category_of(n) == Some(cat))
            .cloned()
            .collect();
        if hits.len() > 1 {
            conflicts.push(hits);
        }
    }
    if !conflicts.is_empty() {
        return Err(InstructError::Conflict(conflicts));
    }

    let sep = if normalised.iter().any(|n| has_cjk(n)) {
        "，"
    } else {
        ", "
    };
    Ok(Some(normalised.join(sep)))
}

/// Forgiving variant for stored profiles: keep only known tags, one per
/// category, in first-seen order.
pub fn sanitize_instruct(raw: &str) -> String {
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for item in raw.trim().split([',', '，']) {
        let tag = item.trim().to_lowercase();
        let Some(cat) = category_of(&tag) else {
            continue;
        };
        if seen.contains(&cat) {
            continue;
        }
        seen.push(cat);
        out.push(tag);
    }
    out.join(", ")
}

/// `difflib.get_close_matches(word, candidates, n=1, cutoff)`.
fn close_match<'a>(word: &str, candidates: &[&'a str], cutoff: f64) -> Option<&'a str> {
    let mut best: Option<(f64, &str)> = None;
    for &c in candidates {
        let r = sequence_ratio(word, c);
        if r >= cutoff && best.is_none_or(|(b, _)| r > b) {
            best = Some((r, c));
        }
    }
    best.map(|(_, c)| c)
}

/// Ratcliff/Obershelp similarity as in Python's `difflib.SequenceMatcher.ratio()`.
fn sequence_ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    fn matches(a: &[char], b: &[char]) -> usize {
        // longest common substring
        let (mut best_len, mut best_i, mut best_j) = (0, 0, 0);
        let mut prev = vec![0usize; b.len() + 1];
        for i in 0..a.len() {
            let mut cur = vec![0usize; b.len() + 1];
            for j in 0..b.len() {
                if a[i] == b[j] {
                    cur[j + 1] = prev[j] + 1;
                    if cur[j + 1] > best_len {
                        best_len = cur[j + 1];
                        best_i = i + 1 - best_len;
                        best_j = j + 1 - best_len;
                    }
                }
            }
            prev = cur;
        }
        if best_len == 0 {
            return 0;
        }
        best_len
            + matches(&a[..best_i], &b[..best_j])
            + matches(&a[best_i + best_len..], &b[best_j + best_len..])
    }
    2.0 * matches(&a, &b) as f64 / total as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalises_english() {
        assert_eq!(
            resolve_instruct(Some(" Female ,Young Adult，low pitch "), false)
                .unwrap()
                .as_deref(),
            Some("female, young adult, low pitch")
        );
    }

    #[test]
    fn chinese_text_switches_to_chinese_items() {
        assert_eq!(
            resolve_instruct(Some("female, low pitch"), true)
                .unwrap()
                .as_deref(),
            Some("女，低音调")
        );
        // accent forces English even for Chinese text
        assert_eq!(
            resolve_instruct(Some("female, indian accent"), true)
                .unwrap()
                .as_deref(),
            Some("female, indian accent")
        );
    }

    #[test]
    fn rejects_typos_with_suggestion() {
        match resolve_instruct(Some("femal"), false) {
            Err(InstructError::Unsupported(v)) => assert_eq!(v[0].1.as_deref(), Some("female")),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn rejects_conflicts() {
        assert!(matches!(
            resolve_instruct(Some("male, female"), false),
            Err(InstructError::Conflict(_))
        ));
        assert!(matches!(
            resolve_instruct(Some("四川话, british accent"), false),
            Err(InstructError::DialectAndAccent)
        ));
    }

    #[test]
    fn sanitize_keeps_first_per_category() {
        assert_eq!(
            sanitize_instruct("male, female, [object Object], elderly"),
            "male, elderly"
        );
    }

    #[test]
    fn difflib_ratio_matches_python() {
        // difflib.SequenceMatcher(None, "femal", "female").ratio() == 0.9090...
        assert!((sequence_ratio("femal", "female") - 10.0 / 11.0).abs() < 1e-12);
        assert!((sequence_ratio("abcd", "bcde") - 0.75).abs() < 1e-12);
    }
}
