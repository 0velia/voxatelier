//! Language name / id resolution for OmniVoice's 646 languages.
//!
//! Port of `_resolve_language` from VoiceStudio's `omnivoice/models/omnivoice.py`.

use crate::lang_table::{APP_LANGUAGE_IDS, APP_LANGUAGE_NAMES, LANG_NAME_TO_ID, TITLE_EXCEPTIONS};
use std::collections::HashSet;
use std::sync::OnceLock;

fn lookup(table: &'static [(&'static str, &'static str)], key: &str) -> Option<&'static str> {
    table
        .binary_search_by(|(k, _)| (*k).cmp(key))
        .ok()
        .map(|i| table[i].1)
}

fn all_ids() -> &'static HashSet<&'static str> {
    static IDS: OnceLock<HashSet<&'static str>> = OnceLock::new();
    IDS.get_or_init(|| LANG_NAME_TO_ID.iter().map(|(_, id)| *id).collect())
}

/// True if `id` is one of the model's language ids.
pub fn is_language_id(id: &str) -> bool {
    all_ids().contains(id)
}

fn lookup_language(value: &str) -> Option<String> {
    if is_language_id(value) {
        return Some(value.to_string());
    }
    let key = value.to_lowercase();
    if let Some(id) = lookup(LANG_NAME_TO_ID, &key) {
        return Some(id.to_string());
    }
    if is_language_id(&key) {
        return Some(key);
    }
    lookup(APP_LANGUAGE_NAMES, &key)
        .or_else(|| lookup(APP_LANGUAGE_IDS, &key))
        .map(str::to_string)
}

/// `pt-BR` / `zh_Hans` -> `pt` / `zh`; `Portuguese (Brazil)` -> `Portuguese`.
fn base_language_candidates(language: &str) -> Vec<String> {
    let text = language.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = Vec::new();
    if text.contains('(') && text.ends_with(')') {
        out.push(
            text.split_once('(')
                .map(|(a, _)| a.trim().to_string())
                .unwrap_or_default(),
        );
    }
    let parts: Vec<&str> = text.split(['-', '_']).collect();
    if parts.len() > 1 && !text.contains(' ') {
        out.push(parts[0].to_string());
    }
    out.retain(|c| !c.is_empty());
    out
}

/// Resolve a language name or id ("Indonesian", "id", "pt-BR") to the model's
/// language id. Returns `None` for "None"/empty/unknown input, which means
/// language-agnostic mode.
pub fn resolve_language(language: Option<&str>) -> Option<String> {
    let language = language?;
    if language.is_empty() || language.to_lowercase() == "none" {
        return None;
    }
    if let Some(id) = lookup_language(language) {
        return Some(id);
    }
    base_language_candidates(language)
        .iter()
        .find_map(|b| lookup_language(b))
}

/// Python `str.title()` for language names.
fn title_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_cased = false;
    for c in s.chars() {
        if prev_cased {
            out.extend(c.to_lowercase());
        } else {
            out.extend(c.to_uppercase());
        }
        prev_cased = c.is_lowercase() || c.is_uppercase();
    }
    out
}

/// Display name for a lowercase table name ("indonesian" -> "Indonesian").
pub fn display_name(name: &str) -> String {
    lookup(TITLE_EXCEPTIONS, name)
        .map(str::to_string)
        .unwrap_or_else(|| title_case(name))
}

/// Every supported language as `(id, display name)`, sorted by display name.
/// Ids shared by several names appear once per name.
pub fn supported_languages() -> Vec<(String, String)> {
    let mut v: Vec<(String, String)> = LANG_NAME_TO_ID
        .iter()
        .map(|(name, id)| (id.to_string(), display_name(name)))
        .collect();
    v.sort_by_key(|a| a.1.to_lowercase());
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_names_ids_and_regions() {
        assert_eq!(resolve_language(Some("Indonesian")).as_deref(), Some("id"));
        assert_eq!(resolve_language(Some("id")).as_deref(), Some("id"));
        assert_eq!(resolve_language(Some("ID")).as_deref(), Some("id"));
        assert_eq!(resolve_language(Some("English")).as_deref(), Some("en"));
        assert_eq!(resolve_language(Some("pt-BR")).as_deref(), Some("pt"));
        assert_eq!(resolve_language(Some("Arabic")).as_deref(), Some("arb"));
        assert_eq!(resolve_language(Some("tl")).as_deref(), Some("fil"));
        assert_eq!(resolve_language(Some("None")), None);
        assert_eq!(resolve_language(Some("Klingon")), None);
        assert_eq!(resolve_language(None), None);
    }

    #[test]
    fn table_is_sorted_for_binary_search() {
        assert!(LANG_NAME_TO_ID.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(APP_LANGUAGE_NAMES.windows(2).all(|w| w[0].0 < w[1].0));
        assert!(APP_LANGUAGE_IDS.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(LANG_NAME_TO_ID.len(), 646);
    }

    #[test]
    fn display_names() {
        assert_eq!(display_name("indonesian"), "Indonesian");
        assert_eq!(display_name("aja (benin)"), "Aja (Benin)");
        assert_eq!(display_name("ambo-pasco quechua"), "Ambo-Pasco Quechua");
        assert_eq!(display_name("fe'fe'"), "Fe'fe'");
    }
}
