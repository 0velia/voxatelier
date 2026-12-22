//! OmniVoice prompt text: combining reference + target text, non-verbal tags,
//! and the style / text token sequences fed to the model.
//!
//! Port of `_combine_text`, `_tokenize_with_nonverbal_tags` and the token
//! part of `_prepare_inference_inputs`.

use crate::chunk::py_isspace;
use crate::lang::resolve_language;
use crate::tokenizer::Tokenizer;
use crate::voice_design::{resolve_instruct, InstructError};

/// The 13 non-verbal tags OmniVoice was trained with.
pub const NONVERBAL_TAGS: &[&str] = &[
    "[laughter]",
    "[sigh]",
    "[confirmation-en]",
    "[question-en]",
    "[question-ah]",
    "[question-oh]",
    "[question-ei]",
    "[question-yi]",
    "[surprise-ah]",
    "[surprise-oh]",
    "[surprise-wa]",
    "[surprise-yo]",
    "[dissatisfaction-hnn]",
];

fn is_cjk(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

/// `_combine_text`: join reference and target text, drop line breaks,
/// map full-width parentheses to ASCII, collapse spaces/tabs, and remove
/// whitespace next to CJK ideographs.
pub fn combine_text(text: &str, ref_text: Option<&str>) -> String {
    let strip = |s: &str| s.trim_matches(py_isspace).to_string();
    let raw = match ref_text {
        Some(r) if !r.is_empty() => format!("{} {}", strip(r), strip(text)),
        _ => strip(text),
    };
    // drop CR/LF, full-width parens -> ASCII
    let cps: Vec<char> = raw
        .chars()
        .filter(|&c| c != '\r' && c != '\n')
        .map(|c| match c {
            '\u{ff08}' => '(',
            '\u{ff09}' => ')',
            c => c,
        })
        .collect();
    // collapse runs of space / tab
    let mut collapsed: Vec<char> = Vec::with_capacity(cps.len());
    for c in cps {
        let ws = c == ' ' || c == '\t';
        if ws {
            if collapsed.last() != Some(&' ') {
                collapsed.push(' ');
            }
        } else {
            collapsed.push(c);
        }
    }
    // whitespace adjacent to CJK ideographs (runs of any whitespace)
    let mut out = String::with_capacity(raw.len());
    let n = collapsed.len();
    let mut i = 0;
    while i < n {
        if py_isspace(collapsed[i]) {
            let mut j = i;
            while j < n && py_isspace(collapsed[j]) {
                j += 1;
            }
            let prev_cjk = i > 0 && is_cjk(collapsed[i - 1]);
            let next_cjk = j < n && is_cjk(collapsed[j]);
            if !(prev_cjk || next_cjk) {
                out.extend(&collapsed[i..j]);
            }
            i = j;
        } else {
            out.push(collapsed[i]);
            i += 1;
        }
    }
    out
}

/// Tokenize text so each non-verbal tag is encoded on its own, giving the
/// same ids whatever language surrounds it.
pub fn tokenize_with_nonverbal_tags(tok: &Tokenizer, text: &str) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let next = NONVERBAL_TAGS
            .iter()
            .filter_map(|t| text[pos..].find(t).map(|off| (pos + off, *t)))
            .min_by_key(|(at, _)| *at);
        match next {
            None => {
                ids.extend(tok.encode(&text[pos..]));
                break;
            }
            Some((at, tag)) => {
                if at > pos {
                    ids.extend(tok.encode(&text[pos..at]));
                }
                ids.extend(tok.encode(tag));
                pos = at + tag.len();
            }
        }
    }
    ids
}

/// Token ids for one OmniVoice generation item.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptTokens {
    /// `<|denoise|>? <|lang_start|>..<|lang_end|> <|instruct_start|>..<|instruct_end|>`
    pub style: Vec<u32>,
    /// `<|text_start|> ref_text + text <|text_end|>`
    pub text: Vec<u32>,
    /// Resolved language id, if any.
    pub language: Option<String>,
    /// Normalised instruct, if any.
    pub instruct: Option<String>,
}

/// Inputs describing one generation item.
#[derive(Debug, Clone, Default)]
pub struct PromptSpec<'a> {
    pub text: &'a str,
    pub language: Option<&'a str>,
    pub instruct: Option<&'a str>,
    /// Transcript of the reference clip when cloning.
    pub ref_text: Option<&'a str>,
    /// True when reference audio tokens are part of the prompt.
    pub has_ref_audio: bool,
    /// Prepend `<|denoise|>` (only takes effect with reference audio).
    pub denoise: bool,
}

pub fn build_prompt_tokens(
    tok: &Tokenizer,
    spec: &PromptSpec<'_>,
) -> Result<PromptTokens, InstructError> {
    let language = resolve_language(spec.language);
    let use_zh = spec.text.chars().any(is_cjk);
    let instruct = resolve_instruct(spec.instruct, use_zh)?;

    let mut style = String::new();
    if spec.denoise && spec.has_ref_audio {
        style.push_str("<|denoise|>");
    }
    style.push_str(&format!(
        "<|lang_start|>{}<|lang_end|>",
        language.as_deref().unwrap_or("None")
    ));
    style.push_str(&format!(
        "<|instruct_start|>{}<|instruct_end|>",
        instruct.as_deref().unwrap_or("None")
    ));
    let style_ids = tok.encode(&style);

    let full = combine_text(spec.text, spec.ref_text);
    let wrapped = format!("<|text_start|>{full}<|text_end|>");
    let text_ids = tokenize_with_nonverbal_tags(tok, &wrapped);

    Ok(PromptTokens {
        style: style_ids,
        text: text_ids,
        language,
        instruct,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combine_rules() {
        assert_eq!(combine_text("  dunia  ", Some(" halo ")), "halo dunia");
        assert_eq!(combine_text("a\r\nb\t\t c", None), "ab c");
        assert_eq!(combine_text("你好 世界 ok", None), "你好世界ok");
        assert_eq!(combine_text("（catatan）", None), "(catatan)");
    }
}
