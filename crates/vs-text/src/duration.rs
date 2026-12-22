//! Rule-based speech duration estimate from text.
//!
//! Port of `RuleDurationEstimator` (`omnivoice/utils/duration.py`): each
//! character gets a phonetic weight relative to one Latin letter, and the
//! reference text/length pair gives the speaking rate.

use unicode_general_category::{get_general_category, GeneralCategory as G};
use unicode_normalization::UnicodeNormalization;

const W_CJK: f64 = 3.0;
const W_HANGUL: f64 = 2.5;
const W_KANA: f64 = 2.2;
const W_ETHIOPIC: f64 = 3.0;
const W_YI: f64 = 3.0;
const W_INDIC: f64 = 1.8;
const W_THAI_LAO: f64 = 1.5;
const W_KHMER_MYANMAR: f64 = 1.8;
const W_ARABIC: f64 = 1.5;
const W_HEBREW: f64 = 1.5;
const W_LATIN: f64 = 1.0;
const W_CYRILLIC: f64 = 1.0;
const W_GREEK: f64 = 1.0;
const W_ARMENIAN: f64 = 1.0;
const W_GEORGIAN: f64 = 1.0;
const W_PUNCT: f64 = 0.5;
const W_SPACE: f64 = 0.2;
const W_DIGIT: f64 = 3.5;
const W_MARK: f64 = 0.0;
const W_DEFAULT: f64 = 1.0;

/// (last code point of block, weight), ascending.
const RANGES: &[(u32, f64)] = &[
    (0x02AF, W_LATIN),
    (0x03FF, W_GREEK),
    (0x052F, W_CYRILLIC),
    (0x058F, W_ARMENIAN),
    (0x05FF, W_HEBREW),
    (0x077F, W_ARABIC),
    (0x089F, W_ARABIC),
    (0x08FF, W_ARABIC),
    (0x097F, W_INDIC),
    (0x09FF, W_INDIC),
    (0x0A7F, W_INDIC),
    (0x0AFF, W_INDIC),
    (0x0B7F, W_INDIC),
    (0x0BFF, W_INDIC),
    (0x0C7F, W_INDIC),
    (0x0CFF, W_INDIC),
    (0x0D7F, W_INDIC),
    (0x0DFF, W_INDIC),
    (0x0EFF, W_THAI_LAO),
    (0x0FFF, W_INDIC),
    (0x109F, W_KHMER_MYANMAR),
    (0x10FF, W_GEORGIAN),
    (0x11FF, W_HANGUL),
    (0x137F, W_ETHIOPIC),
    (0x139F, W_ETHIOPIC),
    (0x13FF, W_DEFAULT),
    (0x167F, W_DEFAULT),
    (0x169F, W_DEFAULT),
    (0x16FF, W_DEFAULT),
    (0x171F, W_DEFAULT),
    (0x173F, W_DEFAULT),
    (0x175F, W_DEFAULT),
    (0x177F, W_DEFAULT),
    (0x17FF, W_KHMER_MYANMAR),
    (0x18AF, W_DEFAULT),
    (0x18FF, W_DEFAULT),
    (0x194F, W_INDIC),
    (0x19DF, W_INDIC),
    (0x19FF, W_KHMER_MYANMAR),
    (0x1A1F, W_INDIC),
    (0x1AAF, W_INDIC),
    (0x1B7F, W_INDIC),
    (0x1BBF, W_INDIC),
    (0x1BFF, W_INDIC),
    (0x1C4F, W_INDIC),
    (0x1C7F, W_INDIC),
    (0x1C8F, W_CYRILLIC),
    (0x1CBF, W_GEORGIAN),
    (0x1CCF, W_INDIC),
    (0x1CFF, W_INDIC),
    (0x1D7F, W_LATIN),
    (0x1DBF, W_LATIN),
    (0x1DFF, W_DEFAULT),
    (0x1EFF, W_LATIN),
    (0x309F, W_KANA),
    (0x30FF, W_KANA),
    (0x312F, W_CJK),
    (0x318F, W_HANGUL),
    (0x9FFF, W_CJK),
    (0xA4CF, W_YI),
    (0xA4FF, W_DEFAULT),
    (0xA63F, W_DEFAULT),
    (0xA69F, W_CYRILLIC),
    (0xA6FF, W_DEFAULT),
    (0xA7FF, W_LATIN),
    (0xA82F, W_INDIC),
    (0xA87F, W_DEFAULT),
    (0xA8DF, W_INDIC),
    (0xA8FF, W_INDIC),
    (0xA92F, W_INDIC),
    (0xA95F, W_INDIC),
    (0xA97F, W_HANGUL),
    (0xA9DF, W_INDIC),
    (0xA9FF, W_KHMER_MYANMAR),
    (0xAA5F, W_INDIC),
    (0xAA7F, W_KHMER_MYANMAR),
    (0xAADF, W_INDIC),
    (0xAAFF, W_INDIC),
    (0xAB2F, W_ETHIOPIC),
    (0xAB6F, W_LATIN),
    (0xABBF, W_DEFAULT),
    (0xABFF, W_INDIC),
    (0xD7AF, W_HANGUL),
    (0xFAFF, W_CJK),
    (0xFDFF, W_ARABIC),
    (0xFE6F, W_DEFAULT),
    (0xFEFF, W_ARABIC),
    (0xFFEF, W_LATIN),
];

/// Phonetic weight of one character.
pub fn char_weight(c: char) -> f64 {
    let code = c as u32;
    if c.is_ascii_alphabetic() {
        return W_LATIN;
    }
    if code == 32 {
        return W_SPACE;
    }
    if code == 0x0640 {
        return W_MARK; // Arabic tatweel
    }
    match get_general_category(c) {
        G::NonspacingMark | G::SpacingMark | G::EnclosingMark => return W_MARK,
        G::ConnectorPunctuation
        | G::DashPunctuation
        | G::OpenPunctuation
        | G::ClosePunctuation
        | G::InitialPunctuation
        | G::FinalPunctuation
        | G::OtherPunctuation
        | G::MathSymbol
        | G::CurrencySymbol
        | G::ModifierSymbol
        | G::OtherSymbol => return W_PUNCT,
        G::SpaceSeparator | G::LineSeparator | G::ParagraphSeparator => return W_SPACE,
        G::DecimalNumber | G::LetterNumber | G::OtherNumber => return W_DIGIT,
        _ => {}
    }
    // bisect_left over the block end points
    let idx = RANGES.partition_point(|(end, _)| *end < code);
    if idx < RANGES.len() {
        return RANGES[idx].1;
    }
    if code > 0x20000 {
        return W_CJK;
    }
    W_DEFAULT
}

/// Sum of character weights after NFC normalisation.
pub fn total_weight(text: &str) -> f64 {
    text.nfc().map(char_weight).sum()
}

/// Estimate how long `target` takes to say, in the same unit as
/// `ref_duration` (OmniVoice passes audio frames), from a reference pair.
pub fn estimate_duration(target: &str, ref_text: &str, ref_duration: f64) -> f64 {
    const LOW_THRESHOLD: f64 = 50.0;
    const BOOST_STRENGTH: f64 = 3.0;
    if ref_duration <= 0.0 || ref_text.is_empty() {
        return 0.0;
    }
    let ref_weight = total_weight(ref_text);
    if ref_weight == 0.0 {
        return 0.0;
    }
    let speed_factor = ref_weight / ref_duration;
    let estimated = total_weight(target) / speed_factor;
    if estimated < LOW_THRESHOLD {
        LOW_THRESHOLD * (estimated / LOW_THRESHOLD).powf(1.0 / BOOST_STRENGTH)
    } else {
        estimated
    }
}

/// OmniVoice's `_estimate_target_tokens`: number of 25 Hz audio frames to
/// generate for `text`, given an optional reference transcript and its
/// length in frames.
pub fn estimate_target_tokens(
    text: &str,
    ref_text: Option<&str>,
    ref_frames: Option<usize>,
    speed: f64,
) -> usize {
    let (ref_text, ref_frames) = match (ref_text, ref_frames) {
        (Some(t), Some(n)) if !t.is_empty() => (t, n as f64),
        _ => ("Nice to meet you.", 25.0),
    };
    let mut est = estimate_duration(text, ref_text, ref_frames);
    if speed > 0.0 && speed != 1.0 {
        est /= speed;
    }
    (est as i64).max(1) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_by_script() {
        assert_eq!(char_weight('a'), 1.0);
        assert_eq!(char_weight(' '), 0.2);
        assert_eq!(char_weight(','), 0.5);
        assert_eq!(char_weight('7'), 3.5);
        assert_eq!(char_weight('你'), 3.0);
        assert_eq!(char_weight('ア'), 2.2);
        assert_eq!(char_weight('\u{0301}'), 0.0);
        assert_eq!(char_weight('é'), 1.0);
    }

    #[test]
    fn nfd_is_normalised() {
        assert_eq!(total_weight("e\u{0301}"), total_weight("é"));
    }
}
