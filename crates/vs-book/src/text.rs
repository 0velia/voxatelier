//! Text helpers shared by all importers.

use std::sync::OnceLock;

use regex::Regex;

use crate::{Block, Chapter};

/// Placeholder title for text that comes before the first chapter heading.
pub const OPENING: &str = "Opening";

/// Same words ignoring case and punctuation ("Epilog." == "EPILOG").
pub fn same_words(a: &str, b: &str) -> bool {
    let norm = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect::<String>();
    let (a, b) = (norm(a), norm(b));
    !a.is_empty() && a == b
}

/// Collapse all whitespace (including no-break and zero-width spaces) and trim.
pub fn clean_paragraph(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut space = false;
    for c in s.chars() {
        let c = match c {
            '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}' | '\u{ad}' => continue,
            c if c.is_whitespace() => ' ',
            c if c.is_control() => continue,
            c => c,
        };
        if c == ' ' {
            space = true;
        } else {
            if space && !out.is_empty() {
                out.push(' ');
            }
            space = false;
            out.push(c);
        }
    }
    out
}

/// A line made only of decoration, like `* * *`, `***`, `◇◇◇` or `~ ~ ~`.
pub fn is_scene_break(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() || t.chars().filter(|c| !c.is_whitespace()).count() > 24 {
        return false;
    }
    let deco = |c: char| "*#~-=_+◇◆○●•·◎☆★♢♦❖✦✧※〇◯…. ".contains(c);
    t.chars().all(deco)
        && (t.chars().filter(|c| !c.is_whitespace()).count() >= 3
            || t.chars().any(|c| "◇◆○●☆★♢♦❖✦✧※〇◯…".contains(c)))
}

fn heading_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?ix)^(
                (bab|chapter|ch\.|chap\.|bagian|part|volume|vol\.|jilid|episode|ep\.|act|babak)\s*[\dIVXLCDM]+\b\s*([:：\-—–.]?\s*.{0,60})
              | (bab|chapter|bagian|part)\s+(satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|one|two|three|four|five|six|seven|eight|nine|ten)\b\s*([:：\-—–.]\s*.{0,60})?
              | (prolog|prologue|epilog|epilogue|interlude|intermezzo|intermission|afterword|kata\s+penutup|kata\s+pengantar|penutup|pendahuluan|side\s+story|cerita\s+sampingan|cerita\s+tambahan|extra|bonus|ekstra|special|spesial)\b\s*[\dIVX]*\s*([:：\-—–.]\s*.{0,60})?
              | 第.{1,8}[章話话部巻卷幕].*
              | 제\s*\d+\s*[장화].*
            )$",
        )
        .unwrap()
    })
}

/// A short line that starts a chapter: "Bab 3", "Chapter 12: The Gate",
/// "Prolog", "Epilogue", "第三章".
pub fn is_chapter_heading(line: &str) -> bool {
    let t = line.trim().trim_start_matches('#').trim();
    !t.is_empty() && t.chars().count() <= 80 && heading_re().is_match(t)
}

fn ends_sentence(s: &str) -> bool {
    let t = s.trim_end_matches(|c: char| "\"'”’»」』)]".contains(c) || c.is_whitespace());
    t.ends_with(['.', '!', '?', '…', ':', ';', '。', '！', '？'])
}

/// Split text into sentences, keeping closing quotes with their sentence.
fn sentences(t: &str) -> Vec<String> {
    let chars: Vec<char> = t.chars().collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        cur.push(c);
        if matches!(c, '.' | '!' | '?' | '…' | '。' | '！' | '？') {
            // take repeated punctuation and closing quotes
            while i + 1 < chars.len() && (matches!(chars[i + 1], '.' | '!' | '?' | '…') || "\"'”’»」』)".contains(chars[i + 1])) {
                i += 1;
                cur.push(chars[i]);
            }
            if i + 1 >= chars.len() || chars[i + 1].is_whitespace() {
                out.push(cur.trim().to_string());
                cur.clear();
            }
        }
        i += 1;
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Split a long paragraph into pieces of at most `max` characters at sentence
/// ends (or, for a single huge sentence, at commas and then spaces).
pub fn split_long(t: &str, max: usize) -> Vec<String> {
    if t.chars().count() <= max {
        return vec![t.to_string()];
    }
    let mut units: Vec<String> = Vec::new();
    for s in sentences(t) {
        if s.chars().count() <= max {
            units.push(s);
            continue;
        }
        // break an over-long sentence at commas, then at spaces
        let mut cur = String::new();
        for word in s.split(' ') {
            if !cur.is_empty() && cur.chars().count() + 1 + word.chars().count() > max {
                units.push(std::mem::take(&mut cur));
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(word);
            if cur.chars().count() > max / 2 && word.ends_with([',', ';']) {
                units.push(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            units.push(cur);
        }
    }
    // greedy grouping, aiming for even pieces
    let total: usize = units.iter().map(|u| u.chars().count() + 1).sum();
    let pieces = total.div_ceil(max).max(1);
    let target = total / pieces;
    let mut out = Vec::new();
    let mut cur = String::new();
    for u in units {
        let n = cur.chars().count();
        if !cur.is_empty() && (n + 1 + u.chars().count() > max || n >= target) {
            out.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(&u);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// How lines of plain text form paragraphs.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum LineMode {
    /// Every non-empty line is a paragraph.
    PerLine,
    /// Paragraphs are separated by blank lines; lines inside are joined.
    BlankLines,
    /// Text from a PDF: wrapped lines, page numbers, hyphenation.
    Wrapped,
}

/// Pick a mode for plain text: line-per-paragraph when blank lines are rare.
pub fn guess_mode(text: &str) -> LineMode {
    let mut filled = 0usize;
    let mut blank = 0usize;
    for l in text.lines() {
        if l.trim().is_empty() {
            blank += 1
        } else {
            filled += 1
        }
    }
    if filled > 0 && (blank as f32) < filled as f32 * 0.15 {
        LineMode::PerLine
    } else {
        LineMode::BlankLines
    }
}

/// Append `next` to `out` with a space, undoing end-of-line hyphenation
/// ("pe-" + "muda" → "pemuda") but keeping Indonesian reduplication
/// ("anak-" + "anak" → "anak-anak").
pub fn join_text(out: &mut String, next: &str) {
    let next = next.trim();
    if next.is_empty() {
        return;
    }
    if out.ends_with('-') && !out.ends_with(" -") && !out.ends_with("--") && next.starts_with(|c: char| c.is_lowercase()) {
        let before: String = out[..out.len() - 1].chars().rev().take_while(|c| c.is_alphabetic()).collect::<Vec<_>>().into_iter().rev().collect();
        let after: String = next.chars().take_while(|c| c.is_alphabetic()).collect();
        let redup = !before.is_empty() && (after.to_lowercase().starts_with(&before.to_lowercase()) || before.to_lowercase().starts_with(&after.to_lowercase()));
        if !redup {
            out.pop();
        }
        out.push_str(next);
        return;
    }
    if !out.is_empty() {
        out.push(' ');
    }
    out.push_str(next);
}

/// Join wrapped lines into one paragraph.
fn join_lines(lines: &[&str]) -> String {
    let mut out = String::new();
    for l in lines {
        join_text(&mut out, l);
    }
    out
}

/// Does this paragraph end where a paragraph can end (a sentence end, a
/// closing quote or bracket, a dash cutting speech off)?
pub fn is_complete(s: &str) -> bool {
    let t = s.trim_end();
    ends_sentence(t)
        || t.ends_with(['"', '”', '’', '»', '」', '』', ')', ']', '—', '–', '~', '♪', '*', '’'])
        || t.ends_with("--")
}

/// Should paragraph `b` be joined onto `a`? Yes when `a` stops mid-sentence,
/// or `b` carries on in lowercase ("…sekolah" + "dan pulang.").
pub fn continues(a: &str, b: &str) -> bool {
    let b = b.trim_start();
    let Some(first) = b.chars().next() else { return false };
    if is_scene_break(b) || is_chapter_heading(b) {
        return false;
    }
    if first.is_lowercase() {
        return true;
    }
    !is_complete(a)
}

/// Rejoin paragraphs that were broken in the middle of a sentence, e.g. text
/// with a hard line break every 70 characters or a PDF line per paragraph.
pub fn reflow(paras: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(paras.len());
    for p in paras {
        match out.last_mut() {
            Some(prev) if continues(prev, &p) => join_text(prev, &p),
            _ => out.push(p),
        }
    }
    out
}

/// Short lines repeated on many pages of a PDF: running heads and feet
/// (book title, chapter name, author), which must not be read.
fn running_heads(lines: &[&str]) -> std::collections::HashSet<String> {
    let mut count: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for l in lines {
        let t = l.trim();
        if t.is_empty() || t.chars().count() > 70 || is_scene_break(t) || ends_sentence(t) {
            continue;
        }
        // "Bab 1 Pertemuan 23" and "Bab 1 Pertemuan 24" are the same head
        let key = t.trim_end_matches(|c: char| c.is_ascii_digit() || c.is_whitespace() || c == '|' || c == '-').to_lowercase();
        if key.chars().filter(|c| c.is_alphabetic()).count() >= 2 {
            *count.entry(key).or_default() += 1;
        }
    }
    count.into_iter().filter(|(_, n)| *n >= 3).map(|(k, _)| k).collect()
}

fn is_page_number(l: &str) -> bool {
    let t = l.trim();
    if t.is_empty() || t.chars().count() > 14 {
        return false;
    }
    let t = t.trim_matches(|c: char| c == '-' || c == '—' || c == '|' || c.is_whitespace());
    let lower = t.to_lowercase();
    let t = lower.strip_prefix("page").or_else(|| lower.strip_prefix("halaman")).or_else(|| lower.strip_prefix("hal.")).unwrap_or(&lower).trim();
    !t.is_empty() && (t.chars().all(|c| c.is_ascii_digit()) || t.split('/').all(|p| !p.trim().is_empty() && p.trim().chars().all(|c| c.is_ascii_digit())))
}

/// Turn plain text into chapters.
pub fn text_to_chapters(text: &str, mode: LineMode, first_title: &str) -> Vec<Chapter> {
    let text = text.replace("\r\n", "\n").replace('\r', "\n").replace('\u{c}', "\n\n");
    let lines: Vec<&str> = text.lines().collect();

    // 1. group lines into raw blocks
    let mut raw: Vec<String> = Vec::new();
    match mode {
        LineMode::PerLine => {
            raw.extend(lines.iter().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()));
        }
        LineMode::BlankLines | LineMode::Wrapped => {
            // in PDFs a paragraph often ends with a line clearly shorter than the
            // others that ends a sentence
            let typical = {
                let mut lens: Vec<usize> = lines.iter().map(|l| l.trim().chars().count()).filter(|&n| n > 0).collect();
                lens.sort_unstable();
                lens.get(lens.len() * 4 / 5).copied().unwrap_or(0)
            };
            let heads = if mode == LineMode::Wrapped { running_heads(&lines) } else { Default::default() };
            let mut cur: Vec<&str> = Vec::new();
            for l in &lines {
                if mode == LineMode::Wrapped && is_page_number(l) {
                    continue;
                }
                if !heads.is_empty() {
                    let key = l.trim().trim_end_matches(|c: char| c.is_ascii_digit() || c.is_whitespace() || c == '|' || c == '-').to_lowercase();
                    // keep the first time a chapter heading appears; drop page repeats
                    if heads.contains(&key) && !(is_chapter_heading(l) && !raw.iter().any(|r| same_words(r, l.trim()))) {
                        continue;
                    }
                }
                let t = l.trim();
                // headings and scene breaks stand alone even without blank lines around them
                let standalone = is_chapter_heading(t) || is_scene_break(t);
                if t.is_empty() || standalone {
                    if !cur.is_empty() {
                        raw.push(join_lines(&cur));
                        cur.clear();
                    }
                    if standalone {
                        raw.push(t.to_string());
                    }
                    continue;
                }
                cur.push(l);
                if mode == LineMode::Wrapped && typical >= 30 && ends_sentence(t) && (t.chars().count() as f32) < typical as f32 * 0.75 {
                    raw.push(join_lines(&cur));
                    cur.clear();
                }
            }
            if !cur.is_empty() {
                raw.push(join_lines(&cur));
            }
        }
    }

    let items: Vec<(bool, String)> = raw.into_iter().map(|r| (false, r)).collect();
    blocks_to_chapters(items, first_title)
}

/// "Bab 1" again inside chapter "Bab 1: Pertemuan".
fn heading_repeats(title: &str, heading: &str) -> bool {
    let norm = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect::<String>();
    let t = norm(title);
    let mut candidates = vec![norm(heading)];
    // "Bab 1 Pertemuan 23": drop a trailing page number when the rest still has one
    let mut words: Vec<&str> = heading.split_whitespace().collect();
    if words.len() > 2 && words.last().is_some_and(|w| w.chars().all(|c| c.is_ascii_digit())) {
        words.pop();
        if words.iter().any(|w| w.chars().any(|c| c.is_ascii_digit())) {
            candidates.push(norm(&words.join(" ")));
        }
    }
    candidates.iter().any(|h| !h.is_empty() && (t == *h || (t.starts_with(h.as_str()) && h.chars().any(|c| c.is_ascii_digit()))))
}

/// Build chapters from (is_heading, text) items. Items that look like chapter
/// headings ("Bab 3") count as headings too.
pub fn blocks_to_chapters(raw: Vec<(bool, String)>, first_title: &str) -> Vec<Chapter> {
    let mut chapters: Vec<Chapter> = Vec::new();
    let mut cur = Chapter::new(first_title);
    let mut i = 0;
    while i < raw.len() {
        let (styled, b) = (&raw[i].0, raw[i].1.trim());
        let b = b.strip_prefix("# ").or_else(|| b.strip_prefix("## ")).unwrap_or(b);
        if b.is_empty() {
            i += 1;
            continue;
        }
        if (*styled || is_chapter_heading(b)) && cur.paragraphs() > 0 && heading_repeats(&cur.title, b) {
            // the same heading again (a page header): not a new chapter
            i += 1;
            continue;
        }
        if *styled || is_chapter_heading(b) {
            if cur.paragraphs() > 0 {
                chapters.push(std::mem::replace(&mut cur, Chapter::new("")));
            }
            let mut title = b.trim_start_matches('#').trim().to_string();
            if cur.paragraphs() == 0 && !cur.title.is_empty() && cur.title != first_title && *styled {
                // two heading lines in a row: "Bab 1" + "Pertemuan"
                title = format!("{}: {}", cur.title, title);
            }
            // "Bab 1" followed by a short subtitle line: "Bab 1: Pertemuan"
            if let Some((next_styled, next)) = raw.get(i + 1) {
                let n = next.trim();
                let short = !next_styled && !n.is_empty() && n.chars().count() <= 60 && !ends_sentence(n)
                    && !n.starts_with(['"', '“', '「', '\'', '‘', '—', '-'])
                    && !is_chapter_heading(n) && !is_scene_break(n) && n.split_whitespace().count() <= 6
                    && n.chars().count() <= 45
                    && !n.ends_with(',')
                    // a line that carries on into the next one is text, not a subtitle
                    && !raw.get(i + 2).is_some_and(|(_, after)| after.trim_start().starts_with(|c: char| c.is_lowercase()));
                if short {
                    // "Bab 1" + "Pertemuan" → "Bab 1: Pertemuan"; a heading that
                    // already has words after its number was just wrapped
                    let sep = if title.ends_with([':', '-', '—', '.']) || title.split_whitespace().count() > 2 { " " } else { ": " };
                    title = format!("{title}{sep}{n}");
                    i += 1;
                }
            }
            cur.title = title;
        } else if is_scene_break(b) {
            cur.blocks.push(Block::Break);
        } else {
            cur.blocks.push(Block::Para(b.to_string()));
        }
        i += 1;
    }
    if cur.paragraphs() > 0 {
        chapters.push(cur);
    }
    chapters
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headings() {
        for h in ["Bab 1", "BAB 12: Hujan", "Chapter 3 - The Gate", "Prolog", "Epilogue", "第三章", "Side Story: Rin", "# Bab 2", "Kata Penutup", "Bab Satu"] {
            assert!(is_chapter_heading(h), "{h}");
        }
        for h in ["Babak belur dia pulang.", "Prolog itu dimulai dengan hujan.", "Bab 2 dimulai ketika semua orang sudah tidur dan rumah itu sunyi sekali sejak pagi tadi.", "Prologue was long and the night was too, and they kept talking about everything until dawn came over the hills", "Bab itu", "Chapter and verse."] {
            assert!(!is_chapter_heading(h), "{h}");
        }
    }

    #[test]
    fn breaks() {
        for b in ["* * *", "***", "◇◇◇", "◆", "~~~", "- - -", "#"] {
            assert_eq!(is_scene_break(b), b != "#", "{b}");
        }
        // a line of only dots is a silent beat, not something to read aloud
        assert!(is_scene_break("..."));
        assert!(is_scene_break("……"));
        assert!(!is_scene_break("Ya."));
    }

    #[test]
    fn splitting() {
        let s = "Satu dua tiga. ".repeat(100);
        let parts = split_long(s.trim(), 300);
        assert!(parts.len() >= 5);
        assert!(parts.iter().all(|p| p.chars().count() <= 300 && p.ends_with('.')));
        assert_eq!(parts.join(" "), s.trim());
        // quotes stay with their sentence
        let q = format!("{} \"Benar?\" katanya. {}", "a".repeat(10), "Kata kata. ".repeat(80));
        let parts = split_long(q.trim(), 200);
        assert!(parts[0].contains("\"Benar?\""));
    }

    #[test]
    fn per_line_and_subtitles() {
        let t = "Judul Buku\nBab 1\nPertemuan\nHujan turun.\n\"Halo,\" katanya.\n* * *\nPagi datang.\nBab 2\nIa pergi.";
        let ch = text_to_chapters(t, guess_mode(t), "Awal");
        assert_eq!(ch.len(), 3);
        assert_eq!(ch[0].title, "Awal");
        assert_eq!(ch[1].title, "Bab 1: Pertemuan");
        assert_eq!(ch[1].blocks.len(), 4);
        assert_eq!(ch[1].blocks[2], Block::Break);
        assert_eq!(ch[2].title, "Bab 2");
    }

    #[test]
    fn wrapped_pdf_text() {
        let t = "Bab 1\n\nIni adalah kalimat yang pan-\njang sekali dan terus\nberlanjut.\n\n12\n\nParagraf kedua.\n";
        let ch = text_to_chapters(t, LineMode::Wrapped, "x");
        assert_eq!(ch[0].title, "Bab 1");
        assert_eq!(ch[0].blocks, vec![
            Block::Para("Ini adalah kalimat yang panjang sekali dan terus berlanjut.".into()),
            Block::Para("Paragraf kedua.".into())
        ]);
    }
}
