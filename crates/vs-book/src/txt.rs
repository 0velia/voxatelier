//! Plain text and Markdown.

use crate::text::{guess_mode, text_to_chapters};
use crate::Book;

/// Decode text in UTF-8 / UTF-16 (with BOM), falling back to Windows-1252.
pub fn decode(bytes: &[u8]) -> String {
    if let Some((enc, bom)) = encoding_rs::Encoding::for_bom(bytes) {
        let (t, _) = enc.decode_without_bom_handling(&bytes[bom..]);
        return t.into_owned();
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) => encoding_rs::WINDOWS_1252.decode(bytes).0.into_owned(),
    }
}

pub fn import(bytes: &[u8], fallback_title: &str) -> Book {
    let text = decode(bytes);
    let mut chapters = text_to_chapters(&text, guess_mode(&text), crate::text::OPENING);
    if chapters.len() == 1 && chapters[0].title == crate::text::OPENING {
        chapters[0].title = fallback_title.to_string();
    }
    Book { title: fallback_title.to_string(), chapters }
}
