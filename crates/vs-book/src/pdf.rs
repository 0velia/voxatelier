//! PDF (text-based; scanned PDFs need OCR first).

use crate::text::{text_to_chapters, LineMode};
use crate::{Book, ImportError};

pub fn import(bytes: &[u8], fallback_title: &str) -> Result<Book, ImportError> {
    // pdf-extract can panic on unusual files; turn that into an error
    let owned = bytes.to_vec();
    let result = std::panic::catch_unwind(move || pdf_extract::extract_text_from_mem(&owned));
    let text = match result {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => return Err(ImportError::invalid("PDF", e)),
        Err(_) => return Err(ImportError::invalid("PDF", "the text could not be extracted")),
    };
    let mut chapters = text_to_chapters(&text, LineMode::Wrapped, crate::text::OPENING);
    if chapters.len() == 1 && chapters[0].title == crate::text::OPENING {
        chapters[0].title = fallback_title.to_string();
    }
    Ok(Book { title: fallback_title.to_string(), chapters })
}
