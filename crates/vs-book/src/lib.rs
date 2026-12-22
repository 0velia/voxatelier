//! Import books for narration: plain text, Word (.docx), EPUB and PDF.
//!
//! Every format ends up as a [`Book`]: chapters made of paragraphs, ready to
//! be spoken one paragraph at a time. Scene breaks (`* * *`, `◇◇◇`) are kept
//! as [`Block::Break`] so the narration can pause there.

mod docx;
mod epub;
mod pdf;
mod text;
mod txt;
mod xml;

use std::path::Path;

use serde::{Deserialize, Serialize};

pub use text::{is_chapter_heading, is_scene_break, split_long, text_to_chapters, LineMode};

#[derive(Debug, thiserror::Error)]
pub enum ImportError {
    #[error("cannot read the file: {0}")]
    Io(#[from] std::io::Error),
    #[error("unsupported file type \"{0}\" (use txt, docx, epub or pdf)")]
    Unsupported(String),
    #[error("the file is damaged or not a valid {format}: {detail}")]
    Invalid { format: &'static str, detail: String },
    #[error("no readable text was found in the file{0}")]
    Empty(&'static str),
}

impl ImportError {
    pub(crate) fn invalid(format: &'static str, detail: impl ToString) -> Self {
        Self::Invalid { format, detail: detail.to_string() }
    }
}

/// One unit of narration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Block {
    Para(String),
    /// A scene break: a longer pause, nothing is spoken.
    Break,
}

impl Block {
    pub fn text(&self) -> Option<&str> {
        match self {
            Block::Para(t) => Some(t),
            Block::Break => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chapter {
    pub title: String,
    pub blocks: Vec<Block>,
}

impl Chapter {
    pub fn new(title: impl Into<String>) -> Self {
        Self { title: title.into(), blocks: Vec::new() }
    }

    pub fn paragraphs(&self) -> usize {
        self.blocks.iter().filter(|b| matches!(b, Block::Para(_))).count()
    }

    pub fn chars(&self) -> usize {
        self.blocks.iter().filter_map(|b| b.text()).map(|t| t.chars().count()).sum()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Book {
    pub title: String,
    pub chapters: Vec<Chapter>,
}

/// Longest paragraph kept in one piece; longer ones are split at sentence ends
/// so a bad take can be redone without regenerating a whole page.
pub const MAX_PARAGRAPH_CHARS: usize = 900;

/// Import a book from a file, picking the format from the extension.
pub fn import(path: &Path) -> Result<Book, ImportError> {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let bytes = std::fs::read(path)?;
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "Book".into());
    import_bytes(&ext, &bytes, &stem)
}

/// Import from memory. `ext` is the lowercase file extension, `fallback_title`
/// is used when the file has no title of its own.
pub fn import_bytes(ext: &str, bytes: &[u8], fallback_title: &str) -> Result<Book, ImportError> {
    let mut book = match ext {
        "txt" | "text" | "md" => txt::import(bytes, fallback_title),
        "docx" => docx::import(bytes, fallback_title)?,
        "epub" => epub::import(bytes, fallback_title)?,
        "pdf" => pdf::import(bytes, fallback_title)?,
        other => return Err(ImportError::Unsupported(other.to_string())),
    };
    finish(&mut book);
    if book.chapters.iter().all(|c| c.paragraphs() == 0) {
        return Err(ImportError::Empty(if ext == "pdf" {
            " (a scanned PDF has only pictures of text and needs OCR first)"
        } else {
            ""
        }));
    }
    Ok(book)
}

/// A "chapter" with almost no text is almost always a false heading (a line
/// like "Extra" or "Part 2" inside the text). Put it back into its neighbour,
/// keeping its heading as a paragraph.
fn merge_tiny_chapters(chapters: &mut Vec<Chapter>) {
    let mut i = 0;
    while i < chapters.len() {
        let words: usize = chapters[i].blocks.iter().filter_map(|b| b.text()).map(|t| t.split_whitespace().count()).sum();
        let tiny = words <= 6 && chapters.len() > 1 && chapters[i].title != text::OPENING;
        if !tiny {
            i += 1;
            continue;
        }
        let mut ch = chapters.remove(i);
        let mut blocks = Vec::new();
        if !ch.title.is_empty() && !ch.title.starts_with("Part ") {
            blocks.push(Block::Para(ch.title.clone()));
        }
        blocks.append(&mut ch.blocks);
        if i > 0 {
            chapters[i - 1].blocks.extend(blocks);
        } else if let Some(next) = chapters.first_mut() {
            // before the first real chapter: keep it in front of that chapter
            blocks.extend(next.blocks.drain(..));
            next.blocks = blocks;
        }
    }
}

/// Shared clean-up: drop empty chapters, merge repeated breaks, split long
/// paragraphs, trim breaks at chapter edges.
fn finish(book: &mut Book) {
    for ch in &mut book.chapters {
        // the chapter heading repeated as its first paragraph
        let first_para = ch.blocks.iter().position(|b| matches!(b, Block::Para(_)));
        if let Some(i) = first_para {
            if let Block::Para(t) = &ch.blocks[i] {
                if text::same_words(t, &ch.title) {
                    ch.blocks.remove(i);
                }
            }
        }
        // rejoin sentences broken over several paragraphs (runs between breaks)
        let mut runs: Vec<Block> = Vec::with_capacity(ch.blocks.len());
        let mut run: Vec<String> = Vec::new();
        for b in ch.blocks.drain(..) {
            match b {
                Block::Para(t) => {
                    let t = text::clean_paragraph(&t);
                    if !t.is_empty() {
                        run.push(t);
                    }
                }
                Block::Break => {
                    runs.extend(text::reflow(std::mem::take(&mut run)).into_iter().map(Block::Para));
                    runs.push(Block::Break);
                }
            }
        }
        runs.extend(text::reflow(run).into_iter().map(Block::Para));

        let mut out: Vec<Block> = Vec::with_capacity(runs.len());
        for b in runs {
            match b {
                Block::Break => {
                    if matches!(out.last(), Some(Block::Para(_))) {
                        out.push(Block::Break);
                    }
                }
                Block::Para(t) => {
                    for piece in split_long(&t, MAX_PARAGRAPH_CHARS) {
                        out.push(Block::Para(piece));
                    }
                }
            }
        }
        // the chapter heading repeated as its first paragraph
        if let Some(Block::Para(first)) = out.first() {
            if text::same_words(first, &ch.title) {
                out.remove(0);
            }
        }
        while matches!(out.last(), Some(Block::Break)) {
            out.pop();
        }
        ch.blocks = out;
        ch.title = text::clean_paragraph(&ch.title);
    }
    book.chapters.retain(|c| c.paragraphs() > 0);
    // text before the first chapter that is just one short line: the book title
    if book.chapters.len() > 1 && book.chapters[0].title == text::OPENING {
        if let [Block::Para(t)] = book.chapters[0].blocks.as_slice() {
            if t.chars().count() <= 80 && !t.ends_with(['.', '!', '?', '…', '"', '”']) {
                book.title = t.clone();
                book.chapters.remove(0);
            }
        }
    }
    merge_tiny_chapters(&mut book.chapters);
    for (i, ch) in book.chapters.iter_mut().enumerate() {
        if ch.title.is_empty() {
            ch.title = format!("Part {}", i + 1);
        }
    }
    book.title = text::clean_paragraph(&book.title);
}
