//! Import the sample books made by tools/make_book_samples.py.

use std::path::PathBuf;

use vs_book::{import, Block, Book};

fn load(name: &str) -> Book {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
    import(&p).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn titles(b: &Book) -> Vec<&str> {
    b.chapters.iter().map(|c| c.title.as_str()).collect()
}

fn paras(b: &Book, ch: usize) -> Vec<&str> {
    b.chapters[ch].blocks.iter().filter_map(|x| x.text()).collect()
}

const FIRST: &str = "Hujan turun sejak pagi. Aku berdiri di depan gerbang sekolah, menunggu seseorang yang mungkin tidak akan datang.";

#[test]
fn txt_utf16_per_line() {
    let b = load("sample-utf16.txt");
    assert_eq!(b.title, "Hujan di Kota Kecil");
    assert_eq!(titles(&b), ["Bab 1: Pertemuan", "Bab 2: Janji"]);
    assert_eq!(paras(&b, 0)[0], FIRST);
    assert_eq!(b.chapters[0].blocks[2], Block::Break);
    // the long paragraph is split into pieces under the limit
    let long: Vec<&str> = paras(&b, 1)[2..].to_vec();
    assert!(long.len() >= 2);
    assert!(long.iter().all(|p| p.chars().count() <= vs_book::MAX_PARAGRAPH_CHARS));
}

#[test]
fn txt_windows_1252_blank_lines() {
    let b = load("sample-1252.txt");
    assert_eq!(titles(&b), ["Prolog"]);
    assert_eq!(paras(&b, 0), ["Café itu sepi. Baris kedua paragraf.", "Paragraf berikutnya."]);
}

#[test]
fn docx_headings() {
    let b = load("sample.docx");
    assert_eq!(b.title, "Hujan di Kota Kecil");
    assert_eq!(titles(&b), ["Opening", "Bab 1: Pertemuan", "Bab 2: Janji"]);
    assert_eq!(paras(&b, 0), ["Untuk semua yang menunggu."]);
    assert_eq!(paras(&b, 1)[0], FIRST);
    assert_eq!(paras(&b, 1)[1], "“Kamu masih di sini?” tanya Rin sambil menutup payungnya.");
    // a line break in the middle of a sentence is joined back
    assert_eq!(&paras(&b, 2)[2..], ["Baris satu baris dua"]);
}

#[test]
fn epub_spine_toc_and_split_chapters() {
    let b = load("sample.epub");
    assert_eq!(b.title, "Hujan di Kota Kecil");
    // cover (no text) and the table of contents page are skipped, ch1b joins chapter 1
    assert_eq!(titles(&b), ["Bab 1: Pertemuan", "Bab 2: Janji", "Epilog"]);
    assert_eq!(paras(&b, 0).len(), 4);
    assert_eq!(paras(&b, 0)[3], "Malam pun tiba…");
    assert!(b.chapters[0].blocks.contains(&Block::Break));
    assert_eq!(&paras(&b, 1)[2..], ["Selesai.", "Benar-benar selesai."]);
    // repeated title removed, ruby reading dropped
    assert_eq!(paras(&b, 2), ["Bertahun-tahun kemudian, aku masih ingat hujan itu. 雨"]);
}

#[test]
fn pdf_wrapped_text() {
    let b = load("sample.pdf");
    assert_eq!(titles(&b), ["Bab 1: Pertemuan", "Bab 2: Janji"]);
    assert_eq!(paras(&b, 0)[0], FIRST);
    assert_eq!(paras(&b, 0).len(), 3);
    assert!(paras(&b, 0)[2].starts_with("Aku hanya mengangguk.") && paras(&b, 0)[2].ends_with("sejak minggu lalu."));
    assert_eq!(paras(&b, 1).len(), 2);
}

#[test]
fn unsupported_and_empty() {
    assert!(matches!(vs_book::import_bytes("doc", b"x", "x"), Err(vs_book::ImportError::Unsupported(_))));
    assert!(matches!(vs_book::import_bytes("txt", b"  \n\n ", "x"), Err(vs_book::ImportError::Empty(_))));
    assert!(matches!(vs_book::import_bytes("epub", b"not a zip", "x"), Err(vs_book::ImportError::Invalid { .. })));
}

#[test]
fn broken_lines_running_heads_and_false_headings() {
    // hard-wrapped text: every line is a "paragraph" in per-line mode
    let txt = "Bab 1\nHujan turun sejak pagi dan aku berdiri di\ndepan gerbang sekolah, menunggu\nseseorang.\n\u{201c}Kamu masih di sini?\u{201d} tanya Rin.\nAku mengangguk.\nLalu kami pulang bersama anak-\nanak yang lain.\nExtra\nYa.\n";
    let b = vs_book::import_bytes("txt", txt.as_bytes(), "x").unwrap();
    assert_eq!(b.chapters.len(), 1, "{:?}", b.chapters.iter().map(|c| &c.title).collect::<Vec<_>>());
    let p = paras(&b, 0);
    assert_eq!(p[0], "Hujan turun sejak pagi dan aku berdiri di depan gerbang sekolah, menunggu seseorang.");
    assert_eq!(p[1], "\u{201c}Kamu masih di sini?\u{201d} tanya Rin.");
    assert!(p.iter().any(|x| x.contains("anak-anak yang lain.")), "{p:?}");

    // PDF text with a running head on every page and a repeated chapter heading
    let mut pdf = String::from("Bab 1\n\n");
    for page in 1..=4 {
        pdf += &format!("Hujan di Kota Kecil\nIni halaman {page} dan kalimatnya cukup panjang untuk sebuah baris yang\npenuh di dalam buku ini sampai akhir.\n\n{page}\n\u{c}Bab 1\n");
    }
    let chapters = vs_book::text_to_chapters(&pdf, vs_book::LineMode::Wrapped, "Opening");
    assert_eq!(chapters.len(), 1, "{chapters:?}");
    let all: Vec<&str> = chapters[0].blocks.iter().filter_map(|b| b.text()).collect();
    assert_eq!(all.len(), 4, "{all:?}");
    assert!(all.iter().all(|p| p.starts_with("Ini halaman") && p.ends_with("sampai akhir.")), "{all:?}");
}
