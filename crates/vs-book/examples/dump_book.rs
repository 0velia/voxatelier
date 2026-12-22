//! Print how a book file is split into chapters and paragraphs.
//!     cargo run -p vs-book --example dump_book -- path/to/book.epub
fn main() {
    let path = std::env::args().nth(1).expect("usage: dump_book <file>");
    match vs_book::import(std::path::Path::new(&path)) {
        Ok(book) => {
            println!("TITLE: {}", book.title);
            for (i, ch) in book.chapters.iter().enumerate() {
                println!("\n== {} · {} ({} paragraphs, {} chars)", i + 1, ch.title, ch.paragraphs(), ch.chars());
                for b in &ch.blocks {
                    match b {
                        vs_book::Block::Para(t) => {
                            let short: String = t.chars().take(110).collect();
                            println!("  - {short}{}", if t.chars().count() > 110 { "…" } else { "" });
                        }
                        vs_book::Block::Break => println!("  ~~ break ~~"),
                    }
                }
            }
        }
        Err(e) => eprintln!("error: {e}"),
    }
}
