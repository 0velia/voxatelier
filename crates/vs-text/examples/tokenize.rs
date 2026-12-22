//! cargo run -p vs-text --example tokenize -- <tokenizer.json> "text"
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tok = vs_text::Tokenizer::from_file(&args[1]).expect("load tokenizer");
    let text = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "Halo, apa kabar?".into());
    let t = std::time::Instant::now();
    let ids = tok.encode(&text);
    println!(
        "{} tokens in {:?}: {:?}",
        ids.len(),
        t.elapsed(),
        &ids[..ids.len().min(40)]
    );
    println!("decoded: {}", tok.decode(&ids));
}
