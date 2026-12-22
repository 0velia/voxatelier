//! Lenient (X)HTML / XML text extraction used by the EPUB and DOCX importers.

use quick_xml::events::Event;
use quick_xml::Reader;

/// A piece of readable text from an HTML document.
#[derive(Debug, Clone, PartialEq)]
pub enum HtmlBlock {
    Heading(u8, String),
    Para(String),
    /// `<hr>`: a scene break.
    Rule,
}

pub fn entity(name: &str) -> Option<&'static str> {
    Some(match name {
        "amp" => "&",
        "lt" => "<",
        "gt" => ">",
        "quot" => "\"",
        "apos" => "'",
        "nbsp" => " ",
        "ensp" | "emsp" | "thinsp" => " ",
        "hellip" => "…",
        "mdash" => "—",
        "ndash" => "–",
        "lsquo" => "‘",
        "rsquo" => "’",
        "ldquo" => "“",
        "rdquo" => "”",
        "laquo" => "«",
        "raquo" => "»",
        "bull" => "•",
        "middot" => "·",
        "copy" => "©",
        "reg" => "®",
        "trade" => "™",
        "deg" => "°",
        "times" => "×",
        "shy" | "zwsp" | "zwnj" | "zwj" => "",
        "eacute" => "é",
        "egrave" => "è",
        "aacute" => "á",
        "agrave" => "à",
        "oacute" => "ó",
        "uacute" => "ú",
        "iacute" => "í",
        "ouml" => "ö",
        "uuml" => "ü",
        "auml" => "ä",
        "ccedil" => "ç",
        "ntilde" => "ñ",
        _ => return None,
    })
}

/// Decode `&name;` and `&#n;` references in a string (for the regex fallback).
pub fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        match after.find(';').filter(|&j| j <= 10) {
            Some(j) => {
                let name = &after[..j];
                if let Some(c) = char_ref(name) {
                    out.push(c);
                } else if let Some(e) = entity(name) {
                    out.push_str(e);
                } else {
                    out.push('&');
                    out.push_str(name);
                    out.push(';');
                }
                rest = &after[j + 1..];
            }
            None => {
                out.push('&');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

fn char_ref(name: &str) -> Option<char> {
    let n = name.strip_prefix('#')?;
    let v = match n.strip_prefix(['x', 'X']) {
        Some(h) => u32::from_str_radix(h, 16).ok()?,
        None => n.parse().ok()?,
    };
    char::from_u32(v)
}

fn local(name: &str) -> String {
    name.rsplit(':').next().unwrap_or(name).to_ascii_lowercase()
}

const SKIP: &[&str] = &["head", "script", "style", "rt", "rp", "title", "svg", "math", "noscript", "template"];
const BLOCKS: &[&str] = &[
    "p", "div", "li", "blockquote", "section", "article", "aside", "header", "footer", "tr", "dd", "dt", "figcaption",
    "pre", "table", "ul", "ol", "body", "nav", "main", "figure", "td", "th",
];

struct Collector {
    out: Vec<HtmlBlock>,
    buf: String,
    heading: Option<u8>,
}

impl Collector {
    fn flush(&mut self) {
        let text = std::mem::take(&mut self.buf);
        for line in text.split('\n') {
            let t = crate::text::clean_paragraph(line);
            if t.is_empty() {
                continue;
            }
            match self.heading {
                Some(l) => self.out.push(HtmlBlock::Heading(l, t)),
                None => self.out.push(HtmlBlock::Para(t)),
            }
        }
    }

    fn open(&mut self, name: &str) {
        if let Some(l) = heading_level(name) {
            self.flush();
            self.heading = Some(l);
        } else if name == "br" {
            if self.heading.is_some() {
                self.buf.push(' ');
            } else {
                self.buf.push('\n');
            }
        } else if name == "hr" {
            self.flush();
            self.out.push(HtmlBlock::Rule);
        } else if BLOCKS.contains(&name) {
            self.flush();
        }
    }

    fn close(&mut self, name: &str) {
        if heading_level(name).is_some() {
            self.flush();
            self.heading = None;
        } else if BLOCKS.contains(&name) {
            self.flush();
        }
    }
}

fn heading_level(name: &str) -> Option<u8> {
    match name {
        "h1" => Some(1),
        "h2" => Some(2),
        "h3" => Some(3),
        "h4" => Some(4),
        "h5" => Some(5),
        "h6" => Some(6),
        _ => None,
    }
}

/// Readable blocks of an (X)HTML document, in order.
pub fn html_blocks(src: &str) -> Vec<HtmlBlock> {
    match html_blocks_strict(src) {
        Some(b) => b,
        None => html_blocks_fallback(src),
    }
}

fn html_blocks_strict(src: &str) -> Option<Vec<HtmlBlock>> {
    let mut r = Reader::from_str(src);
    r.config_mut().check_end_names = false;
    let mut c = Collector { out: Vec::new(), buf: String::new(), heading: None };
    let mut skip = 0usize;
    loop {
        match r.read_event() {
            Ok(Event::Start(e)) => {
                let n = local(e.name().as_ref());
                if skip > 0 || SKIP.contains(&n.as_str()) {
                    skip += 1;
                } else {
                    c.open(&n);
                }
            }
            Ok(Event::Empty(e)) => {
                let n = local(e.name().as_ref());
                if skip == 0 {
                    c.open(&n);
                    c.close(&n);
                }
            }
            Ok(Event::End(e)) => {
                let n = local(e.name().as_ref());
                if skip > 0 {
                    skip -= 1;
                } else {
                    c.close(&n);
                }
            }
            Ok(Event::Text(t)) if skip == 0 => c.buf.push_str(&t.html_content()),
            Ok(Event::CData(t)) if skip == 0 => c.buf.push_str(&t),
            Ok(Event::GeneralRef(e)) if skip == 0 => {
                let name = e.html_content();
                if let Some(ch) = char_ref(&name) {
                    c.buf.push(ch);
                } else if let Some(s) = entity(&name) {
                    c.buf.push_str(s);
                }
            }
            Ok(Event::Eof) => break,
            Ok(_) => {}
            Err(_) => return None,
        }
    }
    c.flush();
    Some(c.out)
}

/// Crude tag stripping for documents that are not well-formed XML.
fn html_blocks_fallback(src: &str) -> Vec<HtmlBlock> {
    let re_skip = regex::Regex::new(
        r"(?is)<head\b.*?</head\s*>|<script\b.*?</script\s*>|<style\b.*?</style\s*>|<rt\b.*?</rt\s*>|<rp\b.*?</rp\s*>",
    )
    .unwrap();
    let re_head = regex::Regex::new(r"(?is)<h([1-6])\b[^>]*>(.*?)</h[1-6]\s*>").unwrap();
    let re_tag = regex::Regex::new(r"(?is)<(/?)([a-z0-9:]+)\b[^>]*>").unwrap();
    let s = re_skip.replace_all(src, " ");
    let s = re_head.replace_all(&s, "\n\u{1}$1$2\n");
    let s = re_tag.replace_all(&s, |c: &regex::Captures| {
        let n = local(&c[2]);
        if n == "hr" {
            "\n\u{2}\n".to_string()
        } else if n == "br" || BLOCKS.contains(&n.as_str()) {
            "\n".to_string()
        } else {
            String::new()
        }
    });
    let s = decode_entities(&s);
    let mut out = Vec::new();
    for line in s.split('\n') {
        if let Some(h) = line.strip_prefix('\u{1}') {
            let level = h.chars().next().and_then(|c| c.to_digit(10)).unwrap_or(2) as u8;
            let t = crate::text::clean_paragraph(&h[1..]);
            if !t.is_empty() {
                out.push(HtmlBlock::Heading(level, t));
            }
        } else if line.trim() == "\u{2}" {
            out.push(HtmlBlock::Rule);
        } else {
            let t = crate::text::clean_paragraph(line);
            if !t.is_empty() {
                out.push(HtmlBlock::Para(t));
            }
        }
    }
    out
}

/// Attribute value by local name.
pub fn attr(e: &quick_xml::events::BytesStart, name: &str) -> Option<String> {
    e.attributes().flatten().find(|a| local(a.key.as_ref()) == name).map(|a| decode_entities(&a.value))
}

pub fn local_name(e: &quick_xml::events::BytesStart) -> String {
    local(e.name().as_ref())
}

pub fn local_end(e: &quick_xml::events::BytesEnd) -> String {
    local(e.name().as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks() {
        let html = r#"<?xml version="1.0"?><!DOCTYPE html><html xmlns="http://www.w3.org/1999/xhtml"><head><title>x</title><style>p{}</style></head>
<body><h1 class="c">Bab 1<br/>Hujan</h1><p>Satu&nbsp;dua &amp; tiga&#8230;</p><p>Baris<br/>kedua <ruby>漢<rt>kan</rt></ruby></p><hr/><div><p>Akhir</p></div></body></html>"#;
        let b = html_blocks(html);
        assert_eq!(
            b,
            vec![
                HtmlBlock::Heading(1, "Bab 1 Hujan".into()),
                HtmlBlock::Para("Satu dua & tiga…".into()),
                HtmlBlock::Para("Baris".into()),
                HtmlBlock::Para("kedua 漢".into()),
                HtmlBlock::Rule,
                HtmlBlock::Para("Akhir".into()),
            ]
        );
    }

    #[test]
    fn broken_html_falls_back() {
        let html = "<html><body><h2>Prolog</h2><p>Satu &mdash; dua<p>Tiga</body></html><b";
        let b = html_blocks(html);
        assert_eq!(b[0], HtmlBlock::Heading(2, "Prolog".into()));
        assert!(b.contains(&HtmlBlock::Para("Satu — dua".into())));
        assert!(b.contains(&HtmlBlock::Para("Tiga".into())));
    }
}
