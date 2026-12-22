//! Word documents (.docx).

use std::io::{Cursor, Read};

use quick_xml::events::Event;
use quick_xml::Reader;

use crate::text::blocks_to_chapters;
use crate::xml::{attr, local_end, local_name};
use crate::{Book, ImportError};

fn read(zip: &mut zip::ZipArchive<Cursor<Vec<u8>>>, path: &str) -> Option<String> {
    let mut f = zip.by_name(path).ok()?;
    let mut s = String::new();
    f.read_to_string(&mut s).ok()?;
    Some(s)
}

fn is_heading_style(style: &str) -> bool {
    let s = style.to_lowercase();
    (s.starts_with("heading") || s.starts_with("judul") || s == "title" || s.starts_with("titre") || s.contains("berschrift"))
        && !s.contains("char")
}

/// Paragraphs of document.xml as (is_heading, text).
fn paragraphs(xml: &str) -> Vec<(bool, String)> {
    let mut r = Reader::from_str(xml);
    r.config_mut().check_end_names = false;
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut heading = false;
    let mut in_t = false;
    let mut skip = 0usize; // inside deleted text, field codes, footnote refs
    loop {
        match r.read_event() {
            Ok(Event::Start(e)) => {
                let n = local_name(&e);
                match n.as_str() {
                    "p" => {
                        buf.clear();
                        heading = false;
                    }
                    "t" => in_t = true,
                    "del" | "instrText" | "delText" => skip += 1,
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => match local_name(&e).as_str() {
                "pStyle" => heading |= attr(&e, "val").is_some_and(|v| is_heading_style(&v)),
                "outlineLvl" => heading |= attr(&e, "val").and_then(|v| v.parse::<u8>().ok()).is_some_and(|l| l <= 1),
                "tab" if skip == 0 => buf.push(' '),
                "br" | "cr" if skip == 0 => buf.push('\n'),
                "noBreakHyphen" if skip == 0 => buf.push('-'),
                _ => {}
            },
            Ok(Event::Text(t)) if in_t && skip == 0 => buf.push_str(&t.html_content()),
            Ok(Event::GeneralRef(e)) if in_t && skip == 0 => {
                let name = e.html_content();
                if let Some(s) = crate::xml::entity(&name) {
                    buf.push_str(s);
                } else if let Ok(Some(c)) = e.resolve_char_ref() {
                    buf.push(c);
                }
            }
            Ok(Event::End(e)) => match local_end(&e).as_str() {
                "t" => in_t = false,
                "del" | "instrText" | "delText" => skip = skip.saturating_sub(1),
                "p" => {
                    // a soft line break inside a paragraph splits it, except in headings
                    if heading {
                        out.push((true, buf.replace('\n', " ")));
                    } else {
                        for line in buf.split('\n') {
                            out.push((false, line.to_string()));
                        }
                    }
                    buf.clear();
                }
                _ => {}
            },
            Ok(Event::Eof) => break,
            Err(_) => break,
            _ => {}
        }
    }
    out
}

pub fn import(bytes: &[u8], fallback_title: &str) -> Result<Book, ImportError> {
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes.to_vec())).map_err(|e| ImportError::invalid("Word document", e))?;
    let doc = read(&mut zip, "word/document.xml").ok_or_else(|| ImportError::invalid("Word document", "word/document.xml is missing (old .doc files must be saved as .docx first)"))?;
    let title = read(&mut zip, "docProps/core.xml")
        .and_then(|core| {
            let re = regex::Regex::new(r"(?s)<dc:title>(.*?)</dc:title>").unwrap();
            re.captures(&core).map(|c| crate::xml::decode_entities(&c[1]))
        })
        .map(|t| crate::text::clean_paragraph(&t))
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| fallback_title.to_string());
    let mut chapters = blocks_to_chapters(paragraphs(&doc), crate::text::OPENING);
    if chapters.len() == 1 && chapters[0].title == crate::text::OPENING {
        chapters[0].title = title.clone();
    }
    Ok(Book { title, chapters })
}
