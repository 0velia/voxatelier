//! EPUB 2 and 3.

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read};

use quick_xml::events::Event;
use quick_xml::Reader;

use crate::xml::{attr, html_blocks, local_end, local_name, HtmlBlock};
use crate::{Block, Book, Chapter, ImportError};

type Zip = zip::ZipArchive<Cursor<Vec<u8>>>;

fn read(zip: &mut Zip, path: &str) -> Option<String> {
    let mut f = zip.by_name(path).ok()?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes).ok()?;
    Some(crate::txt::decode(&bytes))
}

/// Read a file whose name may differ in case or percent-encoding.
fn read_loose(zip: &mut Zip, path: &str) -> Option<String> {
    if let Some(s) = read(zip, path) {
        return Some(s);
    }
    let want = path.to_lowercase();
    let name = zip.file_names().flatten().find(|n| n.to_lowercase() == want).map(|n| n.into_owned())?;
    read(zip, &name)
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Resolve `href` relative to the directory `base` ("OEBPS/"), dropping any #fragment.
fn resolve(base: &str, href: &str) -> String {
    let href = href.split('#').next().unwrap_or("");
    let href = percent_decode(href);
    let mut parts: Vec<&str> = if href.starts_with('/') { Vec::new() } else { base.split('/').filter(|p| !p.is_empty()).collect() };
    for p in href.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            p => parts.push(p),
        }
    }
    parts.join("/")
}

fn dir_of(path: &str) -> String {
    match path.rfind('/') {
        Some(i) => path[..=i].to_string(),
        None => String::new(),
    }
}

struct Item {
    href: String,
    media: String,
    props: String,
}

struct Opf {
    title: Option<String>,
    items: HashMap<String, Item>,
    spine: Vec<String>,
    ncx: Option<String>,
}

fn parse_opf(src: &str, base: &str) -> Opf {
    let mut r = Reader::from_str(src);
    r.config_mut().check_end_names = false;
    let mut opf = Opf { title: None, items: HashMap::new(), spine: Vec::new(), ncx: None };
    let mut in_title = false;
    let mut title = String::new();
    loop {
        match r.read_event() {
            Ok(Event::Start(e)) | Ok(Event::Empty(e)) => match local_name(&e).as_str() {
                "title" if opf.title.is_none() => in_title = true,
                "item" => {
                    if let (Some(id), Some(href)) = (attr(&e, "id"), attr(&e, "href")) {
                        opf.items.insert(
                            id,
                            Item {
                                href: resolve(base, &href),
                                media: attr(&e, "media-type").unwrap_or_default(),
                                props: attr(&e, "properties").unwrap_or_default(),
                            },
                        );
                    }
                }
                "spine" => opf.ncx = attr(&e, "toc"),
                "itemref" => {
                    if attr(&e, "linear").as_deref() != Some("no") {
                        if let Some(id) = attr(&e, "idref") {
                            opf.spine.push(id);
                        }
                    }
                }
                _ => {}
            },
            Ok(Event::Text(t)) if in_title => title.push_str(&t.html_content()),
            Ok(Event::GeneralRef(e)) if in_title => title.push_str(crate::xml::entity(&e.html_content()).unwrap_or("")),
            Ok(Event::End(e)) if in_title && local_end(&e) == "title" => {
                in_title = false;
                let t = crate::text::clean_paragraph(&title);
                if !t.is_empty() {
                    opf.title = Some(t);
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
    opf
}

/// Table of contents: file path → label (first entry per file wins).
fn parse_toc(src: &str, base: &str, toc: &mut HashMap<String, String>) {
    let mut r = Reader::from_str(src);
    r.config_mut().check_end_names = false;
    // EPUB 3 nav: <a href="..">label</a>; NCX: <navLabel><text>label</text></navLabel><content src=".."/>
    let mut label: Option<String> = None;
    let mut href: Option<String> = None;
    let mut in_a = false;
    let mut in_text = false;
    let mut pending: Option<String> = None; // NCX label waiting for its <content>
    loop {
        match r.read_event() {
            Ok(Event::Start(e)) | Ok(Event::Empty(e)) => match local_name(&e).as_str() {
                "a" => {
                    in_a = true;
                    href = attr(&e, "href");
                    label = Some(String::new());
                }
                "text" => {
                    in_text = true;
                    label = Some(String::new());
                }
                "content" => {
                    if let (Some(src), Some(l)) = (attr(&e, "src"), pending.take()) {
                        toc.entry(resolve(base, &src)).or_insert(l);
                    }
                }
                _ => {}
            },
            Ok(Event::Text(t)) if in_a || in_text => {
                if let Some(l) = label.as_mut() {
                    l.push_str(&t.html_content());
                }
            }
            Ok(Event::End(e)) => match local_end(&e).as_str() {
                "a" if in_a => {
                    in_a = false;
                    if let (Some(h), Some(l)) = (href.take(), label.take()) {
                        let l = crate::text::clean_paragraph(&l);
                        if !l.is_empty() {
                            toc.entry(resolve(base, &h)).or_insert(l);
                        }
                    }
                }
                "text" if in_text => {
                    in_text = false;
                    pending = label.take().map(|l| crate::text::clean_paragraph(&l)).filter(|l| !l.is_empty());
                }
                _ => {}
            },
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
}

pub fn import(bytes: &[u8], fallback_title: &str) -> Result<Book, ImportError> {
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes.to_vec())).map_err(|e| ImportError::invalid("EPUB", e))?;
    let container = read(&mut zip, "META-INF/container.xml").ok_or_else(|| ImportError::invalid("EPUB", "META-INF/container.xml is missing"))?;
    let opf_path = {
        let re = regex::Regex::new(r#"full-path\s*=\s*["']([^"']+)["']"#).unwrap();
        re.captures(&container).map(|c| c[1].to_string()).ok_or_else(|| ImportError::invalid("EPUB", "no rootfile in container.xml"))?
    };
    let opf_src = read_loose(&mut zip, &opf_path).ok_or_else(|| ImportError::invalid("EPUB", format!("{opf_path} is missing")))?;
    let base = dir_of(&opf_path);
    let opf = parse_opf(&opf_src, &base);

    // table of contents labels
    let mut toc = HashMap::new();
    let mut nav_files = HashSet::new();
    let nav_ids: Vec<String> = opf
        .items
        .iter()
        .filter(|(id, it)| it.props.split_whitespace().any(|p| p == "nav") || Some(*id) == opf.ncx.as_ref() || it.media == "application/x-dtbncx+xml")
        .map(|(id, _)| id.clone())
        .collect();
    for id in nav_ids {
        let it = &opf.items[&id];
        nav_files.insert(it.href.clone());
        if let Some(src) = read_loose(&mut zip, &it.href) {
            parse_toc(&src, &dir_of(&it.href), &mut toc);
        }
    }
    let toc_labels: HashSet<String> = toc.values().map(|l| l.to_lowercase()).collect();

    let mut chapters: Vec<Chapter> = Vec::new();
    for id in &opf.spine {
        let Some(it) = opf.items.get(id) else { continue };
        if nav_files.contains(&it.href) || !(it.media.contains("html") || it.media.is_empty()) {
            continue;
        }
        let Some(src) = read_loose(&mut zip, &it.href) else { continue };
        let blocks = html_blocks(&src);
        // a table-of-contents page in the spine: every line is a chapter name
        let paras: Vec<&str> = blocks.iter().filter_map(|b| if let HtmlBlock::Para(t) = b { Some(t.as_str()) } else { None }).collect();
        if paras.len() >= 3 && paras.iter().filter(|p| toc_labels.contains(&p.to_lowercase())).count() * 10 >= paras.len() * 7 {
            continue;
        }

        let label = toc.get(&it.href).cloned();
        let mut cur: Option<Chapter> = label.clone().map(Chapter::new);
        let mut seen_text = false;
        for b in blocks {
            match b {
                HtmlBlock::Heading(level, t) => {
                    let same_as_label = label.as_ref().is_some_and(|l| similar(l, &t));
                    if !seen_text && (cur.is_none() || same_as_label || cur.as_ref().is_some_and(|c| c.blocks.is_empty())) {
                        // the chapter's own heading
                        match cur.as_mut() {
                            Some(_) if same_as_label => {}
                            Some(c) if c.title.is_empty() || label.is_none() => c.title = t,
                            Some(c) => {
                                if !similar(&c.title, &t) && t.chars().count() <= 60 && !c.title.contains(&t) {
                                    c.title = format!("{}: {}", c.title, t);
                                }
                            }
                            None => cur = Some(Chapter::new(t)),
                        }
                    } else if level <= 2 && seen_text {
                        // several chapters in one file
                        if let Some(c) = cur.take() {
                            push_chapter(&mut chapters, c);
                        }
                        cur = Some(Chapter::new(t));
                        seen_text = false;
                    } else {
                        cur.get_or_insert_with(|| Chapter::new("")).blocks.push(Block::Para(t));
                        seen_text = true;
                    }
                }
                HtmlBlock::Para(t) => {
                    if crate::text::is_scene_break(&t) {
                        cur.get_or_insert_with(|| Chapter::new("")).blocks.push(Block::Break);
                    } else {
                        cur.get_or_insert_with(|| Chapter::new("")).blocks.push(Block::Para(t));
                        seen_text = true;
                    }
                }
                HtmlBlock::Rule => cur.get_or_insert_with(|| Chapter::new("")).blocks.push(Block::Break),
            }
        }
        if let Some(c) = cur {
            push_chapter(&mut chapters, c);
        }
    }
    Ok(Book { title: opf.title.unwrap_or_else(|| fallback_title.to_string()), chapters })
}

/// Untitled pieces (a chapter split over several files) join the previous chapter.
fn push_chapter(chapters: &mut Vec<Chapter>, c: Chapter) {
    if c.title.is_empty() {
        if let Some(prev) = chapters.last_mut() {
            prev.blocks.extend(c.blocks);
            return;
        }
    }
    if c.blocks.is_empty() && !c.title.is_empty() {
        // a heading-only page (part title): keep it, the next file may continue it
        chapters.push(c);
        return;
    }
    // a heading-only predecessor with the same chapter gets the text
    if let Some(prev) = chapters.last_mut() {
        if prev.blocks.is_empty() && (c.title.is_empty() || similar(&prev.title, &c.title)) {
            prev.blocks = c.blocks;
            return;
        }
    }
    chapters.push(c);
}

fn similar(a: &str, b: &str) -> bool {
    let norm = |s: &str| s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect::<String>();
    let (a, b) = (norm(a), norm(b));
    !a.is_empty() && !b.is_empty() && (a == b || a.contains(&b) || b.contains(&a))
}
