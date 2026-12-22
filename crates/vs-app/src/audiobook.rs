//! Audiobook projects: an imported book split into items (chapter titles,
//! paragraphs, scene breaks), one recorded take per item, a pronunciation
//! list, and chapter export.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::storage::data_dir;

pub const RATE: u32 = 24_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    Title,
    Para,
    Break,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Item {
    pub id: u64,
    pub kind: Kind,
    pub text: String,
    /// File name of the take in the project's takes folder.
    #[serde(default)]
    pub take: Option<String>,
    /// The exact text (after the pronunciation list) the take was made from.
    #[serde(default)]
    pub take_source: String,
    #[serde(default)]
    pub take_secs: f32,
}

impl Item {
    pub fn speakable(&self) -> bool {
        self.kind != Kind::Break && !self.text.trim().is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chapter {
    pub title: String,
    #[serde(default = "yes")]
    pub include: bool,
    pub items: Vec<Item>,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LexEntry {
    pub from: String,
    pub to: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Project {
    pub id: String,
    pub title: String,
    pub source_file: String,
    pub created: u64,
    pub voice_id: Option<String>,
    pub language: String,
    pub speed: f32,
    /// Silence between paragraphs.
    pub para_pause_ms: u32,
    /// Silence at a scene break.
    pub break_pause_ms: u32,
    /// Silence after a chapter title.
    pub title_pause_ms: u32,
    /// Longest pause kept inside a paragraph.
    pub max_pause_ms: i64,
    pub lexicon: Vec<LexEntry>,
    /// Accent, expressiveness, pitch, volume and effect for the narration.
    pub delivery: crate::delivery::Delivery,
    pub chapters: Vec<Chapter>,
    pub next_id: u64,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            id: String::new(),
            title: String::new(),
            source_file: String::new(),
            created: 0,
            voice_id: None,
            language: "Indonesian".into(),
            speed: 1.0,
            para_pause_ms: 700,
            break_pause_ms: 1600,
            title_pause_ms: 1200,
            max_pause_ms: 500,
            lexicon: Vec::new(),
            delivery: Default::default(),
            chapters: Vec::new(),
            next_id: 1,
        }
    }
}

/// Where an item's take stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TakeState {
    Missing,
    Ready,
    /// The text or pronunciation list changed after the take was made.
    Changed,
}

pub fn books_dir() -> PathBuf {
    data_dir().join("books")
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl Project {
    pub fn from_book(book: vs_book::Book, source: &Path, language: &str, voice_id: Option<String>) -> Self {
        let created = now();
        let mut p = Project {
            id: format!("b{created}{}", std::process::id() % 1000),
            title: book.title.clone(),
            source_file: source.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
            created,
            voice_id,
            language: language.to_string(),
            ..Default::default()
        };
        for ch in book.chapters {
            let mut items = vec![p.new_item(Kind::Title, ch.title.clone())];
            for b in ch.blocks {
                let item = match b {
                    vs_book::Block::Para(t) => p.new_item(Kind::Para, t),
                    vs_book::Block::Break => p.new_item(Kind::Break, String::new()),
                };
                items.push(item);
            }
            p.chapters.push(Chapter { title: ch.title, include: true, items });
        }
        p
    }

    pub fn new_item(&mut self, kind: Kind, text: String) -> Item {
        let id = self.next_id;
        self.next_id += 1;
        Item { id, kind, text, take: None, take_source: String::new(), take_secs: 0.0 }
    }

    pub fn dir(&self) -> PathBuf {
        books_dir().join(&self.id)
    }

    pub fn takes_dir(&self) -> PathBuf {
        self.dir().join("takes")
    }

    pub fn take_path(&self, item: &Item) -> Option<PathBuf> {
        item.take.as_ref().map(|t| self.takes_dir().join(t))
    }

    pub fn save(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(self.dir())?;
        let s = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        // write then rename, so a crash never leaves a half-written project
        let tmp = self.dir().join("project.json.tmp");
        std::fs::write(&tmp, s)?;
        std::fs::rename(&tmp, self.dir().join("project.json"))
    }

    pub fn delete(&self) -> std::io::Result<()> {
        std::fs::remove_dir_all(self.dir())
    }

    /// Text to send to the engine: the item text with the pronunciation list applied.
    pub fn spoken_text(&self, item: &Item) -> String {
        apply_lexicon(&item.text, &self.lexicon)
    }

    /// What a take depends on: the spoken text plus the delivery settings
    /// that change generation (speed, accent, expressiveness).
    pub fn gen_source(&self, item: &Item) -> String {
        let text = self.spoken_text(item);
        let mut sig = self.delivery.generation_signature(false);
        // takes from another engine count as changed (OmniVoice adds nothing,
        // so books made before engines could be chosen stay as they were)
        let engine = current_engine();
        if engine != vs_omnivoice::ENGINE_ID {
            if !sig.is_empty() {
                sig.push(';');
            }
            sig.push_str(&format!("engine={engine}"));
        }
        if sig.is_empty() {
            text
        } else {
            format!("{text}\u{1f}{sig}")
        }
    }

    pub fn state(&self, item: &Item) -> TakeState {
        match &item.take {
            None => TakeState::Missing,
            Some(_) if item.take_source != self.gen_source(item) => TakeState::Changed,
            Some(_) => TakeState::Ready,
        }
    }

    /// (ready, total) speakable items of a chapter.
    pub fn progress(&self, ch: &Chapter) -> (usize, usize) {
        let total = ch.items.iter().filter(|i| i.speakable()).count();
        let ready = ch.items.iter().filter(|i| i.speakable() && self.state(i) == TakeState::Ready).count();
        (ready, total)
    }

    pub fn find(&self, id: u64) -> Option<(usize, usize)> {
        for (c, ch) in self.chapters.iter().enumerate() {
            if let Some(i) = ch.items.iter().position(|x| x.id == id) {
                return Some((c, i));
            }
        }
        None
    }

    pub fn item_mut(&mut self, id: u64) -> Option<&mut Item> {
        self.chapters.iter_mut().flat_map(|c| c.items.iter_mut()).find(|i| i.id == id)
    }

    /// Store a new take for an item, replacing the old file.
    pub fn store_take(&mut self, id: u64, samples: &[f32], rate: u32, source: String) -> Result<(), String> {
        let dir = self.takes_dir();
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let stamp = now();
        let name = format!("{id}-{stamp}.wav");
        vs_audio::write_wav_i16(dir.join(&name), samples, rate).map_err(|e| e.to_string())?;
        let item = self.item_mut(id).ok_or("the paragraph was deleted")?;
        let old = item.take.replace(name.clone());
        item.take_source = source;
        item.take_secs = samples.len() as f32 / rate as f32;
        if let Some(old) = old.filter(|o| *o != name) {
            let _ = std::fs::remove_file(dir.join(old));
        }
        Ok(())
    }

    pub fn remove_item(&mut self, id: u64) {
        let dir = self.takes_dir();
        for ch in &mut self.chapters {
            if let Some(i) = ch.items.iter().position(|x| x.id == id) {
                if let Some(t) = &ch.items[i].take {
                    let _ = std::fs::remove_file(dir.join(t));
                }
                ch.items.remove(i);
                return;
            }
        }
    }

    /// A take as heard: with the book's pitch, volume and effect applied.
    pub fn load_take(&self, item: &Item) -> Option<Vec<f32>> {
        let w = vs_audio::read_wav(self.take_path(item)?).ok()?;
        Some(self.delivery.post(false).apply(&w.samples, w.sample_rate))
    }

    /// Join a chapter's takes with the project's pauses, starting at item
    /// `from`. Also returns where each item sits: (item id, start, end) in
    /// samples. Fails naming what is missing unless `allow_missing`.
    pub fn render_chapter(&self, c: usize, from: usize, allow_missing: bool) -> Result<(Vec<f32>, Vec<(u64, usize, usize)>), String> {
        let ch = &self.chapters[c];
        let ms = |m: u32| (m as usize * RATE as usize) / 1000;
        let mut out: Vec<f32> = Vec::new();
        let mut marks = Vec::new();
        let mut missing = 0;
        let mut pending_pause = 0usize;
        for item in ch.items.iter().skip(from) {
            match item.kind {
                Kind::Break => pending_pause = pending_pause.max(ms(self.break_pause_ms)),
                _ if !item.speakable() => {}
                kind => {
                    let audio = if self.state(item) == TakeState::Missing { None } else { self.load_take(item) };
                    match audio {
                        Some(a) => {
                            if !out.is_empty() {
                                out.extend(std::iter::repeat_n(0.0, pending_pause));
                            }
                            marks.push((item.id, out.len(), out.len() + a.len()));
                            out.extend_from_slice(&a);
                            pending_pause = if kind == Kind::Title { ms(self.title_pause_ms) } else { ms(self.para_pause_ms) };
                        }
                        None => missing += 1,
                    }
                }
            }
        }
        if missing > 0 && !allow_missing {
            return Err(format!("{missing} paragraph(s) in \"{}\" have no take yet", ch.title));
        }
        if out.is_empty() {
            return Err(format!("\"{}\" has no recorded takes yet", ch.title));
        }
        // a short tail so players don't clip the last word
        out.extend(std::iter::repeat_n(0.0, ms(500)));
        Ok((out, marks))
    }
}

pub fn load_projects() -> Vec<Project> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(books_dir()) {
        for e in entries.flatten() {
            if let Some(p) = std::fs::read_to_string(e.path().join("project.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<Project>(&s).ok())
            {
                let mut p = p;
                // books made before Delivery kept their speed here
                if (p.speed - 1.0).abs() > 0.001 && (p.delivery.speed - 1.0).abs() < 0.001 {
                    p.delivery.speed = p.speed;
                    p.speed = 1.0;
                }
                out.push(p);
            }
        }
    }
    out.sort_by(|a, b| b.created.cmp(&a.created));
    out
}

/// Replace whole words from the pronunciation list, ignoring case. Longer
/// entries go first so "Kirito-kun" wins over "Kirito".
pub fn apply_lexicon(text: &str, lex: &[LexEntry]) -> String {
    let mut entries: Vec<&LexEntry> = lex.iter().filter(|e| !e.from.trim().is_empty()).collect();
    if entries.is_empty() {
        return text.to_string();
    }
    entries.sort_by_key(|e| std::cmp::Reverse(e.from.chars().count()));
    // compiling the pattern is slow and this runs for every paragraph each
    // frame, so keep the last one
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(String, std::rc::Rc<fancy_regex::Regex>)>> = const { std::cell::RefCell::new(None) };
    }
    let alts: Vec<String> = entries.iter().map(|e| fancy_regex::escape(e.from.trim()).into_owned()).collect();
    let pattern = format!(r"(?i)(?:^|(?<=[^\p{{L}}\p{{N}}]))(?:{})(?:$|(?=[^\p{{L}}\p{{N}}]))", alts.join("|"));
    let cached = CACHE.with(|c| c.borrow().as_ref().filter(|(p, _)| *p == pattern).map(|(_, r)| r.clone()));
    let re = match cached {
        Some(r) => Ok(r),
        None => fancy_regex::Regex::new(&pattern).map(|r| {
            let r = std::rc::Rc::new(r);
            CACHE.with(|c| *c.borrow_mut() = Some((pattern.clone(), r.clone())));
            r
        }),
    };
    match re {
        Ok(re) => {
            let mut out = String::with_capacity(text.len());
            let mut last = 0;
            for m in re.find_iter(text).flatten() {
                out.push_str(&text[last..m.start()]);
                let hit = m.as_str().to_lowercase();
                let rep = entries.iter().find(|e| e.from.trim().to_lowercase() == hit).map(|e| e.to.as_str()).unwrap_or(m.as_str());
                out.push_str(rep);
                last = m.end();
            }
            out.push_str(&text[last..]);
            out
        }
        Err(_) => text.to_string(),
    }
}

/// A file name that is safe on every system: letters, digits, spaces, `.`, `_`, `-`.
pub fn safe_file_name(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| if c.is_alphanumeric() || c == ' ' || c == '.' || c == '_' || c == '-' { c } else if c == ':' || c == '/' || c == '\\' { '-' } else { ' ' })
        .collect();
    out = out.split_whitespace().collect::<Vec<_>>().join(" ");
    let out = out.trim_matches(['.', ' ', '-']).to_string();
    let out: String = out.chars().take(80).collect();
    if out.is_empty() {
        "chapter".into()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lex(pairs: &[(&str, &str)]) -> Vec<LexEntry> {
        pairs.iter().map(|(a, b)| LexEntry { from: a.to_string(), to: b.to_string() }).collect()
    }

    #[test]
    fn lexicon() {
        let l = lex(&[("Kirito", "Kirito"), ("Kirito-kun", "Kirito kun"), ("Asuna", "Asuna"), ("onii-chan", "oni chan"), ("SAO", "es a o")]);
        assert_eq!(apply_lexicon("Kirito-kun! kata Asuna. KIRITO tidur.", &l), "Kirito kun! kata Asuna. Kirito tidur.");
        assert_eq!(apply_lexicon("\"Onii-chan,\" bisiknya.", &l), "\"oni chan,\" bisiknya.");
        // whole words only
        assert_eq!(apply_lexicon("SAOran dan SAO.", &l), "SAOran dan es a o.");
        assert_eq!(apply_lexicon("tanpa daftar", &[]), "tanpa daftar");
    }

    #[test]
    fn file_names() {
        assert_eq!(safe_file_name("01 - Bab 1: Pertemuan?"), "01 - Bab 1- Pertemuan");
        assert_eq!(safe_file_name("“Epilog”"), "Epilog");
        assert_eq!(safe_file_name("???"), "chapter");
    }

    #[test]
    fn states_and_render() {
        let book = vs_book::Book {
            title: "T".into(),
            chapters: vec![vs_book::Chapter {
                title: "Bab 1".into(),
                blocks: vec![vs_book::Block::Para("Satu.".into()), vs_book::Block::Break, vs_book::Block::Para("Dua.".into())],
            }],
        };
        let mut p = Project::from_book(book, Path::new("x.txt"), "Indonesian", None);
        p.id = format!("test{}", std::process::id());
        assert_eq!(p.chapters[0].items.len(), 4);
        assert_eq!(p.progress(&p.chapters[0]), (0, 3));
        let ids: Vec<u64> = p.chapters[0].items.iter().map(|i| i.id).collect();
        for (n, &id) in ids.iter().enumerate() {
            if p.chapters[0].items[n].speakable() {
                let src = p.gen_source(&p.chapters[0].items[n].clone());
                p.store_take(id, &vec![0.5; 2400], RATE, src).unwrap();
            }
        }
        assert_eq!(p.progress(&p.chapters[0]), (3, 3));
        let (audio, marks) = p.render_chapter(0, 0, false).unwrap();
        assert_eq!(marks.len(), 3);
        assert_eq!(marks[1].1, 2400 + 28_800);
        // 3 takes of 0.1 s + title pause 1.2 s + break pause 1.6 s + tail 0.5 s
        assert_eq!(audio.len(), 3 * 2400 + 28_800 + 38_400 + 12_000);
        p.lexicon = lex(&[("Dua", "Duwa")]);
        assert_eq!(p.state(&p.chapters[0].items[3]), TakeState::Changed);
        assert_eq!(p.progress(&p.chapters[0]), (2, 3));
        p.save().unwrap();
        let back = load_projects();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].lexicon.len(), 1);
        let _ = std::fs::remove_dir_all(books_dir());
    }
}

static ENGINE: std::sync::RwLock<&'static str> = std::sync::RwLock::new(vs_omnivoice::ENGINE_ID);

/// The speech engine in use (set by the app when it changes).
pub fn set_current_engine(id: &'static str) {
    if let Ok(mut e) = ENGINE.write() {
        *e = id;
    }
}

pub fn current_engine() -> &'static str {
    ENGINE.read().map(|e| *e).unwrap_or(vs_omnivoice::ENGINE_ID)
}
