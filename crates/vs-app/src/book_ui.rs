//! The Audiobook section: import a book, narrate it paragraph by paragraph,
//! redo single takes, keep a pronunciation list and export chapters.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::mpsc::Receiver;
use std::time::Instant;

use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke, Vec2};
use vs_engine::{GenerateRequest, VoiceMode};

use super::{Busy, VsApp};
use crate::audiobook::{self, Kind, LexEntry, Project, TakeState, RATE};
use crate::player::Clip;
use crate::theme;

pub const BOOK_EXTS: &[&str] = &["epub", "pdf", "docx", "txt", "md"];

type ImportResult = Result<(vs_book::Book, PathBuf), String>;

#[derive(Default)]
pub struct BookState {
    pub list: Vec<Project>,
    pub open: Option<Project>,
    pub chapter: usize,
    pub queue: VecDeque<u64>,
    pub queue_total: usize,
    pub queue_done: usize,
    /// The item being generated and the text it was made from.
    pub job: Option<(u64, String)>,
    pub editing: Option<(u64, String)>,
    pub importing: Option<Receiver<ImportResult>>,
    pub confirm_delete: bool,
    pub dirty: Option<Instant>,
    /// Item positions of the chapter run being played: (id, start s, end s).
    pub run_marks: Vec<(u64, f32, f32)>,
    pub scroll_to: Option<u64>,
    /// The playing item the list last scrolled to.
    pub scrolled_to: Option<u64>,
}

impl BookState {
    pub fn load() -> Self {
        Self { list: audiobook::load_projects(), ..Default::default() }
    }
}

fn state_chip(ui: &mut egui::Ui, text: &str, col: Color32) {
    egui::Frame::new()
        .fill(col.gamma_multiply(0.16))
        .corner_radius(CornerRadius::same(20))
        .inner_margin(Margin::symmetric(8, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(12.0).color(col));
        });
}

fn fmt_dur(secs: f32) -> String {
    let s = secs.round() as u32;
    if s >= 3600 {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

impl VsApp {
    pub(super) fn book_busy(&self) -> bool {
        self.book.job.is_some() || !self.book.queue.is_empty()
    }

    fn book_touch(&mut self) {
        self.book.dirty = Some(Instant::now());
    }

    pub(super) fn book_save_now(&mut self) {
        let mut err = None;
        if let Some(p) = &self.book.open {
            if let Err(e) = p.save() {
                err = Some(format!("Could not save the book project: {e}"));
            }
            // keep the list entry in step
            if let Some(slot) = self.book.list.iter_mut().find(|x| x.id == p.id) {
                *slot = p.clone();
            }
        }
        self.book.dirty = None;
        if let Some(e) = err {
            self.set_status(e, true);
        }
    }

    /// Called every frame: autosave and feed the generation queue.
    pub(super) fn book_tick(&mut self) {
        if self.book.dirty.is_some_and(|t| t.elapsed().as_secs_f32() > 0.8) {
            self.book_save_now();
        }
        if let Some(rx) = &self.book.importing {
            if let Ok(res) = rx.try_recv() {
                self.book.importing = None;
                match res {
                    Ok((book, path)) => {
                        let voice = self.voice_id.clone().filter(|_| self.mode == super::Mode::MyVoice).or_else(|| self.voices.first().map(|v| v.id.clone()));
                        let p = Project::from_book(book, &path, &self.settings.language, voice);
                        let chapters = p.chapters.len();
                        let paras: usize = p.chapters.iter().map(|c| c.items.iter().filter(|i| i.kind == Kind::Para).count()).sum();
                        self.book.list.insert(0, p.clone());
                        self.book.open = Some(p);
                        self.book.chapter = 0;
                        self.book_save_now();
                        self.set_status(format!("Imported {chapters} chapters, {paras} paragraphs. Check the chapters, then generate."), false);
                    }
                    Err(e) => self.set_status(e, true),
                }
            }
        }
        self.book_pump();
    }

    fn book_pump(&mut self) {
        if !self.idle() || self.book.job.is_some() || self.book.queue.is_empty() {
            return;
        }
        if !self.ready() {
            if matches!(self.model, super::ModelState::NotLoaded) {
                self.ensure_speech(None);
            }
            return;
        }
        let Some(p) = &self.book.open else {
            self.book.queue.clear();
            return;
        };
        // the narrator voice must be prepared first
        let mut voice = VoiceMode::Auto;
        if let Some(vid) = &p.voice_id {
            match self.voices.iter().find(|v| &v.id == vid).cloned() {
                Some(v) => match v.prompts.get(self.engine_id()) {
                    Some(prompt) => voice = VoiceMode::Clone { prompt: prompt.clone() },
                    None => {
                        self.prepare_voice(&v, false);
                        return;
                    }
                },
                None => {
                    self.book.queue.clear();
                    self.set_status("The narrator voice of this book was deleted. Choose another one.", true);
                    return;
                }
            }
        }
        while let Some(id) = self.book.queue.pop_front() {
            let Some((c, i)) = p.find(id) else { continue };
            let item = &p.chapters[c].items[i];
            if !item.speakable() {
                continue;
            }
            let text = p.spoken_text(item);
            let source = p.gen_source(item);
            let mut req = GenerateRequest::new(text);
            req.language = Some(p.language.clone());
            req.speed = p.delivery.speed();
            req.expressiveness = p.delivery.expressiveness();
            req.style = p.delivery.style(true);
            req.max_pause_ms = Some(p.max_pause_ms);
            req.voice = voice;
            self.book.job = Some((id, source));
            self.book.scroll_to = Some(id);
            self.busy = Busy::Generating { progress: 0.0, started: Instant::now() };
            self.worker.send(super::Job::Generate { request: req });
            return;
        }
        self.book.queue_total = 0;
        self.book.queue_done = 0;
    }

    /// A finished take for the book. Returns false if it was not a book job.
    pub(super) fn book_on_generated(&mut self, audio: &vs_engine::Audio) -> bool {
        let Some((id, source)) = self.book.job.take() else { return false };
        self.busy = Busy::Idle;
        self.book.queue_done += 1;
        if let Some(p) = &mut self.book.open {
            if let Err(e) = p.store_take(id, &audio.samples, audio.sample_rate, source) {
                self.set_status(format!("Could not save the take: {e}"), true);
            }
        }
        self.book_save_now();
        if self.book.queue.is_empty() {
            let n = self.book.queue_done;
            self.book.queue_total = 0;
            self.book.queue_done = 0;
            if n > 1 {
                self.set_status(format!("Done: {n} takes generated."), false);
            }
        }
        true
    }

    /// Generation failed or was cancelled. Returns false if it was not a book job.
    pub(super) fn book_on_stopped(&mut self, error: Option<String>) -> bool {
        if self.book.job.take().is_none() {
            return false;
        }
        self.busy = Busy::Idle;
        self.book.queue.clear();
        self.book.queue_total = 0;
        self.book.queue_done = 0;
        match error {
            Some(e) => self.set_status(format!("Generation stopped: {e}"), true),
            None => self.set_status("Stopped.", false),
        }
        true
    }

    fn book_enqueue(&mut self, ids: Vec<u64>) {
        let mut added = 0;
        for id in ids {
            if !self.book.queue.contains(&id) && self.book.job.as_ref().map(|j| j.0) != Some(id) {
                self.book.queue.push_back(id);
                added += 1;
            }
        }
        if self.book.queue_total == 0 {
            self.book.queue_done = 0;
        }
        self.book.queue_total += added;
        if !self.ready() {
            self.set_status("Loading the speech model; generation starts when it's ready.", false);
        }
    }

    fn book_stop(&mut self) {
        self.book.queue.clear();
        if self.book.job.is_some() {
            self.worker.cancel.store(true, Ordering::SeqCst);
        }
    }

    fn pending_ids(p: &Project, c: usize) -> Vec<u64> {
        p.chapters[c].items.iter().filter(|i| i.speakable() && p.state(i) != TakeState::Ready).map(|i| i.id).collect()
    }

    fn start_import(&mut self) {
        let Some(path) = rfd::FileDialog::new().add_filter("Books", BOOK_EXTS).pick_file() else { return };
        let (tx, rx) = std::sync::mpsc::channel();
        let ctx = self.ctx.clone();
        std::thread::spawn(move || {
            let res = vs_book::import(&path).map(|b| (b, path.clone())).map_err(|e| {
                format!("Could not import {}: {e}", path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default())
            });
            let _ = tx.send(res);
            ctx.request_repaint();
        });
        self.book.importing = Some(rx);
    }

    fn play_item(&mut self, id: u64) {
        let Some(p) = &self.book.open else { return };
        let Some((c, i)) = p.find(id) else { return };
        let clip = Clip::BookItem(id);
        if self.player.position(&clip).is_some() {
            self.player.stop();
            return;
        }
        match p.load_take(&p.chapters[c].items[i]) {
            Some(a) => {
                if let Err(e) = self.player.play(clip, &a, RATE) {
                    self.set_status(e, true);
                }
            }
            None => self.set_status("This take's file is missing; generate it again.", true),
        }
    }

    fn play_from(&mut self, c: usize, from: usize) {
        let Some(p) = &self.book.open else { return };
        let first = p.chapters[c].items[from].id;
        match p.render_chapter(c, from, true) {
            Ok((audio, marks)) => {
                self.book.run_marks =
                    marks.into_iter().map(|(id, s, e)| (id, s as f32 / RATE as f32, e as f32 / RATE as f32)).collect();
                if let Err(e) = self.player.play(Clip::BookRun(first), &audio, RATE) {
                    self.set_status(e, true);
                }
            }
            Err(e) => self.set_status(e, true),
        }
    }

    /// The item being heard right now, if a single take or a chapter run is playing.
    fn now_playing(&self) -> Option<u64> {
        if let Some(p) = &self.book.open {
            for it in p.chapters.get(self.book.chapter).map(|c| c.items.as_slice()).unwrap_or(&[]) {
                if self.player.position(&Clip::BookItem(it.id)).is_some() {
                    return Some(it.id);
                }
            }
            if let Some(first) = self.book.run_marks.first().map(|m| m.0) {
                if let Some(t) = self.player.position(&Clip::BookRun(first)) {
                    return self.book.run_marks.iter().find(|m| t >= m.1 && t < m.2 + 0.4).map(|m| m.0);
                }
            }
        }
        None
    }

    fn export_chapter(&mut self, c: usize) {
        let Some(p) = &self.book.open else { return };
        let rendered = p.render_chapter(c, 0, false);
        let name = format!("{:02} - {}.wav", c + 1, audiobook::safe_file_name(&p.chapters[c].title));
        match rendered {
            Ok((audio, _)) => {
                let mut dlg = rfd::FileDialog::new().add_filter("WAV audio", &["wav"]).set_file_name(name);
                if let Some(d) = &self.settings.last_output_dir {
                    dlg = dlg.set_directory(d);
                }
                if let Some(path) = dlg.save_file() {
                    match vs_audio::write_wav_i16(&path, &audio, RATE) {
                        Ok(()) => {
                            self.settings.last_output_dir = path.parent().map(PathBuf::from);
                            self.settings.save();
                            self.set_status(format!("Saved {} ({})", path.display(), fmt_dur(audio.len() as f32 / RATE as f32)), false);
                        }
                        Err(e) => self.set_status(e.to_string(), true),
                    }
                }
            }
            Err(e) => self.set_status(format!("Can't export yet: {e}."), true),
        }
    }

    fn export_book(&mut self) {
        let Some(p) = self.book.open.clone() else { return };
        let mut dlg = rfd::FileDialog::new();
        if let Some(d) = &self.settings.last_output_dir {
            dlg = dlg.set_directory(d);
        }
        let Some(dir) = dlg.pick_folder() else { return };
        let folder = dir.join(audiobook::safe_file_name(&p.title));
        if let Err(e) = std::fs::create_dir_all(&folder) {
            self.set_status(format!("Could not create {}: {e}", folder.display()), true);
            return;
        }
        let mut saved = 0;
        let mut total = 0.0;
        let mut skipped = Vec::new();
        for (c, ch) in p.chapters.iter().enumerate().filter(|(_, ch)| ch.include) {
            match p.render_chapter(c, 0, false) {
                Ok((audio, _)) => {
                    let path = folder.join(format!("{:02} - {}.wav", c + 1, audiobook::safe_file_name(&ch.title)));
                    match vs_audio::write_wav_i16(&path, &audio, RATE) {
                        Ok(()) => {
                            saved += 1;
                            total += audio.len() as f32 / RATE as f32;
                        }
                        Err(e) => skipped.push(format!("{} ({e})", ch.title)),
                    }
                }
                Err(_) => skipped.push(ch.title.clone()),
            }
        }
        self.settings.last_output_dir = Some(dir);
        self.settings.save();
        if skipped.is_empty() {
            self.set_status(format!("Exported {saved} chapters ({}) to {}", fmt_dur(total), folder.display()), false);
        } else {
            self.set_status(
                format!("Exported {saved} chapters to {}. Not finished yet, skipped: {}", folder.display(), skipped.join(", ")),
                skipped.len() > saved,
            );
        }
    }

    // ------------------------------------------------------------ panels

    pub(super) fn book_list(&mut self, ui: &mut egui::Ui) {
        if self.book.open.is_none() {
            Self::panel_header(ui, "📖", "Audiobook");
            ui.add_space(14.0);
            if self.book.importing.is_some() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(theme::muted("Reading the book…"));
                });
            } else {
                let b = egui::Button::new(RichText::new("＋  Import a book").font(theme::semibold(14.5)).color(Color32::WHITE))
                    .fill(theme::ACCENT)
                    .min_size(Vec2::new(ui.available_width(), 40.0))
                    .corner_radius(CornerRadius::same(10));
                if ui.add(b).on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                    self.start_import();
                }
                ui.label(theme::faint("EPUB, PDF, Word (.docx) or text (.txt)"));
            }
            ui.add_space(14.0);
            ui.label(theme::faint("YOUR BOOKS"));
            ui.add_space(2.0);
            if self.book.list.is_empty() {
                ui.label(theme::faint("No books yet."));
            }
            let mut open = None;
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                for (n, p) in self.book.list.iter().enumerate() {
                    let (done, total) = p.chapters.iter().map(|c| p.progress(c)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
                    if theme::list_row(ui, false, |ui| {
                        theme::avatar(ui, &p.title, 32.0, false, None);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.add(egui::Label::new(RichText::new(&p.title).color(theme::TEXT)).truncate());
                            let pct = if total > 0 { done * 100 / total } else { 0 };
                            ui.label(theme::faint(format!("{} chapters · {pct}% narrated", p.chapters.len())));
                        });
                    })
                    .clicked()
                    {
                        open = Some(n);
                    }
                }
            });
            if let Some(n) = open {
                self.book.open = Some(self.book.list[n].clone());
                self.book.chapter = 0;
                self.book.confirm_delete = false;
            }
            return;
        }

        // an open book: its chapters
        if !self.book_busy() && Self::ghost_button(ui, "←  All books").clicked() {
            self.book_save_now();
            self.player.stop();
            self.book.open = None;
            self.book.editing = None;
            return;
        }
        let p = self.book.open.as_ref().unwrap();
        ui.add_space(6.0);
        ui.add(egui::Label::new(RichText::new(&p.title).font(theme::semibold(17.0)).color(theme::TEXT)).wrap());
        let (done, total) = p.chapters.iter().filter(|c| c.include).map(|c| p.progress(c)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let secs: f32 = p.chapters.iter().filter(|c| c.include).flat_map(|c| &c.items).filter(|i| p.state(i) == TakeState::Ready).map(|i| i.take_secs).sum();
        ui.label(theme::faint(format!("{done} of {total} takes · {} narrated", fmt_dur(secs))));
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 4.0), egui::Sense::hover());
        ui.painter().rect_filled(rect, CornerRadius::same(2), theme::RAISED);
        let mut fill = rect;
        fill.set_width(rect.width() * if total > 0 { done as f32 / total as f32 } else { 0.0 });
        ui.painter().rect_filled(fill, CornerRadius::same(2), theme::OK);
        ui.add_space(12.0);
        ui.label(theme::faint("CHAPTERS"));
        ui.add_space(2.0);
        let mut pick = None;
        let current = self.book.chapter;
        let generating = self.book.job.as_ref().and_then(|j| p.find(j.0)).map(|(c, _)| c);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for (c, ch) in p.chapters.iter().enumerate() {
                let (d, t) = p.progress(ch);
                let sel = c == current;
                if theme::list_row(ui, sel, |ui| {
                    let numcol = if !ch.include { theme::FAINT } else if d == t && t > 0 { theme::OK } else { theme::MUTED };
                    ui.label(RichText::new(format!("{:02}", c + 1)).monospace().color(numcol));
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        let tc = if ch.include { theme::TEXT } else { theme::FAINT };
                        ui.add(egui::Label::new(RichText::new(&ch.title).color(tc)).truncate());
                        let sub = if !ch.include {
                            "skipped".to_string()
                        } else if generating == Some(c) {
                            format!("generating… {d}/{t}")
                        } else if d == t && t > 0 {
                            "✓ done".to_string()
                        } else {
                            format!("{d}/{t} takes")
                        };
                        ui.label(theme::faint(sub));
                    });
                })
                .clicked()
                {
                    pick = Some(c);
                }
            }
        });
        if let Some(c) = pick {
            self.book.chapter = c;
            self.book.editing = None;
        }
    }

    pub(super) fn book_center(&mut self, ui: &mut egui::Ui) {
        let Some(p) = &self.book.open else {
            ui.horizontal(|ui| {
                Self::panel_header(ui, "▤", "Audiobook");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| self.model_chip(ui));
            });
            ui.add_space(40.0);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("📖").size(44.0).color(theme::FAINT));
                ui.add_space(6.0);
                ui.label(RichText::new("Turn a book into an audiobook").font(theme::semibold(20.0)).color(theme::TEXT));
                ui.add_space(4.0);
                ui.label(theme::muted("Import an EPUB, PDF, Word or text file. It is split into chapters and paragraphs;"));
                ui.label(theme::muted("each paragraph gets its own take, so you can redo any line without redoing the chapter."));
            });
            ui.add_space(16.0);
            self.status_toast(ui);
            return;
        };
        let c = self.book.chapter.min(p.chapters.len().saturating_sub(1));
        let ch = &p.chapters[c];
        let (done, total) = p.progress(ch);
        let pending = Self::pending_ids(p, c).len();
        let chapter_secs: f32 = ch.items.iter().filter(|i| p.state(i) == TakeState::Ready).map(|i| i.take_secs).sum();
        let title = ch.title.clone();
        let include = ch.include;

        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("CHAPTER {}", c + 1)).size(12.0).color(theme::ACCENT_HOVER));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| self.model_chip(ui));
        });
        ui.label(RichText::new(&title).font(theme::semibold(22.0)).color(theme::TEXT));
        ui.horizontal(|ui| {
            ui.label(theme::muted(format!("{done} of {total} takes ready · {}", fmt_dur(chapter_secs))));
            let mut inc = include;
            if ui.checkbox(&mut inc, RichText::new("Include in the book").color(theme::MUTED)).changed() {
                if let Some(p) = &mut self.book.open {
                    p.chapters[c].include = inc;
                }
                self.book_touch();
            }
        });
        ui.add_space(10.0);

        // actions
        ui.horizontal(|ui| {
            if self.book_busy() {
                let b = egui::Button::new(RichText::new("■  Stop").font(theme::semibold(15.0))).min_size(Vec2::new(110.0, 44.0)).corner_radius(CornerRadius::same(10));
                if ui.add(b).clicked() {
                    self.book_stop();
                }
                let prog = if let Busy::Generating { progress, .. } = &self.busy { *progress } else { 0.0 };
                ui.vertical(|ui| {
                    let n = self.book.queue_done + 1;
                    let t = self.book.queue_total.max(n);
                    ui.label(RichText::new(format!("Generating take {n} of {t}")).color(theme::TEXT));
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(220.0, 4.0), egui::Sense::hover());
                    ui.painter().rect_filled(rect, CornerRadius::same(2), theme::RAISED);
                    let mut f = rect;
                    f.set_width(rect.width() * ((self.book.queue_done as f32 + prog) / t as f32).clamp(0.0, 1.0));
                    ui.painter().rect_filled(f, CornerRadius::same(2), theme::ACCENT);
                });
            } else {
                let label = if pending == 0 { "Chapter complete".to_string() } else if pending == total { "Generate chapter".to_string() } else { format!("Generate {pending} remaining") };
                if theme::primary_button(ui, &label, None, pending > 0 && self.idle()).clicked() {
                    if let Some(p) = &self.book.open {
                        let ids = Self::pending_ids(p, c);
                        self.book_enqueue(ids);
                    }
                }
            }
        });
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 16.0;
            let first = self.book.run_marks.first().map(|m| m.0);
            let running = first.is_some_and(|f| self.player.position(&Clip::BookRun(f)).is_some());
            if running {
                if Self::ghost_button(ui, "■  Stop playback").clicked() {
                    self.player.stop();
                }
            } else if done > 0 && Self::ghost_button(ui, "▶  Play chapter").clicked() {
                self.play_from(c, 0);
            }
            if done > 0 && Self::ghost_button(ui, "⬇  Export chapter").clicked() {
                self.export_chapter(c);
            }
        });
        ui.add_space(8.0);
        self.status_toast(ui);
        ui.add_space(6.0);

        // the items
        let playing = self.now_playing();
        let job = self.book.job.as_ref().map(|j| j.0);
        let scroll_to = self.book.scroll_to.take();
        let items = self.book.open.as_ref().unwrap().chapters[c].items.clone();
        let mut action: Option<(u64, &'static str)> = None;
        egui::ScrollArea::vertical().id_salt(("chapter", c)).auto_shrink([false, false]).show(ui, |ui| {
            ui.set_max_width(ui.available_width().min(820.0));
            let mut para_no = 0;
            for (idx, it) in items.iter().enumerate() {
                if it.kind == Kind::Para {
                    para_no += 1;
                }
                let state = self.book.open.as_ref().unwrap().state(it);
                let r = if it.kind == Kind::Break {
                    self.break_card(ui, it.id, &mut action)
                } else {
                    self.item_card(ui, it, idx, para_no, state, playing == Some(it.id), job == Some(it.id), &mut action)
                };
                let follow = playing == Some(it.id) && self.book.scrolled_to != Some(it.id);
                if follow {
                    self.book.scrolled_to = Some(it.id);
                }
                if scroll_to == Some(it.id) || follow {
                    r.scroll_to_me(Some(egui::Align::Center));
                }
                ui.add_space(8.0);
            }
            ui.add_space(30.0);
        });

        if let Some((id, what)) = action {
            self.item_action(c, id, what);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn item_card(
        &mut self,
        ui: &mut egui::Ui,
        it: &audiobook::Item,
        idx: usize,
        para_no: usize,
        state: TakeState,
        playing: bool,
        generating: bool,
        action: &mut Option<(u64, &'static str)>,
    ) -> egui::Response {
        let editing = self.book.editing.as_ref().is_some_and(|e| e.0 == it.id);
        let queued = self.book.queue.contains(&it.id);
        let (fill, stroke) = if playing {
            (Color32::from_rgb(0x1b, 0x22, 0x38), Stroke::new(1.0, theme::ACCENT))
        } else if generating {
            (theme::CARD, Stroke::new(1.0, theme::ACCENT.gamma_multiply(0.6)))
        } else {
            (theme::CARD, Stroke::new(1.0, theme::BORDER))
        };
        egui::Frame::new()
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    let tag = if it.kind == Kind::Title { "CHAPTER TITLE".to_string() } else { format!("¶ {para_no}") };
                    ui.label(RichText::new(tag).size(11.5).color(theme::FAINT));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if generating {
                            let p = if let Busy::Generating { progress, .. } = &self.busy { *progress } else { 0.0 };
                            state_chip(ui, &format!("generating {:.0}%", p * 100.0), theme::ACCENT_HOVER);
                        } else if queued {
                            state_chip(ui, "queued", theme::MUTED);
                        } else {
                            match state {
                                TakeState::Ready => state_chip(ui, &format!("✓ {:.1} s", it.take_secs), theme::OK),
                                TakeState::Changed => state_chip(ui, "text changed · redo", theme::WARN),
                                TakeState::Missing => state_chip(ui, "no take yet", theme::FAINT),
                            }
                        }
                    });
                });
                ui.add_space(2.0);
                if editing {
                    let buf = &mut self.book.editing.as_mut().unwrap().1;
                    let eid = egui::Id::NULL.with(("para_edit", it.id));
                    let r = ui.add(egui::TextEdit::multiline(buf).id(eid).desired_width(f32::INFINITY).desired_rows(3).font(egui::FontId::proportional(15.5)));
                    crate::textbox::context_menu(&r, eid, buf, true);
                    crate::textbox::bar(ui, eid, buf, true);
                    ui.horizontal(|ui| {
                        if ui.button("Save").clicked() {
                            *action = Some((it.id, "save"));
                        }
                        if ui.button("Save & redo").clicked() {
                            *action = Some((it.id, "save_redo"));
                        }
                        if Self::ghost_button(ui, "Cancel").clicked() {
                            *action = Some((it.id, "cancel"));
                        }
                    });
                } else {
                    let font = if it.kind == Kind::Title { theme::semibold(16.5) } else { egui::FontId::proportional(15.5) };
                    ui.add(egui::Label::new(RichText::new(&it.text).font(font).color(theme::TEXT)).wrap());
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 14.0;
                        let has = state != TakeState::Missing;
                        let busy_here = generating || queued;
                        if has && Self::ghost_button(ui, if playing && self.player.position(&Clip::BookItem(it.id)).is_some() { "■ Stop" } else { "▶ Play" }).clicked() {
                            *action = Some((it.id, "play"));
                        }
                        if !busy_here && Self::ghost_button(ui, if has { "⟳ Redo" } else { "✦ Generate" }).clicked() {
                            *action = Some((it.id, "redo"));
                        }
                        if Self::ghost_button(ui, "✎ Edit").clicked() {
                            *action = Some((it.id, "edit"));
                        }
                        if has && Self::ghost_button(ui, "▶▶ Play from here").clicked() {
                            *action = Some((it.id, "play_from"));
                        }
                        let _ = idx;
                        if !busy_here {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.add(egui::Button::new(RichText::new("✕").color(theme::FAINT)).frame(false)).on_hover_text("Remove from the chapter").clicked() {
                                    *action = Some((it.id, "delete"));
                                }
                            });
                        }
                    });
                }
            })
            .response
    }

    fn break_card(&mut self, ui: &mut egui::Ui, id: u64, action: &mut Option<(u64, &'static str)>) -> egui::Response {
        let pause = self.book.open.as_ref().map(|p| p.break_pause_ms).unwrap_or(0);
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 260.0).max(40.0) / 2.0;
            let (r, _) = ui.allocate_exact_size(Vec2::new(w, 12.0), egui::Sense::hover());
            ui.painter().line_segment([r.left_center(), r.right_center()], Stroke::new(1.0, theme::BORDER));
            ui.label(theme::faint(format!("✦  scene break · {:.1} s pause", pause as f32 / 1000.0)));
            let (r, _) = ui.allocate_exact_size(Vec2::new(w, 12.0), egui::Sense::hover());
            ui.painter().line_segment([r.left_center(), r.right_center()], Stroke::new(1.0, theme::BORDER));
            if ui.add(egui::Button::new(RichText::new("✕").color(theme::FAINT)).frame(false)).on_hover_text("Remove the pause").clicked() {
                *action = Some((id, "delete"));
            }
        })
        .response
    }

    fn item_action(&mut self, c: usize, id: u64, what: &str) {
        match what {
            "play" => self.play_item(id),
            "play_from" => {
                if let Some((_, i)) = self.book.open.as_ref().and_then(|p| p.find(id)) {
                    self.play_from(c, i);
                }
            }
            "redo" => self.book_enqueue(vec![id]),
            "edit" => {
                let text = self.book.open.as_ref().and_then(|p| p.find(id).map(|(c, i)| p.chapters[c].items[i].text.clone()));
                self.book.editing = text.map(|t| (id, t));
            }
            "cancel" => self.book.editing = None,
            "save" | "save_redo" => {
                if let Some((eid, text)) = self.book.editing.take() {
                    let text = text.trim().to_string();
                    if let Some(p) = &mut self.book.open {
                        if let Some(it) = p.item_mut(eid) {
                            it.text = text.clone();
                        }
                        if eid == id {
                            if let Some((c, i)) = p.find(id) {
                                if p.chapters[c].items[i].kind == Kind::Title && !text.is_empty() {
                                    p.chapters[c].title = text;
                                }
                            }
                        }
                    }
                    self.book_save_now();
                    if what == "save_redo" {
                        self.book_enqueue(vec![id]);
                    }
                }
            }
            "delete" => {
                self.player.stop();
                if let Some(p) = &mut self.book.open {
                    p.remove_item(id);
                }
                self.book_save_now();
            }
            _ => {}
        }
    }

    pub(super) fn book_details(&mut self, ui: &mut egui::Ui) {
        Self::panel_header(ui, "⚙", "Narration");
        ui.add_space(14.0);
        if self.book.open.is_none() {
            ui.label(theme::muted("Open or import a book to set its narrator, pauses and pronunciations."));
            return;
        }
        let voices = self.voices.clone();
        let busy = self.book_busy();
        let mut changed = false;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().slider_width = (ui.available_width() - 190.0).clamp(70.0, 160.0);
            let p = self.book.open.as_mut().unwrap();
            ui.label(theme::faint("NARRATOR"));
            let current = p.voice_id.as_ref().and_then(|id| voices.iter().find(|v| &v.id == id)).map(|v| v.name.clone()).unwrap_or_else(|| "Automatic".into());
            ui.add_enabled_ui(!busy, |ui| {
                egui::ComboBox::from_id_salt("book_voice").selected_text(current).width(ui.available_width() - 8.0).show_ui(ui, |ui| {
                    for v in &voices {
                        if ui.selectable_label(p.voice_id.as_deref() == Some(&v.id), &v.name).clicked() {
                            p.voice_id = Some(v.id.clone());
                            changed = true;
                        }
                    }
                    if ui.selectable_label(p.voice_id.is_none(), "Automatic (voice may change)").clicked() {
                        p.voice_id = None;
                        changed = true;
                    }
                });
            });
            if p.voice_id.is_none() {
                ui.label(RichText::new("Pick a cloned voice so every paragraph sounds like the same narrator.").size(12.5).color(theme::WARN));
            }
            ui.add_space(10.0);
            ui.label(theme::faint("LANGUAGE"));
            ui.add_enabled_ui(!busy, |ui| {
                changed |= super::language_combo(ui, "book_lang", &mut p.language, &mut self.lang_filter, &self.languages);
            });
            changed |= super::delivery_ui(ui, "book", &mut p.delivery, false, false);
            ui.label(theme::faint("Pitch, volume and effect apply when playing and exporting. Speed, accent and expressiveness mark takes for redo."));
            ui.add_space(10.0);
            ui.label(theme::faint("PAUSES"));
            egui::Grid::new("book_timing").num_columns(2).spacing([10.0, 8.0]).show(ui, |ui| {
                let ms = |ui: &mut egui::Ui, label: &str, v: &mut u32, max: u32| {
                    ui.label(theme::muted(label));
                    let mut f = *v as f32 / 1000.0;
                    let r = ui.add(egui::Slider::new(&mut f, 0.0..=max as f32 / 1000.0).step_by(0.1).fixed_decimals(1).suffix(" s")).changed();
                    *v = (f * 1000.0).round() as u32;
                    ui.end_row();
                    r
                };
                changed |= ms(ui, "Between paragraphs", &mut p.para_pause_ms, 3000);
                changed |= ms(ui, "Scene break", &mut p.break_pause_ms, 5000);
                changed |= ms(ui, "After chapter title", &mut p.title_pause_ms, 4000);
            });
            ui.label(theme::faint("Pauses apply when playing and exporting; no need to regenerate."));
            ui.add_space(14.0);

            ui.label(theme::faint("PRONUNCIATION"));
            ui.label(theme::faint("Write names the way they should sound. Takes that use a changed word are marked for redo."));
            ui.add_space(4.0);
            let mut remove = None;
            let w = ((ui.available_width() - 60.0) / 2.0).max(60.0);
            for (n, e) in p.lexicon.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    changed |= ui.add(egui::TextEdit::singleline(&mut e.from).desired_width(w).hint_text("Shiro-kun")).changed();
                    ui.label(theme::faint("→"));
                    changed |= ui.add(egui::TextEdit::singleline(&mut e.to).desired_width(w).hint_text("Siro kun")).changed();
                    if ui.add(egui::Button::new(RichText::new("✕").color(theme::FAINT)).frame(false)).clicked() {
                        remove = Some(n);
                    }
                });
            }
            if let Some(n) = remove {
                p.lexicon.remove(n);
                changed = true;
            }
            if ui.button("＋  Add a word").clicked() {
                p.lexicon.push(LexEntry::default());
                changed = true;
            }
            ui.add_space(16.0);
            ui.separator();
            ui.add_space(10.0);
            ui.label(theme::faint("WHOLE BOOK"));
            ui.add_space(4.0);
            let pending: usize = (0..p.chapters.len()).filter(|&c| p.chapters[c].include).map(|c| Self::pending_ids(p, c).len()).sum();
            let can = !busy && pending > 0;
            if ui.add_enabled(can, egui::Button::new(format!("✦  Generate all remaining ({pending})")).min_size(Vec2::new(ui.available_width(), 34.0))).clicked() {
                let ids: Vec<u64> = (0..p.chapters.len()).filter(|&c| p.chapters[c].include).flat_map(|c| Self::pending_ids(p, c)).collect();
                self.book.queue.extend(ids.iter().copied());
                self.book.queue_done = 0;
                self.book.queue_total = ids.len();
            }
            ui.add_space(4.0);
            if ui.add_enabled(!busy, egui::Button::new("⬇  Export all chapters…").min_size(Vec2::new(ui.available_width(), 34.0))).clicked() {
                self.export_book();
            }
            ui.add_space(16.0);
            let p = self.book.open.as_ref().unwrap();
            ui.label(theme::faint(format!("Imported from {}", p.source_file)));
            ui.add_space(6.0);
            if !busy {
                if self.book.confirm_delete {
                    ui.horizontal(|ui| {
                        let b = egui::Button::new(RichText::new("Delete book and takes").color(Color32::WHITE)).fill(Color32::from_rgb(0xa8, 0x2f, 0x3c));
                        if ui.add(b).clicked() {
                            let p = self.book.open.take().unwrap();
                            let _ = p.delete();
                            self.book.list.retain(|x| x.id != p.id);
                            self.book.confirm_delete = false;
                            self.player.stop();
                        }
                        if ui.button("Keep").clicked() {
                            self.book.confirm_delete = false;
                        }
                    });
                } else if Self::ghost_button(ui, "🗑  Delete this book project").clicked() {
                    self.book.confirm_delete = true;
                }
            }
        });
        if changed {
            self.book_touch();
        }
    }
}

