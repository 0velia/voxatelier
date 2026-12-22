//! The Audio Composer section: tracks and clips on a timeline, live playback,
//! clip editing (move, trim, split, gain, fades), undo, export.

use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, Vec2};

use super::VsApp;
use crate::composer::{self, Clip, History, MediaCache, MixSource, Project, TrackKind, MIX_RATE};
use crate::player::Clip as PlayClip;
use crate::theme;

const HEADER_W: f32 = 170.0;
const RULER_H: f32 = 26.0;
const EDGE: f32 = 7.0;

#[derive(Clone, Copy, PartialEq)]
enum DragKind {
    Move,
    TrimLeft,
    TrimRight,
}

#[derive(Clone)]
struct Drag {
    kind: DragKind,
    clip: u64,
    /// Pointer time minus clip start when the drag began.
    grab: f64,
    orig: Clip,
}

pub struct ComposerState {
    pub list: Vec<Project>,
    pub open: Option<Project>,
    pub cache: MediaCache,
    history: History,
    pub selected: Option<u64>,
    pub playhead: f64,
    /// While playing: where playback started.
    play_from: Option<f64>,
    restart: bool,
    pps: f32,
    view: f64,
    drag: Option<Drag>,
    scrub: bool,
    snap: bool,
    dirty: Option<Instant>,
    confirm_delete: bool,
    add_book: Option<String>,
}

impl ComposerState {
    pub fn load() -> Self {
        Self {
            list: composer::load_projects(),
            open: None,
            cache: MediaCache::new(),
            history: History::default(),
            selected: None,
            playhead: 0.0,
            play_from: None,
            restart: false,
            pps: 40.0,
            view: 0.0,
            drag: None,
            scrub: false,
            snap: true,
            dirty: None,
            confirm_delete: false,
            add_book: None,
        }
    }
}

fn fmt_t(t: f64) -> String {
    let t = t.max(0.0);
    let m = (t / 60.0) as u32;
    format!("{}:{:04.1}", m, t - m as f64 * 60.0)
}

fn track_color(kind: TrackKind) -> Color32 {
    match kind {
        TrackKind::Voice => Color32::from_rgb(0x3d, 0x6e, 0xf5),
        TrackKind::Effects => Color32::from_rgb(0xec, 0x4f, 0x7d),
        TrackKind::Music => Color32::from_rgb(0x4c, 0xc3, 0x8a),
        TrackKind::Other => Color32::from_rgb(0xf0, 0x9a, 0x4a),
    }
}

impl VsApp {
    fn comp_open(&mut self, p: Project) {
        self.player.stop();
        let c = &mut self.composer;
        c.play_from = None;
        let missing = p.load_media(&mut c.cache);
        c.open = Some(p);
        c.history.clear();
        c.selected = None;
        c.playhead = 0.0;
        c.view = 0.0;
        c.confirm_delete = false;
        if !missing.is_empty() {
            self.set_status(format!("Some audio files are missing: {}", missing.join(", ")), true);
        }
    }

    pub(super) fn composer_open_for_test(&mut self, p: Project) {
        self.comp_open(p);
        self.composer.selected = self.composer.open.as_ref().and_then(|p| p.clips.get(1).map(|c| c.id));
        self.composer.playhead = 3.2;
    }

    fn comp_new_project(&mut self) {
        let n = self.composer.list.len() + 1;
        let p = Project::new(&format!("Project {n}"));
        let _ = p.save();
        self.composer.list.insert(0, p.clone());
        self.comp_open(p);
    }

    fn comp_touch(&mut self) {
        self.composer.dirty = Some(Instant::now());
        if self.composer.play_from.is_some() {
            self.composer.restart = true;
        }
    }

    fn comp_save_now(&mut self) {
        if let Some(p) = &self.composer.open {
            if let Err(e) = p.save() {
                self.status = Some((format!("Could not save the project: {e}"), true));
            }
            if let Some(slot) = self.composer.list.iter_mut().find(|x| x.id == p.id) {
                *slot = p.clone();
            }
        }
        self.composer.dirty = None;
    }

    /// Snapshot for undo, before a change.
    fn comp_record(&mut self) {
        if let Some(p) = &self.composer.open {
            self.composer.history.record(p);
        }
    }

    /// Put audio on a track of `kind` at the playhead (a project is made if none is open).
    pub(super) fn composer_add_audio(&mut self, name: &str, samples: Vec<f32>, rate: u32, kind: TrackKind) {
        if self.composer.open.is_none() {
            if let Some(p) = self.composer.list.first().cloned() {
                self.comp_open(p);
            } else {
                self.comp_new_project();
            }
        }
        self.comp_record();
        let at = self.composer.playhead;
        let c = &mut self.composer;
        let p = c.open.as_mut().unwrap();
        let track = p.track_of(kind);
        match p.add_audio(&mut c.cache, name, samples, rate, track, at) {
            Ok(id) => {
                c.selected = Some(id);
                let pname = p.name.clone();
                self.comp_touch();
                self.set_status(format!("Added \"{name}\" to {pname} at {}.", fmt_t(at)), false);
            }
            Err(e) => self.set_status(format!("Could not add the audio: {e}"), true),
        }
    }

    pub(super) fn composer_playing(&self) -> bool {
        self.composer.play_from.is_some()
    }

    fn comp_play(&mut self) {
        let Some(p) = &self.composer.open else { return };
        let plan = Arc::new(p.plan(&self.composer.cache));
        if plan.items.is_empty() {
            self.set_status("Add some audio first.", true);
            return;
        }
        let from = if self.composer.playhead >= plan.duration - 0.05 { 0.0 } else { self.composer.playhead };
        match self.player.play_source(PlayClip::Composer, MixSource::new(plan, from)) {
            Ok(()) => {
                self.composer.play_from = Some(from);
                self.composer.playhead = from;
            }
            Err(e) => self.set_status(e, true),
        }
    }

    fn comp_pause(&mut self) {
        self.player.stop();
        self.composer.play_from = None;
    }

    /// Per frame: playhead follow, restarts after edits, autosave.
    pub(super) fn composer_tick(&mut self) {
        if let Some(from) = self.composer.play_from {
            match self.player.position(&PlayClip::Composer) {
                Some(t) => self.composer.playhead = from + t as f64,
                None => self.composer.play_from = None,
            }
        }
        if self.composer.restart && self.composer.drag.is_none() {
            self.composer.restart = false;
            if self.composer.play_from.is_some() {
                self.comp_play();
            }
        }
        if self.composer.dirty.is_some_and(|t| t.elapsed().as_secs_f32() > 0.8) {
            self.comp_save_now();
        }
    }

    fn comp_split(&mut self) {
        let Some(id) = self.composer.selected else { return };
        let t = self.composer.playhead;
        let ok = self.composer.open.as_ref().and_then(|p| p.clip(id)).is_some_and(|c| t > c.start + 0.01 && t < c.end() - 0.01);
        if !ok {
            self.set_status("Put the playhead inside the selected clip to split it.", true);
            return;
        }
        self.comp_record();
        let p = self.composer.open.as_mut().unwrap();
        self.composer.selected = p.split(id, t);
        self.comp_touch();
    }

    fn comp_delete(&mut self) {
        let Some(id) = self.composer.selected.take() else { return };
        self.comp_record();
        if let Some(p) = &mut self.composer.open {
            p.remove_clip(id);
        }
        self.comp_touch();
    }

    fn comp_duplicate(&mut self) {
        let Some(id) = self.composer.selected else { return };
        self.comp_record();
        if let Some(p) = &mut self.composer.open {
            self.composer.selected = p.duplicate(id);
        }
        self.comp_touch();
    }

    fn comp_undo(&mut self, redo: bool) {
        let c = &mut self.composer;
        if let Some(p) = &mut c.open {
            let done = if redo { c.history.redo(p) } else { c.history.undo(p) };
            if done {
                if c.selected.is_some_and(|id| p.clip(id).is_none()) {
                    c.selected = None;
                }
                self.comp_touch();
            }
        }
    }

    fn comp_export(&mut self) {
        let Some(p) = &self.composer.open else { return };
        if p.clips.is_empty() {
            self.set_status("There is nothing to export yet.", true);
            return;
        }
        let name = format!("{}.wav", crate::audiobook::safe_file_name(&p.name));
        let mut dlg = rfd::FileDialog::new().add_filter("WAV audio", &["wav"]).set_file_name(name);
        if let Some(d) = &self.settings.last_output_dir {
            dlg = dlg.set_directory(d);
        }
        let Some(path) = dlg.save_file() else { return };
        let plan = p.plan(&self.composer.cache);
        let audio = plan.render(0.0, plan.duration + 0.25);
        match vs_audio::write_wav_i16(&path, &audio, MIX_RATE) {
            Ok(()) => {
                self.settings.last_output_dir = path.parent().map(|x| x.to_path_buf());
                self.settings.save();
                self.set_status(format!("Exported {} ({}).", path.display(), fmt_t(plan.duration)), false);
            }
            Err(e) => self.set_status(e.to_string(), true),
        }
    }

    fn comp_import(&mut self) {
        let Some(path) = rfd::FileDialog::new().add_filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a", "aac"]).pick_file() else { return };
        match vs_audio::load_audio(&path) {
            Ok(w) => {
                let name = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "Audio".into());
                let kind = self
                    .composer
                    .open
                    .as_ref()
                    .and_then(|p| p.clip(self.composer.selected?).and_then(|c| p.tracks.iter().find(|t| t.id == c.track)).map(|t| t.kind))
                    .unwrap_or(TrackKind::Other);
                self.composer_add_audio(&name, w.samples, w.sample_rate, kind);
            }
            Err(e) => self.set_status(format!("Could not read {}: {e}", path.display()), true),
        }
    }

    // ------------------------------------------------------------ left panel

    pub(super) fn composer_list(&mut self, ui: &mut egui::Ui) {
        Self::panel_header(ui, "🎛", "Composer");
        ui.add_space(12.0);
        let b = egui::Button::new(RichText::new("＋  New project").font(theme::semibold(14.0)).color(Color32::WHITE))
            .fill(theme::ACCENT)
            .min_size(Vec2::new(ui.available_width(), 36.0))
            .corner_radius(CornerRadius::same(10));
        if ui.add(b).clicked() {
            self.comp_new_project();
        }
        ui.add_space(10.0);
        ui.label(theme::faint("PROJECTS"));
        let open_id = self.composer.open.as_ref().map(|p| p.id.clone());
        let mut pick = None;
        egui::ScrollArea::vertical().id_salt("comp_projects").max_height(170.0).auto_shrink([false, true]).show(ui, |ui| {
            if self.composer.list.is_empty() {
                ui.label(theme::faint("No projects yet."));
            }
            for (i, p) in self.composer.list.iter().enumerate() {
                let sel = open_id.as_deref() == Some(&p.id);
                if theme::list_row(ui, sel, |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.add(egui::Label::new(RichText::new(&p.name).color(theme::TEXT)).truncate());
                        ui.label(theme::faint(format!("{} clips · {}", p.clips.len(), fmt_t(p.duration()))));
                    });
                })
                .clicked()
                    && !sel
                {
                    pick = Some(i);
                }
            }
        });
        if let Some(i) = pick {
            self.comp_save_now();
            let p = self.composer.list[i].clone();
            self.comp_open(p);
        }

        ui.add_space(12.0);
        ui.label(theme::faint("ADD AUDIO AT THE PLAYHEAD"));
        ui.add_space(2.0);
        egui::ScrollArea::vertical().id_salt("comp_sources").auto_shrink([false, false]).show(ui, |ui| {
            egui::CollapsingHeader::new(RichText::new("🔊 Sound effects").color(theme::TEXT)).default_open(true).show(ui, |ui| {
                let items = self.sfx.items.clone();
                if items.is_empty() {
                    ui.label(theme::faint("Make some in Sound effects."));
                }
                for it in items.iter().take(40) {
                    ui.horizontal(|ui| {
                        if ui.small_button("➕").on_hover_text("Add to the Effects track").clicked() {
                            self.sfx_add_to_composer(it);
                        }
                        let playing = self.player.position(&PlayClip::Sfx(it.id.clone())).is_some();
                        if ui.small_button(if playing { "■" } else { "▶" }).clicked() {
                            if let Some((s, r, _)) = self.sfx_audio(it) {
                                let _ = self.player.toggle(PlayClip::Sfx(it.id.clone()), &s, r);
                                self.composer.play_from = None;
                            }
                        }
                        ui.add(egui::Label::new(RichText::new(&it.name).color(theme::MUTED)).truncate());
                    });
                }
            });
            egui::CollapsingHeader::new(RichText::new("🎙 Studio take").color(theme::TEXT)).show(ui, |ui| match self.take.as_ref().map(|t| t.audio.clone()) {
                Some(a) => {
                    let words: String = self.text.split_whitespace().take(5).collect::<Vec<_>>().join(" ");
                    ui.label(theme::faint(format!("{:.1} s · \"{words}…\"", a.duration_secs())));
                    if ui.button("➕  Add the latest take").clicked() {
                        let name = if words.is_empty() { "Take".to_string() } else { words };
                        self.composer_add_audio(&name, a.samples.clone(), a.sample_rate, TrackKind::Voice);
                    }
                }
                None => {
                    ui.label(theme::faint("Synthesize something in Studio first."));
                }
            });
            egui::CollapsingHeader::new(RichText::new("📖 Audiobook chapters").color(theme::TEXT)).show(ui, |ui| {
                let books: Vec<(String, String)> = self.book.list.iter().map(|b| (b.id.clone(), b.title.clone())).collect();
                if books.is_empty() {
                    ui.label(theme::faint("No audiobooks yet."));
                    return;
                }
                let cur = self.composer.add_book.clone().filter(|id| books.iter().any(|b| &b.0 == id)).unwrap_or_else(|| books[0].0.clone());
                let title = books.iter().find(|b| b.0 == cur).map(|b| b.1.clone()).unwrap_or_default();
                egui::ComboBox::from_id_salt("comp_book").selected_text(title).width(ui.available_width() - 8.0).show_ui(ui, |ui| {
                    for (id, t) in &books {
                        if ui.selectable_label(*id == cur, t).clicked() {
                            self.composer.add_book = Some(id.clone());
                        }
                    }
                });
                let Some(book) = self.book.list.iter().find(|b| b.id == cur).cloned() else { return };
                for (c, ch) in book.chapters.iter().enumerate() {
                    let (done, total) = book.progress(ch);
                    ui.horizontal(|ui| {
                        if ui.add_enabled(done > 0, egui::Button::new("➕").small()).on_hover_text("Add this chapter's narration to the Voice track").clicked() {
                            match book.render_chapter(c, 0, true) {
                                Ok((audio, _)) => self.composer_add_audio(&ch.title, audio, crate::audiobook::RATE, TrackKind::Voice),
                                Err(e) => self.set_status(e, true),
                            }
                        }
                        ui.add(egui::Label::new(RichText::new(format!("{:02} {}", c + 1, ch.title)).color(if done > 0 { theme::MUTED } else { theme::FAINT })).truncate())
                            .on_hover_text(format!("{done} of {total} takes"));
                    });
                }
            });
            ui.add_space(6.0);
            if ui.add(egui::Button::new("📂  Import an audio file…").min_size(Vec2::new(ui.available_width(), 32.0))).clicked() {
                self.comp_import();
            }
        });
    }

    // ------------------------------------------------------------ timeline

    pub(super) fn composer_center(&mut self, ui: &mut egui::Ui) {
        if self.composer.open.is_none() {
            ui.horizontal(|ui| Self::panel_header(ui, "▤", "Audio composer"));
            ui.add_space(40.0);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("🎛").size(44.0).color(theme::FAINT));
                ui.add_space(6.0);
                ui.label(RichText::new("Put narration, sound effects and music together").font(theme::semibold(20.0)).color(theme::TEXT));
                ui.add_space(4.0);
                ui.label(theme::muted("Make a project, add audio from the left, then move, trim and fade clips on the timeline."));
                ui.add_space(14.0);
                if theme::primary_button(ui, "New project", None, true).clicked() {
                    self.comp_new_project();
                }
            });
            ui.add_space(16.0);
            self.status_toast(ui);
            return;
        }

        // keyboard shortcuts (not while typing in a text box)
        let typing = ui.ctx().egui_wants_keyboard_input();
        if !typing {
            let (space, del, split, undo, redo, dup) = ui.input_mut(|i| {
                (
                    i.consume_key(egui::Modifiers::NONE, egui::Key::Space),
                    i.consume_key(egui::Modifiers::NONE, egui::Key::Delete) || i.consume_key(egui::Modifiers::NONE, egui::Key::Backspace),
                    i.consume_key(egui::Modifiers::NONE, egui::Key::S),
                    i.consume_key(egui::Modifiers::COMMAND, egui::Key::Z),
                    i.consume_key(egui::Modifiers::COMMAND, egui::Key::Y) || i.consume_key(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, egui::Key::Z),
                    i.consume_key(egui::Modifiers::COMMAND, egui::Key::D),
                )
            });
            if space {
                if self.composer_playing() { self.comp_pause() } else { self.comp_play() }
            }
            if del {
                self.comp_delete();
            }
            if split {
                self.comp_split();
            }
            if undo {
                self.comp_undo(false);
            }
            if redo {
                self.comp_undo(true);
            }
            if dup {
                self.comp_duplicate();
            }
        }

        // toolbar
        let duration = self.composer.open.as_ref().map(|p| p.duration()).unwrap_or(0.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
            let playing = self.composer_playing();
            let (rect, resp) = ui.allocate_exact_size(Vec2::splat(38.0), Sense::click());
            ui.painter().circle_filled(rect.center(), 19.0, if resp.hovered() { theme::ACCENT_HOVER } else { theme::ACCENT });
            let c = rect.center();
            if playing {
                for dx in [-4.0, 4.0] {
                    ui.painter().rect_filled(Rect::from_center_size(c + Vec2::new(dx, 0.0), Vec2::new(4.0, 13.0)), CornerRadius::same(1), Color32::WHITE);
                }
            } else {
                let tri = vec![c + Vec2::new(-4.5, -7.5), c + Vec2::new(-4.5, 7.5), c + Vec2::new(8.0, 0.0)];
                ui.painter().add(egui::Shape::convex_polygon(tri, Color32::WHITE, Stroke::NONE));
            }
            if resp.on_hover_text("Play / pause (Space)").on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                if playing { self.comp_pause() } else { self.comp_play() }
            }
            if ui.button("⏮").on_hover_text("Back to the start").clicked() {
                let was = self.composer_playing();
                self.comp_pause();
                self.composer.playhead = 0.0;
                self.composer.view = 0.0;
                if was {
                    self.comp_play();
                }
            }
            ui.label(RichText::new(format!("{}  /  {}", fmt_t(self.composer.playhead), fmt_t(duration))).monospace().size(14.0).color(theme::TEXT));
            ui.separator();
            let can_undo = self.composer.history.can_undo();
            let can_redo = self.composer.history.can_redo();
            if ui.add_enabled(can_undo, egui::Button::new("↶")).on_hover_text("Undo (Ctrl+Z)").clicked() {
                self.comp_undo(false);
            }
            if ui.add_enabled(can_redo, egui::Button::new("↷")).on_hover_text("Redo (Ctrl+Y)").clicked() {
                self.comp_undo(true);
            }
            let has_sel = self.composer.selected.is_some();
            if ui.add_enabled(has_sel, egui::Button::new("✂ Split")).on_hover_text("Split the selected clip at the playhead (S)").clicked() {
                self.comp_split();
            }
            if ui.add_enabled(has_sel, egui::Button::new("🗑")).on_hover_text("Delete the selected clip (Delete)").clicked() {
                self.comp_delete();
            }
            ui.separator();
            if ui.button("－").on_hover_text("Zoom out (Ctrl + wheel)").clicked() {
                self.composer.pps = (self.composer.pps / 1.5).max(2.0);
            }
            if ui.button("＋").on_hover_text("Zoom in").clicked() {
                self.composer.pps = (self.composer.pps * 1.5).min(600.0);
            }
            ui.toggle_value(&mut self.composer.snap, "🧲").on_hover_text("Snap clips to each other and to the playhead");
            ui.separator();
            {
                ui.menu_button("➕ Track", |ui| {
                    for k in [TrackKind::Voice, TrackKind::Effects, TrackKind::Music, TrackKind::Other] {
                        if ui.button(k.label()).clicked() {
                            self.comp_record();
                            if let Some(p) = &mut self.composer.open {
                                p.add_track(k);
                            }
                            self.comp_touch();
                            ui.close();
                        }
                    }
                });
                if ui.add_enabled(duration > 0.0, egui::Button::new(RichText::new("⬇ Export WAV").color(Color32::WHITE)).fill(theme::ACCENT)).clicked() {
                    self.comp_export();
                }
            }
        });
        ui.add_space(8.0);
        self.status_toast(ui);
        if self.status.is_some() {
            ui.add_space(6.0);
        }

        // timeline area
        let avail = ui.available_rect_before_wrap();
        let area = Rect::from_min_max(avail.min, Pos2::new(avail.max.x, avail.max.y - 4.0));
        ui.allocate_rect(area, Sense::hover());
        self.comp_timeline(ui, area);
    }

    fn comp_timeline(&mut self, ui: &mut egui::Ui, area: Rect) {
        let painter = ui.painter_at(area);
        painter.rect_filled(area, CornerRadius::same(12), theme::INPUT);
        let lanes_x = area.left() + HEADER_W;
        let lanes_w = (area.width() - HEADER_W - 8.0).max(50.0);
        let scroll_h = 12.0;
        let ntracks = self.composer.open.as_ref().map(|p| p.tracks.len()).unwrap_or(0).max(1);
        let track_h = ((area.height() - RULER_H - scroll_h - 8.0) / ntracks as f32).clamp(44.0, 96.0);
        let pps = self.composer.pps as f64;

        // zoom (ctrl + wheel) and scroll (wheel) when hovering the lanes
        let lanes_rect = Rect::from_min_size(Pos2::new(lanes_x, area.top()), Vec2::new(lanes_w, area.height()));
        if ui.rect_contains_pointer(lanes_rect) {
            let (scroll, zoom, ptr) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta(), i.pointer.hover_pos()));
            if (zoom - 1.0).abs() > 1e-3 {
                if let Some(p) = ptr {
                    let t_at = self.composer.view + ((p.x - lanes_x) as f64) / pps;
                    self.composer.pps = (self.composer.pps * zoom).clamp(2.0, 600.0);
                    self.composer.view = (t_at - ((p.x - lanes_x) as f64) / self.composer.pps as f64).max(0.0);
                }
            } else if scroll.x.abs() + scroll.y.abs() > 0.5 {
                let d = if scroll.x.abs() > scroll.y.abs() { scroll.x } else { scroll.y };
                self.composer.view = (self.composer.view - d as f64 / pps).max(0.0);
            }
        }
        let pps = self.composer.pps as f64;
        let view = self.composer.view;
        let x_of = |t: f64| lanes_x + ((t - view) * pps) as f32;
        let t_of = |x: f32| view + ((x - lanes_x) as f64) / pps;

        let Some(project) = self.composer.open.clone() else { return };
        let duration = project.duration();

        // ruler
        let ruler = Rect::from_min_size(Pos2::new(lanes_x, area.top()), Vec2::new(lanes_w, RULER_H));
        let step = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0].into_iter().find(|s| s * pps >= 70.0).unwrap_or(600.0);
        let mut t = (view / step).floor() * step;
        while x_of(t) < ruler.right() {
            let x = x_of(t);
            if x >= lanes_x {
                painter.line_segment([Pos2::new(x, ruler.bottom() - 7.0), Pos2::new(x, ruler.bottom())], Stroke::new(1.0, theme::FAINT));
                painter.text(Pos2::new(x + 3.0, ruler.top() + 5.0), egui::Align2::LEFT_TOP, fmt_t(t), egui::FontId::proportional(11.0), theme::FAINT);
                painter.line_segment([Pos2::new(x, ruler.bottom()), Pos2::new(x, area.bottom() - scroll_h)], Stroke::new(1.0, Color32::from_white_alpha(8)));
            }
            t += step;
        }
        let ruler_resp = ui.interact(ruler, egui::Id::NULL.with("comp_ruler"), Sense::click_and_drag());
        if let Some(p) = ruler_resp.interact_pointer_pos() {
            if ruler_resp.clicked() || ruler_resp.dragged() {
                self.composer.playhead = t_of(p.x).max(0.0);
                self.composer.scrub = true;
            }
        }
        if ruler_resp.drag_stopped() || ruler_resp.clicked() {
            self.composer.scrub = false;
            if self.composer_playing() {
                self.composer.restart = true;
                self.composer.play_from = Some(self.composer.playhead);
            }
        }

        // tracks
        let mut track_actions: Vec<(u64, &'static str, f32)> = Vec::new();
        let any_solo = project.tracks.iter().any(|t| t.solo);
        for (i, tr) in project.tracks.iter().enumerate() {
            let top = area.top() + RULER_H + i as f32 * track_h;
            let header = Rect::from_min_size(Pos2::new(area.left(), top), Vec2::new(HEADER_W - 6.0, track_h - 4.0));
            let lane = Rect::from_min_size(Pos2::new(lanes_x, top), Vec2::new(lanes_w, track_h - 4.0));
            let col = track_color(tr.kind);
            let audible = !tr.mute && (!any_solo || tr.solo);
            painter.rect_filled(header.shrink2(Vec2::new(6.0, 0.0)), CornerRadius::same(8), theme::CARD);
            painter.rect_filled(Rect::from_min_size(header.min + Vec2::new(6.0, 8.0), Vec2::new(3.0, header.height() - 16.0)), CornerRadius::same(2), col);
            painter.rect_filled(lane, CornerRadius::same(6), Color32::from_white_alpha(if i % 2 == 0 { 4 } else { 7 }));
            let lane_resp = ui.interact(lane, egui::Id::NULL.with(("lane", tr.id)), Sense::click());
            if lane_resp.clicked() {
                if let Some(p) = lane_resp.interact_pointer_pos() {
                    self.composer.playhead = t_of(p.x).max(0.0);
                    self.composer.selected = None;
                    if self.composer_playing() {
                        self.composer.restart = true;
                        self.composer.play_from = Some(self.composer.playhead);
                    }
                }
            }
            // header controls
            let mut hui = ui.new_child(egui::UiBuilder::new().max_rect(header.shrink2(Vec2::new(16.0, 6.0))).layout(egui::Layout::top_down(egui::Align::Min)));
            hui.spacing_mut().item_spacing.y = 3.0;
            hui.horizontal(|ui| {
                ui.add(egui::Label::new(RichText::new(&tr.name).font(theme::semibold(13.0)).color(if audible { theme::TEXT } else { theme::FAINT })).truncate());
            });
            hui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let m = egui::Button::new(RichText::new("M").size(11.5).color(if tr.mute { Color32::WHITE } else { theme::MUTED })).fill(if tr.mute { theme::WARN } else { theme::RAISED }).min_size(Vec2::new(22.0, 20.0));
                if ui.add(m).on_hover_text("Mute").clicked() {
                    track_actions.push((tr.id, "mute", 0.0));
                }
                let s = egui::Button::new(RichText::new("S").size(11.5).color(if tr.solo { Color32::WHITE } else { theme::MUTED })).fill(if tr.solo { theme::OK } else { theme::RAISED }).min_size(Vec2::new(22.0, 20.0));
                if ui.add(s).on_hover_text("Solo: hear only this track").clicked() {
                    track_actions.push((tr.id, "solo", 0.0));
                }
                let mut v = tr.volume;
                ui.spacing_mut().slider_width = 70.0;
                let r = ui.add(egui::Slider::new(&mut v, 0.0..=2.0).show_value(false)).on_hover_text(format!("Track volume {:.0}%", v * 100.0));
                if r.drag_started() {
                    track_actions.push((tr.id, "record", 0.0));
                }
                if r.changed() {
                    track_actions.push((tr.id, "volume", v));
                }
            });
            if track_h > 60.0 {
                hui.horizontal(|ui| {
                    ui.label(theme::faint(tr.kind.label()));
                    if ui.add(egui::Button::new(RichText::new("✕").size(11.0).color(theme::FAINT)).frame(false)).on_hover_text("Remove this track and its clips").clicked() {
                        track_actions.push((tr.id, "remove", 0.0));
                    }
                });
            }
        }
        for (id, what, v) in track_actions {
            if what != "volume" {
                self.comp_record();
            }
            if let Some(p) = &mut self.composer.open {
                match what {
                    "mute" => if let Some(t) = p.tracks.iter_mut().find(|t| t.id == id) { t.mute = !t.mute },
                    "solo" => if let Some(t) = p.tracks.iter_mut().find(|t| t.id == id) { t.solo = !t.solo },
                    "volume" => if let Some(t) = p.tracks.iter_mut().find(|t| t.id == id) { t.volume = v },
                    "remove" => p.remove_track(id),
                    _ => {}
                }
            }
            self.comp_touch();
        }

        // clips
        let lane_of = |y: f32| -> Option<usize> {
            let i = ((y - area.top() - RULER_H) / track_h).floor();
            (i >= 0.0 && (i as usize) < project.tracks.len()).then_some(i as usize)
        };
        let clip_painter = ui.painter_at(Rect::from_min_max(Pos2::new(lanes_x, area.top() + RULER_H), Pos2::new(lanes_x + lanes_w, area.bottom() - scroll_h)));
        let mut drag_update: Option<(Drag, Pos2)> = None;
        let mut drag_start: Option<Drag> = None;
        let mut drag_end = false;
        let mut select: Option<u64> = None;
        for c in &project.clips {
            let Some(ti) = project.tracks.iter().position(|t| t.id == c.track) else { continue };
            let tr = &project.tracks[ti];
            let top = area.top() + RULER_H + ti as f32 * track_h + 3.0;
            let x0 = x_of(c.start);
            let x1 = x_of(c.end());
            if x1 < lanes_x || x0 > lanes_x + lanes_w {
                continue;
            }
            let r = Rect::from_min_max(Pos2::new(x0, top), Pos2::new(x1.max(x0 + 3.0), top + track_h - 10.0));
            let sel = self.composer.selected == Some(c.id);
            let col = track_color(tr.kind);
            clip_painter.rect_filled(r, CornerRadius::same(6), col.gamma_multiply(if sel { 0.55 } else { 0.32 }));
            clip_painter.rect_stroke(r, CornerRadius::same(6), Stroke::new(if sel { 2.0 } else { 1.0 }, if sel { Color32::WHITE } else { col.gamma_multiply(0.8) }), egui::StrokeKind::Inside);
            // waveform
            if let Some(m) = self.composer.cache.get(&c.media) {
                let mid = r.center().y + 6.0;
                let half = (r.height() - 22.0) / 2.0;
                let xs = r.left().max(lanes_x) as i32;
                let xe = r.right().min(lanes_x + lanes_w) as i32;
                let mut x = xs;
                while x < xe {
                    let ta = t_of(x as f32) - c.start;
                    let tb = t_of(x as f32 + 2.0) - c.start;
                    let pk = m.peak(c.offset + ta, c.offset + tb) * c.envelope(((ta + tb) / 2.0).max(0.0));
                    let h = (pk.min(1.0).sqrt() * half).max(0.5);
                    clip_painter.line_segment([Pos2::new(x as f32, mid - h), Pos2::new(x as f32, mid + h)], Stroke::new(1.5, Color32::from_white_alpha(150)));
                    x += 2;
                }
            }
            // fades
            if c.fade_in > 0.0 {
                let fx = x_of(c.start + c.fade_in);
                clip_painter.add(egui::Shape::convex_polygon(vec![r.left_top(), Pos2::new(fx, r.top()), r.left_bottom()], Color32::from_black_alpha(70), Stroke::NONE));
            }
            if c.fade_out > 0.0 {
                let fx = x_of(c.end() - c.fade_out);
                clip_painter.add(egui::Shape::convex_polygon(vec![Pos2::new(fx, r.top()), r.right_top(), r.right_bottom()], Color32::from_black_alpha(70), Stroke::NONE));
            }
            clip_painter.text(r.left_top() + Vec2::new(6.0, 3.0), egui::Align2::LEFT_TOP, &c.name, egui::FontId::proportional(11.5), Color32::WHITE);

            // interaction: body, then edges on top
            let body = ui.interact(r, egui::Id::NULL.with(("clip", c.id)), Sense::click_and_drag());
            let le = ui.interact(Rect::from_min_max(r.left_top(), Pos2::new(r.left() + EDGE, r.bottom())), egui::Id::NULL.with(("clipL", c.id)), Sense::drag());
            let re = ui.interact(Rect::from_min_max(Pos2::new(r.right() - EDGE, r.top()), r.right_bottom()), egui::Id::NULL.with(("clipR", c.id)), Sense::drag());
            for (resp, kind) in [(&body, DragKind::Move), (&le, DragKind::TrimLeft), (&re, DragKind::TrimRight)] {
                if kind != DragKind::Move {
                    resp.clone().on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
                } else if resp.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
                }
                if resp.drag_started() {
                    let p = resp.interact_pointer_pos().unwrap_or(r.center());
                    drag_start = Some(Drag { kind, clip: c.id, grab: t_of(p.x) - c.start, orig: c.clone() });
                }
                if resp.dragged() {
                    if let (Some(d), Some(p)) = (self.composer.drag.clone(), resp.interact_pointer_pos()) {
                        if d.clip == c.id {
                            drag_update = Some((d, p));
                        }
                    }
                }
                if resp.drag_stopped() {
                    drag_end = true;
                }
            }
            if body.clicked() || body.drag_started() {
                select = Some(c.id);
            }
            if body.double_clicked() {
                if let Some(p) = body.interact_pointer_pos() {
                    self.composer.playhead = t_of(p.x);
                }
            }
        }
        if let Some(id) = select {
            self.composer.selected = Some(id);
        }
        if let Some(d) = drag_start {
            self.comp_record();
            self.composer.drag = Some(d);
        }
        if let Some((d, p)) = drag_update {
            let snap_px = 8.0 / pps;
            let snaps: Vec<f64> = if self.composer.snap {
                let mut v: Vec<f64> = project.clips.iter().filter(|c| c.id != d.clip).flat_map(|c| [c.start, c.end()]).collect();
                v.push(self.composer.playhead);
                v.push(0.0);
                v
            } else {
                Vec::new()
            };
            let snap = |t: f64| -> f64 { snaps.iter().copied().filter(|s| (s - t).abs() < snap_px).min_by(|a, b| (a - t).abs().total_cmp(&(b - t).abs())).unwrap_or(t) };
            let media_len = self.composer.cache.get(&d.orig.media).map(|m| m.seconds()).unwrap_or(d.orig.offset + d.orig.length);
            let pt = t_of(p.x);
            let new_track = lane_of(p.y).map(|i| project.tracks[i].id);
            if let Some(c) = self.composer.open.as_mut().and_then(|pr| pr.clip_mut(d.clip)) {
                let o = &d.orig;
                match d.kind {
                    DragKind::Move => {
                        let mut s = (pt - d.grab).max(0.0);
                        let s_snap = snap(s);
                        let e_snap = snap(s + o.length) - o.length;
                        s = if (s_snap - s).abs() <= (e_snap - s).abs() { s_snap } else { e_snap };
                        c.start = s.max(0.0);
                        if let Some(t) = new_track {
                            c.track = t;
                        }
                    }
                    DragKind::TrimLeft => {
                        let end = o.end();
                        let earliest = (o.start - o.offset).max(0.0);
                        let s = snap(pt).clamp(earliest, end - 0.05);
                        c.start = s;
                        c.offset = o.offset + (s - o.start);
                        c.length = end - s;
                        c.fade_in = c.fade_in.min(c.length);
                    }
                    DragKind::TrimRight => {
                        let max_end = o.start + (media_len - o.offset);
                        let e = snap(pt).clamp(o.start + 0.05, max_end);
                        c.length = e - o.start;
                        c.fade_out = c.fade_out.min(c.length);
                    }
                }
            }
            self.composer.dirty = Some(Instant::now());
        }
        if drag_end && self.composer.drag.is_some() {
            self.composer.drag = None;
            self.comp_touch();
        }

        // playhead
        let px = x_of(self.composer.playhead);
        if px >= lanes_x && px <= lanes_x + lanes_w {
            painter.line_segment([Pos2::new(px, area.top()), Pos2::new(px, area.bottom() - scroll_h)], Stroke::new(1.5, theme::ERR));
            painter.add(egui::Shape::convex_polygon(vec![Pos2::new(px - 6.0, area.top()), Pos2::new(px + 6.0, area.top()), Pos2::new(px, area.top() + 9.0)], theme::ERR, Stroke::NONE));
        }
        // keep the playhead in view while playing
        if self.composer_playing() && !self.composer.scrub {
            let visible = lanes_w as f64 / pps;
            if self.composer.playhead > view + visible * 0.9 || self.composer.playhead < view {
                self.composer.view = (self.composer.playhead - visible * 0.1).max(0.0);
            }
        }

        // horizontal scrollbar
        let total = (duration + 10.0).max(lanes_w as f64 / pps + self.composer.view);
        let bar = Rect::from_min_size(Pos2::new(lanes_x, area.bottom() - scroll_h + 2.0), Vec2::new(lanes_w, scroll_h - 4.0));
        painter.rect_filled(bar, CornerRadius::same(4), Color32::from_white_alpha(6));
        let frac_w = ((lanes_w as f64 / pps) / total).clamp(0.05, 1.0) as f32;
        let frac_x = (self.composer.view / total).clamp(0.0, 1.0) as f32;
        let thumb = Rect::from_min_size(Pos2::new(bar.left() + bar.width() * frac_x, bar.top()), Vec2::new(bar.width() * frac_w, bar.height()));
        let tr = ui.interact(bar, egui::Id::NULL.with("comp_scroll"), Sense::click_and_drag());
        painter.rect_filled(thumb, CornerRadius::same(4), if tr.hovered() || tr.dragged() { theme::MUTED } else { theme::FAINT });
        if let Some(p) = tr.interact_pointer_pos().filter(|_| tr.dragged() || tr.clicked()) {
            let f = ((p.x - bar.left()) / bar.width() - frac_w / 2.0).clamp(0.0, 1.0) as f64;
            self.composer.view = f * total;
        }
    }

    // ------------------------------------------------------------ inspector

    pub(super) fn composer_details(&mut self, ui: &mut egui::Ui) {
        Self::panel_header(ui, "⚙", "Inspector");
        ui.add_space(14.0);
        if self.composer.open.is_none() {
            ui.label(theme::muted("Open or make a project."));
            return;
        }
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            let sel = self.composer.selected.and_then(|id| self.composer.open.as_ref()?.clip(id).cloned());
            match sel {
                Some(c) => self.comp_clip_inspector(ui, c),
                None => self.comp_project_inspector(ui),
            }
        });
    }

    fn comp_clip_inspector(&mut self, ui: &mut egui::Ui, c: Clip) {
        let media_len = self.composer.cache.get(&c.media).map(|m| m.seconds()).unwrap_or(c.offset + c.length);
        let mut e = c.clone();
        let mut record = false;
        theme::section(ui, "CLIP");
        let r = ui.add(egui::TextEdit::singleline(&mut e.name).font(theme::semibold(15.0)).desired_width(f32::INFINITY));
        record |= r.gained_focus();
        let tracks: Vec<(u64, String)> = self.composer.open.as_ref().map(|p| p.tracks.iter().map(|t| (t.id, t.name.clone())).collect()).unwrap_or_default();
        let tname = tracks.iter().find(|t| t.0 == e.track).map(|t| t.1.clone()).unwrap_or_default();
        egui::ComboBox::from_id_salt("clip_track").selected_text(format!("Track: {tname}")).width(ui.available_width() - 8.0).show_ui(ui, |ui| {
            for (id, n) in &tracks {
                if ui.selectable_value(&mut e.track, *id, n).changed() {
                    record = true;
                }
            }
        });
        theme::section(ui, "TIMING");
        egui::Grid::new("clip_timing").num_columns(2).spacing([10.0, 8.0]).show(ui, |ui| {
            let num = |ui: &mut egui::Ui, label: &str, v: &mut f64, lo: f64, hi: f64| {
                ui.label(theme::muted(label));
                let r = ui.add(egui::DragValue::new(v).range(lo..=hi).speed(0.01).fixed_decimals(2).suffix(" s"));
                ui.end_row();
                r.drag_started() || (r.changed() && !r.dragged())
            };
            record |= num(ui, "Starts at", &mut e.start, 0.0, 36_000.0);
            let max_len = (media_len - e.offset).max(0.05);
            record |= num(ui, "Length", &mut e.length, 0.05, max_len);
            let max_off = (media_len - 0.05).max(0.0);
            let before = e.offset;
            record |= num(ui, "Trim start", &mut e.offset, 0.0, max_off);
            if e.offset != before {
                e.length = (e.length - (e.offset - before)).clamp(0.05, (media_len - e.offset).max(0.05));
            }
        });
        theme::section(ui, "SOUND");
        ui.spacing_mut().item_spacing.y = 6.0;
        let mut g = e.gain;
        let r = theme::pill_slider(ui, "Volume", &mut g, 0.0..=2.0, 1.0, 0.05, |v| format!("{:.0}%", v * 100.0));
        record |= r.drag_started() || r.double_clicked();
        e.gain = g;
        let max_fade = (e.length / 2.0).min(10.0) as f32;
        let mut fi = e.fade_in as f32;
        let r = theme::pill_slider(ui, "Fade in", &mut fi, 0.0..=max_fade.max(0.1), 0.0, 0.05, |v| format!("{v:.2} s"));
        record |= r.drag_started() || r.double_clicked();
        e.fade_in = fi.min(max_fade) as f64;
        let mut fo = e.fade_out as f32;
        let r = theme::pill_slider(ui, "Fade out", &mut fo, 0.0..=max_fade.max(0.1), 0.0, 0.05, |v| format!("{v:.2} s"));
        record |= r.drag_started() || r.double_clicked();
        e.fade_out = fo.min(max_fade) as f64;
        ui.add_space(12.0);
        let full = |ui: &mut egui::Ui, t: &str| ui.add(egui::Button::new(t).min_size(Vec2::new(ui.available_width(), 32.0)));
        if full(ui, "▶  Play from this clip").clicked() {
            self.composer.playhead = e.start;
            self.comp_play();
        }
        if full(ui, "✂  Split at playhead  (S)").clicked() {
            self.comp_split();
            return;
        }
        if full(ui, "⧉  Duplicate  (Ctrl+D)").clicked() {
            self.comp_duplicate();
            return;
        }
        if full(ui, "🗑  Delete  (Delete)").clicked() {
            self.comp_delete();
            return;
        }
        ui.add_space(8.0);
        ui.label(theme::faint("Drag a clip to move it (also to another track). Drag its edges to trim. Double-click to put the playhead there."));
        if e != c {
            if record {
                self.comp_record();
            }
            if let Some(x) = self.composer.open.as_mut().and_then(|p| p.clip_mut(c.id)) {
                *x = e;
            }
            self.composer.dirty = Some(Instant::now());
            if self.composer_playing() && !ui.input(|i| i.pointer.any_down()) {
                self.composer.restart = true;
            }
        }
    }

    fn comp_project_inspector(&mut self, ui: &mut egui::Ui) {
        let Some(p) = self.composer.open.clone() else { return };
        theme::section(ui, "PROJECT");
        let mut name = p.name.clone();
        if ui.add(egui::TextEdit::singleline(&mut name).font(theme::semibold(15.0)).desired_width(f32::INFINITY)).changed() {
            if let Some(x) = &mut self.composer.open {
                x.name = name;
            }
            self.composer.dirty = Some(Instant::now());
        }
        ui.label(theme::faint(format!("{} tracks · {} clips · {}", p.tracks.len(), p.clips.len(), fmt_t(p.duration()))));
        theme::section(ui, "MASTER");
        let mut m = p.master;
        let r = theme::pill_slider(ui, "Volume", &mut m, 0.0..=2.0, 1.0, 0.05, |v| format!("{:.0}%", v * 100.0));
        if r.drag_started() {
            self.comp_record();
        }
        if r.changed() {
            if let Some(x) = &mut self.composer.open {
                x.master = m;
            }
            self.composer.dirty = Some(Instant::now());
            if !ui.input(|i| i.pointer.any_down()) && self.composer_playing() {
                self.composer.restart = true;
            }
        }
        ui.label(theme::faint("Peaks are limited softly on export, so loud parts won't clip."));
        ui.add_space(14.0);
        ui.label(theme::muted("Select a clip on the timeline to edit it."));
        ui.add_space(4.0);
        ui.label(theme::faint("Shortcuts: Space play/pause · S split · Delete · Ctrl+Z undo · Ctrl+Y redo · Ctrl+D duplicate · Ctrl+wheel zoom"));
        ui.add_space(16.0);
        if self.composer.confirm_delete {
            ui.horizontal(|ui| {
                let b = egui::Button::new(RichText::new("Delete project").color(Color32::WHITE)).fill(Color32::from_rgb(0xa8, 0x2f, 0x3c));
                if ui.add(b).clicked() {
                    self.comp_pause();
                    let _ = p.delete();
                    self.composer.list.retain(|x| x.id != p.id);
                    self.composer.open = None;
                    self.composer.confirm_delete = false;
                }
                if ui.button("Keep").clicked() {
                    self.composer.confirm_delete = false;
                }
            });
        } else if Self::ghost_button(ui, "🗑  Delete this project").clicked() {
            self.composer.confirm_delete = true;
        }
    }
}

