//! The Music section: describe a style, add lyrics (or keep it instrumental),
//! generate with ACE-Step 1.5, keep a library, send songs to the composer.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::time::Instant;

use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke, Vec2};
use vs_music::MusicRequest;

use super::{models_ui::Kind, VsApp};
use crate::music::{self, MusicEvent, MusicItem, MusicJob};
use crate::player::Clip;
use crate::theme::{self, Waveform};

#[derive(Clone, PartialEq)]
pub enum MusicModel {
    NotFound,
    NotLoaded,
    Loading(Instant),
    Ready(String),
    Failed(String),
}

pub struct MusicState {
    pub worker: music::MusicWorker,
    pub model: MusicModel,
    pub items: Vec<MusicItem>,
    pub selected: Option<String>,
    pub caption: String,
    pub lyrics: String,
    pub instrumental: bool,
    pub language: usize,
    pub seconds: f32,
    pub bpm: f32,
    pub key: usize,
    pub variations: usize,
    pub fixed_seed: bool,
    pub seed: u64,
    pub search: String,
    pub busy: Option<(f32, Instant, usize, usize)>,
    pub pending: Option<MusicRequest>,
    pub recent: Vec<String>,
    pub waves: HashMap<String, (std::sync::Arc<Vec<f32>>, u32, Waveform)>,
    pub confirm_delete: Option<String>,
    /// Let the planner outline the song first.
    pub planner: bool,
    /// The request as the user set it (before the planner filled anything in).
    pub base: Option<MusicRequest>,
}

impl MusicState {
    pub fn new(ctx: egui::Context) -> Self {
        Self {
            worker: music::MusicWorker::start(ctx),
            model: MusicModel::NotLoaded,
            items: music::load_library(),
            selected: None,
            caption: String::new(),
            lyrics: String::new(),
            instrumental: true,
            language: 0,
            seconds: 60.0,
            bpm: 0.0,
            key: 0,
            variations: 1,
            fixed_seed: false,
            seed: 1,
            search: String::new(),
            busy: None,
            pending: None,
            recent: Vec::new(),
            waves: HashMap::new(),
            confirm_delete: None,
            planner: true,
            base: None,
        }
    }
}

const TAGS: &[&str] = &["[Intro]", "[Verse]", "[Pre-Chorus]", "[Chorus]", "[Bridge]", "[Outro]", "[Instrumental]"];

impl VsApp {
    pub(super) fn music_load_model(&mut self) {
        let dir = self.model_to_load(Kind::Music);
        match dir {
            Some(d) => {
                // keep graphics memory free: only one of the big side models at a time
                if !matches!(self.sfx.model, super::sfx_ui::SfxModel::NotLoaded | super::sfx_ui::SfxModel::NotFound) && self.sfx.busy.is_none() {
                    self.sfx.worker.send(crate::sfx::SfxJob::Unload);
                    self.sfx.model = super::sfx_ui::SfxModel::NotLoaded;
                }
                self.park_speech_model();
                self.settings.music_model_dir = Some(d.clone());
                self.settings.save();
                self.music.model = MusicModel::Loading(Instant::now());
                self.music.worker.send(MusicJob::Load { dir: d, gpu: vs_device::GPU_BUILD && !self.settings.force_cpu });
            }
            None => self.music.model = MusicModel::NotFound,
        }
    }

    pub(super) fn music_tick(&mut self) {
        while let Ok(ev) = self.music.worker.events.try_recv() {
            match ev {
                MusicEvent::Loaded { device, took } => {
                    self.music.model = MusicModel::Ready(device.clone());
                    self.set_status(format!("Music model ready on {device} ({took:.0} s)."), false);
                    if let Some(r) = self.music.pending.take() {
                        self.music_start(r);
                    }
                }
                MusicEvent::LoadFailed(e) => {
                    self.music.model = MusicModel::Failed(e.clone());
                    self.music.pending = None;
                    self.music.busy = None;
                    self.say_load_failed(Kind::Music, &e);
                }
                MusicEvent::Progress(p) => {
                    if let Some(b) = &mut self.music.busy {
                        b.0 = p;
                    }
                }
                MusicEvent::Generated { request, channels, rate, took } => {
                    match music::add_to_library(&mut self.music.items, &request, &channels, rate) {
                        Ok(item) => {
                            let id = item.id.clone();
                            let m = music::mono(&channels);
                            let wf = Waveform::new(&m, rate);
                            let m = std::sync::Arc::new(m);
                            let _ = self.player.play(Clip::Music(id.clone()), &m, rate);
                            self.music.waves.insert(id.clone(), (m, rate, wf));
                            self.music.recent.insert(0, id.clone());
                            self.music.recent.truncate(8);
                            self.music.selected = Some(id);
                            let _ = took;
                        }
                        Err(e) => self.set_status(format!("Could not save the music: {e}"), true),
                    }
                    match self.music.busy.take() {
                        Some((_, _, left, total)) if left > 0 => {
                            // a new version re-plans from the user's own settings
                            let mut r = self.music.base.clone().unwrap_or_else(|| request.clone());
                            r.seed = request.seed.wrapping_add(1);
                            r.codes = None;
                            self.music.busy = Some((0.0, Instant::now(), left - 1, total));
                            self.music.worker.send(MusicJob::Generate { request: r });
                        }
                        _ => {}
                    }
                }
                MusicEvent::Failed(e) => {
                    self.music.busy = None;
                    self.set_status(e, true);
                }
                MusicEvent::Cancelled => {
                    self.music.busy = None;
                    self.set_status("Stopped.", false);
                }
            }
        }
    }

    fn music_request(&self) -> MusicRequest {
        let s = &self.music;
        let mut r = MusicRequest::new(s.caption.trim(), s.seconds);
        if !s.instrumental {
            r.lyrics = s.lyrics.trim().to_string();
            r.language = music::LANGUAGES[s.language.min(music::LANGUAGES.len() - 1)].0.to_string();
        }
        r.bpm = (s.bpm >= 40.0).then_some(s.bpm.round() as u32);
        r.key = (s.key > 0).then(|| music::KEYS[s.key - 1].to_string());
        r.planner = s.planner && self.music_has_planner();
        r.seed = if s.fixed_seed {
            s.seed
        } else {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
        };
        r
    }

    fn music_has_planner(&self) -> bool {
        self.settings
            .music_model_dir
            .clone()
            .or_else(vs_music::find_model_dir)
            .and_then(|d| vs_music::ModelFiles::find(&d))
            .is_some_and(|f| f.lm().is_some())
    }

    fn music_start(&mut self, r: MusicRequest) {
        self.music.base = Some(r.clone());
        let n = self.music.variations.max(1);
        self.music.busy = Some((0.0, Instant::now(), n - 1, n));
        self.music.worker.send(MusicJob::Generate { request: r });
    }

    fn music_generate(&mut self) {
        if self.music.caption.trim().is_empty() {
            self.set_status("Describe the music first.", true);
            return;
        }
        if !self.music.instrumental && self.music.lyrics.trim().is_empty() {
            self.set_status("Write the lyrics, or switch to instrumental.", true);
            return;
        }
        let r = self.music_request();
        let n = self.music.variations.max(1);
        match &self.music.model {
            MusicModel::Ready(_) => self.music_start(r),
            MusicModel::Loading(_) => {
                self.music.pending = Some(r);
                self.music.busy = Some((0.0, Instant::now(), n - 1, n));
            }
            _ => {
                self.music.pending = Some(r);
                self.music.busy = Some((0.0, Instant::now(), n - 1, n));
                self.music_load_model();
                if self.music.model == MusicModel::NotFound {
                    self.music.busy = None;
                    self.music.pending = None;
                    self.say_model_missing(Kind::Music);
                }
            }
        }
    }

    pub(super) fn music_audio(&mut self, item: &MusicItem) -> Option<(std::sync::Arc<Vec<f32>>, u32, Waveform)> {
        if !self.music.waves.contains_key(&item.id) {
            let w = vs_audio::load_audio(item.path()).ok()?;
            let wf = Waveform::new(&w.samples, w.sample_rate);
            self.music.waves.insert(item.id.clone(), (std::sync::Arc::new(w.samples), w.sample_rate, wf));
        }
        self.music.waves.get(&item.id).cloned()
    }

    fn music_chip(&self, ui: &mut egui::Ui) {
        let (col, txt) = match &self.music.model {
            MusicModel::NotFound => (theme::WARN, "Model not found".to_string()),
            MusicModel::NotLoaded => (theme::MUTED, "Loads on first use".to_string()),
            MusicModel::Loading(t) => (theme::MUTED, format!("Loading model… {:.0} s", t.elapsed().as_secs_f32())),
            MusicModel::Ready(d) => (theme::OK, format!("ACE-Step 1.5 · {d}")),
            MusicModel::Failed(_) => (theme::ERR, "Model failed to load".to_string()),
        };
        egui::Frame::new()
            .fill(theme::CARD)
            .corner_radius(CornerRadius::same(20))
            .inner_margin(Margin::symmetric(10, 5))
            .show(ui, |ui| {
                let mut job = egui::text::LayoutJob::default();
                job.append("●  ", 0.0, egui::TextFormat::simple(egui::FontId::proportional(11.0), col));
                job.append(&txt, 0.0, egui::TextFormat::simple(egui::FontId::proportional(13.0), theme::MUTED));
                ui.label(job);
            });
    }

    pub(super) fn music_add_to_composer(&mut self, item: &MusicItem) {
        if let Some((samples, rate, _)) = self.music_audio(item) {
            self.composer_add_audio(&item.name, samples.to_vec(), rate, crate::composer::TrackKind::Music);
        }
    }

    fn music_save_wav(&mut self, item: &MusicItem) {
        let name = format!("{}.wav", crate::audiobook::safe_file_name(&item.name));
        let mut dlg = rfd::FileDialog::new().add_filter("WAV audio", &["wav"]).set_file_name(name);
        if let Some(d) = &self.settings.last_output_dir {
            dlg = dlg.set_directory(d);
        }
        if let Some(path) = dlg.save_file() {
            match std::fs::copy(item.path(), &path) {
                Ok(_) => {
                    self.settings.last_output_dir = path.parent().map(|p| p.to_path_buf());
                    self.settings.save();
                    self.set_status(format!("Saved {}", path.display()), false);
                }
                Err(e) => self.set_status(e.to_string(), true),
            }
        }
    }

    // ------------------------------------------------------------ panels

    pub(super) fn music_list(&mut self, ui: &mut egui::Ui) {
        Self::panel_header(ui, "🎵", "Music");
        ui.add_space(12.0);
        ui.add(egui::TextEdit::singleline(&mut self.music.search).hint_text("🔍 Search your music").desired_width(f32::INFINITY));
        ui.add_space(8.0);
        ui.label(theme::faint(format!("LIBRARY · {}", self.music.items.len())));
        ui.add_space(2.0);
        let f = self.music.search.to_lowercase();
        let items: Vec<MusicItem> = self
            .music
            .items
            .iter()
            .filter(|i| f.is_empty() || i.name.to_lowercase().contains(&f) || i.caption.to_lowercase().contains(&f))
            .cloned()
            .collect();
        if items.is_empty() {
            ui.label(theme::faint(if self.music.items.is_empty() { "Music you make is kept here." } else { "Nothing matches." }));
        }
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for it in &items {
                let sel = self.music.selected.as_deref() == Some(&it.id);
                let playing = self.player.position(&Clip::Music(it.id.clone())).is_some();
                if theme::list_row(ui, sel, |ui| {
                    ui.label(RichText::new(if playing { "▶" } else { "♫" }).size(16.0).color(if playing { theme::ACCENT_HOVER } else { theme::MUTED }));
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.add(egui::Label::new(RichText::new(&it.name).color(theme::TEXT)).truncate());
                        let kind = if it.lyrics.trim().is_empty() { "instrumental" } else { "song" };
                        ui.label(theme::faint(format!("{} · {kind}", fmt_len(it.seconds))));
                    });
                })
                .clicked()
                {
                    self.music.selected = Some(it.id.clone());
                    self.music.confirm_delete = None;
                }
            }
        });
    }

    pub(super) fn music_center(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            Self::panel_header(ui, "▤", "Make music");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| self.music_chip(ui));
        });
        ui.add_space(14.0);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.set_max_width(ui.available_width().min(820.0));
            theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(theme::title("Style"));
                ui.label(theme::faint("Genre, mood, instruments, tempo. English works best."));
                ui.add_space(6.0);
                let pid = egui::Id::NULL.with("music_caption");
                let r = ui.add(
                    egui::TextEdit::multiline(&mut self.music.caption)
                        .id(pid)
                        .desired_rows(2)
                        .desired_width(f32::INFINITY)
                        .font(egui::FontId::proportional(16.0))
                        .margin(Margin::symmetric(10, 8))
                        .hint_text("e.g. gentle acoustic guitar ballad, warm and intimate, light percussion"),
                );
                crate::textbox::context_menu(&r, pid, &mut self.music.caption, true);
                crate::textbox::bar(ui, pid, &mut self.music.caption, true);
                ui.add_space(6.0);
                ui.label(theme::faint("IDEAS"));
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                    for ex in music::EXAMPLES {
                        let short = crate::sfx::name_from_prompt(ex);
                        let b = egui::Button::new(RichText::new(short).size(12.5).color(theme::MUTED)).fill(theme::RAISED).corner_radius(CornerRadius::same(14));
                        if ui.add(b).on_hover_text(*ex).clicked() {
                            self.music.caption = ex.to_string();
                        }
                    }
                });

                ui.add_space(14.0);
                ui.horizontal(|ui| {
                    ui.label(theme::title("Vocals"));
                    ui.add_space(8.0);
                    for (label, inst) in [("Instrumental", true), ("Song with lyrics", false)] {
                        let sel = self.music.instrumental == inst;
                        let b = egui::Button::new(RichText::new(label).color(if sel { Color32::WHITE } else { theme::MUTED }))
                            .fill(if sel { theme::ACCENT } else { theme::RAISED })
                            .corner_radius(CornerRadius::same(8));
                        if ui.add(b).clicked() {
                            self.music.instrumental = inst;
                        }
                    }
                });
                if !self.music.instrumental {
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(theme::muted("Language"));
                        egui::ComboBox::from_id_salt("music_lang")
                            .selected_text(music::LANGUAGES[self.music.language].1)
                            .show_ui(ui, |ui| {
                                for (i, (_, name)) in music::LANGUAGES.iter().enumerate() {
                                    ui.selectable_value(&mut self.music.language, i, *name);
                                }
                            });
                        ui.add_space(10.0);
                        ui.label(theme::muted("Add"));
                        for t in TAGS {
                            if ui.small_button(*t).on_hover_text("Insert a section marker at the cursor").clicked() {
                                crate::textbox::insert_at_cursor(ui.ctx(), egui::Id::NULL.with("music_lyrics"), &mut self.music.lyrics, &format!("\n{t}\n"));
                            }
                        }
                    });
                    let lid = egui::Id::NULL.with("music_lyrics");
                    let r = ui.add(
                        egui::TextEdit::multiline(&mut self.music.lyrics)
                            .id(lid)
                            .desired_rows(8)
                            .desired_width(f32::INFINITY)
                            .margin(Margin::symmetric(10, 8))
                            .hint_text("[Verse]\nFirst line of the song\nSecond line\n\n[Chorus]\n…"),
                    );
                    crate::textbox::context_menu(&r, lid, &mut self.music.lyrics, true);
                    crate::textbox::bar(ui, lid, &mut self.music.lyrics, true);
                }

                ui.add_space(12.0);
                theme::pill_slider(ui, "Length", &mut self.music.seconds, 10.0..=240.0, 60.0, 5.0, fmt_len);
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(theme::muted("Versions"));
                    ui.add(egui::DragValue::new(&mut self.music.variations).range(1..=4)).on_hover_text("Make several takes to pick from");
                    ui.add_space(16.0);
                    let has = self.music_has_planner();
                    ui.add_enabled(has, egui::Checkbox::new(&mut self.music.planner, "Plan the song first"))
                        .on_hover_text(if has {
                            "The planner model outlines melody, rhythm and structure before the music is made. Better songs; takes a little longer."
                        } else {
                            "The planner model (acestep-5Hz-lm) is not in your ACE-Step download."
                        });
                });
                egui::CollapsingHeader::new(RichText::new("More options").color(theme::MUTED)).id_salt("music_more").show(ui, |ui| {
                    theme::pill_slider(ui, "Tempo", &mut self.music.bpm, 0.0..=200.0, 0.0, 1.0, |v| if v < 40.0 { "auto".into() } else { format!("{v:.0} bpm") })
                        .on_hover_text("Leave on auto to let the model choose");
                    ui.horizontal(|ui| {
                        ui.label(theme::muted("Key"));
                        egui::ComboBox::from_id_salt("music_key")
                            .selected_text(if self.music.key == 0 { "Auto" } else { music::KEYS[self.music.key - 1] })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut self.music.key, 0, "Auto");
                                for (i, k) in music::KEYS.iter().enumerate() {
                                    ui.selectable_value(&mut self.music.key, i + 1, *k);
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.music.fixed_seed, "Repeatable");
                        ui.add_enabled(self.music.fixed_seed, egui::DragValue::new(&mut self.music.seed).prefix("seed "));
                    });
                });
                ui.add_space(10.0);
                ui.horizontal(|ui| match self.music.busy {
                    Some((p, started, left, total)) => {
                        let b = egui::Button::new(RichText::new("■  Stop").font(theme::semibold(15.0))).min_size(Vec2::new(110.0, 44.0)).corner_radius(CornerRadius::same(10));
                        if ui.add(b).clicked() {
                            self.music.worker.cancel.store(true, Ordering::SeqCst);
                            self.music.pending = None;
                            if matches!(self.music.model, MusicModel::Loading(_)) {
                                self.music.busy = None;
                            }
                        }
                        ui.vertical(|ui| {
                            let label = if matches!(self.music.model, MusicModel::Loading(_)) {
                                "Loading the model (first time only)…".to_string()
                            } else {
                                let what = if self.music.base.as_ref().is_some_and(|b| b.planner) && p < 0.55 { "Planning the song" } else { "Making the music" };
                                if total > 1 {
                                    format!("{what} · version {} of {total} · {:.0}%", total - left, p * 100.0)
                                } else {
                                    format!("{what}… {:.0}% · {:.0} s", p * 100.0, started.elapsed().as_secs_f32())
                                }
                            };
                            ui.label(RichText::new(label).color(theme::TEXT));
                            let (rect, _) = ui.allocate_exact_size(Vec2::new(260.0, 4.0), egui::Sense::hover());
                            ui.painter().rect_filled(rect, CornerRadius::same(2), theme::RAISED);
                            let mut fr = rect;
                            fr.set_width(rect.width() * p.clamp(0.0, 1.0));
                            ui.painter().rect_filled(fr, CornerRadius::same(2), theme::ACCENT);
                        });
                    }
                    None => {
                        let can = !self.music.caption.trim().is_empty();
                        if theme::primary_button(ui, "Generate music", None, can).clicked() {
                            self.music_generate();
                        }
                    }
                });
            });
            ui.add_space(10.0);
            self.status_toast(ui);
            ui.add_space(10.0);
            let recent: Vec<MusicItem> = self.music.recent.iter().filter_map(|id| self.music.items.iter().find(|i| &i.id == id).cloned()).collect();
            if !recent.is_empty() {
                ui.label(theme::title("Just made"));
                ui.add_space(6.0);
                for it in &recent {
                    self.music_card(ui, it);
                    ui.add_space(8.0);
                }
            }
        });
    }

    fn music_card(&mut self, ui: &mut egui::Ui, it: &MusicItem) {
        let sel = self.music.selected.as_deref() == Some(&it.id);
        egui::Frame::new()
            .fill(theme::CARD)
            .stroke(Stroke::new(1.0, if sel { theme::ACCENT } else { theme::BORDER }))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&it.name).font(theme::semibold(14.5)).color(theme::TEXT));
                    ui.label(theme::faint(format!("· {} · seed {}", fmt_len(it.seconds), it.seed)));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 12.0;
                        if Self::ghost_button(ui, "⬇ WAV").clicked() {
                            self.music_save_wav(it);
                        }
                        if Self::ghost_button(ui, "➕ Composer").on_hover_text("Put it on the Music track at the composer's playhead").clicked() {
                            self.music_add_to_composer(it);
                        }
                    });
                });
                self.music_player(ui, it);
            });
    }

    fn music_player(&mut self, ui: &mut egui::Ui, it: &MusicItem) {
        let clip = Clip::Music(it.id.clone());
        let pos = self.player.position(&clip);
        match self.music_audio(it) {
            Some((samples, rate, wf)) => {
                if theme::waveform_player(ui, &wf, pos) {
                    self.music.selected = Some(it.id.clone());
                    if let Err(e) = self.player.toggle(clip, &samples, rate) {
                        self.set_status(e, true);
                    }
                }
            }
            None => {
                ui.label(RichText::new("The music file is missing.").color(theme::ERR));
            }
        }
    }

    pub(super) fn music_details(&mut self, ui: &mut egui::Ui) {
        Self::panel_header(ui, "♫", "Track");
        ui.add_space(14.0);
        let Some(it) = self.music.selected.clone().and_then(|id| self.music.items.iter().find(|i| i.id == id).cloned()) else {
            ui.label(theme::muted("Pick a track from your library, or make a new one."));
            ui.add_space(10.0);
            ui.label(theme::faint("Tip: make two or three versions and keep the best one."));
            return;
        };
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            let mut name = it.name.clone();
            if ui.add(egui::TextEdit::singleline(&mut name).font(theme::semibold(16.0)).desired_width(f32::INFINITY)).changed() {
                if let Some(x) = self.music.items.iter_mut().find(|x| x.id == it.id) {
                    x.name = name;
                }
                let _ = music::save_library(&self.music.items);
            }
            ui.add_space(8.0);
            self.music_player(ui, &it);
            ui.add_space(10.0);
            ui.label(theme::faint("STYLE"));
            ui.add(egui::Label::new(RichText::new(&it.caption).color(theme::TEXT)).wrap().selectable(true));
            if !it.lyrics.trim().is_empty() {
                ui.add_space(6.0);
                ui.label(theme::faint("LYRICS"));
                ui.add(egui::Label::new(RichText::new(&it.lyrics).color(theme::MUTED).size(12.5)).wrap().selectable(true));
            }
            ui.add_space(8.0);
            let mut info = vec![fmt_len(it.seconds), format!("seed {}", it.seed)];
            if let Some(b) = it.bpm {
                info.push(format!("{b} bpm"));
            }
            if let Some(k) = &it.key {
                info.push(k.clone());
            }
            ui.label(theme::faint(info.join(" · ")));
            ui.add_space(14.0);
            let full = |ui: &mut egui::Ui, t: &str| ui.add(egui::Button::new(t).min_size(Vec2::new(ui.available_width(), 34.0)));
            if full(ui, "➕  Add to composer").clicked() {
                self.music_add_to_composer(&it);
            }
            if full(ui, "↺  Use these settings").on_hover_text("Copy the style, lyrics and settings to make a new version").clicked() {
                self.music.caption = it.caption.clone();
                self.music.instrumental = it.lyrics.trim().is_empty();
                self.music.lyrics = it.lyrics.clone();
                self.music.language = music::LANGUAGES.iter().position(|(c, _)| *c == it.language).unwrap_or(0);
                self.music.seconds = it.seconds.round();
                self.music.bpm = it.bpm.unwrap_or(0) as f32;
                self.music.key = it.key.as_ref().and_then(|k| music::KEYS.iter().position(|x| x == k)).map(|i| i + 1).unwrap_or(0);
            }
            if full(ui, "⬇  Save as WAV…").clicked() {
                self.music_save_wav(&it);
            }
            ui.add_space(10.0);
            if self.music.confirm_delete.as_deref() == Some(it.id.as_str()) {
                ui.horizontal(|ui| {
                    let b = egui::Button::new(RichText::new("Delete for good").color(Color32::WHITE)).fill(Color32::from_rgb(0xa8, 0x2f, 0x3c));
                    if ui.add(b).clicked() {
                        self.player.stop();
                        music::delete_item(&mut self.music.items, &it.id);
                        self.music.waves.remove(&it.id);
                        self.music.recent.retain(|x| x != &it.id);
                        self.music.selected = None;
                        self.music.confirm_delete = None;
                    }
                    if ui.button("Keep").clicked() {
                        self.music.confirm_delete = None;
                    }
                });
            } else if Self::ghost_button(ui, "🗑  Delete track").clicked() {
                self.music.confirm_delete = Some(it.id.clone());
            }
        });
    }
}

pub fn fmt_len(s: f32) -> String {
    let s = s.round() as u32;
    format!("{}:{:02}", s / 60, s % 60)
}
