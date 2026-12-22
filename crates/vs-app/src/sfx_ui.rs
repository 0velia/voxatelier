//! The Sound Effects section: describe a sound, generate it with
//! MOSS-SoundEffect v2, keep a library, send sounds to the composer.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::time::Instant;

use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke, Vec2};
use vs_sfx::SfxRequest;

use super::{models_ui::Kind, VsApp};
use crate::player::Clip;
use crate::sfx::{self, SfxEvent, SfxItem, SfxJob};
use crate::theme::{self, Waveform};

#[derive(Clone, PartialEq)]
pub enum SfxModel {
    NotFound,
    NotLoaded,
    Loading(Instant),
    Ready(String),
    Failed(String),
}

pub const QUALITY: &[(&str, usize, &str)] = if cfg!(target_os = "macos") { QUALITY_MAC } else { QUALITY_PC };
/// Steps chosen at the start.
const DEFAULT_STEPS: usize = if cfg!(target_os = "macos") { 100 } else { 50 };

const QUALITY_PC: &[(&str, usize, &str)] = &[
    ("Draft", 25, "Fastest, rougher sound"),
    ("Standard", 50, "Good balance"),
    ("Best", 100, "The model's default, slowest"),
];
const QUALITY_MAC: &[(&str, usize, &str)] = &[
    ("Best", 100, "The model's own setting"),
    ("Balanced", 50, "Half the time"),
    ("Fast", 25, "A quarter of the time, can sound rougher"),
];

/// How long an effect of any length takes, measured on an M4 Mac mini.
fn quality_time(steps: usize) -> Option<&'static str> {
    match steps {
        _ if !cfg!(target_os = "macos") => None,
        100 => Some("6 min"),
        50 => Some("3 min"),
        25 => Some("1½ min"),
        _ => None,
    }
}

pub struct SfxState {
    pub worker: crate::sfx::SfxWorker,
    pub model: SfxModel,
    pub items: Vec<SfxItem>,
    pub selected: Option<String>,
    pub prompt: String,
    pub seconds: f32,
    pub quality: usize,
    pub guidance: f32,
    pub variations: usize,
    pub fixed_seed: bool,
    pub seed: u64,
    pub search: String,
    /// Generation in progress: (progress, started, remaining after this one, total)
    pub busy: Option<(f32, Instant, usize, usize)>,
    pub pending: Option<SfxRequest>,
    pub recent: Vec<String>,
    pub waves: HashMap<String, (std::sync::Arc<Vec<f32>>, u32, Waveform)>,
    pub confirm_delete: Option<String>,
}

impl SfxState {
    pub fn new(ctx: egui::Context) -> Self {
        Self {
            worker: crate::sfx::SfxWorker::start(ctx),
            model: SfxModel::NotLoaded,
            items: sfx::load_library(),
            selected: None,
            prompt: String::new(),
            seconds: 5.0,
            quality: QUALITY.iter().position(|q| q.1 == DEFAULT_STEPS).unwrap_or(0),
            guidance: 4.0,
            variations: 1,
            fixed_seed: false,
            seed: 1,
            search: String::new(),
            busy: None,
            pending: None,
            recent: Vec::new(),
            waves: HashMap::new(),
            confirm_delete: None,
        }
    }
}

impl VsApp {
    pub(super) fn sfx_load_model(&mut self) {
        let dir = self.model_to_load(Kind::Sfx);
        match dir {
            Some(d) => {
                // keep graphics memory free: only one of the big side models at a time
                if !matches!(self.music.model, super::music_ui::MusicModel::NotLoaded | super::music_ui::MusicModel::NotFound) && self.music.busy.is_none() {
                    self.music.worker.send(crate::music::MusicJob::Unload);
                    self.music.model = super::music_ui::MusicModel::NotLoaded;
                }
                self.park_speech_model();
                self.settings.sfx_model_dir = Some(d.clone());
                self.settings.save();
                self.sfx.model = SfxModel::Loading(Instant::now());
                self.sfx.worker.send(SfxJob::Load { dir: d, gpu: vs_device::GPU_BUILD && !self.settings.force_cpu });
            }
            None => self.sfx.model = SfxModel::NotFound,
        }
    }

    /// Called every frame.
    pub(super) fn sfx_tick(&mut self) {
        while let Ok(ev) = self.sfx.worker.events.try_recv() {
            match ev {
                SfxEvent::Loaded { device, took } => {
                    self.sfx.model = SfxModel::Ready(device.clone());
                    self.set_status(format!("Sound effect model ready on {device} ({took:.0} s)."), false);
                    if let Some(r) = self.sfx.pending.take() {
                        self.sfx_start(r);
                    }
                }
                SfxEvent::LoadFailed(e) => {
                    self.sfx.model = SfxModel::Failed(e.clone());
                    self.sfx.pending = None;
                    self.sfx.busy = None;
                    self.say_load_failed(Kind::Sfx, &e);
                }
                SfxEvent::Progress(p) => {
                    if let Some(b) = &mut self.sfx.busy {
                        b.0 = p;
                    }
                }
                SfxEvent::Generated { request, samples, rate, took } => {
                    match sfx::add_to_library(&mut self.sfx.items, &request, &samples, rate) {
                        Ok(item) => {
                            let id = item.id.clone();
                            let wf = Waveform::new(&samples, rate);
                            let samples = std::sync::Arc::new(samples);
                            let _ = self.player.play(Clip::Sfx(id.clone()), &samples, rate);
                            self.sfx.waves.insert(id.clone(), (samples, rate, wf));
                            self.sfx.recent.insert(0, id.clone());
                            self.sfx.recent.truncate(8);
                            self.sfx.selected = Some(id);
                            let _ = took;
                        }
                        Err(e) => self.set_status(format!("Could not save the sound: {e}"), true),
                    }
                    // more variations?
                    match self.sfx.busy.take() {
                        Some((_, _, left, total)) if left > 0 => {
                            let mut r = request.clone();
                            r.seed = r.seed.wrapping_add(1);
                            self.sfx.busy = Some((0.0, Instant::now(), left - 1, total));
                            self.sfx.worker.send(SfxJob::Generate { request: r });
                        }
                        _ => {}
                    }
                }
                SfxEvent::Failed(e) => {
                    self.sfx.busy = None;
                    self.set_status(e, true);
                }
                SfxEvent::Cancelled => {
                    self.sfx.busy = None;
                    self.set_status("Stopped.", false);
                }
            }
        }
    }

    fn sfx_request(&self) -> SfxRequest {
        let s = &self.sfx;
        let mut r = SfxRequest::new(s.prompt.trim(), s.seconds);
        r.steps = QUALITY[s.quality.min(QUALITY.len() - 1)].1;
        r.cfg_scale = s.guidance;
        r.seed = if s.fixed_seed {
            s.seed
        } else {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
        };
        r
    }

    fn sfx_start(&mut self, r: SfxRequest) {
        let n = self.sfx.variations.max(1);
        self.sfx.busy = Some((0.0, Instant::now(), n - 1, n));
        self.sfx.worker.send(SfxJob::Generate { request: r });
    }

    fn sfx_generate(&mut self) {
        if self.sfx.prompt.trim().is_empty() {
            self.set_status("Describe the sound first.", true);
            return;
        }
        let r = self.sfx_request();
        match &self.sfx.model {
            SfxModel::Ready(_) => self.sfx_start(r),
            SfxModel::Loading(_) => {
                self.sfx.pending = Some(r);
                let n = self.sfx.variations.max(1);
                self.sfx.busy = Some((0.0, Instant::now(), n - 1, n));
            }
            _ => {
                self.sfx.pending = Some(r);
                let n = self.sfx.variations.max(1);
                self.sfx.busy = Some((0.0, Instant::now(), n - 1, n));
                self.sfx_load_model();
                if self.sfx.model == SfxModel::NotFound {
                    self.sfx.busy = None;
                    self.sfx.pending = None;
                    self.say_model_missing(Kind::Sfx);
                }
            }
        }
    }

    /// Samples of a library sound, loaded on first use.
    pub(super) fn sfx_audio(&mut self, item: &SfxItem) -> Option<(std::sync::Arc<Vec<f32>>, u32, Waveform)> {
        if !self.sfx.waves.contains_key(&item.id) {
            let w = vs_audio::read_wav(item.path()).ok()?;
            let wf = Waveform::new(&w.samples, w.sample_rate);
            self.sfx.waves.insert(item.id.clone(), (std::sync::Arc::new(w.samples), w.sample_rate, wf));
        }
        self.sfx.waves.get(&item.id).cloned()
    }

    fn sfx_chip(&self, ui: &mut egui::Ui) {
        let (col, txt) = match &self.sfx.model {
            SfxModel::NotFound => (theme::WARN, "Model not found".to_string()),
            SfxModel::NotLoaded => (theme::MUTED, "Loads on first use".to_string()),
            SfxModel::Loading(t) => (theme::MUTED, format!("Loading model… {:.0} s", t.elapsed().as_secs_f32())),
            SfxModel::Ready(d) => (theme::OK, format!("MOSS-SoundEffect · {d}")),
            SfxModel::Failed(_) => (theme::ERR, "Model failed to load".to_string()),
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

    pub(super) fn sfx_add_to_composer(&mut self, item: &SfxItem) {
        if let Some((samples, rate, _)) = self.sfx_audio(item) {
            self.composer_add_audio(&item.name, samples.to_vec(), rate, crate::composer::TrackKind::Effects);
        }
    }

    fn sfx_save_wav(&mut self, item: &SfxItem) {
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

    pub(super) fn sfx_list(&mut self, ui: &mut egui::Ui) {
        Self::panel_header(ui, "🔊", "Sound effects");
        ui.add_space(12.0);
        ui.add(egui::TextEdit::singleline(&mut self.sfx.search).hint_text("🔍 Search your sounds").desired_width(f32::INFINITY));
        ui.add_space(8.0);
        ui.label(theme::faint(format!("LIBRARY · {}", self.sfx.items.len())));
        ui.add_space(2.0);
        let f = self.sfx.search.to_lowercase();
        let items: Vec<SfxItem> = self
            .sfx
            .items
            .iter()
            .filter(|i| f.is_empty() || i.name.to_lowercase().contains(&f) || i.prompt.to_lowercase().contains(&f))
            .cloned()
            .collect();
        if items.is_empty() {
            ui.label(theme::faint(if self.sfx.items.is_empty() { "Sounds you make are kept here." } else { "Nothing matches." }));
        }
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for it in &items {
                let sel = self.sfx.selected.as_deref() == Some(&it.id);
                let playing = self.player.position(&Clip::Sfx(it.id.clone())).is_some();
                if theme::list_row(ui, sel, |ui| {
                    ui.label(RichText::new(if playing { "▶" } else { "♪" }).size(16.0).color(if playing { theme::ACCENT_HOVER } else { theme::MUTED }));
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.add(egui::Label::new(RichText::new(&it.name).color(theme::TEXT)).truncate());
                        ui.label(theme::faint(format!("{:.1} s", it.seconds)));
                    });
                })
                .clicked()
                {
                    self.sfx.selected = Some(it.id.clone());
                    self.sfx.confirm_delete = None;
                }
            }
        });
    }

    pub(super) fn sfx_center(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            Self::panel_header(ui, "▤", "Make a sound");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| self.sfx_chip(ui));
        });
        ui.add_space(14.0);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.set_max_width(ui.available_width().min(820.0));
            theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(theme::title("Describe the sound"));
                ui.label(theme::faint("In English: what it is, where, how near, how loud. Details help."));
                ui.add_space(6.0);
                let pid = egui::Id::NULL.with("sfx_prompt");
                let r = ui.add(
                    egui::TextEdit::multiline(&mut self.sfx.prompt)
                        .id(pid)
                        .desired_rows(3)
                        .desired_width(f32::INFINITY)
                        .font(egui::FontId::proportional(16.0))
                        .margin(Margin::symmetric(10, 8))
                        .hint_text("e.g. Heavy rain falling on a tin roof, with distant thunder."),
                );
                crate::textbox::context_menu(&r, pid, &mut self.sfx.prompt, true);
                crate::textbox::bar(ui, pid, &mut self.sfx.prompt, true);
                ui.add_space(6.0);
                ui.label(theme::faint("IDEAS"));
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
                    for ex in sfx::EXAMPLES {
                        let short = sfx::name_from_prompt(ex);
                        let b = egui::Button::new(RichText::new(short).size(12.5).color(theme::MUTED))
                            .fill(theme::RAISED)
                            .corner_radius(CornerRadius::same(14));
                        if ui.add(b).on_hover_text(*ex).clicked() {
                            self.sfx.prompt = ex.to_string();
                        }
                    }
                });
                ui.add_space(12.0);
                theme::pill_slider(ui, "Length", &mut self.sfx.seconds, 0.5..=30.0, 5.0, 0.5, |v| format!("{v:.1} s"));
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(theme::muted("Quality"));
                    for (i, (label, steps, hint)) in QUALITY.iter().enumerate() {
                        let sel = self.sfx.quality == i;
                        let label = match quality_time(*steps) {
                            Some(t) => format!("{label} · {t}"),
                            None => label.to_string(),
                        };
                        let b = egui::Button::new(RichText::new(label).color(if sel { Color32::WHITE } else { theme::MUTED }))
                            .fill(if sel { theme::ACCENT } else { theme::RAISED })
                            .corner_radius(CornerRadius::same(8));
                        if ui.add(b).on_hover_text(format!("{hint} · {steps} steps")).clicked() {
                            self.sfx.quality = i;
                        }
                    }
                    ui.add_space(12.0);
                    ui.label(theme::muted("Versions"));
                    ui.add(egui::DragValue::new(&mut self.sfx.variations).range(1..=4)).on_hover_text("Make several takes of the same idea to pick from");
                });
                egui::CollapsingHeader::new(RichText::new("More options").color(theme::MUTED)).id_salt("sfx_more").show(ui, |ui| {
                    theme::pill_slider(ui, "Prompt strength", &mut self.sfx.guidance, 1.0..=8.0, 4.0, 0.5, |v| format!("{v:.1}"))
                        .on_hover_text("How closely to follow the description (guidance). 4 is the model's default.");
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.sfx.fixed_seed, "Repeatable");
                        ui.add_enabled(self.sfx.fixed_seed, egui::DragValue::new(&mut self.sfx.seed).prefix("seed "));
                    });
                });
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    match self.sfx.busy {
                        Some((p, started, left, total)) => {
                            let b = egui::Button::new(RichText::new("■  Stop").font(theme::semibold(15.0))).min_size(Vec2::new(110.0, 44.0)).corner_radius(CornerRadius::same(10));
                            if ui.add(b).clicked() {
                                self.sfx.worker.cancel.store(true, Ordering::SeqCst);
                                self.sfx.pending = None;
                                if matches!(self.sfx.model, SfxModel::Loading(_)) {
                                    self.sfx.busy = None;
                                }
                            }
                            ui.vertical(|ui| {
                                let which = total - left;
                                let label = if matches!(self.sfx.model, SfxModel::Loading(_)) {
                                    "Loading the model (first time only)…".to_string()
                                } else if total > 1 {
                                    format!("Making version {which} of {total} · {:.0}%", p * 100.0)
                                } else {
                                    let el = started.elapsed().as_secs_f32();
                                    let eta = if p > 0.05 { format!(" · about {:.0} s left", el / p - el) } else { String::new() };
                                    format!("Making the sound… {:.0}%{eta}", p * 100.0)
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
                            let can = !self.sfx.prompt.trim().is_empty();
                            if theme::primary_button(ui, "Generate sound", None, can).clicked() {
                                self.sfx_generate();
                            }
                        }
                    }
                });
            });
            ui.add_space(10.0);
            self.status_toast(ui);
            ui.add_space(10.0);

            // latest takes
            let recent: Vec<SfxItem> = self.sfx.recent.iter().filter_map(|id| self.sfx.items.iter().find(|i| &i.id == id).cloned()).collect();
            if !recent.is_empty() {
                ui.label(theme::title("Just made"));
                ui.add_space(6.0);
                for it in &recent {
                    self.sfx_card(ui, it);
                    ui.add_space(8.0);
                }
            }
        });
    }

    fn sfx_card(&mut self, ui: &mut egui::Ui, it: &SfxItem) {
        let sel = self.sfx.selected.as_deref() == Some(&it.id);
        egui::Frame::new()
            .fill(theme::CARD)
            .stroke(Stroke::new(1.0, if sel { theme::ACCENT } else { theme::BORDER }))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&it.name).font(theme::semibold(14.5)).color(theme::TEXT));
                    ui.label(theme::faint(format!("· seed {}", it.seed)));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 12.0;
                        if Self::ghost_button(ui, "⬇ WAV").clicked() {
                            self.sfx_save_wav(it);
                        }
                        if Self::ghost_button(ui, "➕ Composer").on_hover_text("Put it on the Effects track at the composer's playhead").clicked() {
                            self.sfx_add_to_composer(it);
                        }
                    });
                });
                self.sfx_player(ui, it);
            });
    }

    fn sfx_player(&mut self, ui: &mut egui::Ui, it: &SfxItem) {
        let clip = Clip::Sfx(it.id.clone());
        let pos = self.player.position(&clip);
        match self.sfx_audio(it) {
            Some((samples, rate, wf)) => {
                if theme::waveform_player(ui, &wf, pos) {
                    self.sfx.selected = Some(it.id.clone());
                    if let Err(e) = self.player.toggle(clip, &samples, rate) {
                        self.set_status(e, true);
                    }
                }
            }
            None => {
                ui.label(RichText::new("The sound file is missing.").color(theme::ERR));
            }
        }
    }

    pub(super) fn sfx_details(&mut self, ui: &mut egui::Ui) {
        Self::panel_header(ui, "♫", "Sound");
        ui.add_space(14.0);
        let Some(it) = self.sfx.selected.clone().and_then(|id| self.sfx.items.iter().find(|i| i.id == id).cloned()) else {
            ui.label(theme::muted("Pick a sound from your library, or make a new one."));
            ui.add_space(10.0);
            ui.label(theme::faint("Tip: make two or three versions of an idea and keep the best one."));
            return;
        };
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            let mut name = it.name.clone();
            if ui.add(egui::TextEdit::singleline(&mut name).font(theme::semibold(16.0)).desired_width(f32::INFINITY)).changed() {
                if let Some(x) = self.sfx.items.iter_mut().find(|x| x.id == it.id) {
                    x.name = name;
                }
                let _ = sfx::save_library(&self.sfx.items);
            }
            ui.add_space(8.0);
            self.sfx_player(ui, &it);
            ui.add_space(10.0);
            ui.label(theme::faint("DESCRIPTION"));
            ui.add(egui::Label::new(RichText::new(&it.prompt).color(theme::TEXT)).wrap().selectable(true));
            ui.add_space(8.0);
            ui.label(theme::faint(format!("{:.1} s · {} steps · strength {:.1} · seed {}", it.seconds, it.steps, it.cfg, it.seed)));
            ui.add_space(14.0);
            let full = |ui: &mut egui::Ui, t: &str| ui.add(egui::Button::new(t).min_size(Vec2::new(ui.available_width(), 34.0)));
            if full(ui, "➕  Add to composer").clicked() {
                self.sfx_add_to_composer(&it);
            }
            if full(ui, "↺  Use these settings").on_hover_text("Copy the description and settings to make a new version").clicked() {
                self.sfx.prompt = it.prompt.clone();
                self.sfx.seconds = it.seconds;
                self.sfx.guidance = it.cfg;
                if let Some(q) = QUALITY.iter().position(|q| q.1 == it.steps) {
                    self.sfx.quality = q;
                }
            }
            if full(ui, "⬇  Save as WAV…").clicked() {
                self.sfx_save_wav(&it);
            }
            ui.add_space(10.0);
            if self.sfx.confirm_delete.as_deref() == Some(it.id.as_str()) {
                ui.horizontal(|ui| {
                    let b = egui::Button::new(RichText::new("Delete for good").color(Color32::WHITE)).fill(Color32::from_rgb(0xa8, 0x2f, 0x3c));
                    if ui.add(b).clicked() {
                        self.player.stop();
                        sfx::delete_item(&mut self.sfx.items, &it.id);
                        self.sfx.waves.remove(&it.id);
                        self.sfx.recent.retain(|x| x != &it.id);
                        self.sfx.selected = None;
                        self.sfx.confirm_delete = None;
                    }
                    if ui.button("Keep").clicked() {
                        self.sfx.confirm_delete = None;
                    }
                });
            } else if Self::ghost_button(ui, "🗑  Delete sound").clicked() {
                self.sfx.confirm_delete = Some(it.id.clone());
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_quality_is_offered() {
        assert!(QUALITY.iter().any(|q| q.1 == DEFAULT_STEPS));
        // the PC keeps its own order and its second choice as the default
        assert_eq!(QUALITY_PC[1], ("Standard", 50, "Good balance"));
        assert_eq!(QUALITY_PC.iter().map(|q| q.1).collect::<Vec<_>>(), [25, 50, 100]);
    }
}
