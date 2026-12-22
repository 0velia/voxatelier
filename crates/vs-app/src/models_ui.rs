//! The model cards in Settings: what is there, and downloading what is not.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use eframe::egui::{self, CornerRadius, Margin, RichText};
use vs_download::{size_text, time_text, Download, Phase, Status};

use super::{music_ui::MusicModel, sfx_ui::SfxModel, ModelState, Tab, VsApp};
use crate::worker::EngineKind;
use crate::{storage, theme};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Kind {
    Vox,
    Omni,
    Music,
    Sfx,
    Whisper,
}

impl Kind {
    pub const ALL: [Kind; 5] = [Kind::Vox, Kind::Omni, Kind::Whisper, Kind::Music, Kind::Sfx];
    pub fn of(engine: EngineKind) -> Self {
        match engine {
            EngineKind::OmniVoice => Kind::Omni,
            EngineKind::VoxCpm => Kind::Vox,
        }
    }
    fn info(self) -> &'static vs_download::Model {
        vs_download::model(match self {
            Kind::Vox => "voxcpm2",
            Kind::Omni => "omnivoice",
            Kind::Music => "music",
            Kind::Sfx => "sfx",
            Kind::Whisper => "whisper",
        })
    }
    fn title(self) -> &'static str {
        match self {
            Kind::Vox => "Speech: VoxCPM2",
            Kind::Omni => "Speech: OmniVoice",
            Kind::Music => "Music: ACE-Step 1.5",
            Kind::Sfx => "Sound effects: MOSS-SoundEffect v2",
            Kind::Whisper => "Automatic transcripts: Whisper",
        }
    }
    fn about(self) -> &'static str {
        match self {
            Kind::Vox => "30 languages including Indonesian, and the most natural voice.",
            Kind::Omni => "Over 600 languages, and faster.",
            Kind::Music => "Songs and background music. It loads when you first make music.",
            Kind::Sfx => "Sounds from a description. It loads when you first make a sound.",
            Kind::Whisper => "Writes down what is said in a recording when you add a voice, in 99 languages. Optional.",
        }
    }
    /// Are the files there that the loader looks for?
    fn usable(self, dir: &Path) -> bool {
        match self {
            Kind::Vox => vs_voxcpm::is_model_dir(dir),
            Kind::Omni => storage::is_model_dir(dir),
            Kind::Music => vs_music::is_model_dir(dir),
            Kind::Sfx => vs_sfx::is_model_dir(dir),
            Kind::Whisper => vs_whisper::is_model_dir(dir),
        }
    }
    fn find(self) -> Option<PathBuf> {
        match self {
            Kind::Vox => vs_voxcpm::find_model_dir(),
            Kind::Omni => storage::find_model_dir(),
            Kind::Music => vs_music::find_model_dir(),
            Kind::Sfx => crate::sfx::find_model_dir(),
            Kind::Whisper => vs_device::model_dirs(&self.info().folder).into_iter().find(|d| vs_whisper::is_model_dir(d)),
        }
    }
}

/// What was in a model's folder a moment ago.
struct Seen {
    at: Instant,
    dir: PathBuf,
    status: Status,
    usable: bool,
    offline: bool,
}

/// A download waiting for its Start button.
struct Plan {
    kind: Kind,
    dir: PathBuf,
    status: Status,
    free: Option<u64>,
    offline: bool,
    replace: bool,
}

impl Plan {
    fn new(kind: Kind, dir: PathBuf) -> Self {
        let status = kind.info().status(&dir);
        Self { kind, status, free: vs_download::free_space(&dir), offline: vs_download::drive_missing(&dir), replace: false, dir }
    }
}

#[derive(Default)]
pub(super) struct ModelsState {
    jobs: HashMap<Kind, Download>,
    seen: HashMap<Kind, Seen>,
    plan: Option<Plan>,
    /// Asking whether to throw the partial files away.
    discard: Option<Kind>,
    /// Card to scroll to.
    goto: Option<Kind>,
    /// The status message is about this model: offer the way to it.
    pub offer: Option<Kind>,
}

impl ModelsState {
    pub fn busy(&self) -> bool {
        self.jobs.values().any(|j| j.running())
    }
}

impl VsApp {
    fn model_setting(&mut self, k: Kind) -> &mut Option<PathBuf> {
        match k {
            Kind::Vox => &mut self.settings.voxcpm_dir,
            Kind::Omni => &mut self.settings.model_dir,
            Kind::Music => &mut self.settings.music_model_dir,
            Kind::Sfx => &mut self.settings.sfx_model_dir,
            Kind::Whisper => &mut self.settings.whisper_dir,
        }
    }

    fn models_dir(&self) -> PathBuf {
        self.settings.models_dir.clone().unwrap_or_else(storage::default_models_dir)
    }

    fn usable_dir(&mut self, k: Kind) -> Option<PathBuf> {
        let set = self.model_setting(k).clone();
        let own = self.models_dir().join(&k.info().folder);
        set.into_iter().chain([own]).find(|d| k.usable(d)).or_else(|| k.find())
    }

    /// The folder to load a model from; None while it is still arriving.
    pub(super) fn model_to_load(&mut self, k: Kind) -> Option<PathBuf> {
        let dir = self.usable_dir(k)?;
        let arriving = self.models.jobs.get(&k).is_some_and(|j| j.running() && j.dir == dir);
        (!arriving).then_some(dir)
    }

    /// The folder a model is in, or would be downloaded to.
    fn model_place(&mut self, k: Kind) -> PathBuf {
        if let Some(j) = self.models.jobs.get(&k) {
            return j.dir.clone();
        }
        let set = self.model_setting(k).clone();
        // a chosen folder stays chosen while its drive is unplugged
        if let Some(d) = set.filter(|d| d.is_dir() || vs_download::drive_missing(d)) {
            return d;
        }
        self.usable_dir(k).unwrap_or_else(|| self.models_dir().join(&k.info().folder))
    }

    fn look(&mut self, k: Kind) -> &Seen {
        if self.models.seen.get(&k).is_none_or(|s| s.at.elapsed() > Duration::from_secs(3)) {
            let dir = self.model_place(k);
            let s = Seen { at: Instant::now(), status: k.info().status(&dir), usable: k.usable(&dir), offline: vs_download::drive_missing(&dir), dir };
            self.models.seen.insert(k, s);
        }
        &self.models.seen[&k]
    }

    /// A model is needed and is not there: say so, with a button to its card.
    pub(super) fn say_model_missing(&mut self, k: Kind) {
        let name = &k.info().name;
        self.models.seen.remove(&k);
        let downloading = self.models.jobs.get(&k).is_some_and(|j| j.running());
        let s = self.look(k);
        let msg = if downloading {
            format!("{name} is still downloading.")
        } else if s.offline {
            format!("{name} is on a drive that is not connected ({}).", s.dir.display())
        } else if s.status.absent() {
            format!("The {name} model isn't on this computer yet.")
        } else {
            format!("The {name} download isn't complete.")
        };
        self.set_status(msg, true);
        self.models.offer = Some(k);
    }

    /// A model would not load. If its files differ from the official ones, that is why.
    pub(super) fn say_load_failed(&mut self, k: Kind, error: &str) {
        self.models.seen.remove(&k);
        let s = self.look(k);
        if s.status.complete() {
            self.set_status(format!("Could not load {}: {error}", k.info().name), true);
        } else {
            let files = s.status.wrong.iter().chain(&s.status.missing).cloned().collect::<Vec<_>>().join(", ");
            self.set_status(format!("{} could not be loaded because some files are missing or incomplete: {files}.", k.info().name), true);
            self.models.offer = Some(k);
        }
    }

    pub(super) fn show_model_card(&mut self, k: Kind) {
        self.tab = Tab::Settings;
        self.models.goto = Some(k);
        self.status = None;
        self.models.seen.remove(&k);
        if self.models.jobs.contains_key(&k) {
            return;
        }
        let s = self.look(k);
        if !s.offline && !s.status.complete() {
            let dir = s.dir.clone();
            self.models.plan = Some(Plan::new(k, dir));
        }
    }

    /// Called every frame.
    pub(super) fn models_tick(&mut self) {
        let done: Vec<Kind> = self.models.jobs.iter().filter(|(_, j)| matches!(j.progress().phase, Phase::Done | Phase::Cancelled | Phase::Paused)).map(|(k, _)| *k).collect();
        for k in done {
            let job = self.models.jobs.remove(&k).expect("just listed");
            self.models.seen.remove(&k);
            if job.progress().phase == Phase::Done {
                self.model_can_load_again(k);
                if k.info().status(&job.dir).complete() {
                    self.set_status(format!("{} is ready to use.", k.info().name), false);
                }
            }
        }
    }

    /// Forget an earlier "not found" or failure.
    fn model_can_load_again(&mut self, k: Kind) {
        match k {
            Kind::Vox | Kind::Omni => {
                if Kind::of(self.engine()) == k && matches!(self.model, ModelState::NotFound | ModelState::Failed(_)) {
                    self.model = ModelState::NotLoaded;
                }
            }
            Kind::Music => {
                if matches!(self.music.model, MusicModel::NotFound | MusicModel::Failed(_)) {
                    self.music.model = MusicModel::NotLoaded;
                }
            }
            Kind::Sfx => {
                if matches!(self.sfx.model, SfxModel::NotFound | SfxModel::Failed(_)) {
                    self.sfx.model = SfxModel::NotLoaded;
                }
            }
            Kind::Whisper => {}
        }
    }

    fn model_loaded(&self, k: Kind) -> bool {
        match k {
            Kind::Vox | Kind::Omni => Kind::of(self.engine()) == k && matches!(self.model, ModelState::Ready(_)),
            Kind::Music => matches!(self.music.model, MusicModel::Ready(_)),
            Kind::Sfx => matches!(self.sfx.model, SfxModel::Ready(_)),
            Kind::Whisper => false, // only in memory while it writes
        }
    }

    fn model_working(&self, k: Kind) -> bool {
        match k {
            Kind::Vox | Kind::Omni => Kind::of(self.engine()) == k && (!self.idle() || self.book_busy() || matches!(self.model, ModelState::Loading(_))),
            Kind::Music => self.music.busy.is_some() || matches!(self.music.model, MusicModel::Loading(_)),
            Kind::Sfx => self.sfx.busy.is_some() || matches!(self.sfx.model, SfxModel::Loading(_)),
            Kind::Whisper => self.new_voice.writing.is_some(),
        }
    }

    /// Free its memory; it loads again when it is needed.
    fn unload_model(&mut self, k: Kind) {
        if self.model_loaded(k) {
            match k {
                Kind::Vox | Kind::Omni => self.unload_speech(),
                Kind::Music => {
                    self.music.worker.send(crate::music::MusicJob::Unload);
                    self.music.model = MusicModel::NotLoaded;
                }
                Kind::Sfx => {
                    self.sfx.worker.send(crate::sfx::SfxJob::Unload);
                    self.sfx.model = SfxModel::NotLoaded;
                }
                Kind::Whisper => {}
            }
        }
        self.model_can_load_again(k);
    }

    fn use_model_dir(&mut self, k: Kind, dir: PathBuf) {
        *self.model_setting(k) = Some(dir);
        self.settings.save();
        self.unload_model(k);
        self.models.seen.remove(&k);
        self.models.plan = None;
    }

    fn start_download(&mut self, k: Kind, dir: PathBuf, replace: bool) {
        *self.model_setting(k) = Some(dir.clone());
        self.settings.save();
        if replace {
            self.unload_model(k); // Windows cannot move a file that is in use
        }
        self.models.jobs.insert(k, Download::start(k.info(), dir, replace));
        self.models.seen.remove(&k);
        self.models.plan = None;
        self.models.discard = None;
    }

    /// `VSRS_TEST_MODELS="plan:music start:voxcpm2 missing:sfx"` shows those states at start.
    #[cfg(debug_assertions)]
    pub(super) fn models_test_hook(&mut self) {
        for step in std::env::var("VSRS_TEST_MODELS").unwrap_or_default().split_whitespace() {
            let (what, id) = step.split_once(':').expect("what:model");
            let k = Kind::ALL.into_iter().find(|k| k.info().id == id).expect("a model id");
            match what {
                "plan" => self.show_model_card(k),
                "missing" => self.say_model_missing(k),
                _ => {
                    let dir = self.model_place(k);
                    self.start_download(k, dir, false);
                }
            }
        }
    }

    pub(super) fn model_cards(&mut self, ui: &mut egui::Ui) {
        for k in Kind::ALL {
            let r = theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.model_card(ui, k);
            });
            if self.models.goto == Some(k) {
                r.response.scroll_to_me(Some(egui::Align::Min));
                self.models.goto = None;
            }
            ui.add_space(12.0);
        }
    }

    fn model_card(&mut self, ui: &mut egui::Ui, k: Kind) {
        let m = k.info();
        let progress = self.models.jobs.get(&k).map(|j| (j.progress(), j.stopping()));
        let running = self.models.jobs.get(&k).is_some_and(|j| j.running());
        let (loaded, working) = (self.model_loaded(k), self.model_working(k));
        let s = self.look(k);
        let (dir, status, usable, offline) = (s.dir.clone(), s.status.clone(), s.usable, s.offline);

        let (col, word) = match &progress {
            _ if running => (theme::ACCENT_HOVER, "Downloading".to_string()),
            Some((p, _)) if matches!(p.phase, Phase::Failed(_)) => (theme::ERR, "Download stopped".into()),
            _ if offline => (theme::WARN, "Drive not connected".into()),
            _ if status.complete() => (theme::OK, if loaded { "Ready, loaded".into() } else { "Ready".into() }),
            _ if status.absent() => (theme::MUTED, format!("Not downloaded · {}", size_text(m.size()))),
            _ => (theme::WARN, "Incomplete".into()),
        };
        ui.horizontal(|ui| {
            ui.label(theme::title(k.title()));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(word).color(col));
                ui.label(RichText::new("●").size(11.0).color(col));
            });
        });
        ui.label(theme::muted(k.about()));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label(theme::faint(format!("{} · Licence: {}.", size_text(m.size()), m.licence)));
            ui.hyperlink_to("Model and licence page", m.page()).on_hover_text(m.page());
        });
        if k == Kind::Omni {
            ui.label(theme::faint("Built with Higgs Materials licensed from Boson AI USA, Inc., Copyright Boson AI USA, Inc., All Rights Reserved and Meta Llama 3 licensed under the Meta Llama 3 Community License, Copyright Meta Platforms, Inc., All Rights Reserved."));
        }
        ui.add_space(8.0);

        let planning = self.models.plan.as_ref().is_some_and(|p| p.kind == k);
        if !planning {
            path_box(ui, &dir);
            ui.add_space(10.0);
        }
        if let Some((p, stopping)) = &progress {
            self.download_progress(ui, k, p, *stopping, &dir, status.wrong.is_empty());
            return;
        }
        if planning {
            self.download_plan(ui);
            return;
        }
        if !offline && !status.complete() && !status.absent() {
            let mut lines = Vec::new();
            if status.partial > 0 {
                lines.push(format!("The download was interrupted; {} to go.", size_text(status.to_fetch)));
            } else if !status.missing.is_empty() {
                lines.push(format!("Missing: {}.", status.missing.join(", ")));
            }
            if !status.wrong.is_empty() {
                lines.push(format!("Not the official size: {}.", status.wrong.join(", ")));
            }
            if usable && status.partial == 0 {
                lines.push("It may still work if it is another version of the model.".into());
            }
            ui.label(RichText::new(lines.join(" ")).color(theme::WARN));
            ui.add_space(6.0);
        }
        if self.models.discard == Some(k) {
            self.confirm_discard(ui, k, &dir);
            return;
        }
        ui.horizontal(|ui| {
            if !status.complete() && !offline {
                let text = if status.partial > 0 {
                    "Resume download…".to_string()
                } else if status.absent() {
                    format!("Download ({})…", size_text(status.to_fetch))
                } else {
                    format!("Complete it ({})…", size_text(status.to_fetch))
                };
                if accent_button(ui, &text, true) {
                    self.models.plan = Some(Plan::new(k, dir.clone()));
                }
                if status.partial > 0 && ui.button("Delete unfinished files…").clicked() {
                    self.models.discard = Some(k);
                }
            }
            if ui.add_enabled(!working, egui::Button::new("📁  Browse…")).on_hover_text("Use a copy you already have").clicked() {
                if let Some(d) = rfd::FileDialog::new().pick_folder() {
                    if k.usable(&d) {
                        self.use_model_dir(k, d);
                    } else {
                        self.set_status(format!("That folder doesn't hold a complete {} model.", m.name), true);
                    }
                }
            }
            if ui.add_enabled(!working, egui::Button::new("🔍  Find automatically")).clicked() {
                match k.find() {
                    Some(d) => self.use_model_dir(k, d),
                    None => self.set_status(format!("{} wasn't found in the usual places.", m.name), true),
                }
            }
            if loaded && ui.add_enabled(!working, egui::Button::new("⏏  Unload")).on_hover_text("Free its memory until it is needed again").clicked() {
                self.unload_model(k);
            }
        });
    }

    fn download_plan(&mut self, ui: &mut egui::Ui) {
        // space that other running downloads will still take
        let promised: u64 = self.models.jobs.values().filter(|j| j.running()).map(|j| j.progress()).map(|p| p.total.saturating_sub(p.done)).sum();
        let Some(plan) = &mut self.models.plan else { return };
        let k = plan.kind;
        ui.label(theme::muted("It will be saved in:"));
        ui.add_space(4.0);
        path_box(ui, &plan.dir);
        ui.add_space(8.0);
        if !plan.status.wrong.is_empty() {
            ui.checkbox(&mut plan.replace, format!("Replace files that differ from the official version ({})", plan.status.wrong.join(", ")))
                .on_hover_text("The present files are kept beside the new ones, with .old added to their names.");
            ui.add_space(4.0);
        }
        let wrong: u64 = k.info().files.iter().filter(|f| plan.status.wrong.contains(&f.path)).map(|f| f.size).sum();
        let need = if plan.replace { plan.status.to_fetch } else { plan.status.to_fetch.saturating_sub(wrong) };
        let room = plan.free.is_none_or(|f| f >= need + promised + vs_download::SPARE);
        let free = plan.free.map_or_else(|| "free space unknown".into(), |f| format!("{} free on this drive", size_text(f)));
        if plan.offline {
            ui.label(RichText::new("This drive is not connected.").color(theme::WARN));
        } else if room {
            ui.label(theme::muted(format!("{} to download, {free}.", size_text(need))));
        } else {
            ui.label(RichText::new(format!("Not enough space: {} are needed, {free}.", size_text(need + promised + vs_download::SPARE))).color(theme::ERR));
        }
        if k.info().non_commercial {
            ui.label(RichText::new("Its licence allows non-commercial use only.").color(theme::WARN));
        }
        ui.add_space(8.0);
        let (dir, replace, can) = (plan.dir.clone(), plan.replace, room && !plan.offline && need > 0);
        ui.horizontal(|ui| {
            if accent_button(ui, "Start download", can) {
                self.start_download(k, dir, replace);
            }
            if ui.button("Change folder…").clicked() {
                if let Some(d) = rfd::FileDialog::new().set_title("Folder for downloaded models").pick_folder() {
                    let folder = &k.info().folder;
                    // the model's own folder, or the one above it
                    let dir = if d.file_name().is_some_and(|n| n.to_string_lossy() == *folder) { d } else { d.join(folder) };
                    self.settings.models_dir = dir.parent().map(Into::into);
                    self.models.plan = Some(Plan::new(k, dir));
                }
            }
            if ui.button("Not now").clicked() {
                self.models.plan = None;
            }
        });
    }

    fn download_progress(&mut self, ui: &mut egui::Ui, k: Kind, p: &vs_download::Progress, stopping: bool, dir: &Path, nothing_wrong: bool) {
        let part = if p.total == 0 { 0.0 } else { p.done as f32 / p.total as f32 };
        ui.add(egui::ProgressBar::new(part).desired_height(10.0).corner_radius(CornerRadius::same(5)).fill(theme::ACCENT));
        ui.add_space(4.0);
        let amount = format!("{} of {}", size_text(p.done), size_text(p.total));
        let line = match &p.phase {
            _ if stopping => "Stopping…".into(),
            Phase::Checking => "Checking what has arrived…".into(),
            Phase::Waiting => format!("{amount} · The connection dropped; trying again…"),
            Phase::Failed(_) => amount,
            _ => {
                let mut l = amount;
                if p.speed > 0.0 {
                    l += &format!(" · {}/s", size_text(p.speed as u64));
                }
                if let Some(t) = p.seconds_left() {
                    l += &format!(" · {}", time_text(t));
                }
                l
            }
        };
        ui.label(theme::muted(line));
        if let Phase::Failed(e) = &p.phase {
            ui.label(RichText::new(e).color(theme::ERR));
        }
        ui.add_space(8.0);
        if self.models.discard == Some(k) {
            self.confirm_discard(ui, k, dir);
            return;
        }
        let failed = matches!(p.phase, Phase::Failed(_));
        ui.horizontal(|ui| {
            if failed {
                if accent_button(ui, "Resume", true) {
                    // a file is replaced only after the question in the plan
                    if nothing_wrong {
                        self.start_download(k, dir.into(), false);
                    } else {
                        self.models.jobs.remove(&k);
                        self.models.plan = Some(Plan::new(k, dir.into()));
                    }
                }
                if ui.button("Close").clicked() {
                    self.models.jobs.remove(&k);
                    self.models.seen.remove(&k);
                }
            } else if ui.add_enabled(!stopping, egui::Button::new("Pause")).on_hover_text("Keeps what has arrived").clicked() {
                if let Some(j) = self.models.jobs.get(&k) {
                    j.pause();
                }
            }
            if ui.add_enabled(!stopping, egui::Button::new("Cancel…")).clicked() {
                self.models.discard = Some(k);
            }
        });
    }

    fn confirm_discard(&mut self, ui: &mut egui::Ui, k: Kind, dir: &Path) {
        ui.label(RichText::new("Delete the unfinished files? Finished ones are kept.").color(theme::WARN));
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.button("Delete unfinished files").clicked() {
                self.models.discard = None;
                match self.models.jobs.get(&k) {
                    Some(j) if j.running() => j.cancel(),
                    _ => {
                        self.models.jobs.remove(&k);
                        vs_download::remove_partial(k.info(), dir);
                    }
                }
                self.models.seen.remove(&k);
            }
            if ui.button("Keep them").clicked() {
                self.models.discard = None;
            }
        });
    }
}

fn path_box(ui: &mut egui::Ui, dir: &Path) {
    egui::Frame::new().fill(theme::INPUT).corner_radius(CornerRadius::same(8)).inner_margin(Margin::symmetric(10, 8)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.add(egui::Label::new(RichText::new(dir.display().to_string()).monospace().color(theme::MUTED)).wrap());
    });
}

fn accent_button(ui: &mut egui::Ui, text: &str, enabled: bool) -> bool {
    let b = egui::Button::new(RichText::new(text).font(theme::semibold(14.0)).color(egui::Color32::WHITE)).fill(theme::ACCENT);
    ui.add_enabled(enabled, b).clicked()
}
