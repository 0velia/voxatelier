//! The main window, laid out like the original VoiceStudio: a navigation rail, a list
//! panel, the script editor in the middle and a details panel on the right.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, CornerRadius, Key, Margin, Modifiers, RichText, Stroke, Vec2};
use vs_engine::{Audio, GenerateRequest, VoiceMode};
use vs_text::voice_design;

use crate::{audiobook, brand};
use crate::delivery::{self, Delivery};
use crate::textbox;
use crate::player::{Clip, Player};
use crate::storage::{self, Settings, Voice};
use crate::theme::{self, Waveform};
use crate::transcribe::{self, Writing};
use crate::worker::{EngineKind, Event, Job, Worker};

#[path = "book_ui.rs"]
mod book_ui;
#[path = "composer_ui.rs"]
mod composer_ui;
#[path = "sfx_ui.rs"]
mod sfx_ui;
#[path = "music_ui.rs"]
mod music_ui;
#[path = "models_ui.rs"]
mod models_ui;

use models_ui::Kind;

const AUDIO_EXTS: &[&str] = &["wav", "mp3", "flac", "ogg", "m4a", "aac"];

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Speak,
    Voices,
    Book,
    Sfx,
    Music,
    Composer,
    Settings,
}

#[derive(PartialEq, Clone, Copy)]
enum Mode {
    Auto,
    Design,
    MyVoice,
}

enum ModelState {
    NotFound,
    /// Not on the graphics card; loads when speech is generated.
    NotLoaded,
    Loading(Instant),
    Ready(String),
    Failed(String),
}

enum AfterLoad {
    Generate,
    Prepare(String),
}

enum Busy {
    Idle,
    Generating { progress: f32, started: Instant },
    Encoding { voice_id: String, then_generate: bool },
}

#[derive(Default)]
struct NewVoice {
    file: Option<PathBuf>,
    /// Part of the recording to keep, in seconds.
    sel: (f32, f32),
    language: String,
    gender: String,
    cover: Option<PathBuf>,
    preview: Option<(vs_audio::Wave, Waveform)>,
    name: String,
    transcript: String,
    error: Option<String>,
    /// Recorded with the microphone (no source file).
    recorded: bool,
    report: Option<crate::recorder::TakeReport>,
    /// The microphone recorder is shown.
    rec_open: bool,
    /// Whisper is writing the transcript.
    writing: Option<Writing>,
    /// What Whisper wrote last, and for which part of the recording.
    written: Option<Written>,
    write_error: Option<String>,
}

struct Written {
    text: String,
    /// Name of the language that was heard.
    language: String,
    sel: (f32, f32),
}

impl NewVoice {
    /// The transcript Whisper wrote, unless it was changed by hand.
    fn untouched(&self) -> Option<&Written> {
        self.written.as_ref().filter(|w| w.text == self.transcript)
    }
    /// The selected part of the recording.
    fn selected(&self) -> Option<(&[f32], u32)> {
        let (w, _) = self.preview.as_ref()?;
        let at = |t: f32| ((t * w.sample_rate as f32) as usize).min(w.samples.len());
        let (a, b) = (at(self.sel.0), at(self.sel.1));
        Some((&w.samples[a..b.max(a)], w.sample_rate))
    }
    /// Another recording: what was written about the last one no longer counts.
    fn new_recording(&mut self) {
        if self.untouched().is_some() {
            self.transcript.clear();
        }
        self.writing = None;
        self.written = None;
        self.write_error = None;
    }
}

struct Take {
    /// As generated.
    raw: Audio,
    /// After pitch, volume, pauses and effect.
    audio: Audio,
    wave: Waveform,
    info: String,
    /// The post settings `audio` was made with.
    post: vs_audio::fx::PostFx,
}

impl Take {
    fn new(raw: Audio, info: String, post: vs_audio::fx::PostFx) -> Self {
        let audio = Audio::new(post.apply(&raw.samples, raw.sample_rate), raw.sample_rate);
        let wave = Waveform::new(&audio.samples, audio.sample_rate);
        Self { raw, audio, wave, info, post }
    }
}

type RefAudio = Result<(vs_audio::Wave, Waveform), String>;

pub struct VsApp {
    settings: Settings,
    worker: Worker,
    player: Player,
    tab: Tab,
    model: ModelState,
    busy: Busy,
    /// What to do once the speech model has loaded.
    after_load: Option<AfterLoad>,
    status: Option<(String, bool)>, // (message, is_error)

    // speak
    text: String,
    languages: Vec<(String, String)>,
    lang_filter: String,
    mode: Mode,
    design: Vec<usize>, // per category, 0 = Any
    voice_id: Option<String>,
    fixed_seed: bool,
    seed: u64,
    take: Option<Take>,
    pending: Option<GenerateRequest>,

    // voices
    voices: Vec<Voice>,
    voices_sel: Option<String>, // None = "new voice" form
    new_voice: NewVoice,
    recorder: crate::recorder::Recorder,
    confirm_delete: Option<String>,
    refs: HashMap<String, RefAudio>,
    /// Voice pictures: voice id → (cover file name, texture).
    covers: HashMap<String, (Option<String>, Option<egui::TextureHandle>)>,

    // audiobook
    book: book_ui::BookState,
    sfx: sfx_ui::SfxState,
    music: music_ui::MusicState,
    composer: composer_ui::ComposerState,
    models: models_ui::ModelsState,
    ctx: egui::Context,
}

impl VsApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::install(&cc.egui_ctx);
        let settings = Settings::load();
        let worker = Worker::start(cc.egui_ctx.clone());
        let voices = storage::load_voices();
        let mut app = Self {
            worker,
            player: Player::new(),
            tab: match std::env::var("VSRS_START_TAB").as_deref() {
                Ok("voices") => Tab::Voices,
                Ok("settings") => Tab::Settings,
                Ok("book") => Tab::Book,
                Ok("sfx") => Tab::Sfx,
                Ok("music") => Tab::Music,
                Ok("composer") => Tab::Composer,
                _ => Tab::Speak,
            },
            model: ModelState::NotLoaded,
            busy: Busy::Idle,
            after_load: None,
            status: None,
            text: String::new(),
            languages: vs_text::lang::supported_languages(),
            lang_filter: String::new(),
            mode: Mode::Auto,
            design: vec![0; voice_design::categories().len()],
            voice_id: voices.first().map(|v| v.id.clone()),
            fixed_seed: false,
            seed: 1,
            take: None,
            pending: None,
            voices_sel: voices.first().map(|v| v.id.clone()),
            voices,
            new_voice: NewVoice::default(),
            recorder: Default::default(),
            confirm_delete: None,
            refs: HashMap::new(),
            covers: HashMap::new(),
            book: book_ui::BookState::load(),
            sfx: sfx_ui::SfxState::new(cc.egui_ctx.clone()),
            music: music_ui::MusicState::new(cc.egui_ctx.clone()),
            composer: composer_ui::ComposerState::load(),
            models: Default::default(),
            ctx: cc.egui_ctx.clone(),
            settings,
        };
        if app.voice_id.is_some() {
            app.mode = Mode::MyVoice;
        }
        // test hook: import a book at start
        if let Ok(path) = std::env::var("VSRS_IMPORT") {
            if let Ok(b) = vs_book::import(std::path::Path::new(&path)) {
                let p = audiobook::Project::from_book(b, std::path::Path::new(&path), &app.settings.language, app.voice_id.clone());
                let _ = p.save();
                app.book.list.insert(0, p);
            }
        }
        if let Ok(n) = std::env::var("VSRS_OPEN_BOOK") {
            if let Some(p) = n.parse::<usize>().ok().and_then(|n| app.book.list.get(n)) {
                app.book.open = Some(p.clone());
                app.book.chapter = std::env::var("VSRS_CHAPTER").ok().and_then(|c| c.parse().ok()).unwrap_or(0);
            }
        }
        // test hook: open the new-voice form with a recording loaded
        if let Ok(p) = std::env::var("VSRS_NEW_VOICE") {
            if let Ok(w) = vs_audio::load_audio(std::path::Path::new(&p)) {
                let wf = Waveform::new(&w.samples, w.sample_rate);
                app.new_voice.sel = (0.0, wf.seconds.min(15.0));
                app.new_voice.preview = Some((w, wf));
                app.new_voice.file = Some(PathBuf::from(p));
                app.voices_sel = None;
            }
        }
        // test hook: a transcript as Whisper leaves it in that form
        if let Ok(t) = std::env::var("VSRS_WRITTEN") {
            app.new_voice.transcript = t.clone();
            app.new_voice.written = Some(Written { text: t, language: "English".into(), sel: app.new_voice.sel });
        }
        // test hook: open the microphone recorder in the new-voice form
        if std::env::var("VSRS_RECORDER").is_ok() {
            app.voices_sel = None;
            app.new_voice.rec_open = true;
            app.recorder.refresh_devices();
        }
        if let Ok(n) = std::env::var("VSRS_OPEN_PROJECT") {
            if let Some(p) = n.parse::<usize>().ok().and_then(|n| app.composer.list.get(n).cloned()) {
                app.composer_open_for_test(p);
            }
        }
        if let Ok(t) = std::env::var("VSRS_DEMO_TEXT") {
            app.text = t;
        }
        #[cfg(debug_assertions)]
        app.models_test_hook();
        audiobook::set_current_engine(app.engine().id());
        app
    }

    fn engine(&self) -> EngineKind {
        EngineKind::from_id(&self.settings.engine)
    }

    fn engine_id(&self) -> &'static str {
        self.engine().id()
    }

    /// Find the current engine's model folder and load it (the worker drops
    /// the other engine first, so only one sits in memory).
    fn load_engine(&mut self) {
        let kind = self.engine();
        audiobook::set_current_engine(kind.id());
        let dir = self.model_to_load(Kind::of(kind));
        if dir.is_some() {
            match kind {
                EngineKind::OmniVoice => self.settings.model_dir = dir.clone(),
                EngineKind::VoxCpm => self.settings.voxcpm_dir = dir.clone(),
            }
        }
        self.settings.save();
        match dir {
            Some(d) => self.load_model(d),
            None => {
                self.model = ModelState::NotFound;
                self.say_model_missing(Kind::of(kind));
            }
        }
    }

    fn set_engine(&mut self, kind: EngineKind) {
        if self.engine() == kind || !self.idle() {
            return;
        }
        self.settings.engine = kind.id().to_string();
        self.unload_speech();
    }

    fn load_model(&mut self, dir: PathBuf) {
        self.model = ModelState::Loading(Instant::now());
        let engine = self.engine();
        self.worker.send(Job::Load { dir, gpu: vs_device::GPU_BUILD && !self.settings.force_cpu, engine });
    }

    /// Free the speech model so another model fits; it loads again when speech is generated.
    pub(super) fn park_speech_model(&mut self) {
        if matches!(self.model, ModelState::Ready(_) | ModelState::Loading(_)) && matches!(self.busy, Busy::Idle) && !self.book_busy() {
            self.unload_speech();
        }
    }

    fn unload_speech(&mut self) {
        if matches!(self.model, ModelState::Ready(_) | ModelState::Loading(_)) {
            self.worker.send(Job::Unload);
        }
        self.model = ModelState::NotLoaded;
        self.after_load = None;
    }

    /// Only one big model sits on the graphics card at a time: free music and
    /// sound effects, then load the speech model. Returns true when it is ready.
    fn ensure_speech(&mut self, then: Option<AfterLoad>) -> bool {
        match self.model {
            ModelState::Ready(_) => return true,
            ModelState::Loading(_) => {}
            _ => {
                self.free_sound_models();
                self.load_engine();
            }
        }
        if then.is_some() {
            self.after_load = then;
        }
        false
    }

    fn free_sound_models(&mut self) {
        if !matches!(self.music.model, music_ui::MusicModel::NotLoaded | music_ui::MusicModel::NotFound) && self.music.busy.is_none() {
            self.music.worker.send(crate::music::MusicJob::Unload);
            self.music.model = music_ui::MusicModel::NotLoaded;
        }
        if !matches!(self.sfx.model, sfx_ui::SfxModel::NotLoaded | sfx_ui::SfxModel::NotFound) && self.sfx.busy.is_none() {
            self.sfx.worker.send(crate::sfx::SfxJob::Unload);
            self.sfx.model = sfx_ui::SfxModel::NotLoaded;
        }
    }

    /// Speech buttons work unless the model is missing or something is running.
    fn speech_can(&self) -> bool {
        self.idle() && !matches!(self.model, ModelState::NotFound) && self.after_load.is_none()
    }

    fn ready(&self) -> bool {
        matches!(self.model, ModelState::Ready(_))
    }

    fn idle(&self) -> bool {
        matches!(self.busy, Busy::Idle)
    }

    fn set_status(&mut self, msg: impl Into<String>, error: bool) {
        self.status = Some((msg.into(), error));
        self.models.offer = None;
    }

    fn voice(&self, id: &str) -> Option<&Voice> {
        self.voices.iter().find(|v| v.id == id)
    }

    fn selected_voice(&self) -> Option<&Voice> {
        self.voice_id.as_deref().and_then(|id| self.voice(id))
    }

    /// The voice's picture as a texture, loaded once per picture file.
    fn picture(&mut self, ctx: &egui::Context, v: &Voice) -> Option<egui::TextureHandle> {
        if let Some((name, tex)) = self.covers.get(&v.id) {
            if *name == v.cover {
                return tex.clone();
            }
        }
        let tex = storage::load_cover(v).map(|(w, h, rgba)| {
            let img = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
            ctx.load_texture(format!("cover-{}", v.id), img, egui::TextureOptions::LINEAR)
        });
        self.covers.insert(v.id.clone(), (v.cover.clone(), tex.clone()));
        tex
    }

    fn voice_avatar(&mut self, ui: &mut egui::Ui, v: &Voice, size: f32, selected: bool) -> egui::Response {
        let tex = self.picture(ui.ctx(), v);
        theme::avatar(ui, &v.name, size, selected, tex.as_ref())
    }

    /// Change a saved voice and write it to disk.
    fn edit_voice(&mut self, id: &str, f: impl FnOnce(&mut Voice) -> Result<(), String>) {
        let Some(v) = self.voices.iter_mut().find(|v| v.id == id) else { return };
        let res = f(v).and_then(|_| storage::save_voice(v).map_err(|e| e.to_string()));
        if let Err(e) = res {
            self.set_status(e, true);
        }
    }

    /// Decoded reference clip of a saved voice, loaded on first use.
    fn reference(&mut self, v: &Voice) -> &RefAudio {
        self.refs.entry(v.id.clone()).or_insert_with(|| {
            vs_audio::load_audio(&v.audio_path())
                .map(|w| {
                    let wf = Waveform::new(&w.samples, w.sample_rate);
                    (w, wf)
                })
                .map_err(|e| e.to_string())
        })
    }

    fn poll_events(&mut self) {
        while let Ok(ev) = self.worker.events.try_recv() {
            match ev {
                Event::Loaded { .. } if matches!(self.model, ModelState::NotLoaded) => {} // freed again right after
                Event::Loaded { device, took } => {
                    self.model = ModelState::Ready(device.clone());
                    self.set_status(format!("Model ready on {device} (loaded in {took:.1} s)."), false);
                    match self.after_load.take() {
                        Some(AfterLoad::Generate) => self.generate(),
                        Some(AfterLoad::Prepare(id)) => {
                            if let Some(v) = self.voice(&id).cloned() {
                                self.prepare_voice(&v, false);
                            }
                        }
                        None => {}
                    }
                }
                Event::LoadFailed(e) => {
                    self.after_load = None;
                    self.model = ModelState::Failed(e.clone());
                    self.say_load_failed(Kind::of(self.engine()), &e);
                }
                Event::Progress(p) => {
                    if let Busy::Generating { progress, .. } = &mut self.busy {
                        *progress = p;
                    }
                }
                Event::Generated { audio, took } => {
                    if self.book_on_generated(&audio) {
                        continue;
                    }
                    self.busy = Busy::Idle;
                    let secs = audio.duration_secs();
                    let info = format!("{secs:.1} s of audio · made in {took:.0} s");
                    let take = Take::new(audio, info, self.settings.delivery.post(true));
                    let _ = self.player.play(Clip::Take, &take.audio.samples, take.audio.sample_rate);
                    self.take = Some(take);
                    self.status = None;
                }
                Event::GenerateFailed(e) => {
                    if self.book_on_stopped(Some(e.clone())) {
                        continue;
                    }
                    self.busy = Busy::Idle;
                    self.set_status(e, true);
                }
                Event::Cancelled => {
                    if self.book_on_stopped(None) {
                        continue;
                    }
                    self.busy = Busy::Idle;
                    self.set_status("Cancelled.", false);
                }
                Event::VoiceEncoded { voice_id, prompt, took } => {
                    let eid = prompt.engine.0.clone();
                    let then_generate = matches!(&self.busy, Busy::Encoding { then_generate: true, .. });
                    self.busy = Busy::Idle;
                    if let Some(v) = self.voices.iter_mut().find(|v| v.id == voice_id) {
                        v.prompts.insert(eid.to_string(), prompt.clone());
                        let _ = storage::save_voice(v);
                        let name = v.name.clone();
                        self.set_status(format!("Voice \"{name}\" is ready (prepared in {took:.1} s)."), false);
                    }
                    if then_generate {
                        if let Some(mut req) = self.pending.take() {
                            req.voice = VoiceMode::Clone { prompt };
                            self.start_generation(req);
                        }
                    }
                }
                Event::VoiceFailed { voice_id, error } => {
                    self.busy = Busy::Idle;
                    self.pending = None;
                    self.book.queue.clear();
                    let name = self.voice(&voice_id).map(|v| v.name.clone()).unwrap_or_default();
                    self.set_status(format!("Could not prepare voice \"{name}\": {error}"), true);
                }
            }
        }
    }

    fn start_generation(&mut self, req: GenerateRequest) {
        self.player.stop();
        self.busy = Busy::Generating { progress: 0.0, started: Instant::now() };
        self.status = None;
        self.worker.send(Job::Generate { request: req });
    }

    fn prepare_voice(&mut self, v: &Voice, then_generate: bool) {
        self.busy = Busy::Encoding { voice_id: v.id.clone(), then_generate };
        self.worker.send(Job::EncodeVoice {
            voice_id: v.id.clone(),
            audio: v.audio_path(),
            transcript: v.transcript.clone(),
        });
    }

    fn generate(&mut self) {
        let text = self.text.trim().to_string();
        if text.is_empty() {
            self.set_status("Type or import a script first.", true);
            return;
        }
        if !self.ensure_speech(Some(AfterLoad::Generate)) {
            return;
        }
        let d = self.settings.delivery.clone();
        let mut req = GenerateRequest::new(d.decorate(&text));
        req.language = Some(self.settings.language.clone());
        req.speed = d.speed();
        req.expressiveness = d.expressiveness();
        // a described voice may already set an accent; don't ask for two
        let design_has_accent = self.mode == Mode::Design && self.design.last().is_some_and(|&i| i > 0);
        req.style = d.style(!design_has_accent);
        req.seed = self.fixed_seed.then_some(self.seed);
        req.max_pause_ms = Some(self.settings.max_pause_ms);
        match self.mode {
            Mode::Auto => {}
            Mode::Design => {
                if let Some(instruct) = self.design_instruct() {
                    req.voice = VoiceMode::Design { instruct };
                }
            }
            Mode::MyVoice => {
                let Some(v) = self.selected_voice().cloned() else {
                    self.set_status("Choose one of your voices, or add one in Voices.", true);
                    return;
                };
                match v.prompts.get(self.engine_id()) {
                    Some(p) => req.voice = VoiceMode::Clone { prompt: p.clone() },
                    None => {
                        // prepare the voice first, then generate
                        self.pending = Some(req);
                        self.prepare_voice(&v, true);
                        return;
                    }
                }
            }
        }
        self.start_generation(req);
    }

    fn design_instruct(&self) -> Option<String> {
        let cats = voice_design::categories();
        let items: Vec<&str> =
            cats.iter().zip(&self.design).filter(|(_, &i)| i > 0).map(|((_, opts), &i)| opts[i - 1]).collect();
        (!items.is_empty()).then(|| items.join(", "))
    }

    fn save_wav(&mut self, audio: &Audio) {
        let mut dlg = rfd::FileDialog::new().add_filter("WAV audio", &["wav"]).set_file_name("speech.wav");
        if let Some(d) = &self.settings.last_output_dir {
            dlg = dlg.set_directory(d);
        }
        if let Some(path) = dlg.save_file() {
            match vs_audio::write_wav_i16(&path, &audio.samples, audio.sample_rate) {
                Ok(()) => {
                    self.settings.last_output_dir = path.parent().map(PathBuf::from);
                    self.settings.save();
                    self.set_status(format!("Saved {}", path.display()), false);
                }
                Err(e) => self.set_status(e.to_string(), true),
            }
        }
    }

    // ------------------------------------------------------------ chrome

    fn rail(&mut self, ui: &mut egui::Ui) {
        ui.vertical_centered(|ui| {
            ui.add_space(14.0);
            theme::logo(ui, 30.0);
            ui.add_space(18.0);
            for (tab, icon, tip) in [
                (Tab::Speak, "🎙", "Studio"),
                (Tab::Book, "📖", "Audiobook"),
                (Tab::Sfx, "🔊", "Sound effects"),
                (Tab::Music, "🎵", "Music"),
                (Tab::Composer, "🎛", "Composer"),
                (Tab::Voices, "🗣", "Voices"),
            ] {
                if theme::rail_button(ui, icon, self.tab == tab, tip).clicked() {
                    self.tab = tab;
                }
                ui.add_space(4.0);
            }
            ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
                ui.add_space(12.0);
                if theme::rail_button(ui, "⚙", self.tab == Tab::Settings, "Settings").clicked() {
                    self.tab = Tab::Settings;
                }
                ui.add_space(6.0);
                // model state dot
                let (col, tip) = self.model_badge();
                let (rect, resp) = ui.allocate_exact_size(Vec2::splat(20.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 4.5, col);
                resp.on_hover_text(tip);
            });
        });
    }

    fn model_badge(&self) -> (Color32, String) {
        match &self.model {
            ModelState::NotFound => (theme::WARN, format!("{} not found", self.engine().name())),
            ModelState::NotLoaded => (theme::MUTED, format!("{} · loads on first use", self.engine().name())),
            ModelState::Loading(t) => (theme::MUTED, format!("Loading {}… {:.0} s", self.engine().name(), t.elapsed().as_secs_f32())),
            ModelState::Ready(d) => (theme::OK, format!("{} · {d}", self.engine().name())),
            ModelState::Failed(_) => (theme::ERR, "Model failed to load".into()),
        }
    }

    /// Pill showing the model state, for panel headers.
    /// Pill showing the engine and model state; click it to switch engine.
    fn model_chip(&mut self, ui: &mut egui::Ui) {
        let (col, txt) = self.model_badge();
        let r = egui::Frame::new()
            .fill(theme::CARD)
            .corner_radius(CornerRadius::same(20))
            .inner_margin(Margin::symmetric(10, 5))
            .show(ui, |ui| {
                let mut job = egui::text::LayoutJob::default();
                job.append("●  ", 0.0, egui::TextFormat::simple(egui::FontId::proportional(11.0), col));
                job.append(&txt, 0.0, egui::TextFormat::simple(egui::FontId::proportional(13.0), theme::MUTED));
                job.append("  ▾", 0.0, egui::TextFormat::simple(egui::FontId::proportional(11.0), theme::FAINT));
                ui.label(job);
            })
            .response
            .interact(egui::Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        let r = match &self.model {
            ModelState::Failed(e) => r.on_hover_text(e.clone()),
            _ => r.on_hover_text("Speech engine: click to switch"),
        };
        let current = self.engine();
        let idle = self.idle();
        let mut pick = None;
        egui::Popup::menu(&r).show(|ui| {
            ui.set_min_width(260.0);
            for (k, sub) in [
                (EngineKind::OmniVoice, "600+ languages · fast"),
                (EngineKind::VoxCpm, "30 languages · 48 kHz · very natural"),
            ] {
                let mut job = egui::text::LayoutJob::default();
                job.append(k.name(), 0.0, egui::TextFormat::simple(theme::semibold(14.0), theme::TEXT));
                job.append(&format!("\n{sub}"), 0.0, egui::TextFormat::simple(egui::FontId::proportional(12.0), theme::MUTED));
                if ui.add_enabled(idle, egui::Button::selectable(k == current, job)).clicked() {
                    pick = Some(k);
                    ui.close();
                }
            }
            if !idle {
                ui.label(theme::faint("Wait until the current job is done."));
            }
        });
        if let Some(k) = pick {
            self.set_engine(k);
        }
    }

    fn panel_header(ui: &mut egui::Ui, icon: &str, title: &str) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(icon).size(17.0).color(theme::ACCENT_HOVER));
            ui.label(RichText::new(title).font(theme::semibold(17.0)).color(theme::TEXT));
        });
    }

    fn status_toast(&mut self, ui: &mut egui::Ui) {
        let Some((msg, err)) = self.status.clone() else { return };
        let col = if err { theme::ERR } else { theme::OK };
        let mut close = false;
        let mut show = None;
        egui::Frame::new()
            .fill(if err { Color32::from_rgb(0x3a, 0x1c, 0x22) } else { Color32::from_rgb(0x17, 0x30, 0x26) })
            .stroke(Stroke::new(1.0, col.gamma_multiply(0.5)))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                // the buttons first, so a long message wraps beside them
                let width = ui.available_width();
                ui.allocate_ui_with_layout(Vec2::new(width, 0.0), egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(egui::Button::new(RichText::new("✕").color(theme::MUTED)).frame(false)).clicked() {
                        close = true;
                    }
                    if self.tab != Tab::Settings {
                        if let Some(k) = self.models.offer {
                            if ui.button("Open model settings").clicked() {
                                show = Some(k);
                            }
                        }
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.add(egui::Label::new(RichText::new(&msg).color(col)).wrap());
                    });
                });
            });
        if let Some(k) = show {
            self.show_model_card(k);
        }
        if close {
            self.status = None;
        }
    }

    fn ghost_button(ui: &mut egui::Ui, text: &str) -> egui::Response {
        ui.add(egui::Button::new(RichText::new(text).color(theme::MUTED)).frame(false))
            .on_hover_cursor(egui::CursorIcon::PointingHand)
    }

    // ------------------------------------------------------------ studio

    fn studio_list(&mut self, ui: &mut egui::Ui) {
        Self::panel_header(ui, "⏺", "Voice");
        ui.add_space(14.0);
        ui.label(theme::faint("BUILT IN"));
        ui.add_space(2.0);
        let rows = [
            (Mode::Auto, "Automatic", "The model picks a voice"),
            (Mode::Design, "Describe a voice", "Gender, age, pitch, accent…"),
        ];
        for (mode, name, sub) in rows {
            let sel = self.mode == mode;
            if theme::list_row(ui, sel, |ui| {
                theme::avatar(ui, if mode == Mode::Auto { "Auto" } else { "Design Voice" }, 32.0, sel, None);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.label(RichText::new(name).color(theme::TEXT));
                    ui.label(theme::faint(sub));
                });
            })
            .clicked()
            {
                self.mode = mode;
            }
        }
        ui.add_space(12.0);
        ui.label(theme::faint("MY VOICES"));
        ui.add_space(2.0);
        egui::ScrollArea::vertical().auto_shrink([false, true]).max_height(ui.available_height() - 52.0).show(
            ui,
            |ui| {
                if self.voices.is_empty() {
                    ui.label(theme::faint("No saved voices yet."));
                }
                let voices = self.voices.clone();
                for v in &voices {
                    let sel = self.mode == Mode::MyVoice && self.voice_id.as_deref() == Some(&v.id);
                    let tex = self.picture(ui.ctx(), v);
                    if theme::list_row(ui, sel, |ui| {
                        theme::avatar(ui, &v.name, 32.0, sel, tex.as_ref());
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.label(RichText::new(&v.name).color(theme::TEXT));
                            ui.label(theme::faint(v.meta()));
                        });
                    })
                    .clicked()
                    {
                        self.mode = Mode::MyVoice;
                        self.voice_id = Some(v.id.clone());
                    }
                }
            },
        );
        ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
            ui.add_space(4.0);
            let b = egui::Button::new(RichText::new("＋  Add a voice").color(theme::TEXT))
                .min_size(Vec2::new(ui.available_width(), 36.0))
                .corner_radius(CornerRadius::same(10));
            if ui.add(b).clicked() {
                self.tab = Tab::Voices;
                self.voices_sel = None;
            }
        });
    }

    fn language_picker(&mut self, ui: &mut egui::Ui) {
        let mut lang = self.settings.language.clone();
        if language_combo(ui, "language", &mut lang, &mut self.lang_filter, &self.languages) {
            self.settings.language = lang;
            self.settings.save();
        }
    }

    fn studio_center(&mut self, ui: &mut egui::Ui) {
        // header
        ui.horizontal(|ui| {
            Self::panel_header(ui, "▤", "Studio");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| self.model_chip(ui));
        });
        ui.add_space(16.0);

        // which voice, as a card like VoiceStudio's
        ui.label(theme::faint("VOICE"));
        ui.add_space(2.0);
        let voice = if self.mode == Mode::MyVoice { self.selected_voice().cloned() } else { None };
        let tex = voice.as_ref().and_then(|v| self.picture(ui.ctx(), v));
        let (name, lang, meta) = match (&self.mode, &voice) {
            (Mode::MyVoice, Some(v)) => (v.name.clone(), v.language.clone(), v.meta()),
            (Mode::MyVoice, None) => ("No voice chosen".to_string(), String::new(), "Add one in Voices".to_string()),
            (Mode::Design, _) => ("Described voice".to_string(), String::new(), "Built-in · set it on the right".to_string()),
            (Mode::Auto, _) => ("Automatic".to_string(), String::new(), "Built-in · the model picks".to_string()),
        };
        let card = egui::Frame::new()
            .fill(theme::CARD)
            .stroke(Stroke::new(1.0, theme::BORDER))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(14, 10))
            .show(ui, |ui| {
                ui.set_max_width(ui.available_width().min(420.0));
                ui.horizontal(|ui| {
                    theme::avatar(ui, &name, 46.0, false, tex.as_ref());
                    ui.add_space(4.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        let mut job = egui::text::LayoutJob::default();
                        job.append(&name, 0.0, egui::TextFormat::simple(theme::semibold(16.0), theme::TEXT));
                        if !lang.is_empty() {
                            job.append(&format!(" · {lang}"), 0.0, egui::TextFormat::simple(egui::FontId::proportional(15.0), theme::MUTED));
                        }
                        job.wrap = egui::text::TextWrapping::truncate_at_width(260.0);
                        ui.label(job);
                        ui.label(RichText::new(meta).size(13.0).color(theme::MUTED));
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new("›").size(22.0).color(theme::MUTED));
                    });
                });
            });
        let resp = ui.interact(card.response.rect, card.response.id.with("voice_card"), egui::Sense::click());
        if resp.hovered() {
            ui.painter().rect_stroke(card.response.rect, CornerRadius::same(14), Stroke::new(1.0, theme::ACCENT), egui::StrokeKind::Inside);
        }
        if resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Edit this voice").clicked() {
            if let Some(v) = &voice {
                self.voices_sel = Some(v.id.clone());
            } else if self.mode == Mode::MyVoice {
                self.voices_sel = None;
            }
            if self.mode == Mode::MyVoice {
                self.tab = Tab::Voices;
            }
        }
        ui.add_space(14.0);

        // script toolbar
        ui.horizontal(|ui| {
            ui.label(RichText::new("☰").color(theme::MUTED));
            ui.label(theme::title("Script"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let script_id = egui::Id::NULL.with("script_editor");
                ui.menu_button(RichText::new("🏷 Insert tag").color(theme::MUTED), |ui| {
                    ui.label(theme::faint("Put a sound or a pause at the cursor"));
                    for (label, tag) in delivery::TAGS {
                        if ui.button(format!("{label}   {tag}")).clicked() {
                            textbox::insert_at_cursor(ui.ctx(), script_id, &mut self.text, tag);
                            ui.close();
                        }
                    }
                });
                if Self::ghost_button(ui, "📄 Import script").clicked() {
                    if let Some(p) = rfd::FileDialog::new().add_filter("Text", &["txt", "md"]).pick_file() {
                        match std::fs::read_to_string(&p) {
                            Ok(t) => self.text = t,
                            Err(e) => self.set_status(format!("Could not read {}: {e}", p.display()), true),
                        }
                    }
                }
            });
        });
        ui.add_space(6.0);

        // Ctrl+Enter generates (consumed before the editor sees it)
        if ui.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::Enter)) && self.speech_can() {
            self.generate();
        }

        let composer_h = 112.0;
        let status_h = if self.status.is_some() { 52.0 } else { 0.0 };
        let editor_h = (ui.available_height() - composer_h - status_h - 36.0).max(120.0);
        egui::ScrollArea::vertical().id_salt("script").max_height(editor_h).auto_shrink([false, false]).show(
            ui,
            |ui| {
                let edit = egui::TextEdit::multiline(&mut self.text)
                    .id(egui::Id::NULL.with("script_editor"))
                    .font(egui::FontId::proportional(17.0))
                    .frame(egui::Frame::NONE)
                    .background_color(Color32::TRANSPARENT)
                    .desired_width(f32::INFINITY)
                    .min_size(Vec2::new(0.0, editor_h - 8.0))
                    .hint_text(
                        "Type, paste or import the text to narrate.\n\nLong text is split into sentences automatically. \
                         Tags like [laughter] or [sigh] and pauses like [pause 1s] work too.",
                    );
                let r = ui.add(edit);
                textbox::context_menu(&r, egui::Id::NULL.with("script_editor"), &mut self.text, true);
            },
        );
        ui.horizontal(|ui| {
            textbox::bar(ui, egui::Id::NULL.with("script_editor"), &mut self.text, true);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let chars = self.text.chars().count();
                let words = self.text.split_whitespace().count();
                ui.label(theme::faint(format!("{chars} characters · {words} words")));
            });
        });
        ui.add_space(4.0);
        self.status_toast(ui);
        if self.status.is_some() {
            ui.add_space(6.0);
        }
        self.composer(ui);
    }

    fn composer(&mut self, ui: &mut egui::Ui) {
        egui::Frame::new()
            .fill(theme::CARD)
            .stroke(Stroke::new(1.0, theme::BORDER))
            .corner_radius(CornerRadius::same(16))
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    self.language_picker(ui);
                    ui.add_space(6.0);
                    ui.label(theme::faint("Speed, pitch, effects and acting are in Delivery on the right."));
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    match &self.busy {
                        Busy::Generating { progress, started } => {
                            let p = *progress;
                            let el = started.elapsed().as_secs_f32();
                            let eta = if p > 0.05 { format!(" · about {:.0} s left", el / p - el) } else { String::new() };
                            ui.label(
                                RichText::new(format!("Synthesizing… {:.0}%{eta}", p * 100.0)).color(theme::MUTED),
                            );
                        }
                        Busy::Encoding { voice_id, .. } => {
                            let name = self.voice(voice_id).map(|v| v.name.clone()).unwrap_or_default();
                            ui.spinner();
                            ui.label(
                                RichText::new(format!("Preparing \"{name}\" (first use only)…")).color(theme::MUTED),
                            );
                        }
                        Busy::Idle if matches!(self.model, ModelState::Loading(_)) => {
                            ui.spinner();
                            ui.label(RichText::new(format!("Loading {} (a few seconds)…", self.engine().name())).color(theme::MUTED));
                        }
                        Busy::Idle if matches!(self.model, ModelState::NotFound) => {
                            if ui.button(format!("Get {}…", self.engine().name())).clicked() {
                                self.show_model_card(Kind::of(self.engine()));
                            }
                        }
                        Busy::Idle => {}
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| match &self.busy {
                        Busy::Generating { .. } => {
                            let b = egui::Button::new(RichText::new("■  Stop").font(theme::semibold(15.0)))
                                .min_size(Vec2::new(110.0, 44.0))
                                .corner_radius(CornerRadius::same(10));
                            if ui.add(b).clicked() {
                                self.worker.cancel.store(true, Ordering::SeqCst);
                            }
                        }
                        _ => {
                            let can = self.speech_can();
                            if theme::primary_button(ui, "Synthesize audio", Some("Ctrl ↵"), can).clicked() {
                                self.generate();
                            }
                        }
                    });
                });
                if let Busy::Generating { progress, .. } = &self.busy {
                    ui.add_space(8.0);
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 4.0), egui::Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(rect, CornerRadius::same(2), theme::RAISED);
                    let mut done = rect;
                    done.set_width(rect.width() * progress.clamp(0.0, 1.0));
                    p.rect_filled(done, CornerRadius::same(2), theme::ACCENT);
                }
            });
    }

    fn studio_details(&mut self, ui: &mut egui::Ui) {
        Self::panel_header(ui, "♫", "Take");
        ui.add_space(14.0);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            // latest take
            if let Some(take) = &self.take {
                let pos = self.player.position(&Clip::Take);
                let wave = take.wave.clone();
                let info = take.info.clone();
                let audio = take.audio.clone();
                if theme::waveform_player(ui, &wave, pos) {
                    if let Err(e) = self.player.toggle(Clip::Take, &audio.samples, audio.sample_rate) {
                        self.set_status(e, true);
                    }
                }
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(theme::faint(info));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("⬇  Save WAV").clicked() {
                            self.save_wav(&audio);
                        }
                    });
                });
            } else {
                egui::Frame::new()
                    .stroke(Stroke::new(1.0, theme::BORDER))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::same(18))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.vertical_centered(|ui| {
                            ui.label(RichText::new("♪").size(26.0).color(theme::FAINT));
                            ui.label(theme::muted("No take yet"));
                            ui.label(theme::faint("Your audio appears here after you synthesize."));
                        });
                    });
            }
            ui.add_space(6.0);
            self.delivery_section(ui);
            ui.add_space(22.0);

            match self.mode {
                Mode::MyVoice => self.voice_sample_section(ui),
                Mode::Design => self.design_section(ui),
                Mode::Auto => {
                    ui.label(theme::title("Automatic voice"));
                    ui.add_space(4.0);
                    ui.label(theme::muted(
                        "OmniVoice chooses a voice on its own. It can change between chunks of a long text, so \
                         for narration pick a cloned or described voice.",
                    ));
                }
            }
            ui.add_space(22.0);
            self.advanced_section(ui);
        });
    }

    fn voice_sample_section(&mut self, ui: &mut egui::Ui) {
        let eid = self.engine_id();
        let Some(v) = self.selected_voice().cloned() else {
            ui.label(theme::muted("Choose a voice on the left."));
            return;
        };
        ui.horizontal(|ui| {
            self.voice_avatar(ui, &v, 44.0, false);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(RichText::new(&v.name).font(theme::semibold(16.0)).color(theme::TEXT));
                ui.label(RichText::new(v.meta()).size(12.5).color(theme::MUTED));
                let ready = v.prompts.contains_key(eid);
                ui.label(
                    RichText::new(if ready { "● Ready to speak" } else { "● Prepared on first use" })
                        .size(12.5)
                        .color(if ready { theme::OK } else { theme::WARN }),
                );
            });
        });
        ui.add_space(10.0);
        ui.label(theme::faint("VOICE SAMPLE"));
        self.reference_player(ui, &v);
        ui.add_space(8.0);
        egui::CollapsingHeader::new(RichText::new("Transcript").color(theme::MUTED)).default_open(false).show(
            ui,
            |ui| {
                ui.add(egui::Label::new(RichText::new(&v.transcript).color(theme::MUTED)).wrap());
            },
        );
        if Self::ghost_button(ui, "✎  Edit voice").clicked() {
            self.tab = Tab::Voices;
            self.voices_sel = Some(v.id.clone());
        }
    }

    fn reference_player(&mut self, ui: &mut egui::Ui, v: &Voice) {
        let clip = Clip::Reference(v.id.clone());
        let pos = self.player.position(&clip);
        match self.reference(v).clone() {
            Ok((w, wf)) => {
                if theme::waveform_player(ui, &wf, pos) {
                    if let Err(e) = self.player.toggle(clip, &w.samples, w.sample_rate) {
                        self.set_status(e, true);
                    }
                }
            }
            Err(e) => {
                ui.label(RichText::new(format!("Cannot read the recording: {e}")).color(theme::ERR));
            }
        }
    }

    fn design_section(&mut self, ui: &mut egui::Ui) {
        ui.label(theme::title("Describe the voice"));
        ui.add_space(2.0);
        ui.label(theme::faint("Leave a field on Any to let the model decide."));
        ui.add_space(8.0);
        egui::Grid::new("design").num_columns(2).spacing([10.0, 8.0]).show(ui, |ui| {
            for (i, (cat, opts)) in voice_design::categories().into_iter().enumerate() {
                ui.label(theme::muted(cat));
                let sel = if self.design[i] == 0 { "Any".to_string() } else { opts[self.design[i] - 1].to_string() };
                egui::ComboBox::from_id_salt(format!("design{i}")).selected_text(sel).width(170.0).show_ui(
                    ui,
                    |ui| {
                        ui.selectable_value(&mut self.design[i], 0, "Any");
                        for (j, o) in opts.iter().enumerate() {
                            ui.selectable_value(&mut self.design[i], j + 1, *o);
                        }
                    },
                );
                ui.end_row();
            }
        });
        if let Some(i) = self.design_instruct() {
            ui.add_space(6.0);
            ui.label(theme::faint(format!("Prompt: {i}")));
        }
    }

    fn delivery_section(&mut self, ui: &mut egui::Ui) {
        let mut d = self.settings.delivery.clone();
        let changed = delivery_ui(ui, "studio", &mut d, true, true);
        if changed {
            self.settings.delivery = d;
            self.settings.save();
        }
        // re-apply pitch, volume, pauses and effect to the take without regenerating
        let post = self.settings.delivery.post(true);
        let idle_pointer = !ui.input(|i| i.pointer.any_down());
        if let Some(t) = &self.take {
            if t.post != post && idle_pointer {
                let was_playing = self.player.position(&Clip::Take).is_some();
                let t = self.take.take().unwrap();
                let fresh = Take::new(t.raw, t.info, post);
                if was_playing {
                    let _ = self.player.play(Clip::Take, &fresh.audio.samples, fresh.audio.sample_rate);
                }
                self.take = Some(fresh);
            }
        }
    }

    fn advanced_section(&mut self, ui: &mut egui::Ui) {
        egui::CollapsingHeader::new(RichText::new("Optional details").color(theme::MUTED)).default_open(false).show(
            ui,
            |ui| {
                egui::Grid::new("adv").num_columns(2).spacing([10.0, 10.0]).show(ui, |ui| {
                    ui.label(theme::muted("Longest pause"));
                    let mut ms = self.settings.max_pause_ms as f32;
                    if ui.add(egui::Slider::new(&mut ms, 0.0..=2000.0).step_by(50.0).suffix(" ms")).changed() {
                        self.settings.max_pause_ms = ms as i64;
                        self.settings.save();
                    }
                    ui.end_row();
                    ui.label(theme::muted("Repeatable"));
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.fixed_seed, "");
                        ui.add_enabled(self.fixed_seed, egui::DragValue::new(&mut self.seed).prefix("seed "));
                    });
                    ui.end_row();
                });
                ui.label(theme::faint(
                    "Pauses longer than this are shortened. A repeatable seed gives the same take every time.",
                ));
            },
        );
    }

    // ------------------------------------------------------------ voices

    fn voices_list(&mut self, ui: &mut egui::Ui) {
        Self::panel_header(ui, "🗣", "Voices");
        ui.add_space(14.0);
        let sel_new = self.voices_sel.is_none();
        if theme::list_row(ui, sel_new, |ui| {
            let (rect, _) = ui.allocate_exact_size(Vec2::splat(32.0), egui::Sense::hover());
            ui.painter().circle_stroke(rect.center(), 15.5, Stroke::new(1.0, theme::ACCENT));
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "＋",
                egui::FontId::proportional(16.0),
                theme::ACCENT_HOVER,
            );
            ui.label(RichText::new("New voice").color(theme::TEXT));
        })
        .clicked()
        {
            self.voices_sel = None;
        }
        ui.add_space(12.0);
        ui.label(theme::faint("SAVED"));
        ui.add_space(2.0);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            let voices = self.voices.clone();
            for v in &voices {
                let sel = self.voices_sel.as_deref() == Some(&v.id);
                let tex = self.picture(ui.ctx(), v);
                if theme::list_row(ui, sel, |ui| {
                    theme::avatar(ui, &v.name, 32.0, sel, tex.as_ref());
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(RichText::new(&v.name).color(theme::TEXT));
                        ui.label(theme::faint(v.meta()));
                    });
                })
                .clicked()
                {
                    self.voices_sel = Some(v.id.clone());
                    self.confirm_delete = None;
                }
            }
        });
    }

    fn voices_center(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            Self::panel_header(ui, "▤", "Voice library");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| self.model_chip(ui));
        });
        ui.add_space(18.0);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.set_max_width(ui.available_width().min(760.0));
            match self.voices_sel.clone().and_then(|id| self.voice(&id).cloned()) {
                Some(v) => self.voice_detail(ui, &v),
                None => self.new_voice_form(ui),
            }
            ui.add_space(12.0);
            if self.voices_sel.is_some() || self.models.offer != Some(Kind::Whisper) {
                self.status_toast(ui); // the form shows that one beside the transcript
            }
        });
    }

    fn voice_detail(&mut self, ui: &mut egui::Ui, v: &Voice) {
        let eid = self.engine_id();
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                let r = self.voice_avatar(ui, v, 72.0, true);
                if r.hovered() {
                    ui.painter().circle_filled(r.rect.center(), 36.0, Color32::from_black_alpha(140));
                    ui.painter().text(r.rect.center(), egui::Align2::CENTER_CENTER, "📷", egui::FontId::proportional(22.0), Color32::WHITE);
                }
                if r.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Choose a picture").clicked() {
                    self.pick_cover(&v.id);
                }
                ui.add_space(6.0);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 3.0;
                    let mut job = egui::text::LayoutJob::default();
                    job.append(&v.name, 0.0, egui::TextFormat::simple(theme::semibold(20.0), theme::TEXT));
                    if !v.language.is_empty() {
                        job.append(&format!(" · {}", v.language), 0.0, egui::TextFormat::simple(egui::FontId::proportional(17.0), theme::MUTED));
                    }
                    ui.label(job);
                    ui.label(RichText::new(v.meta()).size(13.5).color(theme::MUTED));
                    let ready = v.prompts.contains_key(eid);
                    ui.label(
                        RichText::new(if ready { "● Ready to speak" } else { "● Not prepared yet" })
                            .size(13.0)
                            .color(if ready { theme::OK } else { theme::WARN }),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if theme::primary_button(ui, "Use in Studio", None, true).clicked() {
                        self.mode = Mode::MyVoice;
                        self.voice_id = Some(v.id.clone());
                        self.tab = Tab::Speak;
                    }
                });
            });
            ui.add_space(16.0);
            self.voice_details_grid(ui, v);
            ui.add_space(16.0);
            ui.label(theme::faint("VOICE SAMPLE"));
            self.reference_player(ui, v);
            ui.add_space(14.0);
            ui.label(theme::faint("TRANSCRIPT"));
            egui::Frame::new()
                .fill(theme::INPUT)
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.add(egui::Label::new(RichText::new(&v.transcript).color(theme::TEXT)).wrap().selectable(true));
                });
            let mut tr = v.transcript.clone();
            textbox::bar(ui, egui::Id::NULL.with(("voice_tr", &v.id)), &mut tr, false);
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                let ready = v.prompts.contains_key(eid);
                let can = self.speech_can();
                if !ready && ui.add_enabled(can, egui::Button::new("Prepare now")).clicked() && self.ensure_speech(Some(AfterLoad::Prepare(v.id.clone()))) {
                    self.prepare_voice(v, false);
                }
                if let Busy::Encoding { voice_id, .. } = &self.busy {
                    if voice_id == &v.id {
                        ui.spinner();
                        ui.label(theme::muted("Preparing…"));
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.confirm_delete.as_deref() == Some(v.id.as_str()) {
                        let b = egui::Button::new(RichText::new("Delete for good").color(Color32::WHITE))
                            .fill(Color32::from_rgb(0xa8, 0x2f, 0x3c));
                        if ui.add(b).clicked() {
                            let _ = storage::delete_voice(v);
                            self.voices.retain(|x| x.id != v.id);
                            self.refs.remove(&v.id);
                            self.player.stop();
                            if self.voice_id.as_deref() == Some(v.id.as_str()) {
                                self.voice_id = self.voices.first().map(|x| x.id.clone());
                            }
                            self.voices_sel = self.voices.first().map(|x| x.id.clone());
                            self.confirm_delete = None;
                        }
                        if ui.button("Keep").clicked() {
                            self.confirm_delete = None;
                        }
                    } else if Self::ghost_button(ui, "🗑  Delete voice").clicked() {
                        self.confirm_delete = Some(v.id.clone());
                    }
                });
            });
        });
        ui.add_space(12.0);
        ui.label(theme::faint(
            "If cloned speech sounds garbled, the transcript probably doesn't match the recording word for word. \
             Delete the voice and add it again with the exact words.",
        ));
    }

    fn pick_cover(&mut self, id: &str) {
        if let Some(p) = rfd::FileDialog::new().add_filter("Pictures", &["png", "jpg", "jpeg", "webp"]).pick_file() {
            self.edit_voice(id, |v| storage::set_cover(v, &p));
        }
    }

    /// Name, picture, native language and gender of a saved voice.
    fn voice_details_grid(&mut self, ui: &mut egui::Ui, v: &Voice) {
        let id = v.id.clone();
        egui::Grid::new(("voice_details", &id)).num_columns(2).spacing([14.0, 10.0]).show(ui, |ui| {
            ui.label(theme::muted("Name"));
            let mut name = v.name.clone();
            let r = ui.add(egui::TextEdit::singleline(&mut name).desired_width(260.0).margin(Margin::symmetric(8, 5)));
            if r.changed() {
                self.edit_voice(&id, |x| {
                    x.name = name.clone();
                    Ok(())
                });
            }
            ui.end_row();

            ui.label(theme::muted("Native language"));
            ui.horizontal(|ui| {
                let mut lang = v.language.clone();
                if language_combo(ui, &format!("vlang-{id}"), &mut lang, &mut self.lang_filter, &self.languages) {
                    self.edit_voice(&id, |x| {
                        x.language = lang.clone();
                        Ok(())
                    });
                }
                if !v.language.is_empty() && Self::ghost_button(ui, "Clear").clicked() {
                    self.edit_voice(&id, |x| {
                        x.language.clear();
                        Ok(())
                    });
                }
            });
            ui.end_row();

            ui.label(theme::muted("Gender"));
            let mut gender = v.gender.clone();
            if gender_picker(ui, &format!("vgender-{id}"), &mut gender) {
                self.edit_voice(&id, |x| {
                    x.gender = gender.clone();
                    Ok(())
                });
            }
            ui.end_row();

            ui.label(theme::muted("Picture"));
            ui.horizontal(|ui| {
                if ui.button(if v.cover.is_some() { "Change…" } else { "Choose…" }).clicked() {
                    self.pick_cover(&id);
                }
                if v.cover.is_some() && Self::ghost_button(ui, "Remove").clicked() {
                    self.edit_voice(&id, |x| {
                        storage::remove_cover(x);
                        Ok(())
                    });
                }
                ui.label(theme::faint("PNG, JPG or WebP · cropped to a square"));
            });
            ui.end_row();
        });
    }

    fn new_voice_form(&mut self, ui: &mut egui::Ui) {
        theme::card().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("Clone a voice").font(theme::semibold(20.0)).color(theme::TEXT));
            ui.add_space(2.0);
            ui.label(theme::muted(
                "Use 5–15 seconds of calm reading in a quiet room. The transcript must be exactly what is said in \
                 the clip; a wrong transcript makes the cloned speech garbled.",
            ));
            ui.add_space(16.0);

            ui.label(theme::faint("1 · RECORDING"));
            ui.add_space(2.0);
            match &self.new_voice.preview {
                Some((w, wf)) => {
                    let (w, wf) = (w.clone(), wf.clone());
                    let total = wf.seconds;
                    let (mut a, mut b) = self.new_voice.sel;
                    let whole = a <= 0.05 && b >= total - 0.05;
                    // playback covers the selection; show the playhead at its real place
                    let pos = self.player.position(&Clip::NewVoice).map(|t| t + if whole { 0.0 } else { a });
                    if theme::waveform_player_sel(ui, &wf, pos, (!whole).then_some((a, b))) {
                        let rate = w.sample_rate as f32;
                        let s0 = ((a * rate) as usize).min(w.samples.len());
                        let s1 = ((b * rate) as usize).clamp(s0, w.samples.len());
                        let _ = self.player.toggle(Clip::NewVoice, &w.samples[s0..s1], w.sample_rate);
                    }
                    ui.horizontal(|ui| {
                        let name = self
                            .new_voice
                            .file
                            .as_ref()
                            .and_then(|p| p.file_name())
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or_default();
                        let name = if self.new_voice.recorded { "Microphone recording".to_string() } else { name };
                        ui.label(theme::faint(name));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if Self::ghost_button(ui, "Choose a file").clicked() {
                                self.pick_new_voice_file();
                            }
                            let rec_label = if self.new_voice.recorded { "🎙 Record again" } else { "🎙 Record instead" };
                            if Self::ghost_button(ui, rec_label).clicked() {
                                self.player.stop();
                                self.new_voice.preview = None;
                                self.new_voice.report = None;
                                self.new_voice.rec_open = true;
                                self.recorder.refresh_devices();
                            }
                        });
                    });
                    if let Some(r) = self.new_voice.report.clone() {
                        for (msg, v) in r.messages() {
                            ui.label(RichText::new(msg).size(12.5).color(verdict_color(v)));
                        }
                    }
                    // keep only part of the recording
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(theme::muted("Use from"));
                        let mut changed = ui.add(egui::DragValue::new(&mut a).range(0.0..=(b - 1.0).max(0.0)).speed(0.05).fixed_decimals(1).suffix(" s")).changed();
                        ui.label(theme::muted("to"));
                        changed |= ui.add(egui::DragValue::new(&mut b).range((a + 1.0).min(total)..=total).speed(0.05).fixed_decimals(1).suffix(" s")).changed();
                        let len = b - a;
                        ui.label(theme::faint(format!("= {len:.1} s")));
                        if total > 15.5 && Self::ghost_button(ui, "Use the first 15 s").clicked() {
                            a = 0.0;
                            b = 15.0;
                            changed = true;
                        }
                        if !whole && Self::ghost_button(ui, "Use all").clicked() {
                            a = 0.0;
                            b = total;
                            changed = true;
                        }
                        if changed {
                            self.player.stop();
                            self.new_voice.sel = (a, b);
                        }
                    });
                    let len = b - a;
                    if len > 40.0 {
                        ui.label(RichText::new("Too long: up to 40 s is accepted (pauses don't count). Select a shorter part.").size(12.5).color(theme::ERR));
                    } else if len > 20.0 {
                        ui.label(RichText::new("Over 20 s works, but cloning is slower and a little less accurate. 5–15 s of clear speech works best.").size(12.5).color(theme::WARN));
                    }
                    if !whole {
                        ui.label(theme::faint("Only the selected part is kept, so the transcript below should hold just the words spoken in it."));
                    }
                }
                None if self.new_voice.rec_open => self.recorder_panel(ui),
                None => {
                    let gap = 10.0;
                    let w = (ui.available_width() - gap) / 2.0;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        if drop_choice(ui, w, "⬆  Choose an audio file", "WAV, MP3, FLAC, OGG or M4A").clicked() {
                            self.pick_new_voice_file();
                        }
                        if drop_choice(ui, w, "🎙  Record with your mic", "With a room-noise check").clicked() {
                            self.new_voice.rec_open = true;
                            self.recorder.refresh_devices();
                        }
                    });
                }
            }
            ui.add_space(14.0);
            ui.label(theme::faint("2 · NAME"));
            ui.add(
                egui::TextEdit::singleline(&mut self.new_voice.name)
                    .hint_text("e.g. Audiobook narrator")
                    .desired_width(f32::INFINITY)
                    .margin(Margin::symmetric(10, 8)),
            );
            ui.add_space(14.0);
            self.transcript_header(ui);
            let tr_id = egui::Id::NULL.with("new_voice_transcript");
            let r = ui.add_enabled(
                self.new_voice.writing.is_none(),
                egui::TextEdit::multiline(&mut self.new_voice.transcript)
                    .id(tr_id)
                    .desired_rows(4)
                    .desired_width(f32::INFINITY)
                    .margin(Margin::symmetric(10, 8))
                    .hint_text("Exactly what is said in the clip, word for word."),
            );
            textbox::context_menu(&r, tr_id, &mut self.new_voice.transcript, true);
            textbox::bar(ui, tr_id, &mut self.new_voice.transcript, self.new_voice.writing.is_none());
            self.transcript_note(ui);
            ui.add_space(14.0);
            ui.label(theme::faint("4 · DETAILS (OPTIONAL)"));
            ui.add_space(2.0);
            egui::Grid::new("new_voice_details").num_columns(2).spacing([14.0, 10.0]).show(ui, |ui| {
                ui.label(theme::muted("Native language"));
                language_combo(ui, "nv_lang", &mut self.new_voice.language, &mut self.lang_filter, &self.languages);
                ui.end_row();
                ui.label(theme::muted("Gender"));
                gender_picker(ui, "nv_gender", &mut self.new_voice.gender);
                ui.end_row();
                ui.label(theme::muted("Picture"));
                ui.horizontal(|ui| {
                    if ui.button("Choose…").clicked() {
                        if let Some(p) = rfd::FileDialog::new().add_filter("Pictures", &["png", "jpg", "jpeg", "webp"]).pick_file() {
                            self.new_voice.cover = Some(p);
                        }
                    }
                    match &self.new_voice.cover {
                        Some(p) => {
                            ui.label(theme::faint(p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()));
                            if Self::ghost_button(ui, "Remove").clicked() {
                                self.new_voice.cover = None;
                            }
                        }
                        None => {
                            ui.label(theme::faint("PNG, JPG or WebP"));
                        }
                    }
                });
                ui.end_row();
            });
            ui.add_space(16.0);
            if let Some(e) = &self.new_voice.error {
                ui.label(RichText::new(e).color(theme::ERR));
            }
            let can_save = self.new_voice.preview.is_some()
                && !self.recorder.busy()
                && self.new_voice.writing.is_none()
                && !self.new_voice.name.trim().is_empty()
                && !self.new_voice.transcript.trim().is_empty()
                && self.idle();
            ui.horizontal(|ui| {
                if theme::primary_button(ui, "Save voice", None, can_save).clicked() {
                    self.save_new_voice();
                }
                if !can_save && self.idle() {
                    ui.label(theme::faint("Add a recording, a name and the transcript."));
                }
            });
        });
    }

    /// "Write it for me", beside the title of the transcript box.
    fn transcript_header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(theme::faint("3 · EXACT TRANSCRIPT"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some(w) = &self.new_voice.writing {
                    let long = w.started.elapsed().as_secs_f32() > 1.0;
                    if Self::ghost_button(ui, "Stop").clicked() {
                        self.new_voice.writing = None;
                    }
                    ui.label(theme::muted(if long { "Listening to the recording…" } else { "Starting…" }));
                    ui.spinner();
                } else {
                    let (a, b) = self.new_voice.sel;
                    let there = self.new_voice.preview.is_some() && !self.recorder.busy();
                    let short = b - a <= transcribe::MAX_SECONDS;
                    let why = if !there {
                        "Add a recording first"
                    } else if !short {
                        "Select a part of at most 40 seconds first"
                    } else {
                        "Whisper listens to the recording on this computer and writes down what is said"
                    };
                    let b = ui.add_enabled(there && short && self.can_write(), egui::Button::new("✨  Write it for me"));
                    if b.on_hover_text(why).on_disabled_hover_text(why).clicked() {
                        self.write_transcript();
                    }
                }
            });
        });
        ui.add_space(2.0);
    }

    fn transcript_note(&mut self, ui: &mut egui::Ui) {
        if self.models.offer == Some(Kind::Whisper) {
            ui.add_space(4.0);
            self.status_toast(ui);
        }
        if let Some(e) = &self.new_voice.write_error {
            ui.label(RichText::new(e).size(12.5).color(theme::ERR));
        }
        let Some(w) = self.new_voice.untouched() else { return };
        let ((a, b), (x, y)) = (w.sel, self.new_voice.sel);
        if (a - x).abs() > 0.05 || (b - y).abs() > 0.05 {
            ui.label(RichText::new("You selected another part since this was written. Press Write it for me again.").size(12.5).color(theme::WARN));
        } else {
            let heard = if w.language.is_empty() { String::new() } else { format!(" (it heard {})", w.language) };
            ui.label(theme::faint(format!("Written by Whisper{heard}. Play the clip and correct any word that differs.")));
        }
    }

    /// Nothing else is using the graphics card.
    fn can_write(&self) -> bool {
        self.idle() && !self.book_busy() && self.after_load.is_none() && self.music.busy.is_none() && self.sfx.busy.is_none()
    }

    fn write_transcript(&mut self) {
        let Some(dir) = self.model_to_load(Kind::Whisper) else {
            self.say_model_missing(Kind::Whisper);
            return;
        };
        let Some((samples, rate)) = self.new_voice.selected().map(|(s, r)| (s.to_vec(), r)) else { return };
        self.free_sound_models();
        self.new_voice.write_error = None;
        let gpu = vs_device::GPU_BUILD && !self.settings.force_cpu;
        self.new_voice.writing = Some(Writing::start(dir, gpu, samples, rate, self.new_voice.sel, self.ctx.clone()));
    }

    /// A recording was just added: write its transcript if Whisper is there.
    fn write_if_empty(&mut self) {
        let (a, b) = self.new_voice.sel;
        let wanted = self.new_voice.transcript.trim().is_empty() && b - a <= transcribe::MAX_SECONDS;
        if wanted && self.can_write() && self.model_to_load(Kind::Whisper).is_some() {
            self.write_transcript();
        }
    }

    fn transcript_tick(&mut self) {
        let Some((answer, sel)) = self.new_voice.writing.as_ref().and_then(|w| Some((w.poll()?, w.sel))) else { return };
        self.new_voice.writing = None;
        match answer {
            Ok(t) => {
                let language = self.languages.iter().find(|(id, _)| *id == t.language).map(|(_, name)| name.clone()).unwrap_or_default();
                self.new_voice.transcript = t.text.clone();
                self.new_voice.written = Some(Written { text: t.text, language, sel });
            }
            Err(e) => self.new_voice.write_error = Some(format!("The transcript could not be written: {e}")),
        }
    }

    fn recorder_tick(&mut self, stop: bool) {
        use crate::recorder::PASSAGES;
        if let Some((samples, rate, report)) = self.recorder.tick(stop) {
            self.new_voice.new_recording();
            let wf = Waveform::new(&samples, rate);
            self.new_voice.sel = (0.0, wf.seconds);
            self.new_voice.preview = Some((vs_audio::Wave { samples, sample_rate: rate }, wf));
            self.new_voice.file = None;
            self.new_voice.recorded = true;
            self.new_voice.report = Some(report);
            self.new_voice.rec_open = false;
            self.new_voice.error = None;
            // reading the shown passage means the transcript is already known
            let t = self.new_voice.transcript.trim().to_string();
            let untouched = t.is_empty() || PASSAGES.iter().any(|(_, p)| normalize_ws(p) == normalize_ws(&t));
            if !self.recorder.own_words && untouched {
                self.new_voice.transcript = normalize_ws(PASSAGES[self.recorder.passage % PASSAGES.len()].1);
            }
            if self.new_voice.name.trim().is_empty() {
                self.new_voice.name = "My voice".into();
            }
            self.write_if_empty();
        }
    }

    fn recorder_panel(&mut self, ui: &mut egui::Ui) {
        use crate::recorder::{Phase, NOISE_CHECK_SECONDS, MAX_SECONDS, PASSAGES};
        let frame = egui::Frame::new()
            .fill(theme::INPUT)
            .stroke(Stroke::new(1.0, theme::BORDER))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::same(14));
        frame.show(ui, |ui| {
            ui.set_width(ui.available_width());
            let busy = self.recorder.busy();
            // microphone choice
            ui.horizontal(|ui| {
                ui.label(theme::muted("Microphone"));
                let current = self.recorder.device.clone().unwrap_or_else(|| "Windows default".into());
                ui.add_enabled_ui(!busy, |ui| {
                    egui::ComboBox::from_id_salt("rec_device")
                        .selected_text(if current.chars().count() > 40 { format!("{}…", current.chars().take(39).collect::<String>()) } else { current.clone() })
                        .width(260.0)
                        .show_ui(ui, |ui| {
                            if ui.selectable_label(self.recorder.device.is_none(), "Windows default").clicked() {
                                self.recorder.device = None;
                                self.recorder.noise = None;
                            }
                            for d in self.recorder.devices.clone() {
                                let sel = self.recorder.device.as_deref() == Some(d.as_str());
                                if ui.selectable_label(sel, &d).clicked() {
                                    self.recorder.device = Some(d);
                                    self.recorder.noise = None;
                                }
                            }
                        });
                    if ui.small_button("⟳").on_hover_text("Look for microphones again").clicked() {
                        self.recorder.refresh_devices();
                    }
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if Self::ghost_button(ui, "✕ Close").clicked() {
                        self.recorder.cancel();
                        self.new_voice.rec_open = false;
                    }
                });
            });
            ui.add_space(10.0);

            // A: room check
            ui.label(theme::faint("A · CHECK THE ROOM"));
            ui.add_space(2.0);
            match self.recorder.phase {
                Phase::NoiseCheck => {
                    let left = (NOISE_CHECK_SECONDS - self.recorder.elapsed()).max(0.0);
                    ui.label(RichText::new(format!("Stay quiet for a moment… {left:.1} s")).color(theme::TEXT));
                    self.level_meter(ui);
                }
                _ => {
                    ui.horizontal_wrapped(|ui| {
                        let label = if self.recorder.noise.is_some() { "Check again" } else { "Check room noise (3 s)" };
                        if ui.add_enabled(!busy, egui::Button::new(label)).clicked() {
                            self.recorder.start_noise_check();
                        }
                        match self.recorder.noise {
                            Some(n) => {
                                let (msg, v) = n.verdict();
                                ui.label(RichText::new(format!("{msg} ({:.0} dB)", n.floor_db)).size(12.5).color(verdict_color(v)));
                            }
                            None => {
                                ui.label(theme::faint("Optional, but it tells you if fans, traffic or hum will be cloned too."));
                            }
                        }
                    });
                }
            }
            ui.add_space(12.0);

            // B: read
            ui.label(theme::faint("B · READ ALOUD"));
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
                ui.add_enabled_ui(!busy, |ui| {
                    ui.checkbox(&mut self.recorder.own_words, "I'll say my own words");
                    if !self.recorder.own_words {
                        let lang = PASSAGES[self.recorder.passage % PASSAGES.len()].0;
                        ui.label(theme::faint(format!("· {lang}")));
                        if Self::ghost_button(ui, "Another passage").clicked() {
                            self.recorder.passage = (self.recorder.passage + 1) % PASSAGES.len();
                        }
                    }
                });
            });
            if self.recorder.own_words {
                ui.label(theme::muted("Speak calmly for 5–15 seconds, then type exactly what you said in the transcript."));
            } else {
                ui.add_space(4.0);
                let text = normalize_ws(PASSAGES[self.recorder.passage % PASSAGES.len()].1);
                ui.label(RichText::new(text).size(17.0).color(theme::TEXT));
                ui.add_space(2.0);
                ui.label(theme::faint("Read it calmly, the way you want your narration to sound. The transcript is filled in for you."));
            }
            ui.add_space(10.0);
            match self.recorder.phase {
                Phase::Recording => {
                    let t = self.recorder.elapsed();
                    ui.horizontal(|ui| {
                        let red = Color32::from_rgb(235, 72, 72);
                        let pulse = (ui.input(|i| i.time) * 3.0).sin() * 0.5 + 0.5;
                        ui.label(RichText::new("●").size(16.0).color(red.gamma_multiply(0.5 + 0.5 * pulse as f32)));
                        ui.label(RichText::new(format!("Recording  {:.0}:{:02}", (t / 60.0).floor(), (t % 60.0) as u32)).font(theme::semibold(15.0)).color(theme::TEXT));
                        ui.label(theme::faint(format!("(stops by itself at {MAX_SECONDS:.0} s)")));
                    });
                    self.level_meter(ui);
                    ui.add_space(6.0);
                    if theme::record_button(ui, "Stop", true, true).clicked() {
                        self.recorder_tick(true);
                    }
                }
                _ => {
                    if theme::record_button(ui, "Start recording", false, !busy).clicked() {
                        self.player.stop();
                        self.recorder.start_recording();
                    }
                }
            }
            if let Some(e) = &self.recorder.error {
                ui.add_space(4.0);
                ui.label(RichText::new(e).color(theme::ERR));
            }
        });
    }

    fn level_meter(&mut self, ui: &mut egui::Ui) {
        let (level, clip) = self.recorder.meter();
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width().min(420.0), 10.0), egui::Sense::hover());
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(5), theme::RAISED);
        let mut fill = rect;
        fill.set_width(rect.width() * level);
        let color = if clip || level > 0.95 {
            theme::ERR
        } else if level > 0.8 {
            theme::WARN
        } else {
            theme::OK
        };
        p.rect_filled(fill, CornerRadius::same(5), color);
        // target zone: -24 .. -6 dB
        let x0 = rect.left() + rect.width() * (36.0 / 60.0);
        let x1 = rect.left() + rect.width() * (54.0 / 60.0);
        p.line_segment([egui::pos2(x0, rect.bottom() + 2.0), egui::pos2(x1, rect.bottom() + 2.0)], Stroke::new(2.0, theme::FAINT));
        ui.add_space(4.0);
        ui.label(theme::faint(if clip { "Too loud! Move back from the mic." } else { "Aim for your voice peaks to reach the marked zone." }));
    }

    fn pick_new_voice_file(&mut self) {
        if let Some(p) = rfd::FileDialog::new().add_filter("Audio", AUDIO_EXTS).pick_file() {
            self.new_voice.error = None;
            match vs_audio::load_audio(&p) {
                Ok(w) => {
                    if self.new_voice.name.is_empty() {
                        self.new_voice.name =
                            p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                    }
                    self.new_voice.new_recording();
                    let wf = Waveform::new(&w.samples, w.sample_rate);
                    self.new_voice.sel = (0.0, wf.seconds);
                    self.new_voice.preview = Some((w, wf));
                    self.new_voice.file = Some(p);
                    self.new_voice.recorded = false;
                    self.new_voice.report = None;
                    self.new_voice.rec_open = false;
                    self.recorder.cancel();
                    self.write_if_empty();
                }
                Err(e) => self.new_voice.error = Some(e.to_string()),
            }
        }
    }

    fn save_new_voice(&mut self) {
        let (a, b) = self.new_voice.sel;
        let file = self.new_voice.file.clone();
        let created = match (&self.new_voice.preview, &file) {
            (Some((w, wf)), f) if f.is_none() || a > 0.05 || b < wf.seconds - 0.05 => {
                let rate = w.sample_rate as f32;
                let s0 = ((a * rate) as usize).min(w.samples.len());
                let s1 = ((b * rate) as usize).clamp(s0, w.samples.len());
                storage::new_voice_from_samples(&self.new_voice.name, &self.new_voice.transcript, &w.samples[s0..s1], w.sample_rate)
            }
            (_, Some(file)) => storage::new_voice(&self.new_voice.name, &self.new_voice.transcript, file),
            _ => return,
        };
        match created {
            Ok(mut v) => {
                v.language = self.new_voice.language.clone();
                v.gender = self.new_voice.gender.clone();
                let _ = storage::save_voice(&v);
                if let Some(c) = self.new_voice.cover.clone() {
                    if let Err(e) = storage::set_cover(&mut v, &c) {
                        self.set_status(format!("The voice was saved, but not its picture: {e}"), true);
                    }
                }
                self.player.stop();
                self.voice_id = Some(v.id.clone());
                self.voices_sel = Some(v.id.clone());
                self.mode = Mode::MyVoice;
                if self.ready() {
                    self.prepare_voice(&v, false);
                }
                self.voices.push(v);
                self.voices.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
                self.new_voice = NewVoice::default();
            }
            Err(e) => self.new_voice.error = Some(e.to_string()),
        }
    }

    // ------------------------------------------------------------ settings

    fn settings_center(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            Self::panel_header(ui, "⚙", "Settings");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| self.model_chip(ui));
        });
        ui.add_space(18.0);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.set_max_width(ui.available_width().min(760.0));
            theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(theme::title("Speech engine"));
                ui.label(theme::faint("Only one engine is loaded at a time. Voices are prepared again for each engine the first time."));
                ui.add_space(8.0);
                let current = self.engine();
                let idle = self.idle();
                let mut pick = None;
                ui.horizontal_wrapped(|ui| {
                    for (k, sub) in [
                        (EngineKind::OmniVoice, "600+ languages, fast"),
                        (EngineKind::VoxCpm, "30 languages incl. Indonesian, 48 kHz, most natural"),
                    ] {
                        let mut job = egui::text::LayoutJob::default();
                        job.append(k.name(), 0.0, egui::TextFormat::simple(theme::semibold(15.0), theme::TEXT));
                        job.append(&format!("\n{sub}"), 0.0, egui::TextFormat::simple(egui::FontId::proportional(12.5), theme::MUTED));
                        if ui.add_enabled(idle, egui::Button::selectable(k == current, job).min_size(Vec2::new(250.0, 48.0))).clicked() {
                            pick = Some(k);
                        }
                    }
                });
                if let Some(k) = pick {
                    self.set_engine(k);
                }
            });
            ui.add_space(12.0);
            self.model_cards(ui);
            theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(theme::title("Processor"));
                ui.add_space(6.0);
                if vs_device::GPU_BUILD {
                    let mut gpu = !self.settings.force_cpu;
                    if ui.checkbox(&mut gpu, if cfg!(feature = "metal") { "Use the Mac's GPU (much faster)" } else { "Use the NVIDIA GPU (much faster)" }).changed() {
                        self.settings.force_cpu = !gpu;
                        self.settings.save();
                        self.unload_speech();
                    }
                    if let Some(why) = vs_device::gpu_missing() {
                        ui.label(theme::muted(format!("Running on the CPU for now: {why}.")));
                    }
                } else {
                    ui.label(theme::muted(
                        if cfg!(target_os = "macos") {
                            "This build runs on the CPU only. Build the GPU version with build-mac.sh (see the README)."
                        } else {
                            "This build runs on the CPU only. Build the GPU version with build-gpu.ps1 (see the README)."
                        },
                    ));
                }
            });
            ui.add_space(12.0);
            theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(theme::title("Data folder"));
                ui.label(theme::faint("Your voices and settings are kept here."));
                ui.add_space(6.0);
                ui.label(RichText::new(storage::data_dir().display().to_string()).monospace().color(theme::MUTED));
            });
            ui.add_space(12.0);
            theme::card().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    theme::logo(ui, 22.0);
                    ui.label(theme::title(&format!("{} {}", brand::NAME, env!("CARGO_PKG_VERSION"))));
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(theme::muted("Based on"));
                    ui.hyperlink_to(brand::ORIGIN, brand::ORIGIN_URL);
                    ui.label(theme::muted("and other open projects listed in NOTICE.md. Not an official VoiceStudio app."));
                });
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(theme::muted("Free software under the"));
                    ui.hyperlink_to("GNU AGPL, version 3 or later", "https://www.gnu.org/licenses/agpl-3.0.html");
                    ui.label(theme::muted("·"));
                    ui.hyperlink_to("Source code", brand::SOURCE_URL);
                });
            });
            ui.add_space(12.0);
            self.status_toast(ui);
        });
    }
}

/// Searchable language list. Returns true when the choice changed.
/// The list stays open while typing in its search box; picking a language
/// (click, or Enter for the first match) closes it.
fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn verdict_color(v: crate::recorder::Verdict) -> Color32 {
    match v {
        crate::recorder::Verdict::Good => theme::OK,
        crate::recorder::Verdict::Warn => theme::WARN,
        crate::recorder::Verdict::Bad => theme::ERR,
    }
}

/// A large clickable choice tile.
fn drop_choice(ui: &mut egui::Ui, width: f32, title: &str, sub: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 86.0), egui::Sense::click());
    let hover = resp.hovered();
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(12), if hover { theme::RAISED } else { theme::INPUT });
    p.rect_stroke(rect, CornerRadius::same(12), Stroke::new(1.0, if hover { theme::ACCENT } else { theme::BORDER }), egui::StrokeKind::Inside);
    p.text(rect.center() - Vec2::new(0.0, 10.0), egui::Align2::CENTER_CENTER, title, theme::semibold(15.0), theme::TEXT);
    p.text(rect.center() + Vec2::new(0.0, 14.0), egui::Align2::CENTER_CENTER, sub, egui::FontId::proportional(12.5), theme::FAINT);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

fn language_combo(ui: &mut egui::Ui, id: &str, current: &mut String, filter: &mut String, languages: &[(String, String)]) -> bool {
    let mut chosen: Option<String> = None;
    let shown = if current.is_empty() { "Not set" } else { current.as_str() };
    egui::ComboBox::from_id_salt(id)
        .selected_text(RichText::new(format!("文A  {shown}")).color(theme::TEXT))
        .width(190.0)
        .height(360.0)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show_ui(ui, |ui| {
            let search = ui.add(
                egui::TextEdit::singleline(filter).hint_text("Search 646 languages…").desired_width(220.0),
            );
            // type straight away when the list opens
            if !search.has_focus() {
                search.request_focus();
            }
            let f = filter.trim().to_lowercase();
            let mut first = None;
            egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                for (code, name) in languages {
                    if !f.is_empty() && !name.to_lowercase().contains(&f) && !code.starts_with(&f) {
                        continue;
                    }
                    first.get_or_insert_with(|| name.clone());
                    if ui.selectable_label(name == current, format!("{name}  ({code})")).clicked() {
                        chosen = Some(name.clone());
                    }
                }
                if first.is_none() {
                    ui.label(theme::faint("No language matches."));
                }
            });
            if chosen.is_none() && ui.input(|i| i.key_pressed(Key::Enter)) {
                chosen = first;
            }
            if chosen.is_some() {
                filter.clear();
                ui.close();
            }
        });
    match chosen {
        Some(n) if n != *current => {
            *current = n;
            true
        }
        _ => false,
    }
}

fn pct(v: f32) -> String {
    let p = ((v - 1.0) * 100.0).round() as i32;
    if p > 0 {
        format!("+{p}%")
    } else {
        format!("{p}%")
    }
}

/// The Delivery controls. `pauses` shows silence before/after, `acting` the
/// acting presets. Returns true when anything changed.
fn delivery_ui(ui: &mut egui::Ui, id: &str, d: &mut Delivery, pauses: bool, acting: bool) -> bool {
    let mut changed = false;
    theme::section(ui, "DELIVERY");
    ui.spacing_mut().item_spacing.y = 6.0;
    changed |= theme::pill_slider(ui, "Speed", &mut d.speed, 0.6..=1.6, 1.0, 0.05, pct).changed();
    changed |= theme::pill_slider(ui, "Pitch", &mut d.pitch, -6.0..=6.0, 0.0, 0.5, |v| {
        if v.abs() < 0.01 {
            "0 st".into()
        } else {
            format!("{v:+.1} st")
        }
    })
    .on_hover_text("Semitones, changed after generation — no need to regenerate")
    .changed();
    changed |= theme::pill_slider(ui, "Volume", &mut d.volume, 0.0..=2.0, 1.0, 0.05, |v| format!("{:.0}%", v * 100.0)).changed();
    if pauses {
        theme::section(ui, "PAUSES");
        ui.columns(2, |cols| {
            for (col, (label, v)) in cols.iter_mut().zip([("Before", &mut d.pause_before), ("After", &mut d.pause_after)]) {
                col.label(theme::faint(label));
                changed |= col
                    .add(egui::DragValue::new(v).range(0.0..=10.0).speed(0.05).fixed_decimals(1).suffix(" s"))
                    .changed();
            }
        });
    }
    theme::section(ui, "ACCENT");
    let shown = if d.accent.is_empty() { "Auto".to_string() } else { cap(&d.accent) };
    egui::ComboBox::from_id_salt((id, "accent")).selected_text(shown).width(ui.available_width() - 8.0).show_ui(ui, |ui| {
        changed |= ui.selectable_value(&mut d.accent, String::new(), "Auto").changed();
        for a in voice_design::ACCENTS {
            changed |= ui.selectable_value(&mut d.accent, a.to_string(), cap(a)).changed();
        }
    });
    ui.label(theme::faint("Accents are for English text."));
    egui::CollapsingHeader::new(RichText::new("ADVANCED").size(12.0).color(theme::MUTED).strong())
        .id_salt((id, "advanced"))
        .default_open(true)
        .show(ui, |ui| {
            ui.label(theme::faint("Effect"));
            egui::ComboBox::from_id_salt((id, "effect")).selected_text(d.effect.clone()).width(ui.available_width() - 8.0).show_ui(ui, |ui| {
                for e in vs_audio::fx::EFFECTS {
                    changed |= ui.selectable_value(&mut d.effect, e.to_string(), *e).changed();
                }
            });
            if acting {
                ui.add_space(4.0);
                ui.label(theme::faint("Acting"));
                egui::ComboBox::from_id_salt((id, "acting")).selected_text(d.acting.clone()).width(ui.available_width() - 8.0).height(400.0).show_ui(ui, |ui| {
                    for (label, _, _, hint) in delivery::ACTING {
                        changed |= ui.selectable_value(&mut d.acting, label.to_string(), *label).on_hover_text(*hint).changed();
                    }
                });
                if let Some((_, _, _, hint)) = delivery::ACTING.iter().find(|a| a.0 == d.acting).filter(|a| a.0 != "None") {
                    ui.label(theme::faint(*hint));
                }
            }
            ui.add_space(6.0);
            changed |= theme::pill_slider(ui, "Expressiveness", &mut d.expressiveness, 0.0..=2.0, 1.0, 0.05, |v| format!("{:.0}%", v * 100.0))
                .on_hover_text("Lower is flatter and steadier, higher is livelier and more varied")
                .changed();
            if ui.add(egui::Button::new(RichText::new("Reset delivery").size(12.5).color(theme::MUTED)).frame(false)).clicked() {
                let keep = (d.pause_before, d.pause_after);
                *d = Delivery::default();
                if !pauses {
                    (d.pause_before, d.pause_after) = keep;
                }
                changed = true;
            }
        });
    changed
}

fn cap(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

/// Female / Male / Non-binary / Not set. Returns true when it changed.
fn gender_picker(ui: &mut egui::Ui, id: &str, current: &mut String) -> bool {
    let before = current.clone();
    let shown = if current.is_empty() { "Not set".to_string() } else { current.clone() };
    egui::ComboBox::from_id_salt(id).selected_text(shown).width(190.0).show_ui(ui, |ui| {
        ui.selectable_value(current, String::new(), "Not set");
        for g in storage::GENDERS {
            ui.selectable_value(current, g.to_string(), *g);
        }
    });
    *current != before
}

/// `VSRS_PICTURE=file.png` and `VSRS_PICTURE_AFTER=seconds`: the app saves a
/// picture of its own window and closes.
#[cfg(debug_assertions)]
fn picture_of_itself(ctx: &egui::Context) {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    static ASKED: std::sync::Once = std::sync::Once::new();
    let Ok(file) = std::env::var("VSRS_PICTURE") else { return };
    let after = std::env::var("VSRS_PICTURE_AFTER").ok().and_then(|s| s.parse().ok()).unwrap_or(2.0);
    ctx.request_repaint_after(Duration::from_millis(100));
    if let Some(zoom) = std::env::var("VSRS_PICTURE_ZOOM").ok().and_then(|z| z.parse().ok()) {
        ctx.set_zoom_factor(zoom);
    }
    if START.get_or_init(Instant::now).elapsed().as_secs_f32() > after {
        ASKED.call_once(|| {
            let ctx2 = ctx.clone();
            ctx.request_screenshot(move |s| {
                let px = s.pixels().iter().flat_map(|p| [p.r(), p.g(), p.b()]).collect();
                let img = image::RgbImage::from_raw(s.width() as u32, s.height() as u32, px).expect("size matches");
                img.save(file).expect("saving the picture");
                ctx2.send_viewport_cmd(egui::ViewportCommand::Close);
                ctx2.request_repaint();
            });
        });
    }
}

fn panel_frame(fill: Color32, margin: i8) -> egui::Frame {
    egui::Frame::new().fill(fill).inner_margin(Margin::same(margin))
}

impl eframe::App for VsApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_events();
        self.book_tick();
        self.sfx_tick();
        self.transcript_tick();
        self.music_tick();
        self.composer_tick();
        self.recorder_tick(false);
        self.models_tick();
        #[cfg(debug_assertions)]
        picture_of_itself(ui.ctx());
        if self.recorder.busy() {
            ui.ctx().request_repaint();
        }
        if matches!(self.model, ModelState::Loading(_))
            || self.player.is_playing()
            || !self.idle()
            || self.book.importing.is_some()
            || self.sfx.busy.is_some()
            || matches!(self.sfx.model, sfx_ui::SfxModel::Loading(_))
            || self.composer_playing()
            || self.book.dirty.is_some()
            || self.book_busy()
            || self.models.busy()
        {
            ui.ctx().request_repaint_after(Duration::from_millis(if self.player.is_playing() { 33 } else { 250 }));
        }

        egui::Panel::left("rail")
            .exact_size(64.0)
            .resizable(false)
            .show_separator_line(false)
            .frame(panel_frame(theme::RAIL, 0).stroke(Stroke::new(1.0, theme::BORDER)))
            .show(ui, |ui| self.rail(ui));

        if self.tab != Tab::Settings {
            egui::Panel::left("list")
                .exact_size(260.0)
                .resizable(false)
                .show_separator_line(false)
                .frame(panel_frame(theme::SIDEBAR, 16).stroke(Stroke::new(1.0, theme::BORDER)))
                .show(ui, |ui| match self.tab {
                    Tab::Speak => self.studio_list(ui),
                    Tab::Book => self.book_list(ui),
                    Tab::Sfx => self.sfx_list(ui),
                    Tab::Music => self.music_list(ui),
                    Tab::Composer => self.composer_list(ui),
                    _ => self.voices_list(ui),
                });
        }
        if matches!(self.tab, Tab::Sfx | Tab::Music | Tab::Composer) {
            egui::Panel::right(match self.tab {
                Tab::Sfx => "sfx_details",
                Tab::Music => "music_details",
                _ => "comp_details",
            })
                .default_size(320.0)
                .size_range(280.0..=440.0)
                .resizable(true)
                .show_separator_line(false)
                .frame(panel_frame(theme::SIDEBAR, 18).stroke(Stroke::new(1.0, theme::BORDER)))
                .show(ui, |ui| match self.tab {
                    Tab::Sfx => self.sfx_details(ui),
                    Tab::Music => self.music_details(ui),
                    _ => self.composer_details(ui),
                });
        }
        if self.tab == Tab::Book {
            egui::Panel::right("book_details")
                .default_size(330.0)
                .size_range(280.0..=460.0)
                .resizable(true)
                .show_separator_line(false)
                .frame(panel_frame(theme::SIDEBAR, 18).stroke(Stroke::new(1.0, theme::BORDER)))
                .show(ui, |ui| self.book_details(ui));
        }
        if self.tab == Tab::Speak {
            egui::Panel::right("details")
                .default_size(330.0)
                .size_range(280.0..=460.0)
                .resizable(true)
                .show_separator_line(false)
                .frame(panel_frame(theme::SIDEBAR, 18).stroke(Stroke::new(1.0, theme::BORDER)))
                .show(ui, |ui| self.studio_details(ui));
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::CANVAS).inner_margin(Margin::symmetric(28, 18)))
            .show(ui, |ui| match self.tab {
                Tab::Speak => self.studio_center(ui),
                Tab::Voices => self.voices_center(ui),
                Tab::Book => self.book_center(ui),
                Tab::Sfx => self.sfx_center(ui),
                Tab::Music => self.music_center(ui),
                Tab::Composer => self.composer_center(ui),
                Tab::Settings => self.settings_center(ui),
            });
    }
}
