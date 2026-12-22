//! Music: a background thread for the ACE-Step 1.5 model and the library of
//! generated songs (stereo WAV files).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vs_music::{Music, MusicRequest};

use crate::storage::data_dir;

pub enum MusicJob {
    Load { dir: PathBuf, gpu: bool },
    Generate { request: MusicRequest },
    Unload,
}

pub enum MusicEvent {
    Loaded { device: String, took: f32 },
    LoadFailed(String),
    Progress(f32),
    Generated { request: MusicRequest, channels: Vec<Vec<f32>>, rate: u32, took: f32 },
    Failed(String),
    Cancelled,
}

pub struct MusicWorker {
    jobs: Sender<MusicJob>,
    pub events: Receiver<MusicEvent>,
    pub cancel: Arc<AtomicBool>,
}

impl MusicWorker {
    pub fn start(ctx: eframe::egui::Context) -> Self {
        let (jobs, rx) = channel::<MusicJob>();
        let (tx, events) = channel::<MusicEvent>();
        let cancel = Arc::new(AtomicBool::new(false));
        let c2 = cancel.clone();
        std::thread::Builder::new()
            .name("music-worker".into())
            .spawn(move || run(rx, tx, c2, ctx))
            .expect("start music thread");
        Self { jobs, events, cancel }
    }

    pub fn send(&self, job: MusicJob) {
        self.cancel.store(false, Ordering::SeqCst);
        let _ = self.jobs.send(job);
    }
}

fn run(jobs: Receiver<MusicJob>, tx: Sender<MusicEvent>, cancel: Arc<AtomicBool>, ctx: eframe::egui::Context) {
    let mut model: Option<Music> = None;
    let send = |e: MusicEvent| {
        let _ = tx.send(e);
        ctx.request_repaint();
    };
    while let Ok(job) = jobs.recv() {
        let _pool = vs_device::Pool::new();
        match job {
            MusicJob::Load { dir, gpu } => {
                {
                    let _pool = vs_device::Pool::new();
                    model = None;
                }
                vs_device::release_memory();
                let t0 = Instant::now();
                let vs_device::Backend { device, dtype, name } = vs_device::pick(gpu);
                match Music::load(&dir, &device, dtype) {
                    Ok(m) => {
                        model = Some(m);
                        send(MusicEvent::Loaded { device: name.into(), took: t0.elapsed().as_secs_f32() });
                    }
                    Err(e) => send(MusicEvent::LoadFailed(e.to_string())),
                }
            }
            MusicJob::Unload => {
                {
                    let _pool = vs_device::Pool::new();
                    model = None;
                }
                vs_device::release_memory();
            }
            MusicJob::Generate { request } => {
                let Some(m) = model.as_mut() else {
                    send(MusicEvent::Failed("the music model is not loaded".into()));
                    continue;
                };
                let t0 = Instant::now();
                let rate = m.sample_rate();
                let mut request = request;
                let planned = request.planner;
                let res = m.generate(&mut request, &mut |stage, i, n| {
                    let f = i as f32 / n.max(1) as f32;
                    // planning ~55% of the time when on; the 8 steps ~70% of the rest; decoding last
                    let p = match (stage, planned) {
                        (vs_music::Stage::PlannerLoad, _) => 0.02,
                        (vs_music::Stage::Planning, _) => 0.05 + 0.5 * f,
                        (vs_music::Stage::Music, true) => 0.55 + 0.3 * f,
                        (vs_music::Stage::Music, false) => 0.7 * f,
                    };
                    let _ = tx.send(MusicEvent::Progress(p));
                    ctx.request_repaint();
                    !cancel.load(Ordering::SeqCst)
                });
                match res {
                    Ok(channels) => send(MusicEvent::Generated { request, channels, rate, took: t0.elapsed().as_secs_f32() }),
                    Err(vs_music::Error::Cancelled) => send(MusicEvent::Cancelled),
                    Err(e) => send(MusicEvent::Failed(e.to_string())),
                }
            }
        }
    }
}

// ------------------------------------------------------------ library

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MusicItem {
    pub id: String,
    pub name: String,
    pub caption: String,
    #[serde(default)]
    pub lyrics: String,
    #[serde(default)]
    pub language: String,
    pub seconds: f32,
    #[serde(default)]
    pub bpm: Option<u32>,
    #[serde(default)]
    pub key: Option<String>,
    pub seed: u64,
    pub created: u64,
    pub file: String,
}

impl MusicItem {
    pub fn path(&self) -> PathBuf {
        library_dir().join(&self.file)
    }
}

pub fn library_dir() -> PathBuf {
    data_dir().join("music")
}

fn index_path() -> PathBuf {
    library_dir().join("library.json")
}

pub fn load_library() -> Vec<MusicItem> {
    std::fs::read_to_string(index_path())
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<MusicItem>>(&s).ok())
        .map(|v| v.into_iter().filter(|i| i.path().is_file()).collect())
        .unwrap_or_default()
}

pub fn save_library(items: &[MusicItem]) -> std::io::Result<()> {
    std::fs::create_dir_all(library_dir())?;
    let tmp = library_dir().join("library.json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(items).map_err(std::io::Error::other)?)?;
    std::fs::rename(tmp, index_path())
}

/// Interleaved 16-bit PCM WAV with any number of channels.
pub fn write_wav_multi(path: &Path, ch: &[Vec<f32>], rate: u32) -> std::io::Result<()> {
    use std::io::Write;
    let n = ch.iter().map(|c| c.len()).min().unwrap_or(0);
    let c = ch.len().max(1) as u16;
    let data = (n * c as usize * 2) as u32;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&c.to_le_bytes())?;
    f.write_all(&rate.to_le_bytes())?;
    f.write_all(&(rate * c as u32 * 2).to_le_bytes())?;
    f.write_all(&(c * 2).to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data.to_le_bytes())?;
    for i in 0..n {
        for chn in ch {
            f.write_all(&((chn[i].clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())?;
        }
    }
    f.flush()
}

/// Mono mix for the waveform, the player and the composer.
pub fn mono(ch: &[Vec<f32>]) -> Vec<f32> {
    let n = ch.iter().map(|c| c.len()).min().unwrap_or(0);
    (0..n).map(|i| ch.iter().map(|c| c[i]).sum::<f32>() / ch.len() as f32).collect()
}

pub fn add_to_library(items: &mut Vec<MusicItem>, req: &MusicRequest, ch: &[Vec<f32>], rate: u32) -> Result<MusicItem, String> {
    std::fs::create_dir_all(library_dir()).map_err(|e| e.to_string())?;
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let id = format!("m{now}");
    let file = format!("{id}.wav");
    write_wav_multi(&library_dir().join(&file), ch, rate).map_err(|e| e.to_string())?;
    let item = MusicItem {
        id,
        name: crate::sfx::name_from_prompt(&req.caption),
        caption: req.caption.clone(),
        lyrics: req.lyrics.clone(),
        language: req.language.clone(),
        seconds: ch.first().map(|c| c.len()).unwrap_or(0) as f32 / rate as f32,
        bpm: req.bpm,
        key: req.key.clone(),
        seed: req.seed,
        created: (now / 1000) as u64,
        file,
    };
    items.insert(0, item.clone());
    save_library(items).map_err(|e| e.to_string())?;
    Ok(item)
}

pub fn delete_item(items: &mut Vec<MusicItem>, id: &str) {
    if let Some(i) = items.iter().position(|x| x.id == id) {
        let _ = std::fs::remove_file(items[i].path());
        items.remove(i);
        let _ = save_library(items);
    }
}

/// Style ideas shown as chips.
pub const EXAMPLES: &[&str] = &[
    "calm lo-fi hip hop with warm piano, soft vinyl crackle and a relaxed drum groove",
    "epic orchestral fantasy theme, soaring strings, choir and big taiko drums",
    "gentle acoustic guitar ballad, warm and intimate, light percussion",
    "dark ambient soundscape, slow evolving pads, distant metallic textures",
    "upbeat Japanese anime opening, energetic pop rock, bright synths",
    "melancholic solo piano, slow tempo, soft and emotional",
    "cozy café jazz trio, brushed drums, upright bass, mellow piano",
    "tense cinematic suspense music, low strings, ticking percussion",
];

/// Vocal languages offered (code, name).
pub const LANGUAGES: &[(&str, &str)] = &[
    ("unknown", "Auto"),
    ("id", "Indonesian"),
    ("en", "English"),
    ("ja", "Japanese"),
    ("zh", "Chinese"),
    ("ko", "Korean"),
    ("ms", "Malay"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese"),
    ("it", "Italian"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
];

pub const KEYS: &[&str] = &[
    "C major", "C minor", "D major", "D minor", "E major", "E minor", "F major", "F minor", "G major", "G minor", "A major",
    "A minor", "B major", "B minor", "Bb major", "Eb major", "F# minor", "C# minor",
];
