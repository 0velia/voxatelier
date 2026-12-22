//! Sound effects: a background thread for the MOSS-SoundEffect model and the
//! library of generated sounds.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vs_sfx::{SfxRequest, SoundEffects};

use crate::storage::data_dir;

pub enum SfxJob {
    Load { dir: PathBuf, gpu: bool },
    Generate { request: SfxRequest },
    Unload,
}

pub enum SfxEvent {
    Loaded { device: String, took: f32 },
    LoadFailed(String),
    Progress(f32),
    Generated { request: SfxRequest, samples: Vec<f32>, rate: u32, took: f32 },
    Failed(String),
    Cancelled,
}

pub struct SfxWorker {
    jobs: Sender<SfxJob>,
    pub events: Receiver<SfxEvent>,
    pub cancel: Arc<AtomicBool>,
}

impl SfxWorker {
    pub fn start(ctx: eframe::egui::Context) -> Self {
        let (jobs, rx) = channel::<SfxJob>();
        let (tx, events) = channel::<SfxEvent>();
        let cancel = Arc::new(AtomicBool::new(false));
        let c2 = cancel.clone();
        std::thread::Builder::new()
            .name("sfx-worker".into())
            .spawn(move || run(rx, tx, c2, ctx))
            .expect("start sfx thread");
        Self { jobs, events, cancel }
    }

    pub fn send(&self, job: SfxJob) {
        self.cancel.store(false, Ordering::SeqCst);
        let _ = self.jobs.send(job);
    }
}

fn run(jobs: Receiver<SfxJob>, tx: Sender<SfxEvent>, cancel: Arc<AtomicBool>, ctx: eframe::egui::Context) {
    let mut model: Option<SoundEffects> = None;
    let send = |e: SfxEvent| {
        let _ = tx.send(e);
        ctx.request_repaint();
    };
    while let Ok(job) = jobs.recv() {
        let _pool = vs_device::Pool::new();
        match job {
            SfxJob::Load { dir, gpu } => {
                {
                    let _pool = vs_device::Pool::new();
                    model = None;
                }
                vs_device::release_memory();
                let t0 = Instant::now();
                let vs_device::Backend { device, dtype, name } = vs_device::pick(gpu);
                match SoundEffects::load(&dir, &device, dtype) {
                    Ok(m) => {
                        model = Some(m);
                        send(SfxEvent::Loaded { device: name.into(), took: t0.elapsed().as_secs_f32() });
                    }
                    Err(e) => send(SfxEvent::LoadFailed(e.to_string())),
                }
            }
            SfxJob::Unload => {
                {
                    let _pool = vs_device::Pool::new();
                    model = None;
                }
                vs_device::release_memory();
            }
            SfxJob::Generate { request } => {
                let Some(m) = model.as_mut() else {
                    send(SfxEvent::Failed("the sound effect model is not loaded".into()));
                    continue;
                };
                let t0 = Instant::now();
                let rate = m.sample_rate();
                let res = m.generate(&request, &mut |i, n| {
                    let _ = tx.send(SfxEvent::Progress(i as f32 / n.max(1) as f32));
                    ctx.request_repaint();
                    !cancel.load(Ordering::SeqCst)
                });
                match res {
                    Ok(samples) => send(SfxEvent::Generated { request, samples, rate, took: t0.elapsed().as_secs_f32() }),
                    Err(vs_sfx::Error::Cancelled) => send(SfxEvent::Cancelled),
                    Err(e) => send(SfxEvent::Failed(e.to_string())),
                }
            }
        }
    }
}

// ------------------------------------------------------------ model folder

/// Look for MOSS-SoundEffect v2 in the usual places.
pub fn find_model_dir() -> Option<PathBuf> {
    let mut c: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("VSRS_SFX_MODEL") {
        c.push(PathBuf::from(p));
    }
    c.extend(vs_device::model_dirs("MOSS-SoundEffect-v2.0"));
    let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
    let hub = PathBuf::from(&home).join(".cache/huggingface/hub/models--OpenMOSS-Team--MOSS-SoundEffect-v2.0/snapshots");
    if let Ok(r) = std::fs::read_dir(&hub) {
        c.extend(r.flatten().map(|e| e.path()));
    }
    c.into_iter().find(|p| vs_sfx::is_model_dir(p))
}

// ------------------------------------------------------------ library

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SfxItem {
    pub id: String,
    pub name: String,
    pub prompt: String,
    pub seconds: f32,
    pub steps: usize,
    pub cfg: f32,
    pub seed: u64,
    pub created: u64,
    pub file: String,
}

impl SfxItem {
    pub fn path(&self) -> PathBuf {
        library_dir().join(&self.file)
    }
}

pub fn library_dir() -> PathBuf {
    data_dir().join("sfx")
}

fn index_path() -> PathBuf {
    library_dir().join("library.json")
}

pub fn load_library() -> Vec<SfxItem> {
    std::fs::read_to_string(index_path())
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<SfxItem>>(&s).ok())
        .map(|v| v.into_iter().filter(|i| i.path().is_file()).collect())
        .unwrap_or_default()
}

pub fn save_library(items: &[SfxItem]) -> std::io::Result<()> {
    std::fs::create_dir_all(library_dir())?;
    let tmp = library_dir().join("library.json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(items).map_err(std::io::Error::other)?)?;
    std::fs::rename(tmp, index_path())
}

/// A short name from the prompt: its first few words.
pub fn name_from_prompt(p: &str) -> String {
    let first = p.split(['.', ',', ';']).next().unwrap_or(p).trim();
    let words: Vec<&str> = first.split_whitespace().take(7).collect();
    let mut s = words.join(" ");
    if let Some(c) = s.get(..1) {
        s = c.to_uppercase() + &s[1..];
    }
    if s.is_empty() { "Sound".into() } else { s }
}

/// Store a generated sound in the library.
pub fn add_to_library(items: &mut Vec<SfxItem>, req: &SfxRequest, samples: &[f32], rate: u32) -> Result<SfxItem, String> {
    std::fs::create_dir_all(library_dir()).map_err(|e| e.to_string())?;
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let id = format!("s{now}");
    let file = format!("{id}.wav");
    vs_audio::write_wav_f32(library_dir().join(&file), samples, rate).map_err(|e| e.to_string())?;
    let item = SfxItem {
        id,
        name: name_from_prompt(&req.prompt),
        prompt: req.prompt.clone(),
        seconds: samples.len() as f32 / rate as f32,
        steps: req.steps,
        cfg: req.cfg_scale,
        seed: req.seed,
        created: (now / 1000) as u64,
        file,
    };
    items.insert(0, item.clone());
    save_library(items).map_err(|e| e.to_string())?;
    Ok(item)
}

pub fn delete_item(items: &mut Vec<SfxItem>, id: &str) {
    if let Some(i) = items.iter().position(|x| x.id == id) {
        let _ = std::fs::remove_file(items[i].path());
        items.remove(i);
        let _ = save_library(items);
    }
}

/// Examples shown as chips under the prompt.
pub const EXAMPLES: &[&str] = &[
    "Heavy rain falling on a tin roof, with distant thunder.",
    "Footsteps on a creaky wooden floor, slow and careful.",
    "An old wooden door creaking open slowly.",
    "A busy café: people murmuring, cups clinking, an espresso machine hissing.",
    "Ocean waves breaking gently on a sandy beach.",
    "A campfire crackling at night with crickets chirping.",
    "Birds singing in a forest at dawn.",
    "A sword being drawn from its sheath.",
    "Wind howling through a narrow mountain pass.",
    "A train passing by on the tracks, horn in the distance.",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(name_from_prompt("heavy rain falling on a tin roof, with distant thunder."), "Heavy rain falling on a tin roof");
        assert_eq!(name_from_prompt("  "), "Sound");
    }
}
