//! Settings, the saved-voice library and model discovery.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use vs_engine::VoicePrompt;

use crate::brand::{DATA_FOLDERS, PORTABLE_FOLDERS};

fn env(k: &str) -> Option<PathBuf> {
    std::env::var_os(k).filter(|d| !d.is_empty()).map(PathBuf::from)
}

/// `VSRS_DATA_DIR` if set. On a Mac, a `voxatelier-data` folder next to the app
/// or in any folder above it (so everything can stay on an external drive). Else
/// the user's own folder: `%APPDATA%\voxatelier` on Windows,
/// `~/Library/Application Support/voxatelier` on a Mac. A folder of an earlier
/// version, under its old name, stays in use where it is.
pub fn data_dir() -> PathBuf {
    if cfg!(test) {
        // tests never touch the user's own data
        return std::env::temp_dir().join(format!("voxatelier-tests-{}", std::process::id()));
    }
    if let Some(d) = env("VSRS_DATA_DIR") {
        return d;
    }
    if cfg!(target_os = "macos") {
        let exe = std::env::current_exe().unwrap_or_default();
        if let Some(d) = exe.ancestors().skip(1).find_map(portable_data) {
            return d;
        }
    }
    in_use(user_data_dirs(std::env::consts::OS, env("APPDATA"), env("HOME")))
}

fn portable_data(beside: &Path) -> Option<PathBuf> {
    let dirs = PORTABLE_FOLDERS.map(|n| beside.join(n));
    dirs.iter().any(|d| d.is_dir()).then(|| in_use(dirs.into()))
}

/// Where the user's data can be, the current place first, then older ones.
fn user_data_dirs(os: &str, appdata: Option<PathBuf>, home: Option<PathBuf>) -> Vec<PathBuf> {
    if let Some(a) = appdata.filter(|_| os == "windows") {
        return DATA_FOLDERS.iter().map(|n| a.join(n)).collect();
    }
    let home = home.unwrap_or_else(|| PathBuf::from("."));
    let mut dirs = Vec::new();
    if os == "macos" {
        dirs.extend(DATA_FOLDERS.iter().map(|n| home.join("Library/Application Support").join(n)));
    }
    dirs.extend(DATA_FOLDERS.iter().map(|n| home.join(".config").join(n.to_lowercase())));
    dirs
}

/// The first of `dirs` that has something in it, or the first one if none has.
fn in_use(dirs: Vec<PathBuf>) -> PathBuf {
    let used = |d: &&PathBuf| std::fs::read_dir(d).is_ok_and(|mut r| r.next().is_some());
    dirs.iter().find(used).unwrap_or(&dirs[0]).clone()
}

/// The folder new models are downloaded to when none has been chosen:
/// `VSRS_MODELS_DIR`, `models` beside the data folder the app was set up with, a
/// `models` folder above the app that already holds one of them, or else the
/// user's own folder (LocalAppData on Windows, Application Support on a Mac).
pub fn default_models_dir() -> PathBuf {
    if let Some(d) = env("VSRS_MODELS_DIR").or_else(|| env("VSRS_HOME").map(|h| h.join("models"))) {
        return d;
    }
    let exe = std::env::current_exe().unwrap_or_default();
    let portable = exe.ancestors().skip(1).find(|a| {
        (cfg!(target_os = "macos") && portable_data(a).is_some()) || vs_download::models().iter().any(|m| a.join("models").join(&m.folder).is_dir())
    });
    if let Some(a) = portable {
        return a.join("models");
    }
    match env("LOCALAPPDATA").filter(|_| cfg!(windows)) {
        Some(d) => in_use(DATA_FOLDERS.iter().map(|n| d.join(n).join("models")).collect()),
        None => data_dir().join("models"),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub model_dir: Option<PathBuf>,
    pub language: String,
    /// Run on the CPU even when this build supports the GPU.
    pub force_cpu: bool,
    pub last_output_dir: Option<PathBuf>,
    pub max_pause_ms: i64,
    /// Studio delivery settings (speed, pitch, effect…).
    #[serde(default)]
    pub delivery: crate::delivery::Delivery,
    /// MOSS-SoundEffect v2 folder.
    #[serde(default)]
    pub sfx_model_dir: Option<PathBuf>,
    /// Speech engine id ("omnivoice" or "voxcpm2").
    #[serde(default = "default_engine")]
    pub engine: String,
    /// VoxCPM2 model folder.
    #[serde(default)]
    pub voxcpm_dir: Option<PathBuf>,
    /// ACE-Step 1.5 folder.
    #[serde(default)]
    pub music_model_dir: Option<PathBuf>,
    /// Whisper folder.
    #[serde(default)]
    pub whisper_dir: Option<PathBuf>,
    /// Folder chosen for model downloads.
    #[serde(default)]
    pub models_dir: Option<PathBuf>,
}

fn default_engine() -> String {
    vs_omnivoice::ENGINE_ID.to_string()
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model_dir: None,
            language: "Indonesian".into(),
            force_cpu: false,
            last_output_dir: None,
            max_pause_ms: 500,
            delivery: Default::default(),
            sfx_model_dir: None,
            engine: default_engine(),
            voxcpm_dir: None,
            music_model_dir: None,
            whisper_dir: None,
            models_dir: None,
        }
    }
}

impl Settings {
    fn path() -> PathBuf {
        data_dir().join("settings.json")
    }
    pub fn load() -> Self {
        std::fs::read_to_string(Self::path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }
    pub fn save(&self) {
        let _ = std::fs::create_dir_all(data_dir());
        if let Ok(s) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(Self::path(), s);
        }
    }
}

/// True if `dir` looks like a usable k2-fsa/OmniVoice snapshot.
pub fn is_model_dir(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && dir.join("model.safetensors").exists()
        && dir
            .join("audio_tokenizer")
            .join("model.safetensors")
            .exists()
}

/// Look for an OmniVoice snapshot in the usual model caches, the original
/// VoiceStudio's included.
pub fn find_model_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let mut roots: Vec<PathBuf> = Vec::new();
    roots.extend(env("HF_HUB_CACHE"));
    roots.extend(env("HF_HOME").map(|h| h.join("hub")));
    roots.extend(env("OMNIVOICE_CACHE_DIR"));
    for drive in ["C", "D", "E", "F", "G"] {
        roots.push(PathBuf::from(format!("{drive}:\\VoiceStudio\\.cache")));
    }
    roots.extend(env("LOCALAPPDATA").map(|p| p.join("OmniVoice").join("hf_cache")));
    roots.extend(env("USERPROFILE").map(|p| p.join(".cache").join("huggingface").join("hub")));
    roots.extend(env("HOME").map(|p| p.join(".cache").join("huggingface").join("hub")));
    if let Some(d) = vs_device::model_dirs("OmniVoice").into_iter().find(|d| is_model_dir(d)) {
        return Some(d);
    }
    roots.extend(vs_device::model_dirs(""));
    for root in roots {
        let snaps = root.join("models--k2-fsa--OmniVoice").join("snapshots");
        let Ok(entries) = std::fs::read_dir(&snaps) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| is_model_dir(p))
            .collect();
        dirs.sort();
        if let Some(d) = dirs.pop() {
            return Some(d);
        }
    }
    None
}

/// A saved voice: the original recording, its transcript, and each engine's
/// encoded version of it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Voice {
    pub id: String,
    pub name: String,
    pub transcript: String,
    /// File name of the copied recording inside the voice folder.
    pub audio_file: String,
    pub created: u64,
    /// Encoded prompts, keyed by engine id.
    #[serde(default)]
    pub prompts: BTreeMap<String, VoicePrompt>,
    /// Picture file name inside the voice folder (a 256 px square PNG).
    #[serde(default)]
    pub cover: Option<String>,
    /// Native language of the speaker, e.g. "Indonesian" (empty = not set).
    #[serde(default)]
    pub language: String,
    /// "Female", "Male", "Non-binary" or empty.
    #[serde(default)]
    pub gender: String,
}

pub const GENDERS: &[&str] = &["Female", "Male", "Non-binary"];

/// Size of stored voice pictures.
pub const COVER_PX: u32 = 256;

impl Voice {
    pub fn dir(&self) -> PathBuf {
        voices_dir().join(&self.id)
    }
    pub fn audio_path(&self) -> PathBuf {
        self.dir().join(&self.audio_file)
    }
    pub fn cover_path(&self) -> Option<PathBuf> {
        self.cover.as_ref().map(|c| self.dir().join(c))
    }
    /// "Indonesian · Female", or "Cloned voice" when neither is set.
    pub fn meta(&self) -> String {
        let parts: Vec<&str> = [self.language.as_str(), self.gender.as_str()].into_iter().filter(|s| !s.is_empty()).collect();
        if parts.is_empty() {
            "Cloned voice".into()
        } else {
            parts.join(" · ")
        }
    }
}

/// Crop a picture to a centred square, scale it to COVER_PX and save it as
/// the voice's cover. The file name changes each time so caches refresh.
pub fn set_cover(v: &mut Voice, source: &Path) -> Result<(), String> {
    let img = image::open(source).map_err(|e| format!("cannot read the picture: {e}"))?;
    let small = square_cover(&img);
    std::fs::create_dir_all(v.dir()).map_err(|e| e.to_string())?;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let name = format!("cover-{stamp}.png");
    small.save(v.dir().join(&name)).map_err(|e| format!("cannot save the picture: {e}"))?;
    remove_cover(v);
    v.cover = Some(name);
    save_voice(v).map_err(|e| e.to_string())
}

/// Centre-crop to a square and scale to COVER_PX.
pub fn square_cover(img: &image::DynamicImage) -> image::RgbaImage {
    let (w, h) = (img.width(), img.height());
    let side = w.min(h).max(1);
    let sq = img.crop_imm((w - side.min(w)) / 2, (h - side.min(h)) / 2, side, side);
    sq.resize_exact(COVER_PX, COVER_PX, image::imageops::FilterType::Lanczos3).to_rgba8()
}

/// Delete the voice's picture file (the caller saves the voice).
pub fn remove_cover(v: &mut Voice) {
    if let Some(p) = v.cover_path() {
        let _ = std::fs::remove_file(p);
    }
    v.cover = None;
}

/// Load a stored cover as RGBA pixels.
pub fn load_cover(v: &Voice) -> Option<(usize, usize, Vec<u8>)> {
    let img = image::open(v.cover_path()?).ok()?.to_rgba8();
    Some((img.width() as usize, img.height() as usize, img.into_raw()))
}

pub fn voices_dir() -> PathBuf {
    data_dir().join("voices")
}

pub fn load_voices() -> Vec<Voice> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(voices_dir()) {
        for e in entries.flatten() {
            let p = e.path().join("voice.json");
            if let Some(v) = std::fs::read_to_string(&p)
                .ok()
                .and_then(|s| serde_json::from_str::<Voice>(&s).ok())
            {
                out.push(v);
            }
        }
    }
    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    out
}

pub fn save_voice(v: &Voice) -> std::io::Result<()> {
    std::fs::create_dir_all(v.dir())?;
    let s = serde_json::to_string_pretty(v).map_err(std::io::Error::other)?;
    std::fs::write(v.dir().join("voice.json"), s)
}

/// Create a new voice from part of a decoded recording, saved as WAV.
pub fn new_voice_from_samples(name: &str, transcript: &str, samples: &[f32], rate: u32) -> std::io::Result<Voice> {
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let v = Voice {
        id: format!("v{created}"),
        name: name.trim().to_string(),
        transcript: transcript.trim().to_string(),
        audio_file: "reference.wav".into(),
        created,
        prompts: BTreeMap::new(),
        cover: None,
        language: String::new(),
        gender: String::new(),
    };
    std::fs::create_dir_all(v.dir())?;
    vs_audio::write_wav_f32(v.audio_path(), samples, rate).map_err(std::io::Error::other)?;
    save_voice(&v)?;
    Ok(v)
}

/// Create a new voice folder holding a copy of the recording.
pub fn new_voice(name: &str, transcript: &str, source: &Path) -> std::io::Result<Voice> {
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let id = format!("v{created}");
    let ext = source
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("wav")
        .to_lowercase();
    let v = Voice {
        id,
        name: name.trim().to_string(),
        transcript: transcript.trim().to_string(),
        audio_file: format!("reference.{ext}"),
        created,
        prompts: BTreeMap::new(),
        cover: None,
        language: String::new(),
        gender: String::new(),
    };
    std::fs::create_dir_all(v.dir())?;
    std::fs::copy(source, v.audio_path())?;
    save_voice(&v)?;
    Ok(v)
}

pub fn delete_voice(v: &Voice) -> std::io::Result<()> {
    std::fs::remove_dir_all(v.dir())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cover_is_centre_cropped_square() {
        // 300x100: red | green | blue thirds; the square must be the green middle
        let img = image::RgbImage::from_fn(300, 100, |x, _| match x / 100 {
            0 => image::Rgb([255, 0, 0]),
            1 => image::Rgb([0, 255, 0]),
            _ => image::Rgb([0, 0, 255]),
        });
        let out = square_cover(&image::DynamicImage::ImageRgb8(img));
        assert_eq!(out.dimensions(), (COVER_PX, COVER_PX));
        let c = out.get_pixel(COVER_PX / 2, COVER_PX / 2);
        assert!(c[1] > 240 && c[0] < 15 && c[2] < 15, "{c:?}");
        let meta = Voice { id: "x".into(), name: "A".into(), transcript: String::new(), audio_file: String::new(), created: 0, prompts: BTreeMap::new(), cover: None, language: "Indonesian".into(), gender: "Female".into() };
        assert_eq!(meta.meta(), "Indonesian · Female");
    }

    #[test]
    fn user_folders_are_the_usual_ones() {
        let (roaming, home) = (Some(PathBuf::from("/roaming")), Some(PathBuf::from("/nobody-here")));
        let dir = |os| in_use(user_data_dirs(os, roaming.clone(), home.clone()));
        assert_eq!(dir("windows"), Path::new("/roaming/voxatelier"));
        assert_eq!(dir("macos"), Path::new("/nobody-here/Library/Application Support/voxatelier"));
        assert_eq!(dir("linux"), Path::new("/nobody-here/.config/voxatelier"));
    }

    /// Data saved under the app's old name is used where it is, on every system.
    #[test]
    fn data_of_the_old_name_carries_over() {
        let tmp = std::env::temp_dir().join(format!("voxatelier-carry-{}", std::process::id()));
        for (os, old, new) in [
            ("windows", "VoiceStudio-rs", "voxatelier"),
            ("macos", "Library/Application Support/VoiceStudio-rs", "Library/Application Support/voxatelier"),
            ("macos", ".config/voicestudio-rs", "Library/Application Support/voxatelier"),
            ("linux", ".config/voicestudio-rs", ".config/voxatelier"),
        ] {
            let root = tmp.join(os);
            let find = || in_use(user_data_dirs(os, Some(root.clone()), Some(root.clone())));
            std::fs::create_dir_all(root.join(old).join("voices/v1")).unwrap();
            std::fs::write(root.join(old).join("settings.json"), r#"{"voxcpm_dir": "/some/models/VoxCPM2", "engine": "voxcpm2"}"#).unwrap();
            // an empty folder under the new name does not hide it
            std::fs::create_dir_all(root.join(new)).unwrap();
            assert_eq!(find(), root.join(old));
            let s: Settings = serde_json::from_str(&std::fs::read_to_string(find().join("settings.json")).unwrap()).unwrap();
            assert_eq!((s.engine.as_str(), s.voxcpm_dir), ("voxcpm2", Some("/some/models/VoxCPM2".into())));
            assert!(find().join("voices/v1").is_dir());
            // someone who has data under the new name keeps that
            std::fs::write(root.join(new).join("settings.json"), "{}").unwrap();
            assert_eq!(find(), root.join(new));
            assert!(root.join(old).join("settings.json").is_file());
            std::fs::remove_dir_all(&root).unwrap();
        }
        // the folder beside the app
        let old = tmp.join("voicestudio-data");
        std::fs::create_dir_all(old.join("voices")).unwrap();
        assert_eq!(portable_data(&tmp), Some(old));
        std::fs::remove_dir_all(&tmp).unwrap();
        assert_eq!(portable_data(&tmp), None);
    }
}
