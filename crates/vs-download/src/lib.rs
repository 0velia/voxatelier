//! Fetches the models from their official Hugging Face pages.
//!
//! `models.json` (made by tools/make_model_manifest.py) pins the commit, size and
//! SHA-256 of every file the app loads. Files arrive as `NAME.<hash>.part`, resume
//! where they stopped, even after a restart, and get their real name only when the
//! checksum is right. Nothing that was already there is deleted or overwritten.

use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::Deserialize;
use sha2::{Digest, Sha256};

const SITE: &str = "https://huggingface.co";
/// Room that must stay free on the drive after a download.
pub const SPARE: u64 = 1_000_000_000;
/// Files from this size on hold weights: any other size means damaged or unfinished.
/// Smaller ones may differ between versions of a download that work equally well.
const WEIGHTS: u64 = 5_000_000;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    /// A converted copy that serves just as well.
    #[serde(default)]
    pub instead: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub repo: String,
    pub commit: String,
    /// Folder name inside the models folder.
    pub folder: String,
    pub licence: String,
    pub non_commercial: bool,
    pub files: Vec<ModelFile>,
}

pub fn models() -> &'static [Model] {
    static M: OnceLock<Vec<Model>> = OnceLock::new();
    M.get_or_init(|| serde_json::from_str(include_str!("models.json")).expect("models.json is checked by a test"))
}

pub fn model(id: &str) -> &'static Model {
    models().iter().find(|m| m.id == id).expect("a known model id")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileState {
    Ready,
    Missing,
    /// There, but not the official size.
    Wrong,
}

/// What is in a model's folder, by size only (checksums take a while).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Status {
    pub ready: usize,
    pub missing: Vec<String>,
    pub wrong: Vec<String>,
    /// Bytes still to fetch, and bytes waiting in partial files.
    pub to_fetch: u64,
    pub partial: u64,
}

impl Status {
    pub fn complete(&self) -> bool {
        self.missing.is_empty() && self.wrong.is_empty()
    }
    /// Nothing of the model is there, not even a partial file.
    pub fn absent(&self) -> bool {
        self.ready == 0 && self.wrong.is_empty() && self.partial == 0
    }
}

impl ModelFile {
    pub fn state(&self, dir: &Path) -> FileState {
        let size = |p: &str| fs::metadata(dir.join(p)).ok().filter(|m| m.is_file()).map(|m| m.len());
        match size(&self.path) {
            Some(n) if n == self.size || (self.size < WEIGHTS && n > 0) => FileState::Ready,
            found => match &self.instead {
                Some(p) if size(p).is_some_and(|n| n > 0) => FileState::Ready,
                _ if found.is_some() => FileState::Wrong,
                _ => FileState::Missing,
            },
        }
    }
    /// The hash in the name keeps parts of different versions apart.
    fn part(&self, dir: &Path) -> PathBuf {
        dir.join(format!("{}.{}.part", self.path, &self.sha256[..8]))
    }
}

impl Model {
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
    /// The official page, which shows the licence.
    pub fn page(&self) -> String {
        format!("{SITE}/{}", self.repo)
    }
    pub fn status(&self, dir: &Path) -> Status {
        let mut s = Status::default();
        for f in &self.files {
            match f.state(dir) {
                FileState::Ready => {
                    s.ready += 1;
                    continue;
                }
                FileState::Missing => s.missing.push(f.path.clone()),
                FileState::Wrong => s.wrong.push(f.path.clone()),
            }
            let part = fs::metadata(f.part(dir)).map_or(0, |m| m.len()).min(f.size);
            s.partial += part;
            s.to_fetch += f.size - part;
        }
        s
    }
}

/// Free space for `dir`, which need not exist yet.
pub fn free_space(dir: &Path) -> Option<u64> {
    dir.ancestors().find(|a| a.is_dir()).and_then(|a| fs4::available_space(a).ok())
}

/// Is `dir` on a drive that is not connected? Creating folders there could
/// otherwise end up on the main disk (macOS) or fail with a puzzling message.
pub fn drive_missing(dir: &Path) -> bool {
    if cfg!(target_os = "macos") {
        let mut c = dir.components();
        let volumes = c.next().is_some() && c.next().is_some_and(|x| x.as_os_str() == "Volumes");
        volumes && c.next().is_some_and(|name| !is_mounted(&Path::new("/Volumes").join(name)))
    } else {
        cfg!(windows) && dir.ancestors().last().is_some_and(|root| root.has_root() && !root.is_dir())
    }
}

#[cfg(unix)]
fn is_mounted(volume: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    // a leftover folder in /Volumes is on the same device as /Volumes itself;
    // the main disk's own entry there is a link to /
    match (fs::symlink_metadata(volume), fs::metadata("/Volumes")) {
        (Ok(v), Ok(parent)) => v.file_type().is_symlink() || v.dev() != parent.dev(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn is_mounted(volume: &Path) -> bool {
    volume.is_dir()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Phase {
    /// Reading a partial file from an earlier time.
    Checking,
    Downloading,
    /// The connection dropped; trying again.
    Waiting,
    Paused,
    Cancelled,
    Done,
    Failed(String),
}

#[derive(Debug, Clone)]
pub struct Progress {
    pub phase: Phase,
    pub file: String,
    /// Bytes of the whole model, files that were already there left out.
    pub done: u64,
    pub total: u64,
    /// Bytes a second over the last few seconds.
    pub speed: f64,
}

impl Progress {
    pub fn seconds_left(&self) -> Option<f64> {
        (self.speed > 1.0 && self.phase == Phase::Downloading).then(|| self.total.saturating_sub(self.done) as f64 / self.speed)
    }
}

const RUN: u8 = 0;
const PAUSE: u8 = 1;
const CANCEL: u8 = 2;

/// A download running on its own thread.
pub struct Download {
    pub dir: PathBuf,
    progress: Arc<Mutex<Progress>>,
    ask: Arc<AtomicU8>,
}

impl Download {
    /// Fetch what `dir` lacks. Files with the wrong size are fetched again only
    /// with `replace`; the old one is then kept beside it as `NAME.old`.
    pub fn start(model: &Model, dir: PathBuf, replace: bool) -> Self {
        Self::start_with(Client::official(), model, dir, replace)
    }

    fn start_with(client: Client, model: &Model, dir: PathBuf, replace: bool) -> Self {
        let progress = Arc::new(Mutex::new(Progress { phase: Phase::Checking, file: String::new(), done: 0, total: 0, speed: 0.0 }));
        let ask = Arc::new(AtomicU8::new(RUN));
        let job = Job { client, model: model.clone(), dir: dir.clone(), replace, progress: progress.clone(), ask: ask.clone(), marks: Vec::new() };
        let shared = progress.clone();
        let spawned = std::thread::Builder::new().name("model-download".into()).spawn(move || job.run());
        if let Err(e) = spawned {
            lock(&shared).phase = Phase::Failed(format!("could not start the download: {e}"));
        }
        Self { dir, progress, ask }
    }

    pub fn progress(&self) -> Progress {
        lock(&self.progress).clone()
    }
    /// Stop and keep what has arrived. Takes effect at the next piece of data.
    pub fn pause(&self) {
        self.ask.store(PAUSE, Ordering::SeqCst);
    }
    /// Stop and remove the partial files (finished files stay).
    pub fn cancel(&self) {
        self.ask.store(CANCEL, Ordering::SeqCst);
    }
    pub fn stopping(&self) -> bool {
        self.running() && self.ask.load(Ordering::SeqCst) != RUN
    }
    pub fn running(&self) -> bool {
        matches!(self.progress().phase, Phase::Checking | Phase::Downloading | Phase::Waiting)
    }
}

/// Remove the partial files this model left in `dir`. Only files named the way
/// this module names them are touched.
pub fn remove_partial(model: &Model, dir: &Path) {
    for f in &model.files {
        let _ = fs::remove_file(f.part(dir));
    }
}

fn lock(p: &Mutex<Progress>) -> std::sync::MutexGuard<'_, Progress> {
    p.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone)]
struct Client {
    agent: ureq::Agent,
    site: String,
    /// Longest wait before trying again.
    patience: Duration,
    /// Tries in a row that bring no data before giving up.
    tries: u32,
    /// Tests: pretend the drive is full after this many bytes.
    room: Option<u64>,
}

impl Client {
    fn official() -> Self {
        Self::new(SITE.into(), true, Duration::from_secs(30), 10)
    }
    // "deprecated" for lacking post-quantum key exchange; these are public files,
    // checked against known hashes
    #[allow(deprecated)]
    fn new(site: String, https_only: bool, patience: Duration, tries: u32) -> Self {
        let tls = ureq::tls::TlsConfig::builder().unversioned_rustls_crypto_provider(Arc::new(rustls::crypto::ring::default_provider())).build();
        let agent = ureq::Agent::config_builder()
            .tls_config(tls)
            .https_only(https_only)
            .http_status_as_error(false)
            .max_redirects(5)
            .user_agent("voxatelier")
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_recv_response(Some(Duration::from_secs(30)))
            // A request lasts a minute at most; the next one goes on from there.
            // This is also how a connection that went silent is noticed.
            .timeout_recv_body(Some(Duration::from_secs(60)))
            .build()
            .new_agent();
        Self { agent, site, patience, tries, room: None }
    }
}

enum Stop {
    Asked(u8),
    Failed(String),
}

struct Job {
    client: Client,
    model: Model,
    dir: PathBuf,
    replace: bool,
    progress: Arc<Mutex<Progress>>,
    ask: Arc<AtomicU8>,
    /// Recent (time, bytes done) pairs for the speed.
    marks: Vec<(Instant, u64)>,
}

impl Job {
    fn run(mut self) {
        let phase = match self.fetch_all() {
            Ok(()) => Phase::Done,
            Err(Stop::Asked(CANCEL)) => {
                remove_partial(&self.model, &self.dir);
                Phase::Cancelled
            }
            Err(Stop::Asked(_)) => Phase::Paused,
            Err(Stop::Failed(e)) => Phase::Failed(e),
        };
        let mut p = lock(&self.progress);
        p.phase = phase;
        p.speed = 0.0;
    }

    fn asked(&self) -> Result<(), Stop> {
        match self.ask.load(Ordering::SeqCst) {
            RUN => Ok(()),
            a => Err(Stop::Asked(a)),
        }
    }

    fn fetch_all(&mut self) -> Result<(), Stop> {
        if drive_missing(&self.dir) {
            return Err(Stop::Failed(format!("The drive for {} is not connected.", self.dir.display())));
        }
        let todo: Vec<ModelFile> = self
            .model
            .files
            .iter()
            .filter(|f| match f.state(&self.dir) {
                FileState::Ready => false,
                FileState::Missing => true,
                FileState::Wrong => self.replace,
            })
            .cloned()
            .collect();
        let have: u64 = todo.iter().map(|f| fs::metadata(f.part(&self.dir)).map_or(0, |m| m.len()).min(f.size)).sum();
        let total: u64 = todo.iter().map(|f| f.size).sum();
        {
            let mut p = lock(&self.progress);
            (p.total, p.done) = (total, have);
        }
        let need = total - have;
        if let Some(free) = free_space(&self.dir).filter(|&free| free < need + SPARE && need > 0) {
            return Err(Stop::Failed(format!(
                "Not enough free space in {}: {} are needed and {} are free.",
                self.dir.display(),
                size_text(need + SPARE),
                size_text(free)
            )));
        }
        let mut before = 0;
        for f in &todo {
            self.fetch(f, before)?;
            before += f.size;
        }
        Ok(())
    }

    /// One file. `before` is the size of the files that are finished; partial
    /// files further on are counted when their turn comes.
    fn fetch(&mut self, f: &ModelFile, before: u64) -> Result<(), Stop> {
        let part = f.part(&self.dir);
        let disk = |e: std::io::Error| Stop::Failed(disk_error(&part, &e));
        fs::create_dir_all(part.parent().expect("a file in a folder")).map_err(disk)?;
        let mut file = OpenOptions::new().create(true).truncate(false).read(true).write(true).open(&part).map_err(disk)?;
        // a second copy of the app must not write to the same file
        if !matches!(fs4::FileExt::try_lock(&file), Ok(())) {
            return Err(Stop::Failed("Another window of this app is downloading this model.".into()));
        }
        let mut second_try = false;
        loop {
            let hash = self.fill(f, &part, &mut file, before)?;
            if hash == f.sha256 {
                break;
            }
            // our own partial file, and it cannot be mended
            file.set_len(0).map_err(disk)?;
            if second_try {
                drop(file);
                let _ = fs::remove_file(&part);
                return Err(Stop::Failed(format!("{} arrived damaged twice (its checksum is wrong). Try again later.", f.path)));
            }
            second_try = true;
        }
        file.sync_all().map_err(disk)?;
        drop(file); // Windows renames only closed files
        self.put_in_place(f, &part).map_err(disk)
    }

    fn put_in_place(&self, f: &ModelFile, part: &Path) -> std::io::Result<()> {
        let dst = self.dir.join(&f.path);
        if fs::symlink_metadata(&dst).is_ok() {
            if !self.replace {
                return Err(std::io::Error::new(ErrorKind::AlreadyExists, "a file with this name has appeared"));
            }
            let old = (0..)
                .map(|n| self.dir.join(if n == 0 { format!("{}.old", f.path) } else { format!("{}.old{n}", f.path) }))
                .find(|p| fs::symlink_metadata(p).is_err())
                .expect("some name is free");
            fs::rename(&dst, old)?;
        }
        fs::rename(part, dst)
    }

    /// Bring the partial file to its full size and return its hash.
    fn fill(&mut self, f: &ModelFile, part: &Path, file: &mut File, before: u64) -> Result<String, Stop> {
        let disk = |e: std::io::Error| Stop::Failed(disk_error(part, &e));
        let mut hash = Sha256::new();
        let mut have = file.metadata().map_err(disk)?.len();
        if have > f.size {
            file.set_len(0).map_err(disk)?;
            have = 0;
        }
        let mut buf = vec![0u8; 1 << 20];
        self.show(Phase::Checking, f, before + have);
        file.seek(SeekFrom::Start(0)).map_err(disk)?;
        let mut left = have;
        while left > 0 {
            self.asked()?;
            let n = buf.len().min(left as usize);
            file.read_exact(&mut buf[..n]).map_err(disk)?;
            hash.update(&buf[..n]);
            left -= n as u64;
        }

        let url = format!("{}/{}/resolve/{}/{}", self.client.site, self.model.repo, self.model.commit, f.path);
        let mut empty_tries = 0;
        self.marks.clear();
        while have < f.size {
            self.asked()?;
            let start = have;
            let why = match self.client.agent.get(&url).header("Range", format!("bytes={have}-")).call() {
                Ok(mut r) => {
                    let status = r.status().as_u16();
                    let from = r.headers().get("content-range").and_then(|v| v.to_str().ok()).and_then(range_start);
                    match status {
                        206 if from == Some(have) => {}
                        // the whole file from its beginning
                        200 => {
                            file.set_len(0).map_err(disk)?;
                            file.seek(SeekFrom::Start(0)).map_err(disk)?;
                            hash = Sha256::new();
                            have = 0;
                        }
                        401 | 403 | 404 | 410 => {
                            return Err(Stop::Failed(format!("{} is no longer offered at {} (error {status}).", f.path, self.model.page())));
                        }
                        _ => {}
                    }
                    if status == 200 || (status == 206 && from == Some(have)) {
                        let mut body = r.body_mut().as_reader();
                        loop {
                            self.asked()?;
                            let room = buf.len().min((f.size - have) as usize);
                            if room == 0 {
                                break String::new();
                            }
                            match body.read(&mut buf[..room]) {
                                Ok(0) => break "the connection closed early".into(),
                                Ok(n) => {
                                    if self.client.room.is_some_and(|room| have + n as u64 > room) {
                                        return Err(disk(ErrorKind::StorageFull.into()));
                                    }
                                    file.write_all(&buf[..n]).map_err(disk)?;
                                    hash.update(&buf[..n]);
                                    have += n as u64;
                                    self.show(Phase::Downloading, f, before + have);
                                }
                                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                                Err(e) => break e.to_string(),
                            }
                        }
                    } else {
                        format!("the server answered with error {status}")
                    }
                }
                Err(e) => e.to_string(),
            };
            if have >= f.size {
                break;
            }
            if have > start {
                empty_tries = 0;
                continue;
            }
            empty_tries += 1;
            if empty_tries >= self.client.tries {
                return Err(Stop::Failed(format!("The download stopped: {why}. What has arrived is kept.")));
            }
            self.show(Phase::Waiting, f, before + have);
            let until = Instant::now() + self.client.patience.min(Duration::from_secs(1 << empty_tries.min(6)));
            while Instant::now() < until {
                self.asked()?;
                std::thread::sleep(Duration::from_millis(50).min(self.client.patience));
            }
        }
        Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
    }

    fn show(&mut self, phase: Phase, f: &ModelFile, done: u64) {
        let now = Instant::now();
        if phase == Phase::Downloading {
            // one mark each quarter second, over the last eight seconds
            if self.marks.last().is_none_or(|m| now - m.0 >= Duration::from_millis(250)) {
                self.marks.push((now, done));
                self.marks.retain(|m| now - m.0 <= Duration::from_secs(8));
            }
        } else {
            self.marks.clear();
        }
        let speed = match self.marks.first() {
            Some(&(t, b)) if now - t >= Duration::from_millis(500) => done.saturating_sub(b) as f64 / (now - t).as_secs_f64(),
            _ => 0.0,
        };
        let mut p = lock(&self.progress);
        if p.file != f.path {
            p.file.clone_from(&f.path);
        }
        (p.phase, p.done, p.speed) = (phase, done, speed);
    }
}

/// "bytes 100-199/1000" -> 100
fn range_start(v: &str) -> Option<u64> {
    v.strip_prefix("bytes ")?.split('-').next()?.trim().parse().ok()
}

fn disk_error(path: &Path, e: &std::io::Error) -> String {
    if drive_missing(path) {
        return "The drive was disconnected. Connect it again, then resume.".into();
    }
    match e.kind() {
        ErrorKind::StorageFull | ErrorKind::QuotaExceeded => "The drive is full. Free some space, then resume.".into(),
        ErrorKind::PermissionDenied => format!("This app may not write to {}. Choose another folder.", path.parent().unwrap_or(path).display()),
        _ => format!("Could not write {}: {e}", path.display()),
    }
}

/// "3.3 GB", "12 MB"
pub fn size_text(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else {
        format!("{:.0} KB", (b / 1e3).max(1.0))
    }
}

/// "about 3 min left"
pub fn time_text(seconds: f64) -> String {
    match seconds {
        s if s < 60.0 => "less than a minute left".into(),
        s if s < 5400.0 => format!("about {:.0} min left", (s / 60.0).ceil()),
        s => format!("about {:.1} hours left", s / 3600.0),
    }
}

#[cfg(test)]
mod tests;
