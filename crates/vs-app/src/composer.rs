//! Audio composer: a small multitrack editor. Tracks hold clips that point at
//! media files (each clip can be moved, trimmed, split, faded and turned
//! up or down). Playback mixes live; export renders the whole mix to WAV.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::storage::data_dir;

/// The mix runs at this rate; media at other rates is resampled on the fly.
pub const MIX_RATE: u32 = 48_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackKind {
    Voice,
    Effects,
    Music,
    Other,
}

impl TrackKind {
    pub fn label(self) -> &'static str {
        match self {
            TrackKind::Voice => "Voice",
            TrackKind::Effects => "Effects",
            TrackKind::Music => "Music",
            TrackKind::Other => "Audio",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub id: u64,
    pub name: String,
    pub kind: TrackKind,
    pub volume: f32,
    pub mute: bool,
    pub solo: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub id: u64,
    pub track: u64,
    pub name: String,
    /// File name in the project's media folder.
    pub media: String,
    /// Where the clip starts on the timeline, seconds.
    pub start: f64,
    /// How far into the media the clip begins (trimmed start), seconds.
    pub offset: f64,
    /// Clip length, seconds.
    pub length: f64,
    pub gain: f32,
    pub fade_in: f64,
    pub fade_out: f64,
}

impl Clip {
    pub fn end(&self) -> f64 {
        self.start + self.length
    }

    /// Fade and gain at `t` seconds into the clip.
    pub fn envelope(&self, t: f64) -> f32 {
        let mut g = self.gain;
        if self.fade_in > 0.0 && t < self.fade_in {
            g *= (t / self.fade_in).clamp(0.0, 1.0) as f32;
        }
        let left = self.length - t;
        if self.fade_out > 0.0 && left < self.fade_out {
            g *= (left / self.fade_out).clamp(0.0, 1.0) as f32;
        }
        g
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub id: String,
    pub name: String,
    pub created: u64,
    pub tracks: Vec<Track>,
    pub clips: Vec<Clip>,
    pub next_id: u64,
    #[serde(default = "one")]
    pub master: f32,
}

fn one() -> f32 {
    1.0
}

/// Decoded media shared by clips, the mixer and the waveform drawing.
pub struct Media {
    pub samples: Vec<f32>,
    pub rate: u32,
    /// Peak per 1/200 s block, for drawing.
    pub peaks: Vec<f32>,
}

pub const PEAKS_PER_SEC: f64 = 200.0;

impl Media {
    pub fn new(samples: Vec<f32>, rate: u32) -> Self {
        let block = ((rate as f64 / PEAKS_PER_SEC) as usize).max(1);
        let peaks = samples.chunks(block).map(|c| c.iter().fold(0f32, |m, v| m.max(v.abs()))).collect();
        Self { samples, rate, peaks }
    }
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.rate as f64
    }
    /// Linear-interpolated sample at time `t` seconds.
    #[inline]
    pub fn at(&self, t: f64) -> f32 {
        let pos = t * self.rate as f64;
        if pos < 0.0 {
            return 0.0;
        }
        let i = pos as usize;
        let f = (pos - i as f64) as f32;
        match (self.samples.get(i), self.samples.get(i + 1)) {
            (Some(&a), Some(&b)) => a + (b - a) * f,
            (Some(&a), None) => a * (1.0 - f),
            _ => 0.0,
        }
    }
    /// Largest peak in [t0, t1) seconds.
    pub fn peak(&self, t0: f64, t1: f64) -> f32 {
        let a = (t0 * PEAKS_PER_SEC).floor().max(0.0) as usize;
        let b = ((t1 * PEAKS_PER_SEC).ceil() as usize).max(a + 1).min(self.peaks.len());
        self.peaks.get(a..b).map(|s| s.iter().cloned().fold(0.0, f32::max)).unwrap_or(0.0)
    }
}

pub type MediaCache = HashMap<String, Arc<Media>>;

impl Project {
    pub fn new(name: &str) -> Self {
        let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
        let mut p = Project {
            id: format!("c{created}"),
            name: name.to_string(),
            created: (created / 1000) as u64,
            tracks: Vec::new(),
            clips: Vec::new(),
            next_id: 1,
            master: 1.0,
        };
        p.add_track(TrackKind::Voice);
        p.add_track(TrackKind::Effects);
        p.add_track(TrackKind::Music);
        p
    }

    fn new_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn add_track(&mut self, kind: TrackKind) -> u64 {
        let id = self.new_id();
        let n = self.tracks.iter().filter(|t| t.kind == kind).count();
        let name = if n == 0 { kind.label().to_string() } else { format!("{} {}", kind.label(), n + 1) };
        self.tracks.push(Track { id, name, kind, volume: 1.0, mute: false, solo: false });
        id
    }

    /// The first track of `kind`, made if missing.
    pub fn track_of(&mut self, kind: TrackKind) -> u64 {
        match self.tracks.iter().find(|t| t.kind == kind) {
            Some(t) => t.id,
            None => self.add_track(kind),
        }
    }

    pub fn dir(&self) -> PathBuf {
        projects_dir().join(&self.id)
    }

    pub fn media_dir(&self) -> PathBuf {
        self.dir().join("media")
    }

    pub fn duration(&self) -> f64 {
        self.clips.iter().map(|c| c.end()).fold(0.0, f64::max)
    }

    pub fn clip(&self, id: u64) -> Option<&Clip> {
        self.clips.iter().find(|c| c.id == id)
    }

    pub fn clip_mut(&mut self, id: u64) -> Option<&mut Clip> {
        self.clips.iter_mut().find(|c| c.id == id)
    }

    /// Store samples as a media file of this project and add a clip for it.
    pub fn add_audio(&mut self, cache: &mut MediaCache, name: &str, samples: Vec<f32>, rate: u32, track: u64, start: f64) -> Result<u64, String> {
        std::fs::create_dir_all(self.media_dir()).map_err(|e| e.to_string())?;
        let mid = self.new_id();
        let file = format!("m{mid}.wav");
        vs_audio::write_wav_f32(self.media_dir().join(&file), &samples, rate).map_err(|e| e.to_string())?;
        let media = Arc::new(Media::new(samples, rate));
        let length = media.seconds();
        cache.insert(file.clone(), media);
        let id = self.new_id();
        self.clips.push(Clip {
            id,
            track,
            name: name.to_string(),
            media: file,
            start: start.max(0.0),
            offset: 0.0,
            length,
            gain: 1.0,
            fade_in: 0.0,
            fade_out: 0.0,
        });
        Ok(id)
    }

    /// Split a clip at timeline time `t`; returns the new right-hand clip.
    pub fn split(&mut self, id: u64, t: f64) -> Option<u64> {
        let c = self.clip(id)?.clone();
        if t <= c.start + 0.01 || t >= c.end() - 0.01 {
            return None;
        }
        let cut = t - c.start;
        let nid = self.new_id();
        let mut right = c.clone();
        right.id = nid;
        right.start = t;
        right.offset = c.offset + cut;
        right.length = c.length - cut;
        right.fade_in = 0.0;
        let left = self.clip_mut(id)?;
        left.length = cut;
        left.fade_out = 0.0;
        self.clips.push(right);
        Some(nid)
    }

    pub fn duplicate(&mut self, id: u64) -> Option<u64> {
        let mut c = self.clip(id)?.clone();
        c.id = self.new_id();
        c.start = c.end();
        let nid = c.id;
        self.clips.push(c);
        Some(nid)
    }

    pub fn remove_clip(&mut self, id: u64) {
        self.clips.retain(|c| c.id != id);
    }

    pub fn remove_track(&mut self, id: u64) {
        self.tracks.retain(|t| t.id != id);
        self.clips.retain(|c| c.track != id);
    }

    /// Load every media file the clips need into the cache.
    pub fn load_media(&self, cache: &mut MediaCache) -> Vec<String> {
        let mut missing = Vec::new();
        for c in &self.clips {
            if cache.contains_key(&c.media) {
                continue;
            }
            match vs_audio::read_wav(self.media_dir().join(&c.media)) {
                Ok(w) => {
                    cache.insert(c.media.clone(), Arc::new(Media::new(w.samples, w.sample_rate)));
                }
                Err(_) => missing.push(c.name.clone()),
            }
        }
        missing
    }

    pub fn save(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(self.dir())?;
        let tmp = self.dir().join("project.json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self).map_err(std::io::Error::other)?)?;
        std::fs::rename(tmp, self.dir().join("project.json"))
    }

    pub fn delete(&self) -> std::io::Result<()> {
        std::fs::remove_dir_all(self.dir())
    }

    /// A frozen view of the mix for playback and export.
    pub fn plan(&self, cache: &MediaCache) -> MixPlan {
        let any_solo = self.tracks.iter().any(|t| t.solo);
        let mut items = Vec::new();
        for c in &self.clips {
            let Some(t) = self.tracks.iter().find(|t| t.id == c.track) else { continue };
            let audible = !t.mute && (!any_solo || t.solo);
            if !audible || c.length <= 0.0 {
                continue;
            }
            if let Some(m) = cache.get(&c.media) {
                items.push(PlanClip { clip: c.clone(), media: m.clone(), volume: t.volume * self.master });
            }
        }
        items.sort_by(|a, b| a.clip.start.total_cmp(&b.clip.start));
        MixPlan { items, duration: self.duration() }
    }
}

pub struct PlanClip {
    pub clip: Clip,
    pub media: Arc<Media>,
    pub volume: f32,
}

pub struct MixPlan {
    pub items: Vec<PlanClip>,
    pub duration: f64,
}

impl MixPlan {
    /// Mixed sample at time `t` seconds (before limiting).
    #[inline]
    pub fn sample(&self, t: f64) -> f32 {
        let mut s = 0.0;
        for it in &self.items {
            let c = &it.clip;
            if t < c.start {
                break; // sorted by start
            }
            if t >= c.end() {
                continue;
            }
            let local = t - c.start;
            s += it.media.at(c.offset + local) * c.envelope(local) * it.volume;
        }
        s
    }

    /// Render [from, to) seconds at MIX_RATE, softly limited.
    pub fn render(&self, from: f64, to: f64) -> Vec<f32> {
        let n = ((to - from).max(0.0) * MIX_RATE as f64).round() as usize;
        let mut out: Vec<f32> = (0..n).map(|i| self.sample(from + i as f64 / MIX_RATE as f64)).collect();
        vs_audio::fx::soft_limit(&mut out);
        out
    }
}

/// Live playback source: mixes as the sound card asks for samples.
pub struct MixSource {
    plan: Arc<MixPlan>,
    pos: u64,
    start: f64,
}

impl MixSource {
    pub fn new(plan: Arc<MixPlan>, start: f64) -> Self {
        Self { plan, pos: 0, start }
    }
}

impl Iterator for MixSource {
    type Item = f32;
    fn next(&mut self) -> Option<f32> {
        let t = self.start + self.pos as f64 / MIX_RATE as f64;
        if t >= self.plan.duration + 0.05 {
            return None;
        }
        self.pos += 1;
        let mut v = [self.plan.sample(t)];
        vs_audio::fx::soft_limit(&mut v);
        Some(v[0])
    }
}

impl rodio::Source for MixSource {
    fn current_span_len(&self) -> Option<usize> {
        None
    }
    fn channels(&self) -> rodio::ChannelCount {
        std::num::NonZero::new(1).unwrap()
    }
    fn sample_rate(&self) -> rodio::SampleRate {
        std::num::NonZero::new(MIX_RATE).unwrap()
    }
    fn total_duration(&self) -> Option<std::time::Duration> {
        Some(std::time::Duration::from_secs_f64((self.plan.duration - self.start).max(0.0)))
    }
}

pub fn projects_dir() -> PathBuf {
    data_dir().join("composer")
}

pub fn load_projects() -> Vec<Project> {
    let mut out = Vec::new();
    if let Ok(r) = std::fs::read_dir(projects_dir()) {
        for e in r.flatten() {
            if let Some(p) = std::fs::read_to_string(e.path().join("project.json")).ok().and_then(|s| serde_json::from_str::<Project>(&s).ok()) {
                out.push(p);
            }
        }
    }
    out.sort_by(|a, b| b.created.cmp(&a.created));
    out
}

/// Undo/redo by snapshots of the project.
#[derive(Default)]
pub struct History {
    undo: Vec<Project>,
    redo: Vec<Project>,
}

impl History {
    /// Call before a change, with the project as it was.
    pub fn record(&mut self, before: &Project) {
        if self.undo.last() != Some(before) {
            self.undo.push(before.clone());
            if self.undo.len() > 100 {
                self.undo.remove(0);
            }
        }
        self.redo.clear();
    }
    pub fn undo(&mut self, current: &mut Project) -> bool {
        match self.undo.pop() {
            Some(p) => {
                self.redo.push(std::mem::replace(current, p));
                true
            }
            None => false,
        }
    }
    pub fn redo(&mut self, current: &mut Project) -> bool {
        match self.redo.pop() {
            Some(p) => {
                self.undo.push(std::mem::replace(current, p));
                true
            }
            None => false,
        }
    }
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project_with(media: &mut MediaCache) -> Project {
        let mut p = Project::new("t");
        p.id = format!("test{}", std::process::id());
        let a: Vec<f32> = vec![0.5; 24_000]; // 1 s at 24 kHz
        let m = Arc::new(Media::new(a, 24_000));
        media.insert("a.wav".into(), m);
        let v = p.track_of(TrackKind::Voice);
        p.clips.push(Clip { id: 100, track: v, name: "a".into(), media: "a.wav".into(), start: 1.0, offset: 0.0, length: 1.0, gain: 1.0, fade_in: 0.0, fade_out: 0.0 });
        p
    }

    #[test]
    fn mix_places_and_resamples() {
        let mut cache = MediaCache::new();
        let p = project_with(&mut cache);
        let plan = p.plan(&cache);
        assert_eq!(plan.sample(0.5), 0.0);
        assert!((plan.sample(1.5) - 0.5).abs() < 1e-6);
        let r = plan.render(0.0, 2.0);
        assert_eq!(r.len(), 96_000);
        assert!(r[..48_000].iter().all(|&v| v == 0.0));
        assert!((r[72_000] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn split_trim_fade_mute() {
        let mut cache = MediaCache::new();
        let mut p = project_with(&mut cache);
        let right = p.split(100, 1.4).unwrap();
        assert!((p.clip(100).unwrap().length - 0.4).abs() < 1e-9);
        let r = p.clip(right).unwrap();
        assert!((r.start - 1.4).abs() < 1e-9 && (r.offset - 0.4).abs() < 1e-9 && (r.length - 0.6).abs() < 1e-9);
        assert!(p.split(100, 0.5).is_none());
        // fade in over the first 0.2 s of the right clip
        p.clip_mut(right).unwrap().fade_in = 0.2;
        let plan = p.plan(&cache);
        assert!((plan.sample(1.5) - 0.25).abs() < 1e-3);
        // muting the track silences it
        let v = p.tracks.iter().find(|t| t.kind == TrackKind::Voice).unwrap().id;
        p.tracks.iter_mut().find(|t| t.id == v).unwrap().mute = true;
        assert_eq!(p.plan(&cache).sample(1.5), 0.0);
    }

    #[test]
    fn undo_redo() {
        let mut cache = MediaCache::new();
        let mut p = project_with(&mut cache);
        let mut h = History::default();
        h.record(&p);
        p.remove_clip(100);
        assert!(p.clips.is_empty());
        assert!(h.undo(&mut p));
        assert_eq!(p.clips.len(), 1);
        assert!(h.redo(&mut p));
        assert!(p.clips.is_empty());
    }

    #[test]
    fn live_source_matches_render() {
        let mut cache = MediaCache::new();
        let p = project_with(&mut cache);
        let plan = Arc::new(p.plan(&cache));
        let live: Vec<f32> = MixSource::new(plan.clone(), 1.0).take(1000).collect();
        let rendered = plan.render(1.0, 1.0 + 1000.0 / MIX_RATE as f64);
        assert_eq!(live, rendered);
    }
}
