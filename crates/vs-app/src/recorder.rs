//! Microphone recording for new voices: a room-noise check, a live level
//! meter and simple quality checks on the take.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

/// Seconds of silence measured by the room check.
pub const NOISE_CHECK_SECONDS: f32 = 3.0;
/// Recording stops by itself after this long.
pub const MAX_SECONDS: f32 = 40.0;

/// Passages to read aloud. Reading one exactly means the transcript is
/// already right.
pub const PASSAGES: &[(&str, &str)] = &[
    (
        "Indonesian",
        "Pagi itu langit masih kelabu ketika aku membuka jendela. Angin membawa aroma tanah basah, \
         dan dari kejauhan terdengar suara anak-anak berlari menuju sekolah.",
    ),
    (
        "Indonesian",
        "Dia berhenti di depan pintu tua itu, menarik napas panjang, lalu mengetuk tiga kali. \
         Tidak ada jawaban. Hanya bunyi jam dinding yang berdetak pelan di dalam rumah.",
    ),
    (
        "Indonesian",
        "Kota kecil itu selalu ramai setiap akhir pekan. Para pedagang membuka lapak sejak subuh, \
         dan aroma kopi serta roti bakar memenuhi sepanjang jalan utama.",
    ),
    (
        "English",
        "The morning sky was still grey when I opened the window. The wind carried the smell of wet \
         earth, and somewhere far away children were running to school.",
    ),
    (
        "English",
        "She stopped in front of the old door, took a long breath, and knocked three times. \
         Nobody answered. Only the clock on the wall kept ticking softly inside the house.",
    ),
];

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Phase {
    Idle,
    NoiseCheck,
    Recording,
}

/// What the room check found.
#[derive(Clone, Copy, Debug)]
pub struct NoiseResult {
    /// Background level in dBFS (RMS).
    pub floor_db: f32,
}

impl NoiseResult {
    /// (verdict, is a problem)
    pub fn verdict(&self) -> (&'static str, Verdict) {
        let d = self.floor_db;
        if d < -60.0 {
            ("Very quiet room, perfect for recording.", Verdict::Good)
        } else if d < -50.0 {
            ("Quiet room, good for recording.", Verdict::Good)
        } else if d < -42.0 {
            ("Some background noise. It will work, but a quieter spot or turning off fans helps.", Verdict::Warn)
        } else {
            ("Too noisy: the noise would be cloned too. Find a quieter place or move closer to the mic.", Verdict::Bad)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Verdict {
    Good,
    Warn,
    Bad,
}

/// Quality summary of a finished take.
#[derive(Clone, Debug)]
pub struct TakeReport {
    pub seconds: f32,
    pub speech_db: f32,
    pub clipped: usize,
    pub snr_db: Option<f32>,
}

impl TakeReport {
    pub fn messages(&self) -> Vec<(String, Verdict)> {
        let mut out = Vec::new();
        if self.clipped > 0 {
            out.push(("Some parts are too loud and distorted. Move back a little or lower the mic volume, then record again.".into(), Verdict::Bad));
        } else if self.speech_db < -38.0 {
            out.push(("Your voice is quite quiet. Move closer to the mic or raise its volume.".into(), Verdict::Warn));
        } else if self.speech_db > -12.0 {
            out.push(("Very loud, close to distorting. A little further from the mic is safer.".into(), Verdict::Warn));
        }
        if let Some(s) = self.snr_db {
            if s < 20.0 {
                out.push((format!("Your voice is only {s:.0} dB above the background noise. Aim for 30 dB or more."), Verdict::Warn));
            } else {
                out.push((format!("Voice is {s:.0} dB above the background noise."), Verdict::Good));
            }
        }
        if self.seconds < 4.0 {
            out.push(("Short: 5–15 seconds of speech works best.".into(), Verdict::Warn));
        } else if self.seconds > 20.0 {
            out.push(("Over 20 s: select 5–15 s of it below for the best result.".into(), Verdict::Warn));
        }
        if out.iter().all(|(_, v)| *v == Verdict::Good) {
            out.insert(0, ("Good recording.".into(), Verdict::Good));
        }
        out
    }
}

struct Shared {
    samples: Vec<f32>,
    /// Peak of the most recent block, for the meter.
    peak: f32,
    error: Option<String>,
}

pub struct Recorder {
    pub phase: Phase,
    pub devices: Vec<String>,
    pub device: Option<String>,
    pub noise: Option<NoiseResult>,
    pub passage: usize,
    pub own_words: bool,
    pub error: Option<String>,
    rate: u32,
    started: Option<Instant>,
    stream: Option<cpal::Stream>,
    shared: Arc<Mutex<Shared>>,
    /// Smoothed meter level 0..1.
    meter: f32,
}

impl Default for Recorder {
    fn default() -> Self {
        Self {
            phase: Phase::Idle,
            devices: Vec::new(),
            device: None,
            noise: None,
            passage: 0,
            own_words: false,
            error: None,
            rate: 48_000,
            started: None,
            stream: None,
            shared: Arc::new(Mutex::new(Shared { samples: Vec::new(), peak: 0.0, error: None })),
            meter: 0.0,
        }
    }
}

impl Recorder {
    pub fn refresh_devices(&mut self) {
        let host = cpal::default_host();
        self.devices = host
            .input_devices()
            .map(|it| it.map(|d| d.to_string()).collect())
            .unwrap_or_default();
        if let Some(d) = &self.device {
            if !self.devices.contains(d) {
                self.device = None;
            }
        }
    }

    pub fn busy(&self) -> bool {
        self.phase != Phase::Idle
    }

    pub fn elapsed(&self) -> f32 {
        self.started.map(|t| t.elapsed().as_secs_f32()).unwrap_or(0.0)
    }

    /// Meter level 0..1 (log scale, -60 dB .. 0 dB), smoothed.
    pub fn meter(&mut self) -> (f32, bool) {
        let peak = self.shared.lock().map(|s| s.peak).unwrap_or(0.0);
        let db = to_db(peak);
        let target = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
        self.meter = if target > self.meter { target } else { self.meter * 0.9 + target * 0.1 };
        (self.meter, peak >= 0.99)
    }

    fn open(&mut self) -> Result<(), String> {
        let host = cpal::default_host();
        let dev = match &self.device {
            Some(name) => host
                .input_devices()
                .map_err(|e| e.to_string())?
                .find(|d| &d.to_string() == name)
                .ok_or_else(|| format!("The microphone \"{name}\" is not connected."))?,
            None => host.default_input_device().ok_or(if cfg!(target_os = "macos") {
                "No microphone found. Plug one in or check Sound in System Settings."
            } else {
                "No microphone found. Plug one in or check the sound settings of this computer."
            })?,
        };
        let sup = dev.default_input_config().map_err(|e| format!("Could not open the microphone: {e}"))?;
        let config = sup.config();
        let ch = config.channels.max(1) as usize;
        self.rate = config.sample_rate;
        {
            let mut s = self.shared.lock().unwrap();
            s.samples.clear();
            s.peak = 0.0;
            s.error = None;
        }
        let err_shared = self.shared.clone();
        let on_err = move |e: cpal::Error| {
            if let Ok(mut s) = err_shared.lock() {
                s.error = Some(e.to_string());
            }
        };
        let stream = match sup.sample_format() {
            cpal::SampleFormat::F32 => {
                let sh = self.shared.clone();
                dev.build_input_stream::<f32, _, _>(config, move |d, _| push(&sh, d, ch, |x| x), on_err, None)
            }
            cpal::SampleFormat::I16 => {
                let sh = self.shared.clone();
                dev.build_input_stream::<i16, _, _>(config, move |d, _| push(&sh, d, ch, |x| x as f32 / 32768.0), on_err, None)
            }
            cpal::SampleFormat::U16 => {
                let sh = self.shared.clone();
                dev.build_input_stream::<u16, _, _>(config, move |d, _| push(&sh, d, ch, |x| (x as f32 - 32768.0) / 32768.0), on_err, None)
            }
            cpal::SampleFormat::I32 => {
                let sh = self.shared.clone();
                dev.build_input_stream::<i32, _, _>(config, move |d, _| push(&sh, d, ch, |x| x as f32 / 2_147_483_648.0), on_err, None)
            }
            f => return Err(format!("This microphone uses an unsupported sample format ({f:?}).")),
        }
        .map_err(|e| format!("Could not open the microphone: {e}"))?;
        stream.play().map_err(|e| format!("Could not start the microphone: {e}"))?;
        self.stream = Some(stream);
        self.started = Some(Instant::now());
        Ok(())
    }

    pub fn start_noise_check(&mut self) {
        self.error = None;
        match self.open() {
            Ok(()) => self.phase = Phase::NoiseCheck,
            Err(e) => self.error = Some(e),
        }
    }

    pub fn start_recording(&mut self) {
        self.error = None;
        match self.open() {
            Ok(()) => self.phase = Phase::Recording,
            Err(e) => self.error = Some(e),
        }
    }

    fn close(&mut self) -> Vec<f32> {
        self.stream = None;
        self.started = None;
        self.phase = Phase::Idle;
        self.meter = 0.0;
        let mut s = self.shared.lock().unwrap();
        s.peak = 0.0;
        std::mem::take(&mut s.samples)
    }

    pub fn cancel(&mut self) {
        let _ = self.close();
    }

    /// Call every frame. Returns a finished take (samples, rate, report)
    /// when recording ends by itself or `stop` was asked.
    pub fn tick(&mut self, stop: bool) -> Option<(Vec<f32>, u32, TakeReport)> {
        if let Some(e) = self.shared.lock().ok().and_then(|mut s| s.error.take()) {
            self.close();
            self.error = Some(format!("The microphone stopped: {e}"));
            return None;
        }
        match self.phase {
            Phase::Idle => None,
            Phase::NoiseCheck => {
                if self.elapsed() >= NOISE_CHECK_SECONDS || stop {
                    let rate = self.rate;
                    let s = self.close();
                    // skip the first 0.3 s (device start-up clicks)
                    let skip = (rate as usize * 3 / 10).min(s.len());
                    if s.len() - skip < rate as usize / 2 {
                        self.error = Some("The microphone sent no sound. Check that it is not muted.".into());
                    } else {
                        self.noise = Some(NoiseResult { floor_db: to_db(rms(&s[skip..])) });
                    }
                }
                None
            }
            Phase::Recording => {
                if self.elapsed() >= MAX_SECONDS || stop {
                    let rate = self.rate;
                    let raw = self.close();
                    let take = trim_silence(&raw, rate);
                    if take.len() < rate as usize / 2 {
                        self.error = Some("Nothing was heard. Check that the right microphone is selected and not muted.".into());
                        return None;
                    }
                    let report = analyse(&take, rate, self.noise.map(|n| n.floor_db));
                    return Some((take, rate, report));
                }
                None
            }
        }
    }
}

fn push<T: Copy>(sh: &Arc<Mutex<Shared>>, data: &[T], ch: usize, f: impl Fn(T) -> f32) {
    let Ok(mut s) = sh.lock() else { return };
    let mut peak = 0.0f32;
    for frame in data.chunks(ch) {
        let v = frame.iter().map(|&x| f(x)).sum::<f32>() / frame.len() as f32;
        peak = peak.max(v.abs());
        s.samples.push(v);
    }
    s.peak = peak;
}

pub fn to_db(x: f32) -> f32 {
    20.0 * x.max(1e-6).log10()
}

pub fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

/// RMS of each 20 ms window.
fn windows(x: &[f32], rate: u32) -> Vec<f32> {
    let w = (rate as usize / 50).max(1);
    x.chunks(w).map(rms).collect()
}

/// Remove silence at both ends, keeping 0.25 s of margin. Removes any DC offset.
pub fn trim_silence(x: &[f32], rate: u32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    let x: Vec<f32> = x.iter().map(|v| v - mean).collect();
    let win = windows(&x, rate);
    let loudest = win.iter().cloned().fold(0.0f32, f32::max);
    if loudest <= 1e-4 {
        return Vec::new();
    }
    // speech = windows within 30 dB of the loudest, and above -55 dBFS
    let thr = (loudest * 0.0316).max(0.0018);
    let first = win.iter().position(|&v| v > thr).unwrap_or(0);
    let last = win.iter().rposition(|&v| v > thr).unwrap_or(win.len() - 1);
    let w = (rate as usize / 50).max(1);
    let margin = rate as usize / 4;
    let a = (first * w).saturating_sub(margin);
    let b = ((last + 1) * w + margin).min(x.len());
    x[a..b].to_vec()
}

pub fn analyse(x: &[f32], rate: u32, floor_db: Option<f32>) -> TakeReport {
    let win = windows(x, rate);
    let loudest = win.iter().cloned().fold(0.0f32, f32::max);
    let speech: Vec<f32> = win.iter().cloned().filter(|&v| v > loudest * 0.1).collect();
    let speech_db = to_db(rms(&speech));
    let clipped = x.windows(3).filter(|w| w.iter().all(|v| v.abs() >= 0.985)).count();
    TakeReport { seconds: x.len() as f32 / rate as f32, speech_db, clipped, snr_db: floor_db.map(|f| speech_db - f) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(sec: f32, amp: f32, rate: u32) -> Vec<f32> {
        (0..(sec * rate as f32) as usize).map(|i| amp * (i as f32 * 0.05).sin()).collect()
    }

    #[test]
    fn trims_and_reports() {
        let rate = 16_000;
        let mut x = vec![0.0005; rate as usize]; // 1 s near-silence
        x.extend(tone(3.0, 0.3, rate));
        x.extend(vec![0.0005; rate as usize * 2]);
        let t = trim_silence(&x, rate);
        let secs = t.len() as f32 / rate as f32;
        assert!((secs - 3.5).abs() < 0.1, "{secs}");
        let r = analyse(&t, rate, Some(-70.0));
        assert_eq!(r.clipped, 0);
        assert!((r.speech_db - to_db(0.3 / 2f32.sqrt())).abs() < 1.5, "{}", r.speech_db);
        assert!(r.snr_db.unwrap() > 40.0);
        assert_eq!(r.messages()[0].1, Verdict::Good);
    }

    #[test]
    fn flags_clipping_and_noise() {
        let rate = 16_000;
        let x: Vec<f32> = tone(5.0, 3.0, rate).into_iter().map(|v| v.clamp(-1.0, 1.0)).collect();
        let r = analyse(&x, rate, Some(-30.0));
        assert!(r.clipped > 0);
        assert!(r.messages().iter().any(|(_, v)| *v == Verdict::Bad));
        assert_eq!(NoiseResult { floor_db: -35.0 }.verdict().1, Verdict::Bad);
        assert_eq!(NoiseResult { floor_db: -65.0 }.verdict().1, Verdict::Good);
    }
}
