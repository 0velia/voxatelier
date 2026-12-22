//! Audio playback through the default output device.

use std::num::NonZero;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use cpal::traits::{DeviceTrait, HostTrait};
use cpal::{BufferSize, SupportedBufferSize};

/// What is playing, so the matching waveform can show a playhead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Clip {
    Take,
    Reference(String),
    NewVoice,
    BookItem(u64),
    /// A chapter played from some item on.
    BookRun(u64),
    /// A generated sound effect.
    Sfx(String),
    Music(String),
    /// The composer mix, played live.
    Composer,
}

/// The open output and what is needed to notice that it is out of date.
struct Output {
    sink: rodio::MixerDeviceSink,
    /// The device it was opened for; only looked at on a Mac.
    device: Option<cpal::DeviceId>,
    /// Set by the audio thread when the device is gone.
    lost: Arc<AtomicBool>,
}

pub struct Player {
    sink: Option<Output>,
    player: Option<rodio::Player>,
    clip: Option<Clip>,
}

impl Player {
    pub fn new() -> Self {
        Self { sink: None, player: None, clip: None }
    }

    fn ensure_sink(&mut self) -> Result<&rodio::MixerDeviceSink, String> {
        if self.sink.as_ref().is_some_and(out_of_date) {
            self.sink = None;
        }
        if self.sink.is_none() {
            let mut out = open_output()?;
            out.sink.log_on_drop(false);
            self.sink = Some(out);
        }
        Ok(&self.sink.as_ref().unwrap().sink)
    }

    /// Play mono samples, replacing whatever is playing.
    pub fn play(&mut self, clip: Clip, samples: &[f32], rate: u32) -> Result<(), String> {
        self.stop();
        let rate = NonZero::new(rate).ok_or("invalid sample rate")?;
        let channels = NonZero::new(1u16).unwrap();
        let sink = self.ensure_sink()?;
        let player = rodio::Player::connect_new(sink.mixer());
        player.append(rodio::buffer::SamplesBuffer::new(channels, rate, samples.to_vec()));
        self.player = Some(player);
        self.clip = Some(clip);
        Ok(())
    }

    /// Play any source (used for the composer's live mix).
    pub fn play_source<S>(&mut self, clip: Clip, source: S) -> Result<(), String>
    where
        S: rodio::Source + Send + 'static,
    {
        self.stop();
        let sink = self.ensure_sink()?;
        let player = rodio::Player::connect_new(sink.mixer());
        player.append(source);
        self.player = Some(player);
        self.clip = Some(clip);
        Ok(())
    }

    /// Start `clip`, or stop it if it is the one playing.
    pub fn toggle(&mut self, clip: Clip, samples: &[f32], rate: u32) -> Result<(), String> {
        if self.position(&clip).is_some() {
            self.stop();
            Ok(())
        } else {
            self.play(clip, samples, rate)
        }
    }

    pub fn stop(&mut self) {
        if let Some(p) = self.player.take() {
            p.stop();
        }
        self.clip = None;
    }

    pub fn is_playing(&self) -> bool {
        self.player.as_ref().is_some_and(|p| !p.empty())
    }

    /// Playback position in seconds if `clip` is playing.
    pub fn position(&self, clip: &Clip) -> Option<f32> {
        match (&self.player, &self.clip) {
            (Some(p), Some(c)) if c == clip && !p.empty() => Some(p.get_pos().as_secs_f32()),
            _ => None,
        }
    }
}

/// Has the output gone away or, on a Mac, has another one been chosen?
fn out_of_date(o: &Output) -> bool {
    if o.lost.load(Ordering::Relaxed) {
        return true;
    }
    cfg!(target_os = "macos") && o.device != cpal::default_host().default_output_device().and_then(|d| d.id().ok())
}

/// rodio's own way first, except on a Mac: there it always asks for buffers of
/// about 50 ms, which Bluetooth speakers refuse (they take 1024 frames at most).
#[cfg(not(target_os = "macos"))]
fn open_output() -> Result<Output, String> {
    let sink = rodio::DeviceSinkBuilder::open_default_sink().map_err(|e| {
        let name = cpal::default_host().default_output_device().map(|d| d.to_string());
        open_error(name.as_deref(), &e)
    })?;
    Ok(Output { sink, device: None, lost: Arc::default() })
}

#[cfg(target_os = "macos")]
fn open_output() -> Result<Output, String> {
    let device = cpal::default_host()
        .default_output_device()
        .ok_or("cannot open the audio output: no speaker or headphones found. Check Sound in System Settings.")?;
    open_device(device)
}

/// The device's own format with a buffer it accepts, then its other formats.
/// The mixer converts the sample rate and channels of whatever is played.
#[cfg(target_os = "macos")]
fn open_device(device: cpal::Device) -> Result<Output, String> {
    let name = device.to_string();
    let own = device.default_output_config().map_err(|e| open_error(Some(&name), &e))?;
    let mut configs = vec![own];
    if let Ok(more) = device.supported_output_configs() {
        for c in more {
            let c = c.with_max_sample_rate();
            if !configs.contains(&c) {
                configs.push(c);
            }
        }
    }
    let mut first_error = None;
    for c in &configs {
        for buffer in buffers_to_try(c.sample_rate(), c.buffer_size()) {
            let lost = Arc::new(AtomicBool::new(false));
            let flag = lost.clone();
            let opened = rodio::DeviceSinkBuilder::default()
                .with_device(device.clone())
                .with_supported_config(c)
                .with_buffer_size(buffer)
                .with_error_callback(move |e: cpal::Error| {
                    if matches!(e.kind(), cpal::ErrorKind::DeviceNotAvailable | cpal::ErrorKind::StreamInvalidated) {
                        flag.store(true, Ordering::Relaxed);
                    }
                })
                .open_stream();
            match opened {
                Ok(sink) => return Ok(Output { sink, device: device.id().ok(), lost }),
                Err(e) => {
                    first_error.get_or_insert(e);
                }
            }
        }
    }
    let e = first_error.expect("at least the device's own format was tried");
    Err(open_error(Some(&name), &e))
}

/// About 50 ms, brought inside what the device accepts, then the device's own choice.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn buffers_to_try(rate: u32, range: &SupportedBufferSize) -> Vec<BufferSize> {
    let aim = (rate / 20).max(1);
    let above = aim.next_power_of_two();
    let mut frames = if above - aim > aim - above / 2 { above / 2 } else { above };
    if let SupportedBufferSize::Range { min, max } = *range {
        if min > max || max == 0 {
            return vec![BufferSize::Default];
        }
        frames = frames.clamp(min.max(1), max);
    }
    vec![BufferSize::Fixed(frames), BufferSize::Default]
}

/// Names the device, and gives the reason underneath the library's general message.
fn open_error(device: Option<&str>, e: &dyn std::error::Error) -> String {
    let mut why = e;
    while let Some(inner) = why.source() {
        why = inner;
    }
    match device {
        Some(d) => format!("cannot open the audio output \"{d}\": {why}"),
        None => format!("cannot open the audio output: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_fits_the_device() {
        let range = |min, max| SupportedBufferSize::Range { min, max };
        let first = |rate, r| buffers_to_try(rate, &r)[0];
        // the Bluetooth soundbar that refused 2048
        assert_eq!(first(44_100, range(14, 1024)), BufferSize::Fixed(1024));
        // built-in speakers and monitors
        assert_eq!(first(48_000, range(15, 4096)), BufferSize::Fixed(2048));
        // a headset in its low-rate call mode, and a device with a high minimum
        assert_eq!(first(16_000, range(1, 480)), BufferSize::Fixed(480));
        assert_eq!(first(8_000, range(2048, 8192)), BufferSize::Fixed(2048));
        assert_eq!(first(48_000, SupportedBufferSize::Unknown), BufferSize::Fixed(2048));
        // nonsense from a driver: let the device choose
        assert_eq!(buffers_to_try(48_000, &range(0, 0)), [BufferSize::Default]);
        // and the device's own choice is always the last resort
        assert_eq!(buffers_to_try(44_100, &range(14, 1024)).last(), Some(&BufferSize::Default));
    }

    #[test]
    fn errors_name_the_device_and_the_reason() {
        let inner = std::io::Error::other("buffer size 2048 is not in the supported range");
        let e = std::io::Error::other(inner);
        let m = open_error(Some("Redmi TV Soundbar"), &e);
        assert!(m.contains("Redmi TV Soundbar") && m.contains("2048"), "{m}");
    }

    /// Plays silence on every output of this Mac, whichever one is chosen.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs an audio output"]
    fn opens_every_output() {
        for d in cpal::default_host().output_devices().unwrap() {
            let name = d.to_string();
            let mut o = open_device(d).unwrap();
            o.sink.log_on_drop(false);
            println!("{name}: {:?}", o.sink.config());
            let p = rodio::Player::connect_new(o.sink.mixer());
            let (one, rate) = (NonZero::new(1u16).unwrap(), NonZero::new(24_000u32).unwrap());
            p.append(rodio::buffer::SamplesBuffer::new(one, rate, vec![0.0f32; 12_000]));
            let t = std::time::Instant::now();
            while !p.empty() && t.elapsed().as_secs() < 8 {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            println!("   half a second of silence took {:.2} s", t.elapsed().as_secs_f32());
            assert!(p.empty() && !o.lost.load(Ordering::Relaxed), "{name} did not play");
        }
    }

    /// Opens whatever output this machine has and plays silence.
    #[test]
    #[ignore = "needs an audio output"]
    fn opens_the_real_output() {
        let mut p = Player::new();
        p.play(Clip::Take, &vec![0.0; 12_000], 24_000).unwrap();
        println!("opened with {:?}", p.sink.as_ref().unwrap().sink.config());
        std::thread::sleep(std::time::Duration::from_millis(900));
        assert!(!p.is_playing(), "half a second of silence has finished");
        p.play(Clip::Take, &vec![0.0; 12_000], 24_000).unwrap();
    }
}
