//! Whisper large-v3-turbo (OpenAI, MIT) in pure Rust with candle: writes down
//! what is said in a voice recording, so nobody has to type the transcript.
//!
//! It always picks the likeliest word (no sampling), without timestamps, and
//! recognises the language by itself. Everything runs in f32: the clips are
//! short and the exact words matter more than speed.

pub mod mel;
pub mod model;

use std::collections::BTreeMap;
use std::path::Path;

use candle_core::{DType, Device, IndexOp, Tensor};
use serde::Deserialize;
use vs_text::tokenizer::Tokenizer;

pub use model::{Config, Whisper};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("model files: {0}")]
    Model(String),
    #[error("No speech was heard in this recording.")]
    NoSpeech,
    #[error("cancelled")]
    Cancelled,
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

pub fn is_model_dir(dir: &Path) -> bool {
    ["config.json", "generation_config.json", "tokenizer.json", "model.safetensors"].iter().all(|f| dir.join(f).is_file())
}

/// The parts of `generation_config.json` used here.
#[derive(Debug, Clone, Deserialize)]
pub struct Rules {
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub no_timestamps_token_id: u32,
    pub lang_to_id: BTreeMap<String, u32>,
    pub task_to_id: BTreeMap<String, u32>,
    pub suppress_tokens: Vec<u32>,
    pub begin_suppress_tokens: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    pub text: String,
    /// Two- or three-letter code of the language that was heard, like "id".
    pub language: String,
}

pub struct Transcriber {
    model: Whisper,
    rules: Rules,
    words: Tokenizer,
    no_speech: Option<u32>,
    device: Device,
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T> {
    let bad = |e: String| Error::Model(format!("{}: {e}", path.display()));
    serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| bad(e.to_string()))?).map_err(|e| bad(e.to_string()))
}

impl Transcriber {
    pub fn load(dir: &Path, device: &Device) -> Result<Self> {
        let cfg: Config = read_json(&dir.join("config.json"))?;
        // SAFETY: a finished download; the app does not change it while it is open
        let vb = unsafe { vs_device::load_weights(&[dir.join("model.safetensors")], DType::F32, device)? };
        let words = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| Error::Model(e.to_string()))?;
        Ok(Self {
            model: Whisper::load(cfg, vb)?,
            rules: read_json(&dir.join("generation_config.json"))?,
            no_speech: ["<|nospeech|>", "<|nocaptions|>"].iter().find_map(|t| words.token_to_id(t)),
            words,
            device: device.clone(),
        })
    }

    /// Write down what is said. `go_on` is asked before every word; false stops.
    pub fn transcribe(&self, samples: &[f32], rate: u32, go_on: &dyn Fn() -> bool) -> Result<Transcript> {
        if too_quiet(samples, rate) {
            return Err(Error::NoSpeech);
        }
        let sound = if rate == mel::RATE { samples.to_vec() } else { vs_audio::resample(samples, rate, mel::RATE) };
        let mut language = None;
        let mut texts = Vec::new();
        for part in windows(&sound) {
            let _pool = vs_device::Pool::new();
            if let Some(ids) = self.window(part, &mut language, go_on)? {
                let t = self.words.decode(&ids);
                if !t.trim().is_empty() {
                    texts.push(t.trim().to_string());
                }
            }
        }
        if texts.is_empty() {
            return Err(Error::NoSpeech);
        }
        let id = language.unwrap_or_default();
        let language = self.rules.lang_to_id.iter().find(|(_, i)| **i == id).map_or("", |(l, _)| l);
        Ok(Transcript { text: texts.join(" "), language: language.trim_matches(['<', '|', '>']).to_string() })
    }

    /// The words in at most 30 seconds, or None when nobody speaks.
    fn window(&self, sound: &[f32], language: &mut Option<u32>, go_on: &dyn Fn() -> bool) -> Result<Option<Vec<u32>>> {
        let (r, bands) = (&self.rules, self.model.cfg.num_mel_bins);
        let mel = Tensor::from_vec(mel::log_mel(sound, bands), (1, bands, mel::FRAMES), &self.device)?;
        if !go_on() {
            return Err(Error::Cancelled);
        }
        let mut state = self.model.start(&self.model.encode(&mel)?)?;
        let first = self.model.decode(&[r.decoder_start_token_id], &mut state)?.i(0)?;
        let silence = match self.no_speech {
            Some(id) => candle_nn::ops::softmax_last_dim(&first)?.i(id as usize)?.to_scalar::<f32>()?,
            None => 0.0,
        };
        let first: Vec<f32> = first.to_vec1()?;
        let lang = *language.get_or_insert_with(|| best(&first, r.lang_to_id.values().copied()));
        let task = *r.task_to_id.get("transcribe").ok_or_else(|| Error::Model("generation_config.json has no transcribe task".into()))?;

        // ordinary words come before the end token; what follows are commands
        let mut allowed = vec![true; r.eos_token_id as usize + 1];
        for &t in &r.suppress_tokens {
            if let Some(a) = allowed.get_mut(t as usize) {
                *a = false;
            }
        }
        let mut scores = self.model.decode(&[lang, task, r.no_timestamps_token_id], &mut state)?.i(2)?;
        let (mut out, mut sure) = (Vec::new(), 0f32);
        let most = self.model.cfg.max_target_positions / 2;
        loop {
            if !go_on() {
                return Err(Error::Cancelled);
            }
            let logp: Vec<f32> = candle_nn::ops::log_softmax(&scores, 0)?.to_vec1()?;
            let ids = (0..allowed.len() as u32).filter(|&i| allowed[i as usize] && !(out.is_empty() && r.begin_suppress_tokens.contains(&i)));
            let next = best(&logp, ids);
            sure += logp[next as usize];
            if next == r.eos_token_id {
                break;
            }
            out.push(next);
            if out.len() >= most || cut_loop(&mut out) {
                break;
            }
            scores = self.model.decode(&[next], &mut state)?.i(0)?;
        }
        // the same limits as OpenAI's own program
        let nobody = silence > 0.6 && sure / (out.len() + 1) as f32 <= -1.0;
        Ok((!nobody).then_some(out))
    }
}

/// Whisper makes words up when there is nothing to hear ("you", "thank you").
/// True when not even the loudest tenth of a second reaches -50 dB.
fn too_quiet(samples: &[f32], rate: u32) -> bool {
    let step = (rate as usize / 10).max(1);
    let power = |c: &[f32]| c.iter().map(|x| x * x).sum::<f32>() / c.len() as f32;
    samples.chunks(step).all(|c| power(c) < 1e-5)
}

fn best(scores: &[f32], ids: impl Iterator<Item = u32>) -> u32 {
    ids.max_by(|&a, &b| scores[a as usize].total_cmp(&scores[b as usize])).unwrap_or(0)
}

/// Whisper sometimes gets stuck repeating itself. When the end is the same few
/// words over and over, keep them once and say so.
fn cut_loop(ids: &mut Vec<u32>) -> bool {
    for n in 1..=ids.len() / 4 {
        let times = if n < 3 { 8 } else { 4 };
        if ids.len() < n * times {
            continue;
        }
        let end = &ids[ids.len() - n..];
        if ids.rchunks_exact(n).take(times).all(|c| c == end) {
            ids.truncate(ids.len() - n * (times - 1));
            return true;
        }
    }
    false
}

/// Pieces of at most 30 seconds, cut where it is quietest.
fn windows(sound: &[f32]) -> Vec<&[f32]> {
    const STEP: usize = mel::RATE as usize / 10;
    let mut out = Vec::new();
    let mut rest = sound;
    while rest.len() > mel::WINDOW {
        let from = mel::WINDOW * 2 / 3;
        let loud = |i: usize| rest[i..i + STEP].iter().map(|x| x * x).sum::<f32>();
        let cut = (from..=mel::WINDOW - STEP).step_by(STEP / 2).min_by(|&a, &b| loud(a).total_cmp(&loud(b))).unwrap_or(from) + STEP / 2;
        out.push(&rest[..cut]);
        rest = &rest[cut..];
    }
    out.push(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_words_are_kept_once() {
        let mut a = vec![5, 9, 1, 2, 3, 1, 2, 3, 1, 2, 3];
        assert!(!cut_loop(&mut a));
        a.extend([1, 2, 3]);
        assert!(cut_loop(&mut a));
        assert_eq!(a, [5, 9, 1, 2, 3]);
        assert!(!cut_loop(&mut vec![7, 7, 7, 7]), "ha ha ha ha is real speech");
    }

    #[test]
    fn silence_is_not_given_to_the_model() {
        assert!(too_quiet(&[], 48_000));
        assert!(too_quiet(&vec![0.001; 48_000], 48_000));
        let mut s = vec![0.0; 48_000];
        s[20_000..26_000].fill(0.02); // a soft word
        assert!(!too_quiet(&s, 48_000));
    }

    #[test]
    fn long_recordings_are_cut_in_a_pause() {
        let rate = mel::RATE as usize;
        let mut s = vec![0.5f32; 40 * rate];
        s[25 * rate..26 * rate].fill(0.0);
        let w = windows(&s);
        assert_eq!(w.iter().map(|x| x.len()).sum::<usize>(), s.len());
        assert_eq!(w.len(), 2);
        assert!((25 * rate..26 * rate).contains(&w[0].len()));
        assert_eq!(windows(&s[..30 * rate]).len(), 1);
    }
}
