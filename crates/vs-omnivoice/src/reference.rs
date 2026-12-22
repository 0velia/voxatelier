//! Preparing a reference recording for voice cloning.
//!
//! Port of `_create_voice_clone_prompt` (VoiceStudio `omnivoice.py`):
//! resample to 24 kHz, lift quiet clips to 0.1 RMS, trim long silences
//! (pydub rules), cut to a whole number of codec frames, then encode.
//!
//! Like upstream OmniVoice, a reference longer than 20 s (after trimming
//! pauses) is allowed when its transcript is given; it is only slower and
//! clones a little less well. Past 40 s it is refused.

use crate::Error;

/// Longest reference (after trimming pauses) that is accepted.
pub const MAX_REFERENCE_SECONDS: f64 = 40.0;
/// Longer than this works but is slower and clones less well (upstream warns).
pub const RECOMMENDED_REFERENCE_SECONDS: f64 = 20.0;

/// A reference clip ready for the codec encoder.
#[derive(Debug, Clone)]
pub struct PreparedReference {
    /// 24 kHz mono audio, a whole number of codec frames long.
    pub audio: Vec<f32>,
    /// RMS of the prepared clip at its original loudness (before input gain).
    pub rms: f32,
    /// Gain applied to lift a quiet clip to 0.1 RMS (1.0 if none).
    pub input_gain: f32,
    /// Length of the clip before trimming, seconds.
    pub original_seconds: f64,
}

fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    ((x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()) / x.len() as f64).sqrt() as f32
}

fn validate(x: &[f32], level: f32) -> Result<(), Error> {
    if x.is_empty() || !level.is_finite() || level <= 0.0 {
        return Err(Error::Input(
            "The reference recording has no usable sound: it is empty or completely silent. \
             Record again closer to the microphone, or choose another clip."
                .into(),
        ));
    }
    Ok(())
}

/// Prepare a mono recording at `sample_rate` for encoding.
/// `hop` is the codec frame size in samples at 24 kHz (960).
pub fn prepare_reference(
    samples: &[f32],
    sample_rate: u32,
    hop: usize,
    trim_silence: bool,
) -> Result<PreparedReference, Error> {
    const SR: u32 = 24_000;
    let original_seconds = samples.len() as f64 / sample_rate.max(1) as f64;
    let mut wav = vs_audio::resample(samples, sample_rate, SR);
    let level = rms(&wav);
    validate(&wav, level)?;
    let mut input_gain = 1.0f32;
    if level < 0.1 {
        input_gain = 0.1 / level;
        wav.iter_mut().for_each(|v| *v *= input_gain);
    }
    if trim_silence {
        wav = vs_audio::silence::remove_silence_safe(&wav, SR, 200, 100, 200);
    }
    validate(&wav, rms(&wav))?;
    let seconds = wav.len() as f64 / SR as f64;
    if seconds > MAX_REFERENCE_SECONDS {
        return Err(Error::Input(format!(
            "The reference is {seconds:.1} seconds long even after removing pauses (at most {MAX_REFERENCE_SECONDS:.0} s). \
             Add the voice again and select a 5-15 second part of the recording, with the transcript of just that part."
        )));
    }
    let keep = wav.len() - wav.len() % hop;
    wav.truncate(keep);
    let aligned = rms(&wav);
    validate(&wav, aligned)?;
    Ok(PreparedReference {
        audio: wav,
        rms: aligned / input_gain,
        input_gain,
        original_seconds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_clip_is_lifted_and_aligned() {
        let x: Vec<f32> = (0..30_000)
            .map(|i| 0.02 * (i as f32 * 0.05).sin())
            .collect();
        let p = prepare_reference(&x, 24_000, 960, false).unwrap();
        assert_eq!(p.audio.len() % 960, 0);
        assert!((p.input_gain - 0.1 / rms(&x)).abs() < 1e-3);
        assert!((p.rms - rms(&x)).abs() < 1e-3);
    }

    #[test]
    fn silence_is_rejected() {
        assert!(prepare_reference(&vec![0.0; 48_000], 24_000, 960, true).is_err());
        assert!(prepare_reference(&[], 24_000, 960, true).is_err());
    }

    #[test]
    fn long_clips() {
        let tone = |secs: usize| -> Vec<f32> { (0..24_000 * secs).map(|i| 0.2 * (i as f32 * 0.05).sin()).collect() };
        // over 20 s is allowed (upstream only warns), over 40 s is refused
        assert!(prepare_reference(&tone(25), 24_000, 960, true).is_ok());
        assert!(prepare_reference(&tone(45), 24_000, 960, true).is_err());
    }
}
