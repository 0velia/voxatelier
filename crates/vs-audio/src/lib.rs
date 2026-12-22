//! Audio helpers for voxatelier: reading any common audio file, WAV
//! writing, torchaudio-compatible resampling and pydub-compatible silence
//! trimming.

use std::path::Path;

pub mod decode;
pub mod fx;
pub mod post;
pub mod resample;
pub mod silence;

pub use decode::load_audio;
pub use resample::resample;

#[derive(Debug, thiserror::Error)]
pub enum AudioError {
    #[error("WAV file {path}: {source}")]
    Wav { path: String, source: hound::Error },
    #[error("cannot read audio file {path}: {msg}")]
    Decode { path: String, msg: String },
}

/// Mono samples in [-1, 1] and their sample rate.
#[derive(Debug, Clone, PartialEq)]
pub struct Wave {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Write mono audio as a 32-bit float WAV file.
pub fn write_wav_f32(
    path: impl AsRef<Path>,
    samples: &[f32],
    sample_rate: u32,
) -> Result<(), AudioError> {
    let path = path.as_ref();
    let err = |source| AudioError::Wav {
        path: path.display().to_string(),
        source,
    };
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(err)?;
    for &s in samples {
        w.write_sample(s).map_err(err)?;
    }
    w.finalize().map_err(err)
}

/// Write mono audio as a 16-bit PCM WAV file (widely compatible).
pub fn write_wav_i16(
    path: impl AsRef<Path>,
    samples: &[f32],
    sample_rate: u32,
) -> Result<(), AudioError> {
    let path = path.as_ref();
    let err = |source| AudioError::Wav {
        path: path.display().to_string(),
        source,
    };
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(err)?;
    for &s in samples {
        w.write_sample((s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .map_err(err)?;
    }
    w.finalize().map_err(err)
}

/// Read a WAV file and mix it down to mono.
pub fn read_wav(path: impl AsRef<Path>) -> Result<Wave, AudioError> {
    let path = path.as_ref();
    let err = |source| AudioError::Wav {
        path: path.display().to_string(),
        source,
    };
    let mut r = hound::WavReader::open(path).map_err(err)?;
    let spec = r.spec();
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>().map_err(err)?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()
                .map_err(err)?
        }
    };
    let ch = spec.channels.max(1) as usize;
    let samples = interleaved
        .chunks(ch)
        .map(|f| f.iter().sum::<f32>() / ch as f32)
        .collect();
    Ok(Wave {
        samples,
        sample_rate: spec.sample_rate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_round_trip() {
        let dir = std::env::temp_dir().join(format!("vs-audio-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let x: Vec<f32> = (0..2400).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let p = dir.join("a.wav");
        write_wav_f32(&p, &x, 24000).unwrap();
        let w = read_wav(&p).unwrap();
        assert_eq!(w.sample_rate, 24000);
        assert_eq!(w.samples, x);
        let p16 = dir.join("b.wav");
        write_wav_i16(&p16, &x, 24000).unwrap();
        let w16 = read_wav(&p16).unwrap();
        assert!(w16
            .samples
            .iter()
            .zip(&x)
            .all(|(a, b)| (a - b).abs() < 1e-4));
    }
}
