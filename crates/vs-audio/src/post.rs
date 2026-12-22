//! Finishing a generated take: joining pieces, trimming long pauses, volume,
//! fades and padding.
//!
//! Based on VoiceStudio's `_post_process_audio`, `fade_and_pad_audio` and
//! `cross_fade_chunks`, with two fixes for problems heard in VoiceStudio
//! output: pieces of a long text are blended into each other instead of being
//! separated by 100 ms of digital silence, and shortened pauses are joined
//! with a short crossfade instead of a hard cut (no clicks).

/// Append `next` to `out`, overlapping the last `n` samples of `out` with the
/// first `n` of `next` using an equal-power crossfade.
pub fn append_crossfaded(out: &mut Vec<f32>, next: &[f32], n: usize) {
    let n = n.min(out.len()).min(next.len());
    if n == 0 {
        out.extend_from_slice(next);
        return;
    }
    let start = out.len() - n;
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let a = (t * std::f32::consts::FRAC_PI_2).cos();
        let b = (t * std::f32::consts::FRAC_PI_2).sin();
        out[start + i] = out[start + i] * a + next[i] * b;
    }
    out.extend_from_slice(&next[n..]);
}

/// Join separately generated pieces with a crossfade (default 60 ms), so the
/// background sound continues instead of dropping to silence.
pub fn join_chunks(chunks: &[Vec<f32>], rate: u32, crossfade_ms: u32) -> Vec<f32> {
    let n = rate as usize * crossfade_ms as usize / 1000;
    let mut out = Vec::new();
    for c in chunks {
        append_crossfaded(&mut out, c, n);
    }
    out
}

/// Short fade-in / fade-out and silence padding at both ends
/// (VoiceStudio defaults: 15 ms in, 100 ms out, 100 ms padding).
pub fn fade_and_pad(audio: &[f32], rate: u32) -> Vec<f32> {
    if audio.is_empty() {
        return Vec::new();
    }
    let fade_in = (0.015 * rate as f64) as usize;
    let fade_out = (0.1 * rate as f64) as usize;
    let pad = (0.1 * rate as f64) as usize;
    let mut x = audio.to_vec();
    let half = x.len() / 2;
    let k = fade_in.min(half);
    for i in 0..k {
        x[i] *= if k > 1 {
            i as f32 / (k - 1) as f32
        } else {
            0.0
        };
    }
    let k = fade_out.min(half);
    let n = x.len();
    for i in 0..k {
        x[n - k + i] *= if k > 1 {
            1.0 - i as f32 / (k - 1) as f32
        } else {
            0.0
        };
    }
    let mut out = vec![0f32; pad];
    out.extend(x);
    out.extend(std::iter::repeat(0f32).take(pad));
    out
}

/// Settings for finishing a take.
#[derive(Debug, Clone, Copy)]
pub struct FinishOptions {
    /// Shorten pauses longer than this (ms); 0 keeps pauses as generated.
    pub max_pause_ms: i64,
    /// RMS of the cloning reference, if any (quiet references keep their level).
    pub ref_rms: Option<f32>,
}

impl Default for FinishOptions {
    fn default() -> Self {
        Self {
            max_pause_ms: 500,
            ref_rms: None,
        }
    }
}

/// The finishing pass applied to every generated take.
pub fn finish(audio: &[f32], rate: u32, opts: FinishOptions) -> Vec<f32> {
    let mut x = if opts.max_pause_ms > 0 {
        safe_trim(audio, rate, opts.max_pause_ms)
    } else {
        audio.to_vec()
    };
    match opts.ref_rms {
        Some(r) if r < 0.1 => x.iter_mut().for_each(|v| *v *= r / 0.1),
        Some(_) => {}
        None => {
            let peak = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            if peak > 1e-6 {
                x.iter_mut().for_each(|v| *v *= 0.5 / peak);
            }
        }
    }
    fade_and_pad(&x, rate)
}

/// `remove_silence_safe` with crossfaded splices.
fn safe_trim(audio: &[f32], rate: u32, mid: i64) -> Vec<f32> {
    if audio.is_empty() {
        return Vec::new();
    }
    let floor = ((0.5 * rate as f64) as usize).min(audio.len()).max(1);
    for thresh in [-50.0, -60.0, -70.0] {
        let t = crate::silence::remove_silence_with(audio, rate, mid, 100, 100, thresh, 8);
        if t.len() >= floor {
            return t;
        }
    }
    audio.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossfade_keeps_level_and_length() {
        let a = vec![0.5f32; 1000];
        let b = vec![0.5f32; 1000];
        let mut out = a.clone();
        append_crossfaded(&mut out, &b, 100);
        assert_eq!(out.len(), 1900);
        // equal-power fade of two equal signals never drops to zero
        assert!(out.iter().all(|&v| v > 0.4));
    }

    #[test]
    fn join_has_no_digital_silence() {
        let tone = |n: usize| {
            (0..n)
                .map(|i| 0.01 * (i as f32 * 0.7).sin() + 0.002)
                .collect::<Vec<f32>>()
        };
        let j = join_chunks(&[tone(24000), tone(24000), tone(24000)], 24000, 60);
        assert_eq!(j.len(), 72000 - 2 * 1440);
        // no run of 10 ms at exactly zero
        assert!(!j.windows(240).any(|w| w.iter().all(|&v| v == 0.0)));
    }

    #[test]
    fn fade_and_pad_shape() {
        let x = vec![1.0f32; 24000];
        let y = fade_and_pad(&x, 24000);
        assert_eq!(y.len(), 24000 + 4800);
        assert_eq!(y[0], 0.0);
        assert_eq!(y[2400], 0.0); // start of fade-in
        assert!((y[2400 + 12000] - 1.0).abs() < 1e-6);
        assert_eq!(*y.last().unwrap(), 0.0);
    }

    #[test]
    fn finish_normalises_design_voice() {
        let x: Vec<f32> = (0..24000).map(|i| 0.9 * (i as f32 * 0.05).sin()).collect();
        let y = finish(
            &x,
            24000,
            FinishOptions {
                max_pause_ms: 0,
                ref_rms: None,
            },
        );
        let peak = y.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!((peak - 0.5).abs() < 1e-3);
    }
}
