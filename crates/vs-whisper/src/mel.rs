//! The log-mel picture of the sound that Whisper listens to, as made by
//! `WhisperFeatureExtractor` (16 kHz, 400-sample Hann window, hop 160).

use std::f64::consts::PI;

pub const RATE: u32 = 16_000;
/// Whisper always looks at 30 seconds; shorter clips are filled with silence.
pub const WINDOW: usize = 30 * RATE as usize;
const FFT: usize = 400;
const HOP: usize = 160;
const BINS: usize = FFT / 2 + 1;
pub const FRAMES: usize = WINDOW / HOP;

fn hz_to_mel(f: f64) -> f64 {
    if f < 1000.0 { f * 3.0 / 200.0 } else { 15.0 + (f / 1000.0).ln() * 27.0 / 6.4f64.ln() }
}

fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 { m * 200.0 / 3.0 } else { 1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp() }
}

/// Slaney-style triangles, `[mels][bins]`.
fn filters(mels: usize) -> Vec<[f64; BINS]> {
    let top = hz_to_mel(RATE as f64 / 2.0);
    let edges: Vec<f64> = (0..mels + 2).map(|i| mel_to_hz(top * i as f64 / (mels + 1) as f64)).collect();
    edges
        .windows(3)
        .map(|e| {
            let (lo, mid, hi) = (e[0], e[1], e[2]);
            std::array::from_fn(|b| {
                let f = b as f64 * RATE as f64 / FFT as f64;
                ((f - lo) / (mid - lo)).min((hi - f) / (hi - mid)).max(0.0) * 2.0 / (hi - lo)
            })
        })
        .collect()
}

/// `mels * FRAMES` values, one mel band after the other. Longer sound is cut.
pub fn log_mel(samples: &[f32], mels: usize) -> Vec<f32> {
    let at = |i: isize| {
        // the edges are mirrored, as torch.stft does with center=True
        let n = WINDOW as isize;
        let i = if i < 0 { -i } else if i >= n { 2 * (n - 1) - i } else { i };
        samples.get(i as usize).map_or(0.0, |&x| x as f64)
    };
    let table: Vec<(f64, f64)> = (0..FFT).map(|i| (2.0 * PI * i as f64 / FFT as f64).sin_cos()).collect();
    let filters = filters(mels);
    let mut out = vec![-10f32; mels * FRAMES];
    for t in 0..FRAMES {
        let start = (t * HOP) as isize - (FFT / 2) as isize;
        let frame: [f64; FFT] = std::array::from_fn(|i| at(start + i as isize) * (0.5 - 0.5 * table[i].1));
        if frame.iter().all(|&x| x == 0.0) {
            continue;
        }
        let power: [f64; BINS] = std::array::from_fn(|k| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, x) in frame.iter().enumerate() {
                let (s, c) = table[i * k % FFT];
                re += x * c;
                im += x * s;
            }
            re * re + im * im
        });
        for (m, f) in filters.iter().enumerate() {
            let e: f64 = f.iter().zip(&power).map(|(a, b)| a * b).sum();
            out[m * FRAMES + t] = e.max(1e-10).log10() as f32;
        }
    }
    let floor = out.iter().fold(f32::MIN, |a, &b| a.max(b)) - 8.0;
    for x in &mut out {
        *x = (x.max(floor) + 4.0) / 4.0;
    }
    out
}
