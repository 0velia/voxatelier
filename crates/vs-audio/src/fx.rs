//! Post effects for a finished take: pitch, volume, pauses and sound effects.
//! All work on mono f32 audio and keep the sample rate.

use std::f32::consts::PI;

/// Sound effects offered in the app.
pub const EFFECTS: &[&str] = &[
    "None",
    "Telephone",
    "Radio",
    "Megaphone",
    "Small room",
    "Large hall",
    "Echo",
    "Underwater",
    "Robot",
];

/// Everything applied after generation. `Default` changes nothing.
#[derive(Debug, Clone, PartialEq)]
pub struct PostFx {
    /// Pitch shift in semitones (tempo unchanged).
    pub pitch_semitones: f32,
    /// Volume, 1.0 = unchanged. Peaks are softly limited.
    pub volume: f32,
    /// Silence before and after, seconds.
    pub pause_before: f32,
    pub pause_after: f32,
    /// One of [`EFFECTS`].
    pub effect: String,
}

impl Default for PostFx {
    fn default() -> Self {
        Self { pitch_semitones: 0.0, volume: 1.0, pause_before: 0.0, pause_after: 0.0, effect: "None".into() }
    }
}

impl PostFx {
    pub fn is_identity(&self) -> bool {
        *self == Self::default() || (self.pitch_semitones.abs() < 0.01 && (self.volume - 1.0).abs() < 0.001
            && self.pause_before <= 0.0 && self.pause_after <= 0.0 && (self.effect.is_empty() || self.effect == "None"))
    }

    pub fn apply(&self, x: &[f32], sr: u32) -> Vec<f32> {
        if self.is_identity() {
            return x.to_vec();
        }
        let mut y = if self.pitch_semitones.abs() >= 0.01 { pitch_shift(x, sr, self.pitch_semitones) } else { x.to_vec() };
        y = effect(&y, sr, &self.effect);
        if (self.volume - 1.0).abs() > 0.001 {
            y.iter_mut().for_each(|v| *v *= self.volume.max(0.0));
        }
        soft_limit(&mut y);
        let pre = (self.pause_before.max(0.0) * sr as f32) as usize;
        let post = (self.pause_after.max(0.0) * sr as f32) as usize;
        if pre > 0 || post > 0 {
            let mut out = vec![0.0; pre];
            out.extend_from_slice(&y);
            out.extend(std::iter::repeat_n(0.0, post));
            y = out;
        }
        y
    }
}

/// Keep peaks under ~0.98 with a soft knee from 0.8 instead of clipping.
pub fn soft_limit(x: &mut [f32]) {
    const T: f32 = 0.8;
    const R: f32 = 0.18;
    for v in x.iter_mut() {
        let a = v.abs();
        if a > T {
            *v = v.signum() * (T + R * ((a - T) / R).tanh());
        }
    }
}

// ------------------------------------------------------------ pitch

/// WSOLA time stretch: output is about `factor` times as long, same pitch.
pub fn time_stretch(x: &[f32], sr: u32, factor: f32) -> Vec<f32> {
    if x.is_empty() || (factor - 1.0).abs() < 1e-4 {
        return x.to_vec();
    }
    let n = ((sr as f32 * 0.030) as usize).max(64); // 30 ms frames
    let hop_out = n / 2;
    let hop_in = hop_out as f32 / factor;
    let tol = (sr as f32 * 0.010) as isize; // ±10 ms search
    let win: Vec<f32> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos()).collect();
    let out_len = (x.len() as f32 * factor) as usize;
    let mut out = vec![0.0f32; out_len + 2 * n];
    let mut norm = vec![0.0f32; out_len + 2 * n];
    let get = |i: isize| -> f32 { if i >= 0 && (i as usize) < x.len() { x[i as usize] } else { 0.0 } };

    let mut prev: isize = 0; // input position of the previous frame
    let mut k = 0usize;
    loop {
        let out_pos = k * hop_out;
        if out_pos >= out_len {
            break;
        }
        let nominal = (k as f32 * hop_in) as isize;
        let pos = if k == 0 {
            0
        } else {
            // best match to the natural continuation of the previous frame
            let target = prev + hop_out as isize;
            let mut best = nominal;
            let mut best_score = f32::MIN;
            let mut d = -tol;
            while d <= tol {
                let cand = nominal + d;
                let mut score = 0.0f32;
                let mut j = 0;
                while j < n {
                    score += get(target + j as isize) * get(cand + j as isize);
                    j += 4;
                }
                if score > best_score {
                    best_score = score;
                    best = cand;
                }
                d += 2;
            }
            best
        };
        for j in 0..n {
            out[out_pos + j] += get(pos + j as isize) * win[j];
            norm[out_pos + j] += win[j];
        }
        prev = pos;
        k += 1;
    }
    out.truncate(out_len);
    for (o, w) in out.iter_mut().zip(&norm) {
        if *w > 1e-3 {
            *o /= w;
        }
    }
    out
}

/// Cubic (Catmull-Rom) resampling to `len` samples.
fn resample_to(x: &[f32], len: usize) -> Vec<f32> {
    if x.is_empty() || len == 0 {
        return Vec::new();
    }
    let step = x.len() as f64 / len as f64;
    let at = |i: isize| -> f32 { x[i.clamp(0, x.len() as isize - 1) as usize] };
    (0..len)
        .map(|i| {
            let t = i as f64 * step;
            let i0 = t.floor() as isize;
            let f = (t - i0 as f64) as f32;
            let (p0, p1, p2, p3) = (at(i0 - 1), at(i0), at(i0 + 1), at(i0 + 2));
            p1 + 0.5 * f * (p2 - p0 + f * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + f * (3.0 * (p1 - p2) + p3 - p0)))
        })
        .collect()
}

/// Shift pitch by `semitones` keeping the length.
pub fn pitch_shift(x: &[f32], sr: u32, semitones: f32) -> Vec<f32> {
    let r = 2f32.powf(semitones / 12.0);
    // stretch by r, then squeeze back: pitch rises by r
    let mut src = x.to_vec();
    if r > 1.0 {
        // the squeeze raises frequencies; keep them under Nyquist
        let mut lp = Biquad::lowpass(sr, (sr as f32 * 0.45 / r).min(sr as f32 * 0.45), 0.707);
        lp.run(&mut src);
    }
    let stretched = time_stretch(&src, sr, r);
    resample_to(&stretched, x.len())
}

// ------------------------------------------------------------ filters

#[derive(Clone)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn new(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0, z1: 0.0, z2: 0.0 }
    }
    fn parts(sr: u32, f: f32, q: f32) -> (f32, f32) {
        let w = 2.0 * PI * f.clamp(10.0, sr as f32 * 0.49) / sr as f32;
        (w.cos(), w.sin() / (2.0 * q))
    }
    fn lowpass(sr: u32, f: f32, q: f32) -> Self {
        let (c, a) = Self::parts(sr, f, q);
        Self::new((1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0, 1.0 + a, -2.0 * c, 1.0 - a)
    }
    fn highpass(sr: u32, f: f32, q: f32) -> Self {
        let (c, a) = Self::parts(sr, f, q);
        Self::new((1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0, 1.0 + a, -2.0 * c, 1.0 - a)
    }
    fn peak(sr: u32, f: f32, q: f32, db: f32) -> Self {
        let (c, a) = Self::parts(sr, f, q);
        let g = 10f32.powf(db / 40.0);
        Self::new(1.0 + a * g, -2.0 * c, 1.0 - a * g, 1.0 + a / g, -2.0 * c, 1.0 - a / g)
    }
    fn run(&mut self, x: &mut [f32]) {
        for v in x.iter_mut() {
            let y = self.b0 * *v + self.z1;
            self.z1 = self.b1 * *v - self.a1 * y + self.z2;
            self.z2 = self.b2 * *v - self.a2 * y;
            *v = y;
        }
    }
}

fn saturate(x: &mut [f32], drive: f32) {
    let k = drive.tanh();
    x.iter_mut().for_each(|v| *v = (*v * drive).tanh() / k);
}

fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

/// Match the loudness of `y` to `reference`.
fn match_level(y: &mut [f32], reference: f32) {
    let r = rms(y);
    if r > 1e-6 && reference > 1e-6 {
        let g = reference / r;
        y.iter_mut().for_each(|v| *v *= g);
    }
}

/// Schroeder reverb: parallel combs into series all-passes, mixed with the dry signal.
fn reverb(x: &[f32], sr: u32, size: f32, feedback: f32, wet: f32, tail_secs: f32) -> Vec<f32> {
    let tail = (tail_secs * sr as f32) as usize;
    let mut input = x.to_vec();
    input.extend(std::iter::repeat_n(0.0, tail));
    let combs_ms = [29.7, 37.1, 41.1, 43.7];
    let mut wet_sig = vec![0.0f32; input.len()];
    for ms in combs_ms {
        let d = ((ms * size / 1000.0) * sr as f32) as usize;
        let mut buf = vec![0.0f32; d.max(1)];
        let mut idx = 0;
        let mut lp = 0.0f32; // damping
        for (i, &v) in input.iter().enumerate() {
            let out = buf[idx];
            lp = out * 0.7 + lp * 0.3;
            buf[idx] = v + lp * feedback;
            idx = (idx + 1) % buf.len();
            wet_sig[i] += out * 0.25;
        }
    }
    for ms in [5.0f32, 1.7] {
        let d = ((ms / 1000.0) * sr as f32) as usize;
        let mut buf = vec![0.0f32; d.max(1)];
        let mut idx = 0;
        let g = 0.7;
        for v in wet_sig.iter_mut() {
            let b = buf[idx];
            let y = -g * *v + b;
            buf[idx] = *v + g * y;
            idx = (idx + 1) % buf.len();
            *v = y;
        }
    }
    let dry = 1.0 - wet * 0.5;
    input.iter().zip(&wet_sig).map(|(d, w)| d * dry + w * wet).collect()
}

/// Apply a named effect. Unknown names and "None" return the input.
pub fn effect(x: &[f32], sr: u32, name: &str) -> Vec<f32> {
    let level = rms(x);
    let mut y = x.to_vec();
    match name {
        "Telephone" => {
            Biquad::highpass(sr, 320.0, 0.707).run(&mut y);
            Biquad::highpass(sr, 320.0, 0.707).run(&mut y);
            Biquad::lowpass(sr, 3300.0, 0.707).run(&mut y);
            Biquad::lowpass(sr, 3300.0, 0.707).run(&mut y);
            Biquad::peak(sr, 1700.0, 1.0, 5.0).run(&mut y);
            saturate(&mut y, 2.5);
        }
        "Radio" => {
            Biquad::highpass(sr, 180.0, 0.707).run(&mut y);
            Biquad::lowpass(sr, 6000.0, 0.707).run(&mut y);
            Biquad::peak(sr, 2500.0, 0.9, 4.0).run(&mut y);
            Biquad::peak(sr, 120.0, 1.0, 3.0).run(&mut y);
            saturate(&mut y, 1.6);
        }
        "Megaphone" => {
            Biquad::highpass(sr, 600.0, 0.9).run(&mut y);
            Biquad::lowpass(sr, 3800.0, 0.9).run(&mut y);
            Biquad::peak(sr, 1500.0, 1.4, 9.0).run(&mut y);
            saturate(&mut y, 6.0);
            y = reverb(&y, sr, 0.6, 0.45, 0.15, 0.25);
        }
        "Small room" => y = reverb(&y, sr, 1.0, 0.62, 0.25, 0.4),
        "Large hall" => y = reverb(&y, sr, 1.9, 0.84, 0.38, 1.8),
        "Echo" => {
            let d = (0.28 * sr as f32) as usize;
            let tail = d * 4;
            y.extend(std::iter::repeat_n(0.0, tail));
            for i in d..y.len() {
                y[i] += y[i - d] * 0.38;
            }
        }
        "Underwater" => {
            Biquad::lowpass(sr, 550.0, 1.2).run(&mut y);
            Biquad::lowpass(sr, 700.0, 0.707).run(&mut y);
            // slow wobble
            for (i, v) in y.iter_mut().enumerate() {
                *v *= 0.85 + 0.15 * (2.0 * PI * 3.0 * i as f32 / sr as f32).sin();
            }
        }
        "Robot" => {
            let mut ring: Vec<f32> = y.iter().enumerate().map(|(i, v)| v * (2.0 * PI * 55.0 * i as f32 / sr as f32).sin()).collect();
            for (r, v) in ring.iter_mut().zip(&y) {
                *r = 0.75 * *r + 0.35 * v;
            }
            y = reverb(&ring, sr, 0.25, 0.5, 0.2, 0.1);
        }
        _ => return y,
    }
    match_level(&mut y, level);
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freq: f32, secs: f32, sr: u32) -> Vec<f32> {
        (0..(secs * sr as f32) as usize).map(|i| 0.5 * (2.0 * PI * freq * i as f32 / sr as f32).sin()).collect()
    }

    /// Frequency from zero crossings in the middle part.
    fn freq(x: &[f32], sr: u32) -> f32 {
        let m = &x[x.len() / 4..x.len() * 3 / 4];
        let z = m.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
        z as f32 * sr as f32 / m.len() as f32
    }

    #[test]
    fn pitch_keeps_length_and_moves_frequency() {
        let sr = 24_000;
        let x = tone(200.0, 2.0, sr);
        for st in [-5.0f32, 4.0, 12.0] {
            let y = pitch_shift(&x, sr, st);
            assert_eq!(y.len(), x.len());
            let want = 200.0 * 2f32.powf(st / 12.0);
            let got = freq(&y, sr);
            assert!((got - want).abs() / want < 0.04, "{st}: {got} vs {want}");
        }
    }

    #[test]
    fn stretch_length() {
        let sr = 24_000;
        let x = tone(150.0, 1.0, sr);
        let y = time_stretch(&x, sr, 1.5);
        assert_eq!(y.len(), 36_000);
        assert!((freq(&y, sr) - 150.0).abs() < 6.0);
    }

    #[test]
    fn volume_pauses_and_limit() {
        let sr = 24_000;
        let x = tone(300.0, 0.5, sr);
        let fx = PostFx { volume: 3.0, pause_before: 0.25, pause_after: 0.5, ..Default::default() };
        let y = fx.apply(&x, sr);
        assert_eq!(y.len(), x.len() + 6000 + 12000);
        assert!(y[..6000].iter().all(|&v| v == 0.0));
        assert!(y.iter().all(|v| v.abs() < 0.99));
        assert_eq!(PostFx::default().apply(&x, sr), x);
    }

    #[test]
    fn effects_are_finite_and_keep_level() {
        let sr = 24_000;
        let x = tone(220.0, 1.0, sr);
        for e in EFFECTS {
            let y = effect(&x, sr, e);
            assert!(y.len() >= x.len(), "{e}");
            assert!(y.iter().all(|v| v.is_finite()), "{e}");
            let r = rms(&y[..x.len()]);
            assert!(r > 0.05 && r < 1.0, "{e}: rms {r}");
        }
    }
}
