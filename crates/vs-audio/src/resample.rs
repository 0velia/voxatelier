//! Band-limited sinc resampling, a port of `torchaudio.functional.resample`
//! (default `sinc_interp_hann`, `lowpass_filter_width = 6`, `rolloff = 0.99`),
//! computed in f32 like torchaudio does for f32 input.

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Precomputed resampling kernel for one rate pair.
pub struct Resampler {
    orig: usize,
    new: usize,
    width: usize,
    /// `new` phases, each `2 * width + orig` taps.
    kernels: Vec<Vec<f32>>,
}

impl Resampler {
    pub fn new(orig_freq: u32, new_freq: u32) -> Self {
        let g = gcd(orig_freq, new_freq);
        let orig = (orig_freq / g) as usize;
        let new = (new_freq / g) as usize;
        const LPW: f32 = 6.0;
        const ROLLOFF: f64 = 0.99;
        let base_freq = orig.min(new) as f64 * ROLLOFF;
        let width = (LPW as f64 * orig as f64 / base_freq).ceil() as usize;
        let base_f = base_freq as f32;
        let scale = (base_freq / orig as f64) as f32;
        let pi = std::f32::consts::PI;
        let taps = 2 * width + orig;
        let mut kernels = Vec::with_capacity(new);
        for j in 0..new {
            let phase = -(j as f32) / new as f32;
            let mut k = Vec::with_capacity(taps);
            for i in 0..taps {
                let idx = (i as f32 - width as f32) / orig as f32;
                let mut t = (phase + idx) * base_f;
                t = t.clamp(-LPW, LPW);
                let w = (t * pi / LPW / 2.0).cos();
                let window = w * w;
                let t = t * pi;
                let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
                k.push(sinc * (window * scale));
            }
            kernels.push(k);
        }
        Self {
            orig,
            new,
            width,
            kernels,
        }
    }

    /// Resample one channel.
    pub fn process(&self, x: &[f32]) -> Vec<f32> {
        if self.orig == self.new {
            return x.to_vec();
        }
        let len = x.len();
        let taps = 2 * self.width + self.orig;
        // zero-pad `width` on the left and `width + orig` on the right
        let mut padded = vec![0f32; self.width];
        padded.extend_from_slice(x);
        padded.extend(std::iter::repeat(0f32).take(self.width + self.orig));
        let n_frames = (padded.len() - taps) / self.orig + 1;
        let target = ((self.new as f64 * len as f64) / self.orig as f64).ceil() as usize;
        let mut out = Vec::with_capacity(n_frames * self.new);
        'outer: for f in 0..n_frames {
            let seg = &padded[f * self.orig..f * self.orig + taps];
            for k in &self.kernels {
                if out.len() >= target {
                    break 'outer;
                }
                let mut acc = 0f32;
                for (a, b) in seg.iter().zip(k) {
                    acc += a * b;
                }
                out.push(acc);
            }
        }
        out.truncate(target);
        out
    }
}

/// Resample mono audio from `orig` Hz to `new` Hz.
pub fn resample(x: &[f32], orig: u32, new: u32) -> Vec<f32> {
    if orig == new {
        return x.to_vec();
    }
    Resampler::new(orig, new).process(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_follow_torchaudio() {
        let x = vec![0.1f32; 9600];
        assert_eq!(resample(&x, 24000, 16000).len(), 6400);
        assert_eq!(
            resample(&x, 44100, 24000).len(),
            (24000.0f64 * 9600.0 / 44100.0).ceil() as usize
        );
        assert_eq!(resample(&x, 16000, 16000).len(), 9600);
    }

    #[test]
    fn keeps_a_low_tone() {
        let sr_in = 24000.0;
        let x: Vec<f32> = (0..24000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr_in).sin())
            .collect();
        let y = resample(&x, 24000, 16000);
        // compare the middle against an ideal 440 Hz tone at 16 kHz
        let err: f32 = (2000..14000)
            .map(|i| (y[i] - (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin()).abs())
            .fold(0.0, f32::max);
        assert!(err < 0.02, "max err {err}");
    }
}
