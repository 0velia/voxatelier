//! Iterative masked decoding (`_generate_iterative` in k2-fsa/OmniVoice).
//!
//! All target audio slots start as the mask token. Each step runs the model
//! with and without the text condition (classifier-free guidance), predicts
//! every slot, and keeps the most confident predictions, filling earlier
//! codebooks first. After `num_step` steps every slot is filled.

use candle_core::{Result, Tensor, D};

use crate::lm::{log_softmax, OmniVoiceLm};

/// Decoding settings; defaults match `OmniVoiceGenerationConfig`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeConfig {
    pub num_step: usize,
    pub guidance_scale: f32,
    pub t_shift: f32,
    pub layer_penalty_factor: f32,
    pub position_temperature: f32,
    /// 0 = greedy token choice.
    pub class_temperature: f32,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            num_step: 32,
            guidance_scale: 2.0,
            t_shift: 0.1,
            layer_penalty_factor: 5.0,
            position_temperature: 5.0,
            class_temperature: 0.0,
        }
    }
}

impl DecodeConfig {
    /// Fully deterministic settings, used to compare against the reference.
    pub fn greedy() -> Self {
        Self {
            position_temperature: 0.0,
            class_temperature: 0.0,
            ..Self::default()
        }
    }
}

/// Small seedable PRNG (xoshiro256++), uniform floats in [0, 1).
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let r = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }

    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
    }

    /// Standard Gumbel noise as in the reference `_gumbel_sample`.
    pub fn gumbel(&mut self) -> f32 {
        let u = self.uniform();
        -(-(u + 1e-10).ln() + 1e-10).ln()
    }
}

/// `torch.linspace(start, end, steps)` in float32, CPU algorithm.
fn linspace_f32(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / (steps - 1) as f32;
    let halfway = steps / 2;
    (0..steps)
        .map(|i| {
            if i < halfway {
                start + step * i as f32
            } else {
                end - step * (steps - i - 1) as f32
            }
        })
        .collect()
}

/// `_get_time_steps(0, 1, n, t_shift)`: `n + 1` points, float32 like the reference.
pub fn time_steps(n: usize, t_shift: f32) -> Vec<f32> {
    linspace_f32(0.0, 1.0, n + 1)
        .into_iter()
        .map(|t| (t_shift * t) / (1.0f32 + (t_shift - 1.0) * t))
        .collect()
}

/// How many slots to unmask at each step for `total` slots.
pub fn schedule(total: usize, num_step: usize, t_shift: f32) -> Vec<usize> {
    // The reference calls `_get_time_steps(num_step=num_step + 1)`, i.e.
    // num_step + 2 points; the final interval is never used and the last
    // step takes whatever is left.
    let ts = time_steps(num_step + 1, t_shift);
    let mut rem = total;
    let mut out = Vec::with_capacity(num_step);
    for step in 0..num_step {
        let n = if step == num_step - 1 {
            rem
        } else {
            let frac = ts[step + 1] as f64 - ts[step] as f64;
            ((total as f64 * frac).ceil() as usize).min(rem)
        };
        out.push(n);
        rem -= n;
    }
    out
}

/// Per-step model inputs that do not change while decoding one chunk.
pub struct ChunkPrompt<'a> {
    /// Style + text token ids (cond row prefix).
    pub text_ids: &'a [u32],
    /// Reference audio codes, `K` rows of equal length (cloning), or empty.
    pub ref_codes: &'a [Vec<u32>],
    /// Number of 25 Hz frames to generate.
    pub target_len: usize,
}

/// Decode one chunk. Returns `K` rows of `target_len` codes.
///
/// `on_step(step, num_steps)` is called after every step; returning `false`
/// stops early with `Ok(None)`.
pub fn decode(
    lm: &OmniVoiceLm,
    prompt: &ChunkPrompt<'_>,
    cfg: &DecodeConfig,
    mask_id: u32,
    num_codebooks: usize,
    rng: &mut Rng,
    on_step: &mut dyn FnMut(usize, usize) -> bool,
) -> Result<Option<Vec<Vec<u32>>>> {
    let k = num_codebooks;
    let t = prompt.target_len;
    let dev = lm.device().clone();
    let ref_len = prompt.ref_codes.first().map_or(0, Vec::len);

    let mut tokens = vec![mask_id; k * t]; // [K, T] row-major
    let sched = schedule(k * t, cfg.num_step, cfg.t_shift);

    for (step, &n_unmask) in sched.iter().enumerate() {
        let _pool = vs_device::Pool::new();
        if n_unmask == 0 {
            if !on_step(step + 1, cfg.num_step) {
                return Ok(None);
            }
            continue;
        }
        // cond row: [ref | target], uncond row: [target]
        let mut cond_audio = Vec::with_capacity(k * (ref_len + t));
        for row in 0..k {
            if ref_len > 0 {
                cond_audio.extend_from_slice(&prompt.ref_codes[row]);
            }
            cond_audio.extend_from_slice(&tokens[row * t..(row + 1) * t]);
        }
        let cond_audio = Tensor::from_vec(cond_audio, (k, ref_len + t), &dev)?;
        let uncond_audio = Tensor::from_vec(tokens.clone(), (k, t), &dev)?;

        let c_logits = lm.audio_logits(prompt.text_ids, &cond_audio, t)?; // [K, T, V]
        let log_probs = if cfg.guidance_scale != 0.0 {
            let u_logits = lm.audio_logits(&[], &uncond_audio, t)?;
            let c = log_softmax(&c_logits)?;
            let u = log_softmax(&u_logits)?;
            let g = cfg.guidance_scale as f64;
            log_softmax(&(&c + ((&c - &u)? * g)?)?)?
        } else {
            log_softmax(&c_logits)?
        };
        let v = log_probs.dim(D::Minus1)?;
        // the mask token itself can never be predicted
        let mut bias = vec![0f32; v];
        bias[mask_id as usize] = f32::NEG_INFINITY;
        let log_probs = log_probs.broadcast_add(&Tensor::from_vec(bias, v, &dev)?)?;

        let confidence: Vec<f32> = log_probs.max(D::Minus1)?.flatten_all()?.to_vec1()?;
        let pred: Vec<u32> = if cfg.class_temperature > 0.0 {
            sample_classes(&log_probs, cfg.class_temperature, rng)?
        } else {
            log_probs.argmax(D::Minus1)?.flatten_all()?.to_vec1()?
        };

        // position scores: confidence, penalised for later codebooks
        let mut scores: Vec<(f32, usize)> = Vec::with_capacity(k * t);
        for idx in 0..k * t {
            let layer = (idx / t) as f32;
            let mut s = confidence[idx] - layer * cfg.layer_penalty_factor;
            if cfg.position_temperature > 0.0 {
                s = s / cfg.position_temperature + rng.gumbel();
            }
            if tokens[idx] != mask_id {
                s = f32::NEG_INFINITY;
            }
            scores.push((s, idx));
        }
        // top-k by score (ties: lower index first)
        let n = n_unmask.min(scores.len());
        scores.select_nth_unstable_by(n.saturating_sub(1), |a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        for &(_, idx) in &scores[..n] {
            tokens[idx] = pred[idx];
        }
        if !on_step(step + 1, cfg.num_step) {
            return Ok(None);
        }
    }
    Ok(Some(tokens.chunks(t).map(<[u32]>::to_vec).collect()))
}

/// Stochastic class choice: keep the top 10% of the vocabulary, add Gumbel
/// noise scaled by `temperature`, take the argmax.
fn sample_classes(log_probs: &Tensor, temperature: f32, rng: &mut Rng) -> Result<Vec<u32>> {
    let v = log_probs.dim(D::Minus1)?;
    let rows: Vec<Vec<f32>> = log_probs.flatten_to(1)?.to_vec2()?;
    let keep = (0.1 * v as f64).ceil() as usize;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let mut sorted = row.clone();
        sorted.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let threshold = sorted[keep - 1];
        let mut best = (f32::NEG_INFINITY, 0u32);
        for (i, &x) in row.iter().enumerate() {
            let filtered = if x >= threshold { x } else { f32::NEG_INFINITY };
            let s = filtered / temperature + rng.gumbel();
            if s > best.0 {
                best = (s, i as u32);
            }
        }
        out.push(best.1);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linspace_matches_torch() {
        let l = linspace_f32(0.0, 1.0, 33);
        assert_eq!(l[0], 0.0);
        assert_eq!(l[32], 1.0);
        assert_eq!(l.len(), 33);
    }

    #[test]
    fn schedule_unmasks_everything() {
        for t in [1usize, 7, 50, 251, 400] {
            let s = schedule(t * 8, 32, 0.1);
            assert_eq!(s.len(), 32);
            assert_eq!(s.iter().sum::<usize>(), t * 8);
        }
    }

    #[test]
    fn schedule_back_loads_with_small_shift() {
        // t_shift = 0.1 unmasks few slots early and most in the last steps
        let s = schedule(800, 32, 0.1);
        assert!(s[0] < s[31]);
        // float32 reference computed like torch.linspace + the reference formula
        let want = [
            3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 8, 9, 9, 10, 12, 13, 15, 17, 19, 23, 27,
            32, 39, 50, 64, 87, 297,
        ];
        assert_eq!(s, want);
    }

    #[test]
    fn rng_is_reproducible() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        for _ in 0..100 {
            let x = a.uniform();
            assert_eq!(x, b.uniform());
            assert!((0.0..1.0).contains(&x));
        }
    }
}
