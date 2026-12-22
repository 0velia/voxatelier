//! Silence trimming, an exact port of the pydub logic VoiceStudio uses
//! (`remove_silence`, `remove_silence_safe` in `omnivoice/utils/audio.py`).
//!
//! pydub works on 16-bit samples with millisecond positions, so this does too:
//! the output is quantised to 16 bits exactly like the reference.

/// Mono 16-bit audio addressed in milliseconds, like `pydub.AudioSegment`.
#[derive(Clone, Debug)]
struct Segment {
    data: Vec<i16>,
    rate: u32,
}

fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

impl Segment {
    fn len_ms(&self) -> i64 {
        round_half_even(1000.0 * (self.data.len() as f64 / self.rate as f64)) as i64
    }

    fn frame_index(&self, ms: i64) -> usize {
        (ms as f64 * (self.rate as f64 / 1000.0)) as usize
    }

    /// `seg[start:end]` in milliseconds.
    fn slice(&self, start: i64, end: i64) -> Segment {
        let len = self.len_ms();
        let start = start.min(len).max(0);
        let end = end.min(len).max(start);
        let a = self.frame_index(start);
        let b = self.frame_index(end);
        let mut data: Vec<i16> = self.data[a.min(self.data.len())..b.min(self.data.len())].to_vec();
        // pydub pads a few missing frames with silence at the very end
        if b > a && data.len() < b - a {
            data.resize(b - a, 0);
        }
        Segment {
            data,
            rate: self.rate,
        }
    }

    /// `audioop.rms`: integer (truncated) root mean square.
    fn rms(&self) -> f64 {
        if self.data.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.data.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum / self.data.len() as f64).sqrt().trunc()
    }

    fn dbfs(&self) -> f64 {
        let rms = self.rms();
        if rms == 0.0 {
            f64::NEG_INFINITY
        } else {
            20.0 * (rms / 32768.0).log10()
        }
    }

    fn reversed(&self) -> Segment {
        let mut d = self.data.clone();
        d.reverse();
        Segment {
            data: d,
            rate: self.rate,
        }
    }
}

fn db_to_float(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

fn detect_silence(
    seg: &Segment,
    min_silence_len: i64,
    silence_thresh: f64,
    seek_step: i64,
) -> Vec<(i64, i64)> {
    let seg_len = seg.len_ms();
    if seg_len < min_silence_len {
        return vec![];
    }
    let thresh = db_to_float(silence_thresh) * 32768.0;
    let last_slice_start = seg_len - min_silence_len;
    let mut starts: Vec<i64> = (0..=last_slice_start).step_by(seek_step as usize).collect();
    if last_slice_start % seek_step != 0 {
        starts.push(last_slice_start);
    }
    let silent: Vec<i64> = starts
        .into_iter()
        .filter(|&i| seg.slice(i, i + min_silence_len).rms() <= thresh)
        .collect();
    if silent.is_empty() {
        return vec![];
    }
    let mut ranges = Vec::new();
    let mut prev = silent[0];
    let mut range_start = prev;
    for &s in &silent[1..] {
        let continuous = s == prev + seek_step;
        let has_gap = s > prev + min_silence_len;
        if !continuous && has_gap {
            ranges.push((range_start, prev + min_silence_len));
            range_start = s;
        }
        prev = s;
    }
    ranges.push((range_start, prev + min_silence_len));
    ranges
}

fn detect_nonsilent(
    seg: &Segment,
    min_silence_len: i64,
    silence_thresh: f64,
    seek_step: i64,
) -> Vec<(i64, i64)> {
    let silent = detect_silence(seg, min_silence_len, silence_thresh, seek_step);
    let len = seg.len_ms();
    if silent.is_empty() {
        return vec![(0, len)];
    }
    if silent[0].0 == 0 && silent[0].1 == len {
        return vec![];
    }
    let mut out = Vec::new();
    let mut prev_end = 0;
    for &(s, e) in &silent {
        out.push((prev_end, s));
        prev_end = e;
    }
    if silent.last().unwrap().1 != len {
        out.push((prev_end, len));
    }
    if out.first() == Some(&(0, 0)) {
        out.remove(0);
    }
    out
}

fn split_on_silence(
    seg: &Segment,
    min_silence_len: i64,
    silence_thresh: f64,
    keep: i64,
    seek_step: i64,
) -> Vec<Segment> {
    let mut ranges: Vec<(i64, i64)> =
        detect_nonsilent(seg, min_silence_len, silence_thresh, seek_step)
            .into_iter()
            .map(|(s, e)| (s - keep, e + keep))
            .collect();
    for i in 0..ranges.len().saturating_sub(1) {
        let last_end = ranges[i].1;
        let next_start = ranges[i + 1].0;
        if next_start < last_end {
            let mid = (last_end + next_start).div_euclid(2);
            ranges[i].1 = mid;
            ranges[i + 1].0 = mid;
        }
    }
    let len = seg.len_ms();
    ranges
        .into_iter()
        .map(|(s, e)| seg.slice(s.max(0), e.min(len)))
        .collect()
}

fn detect_leading_silence(seg: &Segment, threshold: f64, chunk: i64) -> i64 {
    let len = seg.len_ms();
    let mut trim = 0;
    while trim < len && seg.slice(trim, trim + chunk).dbfs() < threshold {
        trim += chunk;
    }
    trim.min(len)
}

fn remove_edges(seg: Segment, lead: i64, trail: i64, threshold: f64) -> Segment {
    let start = (detect_leading_silence(&seg, threshold, 10) - lead).max(0);
    let seg = seg.slice(start, seg.len_ms());
    let rev = seg.reversed();
    let start = (detect_leading_silence(&rev, threshold, 10) - trail).max(0);
    rev.slice(start, rev.len_ms()).reversed()
}

fn to_i16(x: &[f32]) -> Vec<i16> {
    // numpy: (x * 32768).clip(-32768, 32767).astype(int16) truncates toward zero
    x.iter()
        .map(|&v| (v * 32768.0).clamp(-32768.0, 32767.0) as i16)
        .collect()
}

fn to_f32(x: &[i16]) -> Vec<f32> {
    x.iter().map(|&v| v as f32 / 32768.0).collect()
}

/// `remove_silence`: drop pauses longer than `mid_sil` ms (keeping `mid_sil`
/// ms around speech), then trim the edges to `lead_sil` / `trail_sil` ms.
pub fn remove_silence(
    audio: &[f32],
    rate: u32,
    mid_sil: i64,
    lead_sil: i64,
    trail_sil: i64,
    thresh_db: f64,
) -> Vec<f32> {
    remove_silence_with(audio, rate, mid_sil, lead_sil, trail_sil, thresh_db, 0)
}

/// Like [`remove_silence`], but where a pause is shortened the two sides are
/// joined with a `splice_ms` crossfade instead of butted together, which
/// avoids the click a hard cut makes. `splice_ms = 0` is the exact pydub
/// behaviour (used for cloning references).
pub fn remove_silence_with(
    audio: &[f32],
    rate: u32,
    mid_sil: i64,
    lead_sil: i64,
    trail_sil: i64,
    thresh_db: f64,
    splice_ms: u32,
) -> Vec<f32> {
    let mut seg = Segment {
        data: to_i16(audio),
        rate,
    };
    if mid_sil > 0 {
        let parts = split_on_silence(&seg, mid_sil, thresh_db, mid_sil, 10);
        let data = if splice_ms == 0 {
            parts.into_iter().flat_map(|p| p.data).collect()
        } else {
            let n = rate as usize * splice_ms as usize / 1000;
            let mut out: Vec<f32> = Vec::new();
            for p in parts {
                crate::post::append_crossfaded(&mut out, &to_f32(&p.data), n);
            }
            to_i16(&out)
        };
        seg = Segment { data, rate };
    }
    to_f32(&remove_edges(seg, lead_sil, trail_sil, thresh_db).data)
}

/// `remove_silence_safe`: retry gentler thresholds rather than ever removing
/// (almost) the whole clip; fall back to the untouched audio.
pub fn remove_silence_safe(
    audio: &[f32],
    rate: u32,
    mid_sil: i64,
    lead_sil: i64,
    trail_sil: i64,
) -> Vec<f32> {
    if audio.is_empty() {
        return Vec::new();
    }
    let floor = ((0.5 * rate as f64) as usize).min(audio.len()).max(1);
    for thresh in [-50.0, -60.0, -70.0] {
        let trimmed = remove_silence(audio, rate, mid_sil, lead_sil, trail_sil, thresh);
        if trimmed.len() >= floor {
            return trimmed;
        }
    }
    audio.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(ms: usize, rate: u32, amp: f32) -> Vec<f32> {
        let n = ms * rate as usize / 1000;
        (0..n).map(|i| amp * (i as f32 * 0.3).sin()).collect()
    }

    #[test]
    fn trims_long_pause_and_edges() {
        let r = 24000;
        let mut x = vec![0f32; 500 * 24]; // 500 ms silence
        x.extend(tone(400, r, 0.3));
        x.extend(vec![0f32; 1000 * 24]); // 1 s pause
        x.extend(tone(400, r, 0.3));
        x.extend(vec![0f32; 500 * 24]);
        let y = remove_silence(&x, r, 200, 100, 200, -50.0);
        let ms = y.len() as f64 / 24.0;
        // 100 lead + 400 + (200 + 200 kept around the pause) + 400 + 200 trail
        assert!((ms - 1500.0).abs() <= 20.0, "got {ms} ms");
    }

    #[test]
    fn quiet_clip_is_never_emptied() {
        let x = tone(1000, 24000, 0.001); // about -63 dBFS
        let y = remove_silence_safe(&x, 24000, 200, 100, 200);
        assert!(y.len() >= 12000);
    }
}
