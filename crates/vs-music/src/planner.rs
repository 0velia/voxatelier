//! The ACE-Step 5 Hz "planner": a Qwen3 language model (acestep-5Hz-lm-*)
//! that writes the song's outline as audio codes, 5 per second, which the
//! music model then follows. It can also pick tempo, key and time signature.
//!
//! Prompt format and sampling follow the official handler
//! (`LLMHandler.build_formatted_prompt_with_cot`) and ComfyUI's
//! `generate_audio_codes`: classifier-free guidance on the audio-code logits
//! against an empty-plan prompt, top-p then temperature, exactly n codes.

use std::path::Path;

use candle_core::{DType, Device, Module, Tensor};
use candle_nn::kv_cache::KvCache;
use candle_nn::{embedding, linear_no_bias, rms_norm, Embedding, Linear, RmsNorm};

use crate::{Error, Result, Rng};

/// First audio-code token (<|audio_code_0|>); 64000 codes follow.
pub const AUDIO_START: u32 = 151669;
pub const AUDIO_CODES: usize = 64000;
pub const LM_INSTRUCTION: &str = "Generate audio semantic tokens based on the given conditions:";

#[derive(serde::Deserialize, Clone, Debug)]
pub struct LmConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
}

struct Attn {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    qn: RmsNorm,
    kn: RmsNorm,
    heads: usize,
    kv_heads: usize,
    hd: usize,
}

struct Block {
    ln1: RmsNorm,
    attn: Attn,
    ln2: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// One prompt's running state (KV caches and position).
pub struct Seq {
    caches: Vec<KvCache>,
    pos: usize,
}

pub struct Planner {
    embed: Embedding,
    blocks: Vec<Block>,
    norm: RmsNorm,
    inv_freq: Vec<f32>,
    /// Rows of the (tied) embedding for the audio codes: [64000, hidden].
    audio_head: Tensor,
    pub tokenizer: vs_text::Tokenizer,
    cfg: LmConfig,
    device: Device,
    dtype: DType,
}

impl Planner {
    /// `dir` holds config.json + model.safetensors; `tokenizer` is a Qwen3
    /// tokenizer.json (the text encoder's has the same base vocabulary).
    pub fn load(dir: &Path, tokenizer: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let cfg: LmConfig = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json")).map_err(|e| Error::Model(format!("planner config: {e}")))?,
        )
        .map_err(|e| Error::Model(format!("planner config: {e}")))?;
        let tokenizer = vs_text::Tokenizer::from_file(tokenizer).map_err(|e| Error::Model(e.to_string()))?;
        let vb = unsafe { vs_device::load_weights(&[dir.join("model.safetensors")], dtype, device)? };
        let vb = if vb.contains_tensor("model.embed_tokens.weight") { vb.pp("model") } else { vb };
        let c = &cfg;
        let blocks = (0..c.num_hidden_layers)
            .map(|i| {
                let b = vb.pp(format!("layers.{i}"));
                let a = b.pp("self_attn");
                let m = b.pp("mlp");
                Ok(Block {
                    ln1: rms_norm(c.hidden_size, c.rms_norm_eps, b.pp("input_layernorm"))?,
                    attn: Attn {
                        q: linear_no_bias(c.hidden_size, c.num_attention_heads * c.head_dim, a.pp("q_proj"))?,
                        k: linear_no_bias(c.hidden_size, c.num_key_value_heads * c.head_dim, a.pp("k_proj"))?,
                        v: linear_no_bias(c.hidden_size, c.num_key_value_heads * c.head_dim, a.pp("v_proj"))?,
                        o: linear_no_bias(c.num_attention_heads * c.head_dim, c.hidden_size, a.pp("o_proj"))?,
                        qn: rms_norm(c.head_dim, c.rms_norm_eps, a.pp("q_norm"))?,
                        kn: rms_norm(c.head_dim, c.rms_norm_eps, a.pp("k_norm"))?,
                        heads: c.num_attention_heads,
                        kv_heads: c.num_key_value_heads,
                        hd: c.head_dim,
                    },
                    ln2: rms_norm(c.hidden_size, c.rms_norm_eps, b.pp("post_attention_layernorm"))?,
                    gate: linear_no_bias(c.hidden_size, c.intermediate_size, m.pp("gate_proj"))?,
                    up: linear_no_bias(c.hidden_size, c.intermediate_size, m.pp("up_proj"))?,
                    down: linear_no_bias(c.intermediate_size, c.hidden_size, m.pp("down_proj"))?,
                })
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        let embed = embedding(c.vocab_size, c.hidden_size, vb.pp("embed_tokens"))?;
        if c.vocab_size < AUDIO_START as usize + AUDIO_CODES {
            return Err(Error::Model("this planner has no audio-code tokens".into()));
        }
        let audio_head = embed.embeddings().narrow(0, AUDIO_START as usize, AUDIO_CODES)?.contiguous()?;
        let d = c.head_dim;
        let inv_freq = (0..d).step_by(2).map(|i| 1.0 / (c.rope_theta.powf(i as f64 / d as f64)) as f32).collect();
        Ok(Self {
            embed,
            blocks,
            norm: rms_norm(c.hidden_size, c.rms_norm_eps, vb.pp("norm"))?,
            inv_freq,
            audio_head,
            tokenizer,
            cfg,
            device: device.clone(),
            dtype,
        })
    }

    pub fn new_seq(&self) -> Seq {
        Seq { caches: (0..self.cfg.num_hidden_layers).map(|_| KvCache::new(2, 4096)).collect(), pos: 0 }
    }

    fn rope(&self, start: usize, n: usize) -> candle_core::Result<(Tensor, Tensor)> {
        let half = self.inv_freq.len();
        let f: Vec<f32> = (start..start + n).flat_map(|p| self.inv_freq.iter().map(move |w| p as f32 * w)).collect();
        let f = Tensor::from_vec(f, (n, half), &self.device)?;
        Ok((f.cos()?.to_dtype(self.dtype)?, f.sin()?.to_dtype(self.dtype)?))
    }

    /// Feed tokens; returns the final-norm hidden state of the last one [hidden].
    pub fn feed(&self, seq: &mut Seq, ids: &[u32]) -> Result<Tensor> {
        let n = ids.len();
        let (cos, sin) = self.rope(seq.pos, n)?;
        let mut h = self.embed.forward(&Tensor::new(ids, &self.device)?.unsqueeze(0)?)?;
        let start = seq.pos;
        let total = start + n;
        // causal within the new tokens; all cached tokens are visible
        let mask = if n > 1 {
            let m: Vec<f32> = (0..n)
                .flat_map(|i| (0..total).map(move |j| if j > start + i { f32::NEG_INFINITY } else { 0.0 }))
                .collect();
            Some(Tensor::from_vec(m, (1, 1, n, total), &self.device)?)
        } else {
            None
        };
        for (b, cache) in self.blocks.iter().zip(seq.caches.iter_mut()) {
            let a = &b.attn;
            let x = b.ln1.forward(&h)?;
            let q = a.qn.forward(&a.q.forward(&x)?.reshape((1, n, a.heads, a.hd))?)?.transpose(1, 2)?.contiguous()?;
            let k = a.kn.forward(&a.k.forward(&x)?.reshape((1, n, a.kv_heads, a.hd))?)?.transpose(1, 2)?.contiguous()?;
            let v = a.v.forward(&x)?.reshape((1, n, a.kv_heads, a.hd))?.transpose(1, 2)?.contiguous()?;
            let q = candle_nn::rotary_emb::rope(&q, &cos, &sin)?;
            let k = candle_nn::rotary_emb::rope(&k, &cos, &sin)?;
            let (k, v) = cache.append(&k, &v)?;
            let rep = a.heads / a.kv_heads;
            let expand = |t: &Tensor| -> candle_core::Result<Tensor> {
                let (b_, h_, l_, d_) = t.dims4()?;
                t.unsqueeze(2)?.expand((b_, h_, rep, l_, d_))?.reshape((b_, h_ * rep, l_, d_))
            };
            let (k, v) = (expand(&k)?, expand(&v)?);
            let mut s = (q.matmul(&k.t()?.contiguous()?)?.to_dtype(DType::F32)? * (1.0 / (a.hd as f64).sqrt()))?;
            if let Some(m) = &mask {
                s = s.broadcast_add(m)?;
            }
            let p = candle_nn::ops::softmax_last_dim(&s)?.to_dtype(self.dtype)?;
            let o = p.matmul(&v.contiguous()?)?.transpose(1, 2)?.reshape((1, n, a.heads * a.hd))?;
            h = (h + a.o.forward(&o)?)?;
            let x = b.ln2.forward(&h)?;
            let g = candle_nn::ops::silu(&b.gate.forward(&x)?)?;
            h = (&h + b.down.forward(&(g * b.up.forward(&x)?)?)?)?;
        }
        seq.pos = total;
        Ok(self.norm.forward(&h.narrow(1, n - 1, 1)?)?.reshape(self.cfg.hidden_size)?)
    }

    /// Logits over the audio codes for a hidden state: [64000] f32.
    pub fn audio_logits(&self, h: &Tensor) -> Result<Vec<f32>> {
        Ok(self.audio_head.matmul(&h.unsqueeze(1)?)?.squeeze(1)?.to_dtype(DType::F32)?.to_vec1()?)
    }

    /// Logits over the whole vocabulary: [vocab] f32.
    pub fn all_logits(&self, h: &Tensor) -> Result<Vec<f32>> {
        Ok(self.embed.embeddings().matmul(&h.unsqueeze(1)?)?.squeeze(1)?.to_dtype(DType::F32)?.to_vec1()?)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    /// Choose tempo, key and time signature the way the model writes its plan
    /// ("<think>\nbpm: …\nduration: …\nkeyscale: …\n…"), one field at a time.
    pub fn choose_metas(&self, plan: &mut Plan, rng: &mut Rng, cancel: &mut dyn FnMut() -> bool) -> Result<()> {
        let mut seq = self.new_seq();
        let mut text = chat_prompt(&format!("# Caption\n{}\n\n# Lyric\n{}\n", plan.caption, plan.lyrics));
        text.push_str("<think>\n");
        let mut h = self.feed(&mut seq, &self.encode(&text))?; // replaced by each field's prefix
        let mut field = |me: &Self, seq: &mut Seq, h: &mut Tensor, prefix: &str| -> Result<String> {
            *h = me.feed(seq, &me.encode(prefix))?;
            let mut out = String::new();
            for _ in 0..8 {
                if cancel() {
                    return Err(Error::Cancelled);
                }
                let mut l = me.all_logits(h)?;
                // text only: no audio codes, no chat/think control tokens
                for x in l.iter_mut().skip(151643) {
                    *x = f32::NEG_INFINITY;
                }
                let id = sample(&mut l, 0.7, 0.9, rng) as u32;
                let piece = me.tokenizer.decode(&[id]);
                if piece.contains('\n') {
                    out.push_str(piece.split('\n').next().unwrap_or(""));
                    break;
                }
                out.push_str(&piece);
                *h = me.feed(seq, &[id])?;
            }
            Ok(out.trim().to_string())
        };
        if plan.bpm.is_none() {
            let v = field(self, &mut seq, &mut h, "bpm:")?;
            plan.bpm = v.parse::<u32>().ok().filter(|b| (30..=300).contains(b));
            // the rest of the plan is written after the model's own line
            let _ = self.feed(&mut seq, &self.encode("\n"))?;
        } else {
            self.feed(&mut seq, &self.encode(&format!("bpm: {}\n", plan.bpm.unwrap())))?;
        }
        self.feed(&mut seq, &self.encode(&format!("duration: {}\n", plan.seconds.round() as u32)))?;
        if plan.key.is_none() {
            let v = field(self, &mut seq, &mut h, "keyscale:")?;
            plan.key = normalize_key(&v);
            let _ = self.feed(&mut seq, &self.encode("\n"))?;
        } else {
            self.feed(&mut seq, &self.encode(&format!("keyscale: {}\n", plan.key.clone().unwrap())))?;
        }
        if plan.time_signature.is_none() {
            if let Some(l) = plan.language_line() {
                let _ = self.feed(&mut seq, &self.encode(&l))?;
            }
            let v = field(self, &mut seq, &mut h, "timesignature:")?;
            plan.time_signature = ["2", "3", "4", "6"].iter().find(|t| v.starts_with(**t)).map(|t| t.to_string());
        }
        Ok(())
    }

    /// Write `n` audio codes for the plan (5 per second of music).
    pub fn codes(
        &self,
        plan: &Plan,
        n: usize,
        cfg_scale: f32,
        temperature: f32,
        top_p: f32,
        rng: &mut Rng,
        progress: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<Vec<u32>> {
        let pos_text = chat_prompt(&format!("# Caption\n{}\n\n# Lyric\n{}\n", plan.caption, plan.lyrics)) + &plan.think() + "\n\n";
        let neg_text = chat_prompt("NO USER INPUT") + "<think>\n\n</think>\n\n";
        let mut pos = self.new_seq();
        let mut neg = self.new_seq();
        let mut hp = self.feed(&mut pos, &self.encode(&pos_text))?;
        let mut hn = self.feed(&mut neg, &self.encode(&neg_text))?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let _pool = vs_device::Pool::new();
            if !progress(i, n) {
                return Err(Error::Cancelled);
            }
            let lp = self.audio_logits(&hp)?;
            let mut l: Vec<f32> = if cfg_scale != 1.0 {
                let ln = self.audio_logits(&hn)?;
                lp.iter().zip(&ln).map(|(c, u)| u + cfg_scale * (c - u)).collect()
            } else {
                lp
            };
            let code = sample(&mut l, temperature, top_p, rng) as u32;
            out.push(code);
            let tok = [AUDIO_START + code];
            hp = self.feed(&mut pos, &tok)?;
            if cfg_scale != 1.0 {
                hn = self.feed(&mut neg, &tok)?;
            }
        }
        progress(n, n);
        Ok(out)
    }
}

/// The system + user turns and the assistant opener, as the chat template writes them.
pub fn chat_prompt(user: &str) -> String {
    format!("<|im_start|>system\n# Instruction\n{LM_INSTRUCTION}\n\n<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}

/// What the planner is told about the song.
#[derive(Clone, Debug)]
pub struct Plan {
    pub caption: String,
    /// Lyrics as the model sees them ("[Instrumental]" when there are none).
    pub lyrics: String,
    pub language: Option<String>,
    pub seconds: f32,
    pub bpm: Option<u32>,
    pub key: Option<String>,
    pub time_signature: Option<String>,
}

impl Plan {
    fn language_line(&self) -> Option<String> {
        self.language.as_ref().filter(|l| !l.is_empty() && *l != "unknown").map(|l| format!("language: {}\n", yaml_scalar(l)))
    }

    /// "<think>\n…\n</think>" with the known fields as sorted YAML, like the
    /// official `_format_metadata_as_cot` (the caption is left out, as ComfyUI does).
    pub fn think(&self) -> String {
        let mut lines = Vec::new();
        if let Some(b) = self.bpm {
            lines.push(format!("bpm: {b}"));
        }
        lines.push(format!("duration: {}", self.seconds.round() as u32));
        if let Some(k) = &self.key {
            lines.push(format!("keyscale: {k}"));
        }
        if let Some(l) = self.language_line() {
            lines.push(l.trim_end().to_string());
        }
        if let Some(t) = &self.time_signature {
            lines.push(format!("timesignature: {}", t.trim_end_matches("/4")));
        }
        format!("<think>\n{}\n</think>", lines.join("\n"))
    }
}

/// YAML would quote words like "no" (Norwegian) that read as booleans.
fn yaml_scalar(s: &str) -> String {
    match s.to_lowercase().as_str() {
        "y" | "n" | "yes" | "no" | "on" | "off" | "true" | "false" | "null" | "~" => format!("'{s}'"),
        _ => s.to_string(),
    }
}

/// "c# Minor " -> "C# minor"; None if it isn't a key.
pub fn normalize_key(v: &str) -> Option<String> {
    let mut it = v.split_whitespace();
    let note = it.next()?;
    let mode = it.next()?.to_lowercase();
    let mut c = note.chars();
    let letter = c.next()?.to_ascii_uppercase();
    if !('A'..='G').contains(&letter) || !(mode == "major" || mode == "minor") {
        return None;
    }
    let acc: String = c.collect();
    if !(acc.is_empty() || acc == "#" || acc == "b" || acc == "♯" || acc == "♭") {
        return None;
    }
    let acc = acc.replace('♯', "#").replace('♭', "b");
    Some(format!("{letter}{acc} {mode}"))
}

/// Top-p filter on the raw (guided) logits, then temperature, then draw —
/// the order ComfyUI and the official PyTorch path use. temperature 0 = argmax.
pub fn sample(l: &mut [f32], temperature: f32, top_p: f32, rng: &mut Rng) -> usize {
    if temperature <= 0.0 {
        return l.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, &x)| if x > a.1 { (i, x) } else { a }).0;
    }
    let mut idx: Vec<usize> = (0..l.len()).filter(|&i| l[i].is_finite()).collect();
    idx.sort_unstable_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap_or(std::cmp::Ordering::Equal));
    let max = l[idx[0]];
    let keep = if top_p < 1.0 {
        let z: f64 = idx.iter().map(|&i| ((l[i] - max) as f64).exp()).sum();
        let mut cum = 0.0;
        let mut k = 0;
        for &i in &idx {
            k += 1;
            cum += ((l[i] - max) as f64).exp() / z;
            if cum > top_p as f64 {
                break; // the token that crosses the threshold is kept
            }
        }
        k
    } else {
        idx.len()
    };
    let kept = &idx[..keep];
    let w: Vec<f64> = kept.iter().map(|&i| (((l[i] - max) / temperature) as f64).exp()).collect();
    let total: f64 = w.iter().sum();
    let mut r = rng.uniform() * total;
    for (j, &i) in kept.iter().enumerate() {
        r -= w[j];
        if r <= 0.0 {
            return i;
        }
    }
    kept[keep - 1]
}
