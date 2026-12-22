//! `vs_engine::TtsEngine` for OmniVoice, so the app can use it through the
//! shared engine picker.

use vs_engine::{
    Audio, EngineError, EngineId, EngineInfo, GenerateRequest, Language, LanguageSupport, Progress,
    TtsEngine, VoiceMode, VoicePrompt,
};

use crate::{Error, OmniVoice, ReferenceVoice, Synthesis};

pub const ENGINE_ID: &str = "omnivoice";

pub struct OmniVoiceEngine {
    pub model: OmniVoice,
    info: EngineInfo,
}

impl OmniVoiceEngine {
    pub fn new(model: OmniVoice) -> Self {
        let languages = vs_text::lang::supported_languages()
            .into_iter()
            .map(|(id, name)| Language { id, name })
            .collect();
        let info = EngineInfo {
            id: EngineId(ENGINE_ID.into()),
            display_name: "OmniVoice".into(),
            languages: LanguageSupport::Listed(languages),
            supports_cloning: true,
            supports_voice_design: true,
            sample_rate: model.sample_rate(),
        };
        Self { model, info }
    }
}

fn map_err(e: Error) -> EngineError {
    match e {
        Error::Input(m) => EngineError::InvalidInput(m),
        Error::Instruct(i) => EngineError::InvalidInput(i.to_string()),
        Error::Cancelled => EngineError::Cancelled,
        Error::Model(m) => EngineError::Model(m),
        other => EngineError::Other(other.to_string()),
    }
}

/// Store the reference codes in the prompt payload.
pub fn reference_to_prompt(r: &ReferenceVoice) -> VoicePrompt {
    let data = serde_json::json!({ "codes": r.codes })
        .to_string()
        .into_bytes();
    VoicePrompt {
        engine: EngineId(ENGINE_ID.into()),
        ref_text: r.text.clone(),
        ref_rms: r.rms.unwrap_or(0.1),
        data,
    }
}

/// Read a prompt made by [`reference_to_prompt`].
pub fn prompt_to_reference(p: &VoicePrompt) -> Result<ReferenceVoice, EngineError> {
    if p.engine.0 != ENGINE_ID {
        return Err(EngineError::InvalidInput(format!(
            "this voice was prepared for the {} engine, not OmniVoice",
            p.engine
        )));
    }
    #[derive(serde::Deserialize)]
    struct Payload {
        codes: Vec<Vec<u32>>,
    }
    let payload: Payload = serde_json::from_slice(&p.data)
        .map_err(|e| EngineError::InvalidInput(format!("damaged voice data: {e}")))?;
    Ok(ReferenceVoice {
        text: p.ref_text.clone(),
        codes: payload.codes,
        rms: Some(p.ref_rms),
    })
}

/// Map "expressiveness" (1 = default) onto the decoder: stronger guidance
/// follows the prompt's style more closely; above 1 some sampling randomness
/// is added for livelier, less uniform delivery.
pub fn apply_expressiveness(d: &mut crate::maskgit::DecodeConfig, e: f32) {
    let e = e.clamp(0.0, 2.0);
    let def = crate::maskgit::DecodeConfig::default();
    d.guidance_scale = def.guidance_scale * (0.5 + 0.5 * e); // 1.0 .. 3.0
    d.class_temperature = if e > 1.0 { (e - 1.0) * 0.7 } else { def.class_temperature };
    d.position_temperature = def.position_temperature * (0.6 + 0.4 * e);
}

impl TtsEngine for OmniVoiceEngine {
    fn info(&self) -> &EngineInfo {
        &self.info
    }

    fn create_voice(&self, reference: &Audio, transcript: &str) -> vs_engine::Result<VoicePrompt> {
        let r = self
            .model
            .create_reference(&reference.samples, reference.sample_rate, transcript)
            .map_err(map_err)?;
        Ok(reference_to_prompt(&r))
    }

    fn generate(
        &self,
        request: &GenerateRequest,
        progress: &mut dyn FnMut(Progress) -> bool,
    ) -> vs_engine::Result<Audio> {
        let mut s = Synthesis::new(request.text.clone());
        s.language = request.language.clone();
        s.speed = request.speed.map(f64::from);
        s.duration = request.duration.map(f64::from);
        s.seed = request.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0)
        });
        if let Some(ms) = request.max_pause_ms {
            s.max_pause_ms = ms;
        }
        match &request.voice {
            VoiceMode::Auto => {}
            VoiceMode::Design { instruct } => s.instruct = Some(instruct.clone()),
            VoiceMode::Clone { prompt } => s.reference = Some(prompt_to_reference(prompt)?),
        }
        if let Some(style) = request.style.as_deref().map(str::trim).filter(|x| !x.is_empty()) {
            s.instruct = Some(match s.instruct.take() {
                Some(i) if !i.trim().is_empty() => format!("{i}, {style}"),
                _ => style.to_string(),
            });
        }
        if let Some(e) = request.expressiveness {
            apply_expressiveness(&mut s.decode, e);
        }
        let samples = self
            .model
            .synthesize(&s, &mut |done, total| {
                progress(Progress {
                    stage: "generating",
                    fraction: done as f32 / total.max(1) as f32,
                })
            })
            .map_err(map_err)?;
        Ok(Audio::new(samples, self.model.sample_rate()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_round_trip() {
        let r = ReferenceVoice {
            text: "Halo.".into(),
            codes: vec![vec![1, 2], vec![3, 4]],
            rms: Some(0.05),
        };
        let p = reference_to_prompt(&r);
        let back = prompt_to_reference(&p).unwrap();
        assert_eq!(back.codes, r.codes);
        assert_eq!(back.text, "Halo.");
        assert_eq!(back.rms, Some(0.05));
    }
}
