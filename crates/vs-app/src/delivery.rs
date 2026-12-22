//! "Delivery": how a take is spoken (speed, accent, acting, expressiveness)
//! and how it is finished afterwards (pitch, volume, pauses, effect).

use serde::{Deserialize, Serialize};
use vs_audio::fx::PostFx;

/// Acting presets OmniVoice understands: a style keyword, or a non-verbal
/// sound placed at the start of the text. (label, style, opening tag, hint)
pub const ACTING: &[(&str, Option<&str>, Option<&str>, &str)] = &[
    ("None", None, None, "Speak normally"),
    ("Whispering", Some("whisper"), None, "A soft, breathy whisper"),
    ("Laughing", None, Some("[laughter]"), "Starts with a laugh"),
    ("Sighing", None, Some("[sigh]"), "Starts with a sigh"),
    ("Surprised (ah!)", None, Some("[surprise-ah]"), "Starts with a surprised \"ah\""),
    ("Surprised (oh!)", None, Some("[surprise-oh]"), "Starts with a surprised \"oh\""),
    ("Amazed (wah!)", None, Some("[surprise-wa]"), "Starts with an amazed \"wah\""),
    ("Unimpressed (hmph)", None, Some("[dissatisfaction-hnn]"), "Starts with a displeased \"hnn\""),
    ("Questioning (hm?)", None, Some("[question-en]"), "Starts with a questioning \"hm?\""),
    ("Agreeing (mm-hm)", None, Some("[confirmation-en]"), "Starts with an agreeing \"mm-hm\""),
    ("Low voice", Some("low pitch"), None, "Asks the model for a lower voice"),
    ("High voice", Some("high pitch"), None, "Asks the model for a higher voice"),
];

/// Tags that can be put anywhere in a script: (menu label, tag).
pub const TAGS: &[(&str, &str)] = &[
    ("Laugh", "[laughter]"),
    ("Sigh", "[sigh]"),
    ("Surprise: ah", "[surprise-ah]"),
    ("Surprise: oh", "[surprise-oh]"),
    ("Surprise: wah", "[surprise-wa]"),
    ("Surprise: yo", "[surprise-yo]"),
    ("Displeased: hnn", "[dissatisfaction-hnn]"),
    ("Question: hm?", "[question-en]"),
    ("Question: ah?", "[question-ah]"),
    ("Question: oh?", "[question-oh]"),
    ("Agree: mm-hm", "[confirmation-en]"),
    ("Pause 0.5 s", "[pause 0.5s]"),
    ("Pause 1 s", "[pause 1s]"),
    ("Pause 2 s", "[pause 2s]"),
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Delivery {
    pub speed: f32,
    /// Semitones.
    pub pitch: f32,
    pub volume: f32,
    /// Seconds of silence before/after (Studio takes only).
    pub pause_before: f32,
    pub pause_after: f32,
    /// One of vs_text::voice_design::ACCENTS, or empty for automatic.
    pub accent: String,
    pub effect: String,
    /// Label from [`ACTING`].
    pub acting: String,
    /// 1.0 = model default.
    pub expressiveness: f32,
}

impl Default for Delivery {
    fn default() -> Self {
        Self {
            speed: 1.0,
            pitch: 0.0,
            volume: 1.0,
            pause_before: 0.0,
            pause_after: 0.0,
            accent: String::new(),
            effect: "None".into(),
            acting: "None".into(),
            expressiveness: 1.0,
        }
    }
}

impl Delivery {
    fn acting_entry(&self) -> Option<&'static (&'static str, Option<&'static str>, Option<&'static str>, &'static str)> {
        ACTING.iter().find(|a| a.0 == self.acting)
    }

    /// Style keywords for the model (accent and acting), if any.
    pub fn style(&self, with_accent: bool) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if let Some(s) = self.acting_entry().and_then(|a| a.1) {
            parts.push(s.to_string());
        }
        if with_accent && !self.accent.is_empty() {
            parts.push(self.accent.clone());
        }
        (!parts.is_empty()).then(|| parts.join(", "))
    }

    /// The text with the acting preset's opening sound, if it has one.
    pub fn decorate(&self, text: &str) -> String {
        match self.acting_entry().and_then(|a| a.2) {
            Some(tag) if !text.trim_start().starts_with(tag) => format!("{tag} {text}"),
            _ => text.to_string(),
        }
    }

    pub fn expressiveness(&self) -> Option<f32> {
        ((self.expressiveness - 1.0).abs() > 0.005).then_some(self.expressiveness)
    }

    pub fn speed(&self) -> Option<f32> {
        ((self.speed - 1.0).abs() > 0.005).then_some(self.speed)
    }

    /// Settings that change what the model generates. Empty when all are
    /// default, so takes made before these settings existed stay valid.
    pub fn generation_signature(&self, with_acting: bool) -> String {
        let mut s = String::new();
        if let Some(v) = self.speed() {
            s += &format!("speed={v:.2};");
        }
        if !self.accent.is_empty() {
            s += &format!("accent={};", self.accent);
        }
        if let Some(v) = self.expressiveness() {
            s += &format!("expr={v:.2};");
        }
        if with_acting && self.acting != "None" {
            s += &format!("acting={};", self.acting);
        }
        s
    }

    /// Everything applied after generation.
    pub fn post(&self, with_pauses: bool) -> PostFx {
        PostFx {
            pitch_semitones: self.pitch,
            volume: self.volume,
            pause_before: if with_pauses { self.pause_before } else { 0.0 },
            pause_after: if with_pauses { self.pause_after } else { 0.0 },
            effect: if self.effect.is_empty() { "None".into() } else { self.effect.clone() },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_change_nothing() {
        let d = Delivery::default();
        assert_eq!(d.style(true), None);
        assert_eq!(d.decorate("Halo."), "Halo.");
        assert_eq!(d.generation_signature(true), "");
        assert!(d.post(true).is_identity());
    }

    #[test]
    fn acting_and_accent() {
        let d = Delivery { acting: "Whispering".into(), accent: "british accent".into(), ..Default::default() };
        assert_eq!(d.style(true).as_deref(), Some("whisper, british accent"));
        assert_eq!(d.style(false).as_deref(), Some("whisper"));
        let l = Delivery { acting: "Laughing".into(), ..Default::default() };
        assert_eq!(l.decorate("Kamu lucu."), "[laughter] Kamu lucu.");
        assert_eq!(l.style(true), None);
        assert!(l.generation_signature(true).contains("acting=Laughing"));
        assert_eq!(l.generation_signature(false), "");
    }

    #[test]
    fn every_style_keyword_is_valid() {
        for (label, style, _, _) in ACTING {
            if let Some(s) = style {
                assert!(vs_text::voice_design::resolve_instruct(Some(s), false).is_ok(), "{label}");
            }
        }
        for a in vs_text::voice_design::ACCENTS {
            assert!(vs_text::voice_design::resolve_instruct(Some(&format!("whisper, {a}")), false).is_ok(), "{a}");
        }
    }
}
