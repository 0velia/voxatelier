//! Background thread that owns the model, so the window stays responsive
//! while loading and generating.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

use candle_core::DType;
use vs_engine::{Audio, GenerateRequest, TtsEngine, VoicePrompt};
use vs_omnivoice::{ModelFiles, OmniVoice, OmniVoiceEngine};

/// Which speech engine to load.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EngineKind {
    OmniVoice,
    VoxCpm,
}

impl EngineKind {
    pub fn id(self) -> &'static str {
        match self {
            EngineKind::OmniVoice => vs_omnivoice::ENGINE_ID,
            EngineKind::VoxCpm => vs_voxcpm::ENGINE_ID,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            EngineKind::OmniVoice => "OmniVoice",
            EngineKind::VoxCpm => "VoxCPM2",
        }
    }
    pub fn from_id(id: &str) -> Self {
        if id == vs_voxcpm::ENGINE_ID {
            EngineKind::VoxCpm
        } else {
            EngineKind::OmniVoice
        }
    }
}

pub enum Job {
    Load {
        dir: PathBuf,
        gpu: bool,
        engine: EngineKind,
    },
    Generate {
        request: GenerateRequest,
    },
    /// Encode a voice recording into an engine prompt.
    EncodeVoice {
        voice_id: String,
        audio: PathBuf,
        transcript: String,
    },
    /// Free the speech model's memory (music needs the graphics card).
    Unload,
}

pub enum Event {
    Loaded {
        device: String,
        took: f32,
    },
    LoadFailed(String),
    Progress(f32),
    Generated {
        audio: Audio,
        took: f32,
    },
    GenerateFailed(String),
    Cancelled,
    VoiceEncoded {
        voice_id: String,
        prompt: VoicePrompt,
        took: f32,
    },
    VoiceFailed {
        voice_id: String,
        error: String,
    },
}

pub struct Worker {
    jobs: Sender<Job>,
    pub events: Receiver<Event>,
    pub cancel: Arc<AtomicBool>,
}

impl Worker {
    pub fn start(ctx: eframe::egui::Context) -> Self {
        let (jobs, job_rx) = channel::<Job>();
        let (ev_tx, events) = channel::<Event>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel2 = cancel.clone();
        std::thread::Builder::new()
            .name("speech-worker".into())
            .spawn(move || run(job_rx, ev_tx, cancel2, ctx))
            .expect("start worker thread");
        Self {
            jobs,
            events,
            cancel,
        }
    }

    pub fn send(&self, job: Job) {
        self.cancel.store(false, Ordering::SeqCst);
        let _ = self.jobs.send(job);
    }
}

fn run(
    jobs: Receiver<Job>,
    tx: Sender<Event>,
    cancel: Arc<AtomicBool>,
    ctx: eframe::egui::Context,
) {
    let mut engine: Option<Box<dyn TtsEngine>> = None;
    let send = |e: Event| {
        let _ = tx.send(e);
        ctx.request_repaint();
    };
    while let Ok(job) = jobs.recv() {
        let _pool = vs_device::Pool::new();
        match job {
            Job::Load { dir, gpu, engine: kind } => {
                { // frees the old engine's memory first
                    let _pool = vs_device::Pool::new();
                    engine = None;
                }
                vs_device::release_memory();
                let t0 = Instant::now();
                let vs_device::Backend { device, dtype, name } = vs_device::pick(gpu);
                let loaded: Result<Box<dyn TtsEngine>, String> = match kind {
                    EngineKind::OmniVoice => OmniVoice::load(&ModelFiles::in_dir(&dir), &device, DType::F32)
                        .map(|m| Box::new(OmniVoiceEngine::new(m)) as Box<dyn TtsEngine>)
                        .map_err(|e| e.to_string()),
                    EngineKind::VoxCpm => {
                        // bf16 on the GPU, as VoxCPM2 was trained
                        vs_voxcpm::VoxCpm::load(&dir, &device, dtype)
                            .map(|m| Box::new(vs_voxcpm::VoxCpmEngine::new(m)) as Box<dyn TtsEngine>)
                            .map_err(|e| e.to_string())
                    }
                };
                match loaded {
                    Ok(e) => {
                        engine = Some(e);
                        send(Event::Loaded {
                            device: name.into(),
                            took: t0.elapsed().as_secs_f32(),
                        });
                    }
                    Err(e) => send(Event::LoadFailed(e)),
                }
            }
            Job::Unload => {
                {
                    let _pool = vs_device::Pool::new();
                    engine = None;
                }
                vs_device::release_memory();
            }
            Job::Generate { request } => {
                let Some(eng) = engine.as_ref() else {
                    send(Event::GenerateFailed("The model is not loaded yet.".into()));
                    continue;
                };
                let t0 = Instant::now();
                let result = {
                    let mut progress = |p: vs_engine::Progress| {
                        let _ = tx.send(Event::Progress(p.fraction));
                        ctx.request_repaint();
                        !cancel.load(Ordering::SeqCst)
                    };
                    eng.generate(&request, &mut progress)
                };
                match result {
                    Ok(audio) => send(Event::Generated {
                        audio,
                        took: t0.elapsed().as_secs_f32(),
                    }),
                    Err(vs_engine::EngineError::Cancelled) => send(Event::Cancelled),
                    Err(e) => send(Event::GenerateFailed(e.to_string())),
                }
            }
            Job::EncodeVoice {
                voice_id,
                audio,
                transcript,
            } => {
                let Some(eng) = engine.as_ref() else {
                    send(Event::VoiceFailed {
                        voice_id,
                        error: "The model is not loaded yet.".into(),
                    });
                    continue;
                };
                let t0 = Instant::now();
                let result = vs_audio::load_audio(&audio)
                    .map_err(|e| e.to_string())
                    .and_then(|w| {
                        eng.create_voice(&Audio::new(w.samples, w.sample_rate), &transcript)
                            .map_err(|e| e.to_string())
                    });
                match result {
                    Ok(prompt) => send(Event::VoiceEncoded {
                        voice_id,
                        prompt,
                        took: t0.elapsed().as_secs_f32(),
                    }),
                    Err(error) => send(Event::VoiceFailed { voice_id, error }),
                }
            }
        }
    }
}
