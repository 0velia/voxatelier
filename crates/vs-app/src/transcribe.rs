//! Writes down what is said in a recording, on its own thread. The Whisper model
//! is loaded for one clip and freed right after, so it never sits in memory
//! beside the speech model for long.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Instant;

use vs_whisper::{Transcriber, Transcript};

/// Longer recordings are too long to clone a voice from.
pub const MAX_SECONDS: f32 = 40.0;

/// One clip being written down. Dropping it stops the work.
pub struct Writing {
    pub started: Instant,
    /// The part of the recording it listens to, in seconds.
    pub sel: (f32, f32),
    result: Receiver<Result<Transcript, String>>,
    stop: Arc<AtomicBool>,
}

impl Writing {
    pub fn start(dir: PathBuf, gpu: bool, samples: Vec<f32>, rate: u32, sel: (f32, f32), ctx: eframe::egui::Context) -> Self {
        let (tx, result) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let asked = stop.clone();
        let spawned = std::thread::Builder::new().name("transcriber".into()).spawn(move || {
            let answer = {
                let _pool = vs_device::Pool::new();
                let device = vs_device::pick(gpu).device;
                Transcriber::load(&dir, &device).and_then(|t| t.transcribe(&samples, rate, &|| !asked.load(Ordering::SeqCst)))
            };
            vs_device::release_memory();
            let _ = tx.send(answer.map_err(|e| e.to_string()));
            ctx.request_repaint();
        });
        // without a thread the sender is gone, which `poll` reports
        drop(spawned);
        Self { started: Instant::now(), sel, result, stop }
    }

    /// The answer, once it is there.
    pub fn poll(&self) -> Option<Result<Transcript, String>> {
        match self.result.try_recv() {
            Ok(r) => Some(r),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Err("it stopped unexpectedly".into())),
        }
    }
}

impl Drop for Writing {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}
