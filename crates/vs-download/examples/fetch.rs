//! Real downloads without the app: fetch MODEL_ID DIR [LARGEST_FILE_MB] [PAUSE_AT_MB]
use vs_download::{model, size_text, Download, Phase};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut m = model(&a[0]).clone();
    let mb = |i: usize| a.get(i).and_then(|v| v.parse::<u64>().ok()).map(|v| v * 1_000_000);
    if let Some(most) = mb(2) {
        m.files.retain(|f| f.size <= most);
    }
    let dir = std::path::PathBuf::from(&a[1]);
    let mut pause_at = mb(3);
    let t = std::time::Instant::now();
    loop {
        let d = Download::start(&m, dir.clone(), false);
        while d.running() {
            std::thread::sleep(std::time::Duration::from_millis(100));
            if pause_at.is_some_and(|p| d.progress().done > p) {
                pause_at = None;
                d.pause();
            }
        }
        let p = d.progress();
        println!("{:?}: {} of {} after {:.0} s; {} still to fetch", p.phase, size_text(p.done), size_text(p.total), t.elapsed().as_secs_f32(), m.status(&dir).to_fetch);
        if p.phase != Phase::Paused {
            break;
        }
    }
    for f in &m.files {
        println!("{:?} {}", f.state(&dir), f.path);
    }
}
