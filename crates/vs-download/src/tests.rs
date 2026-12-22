//! Against a small web server on this computer that misbehaves on request.
use super::*;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::sync::atomic::AtomicUsize;

/// What the server does with each request, in order; the last one repeats.
#[derive(Clone, Copy, Debug)]
enum Do {
    Serve,
    /// Close the connection after this many bytes.
    DropAfter(usize),
    /// Send wrong bytes.
    Garble,
    /// Ignore the range and send everything.
    Whole,
    Error(u16),
    /// Redirect to the same server first, like the real site.
    Redirect,
    /// Trickle, so there is time to press a button.
    Slow,
}

struct Server {
    url: String,
    ranges: Arc<Mutex<Vec<String>>>,
}

fn serve(content: Vec<u8>, plan: Vec<Do>) -> Server {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let (seen, n) = (ranges.clone(), AtomicUsize::new(0));
    std::thread::spawn(move || {
        for s in l.incoming() {
            let mut s = s.unwrap();
            let mut from = 0;
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut line = String::new();
            while r.read_line(&mut line).unwrap_or(0) > 2 {
                if let Some(v) = line.to_lowercase().strip_prefix("range: bytes=") {
                    from = v.trim().trim_end_matches('-').parse().unwrap();
                }
                line.clear();
            }
            let what = plan[n.fetch_add(1, Ordering::SeqCst).min(plan.len() - 1)];
            seen.lock().unwrap().push(format!("{from}"));
            let head = |from: usize, len: usize| format!("HTTP/1.1 206 OK\r\nContent-Range: bytes {from}-{}/{len}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", len - 1, len - from);
            let len = content.len();
            let _ = match what {
                Do::Serve => s.write_all(head(from, len).as_bytes()).and_then(|_| s.write_all(&content[from..])),
                Do::DropAfter(k) => s.write_all(head(from, len).as_bytes()).and_then(|_| s.write_all(&content[from..(from + k).min(len)])),
                Do::Garble => s.write_all(head(from, len).as_bytes()).and_then(|_| s.write_all(&vec![7; len - from])),
                Do::Whole => s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n").as_bytes()).and_then(|_| s.write_all(&content)),
                Do::Error(c) => s.write_all(format!("HTTP/1.1 {c} No\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes()),
                Do::Redirect => s.write_all(b"HTTP/1.1 302 Found\r\nLocation: /elsewhere\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"),
                Do::Slow => s.write_all(head(from, len).as_bytes()).and_then(|_| {
                    content[from..].chunks(20_000).try_for_each(|c| {
                        std::thread::sleep(Duration::from_millis(20));
                        s.write_all(c)
                    })
                }),
            };
        }
    });
    Server { url, ranges }
}

fn bytes(n: usize) -> Vec<u8> {
    (0..n as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect()
}

fn sha(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|b| format!("{b:02x}")).collect()
}

fn one_file(content: &[u8]) -> Model {
    Model {
        id: "t".into(),
        name: "Test".into(),
        repo: "a/b".into(),
        commit: "c".into(),
        folder: "t".into(),
        licence: String::new(),
        non_commercial: false,
        files: vec![ModelFile { path: "sub/big.bin".into(), size: content.len() as u64, sha256: sha(content), instead: None }],
    }
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("vs-download-{}-{name}", std::process::id()));
        fs::create_dir_all(&d).unwrap();
        Self(d)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn client(s: &Server) -> Client {
    Client::new(s.url.clone(), false, Duration::from_millis(5), 4)
}

fn finish(d: &Download) -> Phase {
    let t = Instant::now();
    while d.running() {
        assert!(t.elapsed() < Duration::from_secs(30), "stuck: {:?}", d.progress());
        std::thread::sleep(Duration::from_millis(5));
    }
    d.progress().phase
}

const N: usize = 6_000_000;

fn run(name: &str, plan: Vec<Do>) -> (Dir, Model, Server, Phase) {
    let c = bytes(N);
    let (m, s, dir) = (one_file(&c), serve(c, plan), Dir::new(name));
    let phase = finish(&Download::start_with(client(&s), &m, dir.0.clone(), false));
    (dir, m, s, phase)
}

fn parts(m: &Model, d: &Dir) -> bool {
    m.files.iter().any(|f| f.part(&d.0).exists())
}

#[test]
fn the_list_of_models_is_sound() {
    assert_eq!(models().len(), 5);
    for m in models() {
        assert_eq!(m.commit.len(), 40, "{}", m.name);
        for f in &m.files {
            assert!(f.size > 0 && f.sha256.len() == 64 && f.sha256.bytes().all(|b| b.is_ascii_hexdigit()), "{}", f.path);
            let safe = |p: &str| Path::new(p).components().all(|c| matches!(c, std::path::Component::Normal(_)));
            assert!(safe(&f.path) && f.instead.as_deref().is_none_or(safe), "{}", f.path);
        }
    }
    assert!(model("omnivoice").non_commercial && !model("voxcpm2").non_commercial);
}

#[test]
fn downloads_and_follows_a_redirect() {
    let (d, m, _s, phase) = run("plain", vec![Do::Redirect, Do::Serve]);
    assert_eq!(phase, Phase::Done);
    assert_eq!(fs::read(d.0.join("sub/big.bin")).unwrap(), bytes(N));
    assert!(m.status(&d.0).complete() && !parts(&m, &d));
}

#[test]
fn goes_on_after_dropped_connections_and_errors() {
    let (d, _m, s, phase) = run("drops", vec![Do::DropAfter(1_500_000), Do::Error(503), Do::DropAfter(700_000), Do::Serve]);
    assert_eq!(phase, Phase::Done);
    assert_eq!(fs::read(d.0.join("sub/big.bin")).unwrap(), bytes(N));
    assert_eq!(*s.ranges.lock().unwrap(), ["0", "1500000", "1500000", "2200000"]);
}

#[test]
fn starts_over_when_the_server_ignores_the_range() {
    let (d, _m, _s, phase) = run("whole", vec![Do::DropAfter(1_000_000), Do::Whole]);
    assert_eq!(phase, Phase::Done);
    assert_eq!(fs::read(d.0.join("sub/big.bin")).unwrap(), bytes(N));
}

#[test]
fn a_damaged_download_is_fetched_again_once() {
    let (d, _m, _s, phase) = run("garbled", vec![Do::Garble, Do::Serve]);
    assert_eq!(phase, Phase::Done);
    assert_eq!(fs::read(d.0.join("sub/big.bin")).unwrap(), bytes(N));
    let (d, m, _s, phase) = run("garbled2", vec![Do::Garble]);
    assert!(matches!(&phase, Phase::Failed(e) if e.contains("checksum")), "{phase:?}");
    assert!(!d.0.join("sub/big.bin").exists() && !parts(&m, &d));
}

#[test]
fn gives_up_with_what_it_has_and_resumes_later() {
    let (d, m, _s, phase) = run("offline", vec![Do::DropAfter(2_000_000), Do::Error(500)]);
    assert!(matches!(&phase, Phase::Failed(e) if e.contains("kept")), "{phase:?}");
    let st = m.status(&d.0);
    assert_eq!((st.partial, st.to_fetch, st.missing.len()), (2_000_000, N as u64 - 2_000_000, 1));
    // the same as starting the app again
    let s = serve(bytes(N), vec![Do::Serve]);
    assert_eq!(finish(&Download::start_with(client(&s), &m, d.0.clone(), false)), Phase::Done);
    assert_eq!(*s.ranges.lock().unwrap(), ["2000000"]);
    assert_eq!(fs::read(d.0.join("sub/big.bin")).unwrap(), bytes(N));
}

#[test]
fn a_missing_page_is_not_retried() {
    let (_d, _m, s, phase) = run("gone", vec![Do::Error(404)]);
    assert!(matches!(&phase, Phase::Failed(e) if e.contains("404")), "{phase:?}");
    assert_eq!(s.ranges.lock().unwrap().len(), 1);
}

#[test]
fn pause_keeps_and_cancel_removes_the_partial_file() {
    let c = bytes(N);
    let (m, s, dir) = (one_file(&c), serve(c, vec![Do::Slow]), Dir::new("pause"));
    for cancel in [false, true] {
        let d = Download::start_with(client(&s), &m, dir.0.clone(), false);
        let before = m.status(&dir.0).partial;
        while d.progress().done <= before + 200_000 {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(d.progress().total == N as u64);
        if cancel { d.cancel() } else { d.pause() }
        let t = Instant::now();
        assert_eq!(finish(&d), if cancel { Phase::Cancelled } else { Phase::Paused });
        assert!(t.elapsed() < Duration::from_secs(2));
        assert_eq!(parts(&m, &dir), !cancel);
    }
}

#[test]
fn a_full_drive_is_explained_and_can_resume() {
    let c = bytes(N);
    let (m, s, dir) = (one_file(&c), serve(c, vec![Do::Serve]), Dir::new("full"));
    let mut cl = client(&s);
    cl.room = Some(3_000_000);
    let phase = finish(&Download::start_with(cl, &m, dir.0.clone(), false));
    assert!(matches!(&phase, Phase::Failed(e) if e.contains("full")), "{phase:?}");
    assert!(m.status(&dir.0).partial > 0);
    assert_eq!(finish(&Download::start_with(client(&s), &m, dir.0.clone(), false)), Phase::Done);
}

#[test]
fn too_little_space_stops_it_before_it_starts() {
    let s = serve(vec![], vec![Do::Serve]);
    let dir = Dir::new("space");
    let mut m = one_file(b"x");
    m.files[0].size = u64::MAX / 4;
    let phase = finish(&Download::start_with(client(&s), &m, dir.0.clone(), false));
    assert!(matches!(&phase, Phase::Failed(e) if e.contains("free space")), "{phase:?}");
    assert!(s.ranges.lock().unwrap().is_empty());
}

#[test]
fn existing_files_are_never_overwritten() {
    let c = bytes(N);
    let (m, s, dir) = (one_file(&c), serve(c, vec![Do::Serve]), Dir::new("keep"));
    let f = dir.0.join("sub/big.bin");
    fs::create_dir_all(f.parent().unwrap()).unwrap();
    fs::write(&f, b"mine").unwrap();
    assert_eq!(m.status(&dir.0).wrong, ["sub/big.bin"]);
    // without permission nothing is fetched
    assert_eq!(finish(&Download::start_with(client(&s), &m, dir.0.clone(), false)), Phase::Done);
    assert_eq!(fs::read(&f).unwrap(), b"mine");
    assert!(s.ranges.lock().unwrap().is_empty());
    // with it, the old file moves aside
    assert_eq!(finish(&Download::start_with(client(&s), &m, dir.0.clone(), true)), Phase::Done);
    assert_eq!(fs::read(&f).unwrap(), bytes(N));
    assert_eq!(fs::read(dir.0.join("sub/big.bin.old")).unwrap(), b"mine");
}

#[test]
fn small_files_and_converted_copies_count_as_ready() {
    let dir = Dir::new("status");
    let file = |path: &str, size, instead: Option<&str>| ModelFile { path: path.into(), size, sha256: "0".repeat(64), instead: instead.map(Into::into) };
    fs::write(dir.0.join("config.json"), "{ }").unwrap();
    fs::write(dir.0.join("vae.safetensors"), "converted").unwrap();
    assert_eq!(file("config.json", 2238, None).state(&dir.0), FileState::Ready);
    assert_eq!(file("vae.pth", 9_000_000, Some("vae.safetensors")).state(&dir.0), FileState::Ready);
    assert_eq!(file("vae.safetensors", 9_000_000, None).state(&dir.0), FileState::Wrong);
    assert_eq!(file("model.safetensors", 9_000_000, None).state(&dir.0), FileState::Missing);
}

#[test]
fn two_windows_do_not_share_a_partial_file() {
    let c = bytes(N);
    let (m, s, dir) = (one_file(&c), serve(c, vec![Do::Slow]), Dir::new("two"));
    let first = Download::start_with(client(&s), &m, dir.0.clone(), false);
    while first.progress().done == 0 {
        std::thread::sleep(Duration::from_millis(5));
    }
    let phase = finish(&Download::start_with(client(&s), &m, dir.0.clone(), false));
    assert!(matches!(&phase, Phase::Failed(e) if e.contains("Another")), "{phase:?}");
    first.pause();
    assert_eq!(finish(&first), Phase::Paused);
}

#[test]
fn a_disconnected_drive_is_noticed() {
    if cfg!(target_os = "macos") {
        assert!(drive_missing(Path::new("/Volumes/No Such Drive 1234/models")));
        assert!(!drive_missing(&std::env::temp_dir()));
        let phase = finish(&Download::start(model("voxcpm2"), "/Volumes/No Such Drive 1234/models/VoxCPM2".into(), false));
        assert!(matches!(&phase, Phase::Failed(e) if e.contains("not connected")), "{phase:?}");
    }
}

#[test]
fn only_https_is_allowed_for_real_downloads() {
    let s = serve(bytes(10), vec![Do::Serve]);
    let mut c = Client::official();
    c.site = s.url.clone();
    c.patience = Duration::from_millis(1);
    let dir = Dir::new("https");
    assert!(matches!(finish(&Download::start_with(c, &one_file(&bytes(10)), dir.0.clone(), false)), Phase::Failed(_)));
    assert!(s.ranges.lock().unwrap().is_empty());
}
