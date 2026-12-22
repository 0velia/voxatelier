//! voxatelier: local voice cloning and text-to-speech.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod audiobook;
mod brand;
mod composer;
mod delivery;
mod music;
mod player;
mod recorder;
mod sfx;
mod storage;
mod textbox;
mod theme;
mod transcribe;
mod worker;

use brand::NAME;

fn icon() -> eframe::egui::IconData {
    let img = image::load_from_memory(include_bytes!("../assets/icon.png")).expect("a PNG from tools/make_icon.py");
    let img = img.resize_exact(256, 256, image::imageops::FilterType::Lanczos3).to_rgba8();
    eframe::egui::IconData { width: img.width(), height: img.height(), rgba: img.into_raw() }
}

/// The Mac app bundle names the drive its models and data live on (VSRS_HOME in
/// Info.plist). Without that drive, say so and stop, rather than starting empty
/// or writing to the main disk.
#[cfg(target_os = "macos")]
fn drive_is_missing() -> bool {
    let Some(home) = std::env::var_os("VSRS_HOME").map(std::path::PathBuf::from) else {
        return false;
    };
    let data = std::env::var_os("VSRS_DATA_DIR").map_or_else(|| home.join(brand::PORTABLE_FOLDERS[0]), Into::into);
    let why = match std::fs::read_dir(&home).and_then(|_| std::fs::read_dir(&data)) {
        Ok(_) => return false,
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => format!(
            "macOS did not let {NAME} read {}.\n\nAllow it in System Settings > Privacy & Security > Files and Folders, then open {NAME} again.",
            home.display()
        ),
        Err(_) => format!(
            "{NAME} keeps its models and voices in {}, but that folder can't be found.\n\nConnect the drive, then open {NAME} again.",
            home.display()
        ),
    };
    eprintln!("{why}");
    rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title(format!("{NAME} can't find its drive"))
        .set_description(why)
        .show();
    true
}

/// `voxatelier --check > check.txt`: what this build found, without opening a window.
fn check() {
    println!("{NAME} {}", env!("CARGO_PKG_VERSION"));
    println!("data folder: {}", storage::data_dir().display());
    println!("saved voices: {}", storage::load_voices().len());
    println!("processor: {}", vs_device::pick(vs_device::GPU_BUILD).name);
    if let Some(why) = vs_device::gpu_missing() {
        println!("no GPU: {why}");
    }
}

fn main() -> eframe::Result {
    if std::env::args().nth(1).as_deref() == Some("--check") {
        check();
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    if drive_is_missing() {
        return Ok(());
    }
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title(NAME)
            .with_icon(icon())
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([980.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        NAME,
        options,
        Box::new(|cc| Ok(Box::new(app::VsApp::new(cc)))),
    )
}
