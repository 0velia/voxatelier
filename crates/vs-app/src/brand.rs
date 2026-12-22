//! The app's name and where it comes from. build-mac.sh and build-gpu.ps1 read
//! `NAME` from this file; the program's file name is in this crate's Cargo.toml.

/// Written in lowercase everywhere, also at the start of a sentence.
pub const NAME: &str = "voxatelier";

/// The project this app is based on, and who made it.
pub const ORIGIN: &str = "VoiceStudio by debpalash";
pub const ORIGIN_URL: &str = "https://github.com/debpalash/VoiceStudio";

/// Where this app's own source code is published; the AGPL asks for it.
pub const SOURCE_URL: &str = "https://github.com/0velia/voxatelier";

/// Data folder names, newest first. Folders of earlier versions stay in use.
pub const DATA_FOLDERS: [&str; 2] = [NAME, "VoiceStudio-rs"];
/// The same for a folder beside the app.
pub const PORTABLE_FOLDERS: [&str; 2] = ["voxatelier-data", "voicestudio-data"];
