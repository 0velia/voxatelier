//! Windows only: the program's icon and details, and starting without CUDA.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/icon.png");
    println!("cargo:rerun-if-changed=src/brand.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        // Look these up when they are first used, not when the program starts, so it
        // also opens on a PC without them (vs-device checks before using the GPU).
        for dll in ["nvcuda", "cudart64_12", "cublas64_12", "cublasLt64_12", "curand64_10", "nvrtc64_120_0"] {
            println!("cargo:rustc-link-arg-bins=/DELAYLOAD:{dll}.dll");
        }
        println!("cargo:rustc-link-arg-bins=delayimp.lib");
        println!("cargo:rustc-link-arg-bins=/IGNORE:4199"); // a listed library that ended up unused
    }
    #[cfg(windows)]
    resources();
}

#[cfg(windows)]
fn resources() {
    let brand = std::fs::read_to_string("src/brand.rs").unwrap();
    let name = brand.split("const NAME: &str = \"").nth(1).and_then(|s| s.split('"').next()).expect("NAME in brand.rs");
    let ico = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("icon.ico");
    let png = image::open("assets/icon.png").unwrap();
    let frames: Vec<_> = [16u32, 24, 32, 48, 64, 128, 256]
        .into_iter()
        .map(|n| {
            let img = png.resize_exact(n, n, image::imageops::FilterType::Lanczos3).to_rgba8();
            image::codecs::ico::IcoFrame::as_png(&img, n, n, image::ExtendedColorType::Rgba8).unwrap()
        })
        .collect();
    image::codecs::ico::IcoEncoder::new(std::fs::File::create(&ico).unwrap()).encode_images(&frames).unwrap();
    winresource::WindowsResource::new()
        .set_icon(ico.to_str().unwrap())
        .set("ProductName", name)
        .set("FileDescription", name)
        .set("InternalName", name)
        .set("OriginalFilename", &format!("{name}.exe"))
        .compile()
        .unwrap();
}
