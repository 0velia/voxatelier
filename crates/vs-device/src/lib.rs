//! The one place that decides where the models run, plus the few helpers that
//! differ on Metal. On CUDA and the CPU every helper calls candle exactly as
//! the models did before.

use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Module, Result, Shape, Tensor};
use candle_nn::var_builder::SimpleBackend;
use candle_nn::{ConvTranspose1d, VarBuilder};

#[doc(hidden)]
pub mod testing;

/// Was this build made with GPU support?
pub const GPU_BUILD: bool = cfg!(any(feature = "cuda", feature = "metal"));

/// Where a model runs and the data type its large weights use.
#[derive(Clone, Debug)]
pub struct Backend {
    pub device: Device,
    /// bf16 on a GPU, f32 on the CPU.
    pub dtype: DType,
    pub name: &'static str,
}

impl Backend {
    fn new(device: Device) -> Self {
        let (dtype, name) = match &device {
            Device::Cuda(_) => (DType::BF16, "GPU (CUDA)"),
            Device::Metal(_) => (DType::BF16, "GPU (Metal)"),
            Device::Cpu => (DType::F32, "CPU"),
        };
        Self { device, dtype, name }
    }
}

/// The GPU this build supports when `gpu` is set and one is there, else the CPU.
pub fn pick(gpu: bool) -> Backend {
    Backend::new(if gpu { gpu_device().unwrap_or(Device::Cpu) } else { Device::Cpu })
}

/// Same, but reports why the GPU could not be opened (for the check tools).
pub fn try_pick() -> Result<Backend> {
    Ok(Backend::new(gpu_device()?))
}

fn gpu_device() -> Result<Device> {
    if cfg!(feature = "metal") {
        metal_device()
    } else {
        #[cfg(all(windows, feature = "cuda"))]
        cuda_dll::load()?;
        Device::cuda_if_available(0)
    }
}

/// The Windows app opens without NVIDIA's libraries (crates/vs-app/build.rs), so
/// make sure they are there before the first call into them, which would end the
/// program otherwise. Looks beside the app, on the PATH and in the CUDA toolkit.
#[cfg(all(windows, feature = "cuda"))]
mod cuda_dll {
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut std::ffi::c_void, flags: u32) -> *mut std::ffi::c_void;
    }
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 8;

    /// Each one before the libraries that need it.
    const DLLS: [&str; 6] = ["nvcuda.dll", "cudart64_12.dll", "nvrtc64_120_0.dll", "curand64_10.dll", "cublasLt64_12.dll", "cublas64_12.dll"];

    fn open(dll: &Path) -> bool {
        let name: Vec<u16> = dll.as_os_str().encode_wide().chain([0]).collect();
        let flags = if dll.is_absolute() { LOAD_WITH_ALTERED_SEARCH_PATH } else { 0 };
        // SAFETY: a zero-terminated name; the library stays loaded for good
        !unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), flags) }.is_null()
    }

    fn toolkits() -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = std::env::var_os("CUDA_PATH").map(PathBuf::from).into_iter().collect();
        if let Some(p) = std::env::var_os("ProgramFiles") {
            let all = std::fs::read_dir(PathBuf::from(p).join("NVIDIA GPU Computing Toolkit").join("CUDA"));
            let mut found: Vec<PathBuf> = all.into_iter().flatten().flatten().map(|e| e.path()).collect();
            found.sort();
            dirs.extend(found.into_iter().rev());
        }
        dirs.into_iter().map(|d| d.join("bin")).collect()
    }

    pub fn load() -> candle_core::Result<()> {
        static MISSING: OnceLock<Option<&str>> = OnceLock::new();
        let missing = MISSING.get_or_init(|| {
            let dirs = toolkits();
            DLLS.into_iter().find(|dll| !open(Path::new(dll)) && !dirs.iter().map(|d| d.join(dll)).any(|p| p.is_file() && open(&p)))
        });
        match missing {
            None => Ok(()),
            Some(dll) => candle_core::bail!("{dll} was not found (NVIDIA driver or CUDA 12 toolkit)"),
        }
    }
}

/// Why this GPU build has to run on the CPU, if NVIDIA's libraries are missing.
pub fn gpu_missing() -> Option<String> {
    #[cfg(all(windows, feature = "cuda"))]
    return cuda_dll::load().err().map(|e| e.to_string());
    #[cfg(not(all(windows, feature = "cuda")))]
    None
}

/// One Metal device for the whole run: tensors kept across a model reload (voice
/// prompts) must belong to the same device, and candle compiles its shaders per device.
fn metal_device() -> Result<Device> {
    static METAL: Mutex<Option<Device>> = Mutex::new(None);
    let mut d = METAL.lock().unwrap_or_else(|e| e.into_inner());
    if d.is_none() {
        *d = Some(Device::metal_if_available(0)?);
    }
    Ok(d.clone().unwrap())
}

/// Give back the GPU memory of a model that was just dropped. candle keeps
/// freed Metal buffers for reuse until the next wait; nothing to do elsewhere.
pub fn release_memory() {
    if cfg!(feature = "metal") {
        if let Ok(d @ Device::Metal(_)) = metal_device() {
            let _pool = Pool::new();
            let _ = d.synchronize();
        }
    }
}

/// While alive, collects the temporary macOS objects (Metal command buffers and
/// what they hold); dropping it frees them. Threads outside AppKit have no such
/// pool, so without one they pile up until the thread ends. Does nothing on
/// other systems. Declare it first in a scope, so it is dropped last.
#[must_use = "bind it to a variable; it works while it is alive"]
pub struct Pool {
    #[cfg(target_os = "macos")]
    token: *mut std::ffi::c_void,
    _not_send: PhantomData<*mut ()>,
}

impl Pool {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            #[cfg(target_os = "macos")]
            token: unsafe { objc2::ffi::objc_autoreleasePoolPush() },
            _not_send: PhantomData,
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        // SAFETY: pushed on this thread (the type is not Send); scopes nest
        unsafe {
            objc2::ffi::objc_autoreleasePoolPop(self.token)
        }
    }
}

/// Open the weights of a model.
///
/// On Metal the conversion to `dtype` happens on the CPU: candle rounds the
/// buffer of every tensor computed on the GPU up to a power of two, so
/// converting there could waste up to half the memory for as long as the
/// model is loaded. Uploaded tensors get buffers of exactly their size.
///
/// # Safety
/// The files are memory-mapped and must not change while the model loads.
pub unsafe fn load_weights<P: AsRef<Path>>(paths: &[P], dtype: DType, device: &Device) -> Result<VarBuilder<'static>> {
    if device.is_metal() {
        let files = MmapedSafetensors::multi(paths)?;
        Ok(VarBuilder::from_backend(Box::new(ConvertOnCpu(files)), dtype, device.clone()))
    } else {
        VarBuilder::from_mmaped_safetensors(paths, dtype, device)
    }
}

struct ConvertOnCpu(MmapedSafetensors);

impl SimpleBackend for ConvertOnCpu {
    fn get(&self, s: Shape, name: &str, h: candle_nn::Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        SimpleBackend::get(&self.0, s, name, h, dtype, &Device::Cpu)?.to_device(dev)
    }
    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        self.0.get_unchecked(name, dtype, &Device::Cpu)?.to_device(dev)
    }
    fn contains_tensor(&self, name: &str) -> bool {
        self.0.contains_tensor(name)
    }
}

/// Transposed 1-D convolution (no dilation, one group).
///
/// Padding only trims the output, and candle's Metal backend has a fast path
/// that needs padding 0, so there the full output is computed and then cut.
/// The result is the same.
pub fn conv_transpose1d(x: &Tensor, w: &Tensor, padding: usize, output_padding: usize, stride: usize) -> Result<Tensor> {
    if x.device().is_metal() && output_padding <= padding && padding > 0 {
        let full = x.conv_transpose1d(&w.contiguous()?, 0, 0, stride, 1, 1)?;
        let len = full.dim(2)? + output_padding - 2 * padding;
        full.narrow(2, padding, len)?.contiguous()
    } else {
        x.conv_transpose1d(w, padding, output_padding, stride, 1, 1)
    }
}

/// `layer.forward(x)`, through [`conv_transpose1d`] on Metal.
pub fn conv_transpose1d_layer(layer: &ConvTranspose1d, x: &Tensor) -> Result<Tensor> {
    let c = layer.config();
    if !x.device().is_metal() || c.dilation != 1 || c.groups != 1 {
        return layer.forward(x);
    }
    let y = conv_transpose1d(x, layer.weight(), c.padding, c.output_padding, c.stride)?;
    match layer.bias() {
        Some(b) => y.broadcast_add(&b.reshape((1, (), 1))?),
        None => Ok(y),
    }
}

/// Where a model folder called `name` might be: `VSRS_MODELS_DIR`, a `models`
/// folder beside the app or above it, or `models` at the top of any drive.
pub fn model_dirs(name: &str) -> Vec<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let mut roots: Vec<PathBuf> = env("VSRS_MODELS_DIR").into_iter().collect();
    roots.extend(env("VSRS_HOME").map(|h| h.join("models")));
    if let Ok(exe) = std::env::current_exe() {
        roots.extend(exe.ancestors().skip(1).map(|a| a.join("models")));
    }
    if cfg!(windows) {
        roots.extend(('C'..='Z').map(|d| PathBuf::from(format!("{d}:\\models"))));
    }
    if cfg!(target_os = "macos") {
        let mut drives: Vec<PathBuf> = std::fs::read_dir("/Volumes").map(|r| r.flatten().map(|e| e.path()).collect()).unwrap_or_default();
        drives.sort();
        roots.extend(drives.iter().map(|d| d.join("models")));
    }
    roots.into_iter().map(|r| r.join(name)).collect()
}
