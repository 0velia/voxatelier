# Build voxatelier with NVIDIA GPU (CUDA) support.
#
#   powershell -ExecutionPolicy Bypass -File build-gpu.ps1
#
# Needs: Rust, Visual Studio 2022 with the C++ tools, and a CUDA 12.x toolkit.
# The first build compiles the GPU kernels and takes several minutes.

param(
    [string]$CudaVersion = "",   # e.g. "12.8"; newest 12.x is used if empty
    [switch]$Run,                # start the app after building
    [switch]$CheckSfx,           # run the sound-effect check instead (tools/dump_sfx_reference.py first)
    [switch]$CheckVoxcpm,        # run the VoxCPM2 check instead (tools/dump_voxcpm_reference.py first)
    [switch]$CheckMusic,         # run the ACE-Step music check instead (tools/dump_music_reference.py first)
    [switch]$CheckPlanner,       # run the planner check (tools/dump_planner_reference.py first)
    [string]$GenMusic = ""       # make one track with the Rust port: -GenMusic "caption|seconds|seed|out.wav"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Visual Studio C++ tools (nvcc needs cl.exe)
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "Visual Studio Installer not found." }
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio with the C++ build tools was not found." }
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64" | Out-Null
Write-Host "Visual Studio: $vs"

# 2. CUDA toolkit
$cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
if ($CudaVersion) {
    $cuda = Join-Path $cudaRoot "v$CudaVersion"
} else {
    $cuda = Get-ChildItem $cudaRoot -Directory | Where-Object { $_.Name -like "v12.*" } |
        Sort-Object { [version]($_.Name.TrimStart("v")) } | Select-Object -Last 1 -ExpandProperty FullName
}
if (-not $cuda -or -not (Test-Path "$cuda\bin\nvcc.exe")) { throw "CUDA 12.x toolkit not found under $cudaRoot." }
$env:CUDA_PATH = $cuda
$env:Path = "$cuda\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
Write-Host "CUDA: $cuda"

# 3. GPU architecture (e.g. 8.9 for RTX 40xx)
try {
    $cap = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim()
    $env:CUDA_COMPUTE_CAP = $cap.Replace(".", "")
    Write-Host "GPU compute capability: $cap"
} catch { Write-Host "nvidia-smi not available; letting the build detect the GPU." }

# 4. Build
& nvcc --version | Select-Object -Last 1
if ($CheckPlanner) {
    cargo run --release -p vs-music --features cuda --example check_planner
    exit $LASTEXITCODE
}
if ($GenMusic) {
    $g = $GenMusic.Split("|")
    cargo run --release -p vs-music --features cuda --example gen_music -- @g
    exit $LASTEXITCODE
}
if ($CheckMusic) {
    cargo run --release -p vs-music --features cuda --example check_music
    exit $LASTEXITCODE
}
if ($CheckVoxcpm) {
    cargo run --release -p vs-voxcpm --features cuda --example check_voxcpm
    exit $LASTEXITCODE
}
if ($CheckSfx) {
    cargo run --release -p vs-sfx --features cuda --example check_sfx
    exit $LASTEXITCODE
}
cargo build --release -p vs-app --features cuda
if ($LASTEXITCODE -ne 0) { throw "Build failed." }
Write-Host ""
Write-Host "Built: $PSScriptRoot\target\release\voxatelier.exe"
if ($Run) { & "$PSScriptRoot\target\release\voxatelier.exe" }
