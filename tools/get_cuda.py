"""Download the parts of NVIDIA's CUDA toolkit that the Windows build needs.

    python tools/get_cuda.py 12.6.3 C:\\cuda

For build machines without the toolkit (.github/workflows/windows.yml). The files
come from NVIDIA's own server and are checked against its list of checksums.
Set CUDA_PATH to the folder afterwards.
"""
import hashlib, io, json, pathlib, sys, urllib.request, zipfile

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
PARTS = ["cuda_nvcc", "cuda_cudart", "cuda_cccl", "cuda_nvrtc", "libcublas", "libcurand"]

version, out = sys.argv[1], pathlib.Path(sys.argv[2])


def get(name):
    with urllib.request.urlopen(BASE + name) as r:
        return r.read()


listing = json.loads(get(f"redistrib_{version}.json"))
for part in PARTS:
    f = listing[part]["windows-x86_64"]
    data = get(f["relative_path"])
    if hashlib.sha256(data).hexdigest() != f["sha256"]:
        sys.exit(f"{part}: wrong checksum")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for i in z.infolist():
            rel = pathlib.PurePosixPath(i.filename).parts[1:]  # drop the archive's own folder
            if i.is_dir() or not rel:
                continue
            to = out.joinpath(*rel)
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_bytes(z.read(i))
    print(f"{part} {listing[part]['version']}: {len(data) / 1e6:.0f} MB", flush=True)
