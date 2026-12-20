"""Project-local resource discovery. Never start a model or initialize a GPU here."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

_PATHS = Path(sys.prefix) / "hl-paths"
_CUDA_DIR = "HALLUCINATION_LAB_CUDA_DIR"
_CUDA_WEIGHTS = "HALLUCINATION_LAB_CUDA_WEIGHTS_DIR"


def _path(key: str) -> str | None:
    if key in os.environ:
        return os.environ[key] or None
    try:
        return (_PATHS / key).read_text().strip() or None
    except OSError:
        return None


def weights_path() -> str | None:
    """Read the checkpoint location without opening the checkpoint."""
    return _path("HL_WEIGHTS_PATH")


def _gpu() -> tuple[int, str] | None:
    """Return the first visible GPU's driver major and SM, using only NVML."""
    platforms = os.getenv("JAX_PLATFORMS", "").split(",")
    if platforms[0] and platforms[0] not in ("cuda", "gpu"):
        return None
    device = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if not device or device == "-1":
        return None
    try:
        row = subprocess.check_output(
            ["nvidia-smi", f"--id={device}", "--query-gpu=driver_version,compute_cap",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        )
        driver, capability = row.strip().split(",")
        return int(driver.split(".")[0]), capability.strip().replace(".", "")
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _cuda_dir() -> str | None:
    for key in ("HALLUCINATION_LAB_DISABLE_CUDA", "HALLUCINATION_LAB_DISABLE_FAST_CUDA"):
        if os.getenv(key, "").strip().lower() in ("1", "true", "yes"):
            return None
    return os.getenv(_CUDA_DIR) or os.getenv("HALLUCINATION_LAB_FAST_CUDA_DIR") or _path(_CUDA_DIR)


def _cuda_ready(directory: str, gpu: tuple[int, str]) -> bool:
    # The compute backend rechecks the full checkpoint and shard hashes at run time.
    root = Path(directory)
    configured_weights = _path(_CUDA_WEIGHTS)
    weights = Path(configured_weights or root / "weights")
    if gpu[0] < 580 or not (weights / "manifest.json").is_file():
        return False
    try:
        build = root / "cuda_build_manifest.json"
        if build.exists() and json.loads(build.read_text())["arch"] != f"sm_{gpu[1]}":
            return False
        proof = json.loads((weights / "weight_verification.json").read_text())
        receipt = json.loads((weights / "receipt.json").read_text())
        manifest_sha = hashlib.sha256((weights / "manifest.json").read_bytes()).hexdigest()
        if receipt["manifest_sha256"] != manifest_sha or proof["manifest_sha256"] != manifest_sha:
            return False
        if receipt["sha256"] != proof["checkpoint_sha256"]:
            return False
        shards = proof["shards"]
        expected = {f"weights-{i:03d}.bin" for i in range(1, len(shards) + 1)}
        if not expected or set(shards) != expected or not all(_readable(weights / name) for name in expected):
            return False
        # Keep CUDA 13 libraries out of the calling process, which may use JAX CUDA 12.
        subprocess.run(
            [sys.executable, "-I", "-c", """
import ctypes, pathlib, sys
root = pathlib.Path(sys.argv[1])
for name in ("libcudart", "libcublasLt", "libcublas"):
    lib = root / f"{name}.so.13"
    if lib.is_file():
        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
for part in ("trunk", "grad"):
    lib = ctypes.CDLL(str(root / f"libhl_af3_{part}_r10.so"))
    if getattr(lib, f"hl_{part}_abi_version")() != 1:
        sys.exit(1)
""", str(root.resolve())],
            check=True, stderr=subprocess.DEVNULL, timeout=10,
        )
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return False
    os.environ[_CUDA_DIR] = str(root)
    if configured_weights:
        os.environ[_CUDA_WEIGHTS] = str(weights)
    return True


def _cuda_compatible(layout: str | None, gpu: tuple[int, str] | None) -> bool:
    directory = _cuda_dir()
    return bool(layout == "single" and directory and gpu and _cuda_ready(directory, gpu))


def cuda_available(model_path: str | Path | None = None, model_name: str | None = None) -> bool:
    """Check CUDA prerequisites for the selected checkpoint without loading it."""
    if not _cuda_dir():
        return False
    layout = _weight_layout(model_path if model_path is not None else weights_path(), model_name)
    return _cuda_compatible(layout, _gpu())


def _missing_dependencies() -> list[str]:
    required = ("absl", "haiku", "ml_dtypes", "tqdm", "zstandard",
                "numpy", "rdkit", "tokamax", "tomli_w", "alphafold3")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    for package in ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt"):
        try:
            if importlib.metadata.version(package) != "0.9.1":
                missing.append(f"{package}==0.9.1")
        except importlib.metadata.PackageNotFoundError:
            missing.append(package)
    if "alphafold3" not in missing:
        try:
            subprocess.run(
                [sys.executable, "-B", "-c", "import alphafold3.cpp"],
                check=True, stderr=subprocess.DEVNULL, timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            missing.append("alphafold3.cpp or libcifpp components.cif")
    return missing


def _readable(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0 and os.access(path, os.R_OK)


def _weight_layout(location: str | Path | None, model_name: str | None) -> str | None:
    """Mirror runtime file selection using only paths and filesystem metadata."""
    if not location:
        return None
    try:
        path = Path(location)
        if not path.is_dir():
            if not _readable(path):
                return None
            return "compressed" if path.name.endswith(".zst") else "single"
        # AF3 owns model-name and shard selection. Keep its JAX imports isolated.
        files = subprocess.check_output(
            [sys.executable, "-B", "-c", """
import json, pathlib, sys
from alphafold3.model.params import select_model_files
files, compressed = select_model_files(pathlib.Path(sys.argv[1]), sys.argv[2] or None)
print(json.dumps(([str(f) for f in files], compressed)))
""", location, model_name or ""],
            stderr=subprocess.DEVNULL, text=True, timeout=15,
        )
        selected, compressed = json.loads(files)
        if not selected or not all(_readable(Path(file)) for file in selected):
            return None
        if compressed:
            return "compressed"
        return "single" if len(selected) == 1 else "sharded"
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def doctor(model_path: str | Path | None = None, model_name: str | None = None) -> dict:
    """Check installed dependencies, local resources and visible hardware."""
    location = str(model_path) if model_path is not None else weights_path()
    gpu = _gpu()
    missing = _missing_dependencies()
    layout = _weight_layout(location, model_name)
    if layout is None:
        missing.append(f"HL_WEIGHTS_PATH ({location or 'set it to your authorized af3.bin'})")
    native = not missing and gpu is not None and gpu[0] >= 525
    cuda = native and _cuda_compatible(layout, gpu)
    if missing:
        status = "Missing"
        message = f"Check {', '.join(missing)}. Set HL_AF3_ENV and HL_WEIGHTS_PATH, then rerun bash install.sh."
    elif not native:
        status = "Check only"
        message = "Inputs can be checked. Rerun hl doctor on a visible NVIDIA GPU with a CUDA 12 driver."
    else:
        status = "Ready"
        if layout != "single":
            message = f"Native available. CUDA requires one uncompressed checkpoint, found {layout} weights."
        elif cuda:
            message = "Native and Balanced CUDA available. Checkpoint and shard hashes are checked at run time."
        else:
            message = "Native available. Optional CUDA components unavailable or disabled."
        message += f" NVIDIA driver {gpu[0]}, sm_{gpu[1]}. Use hl check FILE before running."
    return dict(status=status, native=native, cuda=cuda, weights_path=location, message=message)
