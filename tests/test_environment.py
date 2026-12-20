"""Software-only checks for installation and local resource discovery."""

import subprocess
import sys

import pytest

from hallucination_lab import environment as env


@pytest.fixture
def resources(monkeypatch, tmp_path):
    monkeypatch.setattr(env, "_PATHS", tmp_path)
    monkeypatch.setattr(env, "_missing_dependencies", lambda: [])
    monkeypatch.setattr(env, "_gpu", lambda: (580, "89"))
    for key in ("HL_WEIGHTS_PATH", "HALLUCINATION_LAB_CUDA_DIR", "HALLUCINATION_LAB_FAST_CUDA_DIR",
                "HALLUCINATION_LAB_DISABLE_CUDA", "HALLUCINATION_LAB_DISABLE_FAST_CUDA"):
        monkeypatch.delenv(key, raising=False)
    checkpoint = tmp_path / "af3.bin"
    checkpoint.write_bytes(b"placeholder")
    (tmp_path / "HL_WEIGHTS_PATH").write_text(f"{checkpoint}\n")
    return checkpoint


def test_native_ready_without_cuda(resources, monkeypatch):
    assert env.weights_path() == str(resources)
    assert not env.cuda_available()
    result = env.doctor()
    assert result["native"] and not result["cuda"]
    assert result["status"] == "Ready" and "Native" in result["message"]
    monkeypatch.setattr(env, "_gpu", lambda: None)
    result = env.doctor()
    assert result["status"] == "Check only" and not result["native"]
    monkeypatch.setattr(env, "_missing_dependencies", lambda: ["jax"])
    result = env.doctor()
    assert result["status"] == "Missing" and "jax" in result["message"]


def test_weight_overrides_and_invalid_files(resources, monkeypatch):
    monkeypatch.setenv("HL_WEIGHTS_PATH", str(resources.with_name("absent")))
    assert "HL_WEIGHTS_PATH" in env.doctor()["message"]
    assert env.doctor(resources)["native"]
    resources.write_bytes(b"")
    assert env.doctor(resources)["status"] == "Missing"


def test_weights_directory_uses_af3_selection(resources):
    pytest.importorskip("alphafold3")
    assert env.doctor(resources.parent)["native"]
    resources.with_name("other.bin").write_bytes(b"placeholder")
    assert env.doctor(resources.parent)["status"] == "Missing"
    assert env.doctor(resources.parent, "other")["native"]


@pytest.mark.parametrize("mask", ["", "-1"])
def test_hidden_gpu_skips_probe(monkeypatch, mask):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: pytest.fail("queried hidden GPU"))
    assert env._gpu() is None


def test_cuda_override_and_incomplete_bundle(resources, monkeypatch):
    monkeypatch.setenv("HALLUCINATION_LAB_CUDA_DIR", str(resources.parent))
    assert not env.cuda_available()
    assert env.doctor()["native"]
    monkeypatch.setenv("HALLUCINATION_LAB_DISABLE_CUDA", "yes")
    monkeypatch.setattr(env, "_cuda_ready", lambda *_: pytest.fail("probed disabled backend"))
    assert not env.cuda_available()


def test_environment_import_stays_light():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from hallucination_lab import environment
environment.weights_path()
assert not {"jax", "jaxlib", "numpy", "alphafold3"} & sys.modules.keys()
"""], check=True)


def test_cuda_uses_task_checkpoint_without_reading_it(resources, monkeypatch):
    from pathlib import Path

    compressed = resources.with_suffix(".bin.zst")
    compressed.write_bytes(b"placeholder")
    monkeypatch.setenv("HL_WEIGHTS_PATH", str(resources))
    monkeypatch.setenv("HALLUCINATION_LAB_CUDA_DIR", str(resources.parent))
    monkeypatch.setattr(env, "_cuda_ready", lambda *_: True)
    monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("opened checkpoint at preflight"))
    assert env.cuda_available() and env.doctor()["cuda"]
    assert "run time" in env.doctor()["message"]
    assert not env.cuda_available(compressed)
    result = env.doctor(compressed)
    assert result["native"] and not result["cuda"] and "compressed" in result["message"]
    assert not env.cuda_available(resources.with_name("absent.bin"))


def test_cuda_respects_named_model_layout(resources, monkeypatch):
    pytest.importorskip("alphafold3")
    root = resources.parent
    for name in ("packed.bin.zst", "split.0.bin", "split.1.bin"):
        (root / name).write_bytes(b"placeholder")
    monkeypatch.setenv("HALLUCINATION_LAB_CUDA_DIR", str(root))
    monkeypatch.setattr(env, "_cuda_ready", lambda *_: True)
    for model, expected in (("af3", True), ("packed", False), ("split", False)):
        assert env.cuda_available(root, model) is expected
        result = env.doctor(root, model)
        assert result["native"] and result["cuda"] is expected
