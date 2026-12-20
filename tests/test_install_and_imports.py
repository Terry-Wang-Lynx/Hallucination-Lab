"""Package metadata, isolated install verification, and lazy-import boundary checks."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

import hallucination_lab as hl

NON_COMPUTE_MODULES = (
    "hallucination_lab",
    "hallucination_lab.contracts",
    "hallucination_lab.engine",
    "hallucination_lab.backends",
    "hallucination_lab.engine.alphabet",
    "hallucination_lab.engine.schedule",
    "hallucination_lab.config",
    "hallucination_lab.results",
    "hallucination_lab.results.reports",
    "hallucination_lab.storage",
    "hallucination_lab.runtime",
    "hallucination_lab.runtime.batch",
    "hallucination_lab.api",
    "hallucination_lab.cli",
    "hallucination_lab.commands",
)
FORBIDDEN_EAGER_MODULES = ("jax", "jaxlib", "numpy", "alphafold3")


def _load_verify_install_module(repo_root: Path):
    script = repo_root / "tests" / "release" / "verify_install.py"
    spec = importlib.util.spec_from_file_location("verify_install_mod", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_package_version_matches_pyproject(pyproject_meta: dict) -> None:
    expected = pyproject_meta["project"]["version"]
    assert isinstance(expected, str) and expected
    assert hl.__version__ == expected


def test_console_scripts_and_application_modules(pyproject_meta):
    from hallucination_lab.api.task_config import TASKS

    assert pyproject_meta["project"]["scripts"] == {
        "hl": "hallucination_lab.commands:main",
        "hallucination-lab": "hallucination_lab.cli:cli_entrypoint",
    }
    for task in TASKS:
        package = f"hallucination_lab.applications.{task}"
        app = importlib.import_module(package)
        assert "main" not in app.__all__ and not hasattr(app, "main")
        assert importlib.util.find_spec(f"{package}.cli") is None
        assert importlib.util.find_spec(f"{package}.__main__") is None
        assert callable(app.check) and callable(app.run)


def test_public_exports_and_lazy_import_boundary() -> None:
    """Importing non-compute modules and public exports must not load JAX, NumPy, or AF3."""
    expected_init = Path(hl.__file__).resolve()
    pkg_parent = expected_init.parents[1]
    probe = f"""
import importlib, pathlib, sys

preloaded = [m for m in {FORBIDDEN_EAGER_MODULES!r} if m in sys.modules]
assert not preloaded, f"Subprocess started with forbidden modules already loaded: {{preloaded}}"

import hallucination_lab as hl
assert pathlib.Path(hl.__file__).resolve() == pathlib.Path({str(expected_init)!r}), (
    f"Imported unexpected hallucination_lab: {{hl.__file__!r}}"
)

for mod_name in {NON_COMPUTE_MODULES!r}:
    importlib.import_module(mod_name)

for attr in ("check", "score", "run", "status", "checkpoint", "resume", "stop", "export", "batch", "execute", "CONFIG_SCHEMA", "Request", "ErrorCode"):
    assert getattr(hl, attr) is not None

from hallucination_lab.api import nest_dotted_overrides, parse_override_assignment
from hallucination_lab.config import (
    nest_dotted_overrides as cfg_nest_dotted_overrides,
    parse_override_assignment as cfg_parse_override_assignment,
)
assert nest_dotted_overrides is cfg_nest_dotted_overrides
assert parse_override_assignment is cfg_parse_override_assignment

leaked = [m for m in {FORBIDDEN_EAGER_MODULES!r} if m in sys.modules]
assert not leaked, f"Eager heavy imports detected: {{leaked}}"
"""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH",)
    }
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Only add package parent if not already imported from site-packages/dist-packages
    if pkg_parent.name not in ("site-packages", "dist-packages"):
        env["PYTHONPATH"] = str(pkg_parent)
    proc = subprocess.run(
        [sys.executable, "-B", "-P", "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_verify_install_reads_metadata_dynamically_without_hardcoded_version(
    repo_root: Path,
    pyproject_meta: dict,
    tmp_path: Path,
) -> None:
    script_path = repo_root / "tests" / "release" / "verify_install.py"
    version = pyproject_meta["project"]["version"]
    assert version not in script_path.read_text(encoding="utf-8"), (
        "verify_install.py must read version from wheel metadata and pyproject.toml, not hardcode it"
    )

    mod = _load_verify_install_module(repo_root)
    parsed = mod.read_pyproject_metadata(repo_root / "pyproject.toml")
    assert parsed["distribution"] == pyproject_meta["project"]["name"]
    assert parsed["version"] == version
    assert parsed["package"] == "hallucination_lab"
    assert parsed["scripts"] == pyproject_meta["project"]["scripts"]

    # Synthetic valid wheel metadata round-trip
    good_whl = tmp_path / f"hallucination_lab-{version}-py3-none-any.whl"
    with zipfile.ZipFile(good_whl, "w") as zf:
        zf.writestr(
            f"hallucination_lab-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.3\nName: hallucination-lab\nVersion: {version}\n",
        )
    with zipfile.ZipFile(good_whl, "r") as zf:
        dist_info, name, whl_ver = mod.read_wheel_metadata(zf)
    assert dist_info == f"hallucination_lab-{version}.dist-info"
    assert name == "hallucination-lab"
    assert whl_ver == version

    # Missing METADATA must fail closed with SystemExit
    bad_whl = tmp_path / "broken.whl"
    with zipfile.ZipFile(bad_whl, "w") as zf:
        zf.writestr("hallucination_lab/__init__.py", "")
    with zipfile.ZipFile(bad_whl, "r") as zf:
        with pytest.raises(SystemExit):
            mod.read_wheel_metadata(zf)


@pytest.mark.parametrize(
    ("case", "saved_kind", "new_weights", "explicit_cuda"),
    [
        ("switch", "managed", "b", False),
        ("same_alias", "managed", "alias_a", False),
        ("same_omitted", "managed", None, False),
        ("external", "external", "b", False),
        ("explicit_override", "managed", "b", True),
    ],
)
def test_install_reinstall_cuda_weights_link_invalidation(
    repo_root: Path,
    tmp_path: Path,
    case: str,
    saved_kind: str,
    new_weights: str | None,
    explicit_cuda: bool,
) -> None:
    root = tmp_path.resolve()
    work = root / "repo"
    fake_bin = root / "bin"
    paths = work / ".venv" / "hl-paths"
    managed = work / ".venv" / "cuda-weights.Ab12Cd" / "bundle"
    external = root / "ext" / "cuda-weights.Ab12Cd" / "bundle"
    override = root / "override"
    for directory in (paths, fake_bin, managed, external, override):
        directory.mkdir(parents=True)

    install_dst = work / "install.sh"
    install_dst.write_text((repo_root / "install.sh").read_text(encoding="utf-8"), encoding="utf-8")
    fake_uv = fake_bin / "uv"
    fake_uv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_uv.chmod(0o755)

    weights_a = root / "a.bin"
    weights_b = root / "b.bin"
    marker = managed / "keep"
    for path in (weights_a, weights_b, marker):
        path.write_bytes(b"")
    alias_a = root / "alias_a.bin"
    alias_a.symlink_to(weights_a)

    saved = managed if saved_kind == "managed" else external
    weights_record = paths / "HL_WEIGHTS_PATH"
    cuda_record = paths / "HALLUCINATION_LAB_CUDA_WEIGHTS_DIR"
    weights_record.write_text(f"{weights_a}\n", encoding="utf-8")
    cuda_record.write_text(f"{saved}\n", encoding="utf-8")

    env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HALLUCINATION_LAB_DISABLE_CUDA": "1",
    }
    if new_weights == "b":
        env["HL_WEIGHTS_PATH"] = str(weights_b)
    elif new_weights == "alias_a":
        env["HL_WEIGHTS_PATH"] = str(alias_a)
    if explicit_cuda:
        env["HALLUCINATION_LAB_CUDA_WEIGHTS_DIR"] = str(override)

    proc = subprocess.run(
        ["bash", str(install_dst)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    if case == "switch":
        expected_cuda = ""
    elif explicit_cuda:
        expected_cuda = str(override)
    else:
        expected_cuda = str(saved)
    expected_weights = str(weights_b) if new_weights == "b" else str(weights_a)

    assert cuda_record.read_text(encoding="utf-8").strip() == expected_cuda
    assert weights_record.read_text(encoding="utf-8").strip() == expected_weights
    assert marker.is_file()
