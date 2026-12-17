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
    "hallucination_lab.core",
    "hallucination_lab.core.alphabet",
    "hallucination_lab.core.schedule",
    "hallucination_lab.config",
    "hallucination_lab.results",
    "hallucination_lab.storage",
    "hallucination_lab.reports",
    "hallucination_lab.runtime",
    "hallucination_lab.api",
    "hallucination_lab.cli",
    "hallucination_lab.results.reports",
    "hallucination_lab.runtime.batch",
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


def test_public_exports_and_lazy_import_boundary() -> None:
    """Importing non-compute modules and public exports must not load JAX, NumPy, or AF3."""
    pkg_parent = str(Path(hl.__file__).resolve().parents[1])
    probe = f"""
import importlib, sys
import hallucination_lab as hl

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
    # Only add package parent if not already imported from site-packages
    if "site-packages" not in pkg_parent:
        env["PYTHONPATH"] = pkg_parent
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe],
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
