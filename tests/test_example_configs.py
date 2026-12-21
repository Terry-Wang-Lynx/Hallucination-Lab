"""Check the shipped task files and extension example."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

import tomllib
from hallucination_lab.config import resolve_config
from hallucination_lab.contracts import SCHEMA_VERSION

ENGINE_CONFIGS = (
    ("examples/engine/vhh_alfa.toml", "examples.distogram_bin_probe", "hallucination_lab.adam"),
    ("examples/engine/gfp.toml", "examples.distogram_bin_probe", "hallucination_lab.adam"),
    ("examples/engine/ntf2_caffeine.toml", "examples.distogram_bin_probe", "hallucination_lab.adam"),
    ("examples/engine/custom_extensions.toml", "examples.contact_entropy_loss", "examples.clipped_rmsprop"),
)


def _loaded_af3_modules() -> set[str]:
    return {name for name in sys.modules if name == "alphafold3" or name.startswith("alphafold3.")}


@pytest.mark.parametrize(("filename", "expected_loss", "expected_opt"), ENGINE_CONFIGS)
def test_static_engine_tomls_resolve(
    repo_root: Path,
    filename: str,
    expected_loss: str,
    expected_opt: str,
) -> None:
    af3_before = _loaded_af3_modules()
    toml_path = repo_root / filename
    raw = tomllib.loads(toml_path.read_text())
    assert raw["version"] == SCHEMA_VERSION

    resolved = resolve_config(config=raw, base_dir=toml_path.parent, operation="run")
    assert resolved.effective["loss"]["id"] == expected_loss
    assert resolved.effective["optimizer"]["id"] == expected_opt
    assert len(resolved.effective["problem"]["states"]) >= 1
    assert _loaded_af3_modules() - af3_before == set()


def test_engine_example_check(repo_root, tmp_path, monkeypatch, capsys):
    pytest.importorskip("jax")
    pytest.importorskip("alphafold3")
    monkeypatch.syspath_prepend(str(repo_root))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HL_WEIGHTS_PATH", "")
    monkeypatch.setattr(sys, "argv", ["in_memory"])
    from examples.engine import in_memory

    in_memory.main()
    assert "output_dir" in capsys.readouterr().out
    assert not (tmp_path / "runs").exists()
