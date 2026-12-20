"""Static example TOML validation, batch example preflight, and examples/ hygiene."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import pytest

import hallucination_lab as hl
from hallucination_lab import Request, receipt_to_dict
from hallucination_lab.api.task_config import TASKS
from hallucination_lab.config import load_toml_config, resolve_config
from hallucination_lab.contracts import SCHEMA_VERSION

ENGINE_CONFIGS = (
    ("examples/engine/vhh_alfa.toml", "examples.distogram_bin_probe", "hallucination_lab.adam"),
    ("examples/engine/gfp.toml", "examples.distogram_bin_probe", "hallucination_lab.adam"),
    ("examples/engine/ntf2_caffeine.toml", "examples.distogram_bin_probe", "hallucination_lab.adam"),
    ("examples/engine/custom_extensions.toml", "examples.contact_entropy_loss", "examples.clipped_rmsprop"),
    ("tests/fixtures/applications/vhh/hel_d3l11.toml", "hallucination_lab.applications.vhh.hdc_loss", "hallucination_lab.adam"),
    ("tests/fixtures/applications/binder/hel_binder.toml", "hallucination_lab.applications.binder.design_loss", "hallucination_lab.adam"),
    ("tests/fixtures/applications/pocket/ntf2_cortisol.toml", "hallucination_lab.applications.pocket.design_loss", "hallucination_lab.adam"),
    ("tests/fixtures/applications/multichain/a2b2_denovo.toml", "hallucination_lab.applications.multichain.design_loss", "hallucination_lab.adam"),
    ("tests/fixtures/applications/multichain/c3_homotrimer_symmetry.toml", "hallucination_lab.applications.multichain.design_loss", "hallucination_lab.adam"),
    ("tests/fixtures/applications/denovo/monomer_100.toml", "hallucination_lab.applications.denovo.design_loss", "hallucination_lab.adam"),
    ("tests/fixtures/applications/ligand_binder/caffeine_binder_100.toml", "hallucination_lab.applications.ligand_binder.design_loss", "hallucination_lab.adam"),
)


def _loaded_af3_modules() -> set[str]:
    return {name for name in sys.modules if name == "alphafold3" or name.startswith("alphafold3.")}


@pytest.mark.parametrize(("filename", "expected_loss", "expected_opt"), ENGINE_CONFIGS)
def test_static_engine_tomls_resolve(
    repo_root: Path,
    tmp_path: Path,
    filename: str,
    expected_loss: str,
    expected_opt: str,
) -> None:
    af3_before = _loaded_af3_modules()
    toml_path = repo_root / filename
    raw, _base_dir = load_toml_config(toml_path)
    assert raw["version"] == SCHEMA_VERSION

    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    resolved = resolve_config(
        config_path=toml_path,
        overrides={"model": {"weights_path": str(fake_w)}},
        operation="run",
    )
    assert resolved.effective["loss"]["id"] == expected_loss
    assert resolved.effective["optimizer"]["id"] == expected_opt
    assert len(resolved.effective["problem"]["states"]) >= 1
    assert _loaded_af3_modules() - af3_before == set()


@pytest.mark.parametrize("task", TASKS)
def test_compact_task_example_and_both_guides(repo_root: Path, task: str) -> None:
    folder = repo_root / "examples" / task
    path = folder / "example.toml"
    assert list(folder.glob("*.toml")) == [path]
    demo = hl.load(path)
    assert demo.task == task
    assert demo.name == f"demo-{task}"
    assert demo.options == {"input": "example"}
    for name in ("README.md", "README.zh-CN.md"):
        guide = (folder / name).read_text(encoding="utf-8")
        assert "example.toml" in guide
        assert f"{task}/{name}" in (folder.parent / name).read_text(encoding="utf-8")


def test_batch_example_preflight_api_and_cli_read_only(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run_cli,
) -> None:
    af3_before = _loaded_af3_modules()
    monkeypatch.syspath_prepend(str(repo_root))
    fake_w = tmp_path / "af3.bin"
    fake_w.write_bytes(b"placeholder")
    batch_toml = repo_root / "examples" / "engine" / "batch.toml"
    expected_ids = ["vhh_demo_s101", "vhh_demo_s102", "vhh_lr005", "custom_ext_s104"]

    out_api = tmp_path / "batch_api_not_created"
    rec = receipt_to_dict(
        hl.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "batch",
                    "batch_config_path": str(batch_toml),
                    "output_dir": str(out_api),
                    "loss_bindings": {
                        "probe": "examples.engine.probe_loss:build_distogram_bin_probe",
                        "contact": "examples.engine.custom_extensions:build_contact_loss",
                    },
                    "optimizer_bindings": {
                        "rmsprop": "examples.engine.custom_extensions:build_clipped_rmsprop",
                    },
                },
                overrides={"model": {"weights_path": str(fake_w)}},
            )
        )
    )
    assert rec["request_status"] == "DONE"
    assert not out_api.exists()
    plan_tasks = rec["payload"]["batch_preview"]["backend_plan"]["tasks"]
    assert sorted(plan_tasks.keys()) == sorted(expected_ids)

    out_cli = tmp_path / "batch_cli_not_created"
    rc, stdout, stderr = run_cli(
        [
            "check",
            "--operation",
            "batch",
            "--batch-config",
            str(batch_toml),
            "--output",
            str(out_cli),
            "--set",
            f'model.weights_path="{fake_w}"',
            "--bind-loss",
            "probe=examples.engine.probe_loss:build_distogram_bin_probe",
            "--bind-loss",
            "contact=examples.engine.custom_extensions:build_contact_loss",
            "--bind-optimizer",
            "rmsprop=examples.engine.custom_extensions:build_clipped_rmsprop",
        ]
    )
    assert rc == 0, stderr
    assert not out_cli.exists()
    cli_doc = json.loads(stdout)
    assert cli_doc["request_status"] == "DONE"
    assert sorted(cli_doc["payload"]["batch_preview"]["backend_plan"]["tasks"].keys()) == sorted(expected_ids)
    assert _loaded_af3_modules() - af3_before == set()


def test_example_links_and_coverage(repo_root: Path) -> None:
    examples_dir = repo_root / "examples"
    root_readme = examples_dir / "README.md"
    example_count = 0

    for path in sorted(examples_dir.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if path.suffix in (".toml", ".py"):
            example_count += 1
            sibling_readme = path.parent / "README.md"
            assert sibling_readme.is_file(), f"Missing {sibling_readme.relative_to(repo_root)}"
            assert path.name in sibling_readme.read_text(encoding="utf-8"), (
                f"{path.relative_to(examples_dir)} missing from {sibling_readme.relative_to(repo_root)}"
            )
        elif path.name == "README.md" and path != root_readme:
            parent_readme = path.parent.parent / "README.md"
            assert parent_readme.is_file(), f"Missing {parent_readme.relative_to(repo_root)}"
            rel_readme = f"{path.parent.name}/README.md"
            assert rel_readme in parent_readme.read_text(encoding="utf-8"), (
                f"{rel_readme} missing from {parent_readme.relative_to(repo_root)}"
            )

    assert example_count > 0, "No example files discovered under examples/"

    # Every relative markdown link across examples/ docs (EN and zh-CN) must exist
    for md_file in sorted(examples_dir.rglob("*.md")):
        md_text = md_file.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#]+)", md_text):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md_file.parent / target).resolve()
            assert resolved.exists(), f"Broken link in {md_file.relative_to(repo_root)}: {target}"
