"""Direct regression tests for verified git_commit provenance and evidence_gaps."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping

import pytest

from hallucination_lab import api, runtime
from hallucination_lab.contracts import ExtensionBindings, ExtensionRef, Request, RequestStatus, RunStatus
from tests.m4_fixtures.adapter import ContractCpuAdapter
from tests.m4_fixtures.configs import make_compact_single_state_config

PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["LC_ALL"] = "C"
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, env=env, check=True,
    ).stdout.strip()


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")


def _write_files(root: Path, files: Mapping[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _package_files(project_name: str = "hallucination-lab") -> dict[str, str]:
    return {
        "pyproject.toml": f'[project]\nname = "{project_name}"\nversion = "0.2.0.dev0"\n',
        "src/hallucination_lab/__init__.py": '__version__ = "0.2.0.dev0"\n',
        "src/hallucination_lab/runtime.py": "# runtime stub\n",
    }


def _commit_repo(repo: Path, files: Mapping[str, str]) -> str:
    _init_repo(repo)
    _write_files(repo, files)
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    return _git(repo, "rev-parse", "HEAD")


def _assert_rejected(result: tuple[str | None, str | None], *forbidden_roots: Path, expected_gap: str) -> None:
    commit, gap = result
    assert commit is None
    assert gap == expected_gap
    assert "source_tree_digest" in gap
    for root in forbidden_roots:
        assert str(root.resolve()) not in gap and root.name not in gap


def test_detect_git_commit_rejects_wheel_parent_repo_empty_and_wrong_project(tmp_path: Path) -> None:
    """Wheels, unpacked sdists in parent repos, empty repos, and wrong projects fail closed."""
    outer = tmp_path / "outer_parent_repo"
    _commit_repo(outer, {"README.md": "outer\n"})

    wheel_pkg = outer / "venv" / "lib" / "python3.12" / "site-packages" / "hallucination_lab"
    _write_files(wheel_pkg, {"__init__.py": "", "runtime.py": ""})
    _assert_rejected(runtime._detect_git_commit(wheel_pkg), tmp_path, outer, wheel_pkg, expected_gap=runtime._GIT_GAP_NOT_CHECKOUT)

    unpacked = outer / "unpacked_sdist"
    _write_files(unpacked, _package_files())
    _assert_rejected(runtime._detect_git_commit(unpacked / "src/hallucination_lab"), tmp_path, outer, unpacked, expected_gap=runtime._GIT_GAP_NOT_CHECKOUT)

    wrong = tmp_path / "wrong_project"
    _commit_repo(wrong, _package_files("other-package"))
    _assert_rejected(runtime._detect_git_commit(wrong / "src/hallucination_lab"), tmp_path, wrong, expected_gap=runtime._GIT_GAP_NOT_CHECKOUT)

    empty = tmp_path / "empty_unborn_repo"
    _init_repo(empty)
    _write_files(empty, _package_files())
    empty_pkg = empty / "src/hallucination_lab"
    _assert_rejected(runtime._detect_git_commit(empty_pkg), tmp_path, empty, expected_gap=runtime._GIT_GAP_UNAVAILABLE)

    # Valid HEAD that does not track the package still fails closed
    _write_files(empty, {"README.md": "unrelated\n"})
    _git(empty, "add", "README.md")
    _git(empty, "commit", "-m", "readme only")
    _assert_rejected(runtime._detect_git_commit(empty_pkg), tmp_path, empty, expected_gap=runtime._GIT_GAP_NOT_CHECKOUT)


def test_detect_git_commit_clean_dirty_and_git_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clean checkout returns exact HEAD; production edits and git failures omit git_commit."""
    outer = tmp_path / "outer_parent"
    outer_head = _commit_repo(outer, {"outer.txt": "outer\n"})
    repo = outer / "nested_checkout"
    head = _commit_repo(repo, {**_package_files(), ".gitignore": "*.ignored.py\n"})
    pkg = repo / "src/hallucination_lab"
    assert head != outer_head

    # Clean checkout, non-production file, and __pycache__ artifacts stay clean
    assert runtime._detect_git_commit(pkg) == (head, None)
    (repo / "notes.txt").write_text("scratch\n", encoding="utf-8")
    (pkg / "__pycache__").mkdir()
    (pkg / "__pycache__" / "runtime.cpython-312.pyc").write_bytes(b"\x00\x01")
    assert runtime._detect_git_commit(pkg) == (head, None)

    # Unstaged and staged production edits omit git_commit
    (pkg / "runtime.py").write_text("# runtime stub\n# local edit\n", encoding="utf-8")
    _assert_rejected(runtime._detect_git_commit(pkg), tmp_path, repo, expected_gap=runtime._GIT_GAP_DIRTY)
    _git(repo, "add", "src/hallucination_lab/runtime.py")
    _assert_rejected(runtime._detect_git_commit(pkg), tmp_path, repo, expected_gap=runtime._GIT_GAP_DIRTY)
    _git(repo, "reset", "--hard", "HEAD")
    assert runtime._detect_git_commit(pkg) == (head, None)

    # Untracked and gitignored .py files under src/hallucination_lab omit git_commit
    for name in ("untracked_mod.py", "secret.ignored.py"):
        extra = pkg / name
        extra.write_text("X = 1\n", encoding="utf-8")
        _assert_rejected(runtime._detect_git_commit(pkg), tmp_path, repo, expected_gap=runtime._GIT_GAP_DIRTY)
        extra.unlink()

    # Uncommitted pyproject.toml edit omits git_commit
    pp = repo / "pyproject.toml"
    orig_pp = pp.read_text(encoding="utf-8")
    pp.write_text(orig_pp + "\n# edit\n", encoding="utf-8")
    _assert_rejected(runtime._detect_git_commit(pkg), tmp_path, repo, expected_gap=runtime._GIT_GAP_DIRTY)
    pp.write_text(orig_pp, encoding="utf-8")
    assert runtime._detect_git_commit(pkg) == (head, None)

    # Missing git executable or timeout fails closed
    for exc in (FileNotFoundError("git not found"), subprocess.TimeoutExpired(["git"], 5.0)):
        def _raise(*_args: Any, _exc: BaseException = exc, **_kwargs: Any) -> Any:
            raise _exc

        monkeypatch.setattr(runtime.subprocess, "run", _raise)
        _assert_rejected(runtime._detect_git_commit(pkg), tmp_path, repo, expected_gap=runtime._GIT_GAP_UNAVAILABLE)


def test_run_export_and_resume_preserve_code_digest_when_git_commit_omitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitting git_commit records evidence_gaps cleanly while keeping source_tree_digest & resume intact."""
    monkeypatch.setattr(runtime, "_detect_git_commit", lambda *_a, **_kw: (None, runtime._GIT_GAP_NOT_CHECKOUT))

    run_dir, export_md = tmp_path / "run_omitted_git", tmp_path / "export_md"
    cfg = make_compact_single_state_config(total_steps=2, root_seed=11, eval_seed=11)
    receipt = api.run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=ContractCpuAdapter(),
        on_run_started=lambda _rid, rdir: api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)})),
    )
    assert receipt.request_status == RequestStatus.DONE
    assert receipt.run_status == RunStatus.COMPLETED
    assert receipt.error is None
    assert receipt.payload is not None and len(receipt.payload["snapshots"]) >= 1

    exp = api.export(
        Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(export_md), "format": "markdown"})
    )
    assert exp.request_status == RequestStatus.DONE and exp.error is None
    prov = json.loads((export_md / "summary.json").read_text(encoding="utf-8"))["provenance"]
    assert prov["git_commit"] is None
    assert prov["evidence_gaps"]["git_commit"] == runtime._GIT_GAP_NOT_CHECKOUT
    assert prov["source_tree_digest"] == runtime.compute_package_source_digest()
    assert len(prov["source_tree_digest"]) == 64

    md_text = (export_md / "report.md").read_text(encoding="utf-8")
    assert "**git_commit**: `None`" in md_text
    assert f"`git_commit`: {runtime._GIT_GAP_NOT_CHECKOUT}" in md_text

    resumed = api.resume(
        Request(
            operation="resume",
            inputs={
                "run_dir": str(run_dir),
                "output_dir": str(tmp_path / "run_resumed"),
                "snapshot_id": receipt.payload["snapshots"][0]["snapshot_id"],
            },
        ),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=ContractCpuAdapter(),
    )
    assert resumed.request_status == RequestStatus.DONE
    assert resumed.run_status == RunStatus.COMPLETED
    assert resumed.error is None
