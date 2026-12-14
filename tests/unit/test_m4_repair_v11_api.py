"""M4 v11 unit tests: legal POSIX surrogateescape paths in CLI JSON & export.

Pure CPU-only tests (zero GPU, zero mocks for status/export, zero edits to old tests):
1. Real POSIX non-UTF-8 byte directory & file names (``os.fsdecode(b'test_\x80')``):
   - Real completed ``api.run`` into a ``surrogateescape`` directory with a real
     ``surrogateescape`` ``model.weights_path`` recorded inside ``resolved_config.json``.
   - Real ``cli.main`` ``status`` on BOTH UTF-8 ``errors='strict'`` AND
     ``errors='surrogateescape'`` streams -> rc=0, strictly valid UTF-8 single JSON
     on stdout (zero raw ``0x80`` bytes), lossless ``json.loads`` round-trip of exact
     POSIX path bytes.
   - Independent subprocess ``python -P -m hallucination_lab status`` & ``export``
     invoked with raw POSIX bytes argv -> raw stdout bytes strictly UTF-8 decodeable
     single JSON with lossless round-trip.
   - Real full ``export`` in BOTH ``json`` and ``markdown`` formats -> complete
     ``summary.json``, ``resolved_config.json``, ``history.json``,
     ``export_manifest.json`` (digest & file_hashes verified byte-for-byte),
     distogram blobs, and ``report.md`` (for markdown), with cryptographic proof
     that the source run directory is completely unmodified.
2. Ordinary Unicode + spaces positive control (``测试_αβγ dir``):
   - Lossless JSON semantics across CLI ``status`` & ``export`` (``json`` & ``markdown``)
     and readable UTF-8 ``report.md`` (preserving direct UTF-8 Unicode in Markdown).
3. Serialization hygiene & zero eager heavy imports for ``cli`` and ``reports``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import hallucination_lab.api as api
import hallucination_lab.cli as cli
import hallucination_lab.reports as reports
from hallucination_lab.contracts import (
    ExtensionBindings,
    ExtensionRef,
    Request,
    RequestStatus,
    RunStatus,
    sha256_canonical_json,
)
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import make_compact_single_state_config

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
REPO_ROOT = Path(__file__).resolve().parents[2]
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"


def _snapshot_tree_hashes(root: Path) -> dict[str, str]:
    """Return relative-path -> SHA-256 map for every file under ``root``."""
    out: dict[str, str] = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            full = Path(dirpath) / fname
            rel = str(full.relative_to(root))
            out[rel] = hashlib.sha256(full.read_bytes()).hexdigest()
    return dict(sorted(out.items()))


def _run_cli_with_utf8_stream(
    argv: list[str],
    *,
    errors: str,
) -> tuple[int, bytes, bytes]:
    """Run ``cli.main`` against real UTF-8 TextIOWrapper streams with explicit error handler."""
    out_buf = io.BytesIO()
    err_buf = io.BytesIO()
    out_stream = io.TextIOWrapper(out_buf, encoding="utf-8", errors=errors, newline="\n")
    err_stream = io.TextIOWrapper(err_buf, encoding="utf-8", errors=errors, newline="\n")
    rc = cli.main(argv, stdout=out_stream, stderr=err_stream)
    out_stream.flush()
    err_stream.flush()
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _subproc_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["NUMEXPR_NUM_THREADS"] = "2"
    env["PYTHONPATH"] = os.pathsep.join([str(SRC_ROOT), str(REPO_ROOT)])
    return env


def _verify_export_bundle_strict_utf8(
    exp_dir: Path,
    *,
    expect_markdown: bool,
    expected_run_id: str,
    expected_weights_path: str,
    expected_num_commits: int,
    expected_num_opt_steps: int,
) -> dict[str, Any]:
    """Verify every exported artifact is strictly UTF-8, hash-intact, and losslessly round-trips."""
    man_path = exp_dir / "export_manifest.json"
    assert man_path.is_file()
    man_raw = man_path.read_bytes()
    assert b"\x80" not in man_raw
    man_doc = json.loads(man_raw.decode("utf-8", errors="strict"))
    assert man_doc["run_id"] == expected_run_id
    assert man_doc["run_status"] == RunStatus.COMPLETED.value
    assert man_doc["format"] == ("markdown" if expect_markdown else "json")

    man_body = {k: v for k, v in man_doc.items() if k != "export_digest"}
    assert man_doc["export_digest"] == sha256_canonical_json(man_body)

    file_hashes = man_doc["file_hashes"]
    for req_json in ("summary.json", "resolved_config.json", "history.json"):
        assert req_json in file_hashes
        fp = exp_dir / req_json
        assert fp.is_file()
        raw_b = fp.read_bytes()
        assert b"\x80" not in raw_b, f"Raw non-UTF-8 byte 0x80 leaked into {req_json}"
        assert hashlib.sha256(raw_b).hexdigest() == file_hashes[req_json]
        # Must strictly decode as UTF-8 and parse as valid JSON
        json.loads(raw_b.decode("utf-8", errors="strict"))

    # Verify all remaining indexed artifacts (distogram blobs, report.md)
    for rel, expected_sha in file_hashes.items():
        fp = exp_dir / rel
        assert fp.is_file(), f"Missing exported file {rel}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == expected_sha

    resolved_doc = json.loads((exp_dir / "resolved_config.json").read_text(encoding="utf-8", errors="strict"))
    assert resolved_doc["effective"]["model"]["weights_path"] == expected_weights_path
    assert os.fsencode(resolved_doc["effective"]["model"]["weights_path"]) == os.fsencode(expected_weights_path)
    assert resolved_doc["raw"]["model"]["weights_path"] == expected_weights_path

    summary_doc = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8", errors="strict"))
    assert summary_doc["run_id"] == expected_run_id
    assert summary_doc["run_status"] == RunStatus.COMPLETED.value
    assert summary_doc["num_commits"] == expected_num_commits
    assert summary_doc["num_opt_steps"] == expected_num_opt_steps
    assert summary_doc["final"] is not None and summary_doc["best"] is not None

    history_doc = json.loads((exp_dir / "history.json").read_text(encoding="utf-8", errors="strict"))
    assert len(history_doc["commits"]) == expected_num_commits
    assert len(history_doc["opt_steps"]) == expected_num_opt_steps

    md_path = exp_dir / "report.md"
    if expect_markdown:
        assert "report.md" in file_hashes
        assert md_path.is_file()
        md_raw = md_path.read_bytes()
        assert b"\x80" not in md_raw
        md_text = md_raw.decode("utf-8", errors="strict")
        assert expected_run_id in md_text
        assert "## Final Result (`final`)" in md_text
        assert "## Best Result (`best`)" in md_text
        assert "## Confirmed History" in md_text
    else:
        assert "report.md" not in file_hashes
        assert not md_path.exists()

    return {
        "manifest": man_doc,
        "resolved_config": resolved_doc,
        "summary": summary_doc,
        "history": history_doc,
    }


def test_v11_posix_surrogateescape_real_run_status_cli_streams_subprocess_and_exports(
    tmp_path: Path,
) -> None:
    # Real POSIX byte directory/file names containing 0x80 (surrogateescape '\udc80')
    base_dir = tmp_path / os.fsdecode(b"base_\x80_dir")
    base_dir.mkdir()
    weights_file = base_dir / os.fsdecode(b"weights_\x80.bin")
    weights_file.write_bytes(b"dummy-weights-v11")
    weights_abs = str(weights_file.resolve())
    assert "\udc80" in weights_abs

    run_dir = tmp_path / os.fsdecode(b"test_\x80")
    exp_json_dir = tmp_path / os.fsdecode(b"export_json_\x80")
    exp_md_dir = tmp_path / os.fsdecode(b"export_md_\x80")

    cfg = make_compact_single_state_config(
        total_steps=2,
        root_seed=19,
        weights_path=weights_abs,
    )
    run_rec = api.run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert run_rec.request_status == RequestStatus.DONE
    assert run_rec.run_status == RunStatus.COMPLETED
    run_id = run_rec.run_id
    assert isinstance(run_id, str) and run_id
    run_dir_resolved = str(run_dir.resolve())
    assert "\udc80" in run_dir_resolved
    assert run_rec.payload is not None and run_rec.payload["run_dir"] == run_dir_resolved

    # Snapshot every file in source run_dir BEFORE status/export to prove immutability
    source_before = _snapshot_tree_hashes(run_dir)
    assert "config/resolved_config.json" in source_before

    # 1. Real CLI status on BOTH UTF-8 errors='strict' AND errors='surrogateescape' streams
    for err_mode in ("strict", "surrogateescape"):
        rc, out_b, err_b = _run_cli_with_utf8_stream(
            ["status", "--run-dir", str(run_dir)],
            errors=err_mode,
        )
        assert rc == 0, f"[{err_mode}] status failed: stderr={err_b!r}"
        assert err_b == b""
        assert b"\x80" not in out_b, f"[{err_mode}] raw non-UTF-8 0x80 leaked to stdout"
        out_text = out_b.decode("utf-8", errors="strict")
        lines = [ln for ln in out_text.splitlines() if ln.strip()]
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["request_status"] == "DONE"
        assert rec["run_status"] == "COMPLETED"
        assert rec["run_id"] == run_id
        assert rec["payload"]["run_dir"] == run_dir_resolved
        assert os.fsencode(rec["payload"]["run_dir"]) == os.fsencode(run_dir_resolved)

    # 2. Independent subprocess: raw bytes argv -> raw bytes stdout strictly valid UTF-8 JSON
    proc_st = subprocess.run(
        [
            os.fsencode(sys.executable),
            b"-P",
            b"-m",
            b"hallucination_lab",
            b"status",
            b"--run-dir",
            os.fsencode(str(run_dir)),
        ],
        env=_subproc_env(),
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc_st.returncode == 0, f"subprocess status failed: {proc_st.stderr!r}"
    assert proc_st.stderr == b""
    assert b"\x80" not in proc_st.stdout
    sub_st_lines = [ln for ln in proc_st.stdout.decode("utf-8", errors="strict").splitlines() if ln.strip()]
    assert len(sub_st_lines) == 1
    sub_st = json.loads(sub_st_lines[0])
    assert sub_st["request_status"] == "DONE"
    assert sub_st["run_status"] == "COMPLETED"
    assert sub_st["payload"]["run_dir"] == run_dir_resolved
    assert os.fsencode(sub_st["payload"]["run_dir"]) == os.fsencode(run_dir_resolved)

    # 3. Full export (format=json) via independent CLI subprocess with raw bytes argv
    proc_exp_json = subprocess.run(
        [
            os.fsencode(sys.executable),
            b"-P",
            b"-m",
            b"hallucination_lab",
            b"export",
            b"--run-dir",
            os.fsencode(str(run_dir)),
            b"--output",
            os.fsencode(str(exp_json_dir)),
            b"--format",
            b"json",
        ],
        env=_subproc_env(),
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert proc_exp_json.returncode == 0, f"subprocess export json failed: {proc_exp_json.stderr!r}"
    assert proc_exp_json.stderr == b""
    assert b"\x80" not in proc_exp_json.stdout
    exp_json_rec = json.loads(proc_exp_json.stdout.decode("utf-8", errors="strict"))
    assert exp_json_rec["request_status"] == "DONE"
    assert exp_json_rec["payload"]["run_dir"] == run_dir_resolved
    assert exp_json_rec["payload"]["output_dir"] == str(exp_json_dir.resolve())
    assert exp_json_rec["payload"]["export_manifest_path"] == str((exp_json_dir / "export_manifest.json").resolve())
    assert os.fsencode(exp_json_rec["payload"]["output_dir"]) == os.fsencode(str(exp_json_dir.resolve()))

    _verify_export_bundle_strict_utf8(
        exp_json_dir,
        expect_markdown=False,
        expected_run_id=run_id,
        expected_weights_path=weights_abs,
        expected_num_commits=3,
        expected_num_opt_steps=2,
    )

    # 4. Full export (format=markdown) via cli.main on strict UTF-8 stream
    rc_md, out_md_b, err_md_b = _run_cli_with_utf8_stream(
        ["export", "--run-dir", str(run_dir), "--output", str(exp_md_dir), "--format", "markdown"],
        errors="strict",
    )
    assert rc_md == 0, f"cli export markdown failed: {err_md_b!r}"
    assert err_md_b == b""
    assert b"\x80" not in out_md_b
    exp_md_rec = json.loads(out_md_b.decode("utf-8", errors="strict"))
    assert exp_md_rec["request_status"] == "DONE"
    assert exp_md_rec["payload"]["run_dir"] == run_dir_resolved
    assert exp_md_rec["payload"]["output_dir"] == str(exp_md_dir.resolve())
    assert os.fsencode(exp_md_rec["payload"]["output_dir"]) == os.fsencode(str(exp_md_dir.resolve()))

    _verify_export_bundle_strict_utf8(
        exp_md_dir,
        expect_markdown=True,
        expected_run_id=run_id,
        expected_weights_path=weights_abs,
        expected_num_commits=3,
        expected_num_opt_steps=2,
    )

    # 4b. Read-only check(export) and terminal stop via CLI on strict UTF-8 stream
    rc_ce, out_ce_b, err_ce_b = _run_cli_with_utf8_stream(
        [
            "check",
            "--operation",
            "export",
            "--run-dir",
            str(run_dir),
            "--output",
            str(tmp_path / os.fsdecode(b"exp_chk_\x80")),
            "--format",
            "markdown",
        ],
        errors="strict",
    )
    assert rc_ce == 0 and err_ce_b == b"" and b"\x80" not in out_ce_b
    ce_rec = json.loads(out_ce_b.decode("utf-8", errors="strict"))
    assert ce_rec["request_status"] == "DONE"
    assert ce_rec["payload"]["run_summary"]["run_dir"] == run_dir_resolved
    assert os.fsencode(ce_rec["payload"]["run_summary"]["run_dir"]) == os.fsencode(run_dir_resolved)

    rc_sp, out_sp_b, err_sp_b = _run_cli_with_utf8_stream(
        ["stop", "--run-dir", str(run_dir)],
        errors="strict",
    )
    assert rc_sp == 0 and err_sp_b == b"" and b"\x80" not in out_sp_b
    sp_rec = json.loads(out_sp_b.decode("utf-8", errors="strict"))
    assert sp_rec["payload"]["already_terminal"] is True
    assert sp_rec["payload"]["run_dir"] == run_dir_resolved
    assert os.fsencode(sp_rec["payload"]["run_dir"]) == os.fsencode(run_dir_resolved)

    # 5. Source run_dir remained strictly read-only & byte-identical throughout
    assert _snapshot_tree_hashes(run_dir) == source_before


def test_v11_unicode_and_spaces_positive_control_json_and_readable_markdown(
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "配置_αβγ dir"
    base_dir.mkdir()
    weights_file = base_dir / "权重_αβγ 1.bin"
    weights_file.write_bytes(b"dummy-weights-unicode")
    weights_abs = str(weights_file.resolve())

    run_dir = tmp_path / "运行_αβγ dir"
    exp_json_dir = tmp_path / "导出_json αβγ"
    exp_md_dir = tmp_path / "导出_md αβγ"

    cfg = make_compact_single_state_config(
        total_steps=1,
        root_seed=23,
        weights_path=weights_abs,
    )
    run_rec = api.run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert run_rec.request_status == RequestStatus.DONE
    assert run_rec.run_status == RunStatus.COMPLETED
    run_id = run_rec.run_id
    assert isinstance(run_id, str)
    source_before = _snapshot_tree_hashes(run_dir)

    # CLI status round-trips ordinary Unicode + spaces exactly
    rc_st, out_st_b, err_st_b = _run_cli_with_utf8_stream(
        ["status", "--run-dir", str(run_dir)],
        errors="strict",
    )
    assert rc_st == 0 and err_st_b == b""
    st_rec = json.loads(out_st_b.decode("utf-8", errors="strict"))
    assert st_rec["payload"]["run_dir"] == str(run_dir.resolve())

    # CLI export json + markdown
    for fmt, out_dir, is_md in (
        ("json", exp_json_dir, False),
        ("markdown", exp_md_dir, True),
    ):
        rc_e, out_e_b, err_e_b = _run_cli_with_utf8_stream(
            ["export", "--run-dir", str(run_dir), "--output", str(out_dir), "--format", fmt],
            errors="strict",
        )
        assert rc_e == 0 and err_e_b == b""
        e_rec = json.loads(out_e_b.decode("utf-8", errors="strict"))
        assert e_rec["payload"]["run_dir"] == str(run_dir.resolve())
        assert e_rec["payload"]["output_dir"] == str(out_dir.resolve())
        _verify_export_bundle_strict_utf8(
            out_dir,
            expect_markdown=is_md,
            expected_run_id=run_id,
            expected_weights_path=weights_abs,
            expected_num_commits=2,
            expected_num_opt_steps=1,
        )

    # Direct Markdown renderer preserves ordinary Unicode verbatim (readable UTF-8, not ASCII-escaped)
    summary_doc = json.loads((exp_md_dir / "summary.json").read_text(encoding="utf-8", errors="strict"))
    history_doc = json.loads((exp_md_dir / "history.json").read_text(encoding="utf-8", errors="strict"))
    summary_u = dict(summary_doc)
    summary_u["final"] = dict(summary_doc["final"])
    summary_u["final"]["comparability_scope"] = "作用域_αβγ_v1"
    md_u = reports.render_markdown_report(summary=summary_u, commits=history_doc["commits"])
    assert "作用域_αβγ_v1" in md_u
    assert md_u.encode("utf-8").decode("utf-8", errors="strict") == md_u

    assert _snapshot_tree_hashes(run_dir) == source_before


def test_v11_cli_and_reports_zero_eager_heavy_imports() -> None:
    script = (
        "import json, sys\n"
        "import hallucination_lab.cli, hallucination_lab.reports\n"
        "heavy = [m for m in ('jax', 'jaxlib', 'numpy', 'alphafold3', 'ml_dtypes') if m in sys.modules]\n"
        "print(json.dumps({'heavy': heavy}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-P", "-c", script],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == {"heavy": []}
