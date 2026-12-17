"""CLI diagnostic sanitization, exit codes, and split-module message preservation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hallucination_lab.contracts import ERROR_EXIT_CODES, ErrorCode

SECRET = "SECRET_DIAG_TOKEN_98765"


def _assert_err(run_cli, argv: list[str], code: ErrorCode) -> tuple[dict, str]:
    rc, out, err = run_cli(argv)
    assert out == "" and rc == ERROR_EXIT_CODES[code], f"argv={argv!r} err={err!r}"
    doc = json.loads(err)
    assert doc["request_status"] == "FAILED"
    assert doc["error"]["code"] == code.value and doc["error"]["exit_code"] == rc
    return doc, err


@pytest.mark.parametrize(
    ("args", "code"),
    [
        (["check", "--operation", "run", "--config", "{cfg}", "--config", "{cfg}"], ErrorCode.USAGE),
        (["status", "--run-dir", "{tmp}", "--run-dir", "{tmp}"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--precision", "fast", "--precision", "native"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run.root_seed"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run..root_seed=1"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run.root_seed=1", "--set", "run.root_seed=2"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run={}", "--set", "run.root_seed=1"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run.root_seed=[bad"], ErrorCode.CONFIG),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run.root_seed=1\nother=2"], ErrorCode.CONFIG),
        ([f"--flag-{SECRET}"], ErrorCode.USAGE),
        ([f"op_{SECRET}"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", f"{{tmp}}/{SECRET}.toml"], ErrorCode.READ),
        (["status", "--run-dir", f"{{tmp}}/{SECRET}_dir"], ErrorCode.READ),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", f"run.{SECRET}=[bad"], ErrorCode.CONFIG),
    ],
)
def test_cli_errors_exit_codes_and_secret_redaction(
    run_cli,
    minimal_config_path: Path,
    tmp_path: Path,
    args: list[str],
    code: ErrorCode,
) -> None:
    argv = [t.replace("{cfg}", str(minimal_config_path)).replace("{tmp}", str(tmp_path)) for t in args]
    _, err = _assert_err(run_cli, argv, code)
    assert SECRET not in err


def test_split_module_diagnostics_preserved(
    run_cli,
    minimal_config_path: Path,
    tmp_path: Path,
) -> None:
    # _config_validation: trusted message preserved while raw secret value is never echoed
    doc_cfg, err_cfg = _assert_err(
        run_cli,
        ["check", "--operation", "run", "--config", str(minimal_config_path), "--set", f'run.root_seed="{SECRET}"'],
        ErrorCode.CONFIG,
    )
    assert (doc_cfg["error"]["field"], doc_cfg["error"]["phase"]) == ("run.root_seed", "config.overrides")
    assert "must be int" in doc_cfg["error"]["message"] and SECRET not in err_cfg

    # _api_inputs: duplicate JSON key in candidate file keeps syntax phase and detail
    cand = tmp_path / "dup.json"
    cand.write_text(f'{{"var_seqs": {{"v0": "{SECRET}"}}, "var_seqs": {{"v0": "CCCC"}}}}', encoding="utf-8")
    doc_inp, err_inp = _assert_err(
        run_cli,
        ["check", "--operation", "score", "--config", str(minimal_config_path), "--candidate", str(cand)],
        ErrorCode.CONFIG,
    )
    assert (doc_inp["error"]["field"], doc_inp["error"]["phase"]) == ("inputs.candidate_path", "config.syntax")
    assert "duplicate" in doc_inp["error"]["message"].lower() and SECRET not in err_inp
