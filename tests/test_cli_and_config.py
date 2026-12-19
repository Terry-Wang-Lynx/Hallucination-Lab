"""CLI success/failure exit codes, CONFIG_SCHEMA defaults, and override precedence."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

from hallucination_lab.config import (
    CONFIG_SCHEMA,
    RunConfig,
    nest_dotted_overrides,
    parse_override_assignment,
    resolve_config,
    resolve_run_config,
)
from hallucination_lab.contracts import (
    ERROR_EXIT_CODES,
    ErrorCode,
    HallucinationLabError,
    VALID_OPERATIONS,
    resolve_eval_seed,
)


def test_cli_version_and_help(run_cli, pyproject_meta: dict) -> None:
    rc_v, out_v, err_v = run_cli(["--version"])
    assert rc_v == 0
    assert out_v == ""
    assert pyproject_meta["project"]["version"] in err_v

    rc_h, out_h, err_h = run_cli(["--help"])
    assert rc_h == 0
    help_text = out_h + err_h
    for subcmd in ("check", "score", "run", "status", "checkpoint", "resume", "stop", "export", "batch"):
        assert subcmd in help_text


def test_cli_usage_and_read_error_receipts(run_cli, tmp_path: Path) -> None:
    # Unknown option -> USAGE exit code with structured JSON diagnostic on stderr
    rc_u, out_u, err_u = run_cli(["--not-a-real-flag"])
    assert rc_u == ERROR_EXIT_CODES[ErrorCode.USAGE]
    assert out_u == ""
    err_doc = json.loads(err_u)
    assert err_doc["request_status"] == "FAILED"
    assert err_doc["error"]["code"] == ErrorCode.USAGE.value
    assert err_doc["error"]["exit_code"] == rc_u

    # Missing config file -> READ exit code
    missing_cfg = tmp_path / "missing.toml"
    rc_r, out_r, err_r = run_cli(["check", "--operation", "run", "--config", str(missing_cfg)])
    assert rc_r == ERROR_EXIT_CODES[ErrorCode.READ]
    assert out_r == ""
    err_doc_r = json.loads(err_r)
    assert err_doc_r["error"]["code"] == ErrorCode.READ.value

    # Missing run dir on status -> READ exit code
    rc_s, _, err_s = run_cli(["status", "--run-dir", str(tmp_path / "no_such_run")])
    assert rc_s == ERROR_EXIT_CODES[ErrorCode.READ]
    assert json.loads(err_s)["error"]["code"] == ErrorCode.READ.value


def test_cli_status_export_and_destination_conflict(run_cli, build_complete_run, tmp_path: Path) -> None:
    run_dir = tmp_path / "completed_run"
    info = build_complete_run(run_dir, run_id="run_cli_001", seqs=("AC", "AD", "AE"), scores=(1.5, 0.4, 0.9))

    # status succeeds with exact final/best commit indices
    rc_st, out_st, err_st = run_cli(["status", "--run-dir", str(run_dir)])
    assert rc_st == 0, err_st
    st_doc = json.loads(out_st)
    assert st_doc["request_status"] == "DONE"
    assert st_doc["run_status"] == "COMPLETED"
    assert st_doc["run_id"] == info["run_id"]
    assert st_doc["payload"]["exportable"] is True
    assert st_doc["payload"]["final"]["commit_seq"] == 2
    assert st_doc["payload"]["best"]["commit_seq"] == 1

    # export JSON bundle
    export_json = tmp_path / "export_json"
    rc_ej, out_ej, err_ej = run_cli(["export", "--run-dir", str(run_dir), "--output", str(export_json), "--format", "json"])
    assert rc_ej == 0, err_ej
    assert json.loads(out_ej)["request_status"] == "DONE"
    summary = json.loads((export_json / "summary.json").read_text(encoding="utf-8"))
    history = json.loads((export_json / "history.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == info["run_id"]
    assert summary["best"]["commit_seq"] == 1
    assert summary["final"]["commit_seq"] == 2
    assert len(history["commits"]) == 3

    # export Markdown bundle
    export_md = tmp_path / "export_md"
    rc_em, _, err_em = run_cli(["export", "--run-dir", str(run_dir), "--output", str(export_md), "--format", "markdown"])
    assert rc_em == 0, err_em
    assert (export_md / "summary.json").is_file()
    assert (export_md / "report.md").is_file()

    # Re-exporting to an existing destination fails cleanly with DESTINATION
    before_summary = (export_json / "summary.json").read_bytes()
    rc_dup, _, err_dup = run_cli(["export", "--run-dir", str(run_dir), "--output", str(export_json), "--format", "json"])
    assert rc_dup == ERROR_EXIT_CODES[ErrorCode.DESTINATION]
    assert json.loads(err_dup)["error"]["code"] == ErrorCode.DESTINATION.value
    assert (export_json / "summary.json").read_bytes() == before_summary


def test_config_defaults_immutability_and_override_precedence(make_compact_config, tmp_path: Path) -> None:
    fake_w = tmp_path / "weights.bin"
    fake_w.write_bytes(b"placeholder")

    # Verify default schema values exist and remain isolated across calls
    assert CONFIG_SCHEMA["model.implementation"].default == "balanced_cuda"
    assert CONFIG_SCHEMA["model.execution_mode"].default == "auto"

    base = make_compact_config(weights_path=str(fake_w), root_seed=11, learning_rate=0.1)
    # Remove optional defaultable fields to verify schema materialization
    base["model"].pop("num_msa", None)
    base["model"].pop("msa_sampling", None)

    parsed_overrides = nest_dotted_overrides(
        [
            parse_override_assignment("run.root_seed=99"),
            parse_override_assignment("optimizer.params.learning_rate=0.25"),
        ]
    )
    resolved_a = resolve_config(config=copy.deepcopy(base), overrides=parsed_overrides, operation="run")
    assert resolved_a.effective["run"]["root_seed"] == 99
    assert resolved_a.effective["optimizer"]["params"]["learning_rate"] == pytest.approx(0.25)
    assert resolved_a.effective["model"]["num_msa"] == CONFIG_SCHEMA["model.num_msa"].default
    assert resolved_a.effective["model"]["msa_sampling"] == CONFIG_SCHEMA["model.msa_sampling"].default
    assert resolved_a.sources["run.root_seed"] == "override"
    assert resolved_a.sources["model.num_msa"] == "default"

    # Mutating a separate dict or calling again without overrides keeps defaults pristine
    resolved_b = resolve_config(config=copy.deepcopy(base), overrides={}, operation="run")
    assert resolved_b.effective["run"]["root_seed"] == 11
    assert resolved_b.effective["optimizer"]["params"]["learning_rate"] == pytest.approx(0.1)


def test_config_rejects_unknown_fields_bad_version_and_backend_conflicts(make_compact_config, tmp_path: Path) -> None:
    fake_w = tmp_path / "weights.bin"
    fake_w.write_bytes(b"placeholder")

    # Unknown top-level key rejected
    bad_unknown = make_compact_config(weights_path=str(fake_w))
    bad_unknown["unexpected_section"] = {"x": 1}
    with pytest.raises(HallucinationLabError) as exc_u:
        resolve_config(config=bad_unknown, operation="run")
    assert exc_u.value.diagnostic.code in (ErrorCode.CONFIG, ErrorCode.USAGE)

    # Unsupported schema version rejected
    bad_ver = make_compact_config(weights_path=str(fake_w))
    bad_ver["version"] = 99
    with pytest.raises(HallucinationLabError) as exc_v:
        resolve_config(config=bad_ver, operation="run")
    assert exc_v.value.diagnostic.code in (ErrorCode.CONFIG, ErrorCode.USAGE)

    # Conflicting precision tier vs explicit implementation rejected
    conflict = make_compact_config(weights_path=str(fake_w))
    conflict["precision"] = {"tier": "fast"}
    conflict["model"]["implementation"] = "native"
    with pytest.raises(HallucinationLabError) as exc_c:
        resolve_config(config=conflict, operation="run")
    assert exc_c.value.diagnostic.code in (ErrorCode.CONFIG, ErrorCode.USAGE)


def test_defaults_parity_across_schema_file_python_and_run_config(minimal_config_path: Path) -> None:
    """Omitting precision/implementation/run/eval yields identical defaults across schema, TOML, dict, and RunConfig()."""
    from_file = resolve_config(config_path=minimal_config_path, operation="run")
    from_dict = resolve_config(
        config=tomllib.loads(minimal_config_path.read_text(encoding="utf-8")),
        operation="run",
    )
    rc = RunConfig()
    resolved_rc, _ = resolve_run_config(RunConfig())

    assert from_file.effective == from_dict.effective
    assert from_file.config_digest == from_dict.config_digest

    eff = from_file.effective
    assert eff["precision"]["tier"] == CONFIG_SCHEMA["precision.tier"].default == rc.precision_policy.tier == resolved_rc.precision_policy.tier
    assert eff["model"]["implementation"] == CONFIG_SCHEMA["model.implementation"].default == rc.implementation == resolved_rc.implementation
    assert eff["model"]["execution_mode"] == CONFIG_SCHEMA["model.execution_mode"].default == rc.execution_mode == resolved_rc.execution_mode
    assert eff["model"]["compute_backend"] == CONFIG_SCHEMA["model.compute_backend"].default == rc.compute_backend == resolved_rc.compute_backend
    assert from_file.sources["model.compute_backend"] == "default"
    assert from_dict.sources["model.compute_backend"] == "default"
    assert eff["model"]["cuda_grad_precision"] == rc.cuda_grad_precision == resolved_rc.cuda_grad_precision
    for field in (
        "param_dtype", "model_weights_storage_dtype", "model_compute_dtype",
        "output_dtype", "loss_dtype", "matmul_precision",
        "flash_attention_implementation", "use_glu_kernel", "index_dtype",
        "mask_dtype", "policy_digest",
    ):
        assert eff["precision"][field] == getattr(rc.precision_policy, field) == getattr(resolved_rc.precision_policy, field)

    for schema_key, eff_val, rc_val in (
        ("run.root_seed", eff["run"]["root_seed"], rc.root_seed),
        ("run.eval_seed", eff["run"]["eval_seed"], rc.eval_seed),
        ("run.vjp_mode", eff["run"]["vjp_mode"], rc.vjp_mode),
        ("run.return_aux_embeddings", eff["run"]["return_aux_embeddings"], rc.return_aux_embeddings),
        ("model.msa_sampling", eff["model"]["msa_sampling"], rc.msa_sampling),
        ("model.remat_pairformer", eff["model"]["remat_pairformer"], rc.remat_pairformer),
        ("model.remat_recycle", eff["model"]["remat_recycle"], rc.remat_recycle),
        ("eval.atomic_feature_mode", eff["eval"]["atomic_feature_mode"], rc.eval_atomic_feature_mode),
        ("eval.recycle_count", eff["eval"]["recycle_count"], rc.eval_recycle_count),
        ("eval.rng_policy", eff["eval"]["rng_policy"], rc.eval_rng_policy),
    ):
        assert eff_val == CONFIG_SCHEMA[schema_key].default == rc_val
        assert from_file.sources[schema_key] == "default"
        assert from_dict.sources[schema_key] == "default"

    assert eff["model"]["num_msa"] == CONFIG_SCHEMA["model.num_msa"].default
    assert eff["run"]["retain_distograms"] == CONFIG_SCHEMA["run.retain_distograms"].default
    probe = (
        "import sys, tomllib\n"
        "from pathlib import Path\n"
        "from hallucination_lab.config import RunConfig, resolve_config, resolve_run_config\n"
        f"p = Path({str(minimal_config_path)!r})\n"
        "resolve_config(config_path=p, operation='run')\n"
        "resolve_config(config=tomllib.loads(p.read_text(encoding='utf-8')), operation='run')\n"
        "RunConfig()\n"
        "resolve_run_config(RunConfig())\n"
        "assert 'alphafold3' not in sys.modules and 'jax' not in sys.modules, "
        "[m for m in ('alphafold3', 'jax') if m in sys.modules]\n"
    )
    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    pkg_parent = str(Path(resolve_config.__code__.co_filename).resolve().parents[2])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_parent}{os.pathsep}{existing_pp}" if existing_pp else pkg_parent
    proc = subprocess.run([sys.executable, "-B", "-c", probe], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"Clean import probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_cli_set_rejects_immutable_version_override(run_cli, minimal_config_path: Path) -> None:
    rc, out, err = run_cli(["check", "--operation", "run", "--config", str(minimal_config_path), "--set", "version=2"])
    assert out == "" and rc == ERROR_EXIT_CODES[ErrorCode.CONFIG]
    doc = json.loads(err)
    assert doc["request_status"] == "FAILED"
    assert doc["error"]["code"] == ErrorCode.CONFIG.value
    assert doc["error"]["field"] == "version"
    assert doc["error"]["phase"] == "config.overrides"


@pytest.mark.parametrize(
    ("argv", "prefix"),
    [([], "Missing required CLI operation"), (["unknown-op"], "Unsupported CLI operation")],
)
def test_cli_operation_error_lists_valid_operations(run_cli, argv: list[str], prefix: str) -> None:
    rc, out, err = run_cli(argv)
    assert out == "" and rc == ERROR_EXIT_CODES[ErrorCode.USAGE]
    doc = json.loads(err)
    assert doc["error"]["code"] == ErrorCode.USAGE.value
    assert doc["error"]["field"] == "operation"
    assert "batch" in VALID_OPERATIONS
    expected_ops = ", ".join(VALID_OPERATIONS)
    assert doc["error"]["message"] == f"{prefix}; expected one of {expected_ops}."


def test_resolve_eval_seed_fallback_and_config_preservation(minimal_config_path: Path) -> None:
    assert (resolve_eval_seed(17), resolve_eval_seed(17, None), resolve_eval_seed(17, 0), resolve_eval_seed(17, 23)) == (17, 17, 0, 23)
    eff_none = resolve_config(config_path=minimal_config_path, overrides={"run": {"root_seed": 17}}, operation="run").effective["run"]
    eff_zero = resolve_config(config_path=minimal_config_path, overrides={"run": {"root_seed": 17, "eval_seed": 0}}, operation="run").effective["run"]
    assert eff_none["eval_seed"] is None and resolve_eval_seed(eff_none["root_seed"], eff_none["eval_seed"]) == 17
    assert eff_zero["eval_seed"] == 0 and resolve_eval_seed(eff_zero["root_seed"], eff_zero["eval_seed"]) == 0
    assert RunConfig(root_seed=17).to_mapping()["eval_seed"] is None
    assert RunConfig(root_seed=17, eval_seed=0).to_mapping()["eval_seed"] == 0
