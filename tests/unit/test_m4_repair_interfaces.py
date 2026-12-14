"""Unit & boundary tests for M4 v5 interface repairs (config, reports, cli).

Covers config, reports, and CLI responsibilities on CPU only (zero GPU):
- M1 §1 one-way dependency DAG & zero eager JAX/NumPy/AF3 imports in config/reports/cli.
- CLI error priority with broken ``--set`` literals (USAGE > READ > CONFIG version >
  raw base > overrides), same-stage lexicographic sorting of mixed override errors,
  and Python/CLI single-pipeline parity.
- ``CONFIG_SCHEMA`` & ``config.py`` validation of ``aa_bias`` (global (20,) and
  per-var ``Mapping[VarId, (L_v, 20)]`` with float64 fidelity) and ``allowed_aa_mask``
  (per-var ``Mapping[VarId, (L_v, 20)]`` strict bools, >=1 True/row), preserving all
  legal ``VarId`` strings and empty mappings ``{}``.
- CLI default ``Diagnostic`` and ``Receipt`` safe summaries (no raw argparse text,
  no untrusted ``argv[0]``, no leaked paths/sensitive values), valid ``--help``/``--version``,
  and refusal to fake-succeed on invalid mixed help/version invocations.
- Unified completeness check across ALL manifest-indexed artifacts (``static_files``
  incl. ``problem_spec.json``/``schedule_spec.json``/``problem_blobs``, non-role history
  Distograms and ``.meta.json`` sidecars, snapshots, commit index ``distogram_refs``),
  content-deduplicated copying & uniform mapping of ALL history Distogram refs in both
  ``summary.json`` and ``history.json``, JSON/Markdown authenticity, self-contained
  stopped (4 commits) / resumed (5 commits) shared-Distogram deduplicated export, and
  strict rejection of legacy missing or mismatched Distogram sidecar indexes.
- Rejection of export destinations equal to or inside the resolved source run subtree
  (direct child, nested nonexistent child, ``..`` traversal, symlink ancestor, dangling
  symlink) with zero mutation to source, plus sibling-prefix positive control and
  ``INTEGRITY > DESTINATION`` precedence.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping

import numpy as np
import pytest

from hallucination_lab import (
    CONFIG_SCHEMA,
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    Request,
    RequestStatus,
    RunStatus,
    check,
    checkpoint,
    export,
    resolve_config,
    resume,
    run,
    status,
    stop,
)
from hallucination_lab import cli as hl_cli
from hallucination_lab.config import (
    DeferredOverrideLiteral,
    parse_override_assignment,
)
from hallucination_lab.contracts import diagnostic_to_dict, sha256_canonical_json
from hallucination_lab.reports import export_run_bundle, verify_exportable_run
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    make_compact_single_state_config,
    snapshot_tree_hashes,
    write_toml_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PKG = REPO_ROOT / "src" / "hallucination_lab"


def _run_cli(argv: list[str], *, adapter: Any = None, extensions: Any = None) -> tuple[int, str, str]:
    ob, eb = io.StringIO(), io.StringIO()
    rc = hl_cli.main(argv, adapter=adapter, extensions=extensions, stdout=ob, stderr=eb)
    return rc, ob.getvalue(), eb.getvalue()


def _parse_cli_error(argv: list[str], *, expected_rc: int, expected_code: str) -> dict[str, Any]:
    rc, out, err = _run_cli(argv)
    assert rc == expected_rc, f"argv={argv!r} expected rc={expected_rc}, got {rc}; stderr={err!r}"
    assert out == "", f"Expected empty stdout on CLI error, got {out!r}"
    rec = json.loads(err)
    assert rec["payload"] is None
    assert rec["request_status"] == "FAILED"
    assert rec["error"]["code"] == expected_code
    assert rec["error"]["exit_code"] == expected_rc
    return rec


def _resign_manifest(run_dir: Path, mutator: Any) -> None:
    cur_p = run_dir / "current.json"
    cur = json.loads(cur_p.read_text(encoding="utf-8"))
    man_p = run_dir / cur["manifest_relpath"]
    man = json.loads(man_p.read_text(encoding="utf-8"))
    mutator(man)
    raw = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
    man_p.write_bytes(raw)
    cur["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    cur_p.write_text(json.dumps(cur, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _resign_snapshot_and_manifest(
    run_dir: Path,
    snap_index: int,
    snap_mutator: Any,
    *,
    manifest_mutator: Any | None = None,
) -> None:
    cur_p = run_dir / "current.json"
    cur = json.loads(cur_p.read_text(encoding="utf-8"))
    man_p = run_dir / cur["manifest_relpath"]
    man = json.loads(man_p.read_text(encoding="utf-8"))
    snap_entry = man["artifacts"]["snapshots"][snap_index]
    snap_p = run_dir / snap_entry["manifest_relpath"]
    snap_doc = json.loads(snap_p.read_text(encoding="utf-8"))
    snap_mutator(snap_doc)
    snap_body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    snap_doc["integrity_digest"] = sha256_canonical_json(snap_body)
    snap_raw = (json.dumps(snap_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    snap_p.write_bytes(snap_raw)
    snap_entry["integrity_digest"] = snap_doc["integrity_digest"]
    snap_entry["manifest_sha256"] = hashlib.sha256(snap_raw).hexdigest()
    if manifest_mutator is not None:
        manifest_mutator(man)
    man_raw = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
    man_p.write_bytes(man_raw)
    cur["manifest_sha256"] = hashlib.sha256(man_raw).hexdigest()
    cur_p.write_text(json.dumps(cur, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _contains_deferred(obj: Any) -> bool:
    if isinstance(obj, DeferredOverrideLiteral):
        return True
    if isinstance(obj, Mapping):
        return any(_contains_deferred(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_deferred(v) for v in obj)
    return False


# ---------------------------------------------------------------------------
# 1. DAG & Import Isolation (M1 §1)
# ---------------------------------------------------------------------------

def test_owner_c_dag_and_zero_eager_heavy_imports() -> None:
    """config/reports depend ONLY on stdlib+contracts; cli depends ONLY on stdlib+contracts+api."""
    allowed_map = {
        "config.py": {"contracts"},
        "reports.py": {"contracts"},
        "cli.py": {"contracts", "api"},
    }
    for fname, allowed in allowed_map.items():
        tree = ast.parse((SRC_PKG / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("hallucination_lab"):
                        parts = alias.name.split(".")
                        assert len(parts) >= 2 and parts[1] in allowed, f"{fname} illegal import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "hallucination_lab":
                    for alias in node.names:
                        assert alias.name in allowed, f"{fname} illegal from-import {alias.name}"
                elif node.module.startswith("hallucination_lab."):
                    sub = node.module.split(".")[1]
                    assert sub in allowed, f"{fname} illegal from-import {node.module}"

    code = (
        "import sys\n"
        "import hallucination_lab.contracts\n"
        "import hallucination_lab.config\n"
        "import hallucination_lab.reports\n"
        "import hallucination_lab.cli\n"
        "for mod in ('jax', 'jaxlib', 'numpy', 'alphafold3'):\n"
        "    assert mod not in sys.modules, f'Forbidden eager import: {mod}'\n"
        "print('OWNER_C_CLEAN_IMPORT_OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "OWNER_C_CLEAN_IMPORT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. CLI Error Priority & Shared Config Pipeline
# ---------------------------------------------------------------------------

def test_a4_cli_broken_set_literal_never_preempts_usage_read_version_or_base(tmp_path: Path) -> None:
    """Broken --set TOML literals must defer to Phase 3c (config.overrides) per M1 §5."""
    missing_cfg = tmp_path / "does_not_exist.toml"
    out_dir = tmp_path / "unused_out"

    # 1. Missing config + broken --set literal -> READ (3), NEVER CONFIG (2)
    for argv in (
        ["run", "--config", str(missing_cfg), "--output", str(out_dir), "--set", "run.root_seed=["],
        ["score", "--config", str(missing_cfg), "--set", "run.root_seed=["],
        ["check", "--operation", "run", "--config", str(missing_cfg), "--set", "run.root_seed=["],
        ["check", "--operation", "score", "--config", str(missing_cfg), "--set", "run.root_seed=["],
    ):
        rec = _parse_cli_error(argv, expected_rc=3, expected_code="READ")
        assert rec["error"]["field"] in ("inputs.config_path", "config_path")

    # 2. Stage 1 USAGE still beats Stage 2 READ even when --set carries a broken literal
    for usage_argv in (
        ["run", "--config", str(missing_cfg), "--output", str(out_dir), "--set", "run.root_seed=[", "--set", "run.root_seed=2"],
        ["run", "--config", str(missing_cfg), "--output", str(out_dir), "--set", "run=null", "--set", "run.root_seed=["],
        ["run", "--config", str(missing_cfg), "--output", str(out_dir), "--set", "run.root_seed=[", "--set", "run=null"],
        ["run", "--config", str(missing_cfg), "--output", str(out_dir), "--set", "run . root_seed=["],
        ["run", "--config", str(missing_cfg), "--output", str(out_dir), "--set", "no_equals_sign"],
        ["check", "--operation", "status", "--run-dir", str(missing_cfg), "--set", "run.root_seed=["],
    ):
        _parse_cli_error(usage_argv, expected_rc=2, expected_code="USAGE")

    # 3. Bad TOML syntax in base config beats broken --set literal (config.syntax > config.overrides)
    bad_toml = tmp_path / "bad_syntax.toml"
    bad_toml.write_text("version = 1\n[unclosed\n", encoding="utf-8")
    rec_syn = _parse_cli_error(
        ["run", "--config", str(bad_toml), "--output", str(out_dir), "--set", "run.root_seed=["],
        expected_rc=2,
        expected_code="CONFIG",
    )
    assert rec_syn["error"]["phase"] == "config.syntax"

    # 4. Unsupported config version beats broken --set literal (config.version > config.overrides)
    bad_ver = tmp_path / "bad_version.toml"
    bad_ver.write_text("version = 999\nunknown_key = 1\n", encoding="utf-8")
    rec_ver = _parse_cli_error(
        ["run", "--config", str(bad_ver), "--output", str(out_dir), "--set", "run.root_seed=["],
        expected_rc=2,
        expected_code="CONFIG",
    )
    assert rec_ver["error"]["phase"] == "config.version"
    assert rec_ver["error"]["field"] == "version"

    # 5. Raw base field error beats broken --set literal (config.base > config.overrides)
    bad_base_cfg = make_compact_single_state_config(total_steps=2)
    bad_base_cfg["unknown_base_field"] = 42
    bad_base_toml = write_toml_config(tmp_path / "bad_base.toml", bad_base_cfg)
    rec_base = _parse_cli_error(
        ["run", "--config", str(bad_base_toml), "--output", str(out_dir), "--set", "run.root_seed=["],
        expected_rc=2,
        expected_code="CONFIG",
    )
    assert rec_base["error"]["phase"] == "config.base"
    assert rec_base["error"]["field"] == "config"
    assert "unknown_base_field" not in json.dumps(rec_base["error"])

    # 6. Valid base config + broken --set literal -> CONFIG in config.overrides, value redacted
    valid_toml = write_toml_config(tmp_path / "valid.toml", make_compact_single_state_config(total_steps=2))
    secret_lit = "SUPER_SECRET_LITERAL_9981"
    rc, out, err = _run_cli(
        ["check", "--operation", "run", "--config", str(valid_toml), "--set", f"run.root_seed=[{secret_lit}"]
    )
    assert rc == 2 and out == ""
    assert secret_lit not in err
    rec_ov = json.loads(err)
    assert rec_ov["error"]["code"] == "CONFIG"
    assert rec_ov["error"]["phase"] == "config.overrides"
    assert rec_ov["error"]["field"] == "run.root_seed"


def test_a4_same_stage_mixed_override_errors_and_python_cli_parity(tmp_path: Path) -> None:
    """Same-stage Phase 3c mixed errors sort lexicographically; valid CLI --set matches Python API."""
    base_cfg = make_compact_single_state_config(total_steps=2)
    valid_toml = write_toml_config(tmp_path / "valid.toml", base_cfg)

    # Same-stage mixed errors: broken literal vs unknown field vs wrong type vs immutable field
    # Under safe-diagnostic redaction, unknown field segments never echo into Diagnostic.field/message
    # while internal raw-path sorting preserves exact first-error precedence (verified via message/field distinction
    # and known-sibling ordering pairs).
    for set_args, expected_field, expected_msg_substr, forbidden_raw in [
        (["--set", "z_field=[", "--set", "a_unknown=1"], "overrides", "Unknown configuration field", ("a_unknown", "z_field")),
        (["--set", "a_broken=[", "--set", "z_unknown=1"], "overrides", "Invalid TOML literal", ("a_broken", "z_unknown")),
        (["--set", "run.z_broken=[", "--set", "run.root_seed=not_an_int"], "run.root_seed", "", ("z_broken",)),
        (["--set", "run.a_broken=[", "--set", "run.root_seed=not_an_int"], "run", "Invalid TOML literal", ("a_broken",)),
        (["--set", "run.vjp_mode=[", "--set", "run.root_seed=not_an_int"], "run.root_seed", "", ()),
        (["--set", "run.eval_seed=[", "--set", "run.root_seed=not_an_int"], "run.eval_seed", "Invalid TOML literal", ()),
        (["--set", "z_broken=[", "--set", "version=2"], "version", "", ("z_broken",)),
        (["--set", "model=null", "--set", "z_broken=["], "model", "", ("z_broken",)),
    ]:
        rec = _parse_cli_error(
            ["check", "--operation", "run", "--config", str(valid_toml), *set_args],
            expected_rc=2,
            expected_code="CONFIG",
        )
        assert rec["error"]["phase"] == "config.overrides"
        assert rec["error"]["field"] == expected_field, f"set_args={set_args} got {rec['error']}"
        if expected_msg_substr:
            assert expected_msg_substr in rec["error"]["message"], f"set_args={set_args} got {rec['error']}"
        serialized_err = json.dumps(rec["error"])
        for raw_tok in forbidden_raw:
            assert raw_tok not in serialized_err, f"Unknown token {raw_tok!r} leaked in {serialized_err}"

    # Direct parse_override_assignment default (defer_value_parse=False) retains backward-compat behavior
    secret = "DIRECT_SECRET_7741"
    with pytest.raises(HallucinationLabError) as exc_direct:
        parse_override_assignment(f"run.root_seed=[{secret}")
    assert exc_direct.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_direct.value.diagnostic.phase == "config.overrides"
    assert exc_direct.value.__cause__ is not None
    assert secret not in json.dumps(diagnostic_to_dict(exc_direct.value.diagnostic))

    # Valid deferred override including inline TOML table on mutable sub-key of immutable parent `model`
    # and array-of-tables override for `schedule.phases` matches Python resolve_config identically!
    k1, v1 = parse_override_assignment("run.root_seed=123", defer_value_parse=True)
    k2, v2 = parse_override_assignment("model={num_msa=64}", defer_value_parse=True)
    k3, v3 = parse_override_assignment(
        'schedule.phases=[{phase_id="p_ov", steps=3, mode="logits", alpha=2.0, temperature=1.0, soft_weight=0.0, hard_weight=0.0}]',
        defer_value_parse=True,
    )
    assert isinstance(v1, DeferredOverrideLiteral) and isinstance(v2, DeferredOverrideLiteral)
    deferred_map = {
        "run": {"root_seed": v1},
        "model": v2,
        "schedule": {"phases": v3},
    }
    python_map = {
        "run": {"root_seed": 123},
        "model": {"num_msa": 64},
        "schedule": {
            "phases": [
                {
                    "phase_id": "p_ov",
                    "steps": 3,
                    "mode": "logits",
                    "alpha": 2.0,
                    "temperature": 1.0,
                    "soft_weight": 0.0,
                    "hard_weight": 0.0,
                }
            ]
        },
    }
    res_def = resolve_config(config_path=valid_toml, overrides=deferred_map, operation="run")
    res_py = resolve_config(config_path=valid_toml, overrides=python_map, operation="run")
    assert not _contains_deferred(res_def.effective)
    assert not _contains_deferred(res_def.raw)
    assert res_def.config_digest == res_py.config_digest
    assert dict(res_def.sources) == dict(res_py.sources)
    assert res_def.effective["run"]["root_seed"] == 123
    assert res_def.effective["model"]["num_msa"] == 64
    assert res_def.sources["model.num_msa"] == "override"
    assert res_def.sources["schedule.phases[0].phase_id"] == "override"

    # CLI check(run) with valid --set produces exact same config_digest as Python check(run)
    exts = ExtensionBindings(opt_loss=ExtensionRef("tests.m4_fixtures.extensions:make_pure_hard_loss"))
    adapter = LoadedParamsShapedCpuAdapter()
    py_chk = check(
        Request(
            operation="check",
            inputs={"target_operation": "run", "config_path": str(valid_toml)},
            overrides={"run": {"root_seed": 123}, "model": {"num_msa": 64}},
        ),
        extensions=exts,
        adapter=adapter,
    )
    rc, out, err = _run_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(valid_toml),
            "--set",
            "run.root_seed=123",
            "--set",
            "model={num_msa=64}",
        ],
        adapter=adapter,
        extensions=exts,
    )
    assert rc == 0 and err == "", f"rc={rc}, err={err}"
    cli_chk = json.loads(out)
    assert cli_chk["payload"]["resolved_config"]["config_digest"] == py_chk.payload["resolved_config"]["config_digest"]


# ---------------------------------------------------------------------------
# 3. CONFIG_SCHEMA & config.py Validation for aa_bias / allowed_aa_mask
# ---------------------------------------------------------------------------

def test_n2_config_schema_bias_and_mask_validation_and_fp64_fidelity() -> None:
    """Verify single parameter table and strict config validation for aa_bias & allowed_aa_mask."""
    schema_by_path = dict(CONFIG_SCHEMA)
    for prefix in (
        "schedule.phases[]",
        "schedule.constant",
        "schedule.colabdesign_3stage",
        "schedule.bindcraft2_3stage",
        "schedule.switchcraft_4stage",
    ):
        b_spec = schema_by_path[f"{prefix}.aa_bias"]
        m_spec = schema_by_path[f"{prefix}.allowed_aa_mask"]
        assert b_spec.type_name == "list|table" and b_spec.nullable is True and b_spec.default is None
        assert m_spec.type_name == "table" and m_spec.nullable is True and m_spec.default is None

    # High-precision float64 value that differs visibly if truncated to float32
    hi_prec = 0.12345678901234568
    assert hi_prec != float(np.float32(hi_prec))

    # Valid global (20,) aa_bias + per-var allowed_aa_mask on phased schedule (preserving special legal VarIds)
    cfg_phased = make_compact_single_state_config(total_steps=2, precision_preset="fp64_unit")
    global_bias = [hi_prec + 0.001 * i for i in range(20)]
    mask_row_no_cys = [i != 4 for i in range(20)]
    cfg_phased["schedule"]["phases"][0]["aa_bias"] = global_bias
    cfg_phased["schedule"]["phases"][0]["allowed_aa_mask"] = {
        "var_a": [mask_row_no_cys for _ in range(4)],
        "a/b": [mask_row_no_cys for _ in range(2)],
        "kind": [mask_row_no_cys],
        "file": [mask_row_no_cys],
        "链_α": [mask_row_no_cys],
    }
    res_phased = resolve_config(config=cfg_phased, operation="run")
    got_bias = res_phased.effective["schedule"]["phases"][0]["aa_bias"]
    assert len(got_bias) == 20 and got_bias[0] == hi_prec
    got_mask = res_phased.effective["schedule"]["phases"][0]["allowed_aa_mask"]
    assert set(got_mask.keys()) == {"var_a", "a/b", "kind", "file", "链_α"}
    assert got_mask["var_a"][0][4] is False and got_mask["var_a"][0][0] is True

    # Valid per-variable aa_bias Mapping + empty {} mapping on constant and preset schedules
    for sched_block in (
        {
            "kind": "constant",
            "total_steps": 2,
            "aa_bias": {"var_a": [[hi_prec] * 20 for _ in range(4)], "a/b": [[0.0] * 20]},
            "allowed_aa_mask": {},
        },
        {
            "kind": "colabdesign_3stage",
            "soft_iters": 1,
            "temp_iters": 1,
            "hard_iters": 1,
            "aa_bias": {},
            "allowed_aa_mask": {"var_a": [mask_row_no_cys for _ in range(4)]},
        },
    ):
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["schedule"] = sched_block
        res = resolve_config(config=cfg, operation="run")
        if sched_block["kind"] == "constant":
            assert res.effective["schedule"]["aa_bias"]["var_a"][0][0] == hi_prec
            assert dict(res.effective["schedule"]["allowed_aa_mask"]) == {}
        else:
            assert dict(res.effective["schedule"]["aa_bias"]) == {}

    # Invalid aa_bias and allowed_aa_mask must be cleanly rejected with ErrorCode.CONFIG
    bad_cases: list[tuple[str, Any]] = [
        ("aa_bias", "not_a_bias"),
        ("aa_bias", 123),
        ("aa_bias", [0.0] * 19),
        ("aa_bias", [True] * 20),
        ("aa_bias", [float("nan")] + [0.0] * 19),
        ("aa_bias", [float("inf")] + [0.0] * 19),
        ("aa_bias", {"var_a": [0.0] * 20}),        # 1D instead of 2D (L_v, 20)
        ("aa_bias", {"var_a": [[0.0] * 19]}),      # wrong width 19
        ("aa_bias", {"var_a": []}),                # empty rows
        ("aa_bias", {"var_a": [[False] * 20]}),    # bool instead of number
        ("aa_bias", {"": [[0.0] * 20]}),           # empty var_id
        ("allowed_aa_mask", [[True] * 20]),        # list instead of Mapping
        ("allowed_aa_mask", "not_a_mask"),
        ("allowed_aa_mask", {"var_a": [[1] * 20]}),      # int instead of strict bool
        ("allowed_aa_mask", {"var_a": [[False] * 20]}),  # zero allowed AAs in row
        ("allowed_aa_mask", {"var_a": [[True] * 19]}),   # wrong width 19
        ("allowed_aa_mask", {"var_a": []}),              # empty rows
        ("allowed_aa_mask", {"": [[True] * 20]}),        # empty var_id
    ]
    for field_name, bad_val in bad_cases:
        cfg = make_compact_single_state_config(total_steps=2)
        cfg["schedule"] = {"kind": "constant", "total_steps": 2, field_name: bad_val}
        with pytest.raises(HallucinationLabError) as exc_bad:
            resolve_config(config=cfg, operation="run")
        assert exc_bad.value.diagnostic.code == ErrorCode.CONFIG, (
            f"Expected CONFIG for {field_name}={bad_val!r}, got {exc_bad.value.diagnostic}"
        )


# ---------------------------------------------------------------------------
# 4. CLI Safe Default Diagnostic & Receipt Summary + Help/Version
# ---------------------------------------------------------------------------

def test_a7_cli_safe_summary_no_secret_echo_and_help_version(tmp_path: Path) -> None:
    """CLI error receipts never echo untrusted argv/paths/secrets; valid help/version work cleanly."""
    # 1. Unknown first argument containing full path / secret token
    secret_first = "/home/private_user/SECRET_FIRST_ARG_8812"
    rc, out, err = _run_cli([secret_first])
    assert rc == 2 and out == ""
    assert secret_first not in err
    rec = json.loads(err)
    assert rec["operation"] == "cli"
    assert rec["error"]["code"] == "USAGE"
    assert rec["error"]["field"] == "operation"

    # 2. Unknown option with sensitive value and unknown positional arg
    secret_opt = "/private/keys/SECRET_OPT_VAL_4421"
    secret_pos = "/private/paths/SECRET_POS_ARG_3319"
    for argv, expected_op in [
        (["status", "--run-dir", str(tmp_path / "x"), f"--bogus-flag={secret_opt}"], "status"),
        (["status", "--run-dir", str(tmp_path / "x"), secret_pos], "status"),
        ([f"--unknown-root={secret_opt}"], "cli"),
        (["run", "--config", str(tmp_path / "a.toml"), "--output", str(tmp_path / "o"), "--set", f"{secret_pos}=1", "--set", f"{secret_pos}=2"], "run"),
        (["score", "--config", str(tmp_path / "a.toml"), "--var-seq", f"{secret_pos}=AAAA", "--var-seq", f"{secret_pos}=CCCC"], "score"),
    ]:
        rc, out, err = _run_cli(argv)
        assert rc == 2 and out == "", f"argv={argv}"
        assert secret_opt not in err and secret_pos not in err, f"Secret leaked in stderr: {err}"
        rec = json.loads(err)
        assert rec["operation"] == expected_op
        assert rec["error"]["code"] == "USAGE"
        assert rec["payload"] is None

    # 3. Useful safe field & flag info preserved for known CLI options
    rec_missing_val = _parse_cli_error(["run", "--config"], expected_rc=2, expected_code="USAGE")
    assert rec_missing_val["operation"] == "run"
    assert rec_missing_val["error"]["field"] == "inputs.config_path"
    assert "--config" in rec_missing_val["error"]["message"]

    rec_missing_req = _parse_cli_error(["export"], expected_rc=2, expected_code="USAGE")
    assert rec_missing_req["operation"] == "export"
    assert "--run-dir" in rec_missing_req["error"]["message"]
    assert "--output" in rec_missing_req["error"]["message"]

    # 4. Valid standalone help and version return exit 0 with empty stdout
    for help_argv, expected_substr in [
        (["-h"], "hallucination-lab"),
        (["--help"], "hallucination-lab"),
        (["run", "--help"], "--config"),
        (["export", "-h"], "--format"),
        (["--version"], "hallucination-lab "),
        (["-V"], "hallucination-lab "),
    ]:
        rc, out, err = _run_cli(help_argv)
        assert rc == 0, f"Valid {help_argv} failed with rc={rc}, err={err!r}"
        assert out == "", f"Expected empty stdout for {help_argv}, got {out!r}"
        assert expected_substr in err

    # 5. Invalid mixed help/version invocations MUST NOT fake-succeed and MUST NOT leak secrets
    secret_mix = "/secret/token/NO_FAKE_SUCCESS_5512"
    for bad_meta_argv in [
        ["--help", f"--bogus={secret_mix}"],
        [f"--help={secret_mix}"],
        ["status", f"--bogus={secret_mix}", "--help"],
        [secret_mix, "--help"],
        ["--version", f"--bogus={secret_mix}"],
        [f"--version={secret_mix}"],
        ["run", "--version"],
    ]:
        rc, out, err = _run_cli(bad_meta_argv)
        assert rc == 2 and out == "", f"Invalid meta argv fake-succeeded or polluted stdout: {bad_meta_argv} -> rc={rc}"
        assert secret_mix not in err, f"Secret leaked in stderr for {bad_meta_argv}: {err}"
        rec = json.loads(err)
        assert rec["error"]["code"] == "USAGE"
        assert rec["payload"] is None


# ---------------------------------------------------------------------------
# 5. Shared Multi-Commit Run Fixture for Completeness & Destination-Isolation Tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def completed_run_with_distinct_history(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create one real CPU completed run with >=3 distinct Distograms AND a confirmed snapshot."""
    base_dir = tmp_path_factory.mktemp("owner_c_a5_a1_run")
    run_dir = base_dir / "source_run"
    cfg = make_compact_single_state_config(total_steps=5, learning_rate=6.0, root_seed=11)
    exts = ExtensionBindings(opt_loss=ExtensionRef("tests.m4_fixtures.extensions:make_pure_hard_loss"))
    adapter = LoadedParamsShapedCpuAdapter()

    cp_triggered = {"done": False}

    def _on_started(_run_id: str, rdir: Path) -> None:
        if not cp_triggered["done"]:
            cp_triggered["done"] = True
            checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))

    rec = run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
        extensions=exts,
        adapter=adapter,
        on_run_started=_on_started,
    )
    assert rec.run_status == RunStatus.COMPLETED
    return run_dir


@pytest.fixture(scope="module")
def stopped_and_resumed_shared_distogram_runs(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path]:
    """Create self-contained CPU stopped (4 commits, 1 snapshot) and resumed (5 commits) runs sharing 1 Distogram."""
    base_dir = tmp_path_factory.mktemp("owner_c_a5_stopped_resumed")
    stopped_dir = base_dir / "stopped_run"
    resumed_dir = base_dir / "resumed_run"
    cfg = make_compact_single_state_config(total_steps=4, learning_rate=1e-4, root_seed=19)
    exts = ExtensionBindings(opt_loss=ExtensionRef("tests.m4_fixtures.extensions:make_pure_hard_loss"))
    adapter = LoadedParamsShapedCpuAdapter()

    hook_state: dict[str, Any] = {"run_dir": None, "cp_done": False, "stop_done": False}

    def _on_started(_run_id: str, rdir: Path) -> None:
        hook_state["run_dir"] = rdir

    orig_forward = adapter.forward

    def _hooked_forward(*args: Any, **kwargs: Any) -> Any:
        out = orig_forward(*args, **kwargs)
        rdir = hook_state["run_dir"]
        if rdir is not None:
            traced_calls = adapter._inner.traced_call_count
            if traced_calls == 2 and not hook_state["cp_done"]:
                hook_state["cp_done"] = True
                checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(rdir)}))
            elif traced_calls == 3 and not hook_state["stop_done"]:
                hook_state["stop_done"] = True
                stop(Request(operation="stop", inputs={"run_dir": str(rdir)}))
        return out

    adapter.forward = _hooked_forward  # type: ignore[method-assign]
    rec_stopped = run(
        Request(operation="run", inputs={"output_dir": str(stopped_dir)}, config=cfg),
        extensions=exts,
        adapter=adapter,
        on_run_started=_on_started,
    )
    assert rec_stopped.request_status == RequestStatus.DONE
    assert rec_stopped.run_status == RunStatus.STOPPED

    cur_s = json.loads((stopped_dir / "current.json").read_text(encoding="utf-8"))
    man_s = json.loads((stopped_dir / cur_s["manifest_relpath"]).read_text(encoding="utf-8"))
    assert man_s["num_commits"] == 4
    assert man_s["num_opt_steps"] == 3
    assert man_s["stopped_early"] is True
    assert man_s["stop_reason"] == "stop_requested"
    assert len(man_s["artifacts"]["snapshots"]) == 1
    snap_entry = man_s["artifacts"]["snapshots"][0]
    assert snap_entry["snapshot_id"] == "snap_000002"
    assert snap_entry["commit_seq"] == 2
    assert snap_entry["step_index"] == 2

    rec_resumed = resume(
        Request(
            operation="resume",
            inputs={
                "snapshot_ref": str(stopped_dir / snap_entry["manifest_relpath"]),
                "output_dir": str(resumed_dir),
            },
        ),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_resumed.request_status == RequestStatus.DONE
    assert rec_resumed.run_status == RunStatus.COMPLETED

    cur_r = json.loads((resumed_dir / "current.json").read_text(encoding="utf-8"))
    man_r = json.loads((resumed_dir / cur_r["manifest_relpath"]).read_text(encoding="utf-8"))
    assert man_r["num_commits"] == 5
    assert man_r["num_opt_steps"] == 4
    assert man_r["stopped_early"] is False
    assert man_r["parent_ref"]["parent_snapshot_id"] == "snap_000002"
    assert man_r["artifacts"]["snapshots"] == []

    for man in (man_s, man_r):
        npz_keys = [k for k in man["artifacts"]["distograms"] if k.endswith(".npz")]
        meta_keys = [k for k in man["artifacts"]["distograms"] if k.endswith(".meta.json")]
        assert len(npz_keys) == 1 and len(meta_keys) == 1
    return stopped_dir, resumed_dir


# ---------------------------------------------------------------------------
# 6. Unified Indexed Artifact Completeness & Resolvable History Refs
# ---------------------------------------------------------------------------

def test_a5_export_rejects_missing_indexed_static_nonrole_distogram_snapshot_and_tampered_index(
    completed_run_with_distinct_history: Path,
    tmp_path: Path,
) -> None:
    """status and export must uniformly reject any missing/corrupt confirmed indexed artifact."""
    cur = json.loads((completed_run_with_distinct_history / "current.json").read_text(encoding="utf-8"))
    man = json.loads((completed_run_with_distinct_history / cur["manifest_relpath"]).read_text(encoding="utf-8"))

    # Confirm the fixture has snapshots and verify static_files includes problem_spec.json & schedule_spec.json
    assert "config/problem_spec.json" in man["artifacts"]["static_files"]
    assert "config/schedule_spec.json" in man["artifacts"]["static_files"]
    assert len(man["artifacts"]["snapshots"]) >= 1

    # Identify a non-role history Distogram (or construct one cleanly if all commits happened to share)
    role_rels = set()
    for rk in ("final_result", "best_result"):
        for dinfo in man[rk]["candidate_eval"]["distogram_refs"].values():
            role_rels.add(dinfo["relpath"])
    commit_disto_rels = [
        dinfo["relpath"]
        for c in man["artifacts"]["commits"]
        for dinfo in c.get("distogram_refs", {}).values()
    ]
    non_role_npz = next((r for r in commit_disto_rels if r not in role_rels), None)
    meta_sidecar = next((r for r in man["artifacts"]["distograms"] if r.endswith(".meta.json")), None)
    snap_rel = man["artifacts"]["snapshots"][0]["manifest_relpath"]
    assert meta_sidecar is not None

    # Helper to test that BOTH status and export (and check(export)) reject with INTEGRITY without touching output/source
    def _assert_both_reject_integrity(mutated_dir: Path, label: str) -> None:
        src_before = snapshot_tree_hashes(mutated_dir)
        out_exp = tmp_path / f"exp_fail_{label}"
        with pytest.raises(HallucinationLabError) as exc_st:
            status(Request(operation="status", inputs={"run_dir": str(mutated_dir)}))
        assert exc_st.value.diagnostic.code == ErrorCode.INTEGRITY, f"{label}: status gave {exc_st.value.diagnostic}"

        with pytest.raises(HallucinationLabError) as exc_chk:
            check(Request(operation="check", inputs={"target_operation": "export", "run_dir": str(mutated_dir)}))
        assert exc_chk.value.diagnostic.code == ErrorCode.INTEGRITY, f"{label}: check(export) gave {exc_chk.value.diagnostic}"

        with pytest.raises(HallucinationLabError) as exc_exp:
            export(Request(operation="export", inputs={"run_dir": str(mutated_dir), "output_dir": str(out_exp)}))
        assert exc_exp.value.diagnostic.code == ErrorCode.INTEGRITY, f"{label}: export gave {exc_exp.value.diagnostic}"
        assert not out_exp.exists()
        assert snapshot_tree_hashes(mutated_dir) == src_before

    # Case 1: Missing config/problem_spec.json
    d1 = tmp_path / "run_no_problem_spec"
    shutil.copytree(completed_run_with_distinct_history, d1)
    (d1 / "config" / "problem_spec.json").unlink()
    _assert_both_reject_integrity(d1, "missing_problem_spec")

    # Case 2: Missing config/schedule_spec.json
    d2 = tmp_path / "run_no_schedule_spec"
    shutil.copytree(completed_run_with_distinct_history, d2)
    (d2 / "config" / "schedule_spec.json").unlink()
    _assert_both_reject_integrity(d2, "missing_schedule_spec")

    # Case 3: Missing indexed .meta.json sidecar in artifacts.distograms
    d3 = tmp_path / "run_no_meta_sidecar"
    shutil.copytree(completed_run_with_distinct_history, d3)
    (d3 / meta_sidecar).unlink()
    _assert_both_reject_integrity(d3, "missing_disto_meta")

    # Case 4: Missing indexed snapshot manifest in artifacts.snapshots
    d4 = tmp_path / "run_no_snapshot_manifest"
    shutil.copytree(completed_run_with_distinct_history, d4)
    (d4 / snap_rel).unlink()
    _assert_both_reject_integrity(d4, "missing_snapshot_manifest")

    # Case 5: Missing REAL non-role history Distogram .npz (strictly distinct from final/best!)
    assert non_role_npz is not None, "Fixture must produce at least one non-role history Distogram"
    d5 = tmp_path / "run_no_nonrole_disto"
    shutil.copytree(completed_run_with_distinct_history, d5)
    (d5 / non_role_npz).unlink()
    _assert_both_reject_integrity(d5, "missing_nonrole_disto")

    # Case 6: Indexed problem_blob in artifacts.static_files missing OR filename-vs-SHA mismatch
    d6 = tmp_path / "run_bad_problem_blob"
    shutil.copytree(completed_run_with_distinct_history, d6)
    blob_bytes = b"dummy-init-vars-blob"
    blob_sha = hashlib.sha256(blob_bytes).hexdigest()
    blob_rel = f"artifacts/problem_blobs/{blob_sha}.bin"
    _resign_manifest(d6, lambda m: m["artifacts"]["static_files"].__setitem__(blob_rel, blob_sha))
    _assert_both_reject_integrity(d6, "missing_problem_blob")

    # Case 7: Tampered manifest commit index distogram_refs disagrees with on-disk commit JSON
    d7 = tmp_path / "run_tampered_commit_idx_dref"
    shutil.copytree(completed_run_with_distinct_history, d7)

    def _tamper_commit_idx(m: dict[str, Any]) -> None:
        c0_drefs = m["artifacts"]["commits"][0]["distogram_refs"]
        first_sid = next(iter(c0_drefs))
        c0_drefs[first_sid]["topology_digest"] = "0" * 64

    _resign_manifest(d7, _tamper_commit_idx)
    out7 = tmp_path / "exp_fail_tampered_commit_idx"
    with pytest.raises(HallucinationLabError) as exc_7:
        export(Request(operation="export", inputs={"run_dir": str(d7), "output_dir": str(out7)}))
    assert exc_7.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not out7.exists()

    # Case 8: M1 §5 precedence: legitimate non-exportable FAILED run with missing problem_spec.json raises CONTRACT, not INTEGRITY
    d8 = tmp_path / "run_failed_missing_static"
    shutil.copytree(completed_run_with_distinct_history, d8)
    (d8 / "config" / "problem_spec.json").unlink()
    m_failed = copy.deepcopy(man)
    m_failed["run_status"] = RunStatus.FAILED.value
    m_failed["is_terminal"] = True
    m_failed["stopped_early"] = False
    m_failed["exportable"] = False
    m_failed["final_result"] = None
    m_failed["best_result"] = None
    with pytest.raises(HallucinationLabError) as exc_8:
        verify_exportable_run(run_dir=d8, manifest=m_failed, export_format="json")
    assert exc_8.value.diagnostic.code == ErrorCode.CONTRACT
    assert exc_8.value.diagnostic.field == "run_status"


def test_a5_export_resolves_all_history_distogram_refs_and_json_markdown_authenticity(
    completed_run_with_distinct_history: Path,
    tmp_path: Path,
) -> None:
    """Every commit's distogram_refs in history.json & summary.json resolves inside export_dir with exact SHA."""
    src_before = snapshot_tree_hashes(completed_run_with_distinct_history)
    exp_json = tmp_path / "exp_json"
    exp_md = tmp_path / "exp_md"

    rec_json = export(
        Request(
            operation="export",
            inputs={
                "run_dir": str(completed_run_with_distinct_history),
                "output_dir": str(exp_json),
                "format": "json",
            },
        )
    )
    rec_md = export(
        Request(
            operation="export",
            inputs={
                "run_dir": str(completed_run_with_distinct_history),
                "output_dir": str(exp_md),
                "format": "markdown",
            },
        )
    )
    assert rec_json.request_status == RequestStatus.DONE
    assert rec_md.request_status == RequestStatus.DONE
    assert snapshot_tree_hashes(completed_run_with_distinct_history) == src_before

    for exp_dir, rec, is_md in ((exp_json, rec_json, False), (exp_md, rec_md, True)):
        summary_doc = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
        history_doc = json.loads((exp_dir / "history.json").read_text(encoding="utf-8"))
        manifest_doc = json.loads((exp_dir / "export_manifest.json").read_text(encoding="utf-8"))

        assert summary_doc["reference_base"] == "export_dir"
        assert history_doc["reference_base"] == "export_dir"
        assert manifest_doc["reference_base"] == "export_dir"

        commits = history_doc["commits"]
        assert len(commits) == summary_doc["num_commits"] == 6

        unique_exported_distos: set[str] = set()
        for c in commits:
            drefs = c["distogram_refs"]
            assert isinstance(drefs, dict) and drefs
            for sid, info in drefs.items():
                rel = info["relpath"]
                src_rel = info["source_relpath"]
                sha = info["sha256"]
                assert rel.startswith("distograms/") and rel.endswith(".npz")
                assert src_rel.startswith("artifacts/distograms/")
                target = exp_dir / rel
                assert target.is_file(), f"Dangling history ref in commit {c['commit_seq']} state {sid}: {rel}"
                actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
                assert actual_sha == sha
                assert manifest_doc["file_hashes"][rel] == sha
                assert rec.payload["files"][rel] == sha
                unique_exported_distos.add(rel)

        # Deduplication & non-role coverage invariant: >=2 distinct distograms exported AND < num_commits (deduped!)
        assert 2 <= len(unique_exported_distos) < len(commits), (
            f"Expected content-deduplicated multi-distogram export, got {len(unique_exported_distos)} / {len(commits)}"
        )
        actual_disto_files = {f"distograms/{p.name}" for p in (exp_dir / "distograms").iterdir() if p.is_file()}
        assert actual_disto_files == unique_exported_distos

        # summary.json final & best distogram_refs match history.json byte-for-byte
        f_seq = summary_doc["final"]["commit_seq"]
        b_seq = summary_doc["best"]["commit_seq"]
        assert summary_doc["final"]["candidate_eval"]["distogram_refs"] == commits[f_seq]["distogram_refs"]
        assert summary_doc["best"]["candidate_eval"]["distogram_refs"] == commits[b_seq]["distogram_refs"]

        if is_md:
            md_text = (exp_dir / "report.md").read_text(encoding="utf-8")
            assert summary_doc["final"]["result_id"] in md_text
            assert summary_doc["best"]["result_id"] in md_text
            assert "artifacts/distograms/" not in md_text
            for rel in unique_exported_distos:
                assert rel in md_text
        else:
            assert not (exp_dir / "report.md").exists()

    # JSON vs Markdown export must have identical non-clock payload & history hashes
    assert rec_json.payload["files"]["history.json"] == rec_md.payload["files"]["history.json"]
    assert rec_json.payload["files"]["resolved_config.json"] == rec_md.payload["files"]["resolved_config.json"]


def test_a5_stopped_and_resumed_runs_shared_distogram_export_zero_dangling_refs(
    stopped_and_resumed_shared_distogram_runs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Self-contained read-only export of stopped (4 commits) & resumed (5 commits) runs sharing 1 Distogram."""
    stopped_src, resumed_src = stopped_and_resumed_shared_distogram_runs

    for src_dir, expected_commits, expected_status, expect_stopped_early in (
        (stopped_src, 4, RunStatus.STOPPED, True),
        (resumed_src, 5, RunStatus.COMPLETED, False),
    ):
        src_before = snapshot_tree_hashes(src_dir)
        cur = json.loads((src_dir / "current.json").read_text(encoding="utf-8"))
        man = json.loads((src_dir / cur["manifest_relpath"]).read_text(encoding="utf-8"))
        expected_src_npz = next(k for k in man["artifacts"]["distograms"] if k.endswith(".npz"))
        expected_npz_sha = man["artifacts"]["distograms"][expected_src_npz]
        expected_exp_rel = f"distograms/state_0_{expected_npz_sha[:16]}.npz"

        st_rec = status(Request(operation="status", inputs={"run_dir": str(src_dir)}))
        assert st_rec.request_status == RequestStatus.DONE
        assert st_rec.run_status == expected_status

        chk_rec = check(
            Request(
                operation="check",
                inputs={"target_operation": "export", "run_dir": str(src_dir)},
            )
        )
        assert chk_rec.request_status == RequestStatus.DONE

        rec_by_fmt: dict[str, Any] = {}
        for fmt in ("json", "markdown"):
            out_dir = tmp_path / f"reexport_{src_dir.name}_{fmt}"
            rec = export(
                Request(
                    operation="export",
                    inputs={"run_dir": str(src_dir), "output_dir": str(out_dir), "format": fmt},
                )
            )
            assert rec.request_status == RequestStatus.DONE
            assert rec.run_status == expected_status
            rec_by_fmt[fmt] = rec

            history_doc = json.loads((out_dir / "history.json").read_text(encoding="utf-8"))
            summary_doc = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            manifest_doc = json.loads((out_dir / "export_manifest.json").read_text(encoding="utf-8"))

            assert summary_doc["reference_base"] == "export_dir"
            assert history_doc["reference_base"] == "export_dir"
            assert manifest_doc["reference_base"] == "export_dir"
            assert len(history_doc["commits"]) == summary_doc["num_commits"] == expected_commits
            assert summary_doc["stopped_early"] is expect_stopped_early
            assert history_doc["stopped_early"] is expect_stopped_early
            assert manifest_doc["stopped_early"] is expect_stopped_early

            if expect_stopped_early:
                assert summary_doc["stop_reason"] == "stop_requested"
                assert summary_doc["parent_ref"] is None
            else:
                assert summary_doc["parent_ref"]["parent_snapshot_id"] == "snap_000002"
                assert history_doc["parent_ref"]["parent_snapshot_id"] == "snap_000002"

            for c in history_doc["commits"]:
                assert set(c["distogram_refs"].keys()) == {"state_0"}
                info = c["distogram_refs"]["state_0"]
                rel = info["relpath"]
                assert rel == expected_exp_rel
                assert info["source_relpath"] == expected_src_npz
                assert info["sha256"] == expected_npz_sha
                target = out_dir / rel
                assert target.is_file()
                assert hashlib.sha256(target.read_bytes()).hexdigest() == expected_npz_sha
                assert manifest_doc["file_hashes"][rel] == expected_npz_sha
                assert rec.payload["files"][rel] == expected_npz_sha

            # Content deduplication: all 4/5 commits sharing one Distogram produce exactly 1 .npz file
            assert len(list((out_dir / "distograms").iterdir())) == 1

            f_seq = summary_doc["final"]["commit_seq"]
            b_seq = summary_doc["best"]["commit_seq"]
            assert summary_doc["final"]["candidate_eval"]["distogram_refs"] == history_doc["commits"][f_seq]["distogram_refs"]
            assert summary_doc["best"]["candidate_eval"]["distogram_refs"] == history_doc["commits"][b_seq]["distogram_refs"]

            if fmt == "markdown":
                md_text = (out_dir / "report.md").read_text(encoding="utf-8")
                assert expected_exp_rel in md_text
                assert "artifacts/distograms/" not in md_text
                if expect_stopped_early:
                    assert "EARLY STOP NOTICE" in md_text
                else:
                    assert "EARLY STOP NOTICE" not in md_text
            else:
                assert not (out_dir / "report.md").exists()

        assert rec_by_fmt["json"].payload["files"]["history.json"] == rec_by_fmt["markdown"].payload["files"]["history.json"]
        assert rec_by_fmt["json"].payload["files"]["resolved_config.json"] == rec_by_fmt["markdown"].payload["files"]["resolved_config.json"]
        assert snapshot_tree_hashes(src_dir) == src_before


def test_a5_rejects_legacy_missing_or_mismatched_distogram_sidecar_index(
    stopped_and_resumed_shared_distogram_runs: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Legacy runs missing or mismatching paired .meta.json sidecar indexes must fail INTEGRITY."""
    stopped_src, resumed_src = stopped_and_resumed_shared_distogram_runs
    cur_s = json.loads((stopped_src / "current.json").read_text(encoding="utf-8"))
    man_s = json.loads((stopped_src / cur_s["manifest_relpath"]).read_text(encoding="utf-8"))
    meta_rel = next(k for k in man_s["artifacts"]["distograms"] if k.endswith(".meta.json"))
    meta_sha = man_s["artifacts"]["distograms"][meta_rel]
    wrong_sha = ("1" if meta_sha[0] != "1" else "2") + meta_sha[1:]

    def _assert_rejected(mutated_dir: Path, label: str, *, require_sidecar_cause: bool = False) -> None:
        src_before = snapshot_tree_hashes(mutated_dir)
        out_exp = tmp_path / f"exp_reject_{label}"

        with pytest.raises(HallucinationLabError) as exc_st:
            status(Request(operation="status", inputs={"run_dir": str(mutated_dir)}))
        assert exc_st.value.diagnostic.code == ErrorCode.INTEGRITY, f"{label}: status -> {exc_st.value.diagnostic}"

        with pytest.raises(HallucinationLabError) as exc_chk:
            check(Request(operation="check", inputs={"target_operation": "export", "run_dir": str(mutated_dir)}))
        assert exc_chk.value.diagnostic.code == ErrorCode.INTEGRITY, f"{label}: check -> {exc_chk.value.diagnostic}"

        with pytest.raises(HallucinationLabError) as exc_exp:
            export(
                Request(
                    operation="export",
                    inputs={"run_dir": str(mutated_dir), "output_dir": str(out_exp), "format": "markdown"},
                )
            )
        assert exc_exp.value.diagnostic.code == ErrorCode.INTEGRITY, f"{label}: export -> {exc_exp.value.diagnostic}"
        if require_sidecar_cause:
            cause = exc_exp.value.__cause__
            assert isinstance(cause, HallucinationLabError)
            assert cause.diagnostic.field.endswith(".meta")
            assert "missing or mismatched in artifact index" in cause.diagnostic.message
        assert not out_exp.exists()
        assert snapshot_tree_hashes(mutated_dir) == src_before

    # Case 1: Legacy snapshot file_hashes omits .meta.json (file still intact on disk & in manifest.artifacts.distograms)
    d_legacy_snap = tmp_path / "legacy_snap_missing_meta_index"
    shutil.copytree(stopped_src, d_legacy_snap)
    _resign_snapshot_and_manifest(d_legacy_snap, 0, lambda sdoc: sdoc["file_hashes"].pop(meta_rel))
    assert (d_legacy_snap / meta_rel).is_file()
    _assert_rejected(d_legacy_snap, "legacy_snap_missing_meta_index", require_sidecar_cause=True)

    # Case 2: Snapshot file_hashes records mismatched SHA-256 for .meta.json (re-signed snapshot + manifest)
    d_snap_mismatch = tmp_path / "legacy_snap_mismatched_meta_sha"
    shutil.copytree(stopped_src, d_snap_mismatch)
    _resign_snapshot_and_manifest(
        d_snap_mismatch,
        0,
        lambda sdoc: sdoc["file_hashes"].__setitem__(meta_rel, wrong_sha),
    )
    _assert_rejected(d_snap_mismatch, "legacy_snap_mismatched_meta_sha")

    # Case 3: Manifest artifacts.distograms omits .meta.json on resumed run without snapshots (file still on disk)
    d_man_missing = tmp_path / "legacy_manifest_missing_meta_index"
    shutil.copytree(resumed_src, d_man_missing)
    _resign_manifest(d_man_missing, lambda m: m["artifacts"]["distograms"].pop(meta_rel))
    assert (d_man_missing / meta_rel).is_file()
    _assert_rejected(d_man_missing, "legacy_manifest_missing_meta_index", require_sidecar_cause=True)

    # Case 4: Manifest artifacts.distograms records mismatched SHA-256 for .meta.json on resumed run
    d_man_mismatch = tmp_path / "legacy_manifest_mismatched_meta_sha"
    shutil.copytree(resumed_src, d_man_mismatch)
    _resign_manifest(d_man_mismatch, lambda m: m["artifacts"]["distograms"].__setitem__(meta_rel, wrong_sha))
    _assert_rejected(d_man_mismatch, "legacy_manifest_mismatched_meta_sha")

    # Case 5: Tampered .meta.json content re-signed into BOTH manifest and snapshot file_hashes still fails binding
    d_tampered_meta = tmp_path / "resigned_tampered_meta_sidecar"
    shutil.copytree(stopped_src, d_tampered_meta)
    meta_path = d_tampered_meta / meta_rel
    meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_doc["topology_digest"] = "0" * 64
    meta_raw = (json.dumps(meta_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
    meta_path.write_bytes(meta_raw)
    new_meta_sha = hashlib.sha256(meta_raw).hexdigest()
    _resign_snapshot_and_manifest(
        d_tampered_meta,
        0,
        lambda sdoc: sdoc["file_hashes"].__setitem__(meta_rel, new_meta_sha),
        manifest_mutator=lambda m: m["artifacts"]["distograms"].__setitem__(meta_rel, new_meta_sha),
    )
    _assert_rejected(d_tampered_meta, "resigned_tampered_meta_sidecar")


# ---------------------------------------------------------------------------
# 7. Destination Isolation (Source Dir / Subtree / .. / Symlink)
# ---------------------------------------------------------------------------

def test_a1_export_rejects_destination_inside_source_subtree_symlink_and_dotdot(
    completed_run_with_distinct_history: Path,
    tmp_path: Path,
) -> None:
    """Export must reject destinations equal to or inside source run tree (resolving symlinks/..)."""
    run_dir = tmp_path / "src_run_a1"
    shutil.copytree(completed_run_with_distinct_history, run_dir)
    src_before = snapshot_tree_hashes(run_dir)
    src_entries_before = sorted(p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*"))

    cur = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / cur["manifest_relpath"]).read_text(encoding="utf-8"))
    msha = cur["manifest_sha256"]

    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    sym_to_src = tmp_path / "sym_to_src"
    sym_to_src.symlink_to(run_dir, target_is_directory=True)
    dangling_into_src = tmp_path / "dangling_into_src"
    dangling_into_src.symlink_to(run_dir / "nonexistent_target_inside")

    forbidden_destinations = [
        run_dir,                                           # exact source dir
        run_dir / "nested_new",                            # nonexistent direct child
        run_dir / "a" / "b" / "c",                         # deep nonexistent nested child
        outside_dir / ".." / run_dir.name / "via_dotdot",  # .. traversal into source
        sym_to_src / "via_symlink",                        # symlink ancestor into source
        dangling_into_src,                                 # dangling symlink into source
    ]

    for bad_dest in forbidden_destinations:
        # 1. Direct reports.export_run_bundle
        with pytest.raises(HallucinationLabError) as exc_rep:
            export_run_bundle(
                run_dir=run_dir,
                manifest=man,
                manifest_sha256=msha,
                output_dir=bad_dest,
                export_format="json",
            )
        assert exc_rep.value.diagnostic.code == ErrorCode.DESTINATION, (
            f"Direct export_run_bundle allowed {bad_dest}: {exc_rep.value.diagnostic}"
        )
        assert str(tmp_path) not in exc_rep.value.diagnostic.message

        # 2. Public api.check(export) & api.export
        with pytest.raises(HallucinationLabError) as exc_chk:
            check(
                Request(
                    operation="check",
                    inputs={"target_operation": "export", "run_dir": str(run_dir), "output_dir": str(bad_dest)},
                )
            )
        assert exc_chk.value.diagnostic.code == ErrorCode.DESTINATION

        with pytest.raises(HallucinationLabError) as exc_api:
            export(Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(bad_dest)}))
        assert exc_api.value.diagnostic.code == ErrorCode.DESTINATION

        # 3. Public CLI export
        rec_cli = _parse_cli_error(
            ["export", "--run-dir", str(run_dir), "--output", str(bad_dest)],
            expected_rc=3,
            expected_code="DESTINATION",
        )
        assert str(tmp_path) not in rec_cli["error"]["message"]

        # Source run directory MUST remain 100% untouched (zero new subdirs/files!)
        assert snapshot_tree_hashes(run_dir) == src_before
        assert sorted(p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*")) == src_entries_before

    # Precedence control: INTEGRITY (missing problem_spec.json) must fire BEFORE DESTINATION (inside source)
    corrupt_src = tmp_path / "corrupt_src_a1"
    shutil.copytree(run_dir, corrupt_src)
    (corrupt_src / "config" / "problem_spec.json").unlink()
    with pytest.raises(HallucinationLabError) as exc_prec:
        export(
            Request(
                operation="export",
                inputs={"run_dir": str(corrupt_src), "output_dir": str(corrupt_src / "nested_child")},
            )
        )
    assert exc_prec.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not (corrupt_src / "nested_child").exists()

    # Positive control: sibling directory sharing prefix succeeds without touching source
    sibling_out = tmp_path / f"{run_dir.name}_exported_sibling"
    ok_rec = export(
        Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(sibling_out)})
    )
    assert ok_rec.request_status == RequestStatus.DONE
    assert (sibling_out / "export_manifest.json").is_file()
    assert snapshot_tree_hashes(run_dir) == src_before
