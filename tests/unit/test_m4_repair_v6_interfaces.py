"""Self-contained CPU unit tests for M4 v6 interface repairs (config, reports, cli).

Covers config, reports, and CLI contract invariants (CPU-only, zero GPU, self-contained):
- M1 §1 one-way dependency DAG & zero eager heavy imports in config/reports/cli.
- Single-value TOML override parsing rejects newline-injected trailing fields/tables
  while preserving valid multiline strings/arrays/inline tables and deferred override priority.
- Unknown config/override fields and user-keyed maps never leak raw input, paths,
  or credentials in Diagnostic.field/message or CLI stderr, while preserving useful known
  schema locations and exact lexicographic error precedence.
- reports.verify_exportable_run strictly enforces contiguous
  [0..final_cseq-1], unique, ordered opt_steps bound 1:1 to resulting commits [1..final_cseq],
  strictly 0 opt_steps when final_cseq == 0 (zero synthetic-fixture exceptions), and valid
  inherited history bounds on resumed runs.
- Export destination parity: check(export) and export agree on missing intermediate parent
  directories under writable/unwritable/non-dir/broken-symlink/source-subtree ancestors,
  with zero filesystem side effects on check(export).
- Complete atomic writes: reports._atomic_write_bytes loops over short writes to publish
  byte-exact files and aborts cleanly (DESTINATION, no publish, temp unlinked) on
  zero-progress or mid-write OSError.
"""

from __future__ import annotations

import ast
import copy
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from typing import Any, Mapping

import pytest

from hallucination_lab import (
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
    stop,
)
from hallucination_lab import cli as hl_cli
from hallucination_lab.config import (
    _converts_nonfinite_in_param_dtype,
    _rounds_to_one_in_param_dtype,
    _underflows_to_zero_in_param_dtype,
    parse_override_assignment,
    resolve_run_config,
    validate_builtin_optimizer_precision,
)
from hallucination_lab.reports import (
    _atomic_write_bytes,
    export_run_bundle,
    verify_exportable_run,
)
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    make_compact_single_state_config,
    snapshot_tree_hashes,
    write_toml_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PKG = REPO_ROOT / "src" / "hallucination_lab"


def _ext_bindings() -> ExtensionBindings:
    return ExtensionBindings(
        opt_loss=ExtensionRef("tests.m4_fixtures.extensions:make_pure_hard_loss"),
    )


def _run_cli(argv: list[str], *, adapter: Any = None, extensions: Any = None) -> tuple[int, str, str]:
    ob, eb = io.StringIO(), io.StringIO()
    rc = hl_cli.main(argv, adapter=adapter, extensions=extensions, stdout=ob, stderr=eb)
    return rc, ob.getvalue(), eb.getvalue()


def _parse_cli_error(argv: list[str], *, expected_rc: int, expected_code: str) -> tuple[dict[str, Any], str]:
    rc, out, err = _run_cli(argv)
    assert rc == expected_rc, f"argv={argv!r} expected rc={expected_rc}, got {rc}; stderr={err!r}"
    assert out == "", f"Expected empty stdout on CLI error, got {out!r}"
    rec = json.loads(err)
    assert rec["payload"] is None
    assert rec["request_status"] == "FAILED"
    assert rec["error"]["code"] == expected_code
    assert rec["error"]["exit_code"] == expected_rc
    return rec, err


def _resign_manifest(run_dir: Path, mutator: Any) -> dict[str, Any]:
    cur_p = run_dir / "current.json"
    cur = json.loads(cur_p.read_text(encoding="utf-8"))
    man_p = run_dir / cur["manifest_relpath"]
    man = json.loads(man_p.read_text(encoding="utf-8"))
    mutator(man)
    raw = (json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8")
    man_p.write_bytes(raw)
    cur["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    cur_p.write_text(json.dumps(cur, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return man


def _rewrite_json_and_rehash(run_dir: Path, relpath: str, payload: Mapping[str, Any]) -> str:
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    target = run_dir / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. DAG & Zero Eager Heavy Imports (M1 §1)
# ---------------------------------------------------------------------------

def test_v6_owner_c_dag_and_zero_eager_heavy_imports() -> None:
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
                    assert alias.name.split(".")[0] not in ("jax", "numpy", "alphafold3", "optax")
                    if alias.name.startswith("hallucination_lab"):
                        parts = alias.name.split(".")
                        assert len(parts) >= 2 and parts[1] in allowed, f"{fname} illegal import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in ("jax", "numpy", "alphafold3", "optax")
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
        "bad = [m for m in ('jax', 'numpy', 'alphafold3', 'optax') if m in sys.modules]\n"
        "assert not bad, f'Unexpected heavy imports: {bad}'\n"
        "print('OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert proc.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 2. Single-Value Override Parsing (Reject Injected Trailing Fields)
# ---------------------------------------------------------------------------

def test_v6_astra1_single_value_override_rejects_trailing_fields_and_preserves_multiline(tmp_path: Path) -> None:
    """Reject newline-injected sibling keys/tables; allow valid multiline TOML single values."""
    cfg_path = tmp_path / "base.toml"
    write_toml_config(cfg_path, make_compact_single_state_config(total_steps=2))

    # A. Counterexamples (v5 silently accepted `run.root_seed=22\nunknown=3`)
    bad_assignments = [
        "run.root_seed=22\nunknown=3",
        "run.root_seed=22\r\nunknown=3",
        "run.root_seed=22\runknown=3",
        "run.root_seed=22\n[other]\nx=1",
        "run.root_seed=22\nv=99",
        "run.name=foo\nunknown=3",
        "run.name=\nunknown=3",
        "run.name=null\nunknown=3",
        'run.name="""line1\nline2"""\nunknown=3',
        "schedule.aa_bias=[0.0]\nunknown=3",
        "loss.params={a = 1}\n[extra]\nb = 2",
        "run.name=foo\x00bar",
    ]
    for expr in bad_assignments:
        with pytest.raises(HallucinationLabError) as ei:
            parse_override_assignment(expr)
        assert ei.value.diagnostic.code == ErrorCode.CONFIG, f"Expected CONFIG for {expr!r}, got {ei.value.diagnostic}"
        assert ei.value.diagnostic.phase == "config.overrides"
        assert "unknown=3" not in ei.value.diagnostic.message
        assert "other" not in ei.value.diagnostic.message

    # CLI check must reject newline-injected sibling fields at Phase 3c (CONFIG) BEFORE config.merged
    rec, err_txt = _parse_cli_error(
        ["check", "--operation", "score", "--config", str(cfg_path), "--set", "run.root_seed=22\nunknown=3"],
        expected_rc=2,
        expected_code="CONFIG",
    )
    assert rec["error"]["phase"] == "config.overrides"
    assert rec["error"]["field"] == "run.root_seed"
    assert "unknown" not in err_txt

    # Deferred override priority MUST still hold: missing --config beats broken multiline --set literal (READ > CONFIG)
    rec_read, _ = _parse_cli_error(
        [
            "check",
            "--operation",
            "score",
            "--config",
            str(tmp_path / "missing_config.toml"),
            "--set",
            "run.root_seed=22\nunknown=3",
        ],
        expected_rc=3,
        expected_code="READ",
    )
    assert rec_read["error"]["field"] == "inputs.config_path"

    # Malformed newline/NUL inside override key must fail Stage 1 USAGE
    for bad_key_expr in ("run.root_seed\nextra=1", "run.root_seed\rextra=1", "run.root\x00seed=1"):
        with pytest.raises(HallucinationLabError) as ei_u:
            parse_override_assignment(bad_key_expr, defer_value_parse=True)
        assert ei_u.value.diagnostic.code == ErrorCode.USAGE

    # B. Positive controls: legitimate multiline TOML strings, arrays, inline tables, and trailing comments
    k1, v1 = parse_override_assignment('run.name="""line1\nline2"""')
    assert (k1, v1) == ("run.name", "line1\nline2")

    k2, v2 = parse_override_assignment("run.name='''raw\\nline1\nline2'''")
    assert (k2, v2) == ("run.name", "raw\\nline1\nline2")

    bias_vec = ",\n  ".join("0.0" for _ in range(20))
    k3, v3 = parse_override_assignment(f"schedule.aa_bias=[\n  {bias_vec}\n]")
    assert k3 == "schedule.aa_bias" and isinstance(v3, list) and len(v3) == 20

    k4, v4 = parse_override_assignment('loss.params={weight = 1.5, tag = "ok"}')
    assert (k4, v4) == ("loss.params", {"weight": 1.5, "tag": "ok"})

    k5, v5 = parse_override_assignment("run.root_seed=22\n# harmless comment")
    assert (k5, v5) == ("run.root_seed", 22)

    # End-to-end CLI check with valid multiline basic string, multiline array, inline table, and trailing comment succeeds
    rc_ok, out_ok, err_ok = _run_cli(
        [
            "check",
            "--operation",
            "score",
            "--config",
            str(cfg_path),
            "--set",
            'schedule.terminal_spec.phase_id="""term_line1\nterm_line2"""',
            "--set",
            f"schedule.terminal_spec.aa_bias=[\n  {bias_vec}\n]",
            "--set",
            'loss.params={weight = 1.5, tag = "ok"}',
            "--set",
            "run.root_seed=22\n# comment",
            "--var-seq",
            "v_core=ACDE",
            "--loss-impl",
            "tests.m4_fixtures.extensions:make_pure_hard_loss",
        ],
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rc_ok == 0, f"stderr={err_ok}"
    ok_rec = json.loads(out_ok)
    assert ok_rec["request_status"] == "DONE"
    assert ok_rec["payload"]["ok"] is True


# ---------------------------------------------------------------------------
# 3. Safe Diagnostics Without Unknown-Field / Path / Secret Leakage
# ---------------------------------------------------------------------------

def test_v6_astra3_unknown_fields_and_user_keys_never_leak_while_preserving_schema_and_priority(tmp_path: Path) -> None:
    """No raw unknown keys/paths/secrets echoed; known schema keys & priority intact."""
    cfg = make_compact_single_state_config(total_steps=2)
    cfg_path = tmp_path / "valid.toml"
    write_toml_config(cfg_path, cfg)

    # A. CLI override leak checks (unknown keys + adjacent CLI paths)
    cli_cases = [
        (["check", "--operation", "score", "--config", str(cfg_path), "--set", "/dummy/PRIVATE_EXAMPLE=1"], 2, "CONFIG", "overrides", "/dummy/PRIVATE_EXAMPLE"),
        (["check", "--operation", "score", "--config", str(cfg_path), "--set", "SECRET_CREDENTIAL_999=1"], 2, "CONFIG", "overrides", "SECRET_CREDENTIAL_999"),
        (["check", "--operation", "score", "--config", str(cfg_path), "--set", "run./dummy/PRIVATE_EXAMPLE=1"], 2, "CONFIG", "run", "/dummy/PRIVATE_EXAMPLE"),
        (["check", "--operation", "score", "--config", str(cfg_path), "--set", "/dummy/PRIVATE_EXAMPLE=["], 2, "CONFIG", "overrides", "/dummy/PRIVATE_EXAMPLE"),
        (["check", "--operation", "score", "--config", str(cfg_path), "--set", "run.SECRET_TOKEN_XYZ=["], 2, "CONFIG", "run", "SECRET_TOKEN_XYZ"),
        (["check", "--operation", "score", "--config", str(cfg_path), "--set", "SECRET_DUP_999=1", "--set", "SECRET_DUP_999=2"], 2, "USAGE", "overrides", "SECRET_DUP_999"),
        (["check", "--operation", "score", "--config", str(cfg_path), "--set", "SECRET_PAR=1", "--set", "SECRET_PAR.child=2"], 2, "USAGE", "overrides", "SECRET_PAR"),
        (["check", "--operation", "score", "--config", str(cfg_path), "--set", "SECRET_PAR.child=2", "--set", "SECRET_PAR=1"], 2, "USAGE", "overrides", "SECRET_PAR"),
        (["check", "--operation", "score", "--config", str(cfg_path), "--set", "run.SECRET_CHILD=1", "--set", "run.SECRET_CHILD=2"], 2, "USAGE", "run", "SECRET_CHILD"),
        (["check", "--operation", "score", "--config", str(cfg_path), "--var-seq", "SECRET_VAR_ID=AAAA", "--var-seq", "SECRET_VAR_ID=GGGG"], 2, "USAGE", "var_seq", "SECRET_VAR_ID"),
    ]
    for argv, exp_rc, exp_code, exp_field, secret in cli_cases:
        rec, err_txt = _parse_cli_error(argv, expected_rc=exp_rc, expected_code=exp_code)
        assert rec["error"]["field"] == exp_field, f"argv={argv!r} got field={rec['error']['field']!r}"
        assert secret not in err_txt, f"Leaked {secret!r} in CLI stderr for argv={argv!r}: {err_txt}"
        assert "PRIVATE_EXAMPLE" not in err_txt
        assert "SECRET_" not in err_txt

    # B. Base config unknown keys & adjacent user-keyed map paths (Python API resolve_config & resolve_run_config)
    secret_tok = "PRIVATE_USER_TOKEN_8877"

    c_top = copy.deepcopy(cfg)
    c_top[secret_tok] = 1
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=c_top, operation="score")
    assert ei.value.diagnostic.field == "config"
    assert secret_tok not in (ei.value.diagnostic.field or "")
    assert secret_tok not in ei.value.diagnostic.message

    c_run = copy.deepcopy(cfg)
    c_run["run"][secret_tok] = 1
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=c_run, operation="score")
    assert ei.value.diagnostic.field == "run"
    assert secret_tok not in ei.value.diagnostic.message

    c_lparam = copy.deepcopy(cfg)
    c_lparam["loss"]["params"] = {secret_tok: float("nan")}
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=c_lparam, operation="score")
    assert ei.value.diagnostic.field == "loss.params"
    assert secret_tok not in ei.value.diagnostic.message

    c_dv = copy.deepcopy(cfg)
    c_dv["problem"]["design_vars"] = {secret_tok: 0}
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=c_dv, operation="score")
    assert ei.value.diagnostic.field == "problem.design_vars"
    assert secret_tok not in ei.value.diagnostic.message

    c_iseq = copy.deepcopy(cfg)
    c_iseq["problem"]["init_sequences"] = {secret_tok: "ZZZ"}
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=c_iseq, operation="score")
    assert ei.value.diagnostic.field == "problem.init_sequences"
    assert secret_tok not in ei.value.diagnostic.message

    c_bias = copy.deepcopy(cfg)
    c_bias["schedule"]["phases"][0]["aa_bias"] = {secret_tok: [[1.0]]}
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=c_bias, operation="run")
    assert ei.value.diagnostic.field == "schedule.phases[0].aa_bias"
    assert secret_tok not in ei.value.diagnostic.message

    c_mask = copy.deepcopy(cfg)
    c_mask["schedule"]["phases"][0]["allowed_aa_mask"] = {secret_tok: [[False] * 20]}
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=c_mask, operation="run")
    assert ei.value.diagnostic.field == "schedule.phases[0].allowed_aa_mask"
    assert secret_tok not in ei.value.diagnostic.message

    c_ref = copy.deepcopy(cfg)
    c_ref["problem"]["states"][0]["reference_structures"] = {secret_tok: {"unknown_ref_key": 1}}
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=c_ref, operation="score")
    assert ei.value.diagnostic.field == "problem.states[0].reference_structures.<name>"
    assert secret_tok not in (ei.value.diagnostic.field or "")
    assert secret_tok not in ei.value.diagnostic.message
    assert "unknown_ref_key" not in ei.value.diagnostic.message

    # M3 resolve_run_config unknown top key & PrecisionPolicy unknown key
    with pytest.raises(HallucinationLabError) as ei:
        resolve_run_config({secret_tok: 1})
    assert ei.value.diagnostic.field == "config"
    assert secret_tok not in ei.value.diagnostic.message

    with pytest.raises(HallucinationLabError) as ei:
        resolve_run_config({"precision_policy": {secret_tok: 1}})
    assert ei.value.diagnostic.field == "precision_policy"
    assert secret_tok not in ei.value.diagnostic.message

    # C. Positive controls: known schema keys remain verbatim and exact lexicographic precedence holds
    c_known = copy.deepcopy(cfg)
    c_known["run"]["root_seed"] = "not_an_int"
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=c_known, operation="score")
    assert ei.value.diagnostic.field == "run.root_seed"

    c_opt = copy.deepcopy(cfg)
    c_opt["optimizer"]["params"]["b1"] = 2.5
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=c_opt, operation="run")
    assert ei.value.diagnostic.field == "optimizer.params.b1"

    # Lexicographic priority: a_SECRET_UNK < loss.id < z_SECRET_UNK (without leaking secret!)
    c_prio_a = copy.deepcopy(cfg)
    c_prio_a["a_SECRET_UNK"] = 1
    c_prio_a["loss"]["id"] = 123
    with pytest.raises(HallucinationLabError) as ei_a:
        resolve_config(config=c_prio_a, operation="score")
    assert ei_a.value.diagnostic.field == "config"
    assert "Unknown configuration field" in ei_a.value.diagnostic.message
    assert "a_SECRET_UNK" not in ei_a.value.diagnostic.message

    c_prio_z = copy.deepcopy(cfg)
    c_prio_z["z_SECRET_UNK"] = 1
    c_prio_z["loss"]["id"] = 123
    with pytest.raises(HallucinationLabError) as ei_z:
        resolve_config(config=c_prio_z, operation="score")
    assert ei_z.value.diagnostic.field == "loss.id"
    assert "z_SECRET_UNK" not in ei_z.value.diagnostic.message

    # Same-stage override priority: run.a_SECRET_UNK < run.root_seed < run.z_SECRET_UNK
    rec_ov_a, err_ov_a = _parse_cli_error(
        [
            "check",
            "--operation",
            "score",
            "--config",
            str(cfg_path),
            "--set",
            "run.a_SECRET_UNK=1",
            "--set",
            'run.root_seed="bad"',
        ],
        expected_rc=2,
        expected_code="CONFIG",
    )
    assert rec_ov_a["error"]["field"] == "run"
    assert "a_SECRET_UNK" not in err_ov_a

    rec_ov_z, err_ov_z = _parse_cli_error(
        [
            "check",
            "--operation",
            "score",
            "--config",
            str(cfg_path),
            "--set",
            "run.z_SECRET_UNK=1",
            "--set",
            'run.root_seed="bad"',
        ],
        expected_rc=2,
        expected_code="CONFIG",
    )
    assert rec_ov_z["error"]["field"] == "run.root_seed"
    assert "z_SECRET_UNK" not in err_ov_z

    # Missing required flags on CLI `export` select lexicographically first `inputs.output_dir`
    rec_exp_req, _ = _parse_cli_error(["export"], expected_rc=2, expected_code="USAGE")
    assert rec_exp_req["error"]["field"] == "inputs.output_dir"


# ---------------------------------------------------------------------------
# 4. Strict Contiguous/Unique/Ordered/Bound opt_steps
# ---------------------------------------------------------------------------

def test_v6_astra5_opt_steps_contiguous_unique_ordered_and_commit_bound_incl_zero_and_resume(tmp_path: Path) -> None:
    """Strict opt_steps completeness, 0-step strictness, and resume history."""
    exts = _ext_bindings()
    cfg4 = make_compact_single_state_config(total_steps=4, root_seed=19)

    # A. Build 3 genuine self-contained CPU runs:
    #   1) run_cont: 4-step COMPLETED (5 commits [0..4], 4 opt_steps [0..3])
    run_cont = tmp_path / "run_cont"
    rec_cont = run(
        Request(operation="run", inputs={"output_dir": str(run_cont)}, config=cfg4),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_cont.run_status == RunStatus.COMPLETED
    assert rec_cont.payload["num_commits"] == 5
    assert rec_cont.payload["num_opt_steps"] == 4

    #   2) run_zero: 0-update STOPPED (1 commit [0], final_cseq=0, 0 opt_steps [])
    run_zero = tmp_path / "run_zero"

    class _StopAfterCommit0Adapter(LoadedParamsShapedCpuAdapter):
        def __init__(self, rdir: Path) -> None:
            super().__init__()
            self._rdir = rdir
            self._stopped = False

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            out = super().forward(*args, **kwargs)
            if not self._stopped:
                self._stopped = True
                stop(Request(operation="stop", inputs={"run_dir": str(self._rdir)}))
            return out

    rec_zero = run(
        Request(operation="run", inputs={"output_dir": str(run_zero)}, config=cfg4),
        extensions=exts,
        adapter=_StopAfterCommit0Adapter(run_zero),
    )
    assert rec_zero.run_status == RunStatus.STOPPED
    assert rec_zero.payload["num_commits"] == 1
    assert rec_zero.payload["num_opt_steps"] == 0

    #   3) run_parent (2-step STOPPED with snapshot) -> run_resumed (COMPLETED, 5 commits, inherited + child opt_steps)
    run_parent = tmp_path / "run_parent"
    cfg_parent = make_compact_single_state_config(total_steps=4, root_seed=23)

    class _StopAfter2CommitsAdapter(LoadedParamsShapedCpuAdapter):
        def __init__(self, rdir: Path) -> None:
            super().__init__()
            self._rdir = rdir
            self._evals = 0
            self._signaled = False

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            out = super().forward(*args, **kwargs)
            self._evals += 1
            if self._evals == 3 and not self._signaled:
                self._signaled = True
                checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(self._rdir)}))
                stop(Request(operation="stop", inputs={"run_dir": str(self._rdir)}))
            return out

    rec_parent = run(
        Request(operation="run", inputs={"output_dir": str(run_parent)}, config=cfg_parent),
        extensions=exts,
        adapter=_StopAfter2CommitsAdapter(run_parent),
    )
    assert rec_parent.run_status == RunStatus.STOPPED
    assert rec_parent.payload["num_commits"] >= 2
    snap_id = rec_parent.payload["snapshots"][-1]["snapshot_id"]

    run_resumed = tmp_path / "run_resumed"
    rec_res = resume(
        Request(
            operation="resume",
            inputs={
                "run_dir": str(run_parent),
                "snapshot_id": snap_id,
                "output_dir": str(run_resumed),
            },
        ),
        extensions=exts,
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec_res.run_status == RunStatus.COMPLETED
    assert rec_res.payload["num_commits"] == 5
    assert rec_res.payload["num_opt_steps"] == 4

    # B. Positive controls: all 3 genuine runs pass check(export) and export cleanly
    for label, rdir in (("cont", run_cont), ("zero", run_zero), ("resumed", run_resumed)):
        src_before = snapshot_tree_hashes(rdir)
        out_ok = tmp_path / f"exp_ok_{label}"
        chk = check(
            Request(
                operation="check",
                inputs={"target_operation": "export", "run_dir": str(rdir), "output_dir": str(out_ok)},
            )
        )
        assert chk.request_status == RequestStatus.DONE and chk.payload["ok"] is True
        assert not out_ok.exists()
        exp = export(Request(operation="export", inputs={"run_dir": str(rdir), "output_dir": str(out_ok)}))
        assert exp.request_status == RequestStatus.DONE
        assert (out_ok / "export_manifest.json").is_file()
        assert snapshot_tree_hashes(rdir) == src_before

    def _assert_rejected(corrupt_dir: Path, tag: str) -> None:
        out_bad = tmp_path / f"exp_bad_{tag}"
        with pytest.raises(HallucinationLabError) as ei_chk:
            check(
                Request(
                    operation="check",
                    inputs={"target_operation": "export", "run_dir": str(corrupt_dir), "output_dir": str(out_bad)},
                )
            )
        assert ei_chk.value.diagnostic.code == ErrorCode.INTEGRITY, f"{tag} check got {ei_chk.value.diagnostic}"
        assert not out_bad.exists()
        with pytest.raises(HallucinationLabError) as ei_exp:
            export(Request(operation="export", inputs={"run_dir": str(corrupt_dir), "output_dir": str(out_bad)}))
        assert ei_exp.value.diagnostic.code == ErrorCode.INTEGRITY, f"{tag} export got {ei_exp.value.diagnostic}"
        assert not out_bad.exists()

    # C. Negative counterexamples against run_cont copies:
    #   C1: duplicate/gapped [0, 0, 2, 3]
    d_dup = tmp_path / "tamper_dup_gap"
    shutil.copytree(run_cont, d_dup)
    _resign_manifest(d_dup, lambda m: m["artifacts"]["opt_steps"].__setitem__(1, copy.deepcopy(m["artifacts"]["opt_steps"][0])))
    _assert_rejected(d_dup, "dup_gap")

    #   C2: empty opt_steps=[] with self-consistent num_opt_steps=0 on 5-commit run
    d_empty = tmp_path / "tamper_empty_opt"
    shutil.copytree(run_cont, d_empty)

    def _clear_opts(m: dict[str, Any]) -> None:
        m["artifacts"]["opt_steps"] = []
        m["num_opt_steps"] = 0

    _resign_manifest(d_empty, _clear_opts)
    _assert_rejected(d_empty, "empty_opt")

    #   C3: out-of-order [0, 2, 1, 3]
    d_order = tmp_path / "tamper_order"
    shutil.copytree(run_cont, d_order)

    def _swap_1_2(m: dict[str, Any]) -> None:
        ops = m["artifacts"]["opt_steps"]
        ops[1], ops[2] = ops[2], ops[1]

    _resign_manifest(d_order, _swap_1_2)
    _assert_rejected(d_order, "out_of_order")

    #   C4: duplicate relpath even if index source_step forged to 1
    d_duprel = tmp_path / "tamper_dup_relpath"
    shutil.copytree(run_cont, d_duprel)

    def _dup_rel(m: dict[str, Any]) -> None:
        e0 = copy.deepcopy(m["artifacts"]["opt_steps"][0])
        e0["source_step"] = 1
        m["artifacts"]["opt_steps"][1] = e0

    _resign_manifest(d_duprel, _dup_rel)
    _assert_rejected(d_duprel, "dup_relpath")

    #   C5: forged disk opt_step commit_seq wrong / missing / None / wrong source_step / wrong version
    for field_tag, mut_step in (
        ("wrong_commit_seq", lambda s: s.__setitem__("commit_seq", 99)),
        ("none_commit_seq", lambda s: s.__setitem__("commit_seq", None)),
        ("missing_commit_seq", lambda s: s.pop("commit_seq", None)),
        ("wrong_source_step", lambda s: s.__setitem__("source_step", 2)),
        ("wrong_version", lambda s: s.__setitem__("version", 999)),
        ("missing_phase_id", lambda s: s.pop("phase_id", None)),
    ):
        d_f = tmp_path / f"tamper_step_{field_tag}"
        shutil.copytree(run_cont, d_f)
        step_rel = "opt_steps/step_000001.json"
        step_obj = json.loads((d_f / step_rel).read_text(encoding="utf-8"))
        mut_step(step_obj)
        new_sha = _rewrite_json_and_rehash(d_f, step_rel, step_obj)
        _resign_manifest(d_f, lambda m, ns=new_sha: m["artifacts"]["opt_steps"][1].__setitem__("sha256", ns))
        _assert_rejected(d_f, f"step_{field_tag}")

    # D. Explicit 0-update opt_steps regression:
    #    0-update run (final_cseq == 0, num_commits == 1) with invented opt_step MUST be rejected!
    template_step = json.loads((run_cont / "opt_steps" / "step_000000.json").read_text(encoding="utf-8"))
    for cseq_tag, cseq_val in (("none", None), ("zero", 0), ("one", 1)):
        d_z = tmp_path / f"tamper_zero_invented_opt_{cseq_tag}"
        shutil.copytree(run_zero, d_z)
        invented = copy.deepcopy(template_step)
        invented["source_step"] = 0
        if cseq_val is None:
            invented.pop("commit_seq", None)
        else:
            invented["commit_seq"] = cseq_val
        inv_sha = _rewrite_json_and_rehash(d_z, "opt_steps/step_000000.json", invented)

        def _attach_invented(m: dict[str, Any], sha: str = inv_sha) -> None:
            m["num_opt_steps"] = 1
            m["artifacts"]["opt_steps"] = [
                {"source_step": 0, "relpath": "opt_steps/step_000000.json", "sha256": sha}
            ]

        _resign_manifest(d_z, _attach_invented)
        _assert_rejected(d_z, f"zero_invented_opt_{cseq_tag}")

    # E. Resumed run inherited history tamper & parent_ref inconsistency rejected
    d_res_inh = tmp_path / "tamper_resumed_inherited"
    shutil.copytree(run_resumed, d_res_inh)
    s0_obj = json.loads((d_res_inh / "opt_steps" / "step_000000.json").read_text(encoding="utf-8"))
    s0_obj["commit_seq"] = 0  # breaks strict binding to commit 1 on inherited parent step 0
    s0_sha = _rewrite_json_and_rehash(d_res_inh, "opt_steps/step_000000.json", s0_obj)
    _resign_manifest(d_res_inh, lambda m, ns=s0_sha: m["artifacts"]["opt_steps"][0].__setitem__("sha256", ns))
    _assert_rejected(d_res_inh, "resumed_inherited_step0")

    d_res_pref = tmp_path / "tamper_resumed_parent_ref"
    shutil.copytree(run_resumed, d_res_pref)
    _resign_manifest(d_res_pref, lambda m: m["parent_ref"].__setitem__("parent_commit_seq", 99))
    _assert_rejected(d_res_pref, "resumed_bad_parent_ref")

    d_res_pmis = tmp_path / "tamper_resumed_parent_step_mismatch"
    shutil.copytree(run_resumed, d_res_pmis)
    _resign_manifest(d_res_pmis, lambda m: m["parent_ref"].__setitem__("parent_step_index", 0))
    _assert_rejected(d_res_pmis, "resumed_parent_step_mismatch")


# ---------------------------------------------------------------------------
# 5. Export Destination Parity (Missing Intermediate Parents & Isolation)
# ---------------------------------------------------------------------------

def test_v6_export_destination_missing_intermediate_parent_parity_and_isolation(tmp_path: Path) -> None:
    """check(export) and export agree identically on missing intermediate parents with zero precheck side effects."""
    run_dir = tmp_path / "src_run"
    rec = run(
        Request(
            operation="run",
            inputs={"output_dir": str(run_dir)},
            config=make_compact_single_state_config(total_steps=2, root_seed=31),
        ),
        extensions=_ext_bindings(),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec.run_status == RunStatus.COMPLETED
    src_before = snapshot_tree_hashes(run_dir)

    # A. Missing intermediate parents under writable ancestor: check(export) ok=True with ZERO disk side effects, export succeeds
    missing_root = tmp_path / "missing_l1"
    nested_dest = missing_root / "missing_l2" / "exp_bundle"
    chk = check(
        Request(
            operation="check",
            inputs={"target_operation": "export", "run_dir": str(run_dir), "output_dir": str(nested_dest)},
        )
    )
    assert chk.request_status == RequestStatus.DONE
    assert chk.payload["ok"] is True
    assert chk.payload["destination_checked"] is True
    assert not missing_root.exists(), "check(export) MUST NOT create missing parent directories!"

    exp = export(
        Request(
            operation="export",
            inputs={"run_dir": str(run_dir), "output_dir": str(nested_dest), "format": "markdown"},
        )
    )
    assert exp.request_status == RequestStatus.DONE
    assert (nested_dest / "export_manifest.json").is_file()
    assert (nested_dest / "report.md").is_file()
    assert snapshot_tree_hashes(run_dir) == src_before

    # B. Non-directory ancestor (regular file) rejected by BOTH check(export) and export
    blocker_file = tmp_path / "blocker_file"
    blocker_file.write_text("not a dir\n", encoding="utf-8")
    bad_file_dest = blocker_file / "sub" / "exp_out"
    for fn, op_req in (
        (check, Request(operation="check", inputs={"target_operation": "export", "run_dir": str(run_dir), "output_dir": str(bad_file_dest)})),
        (export, Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(bad_file_dest)})),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            fn(op_req)
        assert ei.value.diagnostic.code == ErrorCode.DESTINATION

    # C. Missing intermediate parent INSIDE source run_dir rejected by BOTH with ZERO source mutation
    inside_missing = run_dir / "missing_inside" / "sub" / "exp_out"
    for fn, op_req in (
        (check, Request(operation="check", inputs={"target_operation": "export", "run_dir": str(run_dir), "output_dir": str(inside_missing)})),
        (export, Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(inside_missing)})),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            fn(op_req)
        assert ei.value.diagnostic.code == ErrorCode.DESTINATION
    assert not (run_dir / "missing_inside").exists()
    assert snapshot_tree_hashes(run_dir) == src_before

    # D. Dangling leaf symlink AND symlink parent into run_dir rejected by BOTH check(export) and export
    dangling_leaf = tmp_path / "dangling_export_leaf"
    dangling_leaf.symlink_to(tmp_path / "does_not_exist_target")
    link_into_run = tmp_path / "link_into_src_run"
    link_into_run.symlink_to(run_dir)
    for bad_sym_dest in (dangling_leaf, link_into_run / "missing_sub" / "exp_out"):
        for fn, op_req in (
            (check, Request(operation="check", inputs={"target_operation": "export", "run_dir": str(run_dir), "output_dir": str(bad_sym_dest)})),
            (export, Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(bad_sym_dest)})),
        ):
            with pytest.raises(HallucinationLabError) as ei:
                fn(op_req)
            assert ei.value.diagnostic.code == ErrorCode.DESTINATION
    assert not (run_dir / "missing_sub").exists()
    assert snapshot_tree_hashes(run_dir) == src_before

    # E. Unwritable ancestor rejected by BOTH check(export) and export (skip only when running as root)
    if os.geteuid() != 0:
        ro_dir = tmp_path / "ro_ancestor"
        ro_dir.mkdir(mode=0o555)
        try:
            ro_dest = ro_dir / "missing_sub" / "exp_out"
            for fn, op_req in (
                (check, Request(operation="check", inputs={"target_operation": "export", "run_dir": str(run_dir), "output_dir": str(ro_dest)})),
                (export, Request(operation="export", inputs={"run_dir": str(run_dir), "output_dir": str(ro_dest)})),
            ):
                with pytest.raises(HallucinationLabError) as ei:
                    fn(op_req)
                assert ei.value.diagnostic.code == ErrorCode.DESTINATION
            assert not (ro_dir / "missing_sub").exists()
        finally:
            os.chmod(ro_dir, stat.S_IRWXU)


# ---------------------------------------------------------------------------
# 6. Complete Atomic Writes — Short Writes, Zero-Progress, Mid-Write OSError
# ---------------------------------------------------------------------------

def test_v6_reports_atomic_write_handles_short_writes_and_fails_cleanly_on_zero_progress_or_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_atomic_write_bytes & export_run_bundle complete short writes and never publish on zero-progress/error."""
    real_write = os.write

    # A. Direct short-write unit test (max 7 bytes per os.write call)
    payload = (b"HallucinationLab-AtomicWrite-Payload-" * 40) + b"END"
    expected_sha = hashlib.sha256(payload).hexdigest()
    short_calls = {"n": 0}

    def _short_write(fd: int, buf: Any) -> int:
        short_calls["n"] += 1
        mv = memoryview(buf)
        return real_write(fd, mv[: min(7, len(mv))])

    monkeypatch.setattr(os, "write", _short_write)
    tgt_short = tmp_path / "direct_short" / "out.bin"
    tmp_short = tmp_path / "direct_short" / ".tmp"
    got_sha = _atomic_write_bytes(tgt_short, payload, tmp_dir=tmp_short, field="out.bin")
    assert got_sha == expected_sha
    assert tgt_short.read_bytes() == payload
    assert short_calls["n"] > 10
    assert list(tmp_short.iterdir()) == []

    # B. Direct zero-progress write (os.write returns 0) -> DESTINATION, no target published, tmp cleaned
    monkeypatch.setattr(os, "write", lambda fd, buf: 0)
    tgt_zero = tmp_path / "direct_zero" / "out.bin"
    tmp_zero = tmp_path / "direct_zero" / ".tmp"
    with pytest.raises(HallucinationLabError) as ei_z:
        _atomic_write_bytes(tgt_zero, payload, tmp_dir=tmp_zero, field="out.bin")
    assert ei_z.value.diagnostic.code == ErrorCode.DESTINATION
    assert not tgt_zero.exists()
    assert list(tmp_zero.iterdir()) == []

    # C. Direct mid-write OSError (ENOSPC after first 5 bytes) -> DESTINATION, no truncated publish, tmp cleaned
    mid_state = {"calls": 0}

    def _mid_enospc(fd: int, buf: Any) -> int:
        mid_state["calls"] += 1
        if mid_state["calls"] == 1:
            return real_write(fd, memoryview(buf)[:5])
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "write", _mid_enospc)
    tgt_err = tmp_path / "direct_enospc" / "out.bin"
    tmp_err = tmp_path / "direct_enospc" / ".tmp"
    with pytest.raises(HallucinationLabError) as ei_e:
        _atomic_write_bytes(tgt_err, payload, tmp_dir=tmp_err, field="out.bin")
    assert ei_e.value.diagnostic.code == ErrorCode.DESTINATION
    assert not tgt_err.exists()
    assert list(tmp_err.iterdir()) == []

    # D. End-to-end export_run_bundle under short writes AND under zero-progress failure
    monkeypatch.setattr(os, "write", real_write)
    run_dir = tmp_path / "run_for_write_test"
    rec = run(
        Request(
            operation="run",
            inputs={"output_dir": str(run_dir)},
            config=make_compact_single_state_config(total_steps=2, root_seed=37),
        ),
        extensions=_ext_bindings(),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    assert rec.run_status == RunStatus.COMPLETED
    cur = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / cur["manifest_relpath"]).read_text(encoding="utf-8"))
    msha = cur["manifest_sha256"]

    # End-to-end short writes (max 64 bytes per write): all exported files match manifest file_hashes
    monkeypatch.setattr(os, "write", lambda fd, buf: real_write(fd, memoryview(buf)[: min(64, len(memoryview(buf)))]))
    exp_short_dir = tmp_path / "exp_short_bundle"
    res_short = export_run_bundle(
        run_dir=run_dir,
        manifest=man,
        manifest_sha256=msha,
        output_dir=exp_short_dir,
        export_format="markdown",
    )
    exp_man = json.loads((exp_short_dir / "export_manifest.json").read_text(encoding="utf-8"))
    assert exp_man["export_digest"] == res_short["export_digest"]
    for rel, sha_recorded in exp_man["file_hashes"].items():
        fpath = exp_short_dir / rel
        assert fpath.is_file()
        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == sha_recorded

    # End-to-end zero-progress failure: raises DESTINATION and NEVER publishes export_manifest.json
    monkeypatch.setattr(os, "write", lambda fd, buf: 0)
    exp_fail_dir = tmp_path / "exp_zero_prog_bundle"
    with pytest.raises(HallucinationLabError) as ei_exp_z:
        export_run_bundle(
            run_dir=run_dir,
            manifest=man,
            manifest_sha256=msha,
            output_dir=exp_fail_dir,
            export_format="json",
        )
    assert ei_exp_z.value.diagnostic.code == ErrorCode.DESTINATION
    assert not (exp_fail_dir / "export_manifest.json").exists()
    assert not (exp_fail_dir / "summary.json").exists()


# ---------------------------------------------------------------------------
# 7. Standalone reports.verify_exportable_run Snapshot Integrity
# ---------------------------------------------------------------------------

def test_v6_ruling02_standalone_reports_verifies_confirmed_snapshot_internals(tmp_path: Path) -> None:
    """Standalone reports.verify_exportable_run & export_run_bundle enforce contracts.iter_snapshot_indexed_artifacts."""
    run_dir = tmp_path / "run_with_snapshot"
    cfg = make_compact_single_state_config(total_steps=2, root_seed=41)

    class _CheckpointOnceAdapter(LoadedParamsShapedCpuAdapter):
        def __init__(self, rdir: Path) -> None:
            super().__init__()
            self._rdir = rdir
            self._calls = 0
            self._done = False

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            out = super().forward(*args, **kwargs)
            self._calls += 1
            if self._calls == 2 and not self._done:
                self._done = True
                checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(self._rdir)}))
            return out

    rec = run(
        Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
        extensions=_ext_bindings(),
        adapter=_CheckpointOnceAdapter(run_dir),
    )
    assert rec.run_status == RunStatus.COMPLETED
    cur = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    man = json.loads((run_dir / cur["manifest_relpath"]).read_text(encoding="utf-8"))
    msha = cur["manifest_sha256"]
    assert len(man["artifacts"]["snapshots"]) >= 1
    snap_entry = man["artifacts"]["snapshots"][0]
    snap_state_ref = snap_entry["state_ref"]

    # Positive control: intact run with confirmed snapshot passes standalone verify_exportable_run & export_run_bundle
    v_ok = verify_exportable_run(run_dir=run_dir, manifest=man, export_format="json")
    assert v_ok["run_status"] == RunStatus.COMPLETED

    # Negative A: corrupt internal snapshot design_vars.npz (leaving snapshot.json & manifest untouched)
    d_corrupt = tmp_path / "corrupt_snap_npz"
    shutil.copytree(run_dir, d_corrupt)
    dv_path = d_corrupt / snap_state_ref / "design_vars.npz"
    assert dv_path.is_file()
    dv_path.write_bytes(b"CORRUPTED_NPZ_BYTES")
    before_corrupt = snapshot_tree_hashes(d_corrupt)

    out_a = tmp_path / "exp_fail_corrupt_npz"
    with pytest.raises(HallucinationLabError) as ei_va:
        verify_exportable_run(run_dir=d_corrupt, manifest=man, export_format="json")
    assert ei_va.value.diagnostic.code == ErrorCode.INTEGRITY
    with pytest.raises(HallucinationLabError) as ei_ea:
        export_run_bundle(run_dir=d_corrupt, manifest=man, manifest_sha256=msha, output_dir=out_a)
    assert ei_ea.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not out_a.exists()
    assert snapshot_tree_hashes(d_corrupt) == before_corrupt

    # Negative B: delete internal snapshot design_vars.npz
    d_missing = tmp_path / "missing_snap_npz"
    shutil.copytree(run_dir, d_missing)
    (d_missing / snap_state_ref / "design_vars.npz").unlink()
    out_b = tmp_path / "exp_fail_missing_npz"
    with pytest.raises(HallucinationLabError) as ei_eb:
        export_run_bundle(run_dir=d_missing, manifest=man, manifest_sha256=msha, output_dir=out_b)
    assert ei_eb.value.diagnostic.code == ErrorCode.INTEGRITY
    assert not out_b.exists()

    # Negative C: duplicate snapshot_id in manifest rejected by standalone reports
    m_dup = copy.deepcopy(man)
    m_dup["artifacts"]["snapshots"].append(copy.deepcopy(snap_entry))
    with pytest.raises(HallucinationLabError) as ei_dup:
        verify_exportable_run(run_dir=run_dir, manifest=m_dup, export_format="json")
    assert ei_dup.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 8. Built-in Optimizer Precision Compatibility
# ---------------------------------------------------------------------------

def test_v6_precision_ieee754_boundary_neighbors_match_numpy_ml_dtypes_oracle() -> None:
    """Pure-stdlib IEEE-754 threshold helpers match installed NumPy/ml_dtypes oracle to 1 float64 ULP."""
    import math
    import warnings
    import ml_dtypes
    import numpy as np

    # 1. Verify config.py itself never imports numpy/ml_dtypes/jax at module load
    code = (
        "import sys\n"
        "import hallucination_lab.config\n"
        "bad = [m for m in ('jax', 'numpy', 'ml_dtypes', 'alphafold3', 'optax') if m in sys.modules]\n"
        "assert not bad, f'Unexpected scientific imports: {bad}'\n"
        "print('OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and proc.stdout.strip() == "OK", f"stderr={proc.stderr}"

    def _oracle_cast(x: float, dtype_name: str) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if dtype_name == "float64":
                return float(np.float64(x))
            if dtype_name == "float32":
                return float(np.float32(x))
            if dtype_name == "bfloat16":
                return float(ml_dtypes.bfloat16(x))
        raise AssertionError(dtype_name)

    bf16_mid_1 = 1.0 - 2.0**-9
    bf16_tie_1 = bf16_mid_1 - 2.0**-25
    f32_tie_1 = 1.0 - 2.0**-25
    near_one_vals = [
        0.0,
        0.5,
        0.9,
        0.99,
        1.0 - 2.0**-8,
        math.nextafter(bf16_tie_1, 0.0),
        bf16_tie_1,
        math.nextafter(bf16_mid_1, 0.0),
        bf16_mid_1,
        0.999,
        math.nextafter(f32_tie_1, 0.0),
        f32_tie_1,
        1.0 - 1e-8,
        math.nextafter(1.0, 0.0),
    ]

    bf16_z_tie = 2.0**-134
    bf16_z_f32_mid = bf16_z_tie + 2.0**-150
    f32_z_tie = 2.0**-150
    near_zero_vals = [
        0.0,
        math.nextafter(0.0, math.inf),
        f32_z_tie,
        math.nextafter(f32_z_tie, math.inf),
        2.0**-149,
        1e-46,
        1e-41,
        bf16_z_tie,
        math.nextafter(bf16_z_tie, math.inf),
        bf16_z_f32_mid,
        math.nextafter(bf16_z_f32_mid, math.inf),
        bf16_z_tie + 2.0**-149,
        2.0**-133,
        1e-40,
        1e-8,
        1e-7,
    ]

    bf16_inf_mid = (2.0 - 2.0**-8) * (2.0**127)
    bf16_inf_tie = bf16_inf_mid - 2.0**103
    f32_inf_tie = (2.0 - 2.0**-24) * (2.0**127)
    near_inf_vals = [
        0.0,
        0.1,
        1e20,
        (2.0 - 2.0**-7) * (2.0**127),
        math.nextafter(bf16_inf_tie, 0.0),
        bf16_inf_tie,
        math.nextafter(bf16_inf_mid, 0.0),
        bf16_inf_mid,
        float(np.finfo(np.float32).max),
        math.nextafter(f32_inf_tie, 0.0),
        f32_inf_tie,
        1e40,
        1e308,
    ]

    for dtype_name in ("float64", "float32", "bfloat16"):
        for x in near_one_vals:
            ov = _oracle_cast(x, dtype_name)
            expected = (not math.isfinite(ov)) or (ov >= 1.0)
            assert _rounds_to_one_in_param_dtype(x, dtype_name) is expected, (
                f"rounds_to_one mismatch for dtype={dtype_name} x={x!r} oracle={ov!r}"
            )
        for x in near_zero_vals:
            ov = _oracle_cast(x, dtype_name)
            expected = math.isfinite(ov) and (ov <= 0.0)
            assert _underflows_to_zero_in_param_dtype(x, dtype_name) is expected, (
                f"underflows_to_zero mismatch for dtype={dtype_name} x={x!r} oracle={ov!r}"
            )
        for x in near_inf_vals:
            ov = _oracle_cast(x, dtype_name)
            expected = not math.isfinite(ov)
            assert _converts_nonfinite_in_param_dtype(x, dtype_name) is expected, (
                f"converts_nonfinite mismatch for dtype={dtype_name} x={x!r} oracle={ov!r}"
            )


def test_v6_precision_config_rules_same_stage_ordering_and_standalone_helper() -> None:
    """Merged-stage CONFIG rules, same-stage lexicographic order, legal zeros, score/custom skip, and standalone helper."""
    import numpy as np

    def _cfg_with(
        *,
        param_dtype: str = "bfloat16",
        opt_id: str = "hallucination_lab.adam",
        opt_params: Mapping[str, Any] | None = None,
        phase_learning_rate: float | None = None,
        phase_step_scale: float | None = None,
    ) -> dict[str, Any]:
        c = make_compact_single_state_config(
            total_steps=2,
            precision_preset="fp32_verification" if param_dtype != "float64" else "fp64_unit",
            optimizer_id=opt_id,
            optimizer_params=dict(opt_params) if opt_params is not None else {},
        )
        for ph in c["schedule"]["phases"]:
            if phase_learning_rate is None:
                ph.pop("learning_rate", None)
            else:
                ph["learning_rate"] = phase_learning_rate
            if phase_step_scale is not None:
                ph["step_scale"] = phase_step_scale
        c["precision"]["param_dtype"] = param_dtype
        return c

    # 1. Exact default BF16 Adam negative -> CONFIG (exit 2), config.merged, optimizer.params.b2
    c_bf16_adam_def = _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.adam", opt_params={})
    with pytest.raises(HallucinationLabError) as ei:
        resolve_config(config=c_bf16_adam_def, operation="run")
    assert ei.value.diagnostic.code == ErrorCode.CONFIG
    assert ei.value.diagnostic.phase == "config.merged"
    assert ei.value.diagnostic.field == "optimizer.params.b2"

    # 2. Adam boundaries across bfloat16 & float32
    adam_neg_cases = [
        ("bfloat16", {"b1": 0.999, "b2": 0.99}, "optimizer.params.b1"),
        ("bfloat16", {"b1": 0.9, "b2": 1.0 - 2.0**-9}, "optimizer.params.b2"),
        ("bfloat16", {"b1": 0.9, "b2": 0.99, "eps": 1e-41}, "optimizer.params.eps"),
        ("bfloat16", {"b1": 0.9, "b2": 0.99, "norm_seq_grad": True, "grad_norm_eps": 1e-41}, "optimizer.params.grad_norm_eps"),
        ("bfloat16", {"b1": 0.9, "b2": 0.99, "learning_rate": float(np.finfo(np.float32).max)}, "optimizer.params.learning_rate"),
        ("bfloat16", {"b1": 0.9, "b2": 0.99, "weight_decay": 1e40}, "optimizer.params.weight_decay"),
        ("float32", {"b1": 0.9, "b2": 1.0 - 1e-8}, "optimizer.params.b2"),
        ("float32", {"b1": 0.9, "b2": 0.999, "eps": 1e-46}, "optimizer.params.eps"),
        ("float32", {"b1": 0.9, "b2": 0.999, "norm_seq_grad": True, "grad_norm_eps": 1e-46}, "optimizer.params.grad_norm_eps"),
        ("float32", {"b1": 0.9, "b2": 0.999, "learning_rate": 1e40}, "optimizer.params.learning_rate"),
    ]
    for pdtype, params, exp_field in adam_neg_cases:
        with pytest.raises(HallucinationLabError) as ei_a:
            resolve_config(config=_cfg_with(param_dtype=pdtype, opt_id="hallucination_lab.adam", opt_params=params), operation="run")
        assert ei_a.value.diagnostic.code == ErrorCode.CONFIG, f"Failed for {pdtype} {params}"
        assert ei_a.value.diagnostic.phase == "config.merged"
        assert ei_a.value.diagnostic.field == exp_field, f"Expected {exp_field}, got {ei_a.value.diagnostic}"

    # 3. SGD boundaries: momentum [0,1), nesterov effective > 0, active grad_norm_eps, overflow
    sgd_neg_cases = [
        ("bfloat16", {"momentum": 0.999, "nesterov": False}, "optimizer.params.momentum"),
        ("bfloat16", {"momentum": 0.999, "nesterov": True}, "optimizer.params.momentum"),
        ("bfloat16", {"momentum": 1e-45, "nesterov": True}, "optimizer.params.momentum"),
        ("bfloat16", {"nesterov": True}, "optimizer.params.nesterov"),
        ("bfloat16", {"norm_seq_grad": True, "grad_norm_eps": 1e-41}, "optimizer.params.grad_norm_eps"),
        ("bfloat16", {"learning_rate": float(np.finfo(np.float32).max)}, "optimizer.params.learning_rate"),
        ("float32", {"momentum": 1.0 - 1e-8, "nesterov": False}, "optimizer.params.momentum"),
        ("float32", {"momentum": 1e-46, "nesterov": True}, "optimizer.params.momentum"),
        ("float32", {"norm_seq_grad": True, "grad_norm_eps": 1e-46}, "optimizer.params.grad_norm_eps"),
        ("float32", {"weight_decay": 1e40}, "optimizer.params.weight_decay"),
    ]
    for pdtype, params, exp_field in sgd_neg_cases:
        with pytest.raises(HallucinationLabError) as ei_s:
            resolve_config(config=_cfg_with(param_dtype=pdtype, opt_id="hallucination_lab.sgd", opt_params=params), operation="run")
        assert ei_s.value.diagnostic.code == ErrorCode.CONFIG, f"Failed for {pdtype} {params}"
        assert ei_s.value.diagnostic.phase == "config.merged"
        assert ei_s.value.diagnostic.field == exp_field, f"Expected {exp_field}, got {ei_s.value.diagnostic}"

    # 3b. Active phase schedule.phases[0].learning_rate overflow also fails CONFIG
    with pytest.raises(HallucinationLabError) as ei_ph_lr:
        resolve_config(
            config=_cfg_with(
                param_dtype="bfloat16",
                opt_id="hallucination_lab.adam",
                opt_params={"b1": 0.9, "b2": 0.99, "learning_rate": 0.05},
                phase_learning_rate=float(np.finfo(np.float32).max),
            ),
            operation="run",
        )
    assert ei_ph_lr.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_ph_lr.value.diagnostic.phase == "config.merged"
    assert ei_ph_lr.value.diagnostic.field == "schedule.phases[0].learning_rate"

    # 4. Positive controls: valid FP32/FP64/native_af3, valid BF16 SGD & Adam, legal zeros, inactive grad_norm_eps
    pos_cases = [
        make_compact_single_state_config(total_steps=2, precision_preset="native_af3"),
        make_compact_single_state_config(total_steps=2, precision_preset="fp32_verification"),
        _cfg_with(param_dtype="float64", opt_id="hallucination_lab.adam", opt_params={"b2": 1.0 - 1e-12, "eps": 1e-100, "learning_rate": 1e100}),
        _cfg_with(param_dtype="float32", opt_id="hallucination_lab.adam", opt_params={"learning_rate": float(np.finfo(np.float32).max)}),
        _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.adam", opt_params={"b1": 0.9, "b2": 0.99, "eps": 1e-8}),
        _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.adam", opt_params={"b1": 0.0, "b2": 0.0, "eps": 1e-8, "learning_rate": 0.0, "weight_decay": 0.0}),
        _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.adam", opt_params={"b1": 0.9, "b2": 0.99, "norm_seq_grad": False, "grad_norm_eps": 1e-45}),
        _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.sgd", opt_params={}),
        _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.sgd", opt_params={"learning_rate": 0.0, "weight_decay": 0.0, "momentum": 0.0, "nesterov": False}),
        _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.sgd", opt_params={"momentum": 0.9, "nesterov": True}),
        _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.sgd", opt_params={"momentum": 1e-45, "nesterov": False}),
        _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.sgd", opt_params={"norm_seq_grad": False, "grad_norm_eps": 1e-45}),
        # Active-LR semantics positive controls: inactive overridden optimizer.params.learning_rate & compensating eff_lr product
        _cfg_with(
            param_dtype="bfloat16",
            opt_id="hallucination_lab.adam",
            opt_params={"b1": 0.9, "b2": 0.99, "learning_rate": 1e40},
            phase_learning_rate=0.8,
        ),
        _cfg_with(
            param_dtype="bfloat16",
            opt_id="hallucination_lab.adam",
            opt_params={"b1": 0.9, "b2": 0.99, "learning_rate": 1e100},
            phase_learning_rate=None,
            phase_step_scale=1e-100,
        ),
    ]
    for cfg_ok in pos_cases:
        res_ok = resolve_config(config=cfg_ok, operation="run")
        validate_builtin_optimizer_precision(res_ok.effective)

    # 5. score & custom optimizers remain completely unaffected
    res_score = resolve_config(config=c_bf16_adam_def, operation="score")
    assert res_score.precision_policy.param_dtype == "bfloat16"

    c_custom = _cfg_with(param_dtype="bfloat16", opt_id="user.custom_opt", opt_params={"b2": 0.999, "eps": 1e-45})
    res_custom = resolve_config(config=c_custom, operation="run")
    validate_builtin_optimizer_precision(res_custom.effective)

    # 6. Same-stage merged lexicographic ordering with OTHER merged errors + earlier-stage precedence
    #   6a) multiple optimizer.params.* errors -> lexicographically first wins (b1 < b2 < eps < learning_rate)
    with pytest.raises(HallucinationLabError) as ei_m1:
        resolve_config(
            config=_cfg_with(
                param_dtype="bfloat16",
                opt_id="hallucination_lab.adam",
                opt_params={"b1": 0.999, "b2": 0.999, "eps": 1e-41, "learning_rate": 1e40},
            ),
            operation="run",
        )
    assert ei_m1.value.diagnostic.field == "optimizer.params.b1"

    #   6b) "loss" < "optimizer.params.b2"
    c_loss_first = _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.adam", opt_params={})
    c_loss_first.pop("loss")
    with pytest.raises(HallucinationLabError) as ei_m2:
        resolve_config(config=c_loss_first, operation="run")
    assert ei_m2.value.diagnostic.phase == "config.merged"
    assert ei_m2.value.diagnostic.field == "loss"

    #   6c) "optimizer.params.b2" < "problem.states" < "schedule" (genuine Phase 3d merged errors)
    c_opt_before_prob = _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.adam", opt_params={})
    c_opt_before_prob["problem"].pop("states")
    c_opt_before_prob.pop("schedule")
    with pytest.raises(HallucinationLabError) as ei_m3:
        resolve_config(config=c_opt_before_prob, operation="run")
    assert ei_m3.value.diagnostic.phase == "config.merged"
    assert ei_m3.value.diagnostic.field == "optimizer.params.b2"

    #   6d) Earlier Phase 3b (config.base) still beats Phase 3d (config.merged)
    c_base_first = _cfg_with(param_dtype="bfloat16", opt_id="hallucination_lab.adam", opt_params={})
    c_base_first["run"]["root_seed"] = "not_int"
    with pytest.raises(HallucinationLabError) as ei_m4:
        resolve_config(config=c_base_first, operation="run")
    assert ei_m4.value.diagnostic.phase == "config.base"
    assert ei_m4.value.diagnostic.field == "run.root_seed"

    # 7. Standalone public validate_builtin_optimizer_precision(effective_cfg, *, phase=...) parity (for resume/check(resume))
    with pytest.raises(HallucinationLabError) as ei_sa:
        validate_builtin_optimizer_precision(res_score.effective, phase="config.resume")
    assert ei_sa.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_sa.value.diagnostic.phase == "config.resume"
    assert ei_sa.value.diagnostic.field == "optimizer.params.b2"

    # Partial effective_cfg falls back cleanly to schema-derived defaults without duplicating defaults
    with pytest.raises(HallucinationLabError) as ei_part:
        validate_builtin_optimizer_precision(
            {"precision": {"param_dtype": "bfloat16"}, "optimizer": {"id": "hallucination_lab.adam", "params": {}}}
        )
    assert ei_part.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_part.value.diagnostic.field == "optimizer.params.b2"
