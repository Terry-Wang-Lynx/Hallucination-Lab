"""M4 v7 unit & API/CLI regression tests (diagnostics, metadata, locatability, and error ordering).

Self-contained CPU-only tests.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any, Mapping
from unittest import mock

import pytest

import hallucination_lab.api as api
import hallucination_lab.cli as cli
from hallucination_lab.contracts import (
    Diagnostic,
    ErrorCode,
    ExtensionBindings,
    ExtensionIdentity,
    ExtensionRef,
    HallucinationLabError,
    LossMetadata,
    OptimizerMetadata,
    PrecisionPolicy,
    Request,
    RequestStatus,
    RunStatus,
    receipt_to_dict,
    sha256_canonical_json,
)
import hallucination_lab.runtime as runtime
from tests.unit.test_m4_reports_runtime_api_cli import (
    _LoadedParamsOnlyAdapter,
    _example_extensions,
    _make_base_config,
)
from tests.unit.test_m4_repair_v6_runtime import (
    _tree_hashes,
    _write_minimal_toml_config,
)


def _run_cli(
    argv: list[str],
    *,
    extensions: ExtensionBindings | None = None,
    adapter: Any = None,
) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = cli.main(argv, extensions=extensions, adapter=adapter, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _source_root() -> Path:
    return Path(api.__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. M1 §1 DAG (NO runtime -> config/api) & Zero Eager Heavy Imports
# ---------------------------------------------------------------------------

def test_v7_runtime_dag_no_config_import_and_zero_eager_heavy_imports() -> None:
    """runtime.py must never import config or api (top-level or lazy), and imports stay stdlib-light."""
    pkg_dir = Path(api.__file__).resolve().parent
    rt_tree = ast.parse((pkg_dir / "runtime.py").read_text(encoding="utf-8"))
    for node in ast.walk(rt_tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("hallucination_lab.config", "hallucination_lab.api"):
            raise AssertionError(f"runtime.py must not import {node.module}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("hallucination_lab.config", "hallucination_lab.api"):
                    raise AssertionError(f"runtime.py must not import {alias.name}")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(pkg_dir.parent)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, hallucination_lab, hallucination_lab.runtime, hallucination_lab.api, hallucination_lab.cli; "
                "bad = [m for m in ('jax', 'jaxlib', 'numpy', 'ml_dtypes', 'alphafold3') if m in sys.modules]; "
                "assert not bad, f'eager heavy imports: {bad}'; print('LIGHT_OK')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LIGHT_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Invalid op, unknown/mixed inputs, and lexical sort
# ---------------------------------------------------------------------------

def test_v7_astra2_all_eight_ops_invalid_op_unknown_and_mixed_inputs_lexical_sorting(tmp_path: Path) -> None:
    """Audit invalid operation, unknown keys, non-string keys, and encounter-order-independent sorting."""
    # 2a. Invalid operation via api.execute(): truthful 'execute' sentinel, FAILED/USAGE, ZERO echo
    for bad_op in ("/dummy/SECRET_OP", "PLAINSECRET99OP", "", 123, None):
        with pytest.raises(HallucinationLabError) as ei:
            api.execute(Request(operation=bad_op))  # type: ignore[arg-type]
        assert ei.value.diagnostic.code == ErrorCode.USAGE
        assert ei.value.diagnostic.field == "operation"
        assert ei.value.receipt is not None
        assert ei.value.receipt.operation == "execute"
        assert ei.value.receipt.request_status == RequestStatus.FAILED
        dump = json.dumps(receipt_to_dict(ei.value.receipt))
        assert "SECRET_OP" not in dump
        assert "PLAINSECRET99OP" not in dump

    # 2b. Typed entrypoints with invalid op keep their own allowlisted entrypoint name, never echo raw op
    for ep_name, ep_fn in (
        ("status", api.status),
        ("stop", api.stop),
        ("checkpoint", api.checkpoint),
        ("export", api.export),
        ("check", api.check),
        ("score", api.score),
        ("run", api.run),
        ("resume", api.resume),
    ):
        with pytest.raises(HallucinationLabError) as ei_ep:
            ep_fn(Request(operation="/dummy/PLAINSECRET_OP"))
        assert ei_ep.value.diagnostic.code == ErrorCode.USAGE
        assert ei_ep.value.diagnostic.field == "operation"
        assert ei_ep.value.receipt is not None
        assert ei_ep.value.receipt.operation == ep_name
        dump = json.dumps(receipt_to_dict(ei_ep.value.receipt))
        assert "PLAINSECRET_OP" not in dump

    # 2c. Unknown input keys across ALL 8 operations (path-like and plain alphanumeric): safe field 'inputs'
    base_cfg = _make_base_config(steps=1)
    op_reqs = [
        ("status", Request(operation="status", inputs={"/dummy/SECRET_KEY": 1, "run_dir": str(tmp_path)})),
        ("stop", Request(operation="stop", inputs={"PLAINSECRETKEY99": 1, "run_dir": str(tmp_path)})),
        ("checkpoint", Request(operation="checkpoint", inputs={"/dummy/SECRET_KEY": 1, "run_dir": str(tmp_path)})),
        ("export", Request(operation="export", inputs={"PLAINSECRETKEY99": 1, "run_dir": str(tmp_path), "output_dir": str(tmp_path / "out")})),
        ("resume", Request(operation="resume", inputs={"/dummy/SECRET_KEY": 1, "snapshot_ref": str(tmp_path), "output_dir": str(tmp_path / "r")})),
        ("run", Request(operation="run", inputs={"PLAINSECRETKEY99": 1, "output_dir": str(tmp_path / "u")}, config=base_cfg)),
        ("score", Request(operation="score", inputs={"/dummy/SECRET_KEY": 1, "candidate": {"var_seqs": {"binder": "AAAA"}}}, config=base_cfg)),
        ("check", Request(operation="check", inputs={"target_operation": "status", "PLAINSECRETKEY99": 1, "run_dir": str(tmp_path)})),
    ]
    for op_name, req in op_reqs:
        with pytest.raises(HallucinationLabError) as ei_unk:
            api.execute(req)
        assert ei_unk.value.diagnostic.code == ErrorCode.USAGE, op_name
        assert ei_unk.value.diagnostic.field == "inputs", op_name
        dump = json.dumps(receipt_to_dict(ei_unk.value.receipt))
        assert "SECRET_KEY" not in dump and "PLAINSECRETKEY99" not in dump, op_name

    # 2d. Non-string mixed keys -> USAGE (never TypeError -> INTERNAL), never calls repr/str
    class _ForbiddenReprKey:
        def __repr__(self) -> str:
            raise AssertionError("__repr__ must never be called on non-string input keys")

        def __str__(self) -> str:
            raise AssertionError("__str__ must never be called on non-string input keys")

    for bad_inputs in (
        {1: 1, "a": 2},
        {_ForbiddenReprKey(): 1, "run_dir": str(tmp_path)},
    ):
        with pytest.raises(HallucinationLabError) as ei_mix:
            api.execute(Request(operation="stop", inputs=bad_inputs))  # type: ignore[arg-type]
        assert ei_mix.value.diagnostic.code == ErrorCode.USAGE
        assert ei_mix.value.diagnostic.field == "inputs"
        assert "strings" in ei_mix.value.diagnostic.message

    # 2e. Internal raw lexical sort vs safe display across BOTH encounter orders
    # 'inputs.aaa_PLAINSECRET' < 'inputs.run_dir' -> unknown wins regardless of encounter order!
    for inputs_a in (
        {"aaa_PLAINSECRET": 1, "run_dir": ""},
        {"run_dir": "", "aaa_PLAINSECRET": 1},
    ):
        with pytest.raises(HallucinationLabError) as ei_a:
            api.status(Request(operation="status", inputs=inputs_a))
        assert ei_a.value.diagnostic.code == ErrorCode.USAGE
        assert ei_a.value.diagnostic.field == "inputs"
        assert "Unsupported input field" in ei_a.value.diagnostic.message
        assert "PLAINSECRET" not in ei_a.value.diagnostic.message

    # 'inputs.run_dir' < 'inputs.zzz_PLAINSECRET' -> known 'inputs.run_dir' wins regardless of encounter order!
    for inputs_z in (
        {"zzz_PLAINSECRET": 1, "run_dir": ""},
        {"run_dir": "", "zzz_PLAINSECRET": 1},
    ):
        with pytest.raises(HallucinationLabError) as ei_z:
            api.status(Request(operation="status", inputs=inputs_z))
        assert ei_z.value.diagnostic.code == ErrorCode.USAGE
        assert ei_z.value.diagnostic.field == "inputs.run_dir"
        assert "PLAINSECRET" not in ei_z.value.diagnostic.message


# ---------------------------------------------------------------------------
# 3. Candidate sequences, unknown var keys, and invalid AA chars (API & CLI)
# ---------------------------------------------------------------------------

def test_v7_astra2_candidate_sequences_keys_and_aa_chars_safe_api_and_cli(tmp_path: Path) -> None:
    """Candidate diagnostics never echo raw sequences, unknown variable keys, or invalid AA chars."""
    cfg = _make_base_config(steps=1)
    toml_path = _write_minimal_toml_config(tmp_path / "score_cfg.toml", cfg)
    adapter = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.native_af3())

    cases = [
        ("binder=/dummy/SECRET_SEQ", "SECRET_SEQ"),
        ("binder=PLAINSECRETSEQ", "PLAINSECRETSEQ"),
        ("/dummy/SECRET_VAR=AAAA", "SECRET_VAR"),
        ("PLAINSECRETVAR=AAAA", "PLAINSECRETVAR"),
        ("binder=12_Z", "12_Z"),
    ]
    for var_arg, secret_tok in cases:
        rc, out, err = _run_cli(
            ["check", "--operation", "score", "--config", str(toml_path), "--var-seq", var_arg],
            extensions=_example_extensions(),
            adapter=adapter,
        )
        assert rc == 4 and out == ""
        doc = json.loads(err)
        assert doc["error"]["code"] == "CONTRACT"
        assert doc["error"]["field"] == "var_seqs"
        assert secret_tok not in err
        assert "/dummy/" not in err
        if secret_tok == "12_Z":
            assert "'1'" not in doc["error"]["message"] and "'_'" not in doc["error"]["message"]

        # Python API parity
        k, v = var_arg.split("=", 1)
        with pytest.raises(HallucinationLabError) as ei:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "score", "candidate": {"var_seqs": {k: v}}},
                    config=copy.deepcopy(cfg),
                ),
                extensions=_example_extensions(),
                adapter=adapter,
            )
        assert ei.value.diagnostic.code == ErrorCode.CONTRACT
        assert ei.value.diagnostic.field == "var_seqs"
        assert secret_tok not in json.dumps(receipt_to_dict(ei.value.receipt))


# ---------------------------------------------------------------------------
# 4. Relayed exceptions, plain-alnum secrets, and no diagnostic provenance laundering
# ---------------------------------------------------------------------------

def test_v7_astra2_relayed_exceptions_plain_alnum_secrets_no_laundering_and_cause_chain(tmp_path: Path) -> None:
    """Untrusted relayed errors strip plain alphanumeric secrets in phase/field/message/related_ids
    while preserving ErrorCode, private __cause__, and exact known config schema locations."""
    cfg = _make_base_config(steps=1)
    adapter = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.native_af3())

    foreign_exc = HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONTRACT,
            phase="api.PLAINSECRETPHASE",
            field="inputs/PLAINSECRETBLOB.npz",
            impact="PLAINSECRETIMPACT99 /home/private/path",
            message="PLAINSECRETMSG99 token=ALPHA999",
            related_ids={
                "run_id": "PLAINSECRETRUNID",
                "signal": "PLAINSECRETSIG",
                "reason": "PLAINSECRETREASON",
                "snapshot_id": "PLAINSECRETSNAP",
                "custom": "PLAINSECRETVAL",
            },
        )
    )

    with mock.patch.object(api, "_build_problem_input_spec", side_effect=foreign_exc):
        with pytest.raises(HallucinationLabError) as ei:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg)),
                extensions=_example_extensions(),
                adapter=adapter,
            )
    diag = ei.value.diagnostic
    assert diag.code == ErrorCode.CONTRACT
    assert diag.phase == "api.check"  # exact-phase check rejects 'api.PLAINSECRETPHASE'
    assert diag.field == "inputs"  # inputs/<anything> truncated to 'inputs'
    assert dict(diag.related_ids) == {}  # all untrusted plain-alphanumeric IDs dropped!
    assert ei.value.receipt is not None and ei.value.receipt.run_id is None
    serialized = json.dumps(receipt_to_dict(ei.value.receipt))
    for secret in (
        "PLAINSECRETPHASE",
        "PLAINSECRETBLOB",
        "PLAINSECRETIMPACT99",
        "PLAINSECRETMSG99",
        "ALPHA999",
        "PLAINSECRETRUNID",
        "PLAINSECRETSIG",
        "PLAINSECRETREASON",
        "PLAINSECRETSNAP",
        "PLAINSECRETVAL",
        "/home/private/path",
    ):
        assert secret not in serialized
    # Private Python cause chain preserved for developer debugging
    assert ei.value.__cause__ is foreign_exc

    # No provenance laundering: trusted M4 wrapper copying foreign Diagnostic without sanitizing
    def _launder_attempt() -> None:
        try:
            raise foreign_exc
        except HallucinationLabError as inner:
            raise HallucinationLabError(inner.diagnostic) from inner

    # Even if an exception was re-raised via a trusted module frame, cause chain exposes untrusted origin!
    try:
        _launder_attempt()
    except HallucinationLabError as laundered:
        assert runtime.is_trusted_m4_exception(laundered) is False

    # Idempotency of sanitize_public_diagnostic
    once = runtime.sanitize_public_diagnostic(
        foreign_exc.diagnostic,
        source_trusted=False,
        default_phase="api.check",
    )
    twice = runtime.sanitize_public_diagnostic(
        once,
        source_trusted=False,
        default_phase="api.check",
    )
    assert once == twice

    # Normal known config schema errors STILL retain exact field and clear static message!
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["model"]["num_msa"] = -5
    with pytest.raises(HallucinationLabError) as ei_cfg:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=bad_cfg),
            extensions=_example_extensions(),
            adapter=adapter,
        )
    assert ei_cfg.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_cfg.value.diagnostic.field == "model.num_msa"
    assert "model.num_msa" in ei_cfg.value.diagnostic.message


# ---------------------------------------------------------------------------
# 5. Embedded diagnostics in successful status / stop / check(status) / check(stop)
# ---------------------------------------------------------------------------

def test_v7_astra2_embedded_diagnostics_in_successful_status_stop_and_check(tmp_path: Path) -> None:
    """Real failed run persists safe diagnostic AND tampered on-disk failed manifest leaks nothing in status/stop/check."""
    # 5a. Real failed run where a custom Loss raises a HallucinationLabError full of plain & path secrets
    class _SecretLeakyLoss:
        metadata = LossMetadata(
            loss_id="test.leaky_loss",
            loss_version="1.0.0",
            params={"w": 1.0},
            term_descriptions={"total": "test"},
            direction="minimize",
            comparability_scope="test.leaky",
        )

        def compute(self, loss_input: Any) -> Any:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase="api.PLAINSECRETPHASE",
                    field="states.PLAINSECRETSTATE",
                    impact="PLAINSECRETIMPACT",
                    message="SECRET_TOKEN_XYZ /home/private/secret.txt",
                    related_ids={"run_id": "PLAINFAKERUNID", "reason": "PLAINFAKEREASON", "tok": "PLAINSECRETTOK"},
                )
            )

    cfg = _make_base_config(steps=1)
    cfg["loss"] = {
        "id": "test.leaky_loss",
        "version": "1.0.0",
        "params": {"w": 1.0},
        "direction": "minimize",
        "comparability_scope": "test.leaky",
    }
    run_dir = tmp_path / "failed_secret_run"
    adapter = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.native_af3())

    with pytest.raises(HallucinationLabError) as ei_run:
        api.run(
            Request(operation="run", inputs={"output_dir": str(run_dir)}, config=cfg),
            extensions=ExtensionBindings(opt_loss=_SecretLeakyLoss()),
            adapter=adapter,
        )
    assert ei_run.value.diagnostic.code == ErrorCode.EXECUTION
    assert ei_run.value.receipt is not None
    assert ei_run.value.receipt.run_status == RunStatus.FAILED
    run_id = ei_run.value.receipt.run_id
    assert isinstance(run_id, str) and run_id.startswith("run-")
    assert ei_run.value.diagnostic.related_ids.get("run_id") == run_id

    # Verify zero secret leakage in error receipt, persisted manifest on disk, status, stop, check(status), check(stop)!
    err_json = json.dumps(receipt_to_dict(ei_run.value.receipt))
    st_rec = api.status(Request(operation="status", inputs={"run_dir": str(run_dir)}))
    assert st_rec.request_status == RequestStatus.DONE and st_rec.run_status == RunStatus.FAILED
    assert st_rec.payload is not None and st_rec.payload["diagnostic"] is not None
    assert st_rec.payload["diagnostic"]["code"] == "EXECUTION"
    assert st_rec.payload["diagnostic"]["related_ids"].get("run_id") == run_id
    st_json = json.dumps(receipt_to_dict(st_rec))

    stop_rec = api.stop(Request(operation="stop", inputs={"run_dir": str(run_dir)}))
    assert stop_rec.request_status == RequestStatus.DONE and stop_rec.run_status == RunStatus.FAILED
    stop_json = json.dumps(receipt_to_dict(stop_rec))

    ck_st = api.check(Request(operation="check", inputs={"target_operation": "status", "run_dir": str(run_dir)}))
    ck_sp = api.check(Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(run_dir)}))
    ck_json = json.dumps(receipt_to_dict(ck_st)) + json.dumps(receipt_to_dict(ck_sp))

    ptr = json.loads((run_dir / "current.json").read_text(encoding="utf-8"))
    disk_manifest_txt = (run_dir / ptr["manifest_relpath"]).read_text(encoding="utf-8")

    for blob in (err_json, st_json, stop_json, ck_json, disk_manifest_txt):
        for secret in (
            "PLAINSECRETPHASE",
            "PLAINSECRETSTATE",
            "PLAINSECRETIMPACT",
            "SECRET_TOKEN_XYZ",
            "/home/private/secret.txt",
            "PLAINFAKERUNID",
            "PLAINFAKEREASON",
            "PLAINSECRETTOK",
        ):
            assert secret not in blob

    # 5b. Hand-sealed on-disk FAILED manifest with unsanitized diagnostic/stop_reason/notes -> status & check(stop) STILL leak nothing!
    tampered_dir = tmp_path / "legacy_unsanitized_failed"
    import shutil
    shutil.copytree(run_dir, tampered_dir)
    t_ptr = json.loads((tampered_dir / "current.json").read_text(encoding="utf-8"))
    t_mpath = tampered_dir / t_ptr["manifest_relpath"]
    t_man = json.loads(t_mpath.read_text(encoding="utf-8"))
    t_man["diagnostic"] = {
        "code": "EXECUTION",
        "phase": "runtime.PLAINSECRETLEGACYPHASE",
        "field": "inputs/PLAINSECRETLEGACY.npz",
        "impact": "LEGACYSECRETIMPACT",
        "message": "LEGACYSECRETMSG /etc/shadow",
        "related_ids": {"run_id": "WRONGPLAINRUNID", "signal": "WRONGPLAINSIG", "extra": "LEGACYEXTRATOK"},
    }
    t_man["results_status_note"] = "LEGACYSECRETNOTE"
    t_man["non_resumable_reasons"] = ["LEGACYSECRETREASON"]
    t_bytes = (json.dumps(t_man, sort_keys=True, indent=2) + "\n").encode("utf-8")
    t_mpath.write_bytes(t_bytes)
    t_ptr["manifest_sha256"] = hashlib.sha256(t_bytes).hexdigest()
    (tampered_dir / "current.json").write_text(json.dumps(t_ptr, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    st_t = api.status(Request(operation="status", inputs={"run_dir": str(tampered_dir)}))
    ck_t = api.check(Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(tampered_dir)}))
    assert st_t.payload["diagnostic"]["code"] == "EXECUTION"
    assert st_t.payload["diagnostic"]["field"] == "inputs"
    assert st_t.payload["diagnostic"]["related_ids"] == {}
    t_dump = json.dumps(receipt_to_dict(st_t)) + json.dumps(receipt_to_dict(ck_t))
    for secret in (
        "PLAINSECRETLEGACYPHASE",
        "PLAINSECRETLEGACY",
        "LEGACYSECRETIMPACT",
        "LEGACYSECRETMSG",
        "/etc/shadow",
        "WRONGPLAINRUNID",
        "WRONGPLAINSIG",
        "LEGACYEXTRATOK",
        "LEGACYSECRETNOTE",
        "LEGACYSECRETREASON",
    ):
        assert secret not in t_dump


# ---------------------------------------------------------------------------
# 6. Incomplete COMPLETED manifest rejected INTEGRITY across status/stop/check/export
# ---------------------------------------------------------------------------

def test_v7_astra1_incomplete_completed_manifest_rejected_integrity_api_and_cli(tmp_path: Path) -> None:
    """Valid pointer+hash COMPLETED manifest with 0 commits/null final & best MUST fail INTEGRITY (4)."""
    rdir = tmp_path / "forged_complete"
    (rdir / "revisions").mkdir(parents=True)
    m = {
        "version": 1,
        "run_id": "run_forged0001",
        "run_status": "COMPLETED",
        "revision": 1,
        "artifacts": {"static_files": {}, "commits": [], "opt_steps": [], "distograms": {}, "snapshots": []},
    }
    m_bytes = json.dumps(m).encode("utf-8")
    p = {
        "version": 1,
        "run_id": "run_forged0001",
        "revision": 1,
        "run_status": "COMPLETED",
        "manifest_relpath": "revisions/manifest_r000001.json",
        "manifest_sha256": hashlib.sha256(m_bytes).hexdigest(),
    }
    (rdir / "revisions/manifest_r000001.json").write_bytes(m_bytes)
    (rdir / "current.json").write_bytes(json.dumps(p).encode("utf-8"))
    before = _tree_hashes(rdir)

    for req in (
        Request(operation="status", inputs={"run_dir": str(rdir)}),
        Request(operation="stop", inputs={"run_dir": str(rdir)}),
        Request(operation="check", inputs={"target_operation": "status", "run_dir": str(rdir)}),
        Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(rdir)}),
        Request(operation="export", inputs={"run_dir": str(rdir), "output_dir": str(tmp_path / "exp")}),
        Request(operation="check", inputs={"target_operation": "export", "run_dir": str(rdir)}),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            api.execute(req)
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY, req.operation

    for argv in (
        ["status", "--run-dir", str(rdir)],
        ["stop", "--run-dir", str(rdir)],
        ["check", "--operation", "stop", "--run-dir", str(rdir)],
    ):
        rc, out, err = _run_cli(argv)
        assert rc == 4 and out == ""
        assert json.loads(err)["error"]["code"] == "INTEGRITY"

    assert _tree_hashes(rdir) == before


# ---------------------------------------------------------------------------
# 7. __main__/stdin locatability, typed param identity (True vs 1), and strict metadata
# ---------------------------------------------------------------------------

def test_v7_astra4_main_stdin_locatability_typed_param_identity_and_metadata_strictness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """__main__ & spec-less refs are in-process-only; True != 1 in param identity; bool state_version rejected."""
    import hallucination_lab.config as cfg_mod

    class _MainLoss:
        metadata = LossMetadata(
            loss_id="z.main",
            loss_version="1.0.0",
            params={"flag": True, "nested": {"count": 1}},
            direction="minimize",
            comparability_scope="z.scope",
            term_descriptions={"t": "term"},
        )

        def compute(self, loss_input: Any) -> Any:
            raise AssertionError("not executed")

    class _MainOpt:
        metadata = OptimizerMetadata(
            optimizer_id="x.main",
            optimizer_version="1.0.0",
            params={"scale": 1},
            state_version=1,
            restore_compatibility="x.main.v1",
        )

        def init(self, *a: Any, **kw: Any) -> Any:
            raise AssertionError

        def step(self, *a: Any, **kw: Any) -> Any:
            raise AssertionError

        def serialize_state(self, *a: Any, **kw: Any) -> Any:
            raise AssertionError

        def deserialize_state(self, *a: Any, **kw: Any) -> Any:
            raise AssertionError

    main_mod = sys.modules["__main__"]
    monkeypatch.setattr(main_mod, "_v7_test_main_loss", _MainLoss(), raising=False)
    monkeypatch.setattr(main_mod, "_v7_test_main_opt", _MainOpt(), raising=False)

    cfg = _make_base_config(steps=1)
    cfg["loss"] = {
        "id": "z.main",
        "version": "1.0.0",
        "params": {"flag": True, "nested": {"count": 1}},
        "direction": "minimize",
        "comparability_scope": "z.scope",
    }
    cfg["optimizer"] = {
        "id": "x.main",
        "version": "1.0.0",
        "params": {"scale": 1},
        "state_version": 1,
        "restore_compatibility": "x.main.v1",
    }
    eff = cfg_mod.resolve_config(config=cfg, operation="run").effective

    # 7a. __main__ ref with require_cross_process_locatable=False -> marked non-resumable, locator=None
    _, _, _, ext_ids, resumable, reasons = api._resolve_extensions(
        effective_cfg=eff,
        inputs={"loss_impl": "__main__:_v7_test_main_loss", "optimizer_impl": "__main__:_v7_test_main_opt"},
        bindings=None,
        need_opt_loss=True,
        need_optimizer=True,
        require_cross_process_locatable=False,
    )
    assert resumable is False
    assert len(reasons) >= 2
    for role in ("opt_loss", "eval_loss", "optimizer"):
        assert ext_ids[role].cross_process_locatable is False
        assert ext_ids[role].locator is None

    # 7b. __main__ ref with require_cross_process_locatable=True (resume) -> CONTRACT error!
    with pytest.raises(HallucinationLabError) as ei_main_res:
        api._resolve_extensions(
            effective_cfg=eff,
            inputs={"loss_impl": "__main__:_v7_test_main_loss", "optimizer_impl": "__main__:_v7_test_main_opt"},
            bindings=None,
            need_opt_loss=True,
            need_optimizer=True,
            require_cross_process_locatable=True,
        )
    assert ei_main_res.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_main_res.value.diagnostic.field == "extensions.opt_loss"

    # 7c. Spec-less dynamically injected sys.modules entry -> ALSO in-process-only!
    dyn_mod = types.ModuleType("_v7_ephemeral_mem_mod")
    dyn_mod._loss = _MainLoss()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_v7_ephemeral_mem_mod", dyn_mod)
    with pytest.raises(HallucinationLabError) as ei_dyn:
        api._resolve_extensions(
            effective_cfg=eff,
            inputs={"loss_impl": "_v7_ephemeral_mem_mod:_loss", "optimizer_impl": "__main__:_v7_test_main_opt"},
            bindings=None,
            need_opt_loss=True,
            need_optimizer=True,
            require_cross_process_locatable=True,
        )
    assert ei_dyn.value.diagnostic.code == ErrorCode.CONTRACT

    # 7d. Typed parameter identity: config {"flag": 1} vs LossMetadata {"flag": True} MUST fail!
    cfg_int_flag = copy.deepcopy(cfg)
    cfg_int_flag["loss"]["params"] = {"flag": 1, "nested": {"count": 1}}
    eff_int_flag = cfg_mod.resolve_config(config=cfg_int_flag, operation="run").effective
    with pytest.raises(HallucinationLabError) as ei_bool_loss:
        api._resolve_extensions(
            effective_cfg=eff_int_flag,
            inputs={"loss_impl": "__main__:_v7_test_main_loss", "optimizer_impl": "__main__:_v7_test_main_opt"},
            bindings=None,
            need_opt_loss=True,
            need_optimizer=True,
            require_cross_process_locatable=False,
        )
    assert ei_bool_loss.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_bool_loss.value.diagnostic.field == "loss.params"

    # Same for optimizer params: config {"scale": True} vs OptimizerMetadata {"scale": 1} MUST fail!
    cfg_bool_opt = copy.deepcopy(cfg)
    cfg_bool_opt["optimizer"]["params"] = {"scale": True}
    eff_bool_opt = cfg_mod.resolve_config(config=cfg_bool_opt, operation="run").effective
    with pytest.raises(HallucinationLabError) as ei_bool_opt:
        api._resolve_extensions(
            effective_cfg=eff_bool_opt,
            inputs={"loss_impl": "__main__:_v7_test_main_loss", "optimizer_impl": "__main__:_v7_test_main_opt"},
            bindings=None,
            need_opt_loss=True,
            need_optimizer=True,
            require_cross_process_locatable=False,
        )
    assert ei_bool_opt.value.diagnostic.code == ErrorCode.CONTRACT
    assert ei_bool_opt.value.diagnostic.field == "optimizer.params"

    # Distinct identity_digest for True vs 1
    id_true = ExtensionIdentity(
        role="eval_loss",
        extension_id="z.main",
        extension_version="1.0.0",
        params={"flag": True},
        cross_process_locatable=False,
        locator=None,
        direction="minimize",
        comparability_scope="z.scope",
        term_descriptions={"t": "term"},
    )
    id_one = ExtensionIdentity(
        role="eval_loss",
        extension_id="z.main",
        extension_version="1.0.0",
        params={"flag": 1},
        cross_process_locatable=False,
        locator=None,
        direction="minimize",
        comparability_scope="z.scope",
        term_descriptions={"t": "term"},
    )
    assert id_true.identity_digest != id_one.identity_digest

    # 7e. Strict metadata: OptimizerMetadata rejects state_version=True and blank restore_compatibility
    with pytest.raises((TypeError, ValueError)):
        OptimizerMetadata(
            optimizer_id="x",
            optimizer_version="1",
            params={},
            state_version=True,  # type: ignore[arg-type]
            restore_compatibility="ok",
        )
    with pytest.raises((TypeError, ValueError)):
        OptimizerMetadata(
            optimizer_id="x",
            optimizer_version="1",
            params={},
            state_version=1,
            restore_compatibility="   ",
        )

    # 7f. runtime._verify_compatibility_dict rejects True vs 1 in saved vs active extension params & __main__ locator
    compat_base = {
        "schema_version": 1,
        "package_version": "0.1.0",
        "code_digest": "d" * 64,
        "config_digest": "a" * 64,
        "problem_digest": "b" * 64,
        "space_digest": "1" * 64,
        "alphabet_digest": "2" * 64,
        "precision_policy_digest": "f" * 64,
        "eval_protocol_digest": "c" * 64,
        "schedule_spec_digest": "e" * 64,
        "total_steps": 2,
        "root_seed": 0,
        "eval_seed": 0,
        "model": {"backend": "af3", "model_name": "af3", "model_digest": "m1", "weights_digest": "w1"},
        "environment": {
            "python_major_minor": "3.12",
            "jax_version": "0.5.0",
            "numpy_version": "2.4.1",
            "jax_enable_x64": False,
            "device_platform": "cpu",
        },
        "extensions": {
            "optimizer": {
                "role": "optimizer",
                "id": "x.opt",
                "extension_version": "1.0.0",
                "params": {"flag": True},
                "cross_process_locatable": True,
                "locator": "examples.m4_custom_extensions:build_clipped_rmsprop",
                "direction": None,
                "comparability_scope": None,
                "term_descriptions": None,
                "state_version": 1,
                "restore_compatibility": "v1",
                "identity_digest": "1" * 64,
            }
        },
    }
    # First confirm complete valid baseline passes unchanged!
    runtime._verify_compatibility_dict(compat_base, copy.deepcopy(compat_base))

    compat_active = copy.deepcopy(compat_base)
    compat_active["extensions"]["optimizer"]["params"] = {"flag": 1}
    with pytest.raises(HallucinationLabError) as ei_rc:
        runtime._verify_compatibility_dict(compat_base, compat_active)
    assert ei_rc.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_rc.value.diagnostic.field == "snapshot.compatibility.extensions.optimizer.params"

    compat_main = copy.deepcopy(compat_base)
    compat_main["extensions"]["optimizer"]["locator"] = "__main__:local_opt"
    with pytest.raises(HallucinationLabError) as ei_rm:
        runtime._verify_compatibility_dict(compat_main, compat_base)
    assert ei_rm.value.diagnostic.code == ErrorCode.CONTRACT


# ---------------------------------------------------------------------------
# 8. Real custom Loss & Optimizer with deeply nested JSON params through run/checkpoint/resume
# ---------------------------------------------------------------------------

def test_v7_astra3_nested_json_params_real_custom_loss_and_optimizer_run_checkpoint_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real importable custom Loss and Optimizer with nested finite JSON params round-trip run/checkpoint/resume."""
    ext_mod_file = tmp_path / "v7_nested_ext_mod.py"
    ext_mod_file.write_text(
        '''
from __future__ import annotations
from typing import Any, Mapping
import jax.numpy as jnp
from hallucination_lab.contracts import LossInput, LossMetadata, LossOutput, OptimizerMetadata, OptimizerState


class NestedCustomLoss:
    def __init__(self, *, inner: Mapping[str, Any], items: list[Any]) -> None:
        self._weight = float(inner["scale"])
        self.metadata = LossMetadata(
            loss_id="v7.nested_loss",
            loss_version="1.0.0",
            params={"inner": dict(inner), "items": list(items)},
            term_descriptions={"nested": "Nested param test loss"},
            direction="minimize",
            comparability_scope="v7.nested_loss.scope",
        )

    def compute(self, loss_input: LossInput) -> LossOutput:
        vals = [jnp.mean(sv.distogram.contact_probs) for sv in loss_input.states.values()]
        total = self._weight * sum(vals)
        return LossOutput(total_loss=total, terms={"nested": total}, metadata=self.metadata)


class NestedCustomOptimizer:
    def __init__(self, *, learning_rate: float, meta_cfg: Mapping[str, Any]) -> None:
        self._lr = float(learning_rate)
        self.metadata = OptimizerMetadata(
            optimizer_id="v7.nested_opt",
            optimizer_version="1.0.0",
            state_version=1,
            params={"learning_rate": learning_rate, "meta_cfg": dict(meta_cfg)},
            restore_compatibility="v7.nested_opt.v1",
        )

    def init(self, design_vars: Any, design_space: Any, precision_policy: Any) -> OptimizerState:
        return OptimizerState(
            optimizer_id=self.metadata.optimizer_id,
            optimizer_version=self.metadata.optimizer_version,
            state_version=1,
            step=0,
            payload={"acc": {k: jnp.zeros_like(v) for k, v in design_vars.items()}},
        )

    def step(
        self,
        design_vars: Any,
        grads: Any,
        state: OptimizerState,
        sched_opt_params: Mapping[str, Any],
        rng_key: Any,
        obs: Any = None,
    ) -> tuple[Any, OptimizerState, Mapping[str, Any]]:
        new_vars = {k: v - self._lr * grads[k] for k, v in design_vars.items()}
        new_acc = {k: state.payload["acc"][k] + grads[k] for k in design_vars}
        new_state = OptimizerState(
            optimizer_id=state.optimizer_id,
            optimizer_version=state.optimizer_version,
            state_version=state.state_version,
            step=state.step + 1,
            payload={"acc": new_acc},
        )
        return new_vars, new_state, {"lr": jnp.asarray(self._lr, dtype=jnp.float32)}

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        return {
            "optimizer_id": state.optimizer_id,
            "optimizer_version": state.optimizer_version,
            "state_version": state.state_version,
            "step": state.step,
            "acc": dict(state.payload["acc"]),
        }

    def deserialize_state(self, host_payload: Mapping[str, Any], design_space: Any, precision_policy: Any) -> OptimizerState:
        dt = jnp.float64 if precision_policy.param_dtype == "float64" else jnp.float32
        return OptimizerState(
            optimizer_id=str(host_payload["optimizer_id"]),
            optimizer_version=str(host_payload["optimizer_version"]),
            state_version=int(host_payload["state_version"]),
            step=int(host_payload["step"]),
            payload={"acc": {k: jnp.asarray(host_payload["acc"][k], dtype=dt) for k in design_space.vars}},
        )
''',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "v7_nested_ext_mod", raising=False)

    cfg = _make_base_config(steps=2)
    cfg["loss"] = {
        "id": "v7.nested_loss",
        "version": "1.0.0",
        "params": {"inner": {"k": 1, "scale": 0.5, "flag": True}, "items": [{"a": False}, None, "ok"]},
        "direction": "minimize",
        "comparability_scope": "v7.nested_loss.scope",
    }
    cfg["optimizer"] = {
        "id": "v7.nested_opt",
        "version": "1.0.0",
        "params": {"learning_rate": 0.05, "meta_cfg": {"nested": {"enabled": True}, "tags": ["a", "b"]}},
        "state_version": 1,
        "restore_compatibility": "v7.nested_opt.v1",
    }
    ext_bindings = ExtensionBindings(
        opt_loss=ExtensionRef("v7_nested_ext_mod:NestedCustomLoss"),
        optimizer=ExtensionRef("v7_nested_ext_mod:NestedCustomOptimizer"),
    )
    adapter = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.native_af3())

    # 1. check(run) passes and reports resumable=True
    ck = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=copy.deepcopy(cfg)),
        extensions=ext_bindings,
        adapter=adapter,
    )
    assert ck.payload is not None and ck.payload["ok"] is True and ck.payload["resumable"] is True

    # 2. run + checkpoint + stop at commit 0
    parent_dir = tmp_path / "nested_parent"
    orig_on_commit = runtime.RuntimeLoopHooks.on_commit

    def _cp_stop(self: Any, loop_state: Any, *args: Any, **kwargs: Any) -> None:
        orig_on_commit(self, loop_state, *args, **kwargs)
        if self.store.run_dir == parent_dir.resolve() and int(loop_state.commit_seq) == 0:
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(parent_dir)}))
            api.stop(Request(operation="stop", inputs={"run_dir": str(parent_dir)}))

    monkeypatch.setattr(runtime.RuntimeLoopHooks, "on_commit", _cp_stop)
    r_parent = api.run(
        Request(operation="run", inputs={"output_dir": str(parent_dir)}, config=copy.deepcopy(cfg)),
        extensions=ext_bindings,
        adapter=adapter,
    )
    assert r_parent.run_status == RunStatus.STOPPED
    snap_id = r_parent.payload["snapshots"][0]["snapshot_id"]

    # 3. resume completes cleanly with same nested custom Loss & Optimizer
    child_dir = tmp_path / "nested_child"
    r_child = api.resume(
        Request(
            operation="resume",
            inputs={"run_dir": str(parent_dir), "snapshot_id": snap_id, "output_dir": str(child_dir)},
        ),
        extensions=ext_bindings,
        adapter=adapter,
    )
    assert r_child.run_status == RunStatus.COMPLETED


# ---------------------------------------------------------------------------
# 9. Request.version after config decode/syntax & score candidate CONFIG before CONTRACT
# ---------------------------------------------------------------------------

def test_v7_astra5_request_version_order_and_neon_p2_2_score_candidate_config_before_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """READ -> decode -> syntax -> version -> base/overrides/merged -> candidate structure -> prepare_problem CONTRACT."""
    bad_utf8 = tmp_path / "bad_utf8.toml"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    bad_toml = tmp_path / "bad_syntax.toml"
    bad_toml.write_text("this is not valid toml ===\n", encoding="utf-8")
    valid_cfg = _make_base_config(steps=1)
    valid_toml = _write_minimal_toml_config(tmp_path / "valid.toml", valid_cfg)

    # 9a. Request.version=2 + invalid UTF-8 config_path -> config.decode beats config.version!
    for req in (
        Request(operation="check", version=2, inputs={"target_operation": "run", "config_path": str(bad_utf8)}),
        Request(operation="run", version=2, inputs={"output_dir": str(tmp_path / "o1"), "config_path": str(bad_utf8)}),
        Request(operation="check", version=2, inputs={"target_operation": "score", "config_path": str(bad_utf8)}),
        Request(operation="score", version=2, inputs={"config_path": str(bad_utf8)}),
    ):
        with pytest.raises(HallucinationLabError) as ei_dec:
            api.execute(req)
        assert ei_dec.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_dec.value.diagnostic.phase == "config.decode"
        assert ei_dec.value.diagnostic.field in ("config_path", "inputs.config_path")

    # 9b. Request.version=2 + invalid TOML syntax config_path -> config.syntax beats config.version!
    for req in (
        Request(operation="check", version=2, inputs={"target_operation": "run", "config_path": str(bad_toml)}),
        Request(operation="run", version=2, inputs={"output_dir": str(tmp_path / "o2"), "config_path": str(bad_toml)}),
        Request(operation="check", version=2, inputs={"target_operation": "score", "config_path": str(bad_toml)}),
        Request(operation="score", version=2, inputs={"config_path": str(bad_toml)}),
    ):
        with pytest.raises(HallucinationLabError) as ei_syn:
            api.execute(req)
        assert ei_syn.value.diagnostic.code == ErrorCode.CONFIG
        assert ei_syn.value.diagnostic.phase == "config.syntax"
        assert ei_syn.value.diagnostic.field in ("config_path", "inputs.config_path")

    # 9c. Valid TOML + Request.version=2 -> config.version!
    with pytest.raises(HallucinationLabError) as ei_ver:
        api.check(Request(operation="check", version=2, inputs={"target_operation": "run", "config_path": str(valid_toml)}))
    assert ei_ver.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_ver.value.diagnostic.phase == "config.version"
    assert ei_ver.value.diagnostic.field == "version"

    # 9d. Score with candidate_path + config_path: decode > syntax > version, lexical candidate_path < config_path
    bad_cand_json = tmp_path / "bad_cand.json"
    bad_cand_json.write_text("{not valid json", encoding="utf-8")
    # bad candidate JSON syntax + bad config UTF-8 decode -> config.decode on inputs.config_path wins!
    with pytest.raises(HallucinationLabError) as ei_cd:
        api.check(
            Request(
                operation="check",
                version=2,
                inputs={"target_operation": "score", "candidate_path": str(bad_cand_json), "config_path": str(bad_utf8)},
            )
        )
    assert ei_cd.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_cd.value.diagnostic.phase == "config.decode"
    assert ei_cd.value.diagnostic.field == "inputs.config_path"

    # bad candidate JSON syntax + bad config TOML syntax -> inputs.candidate_path < inputs.config_path wins!
    with pytest.raises(HallucinationLabError) as ei_cs:
        api.check(
            Request(
                operation="check",
                version=2,
                inputs={"target_operation": "score", "candidate_path": str(bad_cand_json), "config_path": str(bad_toml)},
            )
        )
    assert ei_cs.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_cs.value.diagnostic.phase == "config.syntax"
    assert ei_cs.value.diagnostic.field == "inputs.candidate_path"

    # 9e. score / check(score) malformed candidate CONFIG MUST fire BEFORE prepare_problem CONTRACT!
    import hallucination_lab.core.inputs as core_inputs_mod

    def _fail_prepare(_spec: Any) -> Any:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="input_prepare",
                field="problem.states",
                impact="problem contract failure",
                message="problem contract failure",
            )
        )

    adapter = _LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.native_af3())
    with monkeypatch.context() as mp_p22:
        mp_p22.setattr(core_inputs_mod, "prepare_problem", _fail_prepare)
        for bad_cand in ({"not_var_seqs": 123}, {"var_seqs": {"binder": 999}}, "not_a_mapping"):
            for req in (
                Request(
                    operation="check",
                    inputs={"target_operation": "score", "candidate": bad_cand},
                    config=copy.deepcopy(valid_cfg),
                ),
                Request(
                    operation="score",
                    inputs={"candidate": bad_cand},
                    config=copy.deepcopy(valid_cfg),
                ),
            ):
                with pytest.raises(HallucinationLabError) as ei_p22:
                    api.execute(req, extensions=_example_extensions(), adapter=adapter)
                assert ei_p22.value.diagnostic.code == ErrorCode.CONFIG
                assert ei_p22.value.diagnostic.phase == "config.candidate"

        # And with valid candidate structure, prepare_problem CONTRACT still fires properly!
        with pytest.raises(HallucinationLabError) as ei_prob:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "score", "candidate": {"var_seqs": {"binder": "AAAA"}}},
                    config=copy.deepcopy(valid_cfg),
                ),
                extensions=_example_extensions(),
                adapter=adapter,
            )
        assert ei_prob.value.diagnostic.code == ErrorCode.CONTRACT
        assert ei_prob.value.diagnostic.phase == "input_prepare"


# ---------------------------------------------------------------------------
# 10. Storage/reports public boundary, saved role validation,
#     reference_structures read precheck, and schedule_extra_arrays resume safety
# ---------------------------------------------------------------------------

def test_v7_ruling05_storage_reports_saved_role_and_helper_fstrings_public_boundary_no_leak(
    tmp_path: Path,
) -> None:
    """Actual public-path regressions for storage/reports free-text projection, saved role validation, and helper f-strings."""
    # 10a. Real storage.py SHA mismatch on inputs/PLAINSECRETBLOB77.npz via public status & CLI status
    r_sha = tmp_path / "run_storage_sha_leak"
    (r_sha / "revisions").mkdir(parents=True)
    (r_sha / "inputs").mkdir(parents=True)
    (r_sha / "inputs/PLAINSECRETBLOB77.npz").write_bytes(b"corrupted")
    m_sha = {
        "version": 1,
        "run_id": "run-r05sha00001",
        "revision": 1,
        "run_status": "FAILED",
        "is_terminal": True,
        "stopped_early": False,
        "exportable": False,
        "resumable": False,
        "input_digest": "a" * 64,
        "provenance": {"source": "v7_api"},
        "num_commits": 0,
        "num_opt_steps": 0,
        "latest_commit_seq": None,
        "final_result": None,
        "best_result": None,
        "diagnostic": {"code": "EXECUTION", "phase": "runtime.execute", "field": None, "impact": "x", "message": "x", "related_ids": {}},
        "artifacts": {
            "static_files": {"inputs/PLAINSECRETBLOB77.npz": "0" * 64},
            "commits": [],
            "opt_steps": [],
            "distograms": {},
            "snapshots": [],
        },
    }
    mb = json.dumps(m_sha, sort_keys=True).encode("utf-8")
    (r_sha / "revisions/manifest_r000001.json").write_bytes(mb)
    (r_sha / "current.json").write_bytes(
        json.dumps(
            {
                "version": 1,
                "run_id": "run-r05sha00001",
                "revision": 1,
                "run_status": "FAILED",
                "manifest_relpath": "revisions/manifest_r000001.json",
                "manifest_sha256": hashlib.sha256(mb).hexdigest(),
            }
        ).encode("utf-8")
    )

    with pytest.raises(HallucinationLabError) as ei_sha:
        api.status(Request(operation="status", inputs={"run_dir": str(r_sha)}))
    assert ei_sha.value.diagnostic.code == ErrorCode.INTEGRITY
    assert ei_sha.value.diagnostic.field == "inputs"
    assert "PLAINSECRETBLOB77" not in json.dumps(receipt_to_dict(ei_sha.value.receipt))
    # Original storage exception remains preserved privately on Python __cause__
    assert ei_sha.value.__cause__ is not None

    rc_s, out_s, err_s = _run_cli(["status", "--run-dir", str(r_sha)])
    assert rc_s == 4 and out_s == ""
    assert "PLAINSECRETBLOB77" not in err_s

    # 10b. Real reports.py:992 s_rel mismatch via public check(export) & export (zero mocks!)
    # Create a real completed run with a snapshot, then inject a disagreeing file_hashes entry in snapshot.json
    # for an inputs/PLAINSECRETREPORT99.npz blob already present in manifest static_files.
    r_rep = tmp_path / "run_reports_srel_leak"
    orig_on_commit = runtime.RuntimeLoopHooks.on_commit

    def _cp_only(self: Any, loop_state: Any, *args: Any, **kwargs: Any) -> None:
        orig_on_commit(self, loop_state, *args, **kwargs)
        if self.store.run_dir == r_rep.resolve() and int(loop_state.commit_seq) == 0:
            api.checkpoint(Request(operation="checkpoint", inputs={"run_dir": str(r_rep)}))

    mp = pytest.MonkeyPatch()
    mp.setattr(runtime.RuntimeLoopHooks, "on_commit", _cp_only)
    try:
        r_done = api.run(
            Request(operation="run", inputs={"output_dir": str(r_rep)}, config=_make_base_config(steps=1)),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.native_af3()),
        )
    finally:
        mp.undo()
    assert r_done.run_status == RunStatus.COMPLETED
    snap_id = r_done.payload["snapshots"][0]["snapshot_id"]

    # Add a valid inputs/PLAINSECRETREPORT99.npz blob into static_files AND a mismatching hash in snapshot.json
    secret_blob_rel = "inputs/PLAINSECRETREPORT99.npz"
    (r_rep / "inputs").mkdir(exist_ok=True)
    secret_blob_bytes = b"blob_content"
    (r_rep / secret_blob_rel).write_bytes(secret_blob_bytes)
    secret_blob_sha = hashlib.sha256(secret_blob_bytes).hexdigest()

    snap_path = r_rep / "snapshots" / snap_id / "snapshot.json"
    snap_doc = json.loads(snap_path.read_text(encoding="utf-8"))
    # Put a disagreeing SHA in snapshot.file_hashes so reports.py:992 hits:
    # "Snapshot file hash disagrees with verified artifact inputs/PLAINSECRETREPORT99.npz."
    snap_doc["file_hashes"][secret_blob_rel] = "f" * 64
    snap_body = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    snap_doc["integrity_digest"] = sha256_canonical_json(snap_body)
    snap_bytes = (json.dumps(snap_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    snap_path.write_bytes(snap_bytes)
    new_snap_sha = hashlib.sha256(snap_bytes).hexdigest()

    ptr_path = r_rep / "current.json"
    ptr_doc = json.loads(ptr_path.read_text(encoding="utf-8"))
    man_path = r_rep / ptr_doc["manifest_relpath"]
    man_doc = json.loads(man_path.read_text(encoding="utf-8"))
    man_doc["artifacts"]["static_files"][secret_blob_rel] = secret_blob_sha
    for se in man_doc["artifacts"]["snapshots"]:
        if se["snapshot_id"] == snap_id:
            se["manifest_sha256"] = new_snap_sha
            se["integrity_digest"] = snap_doc["integrity_digest"]
    man_bytes = (json.dumps(man_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    man_path.write_bytes(man_bytes)
    ptr_doc["manifest_sha256"] = hashlib.sha256(man_bytes).hexdigest()
    ptr_path.write_text(json.dumps(ptr_doc, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    for req in (
        Request(operation="check", inputs={"target_operation": "export", "run_dir": str(r_rep)}),
        Request(operation="export", inputs={"run_dir": str(r_rep), "output_dir": str(tmp_path / "exp_out")}),
    ):
        with pytest.raises(HallucinationLabError) as ei_rep:
            api.execute(req)
        assert ei_rep.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_rep.value.diagnostic.field == "inputs"
        assert "PLAINSECRETREPORT99" not in json.dumps(receipt_to_dict(ei_rep.value.receipt))
        assert ei_rep.value.__cause__ is not None

    # 10c. Real api.py:_prepare_resume_components unvalidated saved_exts role via public check(resume) & resume
    snap_doc_role = json.loads(snap_path.read_text(encoding="utf-8"))
    snap_doc_role["file_hashes"][secret_blob_rel] = secret_blob_sha
    snap_doc_role["compatibility"]["extensions"]["PLAINSECRETROLE99"] = {"cross_process_locatable": False}
    snap_body_r = {k: v for k, v in snap_doc_role.items() if k != "integrity_digest"}
    snap_doc_role["integrity_digest"] = sha256_canonical_json(snap_body_r)
    snap_bytes_r = (json.dumps(snap_doc_role, sort_keys=True, indent=2) + "\n").encode("utf-8")
    snap_path.write_bytes(snap_bytes_r)
    new_snap_sha_r = hashlib.sha256(snap_bytes_r).hexdigest()
    for se in man_doc["artifacts"]["snapshots"]:
        if se["snapshot_id"] == snap_id:
            se["manifest_sha256"] = new_snap_sha_r
            se["integrity_digest"] = snap_doc_role["integrity_digest"]
    man_bytes_r = (json.dumps(man_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
    man_path.write_bytes(man_bytes_r)
    ptr_doc["manifest_sha256"] = hashlib.sha256(man_bytes_r).hexdigest()
    ptr_path.write_text(json.dumps(ptr_doc, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    for req in (
        Request(operation="check", inputs={"target_operation": "resume", "run_dir": str(r_rep), "snapshot_id": snap_id}),
        Request(operation="resume", inputs={"run_dir": str(r_rep), "snapshot_id": snap_id, "output_dir": str(tmp_path / "res_out")}),
    ):
        with pytest.raises(HallucinationLabError) as ei_role:
            api.execute(req, extensions=_example_extensions(), adapter=_LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.native_af3()))
        assert ei_role.value.diagnostic.code == ErrorCode.INTEGRITY
        assert ei_role.value.diagnostic.field == "snapshot.compatibility.extensions"
        assert "PLAINSECRETROLE99" not in json.dumps(receipt_to_dict(ei_role.value.receipt))

    # 10d. reference_structures read precheck never echoes user ref key name
    cfg_ref = _make_base_config(steps=1)
    cfg_ref["problem"]["states"][0]["reference_structures"] = {
        "PLAINSECRETREF99": {"coordinates_path": str(tmp_path / "missing_ref.npz")}
    }
    with pytest.raises(HallucinationLabError) as ei_ref:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_ref),
            extensions=_example_extensions(),
            adapter=_LoadedParamsOnlyAdapter(precision_policy=PrecisionPolicy.native_af3()),
        )
    assert ei_ref.value.diagnostic.code == ErrorCode.READ
    assert ei_ref.value.diagnostic.field == "problem.states[0].reference_structures.<name>.coordinates_path"
    assert "PLAINSECRETREF99" not in json.dumps(receipt_to_dict(ei_ref.value.receipt))

    # 10e. runtime._restore_schedule_extra_leaf never echoes untrusted target_dtype_name
    import numpy as np
    with pytest.raises(HallucinationLabError) as ei_dt:
        runtime._restore_schedule_extra_leaf(
            np.zeros((2, 20), dtype=np.float16),
            field="schedule_extra_arrays.aa_bias",
            expected_kind="bias",
        )
    assert ei_dt.value.diagnostic.code == ErrorCode.INTEGRITY
    assert "float16" not in ei_dt.value.diagnostic.message
    assert ei_dt.value.diagnostic.field == "schedule_extra_arrays.aa_bias"
