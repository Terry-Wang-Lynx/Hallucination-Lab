"""M4 v7 independent cross-module public API & CLI integration verification.

Covers the v7 contract, integrity, metadata, and error-staging regression groups
strictly through public Python API, unmodified CLI, and standalone reports entrypoints:
  1. Forged/incomplete COMPLETED manifest consistency across status/stop/export/reports,
     preserving legitimate zero-commit STOPPED/FAILED/INTERRUPTED semantics.
  2. Default diagnostics safety across all public operations + persisted FAILED status/stop
     payloads (including plain alphanumeric secrets without slashes, unknown inputs/op/candidate).
  3. Deeply nested JSON metadata on real custom Loss AND custom Optimizer through
     real cross-process CLI run/checkpoint/stop/resume/export; __main__ locatability, typed
     metadata (non-bool state_version, non-blank restore_compatibility), and typed param identity
     (True != 1).
  4. Order-independent duplicate --set USAGE, Request.version
     vs config.syntax staging, huge finite int (10**320) -> CONFIG, heterogeneous inputs keys -> USAGE,
     sound active schedule effective-LR precision guard (actual overflow + override/compensation
     positives + score/custom unaffected), optimizer.params.* schema matching, and score candidate
     CONFIG before prepare_problem CONTRACT.

CPU-only deterministic adapter (LoadedParamsShapedCpuAdapter) reused from tests/m4_fixtures
with zero modifications to shared fixtures, production code, or M3 math.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest

from hallucination_lab import api, config as hl_config, reports as hl_reports, storage as hl_storage
from hallucination_lab.contracts import (
    CandidateEval,
    DesignGrads,
    DesignSpace,
    DesignVars,
    Diagnostic,
    DiffDeclaration,
    DiscreteCandidate,
    DistogramOutput,
    ErrorCode,
    EvalDirection,
    EvalProtocol,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    LossInput,
    LossMetadata,
    LossOutput,
    OptimizerMetadata,
    OptimizerState,
    PrecisionPolicy,
    Request,
    RequestStatus,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    StepObs,
    receipt_to_dict,
)
from hallucination_lab.core.alphabet import AF3_ALPHABET_DIGEST
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import (
    assert_diagnostic_redacted,
    make_compact_single_state_config,
    snapshot_tree_hashes,
    write_toml_config,
)
from tests.m4_fixtures.extensions import ContractPureHardLoss

SOURCE_DIR = Path(__file__).resolve().parents[2]
PURE_HARD_LOSS_REF = "tests.m4_fixtures.extensions:make_pure_hard_loss"
THIS_MOD = "tests.integration.test_m4_repair_v7_workflows"
NESTED_LOSS_REF = f"{THIS_MOD}:make_nested_meta_loss"
NESTED_OPT_REF = f"{THIS_MOD}:make_nested_meta_optimizer"
LEAKING_LOSS_REF = f"{THIS_MOD}:make_secret_leaking_failing_loss"
TYPED_FLAG_LOSS_REF = f"{THIS_MOD}:make_typed_flag_loss"


# ---------------------------------------------------------------------------
# Subprocess & manifest helpers (respects active imported hallucination_lab)
# ---------------------------------------------------------------------------


def _cpu_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    active_pkg_parent = str(Path(hl_config.__file__).resolve().parents[1])
    source_root = str(SOURCE_DIR)
    existing_pp = env.get("PYTHONPATH", "")
    parts = [active_pkg_parent, source_root]
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_real_cli(args: list[str], *, timeout: float = 90.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "hallucination_lab", *args],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _run_worker_cli(
    args: list[str],
    *,
    adapter_spec: Mapping[str, Any],
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.m4_fixtures.cli_worker",
            "--adapter-spec",
            json.dumps(dict(adapter_spec)),
            "--",
            *args,
        ],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _spawn_worker_cli(
    args: list[str],
    *,
    adapter_spec: Mapping[str, Any],
) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tests.m4_fixtures.cli_worker",
            "--adapter-spec",
            json.dumps(dict(adapter_spec)),
            "--",
            *args,
        ],
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_file(path: Path, *, proc: subprocess.Popen[str], timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            return
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5.0)
            raise AssertionError(f"Worker exited prematurely (rc={proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for ready file {path}")


def _parse_single_json(raw: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            parsed = json.loads(ln)
            if isinstance(parsed, dict) and "operation" in parsed and "request_status" in parsed:
                return parsed
    raise AssertionError(f"Expected single JSON receipt in output, got:\n{raw!r}")


def _write_resigned_manifest(run_dir: Path, manifest: Mapping[str, Any], *, revision: int = 1) -> None:
    """Write a manifest + matching current.json pointer directly on disk (for read-side forged tests)."""
    rev_dir = run_dir / "revisions"
    rev_dir.mkdir(parents=True, exist_ok=True)
    rel = f"revisions/manifest_r{revision:06d}.json"
    raw = (json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n").encode("utf-8")
    (run_dir / rel).write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    ptr = {
        "version": SCHEMA_VERSION,
        "run_id": manifest["run_id"],
        "revision": revision,
        "run_status": manifest["run_status"],
        "manifest_relpath": rel,
        "manifest_sha256": sha,
        "updated_at_utc": "2026-12-13T00:00:00Z",
    }
    (run_dir / "current.json").write_bytes((json.dumps(ptr, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _build_legitimate_run_via_store(
    run_dir: Path,
    *,
    run_status: RunStatus,
    with_commit: bool,
    diagnostic: Diagnostic | None = None,
) -> None:
    """Build a schema-valid run directory via JobStore for fast zero-JAX tests."""
    st = hl_storage.JobStore.create_exclusive(run_dir, run_id=f"run_{run_dir.name}")
    try:
        pol = PrecisionPolicy.fp32_verification()
        proto = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=pol,
            loss_id="m4_fixture.pure_hard_loss",
            loss_version="1.0.0",
            loss_params={},
            comparability_scope="m4_fixture.pure_hard_v1",
        )
        from hallucination_lab.contracts import sha256_canonical_json as _sha_canon
        sched_0 = {
            "kind": "constant",
            "total_steps": 0,
            "mode": "hard",
            "alpha": 1.0,
            "temperature": 1.0,
            "soft_weight": 0.0,
            "hard_weight": 1.0,
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
        }
        eff_0 = {"version": SCHEMA_VERSION, "schedule": sched_0}
        cfg_dig = _sha_canon(eff_0)
        st.write_static_json(
            "config/resolved_config.json",
            {"version": SCHEMA_VERSION, "config_digest": cfg_dig, "effective": eff_0, "sources": {}},
        )
        st.write_static_json("config/eval_protocol.json", hl_storage.eval_protocol_to_dict(proto))
        st.write_static_json(
            "config/problem_spec.json",
            {
                "version": SCHEMA_VERSION,
                "aa_alphabet": list("ARNDCQEGHILKMFPSTWYV"),
                "root_seed": 0,
                "init_mode": "sequence",
                "design_vars": {"v0": 2},
                "states": [{"state_id": "state_0"}],
            },
        )
        st.write_static_json(
            "config/schedule_spec.json",
            {"version": SCHEMA_VERSION, "planned_total_steps": 0, **sched_0},
        )

        final_res_dict = None
        best_res_dict = None
        latest_cseq = None
        num_commits = 0
        exportable = False

        if with_commit:
            cand = DiscreteCandidate(
                var_seqs={"v0": "AC"},
                state_chain_seqs={"state_0": {"A": "AC"}},
                ligand_digests={"state_0": {}},
                alphabet_digest=AF3_ALPHABET_DIGEST,
            )
            dg = DistogramOutput(
                logits=np.zeros((2, 2, 64), dtype=np.float32),
                probs=np.full((2, 2, 64), 1.0 / 64.0, dtype=np.float32),
                bin_edges=np.linspace(2.3125, 21.6875, 63, dtype=np.float32),
                contact_probs=np.full((2, 2), 19.0 / 64.0, dtype=np.float32),
                pair_valid_mask=np.ones((2, 2), dtype=bool),
                topology_digest="t" * 64,
                atom_map_digest="a" * 64,
                identity_digest="i" * 64,
            )
            dref = st.save_distogram_artifact(
                "state_0", dg, seq_digest=cand.seq_digest, eval_protocol_digest=proto.eval_protocol_digest
            )
            ev0 = CandidateEval(
                commit_seq=0,
                source_step=0,
                candidate=cand,
                eval_score=0.5,
                eval_terms={"contact_mse": 0.5},
                eval_direction="minimize",
                eval_protocol_digest=proto.eval_protocol_digest,
                topology_digests={"state_0": "t" * 64},
                atom_map_digests={"state_0": "a" * 64},
                identity_digests={"state_0": "i" * 64},
                distogram_refs={"state_0": dref["relpath"]},
                cache_hit=False,
            )
            st.write_commit(ev0, distogram_file_refs={"state_0": dref})
            latest_cseq = 0
            num_commits = 1
            if run_status in (RunStatus.COMPLETED, RunStatus.STOPPED):
                res_f = Result(
                    result_id="res_final_0",
                    role="final",
                    commit_seq=0,
                    candidate_eval=ev0,
                    comparability_scope=proto.comparability_scope,
                    available=True,
                    valid_scope="completed" if run_status == RunStatus.COMPLETED else "stopped",
                )
                res_b = Result(
                    result_id="res_best_0",
                    role="best",
                    commit_seq=0,
                    candidate_eval=ev0,
                    comparability_scope=proto.comparability_scope,
                    available=True,
                    valid_scope="completed" if run_status == RunStatus.COMPLETED else "stopped",
                )
                final_res_dict = hl_storage.result_to_dict(res_f, distogram_file_refs={"state_0": dref})
                best_res_dict = hl_storage.result_to_dict(res_b, distogram_file_refs={"state_0": dref})
                exportable = True

        st.publish_revision(
            run_status=run_status,
            config_digest=cfg_dig,
            input_digest="d" * 64,
            eval_protocol_digest=proto.eval_protocol_digest,
            provenance={"source": "v7_unit_builder"},
            resumable=False,
            non_resumable_reasons=("no_snapshots",),
            parent_ref=None,
            latest_commit_seq=latest_cseq,
            num_commits=num_commits,
            num_opt_steps=0,
            final_result=final_res_dict,
            best_result=best_res_dict,
            results_status_note=run_status.value.lower(),
            stopped_early=(run_status == RunStatus.STOPPED),
            stop_reason="user_requested" if run_status == RunStatus.STOPPED else None,
            exportable=exportable,
            elapsed_seconds=0.02,
            diagnostic=diagnostic,
            control_requests=[],
        )
    finally:
        st.close()


# ---------------------------------------------------------------------------
# Test-local custom Loss & Optimizer extensions (zero edits to m4_fixtures)
# ---------------------------------------------------------------------------


class NestedMetaCustomLoss:
    """Custom pure-hard Loss with deeply nested JSON-serializable metadata params."""

    def __init__(self, *, params: Mapping[str, Any] | None = None) -> None:
        raw_params = {} if params is None else dict(params)
        weights = raw_params.get("weights", {})
        target_contact = float(weights.get("target_contact", 0.35))
        seq_weight = float(weights.get("seq_weight", 0.25))
        self._inner = ContractPureHardLoss(
            params={"target_contact": target_contact, "seq_weight": seq_weight},
            loss_id="m4_v7.nested_meta_loss",
            loss_version="1.0.0",
            direction="minimize",
            comparability_scope="m4_v7.nested_meta_v1",
        )
        self._metadata = LossMetadata(
            loss_id="m4_v7.nested_meta_loss",
            loss_version="1.0.0",
            params=raw_params,
            term_descriptions={
                "contact_mse": "Nested-metadata contact MSE.",
                "aa_preference": "Nested-metadata AA preference.",
            },
            direction="minimize",
            comparability_scope="m4_v7.nested_meta_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        out = self._inner.compute(loss_input)
        return LossOutput(total_loss=out.total_loss, terms=out.terms, metadata=self._metadata)


def make_nested_meta_loss(**params: Any) -> NestedMetaCustomLoss:
    return NestedMetaCustomLoss(params=params)


class NestedMetaCustomOptimizer:
    """Custom deterministic momentum Optimizer with deeply nested JSON metadata params."""

    def __init__(self, *, params: Mapping[str, Any] | None = None) -> None:
        raw_params = {} if params is None else dict(params)
        sched_cfg = raw_params.get("nested", {})
        self._base_lr = float(sched_cfg.get("lr", 0.5))
        self._beta = float(sched_cfg.get("beta", 0.4))
        self._metadata = OptimizerMetadata(
            optimizer_id="m4_v7.nested_meta_opt",
            optimizer_version="1.0.0",
            state_version=1,
            params=raw_params,
            restore_compatibility="m4_v7.nested_meta_opt:v1",
        )

    @property
    def metadata(self) -> OptimizerMetadata:
        return self._metadata

    def init(
        self,
        design_vars: DesignVars,
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        import jax.numpy as jnp

        del design_vars
        dtype = jnp.float64 if precision_policy.param_dtype == "float64" else jnp.float32
        vel = {vid: jnp.zeros((length, 20), dtype=dtype) for vid, length in sorted(design_space.vars.items())}
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=0,
            payload={"velocity": vel, "param_dtype": precision_policy.param_dtype},
        )

    def step(
        self,
        design_vars: DesignVars,
        grads: DesignGrads,
        state: OptimizerState,
        sched_opt_params: Mapping[str, Any],
        rng_key: Any,
        obs: StepObs | None = None,
    ) -> tuple[DesignVars, OptimizerState, Mapping[str, Any]]:
        import jax.numpy as jnp

        del rng_key, obs
        dtype = jnp.float64 if state.payload["param_dtype"] == "float64" else jnp.float32
        lr = float(sched_opt_params.get("learning_rate", self._base_lr))
        scale = float(sched_opt_params.get("lr_scale", 1.0))
        eff_lr = jnp.asarray(lr * scale, dtype=dtype)
        beta = jnp.asarray(self._beta, dtype=dtype)

        new_vars: dict[str, Any] = {}
        new_vel: dict[str, Any] = {}
        for vid in sorted(design_vars.keys()):
            v = jnp.asarray(design_vars[vid], dtype=dtype)
            g = jnp.asarray(grads[vid], dtype=dtype)
            m = beta * jnp.asarray(state.payload["velocity"][vid], dtype=dtype) + g
            new_vel[vid] = m
            new_vars[vid] = v - eff_lr * m

        next_state = OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=int(state.step) + 1,
            payload={"velocity": new_vel, "param_dtype": state.payload["param_dtype"]},
        )
        return (
            new_vars,
            next_state,
            {"effective_lr": float(lr * scale)},
        )

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        return {
            "step": int(state.step),
            "param_dtype": str(state.payload["param_dtype"]),
            "velocity": {vid: np.asarray(arr) for vid, arr in sorted(state.payload["velocity"].items())},
        }

    def deserialize_state(
        self,
        host_payload: Mapping[str, Any],
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        import jax.numpy as jnp

        dtype = jnp.float64 if precision_policy.param_dtype == "float64" else jnp.float32
        raw_vel = host_payload["velocity"]
        vel = {vid: jnp.asarray(raw_vel[vid], dtype=dtype) for vid in sorted(design_space.vars.keys())}
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=int(host_payload["step"]),
            payload={"velocity": vel, "param_dtype": precision_policy.param_dtype},
        )


def make_nested_meta_optimizer(**params: Any) -> NestedMetaCustomOptimizer:
    return NestedMetaCustomOptimizer(params=params)


class SecretLeakingFailingLoss:
    """Custom Loss that raises a HallucinationLabError embedding path & alphanumeric secrets."""

    def __init__(self, *, params: Mapping[str, Any] | None = None) -> None:
        raw_params = {} if params is None else dict(params)
        self._metadata = LossMetadata(
            loss_id="m4_v7.secret_failing_loss",
            loss_version="1.0.0",
            params=raw_params,
            term_descriptions={"dummy": "Always fails with secret-bearing diagnostic."},
            direction="minimize",
            comparability_scope="m4_v7.secret_failing_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        del loss_input
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.EXECUTION,
                phase="api.SECRET_PHASE_ALPHA",
                field="/private/SECRET_FIELD_PATH",
                impact="Custom loss execution failed.",
                message="Raw secret /home/user/SECRET_PATH_777 and PLAIN_SECRET_ALPHA_999 leaked",
                related_ids={"secret_k": "PLAIN_REL_SECRET_888"},
            )
        )


def make_secret_leaking_failing_loss(**params: Any) -> SecretLeakingFailingLoss:
    return SecretLeakingFailingLoss(params=params)


class TypedFlagLoss:
    """Custom Loss with configurable metadata flag value for bool vs int identity testing."""

    def __init__(self, *, params: Mapping[str, Any] | None = None) -> None:
        raw_params = {} if params is None else dict(params)
        force_meta_flag = raw_params.get("force_meta_flag", None)
        meta_params = dict(raw_params)
        if force_meta_flag is not None:
            meta_params["flag"] = force_meta_flag
        self._inner = ContractPureHardLoss(
            loss_id="m4_v7.typed_flag_loss",
            loss_version="1.0.0",
            comparability_scope="m4_v7.typed_flag_v1",
        )
        self._metadata = LossMetadata(
            loss_id="m4_v7.typed_flag_loss",
            loss_version="1.0.0",
            params=meta_params,
            term_descriptions={
                "contact_mse": "Typed flag contact MSE.",
                "aa_preference": "Typed flag AA preference.",
            },
            direction="minimize",
            comparability_scope="m4_v7.typed_flag_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        out = self._inner.compute(loss_input)
        return LossOutput(total_loss=out.total_loss, terms=out.terms, metadata=self._metadata)


def make_typed_flag_loss(**params: Any) -> TypedFlagLoss:
    return TypedFlagLoss(params=params)


# ---------------------------------------------------------------------------
# Group 1 — Forged/incomplete COMPLETED manifest rejected uniformly;
#           legitimate zero-commit STOPPED/FAILED/INTERRUPTED preserved
# ---------------------------------------------------------------------------


def test_v7_astra1_forged_completed_manifest_consistency_across_status_stop_export(tmp_path: Path) -> None:
    """Valid pointer+hash must NOT legitimize incomplete COMPLETED; legitimate non-complete states stay valid."""
    # Negative A: Forged COMPLETED manifest with 0 commits, final=None, best=None, exportable=False
    forged_a = tmp_path / "astra1_forged_empty_completed"
    forged_a.mkdir()
    forged_manifest_a = {
        "version": SCHEMA_VERSION,
        "run_id": "run_forged_empty_completed",
        "run_status": "COMPLETED",
        "revision": 1,
        "config_digest": "c" * 64,
        "input_digest": "d" * 64,
        "eval_protocol_digest": "e" * 64,
        "provenance": {"source": "forged"},
        "resumable": False,
        "non_resumable_reasons": [],
        "parent_ref": None,
        "latest_commit_seq": None,
        "num_commits": 0,
        "num_opt_steps": 0,
        "final_result": None,
        "best_result": None,
        "results_status_note": "completed",
        "stopped_early": False,
        "stop_reason": None,
        "exportable": False,
        "elapsed_seconds": 0.01,
        "diagnostic": None,
        "control_requests": [],
        "artifacts": {
            "static_files": {},
            "commits": [],
            "opt_steps": [],
            "distograms": {},
            "snapshots": [],
        },
    }
    _write_resigned_manifest(forged_a, forged_manifest_a, revision=1)
    before_a = snapshot_tree_hashes(forged_a)

    # All public read/stop/export paths + direct reports verifier MUST reject INTEGRITY (4)
    for op_name, req in (
        ("status", Request(operation="status", inputs={"run_dir": str(forged_a)})),
        ("check(status)", Request(operation="check", inputs={"target_operation": "status", "run_dir": str(forged_a)})),
        ("stop", Request(operation="stop", inputs={"run_dir": str(forged_a)})),
        ("check(stop)", Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(forged_a)})),
        (
            "check(export)",
            Request(
                operation="check",
                inputs={"target_operation": "export", "run_dir": str(forged_a), "output_dir": str(tmp_path / "exp_a1")},
            ),
        ),
        (
            "export",
            Request(operation="export", inputs={"run_dir": str(forged_a), "output_dir": str(tmp_path / "exp_a2")}),
        ),
    ):
        with pytest.raises(HallucinationLabError) as ei:
            api.execute(req)
        assert ei.value.diagnostic.code == ErrorCode.INTEGRITY, (
            f"Astra1 violation ({op_name}): expected INTEGRITY on forged empty COMPLETED manifest, "
            f"got {ei.value.diagnostic}"
        )

    for lbl, argv in (
        ("cli status", ["status", "--run-dir", str(forged_a)]),
        ("cli stop", ["stop", "--run-dir", str(forged_a)]),
        ("cli check(stop)", ["check", "--operation", "stop", "--run-dir", str(forged_a)]),
        ("cli export", ["export", "--run-dir", str(forged_a), "--output", str(tmp_path / "exp_a3")]),
    ):
        pr = _run_real_cli(argv)
        assert pr.returncode == 4 and _parse_single_json(pr.stderr)["error"]["code"] == "INTEGRITY", (
            f"Astra1 violation ({lbl}): expected INTEGRITY (4), got rc={pr.returncode}, out={pr.stdout!r}, err={pr.stderr!r}"
        )

    with pytest.raises(HallucinationLabError) as ei_rep_a:
        hl_reports.verify_exportable_run(run_dir=forged_a, manifest=forged_manifest_a, export_format="json")
    assert ei_rep_a.value.diagnostic.code == ErrorCode.INTEGRITY
    assert snapshot_tree_hashes(forged_a) == before_a
    assert not (tmp_path / "exp_a2").exists() and not (tmp_path / "exp_a3").exists()

    # Negative B: COMPLETED with 1 real commit & final_result, but best_result=None and exportable=False
    good_complete = tmp_path / "legit_completed"
    _build_legitimate_run_via_store(good_complete, run_status=RunStatus.COMPLETED, with_commit=True)
    forged_b = tmp_path / "astra1_forged_missing_best"
    shutil.copytree(good_complete, forged_b)
    cur_b = json.loads((forged_b / "current.json").read_text(encoding="utf-8"))
    man_b = json.loads((forged_b / cur_b["manifest_relpath"]).read_text(encoding="utf-8"))
    man_b["best_result"] = None
    man_b["exportable"] = False
    _write_resigned_manifest(forged_b, man_b, revision=int(cur_b["revision"]))
    before_b = snapshot_tree_hashes(forged_b)

    for req in (
        Request(operation="status", inputs={"run_dir": str(forged_b)}),
        Request(operation="stop", inputs={"run_dir": str(forged_b)}),
        Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(forged_b)}),
        Request(operation="export", inputs={"run_dir": str(forged_b), "output_dir": str(tmp_path / "exp_b")}),
    ):
        with pytest.raises(HallucinationLabError) as ei_b:
            api.execute(req)
        assert ei_b.value.diagnostic.code == ErrorCode.INTEGRITY
    assert snapshot_tree_hashes(forged_b) == before_b

    # Positive control 1: Legitimate COMPLETED passes status, stop, check(export), export
    st_ok = api.status(Request(operation="status", inputs={"run_dir": str(good_complete)}))
    assert st_ok.request_status == RequestStatus.DONE and st_ok.run_status == RunStatus.COMPLETED
    assert st_ok.payload["exportable"] is True and st_ok.payload["final"] is not None and st_ok.payload["best"] is not None
    stop_ok = api.stop(Request(operation="stop", inputs={"run_dir": str(good_complete)}))
    assert stop_ok.request_status == RequestStatus.DONE and stop_ok.payload["already_terminal"] is True
    exp_ok = tmp_path / "exp_legit_complete"
    assert api.export(Request(operation="export", inputs={"run_dir": str(good_complete), "output_dir": str(exp_ok)})).request_status == RequestStatus.DONE
    assert (exp_ok / "export_manifest.json").is_file()

    # Positive control 2: Legitimate zero-commit STOPPED / FAILED / INTERRUPTED remain valid for status/stop,
    # while export/check(export) rejects with CONTRACT (preserving M1 §5 stage ordering).
    for term_status in (RunStatus.STOPPED, RunStatus.FAILED, RunStatus.INTERRUPTED):
        zdir = tmp_path / f"legit_zero_{term_status.value.lower()}"
        _build_legitimate_run_via_store(zdir, run_status=term_status, with_commit=False)
        st_z = api.status(Request(operation="status", inputs={"run_dir": str(zdir)}))
        assert st_z.request_status == RequestStatus.DONE
        assert st_z.run_status == term_status
        assert st_z.payload["num_commits"] == 0 and st_z.payload["exportable"] is False
        stop_z = api.stop(Request(operation="stop", inputs={"run_dir": str(zdir)}))
        assert stop_z.request_status == RequestStatus.DONE and stop_z.payload["already_terminal"] is True
        with pytest.raises(HallucinationLabError) as ei_zexp:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "export", "run_dir": str(zdir), "output_dir": str(tmp_path / f"exp_z_{term_status.value}")},
                )
            )
        assert ei_zexp.value.diagnostic.code == ErrorCode.CONTRACT


# ---------------------------------------------------------------------------
# Group 2 — Default diagnostic safety across operations, candidate
#           inputs, relayed errors, and persisted status/stop error payloads
# ---------------------------------------------------------------------------


def test_v7_astra2_default_diagnostics_and_persisted_error_payload_safety(tmp_path: Path) -> None:
    """Default diagnostics (errors AND persisted status/stop payloads) must never echo raw keys, ops, seqs, paths, or alphanumeric secrets."""
    # 2a. Unknown inputs key (with slash path & plain alphanumeric secret) + known-field lexical sort preservation
    for bad_key in ("/dummy/SECRET_INP_PATH_111", "PLAIN_SECRET_INP_KEY_222"):
        with pytest.raises(HallucinationLabError) as ei_uk:
            api.status(Request(operation="status", inputs={bad_key: 1}))
        d = ei_uk.value.diagnostic
        assert d.code == ErrorCode.USAGE
        assert d.field == "inputs", f"Expected safe field 'inputs', got {d.field!r}"
        assert bad_key not in str(d.field) and bad_key not in str(d.message)
        assert "SECRET_INP" not in str(d.field) and "SECRET_INP" not in str(d.message)

    # Lexical ordering between unknown string inputs key and known inputs.run_dir (both encounter orders):
    # "a_secret_key" < "run_dir" < "z_secret_key"
    for order_inputs in (
        {"z_SECRET_KEY_333": 1, "run_dir": ""},
        {"run_dir": "", "z_SECRET_KEY_333": 1},
    ):
        with pytest.raises(HallucinationLabError) as ei_ord1:
            api.status(Request(operation="status", inputs=order_inputs))
        assert ei_ord1.value.diagnostic.code == ErrorCode.USAGE
        assert ei_ord1.value.diagnostic.field == "inputs.run_dir"
        assert "SECRET_KEY_333" not in str(ei_ord1.value.diagnostic.message)

    for order_inputs in (
        {"a_SECRET_KEY_444": 1, "run_dir": ""},
        {"run_dir": "", "a_SECRET_KEY_444": 1},
    ):
        with pytest.raises(HallucinationLabError) as ei_ord2:
            api.status(Request(operation="status", inputs=order_inputs))
        assert ei_ord2.value.diagnostic.code == ErrorCode.USAGE
        assert ei_ord2.value.diagnostic.field == "inputs"
        assert "SECRET_KEY_444" not in str(ei_ord2.value.diagnostic.field)
        assert "SECRET_KEY_444" not in str(ei_ord2.value.diagnostic.message)

    # 2b. Unknown operation in api.execute() -> truthful Receipt.operation="execute", zero raw op echo
    for bad_op in ("/dummy/SECRET_OP_555", "PLAIN_SECRET_OP_666"):
        with pytest.raises(HallucinationLabError) as ei_op:
            api.execute(Request(operation=bad_op))  # type: ignore[arg-type]
        assert ei_op.value.diagnostic.code == ErrorCode.USAGE
        assert ei_op.value.receipt is not None
        assert ei_op.value.receipt.operation == "execute", (
            f"Expected truthful dispatcher operation='execute', got {ei_op.value.receipt.operation!r}"
        )
        assert ei_op.value.receipt.request_status == RequestStatus.FAILED
        dump_op = json.dumps(receipt_to_dict(ei_op.value.receipt))
        assert bad_op not in dump_op and "SECRET_OP_" not in dump_op

    # 2c. Invalid candidate sequence, unknown var key, and invalid AA chars (real LoadedParamsShapedCpuAdapter + CLI)
    cfg = make_compact_single_state_config(total_steps=1, precision_preset="fp32_verification")
    cfg_toml = write_toml_config(tmp_path / "score_safe.toml", cfg)
    exts_hard = ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF))

    for label, var_seqs, forbidden in (
        ("bad_len_path_seq", {"v_core": "/dummy/SECRET_SEQ_PATH_1"}, ("/dummy/SECRET_SEQ_PATH_1", "SECRET_SEQ_PATH_1")),
        ("bad_len_plain_seq", {"v_core": "SECRETSEQPLAIN"}, ("SECRETSEQPLAIN",)),
        ("unknown_var_key", {"/dummy/SECRET_VAR_KEY_2": "ACDE"}, ("/dummy/SECRET_VAR_KEY_2", "SECRET_VAR_KEY_2")),
        ("unknown_plain_var_key", {"PLAINSECRETVARKEY": "ACDE"}, ("PLAINSECRETVARKEY",)),
        ("invalid_aa_chars", {"v_core": "12O_"}, ("12O_",)),
    ):
        with pytest.raises(HallucinationLabError) as ei_cand:
            api.check(
                Request(
                    operation="check",
                    inputs={"target_operation": "score", "config_path": str(cfg_toml), "candidate": {"var_seqs": var_seqs}},
                ),
                extensions=exts_hard,
                adapter=LoadedParamsShapedCpuAdapter(),
            )
        assert ei_cand.value.diagnostic.code in (ErrorCode.CONFIG, ErrorCode.CONTRACT), (
            f"[{label}] expected CONFIG/CONTRACT, got {ei_cand.value.diagnostic}"
        )
        assert ei_cand.value.receipt is not None
        rec_json = json.dumps(receipt_to_dict(ei_cand.value.receipt))
        for tok in forbidden:
            assert tok not in rec_json, f"[{label}] raw candidate token {tok!r} leaked in API receipt: {rec_json}"

    # Same check through real CLI worker (unmodified CLI + deterministic CPU adapter)
    p_cli_cand = _run_worker_cli(
        [
            "check",
            "--operation",
            "score",
            "--config",
            str(cfg_toml),
            "--loss-impl",
            PURE_HARD_LOSS_REF,
            "--var-seq",
            "v_core=/dummy/SECRET_CLI_SEQ_999",
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
    )
    assert p_cli_cand.returncode in (2, 4) and p_cli_cand.stdout == ""
    rec_cli_cand = _parse_single_json(p_cli_cand.stderr)
    assert_diagnostic_redacted(rec_cli_cand["error"], forbidden_substrings=("/dummy/SECRET_CLI_SEQ_999", "SECRET_CLI_SEQ_999"))
    assert "SECRET_CLI_SEQ_999" not in p_cli_cand.stderr

    # 2d. Persisted error payload safety on REAL failing run + on-disk tainted FAILED manifest
    fail_cfg = make_compact_single_state_config(
        total_steps=1,
        precision_preset="fp32_verification",
        loss_id="m4_v7.secret_failing_loss",
        loss_version="1.0.0",
        loss_params={},
        loss_scope="m4_v7.secret_failing_v1",
    )
    fail_run = tmp_path / "run_secret_leaking_loss"
    secret_tokens = (
        "SECRET_PHASE_ALPHA",
        "SECRET_FIELD_PATH",
        "SECRET_PATH_777",
        "PLAIN_SECRET_ALPHA_999",
        "PLAIN_REL_SECRET_888",
    )
    with pytest.raises(HallucinationLabError) as ei_fail:
        api.run(
            Request(operation="run", inputs={"output_dir": str(fail_run)}, config=fail_cfg),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(LEAKING_LOSS_REF)),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert ei_fail.value.diagnostic.code == ErrorCode.EXECUTION
    assert ei_fail.value.receipt is not None
    fail_rcpt_dump = json.dumps(receipt_to_dict(ei_fail.value.receipt))
    for tok in secret_tokens:
        assert tok not in fail_rcpt_dump, f"Relayed secret {tok!r} leaked in run() error receipt: {fail_rcpt_dump}"

    # Persisted manifest diagnostic returned by successful status/stop/check(stop) MUST ALSO be sanitized
    for op_req in (
        Request(operation="status", inputs={"run_dir": str(fail_run)}),
        Request(operation="check", inputs={"target_operation": "status", "run_dir": str(fail_run)}),
        Request(operation="stop", inputs={"run_dir": str(fail_run)}),
        Request(operation="check", inputs={"target_operation": "stop", "run_dir": str(fail_run)}),
    ):
        rcpt = api.execute(op_req)
        assert rcpt.request_status == RequestStatus.DONE
        rcpt_dump = json.dumps(receipt_to_dict(rcpt))
        for tok in secret_tokens:
            assert tok not in rcpt_dump, f"Persisted secret {tok!r} leaked via {op_req.operation}: {rcpt_dump}"

    # Read-side defense-in-depth: pre-existing on-disk FAILED manifest with raw untrusted diagnostic fields
    tainted_run = tmp_path / "run_tainted_disk_diag"
    _build_legitimate_run_via_store(
        tainted_run,
        run_status=RunStatus.FAILED,
        with_commit=False,
        diagnostic=Diagnostic(
            code=ErrorCode.EXECUTION,
            phase="api.DISK_SECRET_PHASE",
            field="/private/DISK_SECRET_FIELD",
            impact="DISK_SECRET_IMPACT",
            message="Leaked /etc/DISK_SECRET_PATH and PLAIN_DISK_SECRET_777",
            related_ids={"secret_path": "PLAIN_DISK_REL_888"},
        ),
    )
    disk_secrets = (
        "DISK_SECRET_PHASE",
        "DISK_SECRET_FIELD",
        "DISK_SECRET_IMPACT",
        "DISK_SECRET_PATH",
        "PLAIN_DISK_SECRET_777",
        "PLAIN_DISK_REL_888",
    )
    for cli_args in (
        ["status", "--run-dir", str(tainted_run)],
        ["stop", "--run-dir", str(tainted_run)],
        ["check", "--operation", "stop", "--run-dir", str(tainted_run)],
    ):
        pr = _run_real_cli(cli_args)
        assert pr.returncode == 0, f"Expected DONE on legitimate FAILED run {cli_args}, got rc={pr.returncode}: {pr.stderr}"
        for tok in disk_secrets:
            assert tok not in pr.stdout, f"On-disk secret {tok!r} leaked via CLI {cli_args}: {pr.stdout}"


# ---------------------------------------------------------------------------
# Group 3 — Real nested-metadata custom Loss + Optimizer
#           end-to-end run/checkpoint/resume/export, plus __main__ locatability,
#           typed metadata, and typed param identity (True != 1)
# ---------------------------------------------------------------------------


def test_v7_astra3_astra4_nested_metadata_real_run_resume_and_extension_identity(tmp_path: Path) -> None:
    """Nested JSON metadata works end-to-end for custom Loss+Optimizer across run/checkpoint/resume; strict identity rejects __main__, bool state_version, blank restore_compat, and True==1 conflation."""
    nested_loss_params = {
        "weights": {"target_contact": 0.35, "seq_weight": 0.25},
        "tiers": [1, {"scale": 0.5, "enabled": True}],
        "note": "nested_ok",
    }
    nested_opt_params = {
        "nested": {"lr": 0.5, "beta": 0.4, "tags": ["v7", "nested"]},
        "flags": {"clip": False, "epoch": 1},
    }
    cfg = make_compact_single_state_config(
        total_steps=4,
        precision_preset="fp32_verification",
        eval_rng_policy="per_step",
        loss_id="m4_v7.nested_meta_loss",
        loss_version="1.0.0",
        loss_params=nested_loss_params,
        loss_scope="m4_v7.nested_meta_v1",
        optimizer_id="m4_v7.nested_meta_opt",
        optimizer_version="1.0.0",
        optimizer_params=nested_opt_params,
        optimizer_state_version=1,
        optimizer_restore_compatibility="m4_v7.nested_meta_opt:v1",
        learning_rate=0.5,
    )
    toml_path = write_toml_config(tmp_path / "nested_meta_v7.toml", cfg)

    # 3A. Nested metadata: check(run) -> continuous Run A -> checkpoint+stop Run B -> cross-process resume Run C -> export
    p_chk = _run_worker_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(toml_path),
            "--loss-impl",
            NESTED_LOSS_REF,
            "--optimizer-impl",
            NESTED_OPT_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
    )
    assert p_chk.returncode == 0, f"Astra3 check(run) failed on nested metadata:\n{p_chk.stdout}\n{p_chk.stderr}"

    run_a = tmp_path / "nested_run_a"
    p_a = _run_worker_cli(
        [
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(run_a),
            "--loss-impl",
            NESTED_LOSS_REF,
            "--optimizer-impl",
            NESTED_OPT_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
    )
    assert p_a.returncode == 0, f"Astra3 continuous run failed:\n{p_a.stdout}\n{p_a.stderr}"
    d_a = _parse_single_json(p_a.stdout)
    assert d_a["run_status"] == "COMPLETED" and d_a["payload"]["num_commits"] == 5

    run_b = tmp_path / "nested_run_b"
    ready_b = tmp_path / "nested_b.ready"
    release_b = tmp_path / "nested_b.release"
    proc_b = _spawn_worker_cli(
        [
            "run",
            "--config",
            str(toml_path),
            "--output",
            str(run_b),
            "--loss-impl",
            NESTED_LOSS_REF,
            "--optimizer-impl",
            NESTED_OPT_REF,
        ],
        adapter_spec={
            "adapter_shape": "loaded_params",
            "precision_preset": "fp32_verification",
            "pause_on_eager_call": 3,
            "ready_file": str(ready_b),
            "release_file": str(release_b),
        },
    )
    try:
        _wait_for_file(ready_b, proc=proc_b)
        assert _run_real_cli(["checkpoint", "--run-dir", str(run_b)]).returncode == 0
        assert _run_real_cli(["stop", "--run-dir", str(run_b)]).returncode == 0
        release_b.write_text("go\n", encoding="utf-8")
        out_b, err_b = proc_b.communicate(timeout=120.0)
        assert proc_b.returncode == 0, f"Astra3 Run B failed:\n{out_b}\n{err_b}"
        d_b = _parse_single_json(out_b)
    finally:
        if proc_b.poll() is None:
            proc_b.kill()
            proc_b.wait(timeout=5.0)

    snap_id = d_b["payload"]["snapshots"][0]["snapshot_id"]
    snap_k = int(d_b["payload"]["snapshots"][0]["commit_seq"])
    assert 0 < snap_k < 4

    run_c = tmp_path / "nested_run_c"
    p_c = _run_worker_cli(
        [
            "resume",
            "--run-dir",
            str(run_b),
            "--snapshot-id",
            snap_id,
            "--output",
            str(run_c),
            "--loss-impl",
            NESTED_LOSS_REF,
            "--optimizer-impl",
            NESTED_OPT_REF,
        ],
        adapter_spec={"adapter_shape": "loaded_params", "precision_preset": "fp32_verification"},
    )
    assert p_c.returncode == 0, f"Astra3 cross-process resume failed:\n{p_c.stdout}\n{p_c.stderr}"
    d_c = _parse_single_json(p_c.stdout)
    assert d_c["run_status"] == "COMPLETED" and d_c["payload"]["num_commits"] == 5

    # Continuity check between Run A and Run C + export
    hist_a = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_a / "commits").glob("commit_*.json"))]
    hist_c = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_c / "commits").glob("commit_*.json"))]
    for ca, cc in zip(hist_a, hist_c):
        assert ca["candidate"]["seq_digest"] == cc["candidate"]["seq_digest"]
        assert abs(float(ca["eval_score"]) - float(cc["eval_score"])) <= 1e-6

    exp_c = tmp_path / "nested_export_c"
    assert _run_real_cli(["export", "--run-dir", str(run_c), "--output", str(exp_c)]).returncode == 0
    assert (exp_c / "export_manifest.json").is_file()

    # Nested metadata negative: non-finite nested float in loss/optimizer params rejected cleanly
    bad_nan_cfg = copy.deepcopy(cfg)
    bad_nan_cfg["loss"]["params"]["weights"]["bad_nan"] = float("nan")
    with pytest.raises(HallucinationLabError) as ei_nan:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=bad_nan_cfg),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(NESTED_LOSS_REF), optimizer=ExtensionRef(NESTED_OPT_REF)),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert ei_nan.value.diagnostic.code in (ErrorCode.CONFIG, ErrorCode.CONTRACT)

    # 3B. __main__ stdin / -c reference is NOT cross-process locatable & NOT resumable
    main_script = """
import json, sys
from pathlib import Path
from hallucination_lab import api
from hallucination_lab.contracts import Request, ExtensionBindings, receipt_to_dict
from tests.m4_fixtures.adapter import LoadedParamsShapedCpuAdapter
from tests.m4_fixtures.configs import make_compact_single_state_config
from tests.integration.test_m4_repair_v7_workflows import NestedMetaCustomLoss, NestedMetaCustomOptimizer

local_loss = NestedMetaCustomLoss(params={"weights": {"target_contact": 0.35, "seq_weight": 0.25}})
local_opt = NestedMetaCustomOptimizer(params={"nested": {"lr": 0.5, "beta": 0.4}})

cfg = make_compact_single_state_config(
    total_steps=1,
    precision_preset="fp32_verification",
    loss_id="m4_v7.nested_meta_loss",
    loss_version="1.0.0",
    loss_params={"weights": {"target_contact": 0.35, "seq_weight": 0.25}},
    loss_scope="m4_v7.nested_meta_v1",
    optimizer_id="m4_v7.nested_meta_opt",
    optimizer_version="1.0.0",
    optimizer_params={"nested": {"lr": 0.5, "beta": 0.4}},
    optimizer_state_version=1,
    optimizer_restore_compatibility="m4_v7.nested_meta_opt:v1",
    learning_rate=0.5,
)
chk = api.check(
    Request(
        operation="check",
        inputs={
            "target_operation": "run",
            "loss_impl": "__main__:local_loss",
            "optimizer_impl": "__main__:local_opt",
        },
        config=cfg,
    ),
    adapter=LoadedParamsShapedCpuAdapter(),
)
print(json.dumps(receipt_to_dict(chk)))
"""
    p_main = subprocess.run(
        [sys.executable, "-"],
        input=main_script,
        cwd=str(SOURCE_DIR),
        env=_cpu_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=60.0,
        check=False,
    )
    assert p_main.returncode == 0, f"__main__ check subprocess failed:\n{p_main.stdout}\n{p_main.stderr}"
    rec_main = _parse_single_json(p_main.stdout)
    payload_main = rec_main["payload"]
    exts_meta = payload_main["extensions"]
    for role in ("opt_loss", "eval_loss", "optimizer"):
        assert exts_meta[role]["cross_process_locatable"] is False, (
            f"Astra4 violation: __main__ role {role} marked cross_process_locatable=True: {exts_meta[role]}"
        )
        assert exts_meta[role]["locator"] is None, (
            f"Astra4 violation: non-locatable __main__ role {role} retained locator: {exts_meta[role]}"
        )
    assert len(payload_main.get("non_resumable_reasons") or ()) >= 1, (
        f"Astra4 violation: __main__ extensions produced empty non_resumable_reasons: {payload_main}"
    )

    # 3C. Bool state_version=True and blank restore_compatibility rejected
    with pytest.raises((ValueError, TypeError, HallucinationLabError)):
        OptimizerMetadata(
            optimizer_id="m4_v7.bad_bool_sv",
            optimizer_version="1.0.0",
            state_version=True,  # type: ignore[arg-type]
            params={},
            restore_compatibility="ok:v1",
        )
    with pytest.raises((ValueError, TypeError, HallucinationLabError)):
        OptimizerMetadata(
            optimizer_id="m4_v7.bad_blank_rc",
            optimizer_version="1.0.0",
            state_version=1,
            params={},
            restore_compatibility="   ",
        )

    # 3D. Typed parameter equality & identity digest distinction (flag=True != flag=1)
    cfg_flag_int = make_compact_single_state_config(
        total_steps=1,
        precision_preset="fp32_verification",
        loss_id="m4_v7.typed_flag_loss",
        loss_version="1.0.0",
        loss_params={"flag": 1},
        loss_scope="m4_v7.typed_flag_v1",
    )
    cfg_flag_bool = make_compact_single_state_config(
        total_steps=1,
        precision_preset="fp32_verification",
        loss_id="m4_v7.typed_flag_loss",
        loss_version="1.0.0",
        loss_params={"flag": True},
        loss_scope="m4_v7.typed_flag_v1",
    )
    chk_int = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_flag_int),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(TYPED_FLAG_LOSS_REF)),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    chk_bool = api.check(
        Request(operation="check", inputs={"target_operation": "run"}, config=cfg_flag_bool),
        extensions=ExtensionBindings(opt_loss=ExtensionRef(TYPED_FLAG_LOSS_REF)),
        adapter=LoadedParamsShapedCpuAdapter(),
    )
    dig_int = chk_int.payload["extensions"]["opt_loss"]["identity_digest"]
    dig_bool = chk_bool.payload["extensions"]["opt_loss"]["identity_digest"]
    assert dig_int != dig_bool, (
        f"Astra4 violation: flag=1 and flag=True produced identical identity_digest={dig_int!r}"
    )

    # Config declares flag=1 while implementation metadata claims flag=True -> MUST reject CONTRACT!
    cfg_mismatch = copy.deepcopy(cfg_flag_int)
    cfg_mismatch["loss"]["params"] = {"flag": 1, "force_meta_flag": True}
    with pytest.raises(HallucinationLabError) as ei_tm:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_mismatch),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(TYPED_FLAG_LOSS_REF)),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert ei_tm.value.diagnostic.code == ErrorCode.CONTRACT, (
        f"Astra4 violation: config flag=1 vs metadata flag=True should fail CONTRACT, got {ei_tm.value.diagnostic}"
    )


# ---------------------------------------------------------------------------
# Group 4 — Error staging/order, huge
#           ints, heterogeneous inputs, active schedule LR precision, schema
#           matching, and score candidate CONFIG before prepare_problem CONTRACT
# ---------------------------------------------------------------------------


def test_v7_astra5_astra6_neon_p2_error_staging_order_and_schedule_precision(tmp_path: Path) -> None:
    """Verify error staging/order, huge-int CONFIG handling, active effective-LR precision, schema path matching, and score candidate ordering."""
    dummy_weights = tmp_path / "dummy_af3.bin"
    dummy_weights.write_bytes(b"placeholder")
    base_cfg = make_compact_single_state_config(total_steps=2, weights_path=str(dummy_weights))
    good_toml = write_toml_config(tmp_path / "good_v7.toml", base_cfg)

    # --- Duplicate --set USAGE is lexicographically deterministic regardless of encounter order ---
    p_dup_1 = _run_real_cli(
        [
            "check",
            "--operation",
            "score",
            "--config",
            str(good_toml),
            "--set",
            "run.root_seed=1",
            "--set",
            "run.root_seed=2",
            "--set",
            "eval.recycle_count=1",
            "--set",
            "eval.recycle_count=2",
        ]
    )
    p_dup_2 = _run_real_cli(
        [
            "check",
            "--operation",
            "score",
            "--config",
            str(good_toml),
            "--set",
            "eval.recycle_count=1",
            "--set",
            "eval.recycle_count=2",
            "--set",
            "run.root_seed=1",
            "--set",
            "run.root_seed=2",
        ]
    )
    assert p_dup_1.returncode == 2 and p_dup_2.returncode == 2
    e_dup_1 = _parse_single_json(p_dup_1.stderr)["error"]
    e_dup_2 = _parse_single_json(p_dup_2.stderr)["error"]
    assert e_dup_1["code"] == "USAGE" and e_dup_1["field"] == "eval.recycle_count", f"Order 1 wrong: {e_dup_1}"
    assert e_dup_2["code"] == "USAGE" and e_dup_2["field"] == "eval.recycle_count", f"Order 2 wrong: {e_dup_2}"

    # --- Invalid TOML syntax fires config.syntax BEFORE Request.version=2 config.version ---
    bad_toml = tmp_path / "not_valid_toml.md"
    bad_toml.write_text("# Not TOML\nthis is [broken toml\n", encoding="utf-8")
    with pytest.raises(HallucinationLabError) as ei_vs:
        api.check(
            Request(
                operation="check",
                version=2,
                inputs={"target_operation": "run", "config_path": str(bad_toml)},
            )
        )
    assert ei_vs.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_vs.value.diagnostic.phase == "config.syntax", (
        f"Astra5-b violation: expected config.syntax before config.version, got {ei_vs.value.diagnostic}"
    )

    # --- Huge finite Python int (10**320) in float field -> CONFIG (2), NOT INTERNAL/OverflowError ---
    huge_cfg = copy.deepcopy(base_cfg)
    huge_cfg["problem"]["init_std"] = 10**320
    with pytest.raises(HallucinationLabError) as ei_huge_py:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=huge_cfg),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        )
    assert ei_huge_py.value.diagnostic.code == ErrorCode.CONFIG, (
        f"Astra5-c violation: expected CONFIG for 10**320, got {ei_huge_py.value.diagnostic}"
    )
    assert ei_huge_py.value.diagnostic.field == "problem.init_std"

    huge_str = "1" + ("0" * 320)
    p_huge_cli = _run_real_cli(
        [
            "check",
            "--operation",
            "score",
            "--config",
            str(good_toml),
            "--set",
            f"problem.init_std={huge_str}",
        ]
    )
    assert p_huge_cli.returncode == 2, f"Astra5-c CLI expected rc=2, got {p_huge_cli.returncode}: {p_huge_cli.stderr}"
    e_huge_cli = _parse_single_json(p_huge_cli.stderr)["error"]
    assert e_huge_cli["code"] == "CONFIG" and e_huge_cli["field"] == "problem.init_std"

    # --- Heterogeneous non-str inputs keys ({1: 1, "a": 2}) -> USAGE (2), NOT INTERNAL/TypeError ---
    with pytest.raises(HallucinationLabError) as ei_het:
        api.execute(Request(operation="stop", inputs={1: 1, "a": 2}))  # type: ignore[dict-item]
    assert ei_het.value.diagnostic.code == ErrorCode.USAGE, (
        f"Astra5-d violation: expected USAGE for mixed-type inputs keys, got {ei_het.value.diagnostic}"
    )
    assert ei_het.value.diagnostic.field == "inputs"

    # --- Active effective-LR schedule precision guard ---
    # 6a. Negative: constant schedule.learning_rate=1e100 (default scale=1) overflows float32.
    #     - Direct resolve_config (no READ hook): CONFIG on schedule.
    #     - Default AF3 API with missing weights_path: M1 §5 READ(model.weights_path) precedes CONFIG.
    #     - Custom adapter (ignores weights_path) and default AF3 API/CLI with readable dummy weights
    #       (zero weight-content reads): CONFIG(config.merged) on schedule.
    cfg_sched_ovf = make_compact_single_state_config(
        total_steps=2,
        precision_preset="fp32_verification",
        optimizer_id="hallucination_lab.sgd",
        optimizer_params={"learning_rate": 0.1},
    )
    cfg_sched_ovf["model"]["weights_path"] = str(tmp_path / "missing_weights_read_first.bin")
    cfg_sched_ovf["schedule"] = {"kind": "constant", "total_steps": 2, "learning_rate": 1e100}
    with pytest.raises(HallucinationLabError) as ei_s6:
        hl_config.resolve_config(config=cfg_sched_ovf, operation="run")
    assert ei_s6.value.diagnostic.code == ErrorCode.CONFIG
    assert "schedule" in str(ei_s6.value.diagnostic.field)

    with pytest.raises(HallucinationLabError) as ei_s6_read:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_sched_ovf),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
        )
    assert ei_s6_read.value.diagnostic.code == ErrorCode.READ
    assert ei_s6_read.value.diagnostic.field == "model.weights_path"

    with pytest.raises(HallucinationLabError) as ei_s6_custom:
        api.check(
            Request(operation="check", inputs={"target_operation": "run"}, config=cfg_sched_ovf),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert ei_s6_custom.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_s6_custom.value.diagnostic.phase == "config.merged"
    assert "schedule" in str(ei_s6_custom.value.diagnostic.field)

    cfg_sched_ovf_readable = copy.deepcopy(cfg_sched_ovf)
    cfg_sched_ovf_readable["model"]["weights_path"] = str(dummy_weights)
    import builtins as _builtins

    _target_w = dummy_weights.resolve()
    _orig_open = _builtins.open
    _orig_path_open = Path.open

    class _NoReadWeightsHandle:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __enter__(self) -> Any:
            self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

        def close(self) -> None:
            self._inner.close()

        def read(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Weight contents must not be read during schedule-overflow preflight")

        read1 = readinto = readline = readlines = __iter__ = read

    def _guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        h = _orig_open(file, *args, **kwargs)
        try:
            if isinstance(file, (str, os.PathLike)) and Path(os.fspath(file)).resolve() == _target_w:
                return _NoReadWeightsHandle(h)
        except OSError:
            pass
        return h

    def _guarded_path_open(self_p: Path, *args: Any, **kwargs: Any) -> Any:
        h = _orig_path_open(self_p, *args, **kwargs)
        try:
            if self_p.resolve() == _target_w:
                return _NoReadWeightsHandle(h)
        except OSError:
            pass
        return h

    with pytest.MonkeyPatch.context() as mp_w:
        mp_w.setattr(_builtins, "open", _guarded_open)
        mp_w.setattr(Path, "open", _guarded_path_open)
        with pytest.raises(HallucinationLabError) as ei_s6_api:
            api.check(
                Request(operation="check", inputs={"target_operation": "run"}, config=cfg_sched_ovf_readable),
                extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            )
    assert ei_s6_api.value.diagnostic.code == ErrorCode.CONFIG
    assert ei_s6_api.value.diagnostic.phase == "config.merged"
    assert "schedule" in str(ei_s6_api.value.diagnostic.field)

    toml_s6_ovf = write_toml_config(tmp_path / "sched_ovf_v7.toml", cfg_sched_ovf_readable)
    cli_s6_ovf = _run_real_cli(
        ["check", "--operation", "run", "--config", str(toml_s6_ovf), "--loss-impl", PURE_HARD_LOSS_REF]
    )
    assert cli_s6_ovf.returncode == 2, f"Expected rc=2 for schedule overflow CLI, got {cli_s6_ovf.stderr}"
    e_s6_cli = _parse_single_json(cli_s6_ovf.stderr)["error"]
    assert e_s6_cli["code"] == "CONFIG" and e_s6_cli["phase"] == "config.merged"
    assert "schedule" in str(e_s6_cli["field"])

    # 6b. Positive: inactive overridden optimizer.params.learning_rate=1e100 is NOT rejected
    cfg_overridden = copy.deepcopy(base_cfg)
    cfg_overridden["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": {"learning_rate": 1e100}}
    cfg_overridden["schedule"] = {"kind": "constant", "total_steps": 2, "learning_rate": 0.1}
    rc_ov = hl_config.resolve_config(config=cfg_overridden, operation="run")
    assert rc_ov.effective["schedule"]["learning_rate"] == 0.1

    # 6c. Positive: compensating finite factors 1e100 * 1e-100 == 1.0 are NOT rejected
    cfg_comp = copy.deepcopy(base_cfg)
    cfg_comp["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": {"learning_rate": 0.1}}
    cfg_comp["schedule"] = {
        "kind": "constant",
        "total_steps": 2,
        "learning_rate": 1e100,
        "opt_params": {"lr_scale": 1e-100},
    }
    rc_comp = hl_config.resolve_config(config=cfg_comp, operation="run")
    assert rc_comp.effective["schedule"]["learning_rate"] == 1e100

    # 6d. Positive: score operation and custom user optimizers remain unaffected
    rc_sc = hl_config.resolve_config(config=cfg_sched_ovf, operation="score")
    assert rc_sc.effective["schedule"]["learning_rate"] == 1e100

    # --- Known schema path optimizer.params.b2 preserved verbatim while unknown redacted ---
    p_p21_known = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(good_toml),
            "--set",
            "optimizer.params.b2=0.9",
            "--set",
            "optimizer.params.b2=0.99",
        ]
    )
    assert p_p21_known.returncode == 2
    e_p21_known = _parse_single_json(p_p21_known.stderr)["error"]
    assert e_p21_known["code"] == "USAGE" and e_p21_known["field"] == "optimizer.params.b2", (
        f"Neon P2-1 violation: expected exact 'optimizer.params.b2', got {e_p21_known}"
    )

    p_p21_unk = _run_real_cli(
        [
            "check",
            "--operation",
            "run",
            "--config",
            str(good_toml),
            "--set",
            "optimizer.params.SECRET_ALPHA_KEY=1",
        ]
    )
    assert p_p21_unk.returncode == 2
    e_p21_unk = _parse_single_json(p_p21_unk.stderr)["error"]
    assert e_p21_unk["code"] == "CONFIG" and e_p21_unk["field"] == "optimizer.params"
    assert "SECRET_ALPHA_KEY" not in p_p21_unk.stderr

    # --- score candidate syntax/structure CONFIG precedes prepare_problem CONTRACT ---
    bad_cand_json = tmp_path / "malformed_candidate.json"
    bad_cand_json.write_text("{not valid json", encoding="utf-8")

    # Config with valid schema but a problem contract error in prepare_problem (binding exceeds chain length)
    bad_prob_cfg = make_compact_single_state_config(total_steps=1, weights_path=str(dummy_weights))
    bad_prob_cfg["problem"]["states"][0]["design_bindings"][0]["start_index"] = 999
    bad_prob_toml = write_toml_config(tmp_path / "bad_prob_for_p22.toml", bad_prob_cfg)

    with pytest.raises(HallucinationLabError) as ei_p22_file:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "score",
                    "config_path": str(bad_prob_toml),
                    "candidate_path": str(bad_cand_json),
                },
            ),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert ei_p22_file.value.diagnostic.code == ErrorCode.CONFIG, (
        f"Neon P2-2 violation (candidate_path syntax): expected CONFIG before prepare_problem CONTRACT, "
        f"got {ei_p22_file.value.diagnostic}"
    )

    with pytest.raises(HallucinationLabError) as ei_p22_inline:
        api.check(
            Request(
                operation="check",
                inputs={
                    "target_operation": "score",
                    "config_path": str(bad_prob_toml),
                    "candidate": {"var_seqs": "not_a_mapping"},
                },
            ),
            extensions=ExtensionBindings(opt_loss=ExtensionRef(PURE_HARD_LOSS_REF)),
            adapter=LoadedParamsShapedCpuAdapter(),
        )
    assert ei_p22_inline.value.diagnostic.code == ErrorCode.CONFIG, (
        f"Neon P2-2 violation (inline candidate structure): expected CONFIG before prepare_problem CONTRACT, "
        f"got {ei_p22_inline.value.diagnostic}"
    )
