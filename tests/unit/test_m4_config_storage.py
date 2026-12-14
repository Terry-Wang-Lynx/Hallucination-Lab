"""Dedicated unit & counterexample regression tests for M4 config.py and storage.py.

Focuses strictly on public contracts and failure modes specified in M1 §1, §3–§5,
and M1-core-contracts:
- Zero eager JAX/NumPy/ml_dtypes/AF3 imports and strict one-way dependency DAG.
- Unified per-phase lexicographic first-error selection without changing inter-phase order.
- Raw base errors never masked by overrides (built-in Adam/SGD, retain_distograms, precision).
- Immutable version/identity override protection including parent table clearing/replacement.
- Symmetric parent-child / duplicate override conflict rejection and strict mapping key types.
- Single authoritative CONFIG_SCHEMA coverage (nested states/chains/templates/bindings/refs,
  schedule phases/curves/adaptive_plateau/presets, eval.loss, built-in optimizer params) and
  per-field provenance tracking.
- Safe default diagnostic summaries (zero raw input/secret/path/traceback leaks) preserving
  Python exception chains.
- Lossless pickle-free NPZ codec: 0-D shape=(), IEEE-754 bfloat16 finiteness & dtype
  restoration without importing JAX, legal user variable names including 'file'.
- Recursive frozen-mapping JSON thawing and full reversible custom optimizer_state_host
  persistence (nested mappings/lists/tuples/escaped keys + numeric arrays/0-D/bfloat16).
- True content-addressed Distogram persistence (per_step distinct logits never aliased).
- Immutable confirmed snapshots on duplicate same-commit_seq checkpoints.
- Control request version/run_id enforcement and committed-manifest binding for DONE.
- Exact confirmed manifest_relpath & complete artifact verification on snapshot resume.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from hallucination_lab.config import (
    CONFIG_SCHEMA,
    IMMUTABLE_OVERRIDE_PATHS,
    load_toml_config,
    nest_dotted_overrides,
    parse_override_assignment,
    resolve_config,
    resolve_run_config,
    validate_export_format,
)
from hallucination_lab.contracts import (
    CandidateEval,
    DiscreteCandidate,
    DistogramOutput,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardDecision,
    PrecisionPolicy,
    RequestStatus,
    RunStatus,
    diagnostic_to_dict,
)
from hallucination_lab.storage import (
    JobStore,
    candidate_eval_to_dict,
    eval_protocol_from_dict,
    eval_protocol_to_dict,
    load_and_verify_snapshot,
    load_arrays_npz_strict,
    load_run_state,
    read_json_strict,
    save_arrays_npz_atomic,
    submit_control_request,
)

SOURCE_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = SOURCE_ROOT / "src" / "hallucination_lab"

_AF3_ALPHABET_DIGEST = hashlib.sha256(
    json.dumps(
        list("ARNDCQEGHILKMFPSTWYV"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
).hexdigest()


def _minimal_run_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "version": 1,
        "run": {"root_seed": 7, "retain_distograms": True},
        "model": {"backend": "af3", "num_msa": 64},
        "precision": {
            "param_dtype": "float32",
            "model_weights_storage_dtype": "float32",
            "model_compute_dtype": "float32",
            "output_dtype": "float32",
            "loss_dtype": "float32",
        },
        "eval": {"atomic_feature_mode": "dynamic_argmax", "recycle_count": 0, "rng_policy": "fixed"},
        "problem": {
            "design_vars": {"v0": 2},
            "states": [
                {
                    "state_id": "s0",
                    "chains": [{"kind": "protein", "chain_id": "A", "sequence": "ACDE"}],
                    "design_bindings": [
                        {"var_id": "v0", "var_indices": [0, 1], "chain_id": "A", "residue_indices": [0, 1]}
                    ],
                }
            ],
        },
        "schedule": {
            "kind": "phased",
            "phases": [{"phase_id": "p0", "steps": 2, "mode": "soft", "soft_weight": 1.0, "hard_weight": 0.0}],
        },
        "loss": {"id": "test.loss_a", "version": "1.0.0", "params": {"w": 1.0}},
        "optimizer": {"id": "hallucination_lab.adam", "version": "1.0.0", "params": {"learning_rate": 0.1}},
    }
    cfg.update(overrides)
    return cfg


def _make_distogram(fill_logits: float, *, dtype: Any = np.float32) -> DistogramOutput:
    logits = np.full((3, 3, 64), fill_logits, dtype=dtype)
    probs = np.full((3, 3, 64), 1.0 / 64.0, dtype=np.float32)
    return DistogramOutput(
        logits=logits,
        probs=probs,
        bin_edges=np.linspace(2.3125, 21.6875, 63, dtype=np.float32),
        contact_probs=np.full((3, 3), 0.25, dtype=np.float32),
        pair_valid_mask=np.ones((3, 3), dtype=bool),
        topology_digest="t" * 64,
        atom_map_digest="a" * 64,
        identity_digest="i" * 64,
    )



def _v8_write_valid_static_configs(
    store: Any,
    proto: Any,
    *,
    total_steps: int = 1,
    state_ids: tuple[str, ...] = ("s0",),
    design_vars: Mapping[str, int] | None = None,
    extra_problem_spec: Mapping[str, Any] | None = None,
) -> str:
    """Write schema-valid v8 static config artifacts and return canonical config_digest."""
    from hallucination_lab.contracts import SCHEMA_VERSION as _SV, sha256_canonical_json as _sha_canon
    from hallucination_lab.storage import eval_protocol_to_dict as _ep_to_dict

    sched_cfg: dict[str, Any] = {
        "kind": "constant",
        "total_steps": int(total_steps),
        "mode": "logits" if total_steps > 0 else "hard",
        "alpha": 1.0,
        "temperature": 1.0,
        "soft_weight": 0.0,
        "hard_weight": 0.0 if total_steps > 0 else 1.0,
        "atomic_feature_mode": "dynamic_argmax",
        "recycle_count": 0,
    }
    effective: dict[str, Any] = {"version": _SV, "schedule": sched_cfg}
    cfg_dig = _sha_canon(effective)
    prob_doc: dict[str, Any] = {
        "version": _SV,
        "aa_alphabet": list("ARNDCQEGHILKMFPSTWYV"),
        "root_seed": 0,
        "init_mode": "sequence",
        "design_vars": dict(design_vars) if design_vars is not None else {"v0": 2},
        "states": [{"state_id": sid} for sid in state_ids],
    }
    if extra_problem_spec:
        for k, v in extra_problem_spec.items():
            if k == "states" and not v:
                continue
            prob_doc[k] = v
    store.write_static_json(
        "config/resolved_config.json",
        {"version": _SV, "config_digest": cfg_dig, "effective": effective, "sources": {}},
    )
    store.write_static_json("config/problem_spec.json", prob_doc)
    store.write_static_json(
        "config/schedule_spec.json",
        {"version": _SV, "planned_total_steps": int(total_steps), **sched_cfg},
    )
    store.write_static_json("config/eval_protocol.json", _ep_to_dict(proto))
    return cfg_dig


def _v8_valid_opt_step(source_step: int, *, opt_loss: float = 0.75) -> dict[str, Any]:
    from hallucination_lab.contracts import SCHEMA_VERSION as _SV

    return {
        "version": _SV,
        "source_step": int(source_step),
        "commit_seq": int(source_step) + 1,
        "opt_loss": float(opt_loss),
        "opt_terms": {"loss": float(opt_loss)},
        "phase_id": "p_logits",
        "seq_rep_mode": "logits",
        "atomic_feature_mode": "dynamic_argmax",
        "recycle_count": 0,
        "grad_record": None,
    }


def _build_confirmed_snapshot_run(
    run_dir: Path,
    *,
    run_id: str = "run_snap_001",
    optimizer_state_host: dict[str, Any] | None = None,
    design_vars: dict[str, Any] | None = None,
    with_distogram: bool = True,
    with_opt_step: bool = True,
) -> tuple[dict[str, Any], EvalProtocol, HardDecision, dict[str, Any]]:
    store = JobStore.create_exclusive(run_dir, run_id=run_id)
    try:
        pol = PrecisionPolicy.fp32_verification()
        proto = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=pol,
            loss_id="test.loss",
            loss_version="1.0.0",
            loss_params={"nested": {"alpha": 0.5, "tags": ["a", "b"]}},
            comparability_scope="scope_v1",
        )
        proto_dig = proto.eval_protocol_digest
        cfg_dig = _v8_write_valid_static_configs(store, proto, total_steps=1, state_ids=("s0",), design_vars={"v0": 2})

        cand = DiscreteCandidate(
            var_seqs={"v0": "AC"},
            state_chain_seqs={"s0": {"A": "ACDE"}},
            ligand_digests={"s0": {}},
            alphabet_digest=_AF3_ALPHABET_DIGEST,
        )
        drefs0 = (
            {"s0": store.save_distogram_artifact("s0", _make_distogram(1.0), seq_digest=cand.seq_digest, eval_protocol_digest=proto_dig)}
            if with_distogram
            else {}
        )
        drefs1 = (
            {"s0": store.save_distogram_artifact("s0", _make_distogram(2.0), seq_digest=cand.seq_digest, eval_protocol_digest=proto_dig)}
            if with_distogram
            else {}
        )
        ev0 = CandidateEval(
            commit_seq=0,
            source_step=0,
            candidate=cand,
            eval_score=1.0,
            eval_terms={"t": 1.0},
            eval_direction="minimize",
            eval_protocol_digest=proto_dig,
            topology_digests={"s0": "t" * 64},
            atom_map_digests={"s0": "a" * 64},
            identity_digests={"s0": "i" * 64},
            distogram_refs=drefs0,
            cache_hit=False,
        )
        ev1 = CandidateEval(
            commit_seq=1,
            source_step=1,
            candidate=cand,
            eval_score=0.5,
            eval_terms={"t": 0.5},
            eval_direction="minimize",
            eval_protocol_digest=proto_dig,
            topology_digests={"s0": "t" * 64},
            atom_map_digests={"s0": "a" * 64},
            identity_digests={"s0": "i" * 64},
            distogram_refs=drefs1,
            cache_hit=False,
        )
        store.write_commit(ev0, distogram_file_refs=drefs0)
        store.write_commit(ev1, distogram_file_refs=drefs1)
        if with_opt_step:
            store.write_opt_step(0, _v8_valid_opt_step(0, opt_loss=0.75))

        from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

        sched_host, rng_host = make_valid_snapshot_schedule_and_rng(step_index=1, total_steps=1, root_seed=0)
        hd = HardDecision(
            step_index=1,
            var_hard_aa_ids={"v0": (0, 4)},
            discrete_candidate=cand,
            projection_mode="logits_argmax",
            schedule_digest=sched_host["schedule_digest"],
            rng_key_digest=rng_host["rep_key_digest"],
        )
        ev0_d = candidate_eval_to_dict(ev0, distogram_file_refs=drefs0)
        ev1_d = candidate_eval_to_dict(ev1, distogram_file_refs=drefs1)
        snap_kwargs = dict(
            commit_seq=1,
            step_index=1,
            design_vars=design_vars if design_vars is not None else {"v0": np.zeros((2, 20), dtype=np.float32)},
            optimizer_state_host=optimizer_state_host if optimizer_state_host is not None else {"step": 1},
            schedule_state_host=sched_host,
            schedule_extra_arrays=None,
            rng_state=rng_host,
            hard_decision=hd,
            parent_history_dicts=[ev0_d, ev1_d],
            final_eval_dict=ev1_d,
            best_eval_dict=ev1_d,
            compatibility={"extensions": {}},
            eval_protocol_digest=proto_dig,
            alphabet_digest=_AF3_ALPHABET_DIGEST,
            precision_policy_digest=pol.policy_digest,
        )
        snap_entry = store.write_snapshot(**snap_kwargs)
        store.publish_revision(
            run_status=RunStatus.STOPPED,
            config_digest=cfg_dig,
            input_digest="a" * 64,
            eval_protocol_digest=proto_dig,
            provenance={"source": "unit_test"},
            resumable=True,
            non_resumable_reasons=(),
            parent_ref=None,
            latest_commit_seq=1,
            num_commits=2,
            num_opt_steps=1 if with_opt_step else 0,
            final_result=None,
            best_result=None,
            results_status_note="stopped",
            stopped_early=True,
            stop_reason="test",
            exportable=False,
            elapsed_seconds=0.05,
            diagnostic=None,
            control_requests=[],
        )
        return snap_entry, proto, hd, snap_kwargs
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 1. Module import isolation & static DAG boundaries
# ---------------------------------------------------------------------------

def test_public_module_import_isolation_no_jax_numpy_af3() -> None:
    """Importing contracts/config/storage must NEVER initialize JAX, NumPy, ml_dtypes, or AF3."""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(SOURCE_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, hallucination_lab.contracts, hallucination_lab.config, hallucination_lab.storage; "
                "bad = [m for m in ('jax', 'jaxlib', 'numpy', 'ml_dtypes', 'alphafold3') if m in sys.modules]; "
                "assert not bad, f'Forbidden eager imports: {bad}'; "
                "print('ISOLATION_OK')"
            ),
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=20.0,
    )
    assert proc.returncode == 0, f"Isolation check failed:\n{proc.stderr}"
    assert "ISOLATION_OK" in proc.stdout

    # Static AST check: no forbidden imports or pickle/eval/exec anywhere in config.py / storage.py
    forbidden_roots = {
        "jax", "jaxlib", "alphafold3", "pickle", "dill", "cloudpickle",
        "hallucination_lab.core", "hallucination_lab.runtime",
        "hallucination_lab.api", "hallucination_lab.cli",
        "hallucination_lab.reports", "hallucination_lab.results",
    }
    for fname in ("config.py", "storage.py"):
        tree = ast.parse((PKG_ROOT / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(
                        alias.name == f or alias.name.startswith(f + ".") for f in forbidden_roots
                    ), f"{fname} illegally imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(
                    node.module == f or node.module.startswith(f + ".") for f in forbidden_roots
                ), f"{fname} illegally imports from {node.module}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in ("eval", "exec"), f"{fname} calls {node.func.id}"


# ---------------------------------------------------------------------------
# 2. config.py: phase precedence & lexicographic first-error sorting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("case_id", "expected_phase", "expected_field"),
    [
        ("version_beats_a_unknown", "config.version", "version"),
        ("base_beats_overrides", "config.base", "run.root_seed"),
        ("base_loss_id_beats_top_z_unknown", "config.base", "loss.id"),
        ("base_top_a_unknown_beats_loss_id", "config.base", "config"),
        ("base_same_sec_root_seed_beats_z_unknown", "config.base", "run.root_seed"),
        ("base_builtin_opt_b1_beats_z_unknown", "config.base", "optimizer.params.b1"),
        ("override_model_beats_z_unknown", "config.overrides", "model.num_msa"),
        ("override_model_beats_imm_optimizer_id", "config.overrides", "model.num_msa"),
        ("override_eval_loss_null_beats_run_root_seed", "config.overrides", "eval.loss"),
        ("merged_loss_beats_problem_states", "config.merged", "loss"),
        ("merged_eval_loss_id_beats_loss_and_states", "config.merged", "eval.loss.id"),
        ("merged_sgd_nesterov_beats_problem_states", "config.merged", "optimizer.params.nesterov"),
    ],
)
def test_config_phase_precedence_and_lexicographic_first_error(
    case_id: str,
    expected_phase: str,
    expected_field: str,
) -> None:
    cfg = _minimal_run_config()
    overrides: dict[str, Any] | None = None
    op: Any = "run"

    if case_id == "version_beats_a_unknown":
        cfg["version"] = 2
        cfg["a_unknown"] = True
    elif case_id == "base_beats_overrides":
        cfg["run"]["root_seed"] = "bad"
        overrides = {"a_unknown": 1}
    elif case_id == "base_loss_id_beats_top_z_unknown":
        cfg["z_unknown"] = True
        cfg["loss"]["id"] = 123
    elif case_id == "base_top_a_unknown_beats_loss_id":
        cfg["a_unknown"] = True
        cfg["loss"]["id"] = 123
    elif case_id == "base_same_sec_root_seed_beats_z_unknown":
        cfg["run"]["z_unknown"] = 1
        cfg["run"]["root_seed"] = "bad"
    elif case_id == "base_builtin_opt_b1_beats_z_unknown":
        cfg["optimizer"]["params"] = {"z_unknown": 1, "b1": 2.0}
    elif case_id == "override_model_beats_z_unknown":
        overrides = {"z_unknown": 1, "model": {"num_msa": 0}}
    elif case_id == "override_model_beats_imm_optimizer_id":
        overrides = {"optimizer": {"id": "other.opt"}, "model": {"num_msa": 0}}
    elif case_id == "override_eval_loss_null_beats_run_root_seed":
        cfg["eval"]["loss"] = {"id": "test.eval_b", "version": "1.0.0"}
        overrides = {"eval": {"loss": None}, "run": {"root_seed": "bad"}}
    elif case_id == "merged_loss_beats_problem_states":
        del cfg["loss"]
        del cfg["problem"]["states"]
    elif case_id == "merged_eval_loss_id_beats_loss_and_states":
        cfg["eval"]["loss"] = {}
        del cfg["loss"]
        del cfg["problem"]["states"]
    elif case_id == "merged_sgd_nesterov_beats_problem_states":
        cfg["optimizer"] = {"id": "hallucination_lab.sgd", "version": "1.0.0", "params": {"nesterov": True}}
        del cfg["problem"]["states"]
    else:
        raise AssertionError(case_id)

    with pytest.raises(HallucinationLabError) as exc:
        resolve_config(config=cfg, overrides=overrides, operation=op)
    diag = exc.value.diagnostic
    assert diag.code == ErrorCode.CONFIG
    assert diag.phase == expected_phase
    assert diag.field == expected_field
    if case_id == "base_top_a_unknown_beats_loss_id":
        assert "a_unknown" not in str(diag.field)
        assert "a_unknown" not in str(diag.message)
        assert "unknown" in diag.message.lower()


def test_m3_resolve_run_config_same_phase_sorting() -> None:
    """M3 resolve_run_config must also report lexicographically first error within base/overrides."""
    with pytest.raises(HallucinationLabError) as exc:
        resolve_run_config({"z_unknown": 1, "eval_recycle_count": -1})
    assert exc.value.diagnostic.code == ErrorCode.CONFIG
    assert exc.value.diagnostic.field == "eval_recycle_count"

    with pytest.raises(HallucinationLabError) as exc_ov:
        resolve_run_config({"root_seed": 1}, overrides={"version": 1, "eval_recycle_count": -1})
    assert exc_ov.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_ov.value.diagnostic.field == "eval_recycle_count"


# ---------------------------------------------------------------------------
# 3. config.py: raw base errors cannot be masked by overrides
# ---------------------------------------------------------------------------

def test_raw_base_errors_not_masked_by_overrides() -> None:
    # Adam explicit ID: string & negative learning_rate cannot be masked
    for bad_lr in ("oops", -1.0):
        cfg = _minimal_run_config()
        cfg["optimizer"]["params"] = {"learning_rate": bad_lr}
        with pytest.raises(HallucinationLabError) as exc:
            resolve_config(config=cfg, overrides={"optimizer": {"params": {"learning_rate": 0.1}}})
        assert exc.value.diagnostic.code == ErrorCode.CONFIG
        assert exc.value.diagnostic.phase == "config.base"
        assert exc.value.diagnostic.field == "optimizer.params.learning_rate"

    # Omitted optimizer.id defaults to built-in Adam -> still validated in config.base!
    cfg_def_opt = _minimal_run_config()
    cfg_def_opt["optimizer"] = {"params": {"learning_rate": -0.5}}
    with pytest.raises(HallucinationLabError) as exc_def:
        resolve_config(config=cfg_def_opt, overrides={"optimizer": {"params": {"learning_rate": 0.1}}})
    assert exc_def.value.diagnostic.phase == "config.base"
    assert exc_def.value.diagnostic.field == "optimizer.params.learning_rate"

    # SGD explicit nesterov=True + momentum=0.0 in base cannot be masked
    cfg_sgd_bad = _minimal_run_config()
    cfg_sgd_bad["optimizer"] = {
        "id": "hallucination_lab.sgd",
        "version": "1.0.0",
        "params": {"nesterov": True, "momentum": 0.0},
    }
    with pytest.raises(HallucinationLabError) as exc_sgd:
        resolve_config(config=cfg_sgd_bad, overrides={"optimizer": {"params": {"momentum": 0.9}}})
    assert exc_sgd.value.diagnostic.phase == "config.base"
    assert exc_sgd.value.diagnostic.field == "optimizer.params.nesterov"

    # SGD nesterov=True (omitting momentum in base) CAN be completed via override momentum=0.9
    cfg_sgd_partial = _minimal_run_config()
    cfg_sgd_partial["optimizer"] = {
        "id": "hallucination_lab.sgd",
        "version": "1.0.0",
        "params": {"nesterov": True},
    }
    rc_ok = resolve_config(config=cfg_sgd_partial, overrides={"optimizer": {"params": {"momentum": 0.9}}})
    assert rc_ok.effective["optimizer"]["params"]["momentum"] == 0.9
    assert rc_ok.sources["optimizer.params.momentum"] == "override"
    assert rc_ok.sources["optimizer.params.nesterov"] == "config"

    # run.retain_distograms=False in base for operation='run' cannot be masked by override True
    cfg_no_dg = _minimal_run_config()
    cfg_no_dg["run"]["retain_distograms"] = False
    with pytest.raises(HallucinationLabError) as exc_dg:
        resolve_config(config=cfg_no_dg, overrides={"run": {"retain_distograms": True}}, operation="run")
    assert exc_dg.value.diagnostic.phase == "config.base"
    assert exc_dg.value.diagnostic.field == "run.retain_distograms"

    # Incompatible precision pair in base cannot be masked by override
    cfg_bad_prec = _minimal_run_config()
    cfg_bad_prec["precision"]["model_compute_dtype"] = "float32"
    cfg_bad_prec["precision"]["model_weights_storage_dtype"] = "native_mixed_bf16_fp32"
    with pytest.raises(HallucinationLabError) as exc_prec:
        resolve_config(
            config=cfg_bad_prec,
            overrides={"precision": {"model_weights_storage_dtype": "float32"}},
        )
    assert exc_prec.value.diagnostic.phase == "config.base"
    assert exc_prec.value.diagnostic.field == "precision"

    # Custom optimizer unknown params remain open (zero arbitrary plugin loading)
    cfg_custom = _minimal_run_config()
    cfg_custom["optimizer"] = {"id": "user.custom_opt", "version": "2.1.0", "params": {"alpha": -5.0}}
    rc_custom = resolve_config(config=cfg_custom)
    assert rc_custom.effective["optimizer"]["params"]["alpha"] == -5.0


# ---------------------------------------------------------------------------
# 4. config.py: immutable parent replacement/clearing & override conflict symmetry
# ---------------------------------------------------------------------------

def test_immutable_override_parent_clearing_and_valid_param_override() -> None:
    cfg = _minimal_run_config()
    cfg["eval"]["loss"] = {"id": "test.eval_b", "version": "1.0.0", "params": {"w": 1.0}}

    # Clearing eval.loss=None cannot fall back to [loss]
    with pytest.raises(HallucinationLabError) as exc_el:
        resolve_config(config=cfg, overrides={"eval": {"loss": None}})
    assert exc_el.value.diagnostic.code == ErrorCode.CONFIG
    assert exc_el.value.diagnostic.phase == "config.overrides"
    assert exc_el.value.diagnostic.field == "eval.loss"

    # Clearing any top-level identity-owning section is rejected
    for parent_key in ("eval", "loss", "optimizer", "model", "problem"):
        with pytest.raises(HallucinationLabError) as exc_p:
            resolve_config(config=cfg, overrides={parent_key: None})
        assert exc_p.value.diagnostic.code == ErrorCode.CONFIG
        assert exc_p.value.diagnostic.phase == "config.overrides"
        assert exc_p.value.diagnostic.field == parent_key

    # Positive control: overriding non-identity eval.loss.params is allowed
    rc = resolve_config(config=cfg, overrides={"eval": {"loss": {"params": {"w": 2.5}}}})
    assert rc.effective["eval"]["loss"]["id"] == "test.eval_b"
    assert rc.effective["eval"]["loss"]["params"]["w"] == 2.5
    assert rc.sources["eval.loss.params.w"] == "override"


def test_nest_dotted_overrides_symmetric_conflicts_and_parse_validation() -> None:
    conflict_cases = [
        [("run", None), ("run.root_seed", 1)],
        [("run.root_seed", 1), ("run", None)],
        [("run", {}), ("run.root_seed", 1)],
        [("run.root_seed", 1), ("run", {})],
        [("run.root_seed", 1), ("run.root_seed", 2)],
    ]
    for pairs in conflict_cases:
        with pytest.raises(HallucinationLabError) as exc:
            nest_dotted_overrides(pairs)
        assert exc.value.diagnostic.code == ErrorCode.USAGE

    # Sibling overrides succeed
    nested = nest_dotted_overrides([("run.root_seed", 1), ("run.eval_seed", 2)])
    assert nested == {"run": {"root_seed": 1, "eval_seed": 2}}

    # Whitespace inside dotted segments rejected
    with pytest.raises(HallucinationLabError) as exc_ws:
        parse_override_assignment("run . root_seed=1")
    assert exc_ws.value.diagnostic.code == ErrorCode.USAGE


# ---------------------------------------------------------------------------
# 5. config.py: strict mapping key types & element types (no bare TypeError)
# ---------------------------------------------------------------------------

def test_strict_mapping_keys_and_unhashable_alphabet_rejected_cleanly() -> None:
    # Non-string keys colliding under str() must NEVER be coerced/swallowed
    cfg_dv = _minimal_run_config()
    cfg_dv["problem"]["design_vars"] = {1: 2, "1": 3}  # type: ignore[dict-item]
    with pytest.raises(HallucinationLabError) as exc_dv:
        resolve_config(config=cfg_dv)
    assert exc_dv.value.diagnostic.code == ErrorCode.CONFIG

    cfg_is = _minimal_run_config()
    cfg_is["problem"]["init_sequences"] = {1: "AC", "1": "GG"}  # type: ignore[dict-item]
    with pytest.raises(HallucinationLabError) as exc_is:
        resolve_config(config=cfg_is)
    assert exc_is.value.diagnostic.code == ErrorCode.CONFIG

    # Duplicate normalized index keys in fixed_residues / query_to_template_map
    for bad_fixed in ({0: "A", "0": "C"}, {"00": "A", "0": "A"}, {"²": "A"}, {True: "A"}):
        cfg_fr = _minimal_run_config()
        cfg_fr["problem"]["states"][0]["chains"][0]["fixed_residues"] = bad_fixed
        with pytest.raises(HallucinationLabError) as exc_fr:
            resolve_config(config=cfg_fr)
        assert exc_fr.value.diagnostic.code == ErrorCode.CONFIG

    for bad_qmap in ({0: 0, "0": 1}, {True: 0}):
        cfg_tpl = _minimal_run_config()
        cfg_tpl["problem"]["states"][0]["chains"][0]["templates"] = [
            {"mmcif": "data_t\n", "query_to_template_map": bad_qmap}
        ]
        with pytest.raises(HallucinationLabError) as exc_tpl:
            resolve_config(config=cfg_tpl)
        assert exc_tpl.value.diagnostic.code == ErrorCode.CONFIG

    # Unhashable list element inside 20-element aa_alphabet must raise CONFIG, not TypeError
    cfg_aa = _minimal_run_config()
    cfg_aa["problem"]["aa_alphabet"] = [["A"]] + list("RNDCQEGHILKMFPSTWYV")
    with pytest.raises(HallucinationLabError) as exc_aa:
        resolve_config(config=cfg_aa)
    assert exc_aa.value.diagnostic.code == ErrorCode.CONFIG

    # Non-string top-level key must raise CONFIG, not TypeError on sorted()
    cfg_top = _minimal_run_config()
    cfg_top[1] = "bad"  # type: ignore[index]
    with pytest.raises(HallucinationLabError) as exc_top:
        resolve_config(config=cfg_top)
    assert exc_top.value.diagnostic.code == ErrorCode.CONFIG


# ---------------------------------------------------------------------------
# 6. config.py: single authoritative CONFIG_SCHEMA & nested sources provenance
# ---------------------------------------------------------------------------

def test_config_schema_nested_coverage_defaults_and_provenance() -> None:
    required_prefixes = (
        "eval.loss.",
        "problem.states[].",
        "problem.states[].chains[].",
        "problem.states[].chains[].templates[].",
        "problem.states[].design_bindings[].",
        "problem.states[].reference_structures.<name>.",
        "schedule.phases[].",
        "schedule.curve.",
        "schedule.adaptive_plateau.",
        "schedule.constant.",
        "schedule.colabdesign_3stage.",
        "schedule.bindcraft2_3stage.",
        "schedule.switchcraft_4stage.",
        "optimizer.hallucination_lab.adam.params.",
        "optimizer.hallucination_lab.sgd.params.",
    )
    for pref in required_prefixes:
        assert any(p.startswith(pref) for p in CONFIG_SCHEMA), f"CONFIG_SCHEMA missing entries under {pref!r}"

    # Verify nested defaults match CONFIG_SCHEMA and partial adaptive_plateau override keeps base patience
    cfg = _minimal_run_config()
    cfg["schedule"]["adaptive_plateau"] = {"patience": 7}
    rc = resolve_config(
        config=cfg,
        overrides={"schedule": {"adaptive_plateau": {"decay_factor": 0.25}}},
    )
    assert rc.effective["schedule"]["adaptive_plateau"]["patience"] == 7
    assert rc.effective["schedule"]["adaptive_plateau"]["decay_factor"] == 0.25
    assert rc.effective["schedule"]["adaptive_plateau"]["min_delta"] == CONFIG_SCHEMA["schedule.adaptive_plateau.min_delta"].default
    assert rc.sources["schedule.adaptive_plateau.patience"] == "config"
    assert rc.sources["schedule.adaptive_plateau.decay_factor"] == "override"
    assert rc.sources["schedule.adaptive_plateau.min_delta"] == "default"

    # Nested state/chain/phase provenance recorded accurately
    assert rc.effective["problem"]["states"][0]["max_templates"] == CONFIG_SCHEMA["problem.states[].max_templates"].default
    assert rc.sources["problem.states[0].state_id"] == "config"
    assert rc.sources["problem.states[0].max_templates"] == "default"
    assert rc.sources["problem.states[0].chains[0].copy_index"] == "default"
    assert rc.sources["schedule.phases[0].steps"] == "config"
    assert rc.sources["schedule.phases[0].temperature"] == "default"
    assert rc.sources["optimizer.params.learning_rate"] == "config"
    assert rc.sources["optimizer.params.b1"] == "default"

    # Preset schedule defaults synchronized with CONFIG_SCHEMA
    cfg_sc = _minimal_run_config()
    cfg_sc["schedule"] = {"kind": "switchcraft_4stage", "warmup_iters": 5}
    rc_sc = resolve_config(config=cfg_sc)
    assert rc_sc.effective["schedule"]["atomic_feature_mode"] == "fixed_x"
    assert rc_sc.effective["schedule"]["atomic_feature_mode"] == CONFIG_SCHEMA["schedule.switchcraft_4stage.atomic_feature_mode"].default
    assert rc_sc.sources["schedule.warmup_iters"] == "config"
    assert rc_sc.sources["schedule.atomic_feature_mode"] == "default"


# ---------------------------------------------------------------------------
# 7. Safe default diagnostics + preserved exception chains (config & storage)
# ---------------------------------------------------------------------------

def test_safe_diagnostics_redact_secrets_and_preserve_exception_chains(tmp_path: Path) -> None:
    secret = "TOP_SECRET_CREDENTIAL_998877"

    # Config value errors must never echo raw user strings
    for mutator in (
        lambda c: c["run"].__setitem__("root_seed", secret),
        lambda c: c["run"].__setitem__("vjp_mode", secret),
        lambda c: c.__setitem__("version", secret),
        lambda c: c["schedule"].__setitem__("kind", secret),
        lambda c: c["problem"]["states"][0].__setitem__("ref_max_modified_date", secret),
    ):
        cfg = _minimal_run_config()
        mutator(cfg)
        with pytest.raises(HallucinationLabError) as exc:
            resolve_config(config=cfg)
        blob = json.dumps(diagnostic_to_dict(exc.value.diagnostic))
        assert secret not in blob
        assert "Traceback" not in blob

    # Export format error redacts raw value
    with pytest.raises(HallucinationLabError) as exc_fmt:
        validate_export_format(secret)
    assert secret not in json.dumps(diagnostic_to_dict(exc_fmt.value.diagnostic))

    # parse_override_assignment redacts raw literal and preserves TOMLDecodeError cause
    with pytest.raises(HallucinationLabError) as exc_po:
        parse_override_assignment(f"run.root_seed=[{secret}")
    assert secret not in json.dumps(diagnostic_to_dict(exc_po.value.diagnostic))
    assert exc_po.value.__cause__ is not None

    # load_toml_config redacts raw file content and preserves TOMLDecodeError cause
    bad_toml = tmp_path / "secret_bad.toml"
    bad_toml.write_text(f'version = 1\ntoken = "{secret}" = broken\n', encoding="utf-8")
    with pytest.raises(HallucinationLabError) as exc_toml:
        load_toml_config(bad_toml)
    diag_blob = json.dumps(diagnostic_to_dict(exc_toml.value.diagnostic))
    assert secret not in diag_blob
    assert str(tmp_path) not in diag_blob
    assert exc_toml.value.__cause__ is not None

    # storage.read_json_strict redacts raw JSON content and preserves JSONDecodeError cause
    bad_json = tmp_path / "secret_bad.json"
    bad_json.write_text(f'{{"secret": "{secret}", broken}}', encoding="utf-8")
    with pytest.raises(HallucinationLabError) as exc_json:
        read_json_strict(bad_json, field="bad_json")
    j_blob = json.dumps(diagnostic_to_dict(exc_json.value.diagnostic))
    assert secret not in j_blob
    assert str(tmp_path) not in j_blob
    assert exc_json.value.__cause__ is not None


# ---------------------------------------------------------------------------
# 8. storage.py: NPZ 0-D shape=(), bfloat16 finiteness/restore, legal key 'file'
# ---------------------------------------------------------------------------

def test_storage_npz_0d_shapes_bfloat16_and_special_keys(tmp_path: Path) -> None:
    import ml_dtypes

    arrays = {
        "file": np.asarray([[1.25, -2.5]], dtype=np.float32),
        "__hlk_66696c65": np.asarray(9.5, dtype=np.float64),
        "scalar_f64": np.asarray(3.25, dtype=np.float64),
        "scalar_f32": np.asarray(-1.5, dtype=np.float32),
        "scalar_i64": np.asarray(42, dtype=np.int64),
        "scalar_u32": np.asarray(99, dtype=np.uint32),
        "scalar_bool": np.asarray(True, dtype=np.bool_),
        "scalar_bf16": np.asarray(-2.25, dtype=ml_dtypes.bfloat16),
        "mat_bf16": np.asarray([[1.5, -0.125, 0.0], [3.75, -4.0, 2.0]], dtype=ml_dtypes.bfloat16),
        "chain/A.0": np.zeros((0,), dtype=np.float32),
    }
    npz_path = tmp_path / "edge_arrays.npz"
    sha, meta = save_arrays_npz_atomic(npz_path, arrays, tmp_dir=tmp_path)

    for k in ("__hlk_66696c65", "scalar_f64", "scalar_f32", "scalar_i64", "scalar_u32", "scalar_bool", "scalar_bf16"):
        assert meta[k]["shape"] == []

    # Roundtrip WITH expected_meta AND WITHOUT expected_meta (self-describing keys & bfloat16!)
    for exp_meta in (meta, None):
        loaded = load_arrays_npz_strict(npz_path, expected_sha256=sha, expected_meta=exp_meta)
        assert set(loaded.keys()) == set(arrays.keys())
        for k, orig in arrays.items():
            got = loaded[k]
            assert got.shape == orig.shape, f"Shape mismatch for {k}: {got.shape} != {orig.shape}"
            assert str(got.dtype) == str(orig.dtype), f"Dtype mismatch for {k}: {got.dtype} != {orig.dtype}"
            assert got.flags.writeable is False
            assert np.array_equal(got.astype(np.float64), orig.astype(np.float64))

    # Non-finite bfloat16 (including 0-D scalar NaN/Inf) rejected on save (EXECUTION)
    for bad in (float("nan"), float("inf"), float("-inf")):
        bf_scalar = np.asarray(bad, dtype=ml_dtypes.bfloat16)
        with pytest.raises(HallucinationLabError) as exc_s:
            save_arrays_npz_atomic(tmp_path / "bad_bf.npz", {"file": bf_scalar}, tmp_dir=tmp_path)
        assert exc_s.value.diagnostic.code == ErrorCode.EXECUTION

    # Tampered raw uint16 bits for bfloat16 rejected on load (INTEGRITY)
    tampered = tmp_path / "tampered_bf.npz"
    np.savez(tampered, v=np.asarray(0xFF80, dtype=np.uint16))  # -Inf 0-D scalar
    with pytest.raises(HallucinationLabError) as exc_l:
        load_arrays_npz_strict(
            tampered,
            expected_meta={"v": {"shape": [], "dtype": "bfloat16", "stored_dtype": "uint16"}},
        )
    assert exc_l.value.diagnostic.code == ErrorCode.INTEGRITY

    # Object arrays strictly rejected (zero pickle)
    with pytest.raises(HallucinationLabError) as exc_obj:
        save_arrays_npz_atomic(tmp_path / "obj.npz", {"x": np.asarray(["a", "b"], dtype=object)}, tmp_dir=tmp_path)
    assert exc_obj.value.diagnostic.code == ErrorCode.CONTRACT


# ---------------------------------------------------------------------------
# 9. storage.py: nested frozen MappingProxyType & reversible custom optimizer state
# ---------------------------------------------------------------------------

def test_eval_protocol_nested_mappingproxy_json_and_custom_optimizer_state_roundtrip(tmp_path: Path) -> None:
    import ml_dtypes

    proto = EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy="fixed",
        eval_direction="minimize",
        precision_policy=PrecisionPolicy.fp32_verification(),
        loss_id="test.deep",
        loss_version="1.0.0",
        loss_params={"a": {"b": {"c": [1, 2.5, {"d": True}]}}},
        comparability_scope="scope_deep",
    )
    as_dict = eval_protocol_to_dict(proto)
    encoded = json.dumps(as_dict, allow_nan=False)
    restored_proto = eval_protocol_from_dict(json.loads(encoded))
    assert restored_proto.eval_protocol_digest == proto.eval_protocol_digest

    # Custom optimizer_state_host containing nested MappingProxyType, tuple, escaped tag key,
    # 0-D float64, 0-D bfloat16, 1-D bfloat16, 2-D float32, int64, uint32, bool, and empty (0,) array
    custom_opt_state = {
        "optimizer_id": "custom.fancy",
        "step": 1,
        "meta": MappingProxyType({"nested": MappingProxyType({"lr": 0.05})}),
        "pair_tuple": (1, "two", np.asarray(7.5, dtype=np.float64)),
        "__hl_opt_leaf__": "literal_user_value_must_survive",
        "scalars": {
            "f64_0d": np.asarray(3.125, dtype=np.float64),
            "bf16_0d": np.asarray(-1.5, dtype=ml_dtypes.bfloat16),
            "i64_0d": np.asarray(12, dtype=np.int64),
            "bool_0d": np.asarray(True, dtype=np.bool_),
        },
        "tensors": [
            np.asarray([1.5, -2.25, 0.0, 4.0], dtype=ml_dtypes.bfloat16),
            np.asarray([[0.5, -0.25]], dtype=np.float32),
            np.asarray([11, 22], dtype=np.uint32),
            np.zeros((0,), dtype=np.float32),
        ],
    }

    run_dir = tmp_path / "custom_opt_run"
    snap_entry, _, _, _ = _build_confirmed_snapshot_run(
        run_dir,
        run_id="run_custom_opt_01",
        optimizer_state_host=custom_opt_state,
        design_vars={"file": np.ones((2, 20), dtype=ml_dtypes.bfloat16) * ml_dtypes.bfloat16(0.5)},
    )
    bundle = load_and_verify_snapshot(run_dir=run_dir, snapshot_id=snap_entry["snapshot_id"])

    # DesignVars with key 'file' and bfloat16 dtype restored faithfully
    assert "file" in bundle.design_vars_arrays
    assert str(bundle.design_vars_arrays["file"].dtype) == "bfloat16"
    assert bundle.design_vars_arrays["file"].shape == (2, 20)

    # Custom optimizer host state restored bit-for-bit with exact types & shapes
    opt = bundle.optimizer_state_host
    assert opt["optimizer_id"] == "custom.fancy"
    assert opt["meta"]["nested"]["lr"] == 0.05
    assert opt["__hl_opt_leaf__"] == "literal_user_value_must_survive"
    assert isinstance(opt["pair_tuple"], tuple)
    assert opt["pair_tuple"][0] == 1 and opt["pair_tuple"][1] == "two"
    assert opt["pair_tuple"][2].shape == () and float(opt["pair_tuple"][2]) == 7.5
    assert opt["scalars"]["f64_0d"].shape == () and str(opt["scalars"]["f64_0d"].dtype) == "float64"
    assert opt["scalars"]["bf16_0d"].shape == () and str(opt["scalars"]["bf16_0d"].dtype) == "bfloat16"
    assert float(opt["scalars"]["bf16_0d"]) == -1.5
    assert opt["scalars"]["i64_0d"].shape == () and int(opt["scalars"]["i64_0d"]) == 12
    assert opt["scalars"]["bool_0d"].shape == () and bool(opt["scalars"]["bool_0d"]) is True
    assert str(opt["tensors"][0].dtype) == "bfloat16" and opt["tensors"][0].shape == (4,)
    assert np.array_equal(opt["tensors"][0].astype(np.float32), np.asarray([1.5, -2.25, 0.0, 4.0], dtype=np.float32))
    assert str(opt["tensors"][1].dtype) == "float32" and opt["tensors"][1].shape == (1, 2)
    assert str(opt["tensors"][2].dtype) == "uint32" and list(opt["tensors"][2]) == [11, 22]
    assert opt["tensors"][3].shape == (0,)

    # Tampering optimizer_state_arrays.npz must fail INTEGRITY on resume
    oa_path = run_dir / "snapshots" / snap_entry["snapshot_id"] / "optimizer_state_arrays.npz"
    assert oa_path.is_file()
    oa_path.write_bytes(oa_path.read_bytes() + b"\x00")
    with pytest.raises(HallucinationLabError) as exc_tamper:
        load_and_verify_snapshot(run_dir=run_dir, snapshot_id=snap_entry["snapshot_id"])
    assert exc_tamper.value.diagnostic.code == ErrorCode.INTEGRITY


# ---------------------------------------------------------------------------
# 10. storage.py: content-addressed Distograms (per_step non-aliasing & dedup)
# ---------------------------------------------------------------------------

def test_save_distogram_artifact_content_addressed_no_per_step_aliasing(tmp_path: Path) -> None:
    run_dir = tmp_path / "disto_content_run"
    store = JobStore.create_exclusive(run_dir, run_id="run_disto_01")
    try:
        ref1 = store.save_distogram_artifact(
            "state_0", _make_distogram(1.0), seq_digest="s" * 64, eval_protocol_digest="p" * 64
        )
        ref2 = store.save_distogram_artifact(
            "state_0", _make_distogram(2.0), seq_digest="s" * 64, eval_protocol_digest="p" * 64
        )
        ref1_dup = store.save_distogram_artifact(
            "state_0", _make_distogram(1.0), seq_digest="s" * 64, eval_protocol_digest="p" * 64
        )

        # Distinct outputs for same sequence/protocol MUST NOT alias
        assert ref1["relpath"] != ref2["relpath"]
        assert ref1["content_digest"] != ref2["content_digest"]
        a1 = load_arrays_npz_strict(run_dir / ref1["relpath"], expected_sha256=ref1["sha256"], expected_meta=ref1["arrays"])
        a2 = load_arrays_npz_strict(run_dir / ref2["relpath"], expected_sha256=ref2["sha256"], expected_meta=ref2["arrays"])
        assert float(a1["logits"][0, 0, 0]) == 1.0
        assert float(a2["logits"][0, 0, 0]) == 2.0

        # Identical outputs deduplicate cleanly to the same immutable artifact
        assert ref1_dup["relpath"] == ref1["relpath"]
        assert ref1_dup["sha256"] == ref1["sha256"]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 11. storage.py: duplicate same-commit_seq snapshot immutability
# ---------------------------------------------------------------------------

def test_double_snapshot_same_commit_reuses_confirmed_without_mutating_disk(tmp_path: Path) -> None:
    run_dir = tmp_path / "double_snap_run"
    store = JobStore.create_exclusive(run_dir, run_id="run_double_01")
    try:
        pol = PrecisionPolicy.fp32_verification()
        proto = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=pol,
            loss_id="test.loss",
            loss_version="1.0.0",
            loss_params={},
            comparability_scope="scope_v1",
        )
        proto_dig = proto.eval_protocol_digest
        cfg_dig_s = _v8_write_valid_static_configs(store, proto, total_steps=1, state_ids=("s0",))
        cand = DiscreteCandidate(
            var_seqs={"v0": "AC"},
            state_chain_seqs={"s0": {"A": "AC"}},
            ligand_digests={"s0": {}},
            alphabet_digest=_AF3_ALPHABET_DIGEST,
        )
        ev0 = CandidateEval(
            commit_seq=0,
            source_step=0,
            candidate=cand,
            eval_score=1.0,
            eval_terms={"t": 1.0},
            eval_direction="minimize",
            eval_protocol_digest=proto_dig,
            topology_digests={"s0": "t" * 64},
            atom_map_digests={"s0": "a" * 64},
            identity_digests={"s0": "i" * 64},
            distogram_refs={},
            cache_hit=False,
        )
        from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

        store.write_commit(ev0, distogram_file_refs={})
        sched_host, rng_host = make_valid_snapshot_schedule_and_rng(step_index=0, total_steps=1, root_seed=0)
        hd = HardDecision(
            step_index=0,
            var_hard_aa_ids={"v0": (0, 4)},
            discrete_candidate=cand,
            projection_mode="logits_argmax",
            schedule_digest=sched_host["schedule_digest"],
            rng_key_digest=rng_host["rep_key_digest"],
        )
        ev0_d = candidate_eval_to_dict(ev0)
        kwargs = dict(
            commit_seq=0,
            step_index=0,
            design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
            optimizer_state_host={"step": 0},
            schedule_state_host=sched_host,
            schedule_extra_arrays=None,
            rng_state=rng_host,
            hard_decision=hd,
            parent_history_dicts=[ev0_d],
            final_eval_dict=ev0_d,
            best_eval_dict=ev0_d,
            compatibility={"extensions": {}},
            eval_protocol_digest=proto_dig,
            alphabet_digest=_AF3_ALPHABET_DIGEST,
            precision_policy_digest=pol.policy_digest,
        )
        e1 = store.write_snapshot(**kwargs)
        snap_file = run_dir / e1["manifest_relpath"]
        bytes_before = snap_file.read_bytes()
        time.sleep(0.02)
        e2 = store.write_snapshot(**kwargs)
        assert e2 == e1
        assert snap_file.read_bytes() == bytes_before
        assert len(store.snapshots) == 1

        # Conflicting state for same commit_seq MUST fail INTEGRITY without overwriting disk
        bad_kwargs = dict(kwargs, step_index=99)
        with pytest.raises(HallucinationLabError) as exc_conf:
            store.write_snapshot(**bad_kwargs)
        assert exc_conf.value.diagnostic.code == ErrorCode.INTEGRITY
        assert snap_file.read_bytes() == bytes_before

        store.publish_revision(
            run_status=RunStatus.STOPPED,
            config_digest=cfg_dig_s,
            input_digest="a" * 64,
            eval_protocol_digest=proto_dig,
            provenance={"source": "unit_test"},
            resumable=True,
            non_resumable_reasons=(),
            latest_commit_seq=0,
            num_commits=1,
            num_opt_steps=0,
            stopped_early=True,
            stop_reason="test",
            exportable=False,
        )
    finally:
        store.close()

    st = load_run_state(run_dir, verify_artifacts=True)
    assert len(st.manifest["artifacts"]["snapshots"]) == 1
    bundle = load_and_verify_snapshot(run_dir=run_dir, snapshot_id=e1["snapshot_id"])
    assert bundle.snapshot_manifest_sha256 == e1["manifest_sha256"]


# ---------------------------------------------------------------------------
# 12. storage.py: control request identity (version/run_id) & DONE binding
# ---------------------------------------------------------------------------

def test_control_requests_version_run_id_and_no_uncommitted_done_synthesis(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    store_a = JobStore.create_exclusive(dir_a, run_id="run_A")
    store_b = JobStore.create_exclusive(dir_b, run_id="run_B")
    try:
        proto_ab = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=PrecisionPolicy.fp32_verification(),
            loss_id="test.loss",
            loss_version="1.0.0",
            loss_params={},
            comparability_scope="scope_v1",
        )
        cfg_dig_ab = _v8_write_valid_static_configs(store_a, proto_ab, total_steps=1, state_ids=("s0",))
        _v8_write_valid_static_configs(store_b, proto_ab, total_steps=1, state_ids=("s0",))
        pub = dict(
            run_status=RunStatus.RUNNING,
            config_digest=cfg_dig_ab,
            input_digest="a" * 64,
            eval_protocol_digest=proto_ab.eval_protocol_digest,
            provenance={"source": "unit_test"},
            resumable=True,
            non_resumable_reasons=(),
            latest_commit_seq=None,
            num_commits=0,
            num_opt_steps=0,
            control_requests=[],
        )
        store_a.publish_revision(**pub)
        store_b.publish_revision(**pub)

        cp_a = submit_control_request(dir_a, "checkpoint")
        req_id = cp_a["control_request_id"]

        # 1. Pending ACCEPTED request in live control/requests.json IS visible while RUNNING
        st_a1 = load_run_state(dir_a)
        assert len(st_a1.control_requests) == 1
        assert st_a1.control_requests[0]["request_id"] == req_id
        assert st_a1.control_requests[0]["status"] == RequestStatus.ACCEPTED.value

        # 2. If live control/requests.json claims DONE while committed RUNNING manifest has NO snapshot,
        #    load_run_state MUST NOT synthesize DONE!
        #    Case 2a: req_id already committed as ACCEPTED in rev 2, live file overwritten with DONE
        store_a.publish_revision(**{**pub, "control_requests": [st_a1.control_requests[0]]})
        live_done = dict(st_a1.control_requests[0])
        live_done["status"] = RequestStatus.DONE.value
        live_done["snapshot_id"] = "snap_000000"
        store_a.write_control_requests_unlocked([live_done])

        st_a2 = load_run_state(dir_a)
        assert len(st_a2.control_requests) == 1
        assert st_a2.control_requests[0]["status"] == RequestStatus.ACCEPTED.value
        assert st_a2.control_requests[0].get("snapshot_id") is None

        #    Case 2b: brand-new req_id2 ONLY in live file marked DONE (absent from committed manifest)
        fake_done_new = {
            "version": 1,
            "request_id": "ctl-fake999",
            "kind": "checkpoint",
            "status": RequestStatus.DONE.value,
            "created_at_utc": "2026-12-13T00:00:00.000Z",
            "updated_at_utc": "2026-12-13T00:00:01.000Z",
            "snapshot_id": "snap_000000",
        }
        store_a.write_control_requests_unlocked([live_done, fake_done_new])
        st_a3 = load_run_state(dir_a)
        assert all(r["request_id"] != "ctl-fake999" for r in st_a3.control_requests)

        # 3. publish_revision MUST reject DONE checkpoint without matching confirmed snapshot
        with pytest.raises(HallucinationLabError) as exc_pub:
            store_a.publish_revision(**{**pub, "control_requests": [live_done]})
        assert exc_pub.value.diagnostic.code == ErrorCode.INTEGRITY

        # 4. Copying Run A's control/requests.json into Run B -> INTEGRITY (run_id mismatch)
        shutil.copy2(dir_a / "control" / "requests.json", dir_b / "control" / "requests.json")
        with pytest.raises(HallucinationLabError) as exc_foreign:
            load_run_state(dir_b)
        assert exc_foreign.value.diagnostic.code == ErrorCode.INTEGRITY
        with pytest.raises(HallucinationLabError) as exc_foreign_sub:
            submit_control_request(dir_b, "stop")
        assert exc_foreign_sub.value.diagnostic.code == ErrorCode.INTEGRITY

        # 5. Wrong version in control/requests.json -> INTEGRITY
        (dir_b / "control" / "requests.json").write_text(
            json.dumps({"version": 99, "run_id": "run_B", "requests": []}),
            encoding="utf-8",
        )
        with pytest.raises(HallucinationLabError) as exc_ver:
            load_run_state(dir_b)
        assert exc_ver.value.diagnostic.code == ErrorCode.INTEGRITY
    finally:
        store_a.close()
        store_b.close()


# ---------------------------------------------------------------------------
# 13. storage.py: exact confirmed manifest_relpath & full artifact verification
# ---------------------------------------------------------------------------

def test_load_and_verify_snapshot_rejects_backup_substitution_and_missing_artifacts(tmp_path: Path) -> None:
    # 1. Backup substitution counterexample
    run1 = tmp_path / "run_backup"
    snap_entry, _, _, _ = _build_confirmed_snapshot_run(run1)
    snap_id = snap_entry["snapshot_id"]
    snap_dir = run1 / "snapshots" / snap_id
    official = snap_dir / "snapshot.json"
    backup = snap_dir / "backup.json"

    # Positive control passes
    assert load_and_verify_snapshot(snapshot_ref=official).snapshot_id == snap_id
    assert load_and_verify_snapshot(snapshot_ref=snap_dir).snapshot_id == snap_id

    # Move official -> backup (identical content & SHA in same directory) -> MUST reject
    shutil.move(str(official), str(backup))
    with pytest.raises(HallucinationLabError) as exc_b:
        load_and_verify_snapshot(snapshot_ref=backup)
    assert exc_b.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as exc_d:
        load_and_verify_snapshot(snapshot_ref=snap_dir)
    assert exc_d.value.diagnostic.code == ErrorCode.INTEGRITY

    with pytest.raises(HallucinationLabError) as exc_id:
        load_and_verify_snapshot(run_dir=run1, snapshot_id=snap_id)
    assert exc_id.value.diagnostic.code == ErrorCode.READ

    # Path traversal in snapshot_id rejected cleanly
    with pytest.raises(HallucinationLabError) as exc_trav:
        load_and_verify_snapshot(run_dir=run1, snapshot_id="../revisions")
    assert exc_trav.value.diagnostic.code == ErrorCode.INTEGRITY

    # 2. Deleting any referenced artifact (distogram, commit, opt_step, config) fails INTEGRITY
    for target_kind in ("distogram", "commit", "opt_step", "eval_protocol"):
        run_t = tmp_path / f"run_del_{target_kind}"
        se, _, _, _ = _build_confirmed_snapshot_run(run_t, run_id=f"run_del_{target_kind}")
        if target_kind == "distogram":
            dg_files = sorted((run_t / "artifacts" / "distograms").glob("*.npz"))
            assert dg_files
            dg_files[0].unlink()
        elif target_kind == "commit":
            (run_t / "commits" / "commit_000000.json").unlink()
        elif target_kind == "opt_step":
            (run_t / "opt_steps" / "step_000000.json").unlink()
        elif target_kind == "eval_protocol":
            (run_t / "config" / "eval_protocol.json").unlink()

        with pytest.raises(HallucinationLabError) as exc_del:
            load_and_verify_snapshot(run_dir=run_t, snapshot_id=se["snapshot_id"])
        assert exc_del.value.diagnostic.code == ErrorCode.INTEGRITY

        with pytest.raises(HallucinationLabError) as exc_state:
            load_run_state(run_t, verify_artifacts=True)
        assert exc_state.value.diagnostic.code == ErrorCode.INTEGRITY

def test_owner_control_read_and_publish_preserve_committed_done_when_control_file_refresh_fails(tmp_path: Path) -> None:
    """If checkpoint DONE commits to manifest but control/requests.json stays stale ACCEPTED,
    owner read_control_requests_unlocked(), load_run_state(), submit_control_request(), and subsequent
    publish_revision() MUST treat committed manifest DONE as authoritative and never regress it.
    """
    run_dir = tmp_path / "run_ctrl_auth"
    store = JobStore.create_exclusive(run_dir, run_id="run_ctrl_auth_01")
    try:
        pol = PrecisionPolicy.fp32_verification()
        proto = EvalProtocol(
            atomic_feature_mode="dynamic_argmax",
            recycle_count=0,
            eval_rng_policy="fixed",
            eval_direction="minimize",
            precision_policy=pol,
            loss_id="test.loss",
            loss_version="1.0.0",
            loss_params={},
            comparability_scope="scope_v1",
        )
        proto_dig = proto.eval_protocol_digest
        cfg_dig_s = _v8_write_valid_static_configs(store, proto, total_steps=1, state_ids=("s0",))
        cand = DiscreteCandidate(
            var_seqs={"v0": "AC"},
            state_chain_seqs={"s0": {"A": "AC"}},
            ligand_digests={"s0": {}},
            alphabet_digest=_AF3_ALPHABET_DIGEST,
        )
        ev0 = CandidateEval(
            commit_seq=0,
            source_step=0,
            candidate=cand,
            eval_score=1.0,
            eval_terms={"t": 1.0},
            eval_direction="minimize",
            eval_protocol_digest=proto_dig,
            topology_digests={"s0": "t" * 64},
            atom_map_digests={"s0": "a" * 64},
            identity_digests={"s0": "i" * 64},
            distogram_refs={},
            cache_hit=False,
        )
        from tests.m4_fixtures.configs import make_valid_snapshot_schedule_and_rng

        store.write_commit(ev0, distogram_file_refs={})
        sched_host, rng_host = make_valid_snapshot_schedule_and_rng(step_index=0, total_steps=1, root_seed=0)
        hd = HardDecision(
            step_index=0,
            var_hard_aa_ids={"v0": (0, 4)},
            discrete_candidate=cand,
            projection_mode="logits_argmax",
            schedule_digest=sched_host["schedule_digest"],
            rng_key_digest=rng_host["rep_key_digest"],
        )
        ev0_d = candidate_eval_to_dict(ev0)
        pub_base = dict(
            run_status=RunStatus.RUNNING,
            config_digest=cfg_dig_s,
            input_digest="a" * 64,
            eval_protocol_digest=proto_dig,
            provenance={"source": "unit_test"},
            resumable=True,
            non_resumable_reasons=(),
            latest_commit_seq=0,
            num_commits=1,
            num_opt_steps=0,
        )
        store.publish_revision(**pub_base, control_requests=[])

        # 1. Enqueue checkpoint request (writes ACCEPTED to control/requests.json)
        cp1 = submit_control_request(run_dir, "checkpoint")
        req1_id = cp1["control_request_id"]
        assert cp1["control_status"] == RequestStatus.ACCEPTED

        # 2. Confirm snapshot + commit checkpoint DONE in manifest, WITHOUT refreshing control/requests.json
        #    (simulates write_control_requests_unlocked failing after publish_revision!)
        snap = store.write_snapshot(
            commit_seq=0,
            step_index=0,
            design_vars={"v0": np.zeros((2, 20), dtype=np.float32)},
            optimizer_state_host={"step": 0},
            schedule_state_host=sched_host,
            schedule_extra_arrays=None,
            rng_state=rng_host,
            hard_decision=hd,
            parent_history_dicts=[ev0_d],
            final_eval_dict=ev0_d,
            best_eval_dict=ev0_d,
            compatibility={"extensions": {}},
            eval_protocol_digest=proto_dig,
            alphabet_digest=_AF3_ALPHABET_DIGEST,
            precision_policy_digest=pol.policy_digest,
        )
        reqs_before = store.read_control_requests_unlocked()
        assert len(reqs_before) == 1 and reqs_before[0]["status"] == RequestStatus.ACCEPTED.value
        done_rec = dict(reqs_before[0])
        done_rec["status"] = RequestStatus.DONE.value
        done_rec["snapshot_id"] = snap["snapshot_id"]
        done_rec["commit_seq"] = 0
        store.publish_revision(**pub_base, control_requests=[done_rec])

        # Verify control/requests.json on disk is STILL stale ACCEPTED!
        stale_disk, _ = read_json_strict(run_dir / "control" / "requests.json", field="control/requests.json")
        assert stale_disk["requests"][0]["status"] == RequestStatus.ACCEPTED.value

        # 3. Owner read_control_requests_unlocked AND external load_run_state MUST both see DONE (never stale ACCEPTED)!
        owner_view = store.read_control_requests_unlocked()
        status_view = load_run_state(run_dir).control_requests
        assert len(owner_view) == 1 and owner_view[0]["status"] == RequestStatus.DONE.value
        assert owner_view[0]["snapshot_id"] == snap["snapshot_id"]
        assert len(status_view) == 1 and status_view[0]["status"] == RequestStatus.DONE.value
        assert status_view[0]["snapshot_id"] == snap["snapshot_id"]

        # 4. Subsequent publish_revision MUST reject regressing already-committed DONE -> REJECTED/FAILED/ACCEPTED
        regressed = dict(done_rec)
        regressed["status"] = RequestStatus.REJECTED.value
        with pytest.raises(HallucinationLabError) as exc_reg:
            store.publish_revision(**pub_base, control_requests=[regressed])
        assert exc_reg.value.diagnostic.code == ErrorCode.INTEGRITY

        # 5. Submitting a new checkpoint request must NOT falsely deduplicate to stale ACCEPTED req1!
        cp2 = submit_control_request(run_dir, "checkpoint")
        assert cp2["deduplicated"] is False
        assert cp2["control_request_id"] != req1_id
        owner_view2 = store.read_control_requests_unlocked()
        by_id = {r["request_id"]: r for r in owner_view2}
        assert by_id[req1_id]["status"] == RequestStatus.DONE.value
        assert by_id[cp2["control_request_id"]]["status"] == RequestStatus.ACCEPTED.value
    finally:
        store.close()
