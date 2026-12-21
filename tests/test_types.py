"""Host-only checks for the records shared by the engine, public API and backends."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hallucination_lab.contracts import (
    CandidateEval, DiscreteCandidate,
    build_execution_backend_preview, canonical_typed_json_equal,
    derive_fixed_msa_seed, freeze_json_value, is_better_candidate, resolve_adapter_cuda_grad_precision,
    resolve_eval_seed, resolve_execution_plan, sha256_canonical_json, thaw_json_value,
)


@pytest.mark.parametrize("direction,score", [("minimize", 1.), ("maximize", 3.)])
def test_ranking_respects_direction_and_breaks_ties_by_commit(direction, score):
    candidate = DiscreteCandidate(
        var_seqs={"v0": "AA"},
        state_chain_seqs={"state_0": {"A": "AA"}},
        ligand_digests={"state_0": {}},
        alphabet_digest="test",
    )
    initial = CandidateEval(
        commit_seq=1, source_step=1, candidate=candidate,
        eval_score=2., eval_terms={"loss": 2.}, eval_direction=direction,
    )
    better = replace(initial, commit_seq=2, eval_score=score)
    tied = replace(better, commit_seq=3)
    assert is_better_candidate(better, initial)
    assert is_better_candidate(better, tied)
    assert not is_better_candidate(tied, better)
    with pytest.raises(ValueError, match="finite"):
        replace(initial, eval_score=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        replace(initial, eval_terms={"metric": float("inf")})
    opposite = "maximize" if direction == "minimize" else "minimize"
    with pytest.raises(ValueError, match="opposite"):
        is_better_candidate(initial, replace(better, eval_direction=opposite))


def test_nested_metadata_is_independent_and_uses_typed_json_numbers():
    params = {"entries": [{"x": 1}]}
    frozen = freeze_json_value(params)
    params["entries"][0]["x"] = True
    assert not canonical_typed_json_equal(params, frozen)
    assert canonical_typed_json_equal({"entries": [{"x": 1.}]}, frozen)
    with pytest.raises(TypeError):
        frozen["entries"][0]["x"] = False
    assert thaw_json_value(frozen) == {"entries": [{"x": 1}]}
    assert sha256_canonical_json(dict(x=2, y=1)) == sha256_canonical_json(dict(y=1, x=2))
    with pytest.raises(ValueError, match="finite"):
        freeze_json_value({"x": [float("nan")]})
    with pytest.raises(TypeError):
        freeze_json_value({1: "non-string key"})


def test_fixed_seed_retains_zero_and_state_identity():
    assert resolve_eval_seed(17, 0) == 0
    assert resolve_eval_seed(17) == 17
    assert derive_fixed_msa_seed(0, "a") == 17373427318446651418
    assert derive_fixed_msa_seed(0, "b") == 4174886869021202094


def test_backend_plan_checks_user_choices_and_execution_mode():
    assert resolve_execution_plan(execution_mode="speed", num_states=3)["effective_vjp_mode"] == "joint"
    assert resolve_execution_plan(execution_mode="memory", num_states=2)["effective_vjp_mode"] == "two_pass"
    assert resolve_execution_plan(implementation="fast")["effective_cuda_grad_precision"] == "bf16"
    assert resolve_execution_plan(explicit_compute_backend="native")["implementation"] == "native"
    with pytest.raises(ValueError):
        resolve_execution_plan(precision_tier="balanced", implementation="native")
    with pytest.raises(ValueError):
        resolve_execution_plan(precision_tier="balanced", explicit_compute_backend="native")
    adapter = SimpleNamespace(
        implementation="balanced_cuda", cuda_grad_precision="tf32",
        effective_kernel_policy={"execution": {"actual_cuda_grad_precision": "fp32"}},
    )
    with pytest.raises(ValueError, match="disagree"):
        resolve_adapter_cuda_grad_precision(adapter)


def test_cuda_preview_detects_a_recycle_curve_and_fixed_row_requirements():
    cfg = {"model": {"implementation": "balanced_cuda", "num_msa": 2},
           "schedule": {"phases": [{"recycle_count": {"start": 1, "end": 0},
                                    "recycle_grad_mode": "last_only"}]}}
    preview = build_execution_backend_preview(cfg)
    assert preview["planned_backend"] == "jax_fallback"
    assert preview["supported_msa_sampling_for_backend"] == ["fixed"]
    cfg["model"]["msa_sampling"] = "fixed"
    assert build_execution_backend_preview(cfg)["config_fallback_reason"] is None
    phase = cfg["schedule"]["phases"][0]
    phase.update(recycle_count={"value": 0.75}, recycle_grad_mode="full")
    assert build_execution_backend_preview(cfg)["config_fallback_reason"].startswith("recycle_grad_mode_full")
