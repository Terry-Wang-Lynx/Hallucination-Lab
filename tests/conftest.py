"""Shared lightweight fixtures for the public Hallucination Lab software tests."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tomllib
from typing import Any, Sequence

import pytest

from hallucination_lab import cli
from hallucination_lab.contracts import (
    CandidateEval,
    DiscreteCandidate,
    DistogramOutput,
    EvalDirection,
    EvalProtocol,
    PrecisionPolicy,
    Result,
    RunStatus,
    SCHEMA_VERSION,
    sha256_canonical_json,
)
from hallucination_lab.engine.alphabet import AA_ALPHABET_AF3, AF3_ALPHABET_DIGEST
from hallucination_lab.storage import (
    JobStore,
    candidate_eval_to_dict,
    eval_protocol_to_dict,
    result_to_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def pyproject_meta() -> dict[str, Any]:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def make_compact_config_dict(
    *,
    weights_path: str = "/dev/null",
    total_steps: int = 2,
    root_seed: int = 17,
    learning_rate: float = 0.1,
) -> dict[str, Any]:
    """Build a minimal schema-valid version=1 config dict (no AF3 or GPU needed)."""
    return {
        "version": SCHEMA_VERSION,
        "run": {
            "root_seed": int(root_seed),
            "eval_seed": int(root_seed),
            "vjp_mode": "auto",
            "return_aux_embeddings": False,
            "retain_distograms": True,
        },
        "model": {
            "backend": "af3",
            "weights_path": str(weights_path),
            "num_msa": 1,
            "msa_sampling": "af3",
            "remat_pairformer": True,
            "remat_recycle": True,
        },
        "precision": {
            "tier": "native",
            "param_dtype": "float32",
            "model_weights_storage_dtype": "float32",
            "model_compute_dtype": "float32",
            "output_dtype": "float32",
            "loss_dtype": "float32",
            "matmul_precision": "highest",
            "flash_attention_implementation": "xla",
            "use_glu_kernel": False,
            "index_dtype": "int32",
            "mask_dtype": "bool",
        },
        "eval": {
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "rng_policy": "fixed",
        },
        "problem": {
            "init_mode": "sequence",
            "init_sequence_logit": 2.0,
            "init_sequences": {"v0": "CDEF"},
            "design_vars": {"v0": 4},
            "states": [
                {
                    "state_id": "state_0",
                    "chains": [
                        {
                            "kind": "protein",
                            "chain_id": "A",
                            "sequence": "ACDEFG",
                            "fixed_residues": {"0": "A", "5": "G"},
                        }
                    ],
                    "design_bindings": [
                        {
                            "var_id": "v0",
                            "var_indices": [0, 1, 2, 3],
                            "chain_id": "A",
                            "residue_indices": [1, 2, 3, 4],
                        }
                    ],
                }
            ],
        },
        "schedule": {
            "kind": "constant",
            "total_steps": int(total_steps),
            "mode": "logits",
            "alpha": 1.0,
            "temperature": 1.0,
            "soft_weight": 0.0,
            "hard_weight": 0.0,
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
        },
        "loss": {
            "id": "synthetic.test_loss",
            "version": "1.0.0",
            "params": {},
            "direction": "minimize",
            "comparability_scope": "synthetic.test_v1",
        },
        "optimizer": {
            "id": "hallucination_lab.adam",
            "version": "1.0.0",
            "state_version": 1,
            "params": {"learning_rate": float(learning_rate)},
        },
    }


def make_eval_protocol(
    *,
    direction: EvalDirection = "minimize",
    eval_rng_policy: str = "fixed",
    scope: str = "synthetic.scope_v1",
) -> EvalProtocol:
    return EvalProtocol(
        atomic_feature_mode="dynamic_argmax",
        recycle_count=0,
        eval_rng_policy=eval_rng_policy,  # type: ignore[arg-type]
        eval_direction=direction,
        precision_policy=PrecisionPolicy.fp32_verification(),
        loss_id="synthetic.loss",
        loss_version="1.0.0",
        loss_params={},
        comparability_scope=scope,
    )


def make_candidate(seq: str, state_ids: Sequence[str] = ("state_0",)) -> DiscreteCandidate:
    return DiscreteCandidate(
        var_seqs={"v0": seq},
        state_chain_seqs={sid: {"A": seq} for sid in state_ids},
        ligand_digests={sid: {} for sid in state_ids},
        alphabet_digest=AF3_ALPHABET_DIGEST,
    )


def make_candidate_eval(
    *,
    commit_seq: int,
    seq: str,
    score: float,
    proto: EvalProtocol,
    state_ids: Sequence[str] = ("state_0",),
    source_step: int | None = None,
    cache_hit: bool = False,
    distogram_refs: dict[str, Any] | None = None,
) -> CandidateEval:
    cand = make_candidate(seq, state_ids=state_ids)
    return CandidateEval(
        commit_seq=int(commit_seq),
        source_step=int(commit_seq if source_step is None else source_step),
        candidate=cand,
        eval_score=float(score),
        eval_terms={"loss": float(score)},
        eval_direction=proto.eval_direction,
        eval_protocol_digest=proto.eval_protocol_digest,
        topology_digests={sid: sha256_canonical_json({"topo": sid}) for sid in state_ids},
        atom_map_digests={sid: sha256_canonical_json({"atom": sid, "seq": seq}) for sid in state_ids},
        identity_digests={sid: sha256_canonical_json({"ident": sid, "seq": seq}) for sid in state_ids},
        distogram_refs={} if distogram_refs is None else distogram_refs,
        cache_hit=cache_hit,
    )


def _make_synthetic_distogram(
    value: float,
    *,
    topo: str,
    atom: str,
    ident: str,
) -> DistogramOutput:
    import numpy as np  # Lazy import so non-storage tests remain pure stdlib.

    return DistogramOutput(
        logits=np.full((2, 2, 64), float(value), dtype=np.float32),
        probs=np.full((2, 2, 64), 1.0 / 64.0, dtype=np.float32),
        bin_edges=np.linspace(2.3125, 21.6875, 63, dtype=np.float32),
        contact_probs=np.full((2, 2), 19.0 / 64.0, dtype=np.float32),
        pair_valid_mask=np.ones((2, 2), dtype=bool),
        topology_digest=topo,
        atom_map_digest=atom,
        identity_digest=ident,
    )


def build_complete_run_dir(
    run_dir: Path,
    *,
    run_id: str = "run_synthetic_001",
    seqs: Sequence[str] = ("AC", "AD", "AE"),
    scores: Sequence[float] = (1.5, 0.8, 1.1),
    state_ids: Sequence[str] = ("state_0",),
    run_status: RunStatus = RunStatus.COMPLETED,
    direction: EvalDirection = "minimize",
    keep_open: bool = False,
    resumable: bool = False,
) -> dict[str, Any]:
    """Create a schema-valid confirmed JobStore run directory with tiny synthetic artifacts."""
    proto = make_eval_protocol(direction=direction)
    total_steps = max(0, len(scores) - 1)
    store = JobStore.create_exclusive(run_dir, run_id=run_id)
    try:
        schedule_cfg = {"kind": "constant", "total_steps": total_steps}
        effective_cfg = {
            "run": {"root_seed": 7},
            "schedule": schedule_cfg,
            "eval": {"eval_rng_policy": proto.eval_rng_policy},
        }
        cfg_dig = sha256_canonical_json(effective_cfg)
        prob_doc: dict[str, Any] = {
            "version": SCHEMA_VERSION,
            "aa_alphabet": list(AA_ALPHABET_AF3),
            "root_seed": 7,
            "init_mode": "sequence",
            "design_vars": {"v0": len(seqs[0])},
            "states": [{"state_id": sid, "chains": [{"kind": "protein", "chain_id": "A"}]} for sid in state_ids],
        }
        prob_dig = sha256_canonical_json(prob_doc)
        prob_doc["problem_digest"] = prob_dig
        sched_doc = {
            "version": SCHEMA_VERSION,
            "kind": "constant",
            "total_steps": total_steps,
            "planned_total_steps": total_steps,
            "schedule_spec_digest": sha256_canonical_json(schedule_cfg),
        }
        store.write_static_json(
            "config/resolved_config.json",
            {"version": SCHEMA_VERSION, "config_digest": cfg_dig, "effective": effective_cfg},
        )
        store.write_static_json("config/problem_spec.json", prob_doc)
        store.write_static_json("config/schedule_spec.json", sched_doc)
        store.write_static_json("config/eval_protocol.json", eval_protocol_to_dict(proto))

        evals: list[CandidateEval] = []
        drefs_list: list[dict[str, dict[str, Any]]] = []
        for idx, (seq, score) in enumerate(zip(seqs, scores)):
            cand = make_candidate(seq, state_ids=state_ids)
            topo_map = {sid: sha256_canonical_json({"topo": sid}) for sid in state_ids}
            atom_map = {sid: sha256_canonical_json({"atom": sid, "seq": seq}) for sid in state_ids}
            ident_map = {sid: sha256_canonical_json({"ident": sid, "seq": seq}) for sid in state_ids}
            drefs: dict[str, dict[str, Any]] = {}
            for s_i, sid in enumerate(state_ids):
                dg = _make_synthetic_distogram(
                    float(idx + 1) + 0.1 * s_i,
                    topo=topo_map[sid],
                    atom=atom_map[sid],
                    ident=ident_map[sid],
                )
                drefs[sid] = store.save_distogram_artifact(
                    sid,
                    dg,
                    seq_digest=cand.seq_digest,
                    eval_protocol_digest=proto.eval_protocol_digest,
                )
            ev = make_candidate_eval(
                commit_seq=idx,
                seq=seq,
                score=score,
                proto=proto,
                state_ids=state_ids,
                distogram_refs=drefs,
            )
            store.write_commit(ev, distogram_file_refs=drefs)
            if idx >= 1:
                store.write_opt_step(
                    idx - 1,
                    {
                        "version": SCHEMA_VERSION,
                        "source_step": idx - 1,
                        "commit_seq": idx,
                        "opt_loss": float(score),
                        "opt_terms": {"loss": float(score)},
                        "phase_id": "p0",
                        "seq_rep_mode": "logits",
                        "atomic_feature_mode": "dynamic_argmax",
                        "recycle_count": 0,
                    },
                )
            evals.append(ev)
            drefs_list.append(drefs)

        if direction == "minimize":
            best_idx = min(range(len(evals)), key=lambda i: (evals[i].eval_score, i))
        else:
            best_idx = max(range(len(evals)), key=lambda i: (evals[i].eval_score, -i))

        final_res = Result(
            result_id=f"res_final_{evals[-1].commit_seq}",
            role="final",
            commit_seq=evals[-1].commit_seq,
            candidate_eval=evals[-1],
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope=f"completed_full_trajectory[0..{evals[-1].commit_seq}]",
        )
        best_res = Result(
            result_id=f"res_best_{evals[best_idx].commit_seq}",
            role="best",
            commit_seq=evals[best_idx].commit_seq,
            candidate_eval=evals[best_idx],
            comparability_scope=proto.comparability_scope,
            available=True,
            valid_scope=f"completed_full_trajectory[0..{evals[-1].commit_seq}]",
        )
        final_dict = result_to_dict(final_res, distogram_file_refs=drefs_list[-1])
        best_dict = result_to_dict(best_res, distogram_file_refs=drefs_list[best_idx])

        def _publish(status: RunStatus = RunStatus.COMPLETED, *, is_resumable: bool = False) -> tuple[int, str]:
            is_completed = status == RunStatus.COMPLETED
            return store.publish_revision(
                run_status=status,
                config_digest=cfg_dig,
                input_digest=prob_dig,
                eval_protocol_digest=proto.eval_protocol_digest,
                provenance={"source": "public_synthetic_fixture"},
                resumable=bool(is_resumable),
                non_resumable_reasons=() if is_resumable else ("no_snapshots",),
                parent_ref=None,
                latest_commit_seq=len(evals) - 1,
                num_commits=len(evals),
                num_opt_steps=max(0, len(evals) - 1),
                final_result=final_dict if is_completed else None,
                best_result=best_dict if is_completed else None,
                results_status_note="completed" if is_completed else status.value.lower(),
                stopped_early=False,
                stop_reason=None,
                exportable=is_completed,
                elapsed_seconds=0.01,
                control_requests=[],
                planned_total_steps=total_steps,
            )

        rev, msha = _publish(run_status, is_resumable=resumable)
        return {
            "run_dir": run_dir,
            "run_id": run_id,
            "proto": proto,
            "evals": evals,
            "best_idx": best_idx,
            "revision": rev,
            "manifest_sha256": msha,
            "commit_dicts": [candidate_eval_to_dict(ev, distogram_file_refs=drefs) for ev, drefs in zip(evals, drefs_list)],
            "store": store if keep_open else None,
            "publish": _publish if keep_open else None,
        }
    except BaseException:
        store.close()
        raise
    finally:
        if not keep_open:
            store.close()


@pytest.fixture
def make_compact_config():
    return make_compact_config_dict


@pytest.fixture
def build_complete_run():
    return build_complete_run_dir


@pytest.fixture
def eval_protocol_factory():
    return make_eval_protocol


@pytest.fixture
def candidate_factory():
    return make_candidate


@pytest.fixture
def candidate_eval_factory():
    return make_candidate_eval


@pytest.fixture
def run_cli():
    def _invoke(argv: Sequence[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(list(argv))
        return int(rc), out.getvalue(), err.getvalue()

    return _invoke
_MINIMAL_DEFAULTS_TOML = """\
version = 1
[model]
backend = "af3"
weights_path = {weights_path}
[problem]
init_mode = "sequence"
init_sequence_logit = 2.0
init_sequences = {{ v0 = "CDEF" }}
design_vars = {{ v0 = 4 }}
[[problem.states]]
state_id = "state_0"
chains = [{{ kind = "protein", chain_id = "A", sequence = "ACDEFG", fixed_residues = {{ "0" = "A", "5" = "G" }} }}]
design_bindings = [{{ var_id = "v0", var_indices = [0, 1, 2, 3], chain_id = "A", residue_indices = [1, 2, 3, 4] }}]
[schedule]
kind = "constant"
total_steps = 2
mode = "logits"
alpha = 1.0
temperature = 1.0
soft_weight = 0.0
hard_weight = 0.0
atomic_feature_mode = "dynamic_argmax"
recycle_count = 0
[loss]
id = "synthetic.test_loss"
version = "1.0.0"
direction = "minimize"
comparability_scope = "synthetic.test_v1"
[optimizer]
id = "hallucination_lab.adam"
version = "1.0.0"
state_version = 1
params = {{ learning_rate = 0.1 }}
"""


@pytest.fixture
def minimal_config_path(tmp_path: Path) -> Path:
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"placeholder")
    cfg_path = tmp_path / "minimal_defaults.toml"
    cfg_path.write_text(
        _MINIMAL_DEFAULTS_TOML.format(weights_path=json.dumps(str(weights))),
        encoding="utf-8",
    )
    return cfg_path
