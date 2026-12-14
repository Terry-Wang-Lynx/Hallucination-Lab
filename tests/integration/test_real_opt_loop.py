"""T6 Real AF3 GPU Integration Suite: Real Optimization Loops (dynamic_argmax & fixed_x).

Validates PR1 4.8–4.13 and M3 T6 on real official AlphaFold 3 weights
(``b2f3d45``, native mixed precision ``bf16/triton``, Trunk + Distogram only,
ZERO Diffusion):
1. ``ubiquitin_1ubq`` (L=76, token_bucket=80, local 8-residue redesign, 68 fixed
   residues): 6-step real optimization under BOTH ``dynamic_argmax`` and ``fixed_x``
   with 3-stage logits -> soft -> hard schedule.
2. 2-state protein+ligand nonlinear cross-state objective (``holo`` + ``apo``
   sharing a design variable, ``two_pass`` VJP): 6-step real optimization under
   BOTH ``dynamic_argmax`` (``AdamOptimizer``) and ``fixed_x`` (user custom
   ``OptimizerProtocol``), plus real AF3 checkpoint+resume parity check.
3. Every run verifies:
   - Single-step optimizer update matches independent host recomputation (``atol <= 1e-6``);
   - All steps & commits finite;
   - Fixed protein residues have 0 character drift across all commits ``0..N``;
   - Unique closed-interval timeline ``commit_seq = 0..N`` with synchronous pure-hard
     ``EvalProtocol`` producing confirmed ``final`` and ``best``;
   - Zero Diffusion / ConfidenceHead runtime Call Guard;
   - Actual measured timings & GPU memory statistics archived (never pre-claimed).

Requires explicit opt-in via environment variables (never runs on CPU-only runs):
  HALLUCINATION_LAB_RUN_REAL_AF3=1
  HALLUCINATION_LAB_AF3_WEIGHTS=/path/to/af3.bin
  HALLUCINATION_LAB_EVIDENCE_DIR=/path/to/evidence/dir  (optional JSON output)
"""

from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.api import check_problem, run_in_memory, score_candidate
from hallucination_lab.config import RunConfig
from hallucination_lab.contracts import (
    DesignBinding,
    LigandSpec,
    LossInput,
    LossMetadata,
    OptimizerMetadata,
    OptimizerProtocol,
    OptimizerState,
    PrecisionPolicy,
    RunStatus,
)
from hallucination_lab.core.engine import InMemoryHooks
from hallucination_lab.core.features import FeatureStrategy, StepAtomMapCache
from hallucination_lab.core.inputs import (
    LigandChainInput,
    ProblemInputSpec,
    ProteinChainInput,
    StateInputSpec,
)
from hallucination_lab.core.loss import FunctionalLoss
from hallucination_lab.core.optimizer import AdamOptimizer, SGDOptimizer
from hallucination_lab.core.schedule import ParamCurve, PhasedSchedule, SchedulePhaseSpec

# Canonical 76-aa human ubiquitin sequence (PDB 1UBQ)
UBIQUITIN_1UBQ_SEQ = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)


def _require_real_af3_gpu() -> Path:
    if os.environ.get("HALLUCINATION_LAB_RUN_REAL_AF3", "") != "1":
        pytest.skip("Set HALLUCINATION_LAB_RUN_REAL_AF3=1 with GPU authorization to run T6 real AF3 GPU tests.")
    weights = os.environ.get("HALLUCINATION_LAB_AF3_WEIGHTS", "").strip()
    if not weights or not Path(weights).is_file():
        pytest.skip("Set HALLUCINATION_LAB_AF3_WEIGHTS to a readable af3.bin file.")
    if jax.default_backend() == "cpu":
        pytest.skip("T6 real AF3 integration tests require GPU backend (JAX_PLATFORMS != cpu).")
    return Path(weights)


@contextmanager
def _zero_diffusion_call_guard() -> Iterator[None]:
    """Runtime call guard ensuring DiffusionHead and ConfidenceHead are NEVER invoked."""
    from alphafold3.model.network import confidence_head, diffusion_head

    def _forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("PR1 violation: DiffusionHead or ConfidenceHead was called during design!")

    orig_diff_call = diffusion_head.DiffusionHead.__call__
    orig_diff_sample = getattr(diffusion_head, "sample", None)
    orig_conf_call = confidence_head.ConfidenceHead.__call__
    diffusion_head.DiffusionHead.__call__ = _forbidden  # type: ignore[method-assign]
    if orig_diff_sample is not None:
        diffusion_head.sample = _forbidden  # type: ignore[assignment]
    confidence_head.ConfidenceHead.__call__ = _forbidden  # type: ignore[method-assign]
    try:
        yield
    finally:
        diffusion_head.DiffusionHead.__call__ = orig_diff_call  # type: ignore[method-assign]
        if orig_diff_sample is not None:
            diffusion_head.sample = orig_diff_sample  # type: ignore[assignment]
        confidence_head.ConfidenceHead.__call__ = orig_conf_call  # type: ignore[method-assign]


def _gpu_memory_snapshot() -> dict[str, Any]:
    dev = jax.devices()[0]
    try:
        stats = dev.memory_stats() or {}
        return {
            "device": str(dev),
            "bytes_in_use": int(stats.get("bytes_in_use", 0)),
            "peak_bytes_in_use": int(stats.get("peak_bytes_in_use", 0)),
            "peak_mib": round(float(stats.get("peak_bytes_in_use", 0)) / (1024.0 ** 2), 2),
        }
    except Exception:
        return {"device": str(dev), "memory_stats": "unavailable"}


@pytest.fixture(scope="module")
def t6_context() -> dict[str, Any]:
    """Load real AF3 weights once under native mixed precision (bf16/triton)."""
    weights_path = _require_real_af3_gpu()
    from hallucination_lab.core.af3_adapter import AF3Adapter

    t0 = time.perf_counter()
    policy = PrecisionPolicy.native_af3()
    adapter = AF3Adapter.from_weights(
        weights_path,
        precision_policy=policy,
        remat_pairformer=True,
        remat_recycle=True,
    )
    load_s = time.perf_counter() - t0
    evidence: dict[str, Any] = {
        "suite": "T6_real_opt_loops",
        "precision_policy": policy.policy_digest,
        "model_digest": adapter.loaded_params.model_digest,
        "weights_digest": adapter.loaded_params.weights_digest,
        "scope_count": adapter.loaded_params.scope_count,
        "load_seconds": load_s,
        "device_after_load": _gpu_memory_snapshot(),
        "runs": {},
    }
    ctx = {
        "policy": policy,
        "adapter": adapter,
        "evidence": evidence,
    }
    yield ctx

    ev_dir = os.environ.get("HALLUCINATION_LAB_EVIDENCE_DIR", "").strip()
    if ev_dir:
        out_path = Path(ev_dir) / "t6_real_opt_loops.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        evidence["adapter_compile_key_count"] = adapter.compile_key_count
        evidence["adapter_total_trace_count"] = adapter.total_trace_count
        evidence["device_final"] = _gpu_memory_snapshot()
        out_path.write_text(json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8")


class _RecordingStepOptimizer(OptimizerProtocol):
    """Thin wrapper around a real Optimizer recording step-0 (V_0, g_0, V_1, sched_params) for host check."""

    def __init__(self, inner: OptimizerProtocol) -> None:
        self.inner = inner
        self.step0_record: dict[str, Any] | None = None

    @property
    def metadata(self) -> OptimizerMetadata:
        return self.inner.metadata

    def init(self, design_vars, design_space, precision_policy) -> OptimizerState:
        return self.inner.init(design_vars, design_space, precision_policy)

    def step(self, design_vars, grads, state, sched_opt_params, rng_key, obs=None):
        new_vars, new_state, opt_meta = self.inner.step(
            design_vars, grads, state, sched_opt_params, rng_key, obs=obs
        )
        if state.step == 0 and self.step0_record is None:
            self.step0_record = {
                "v0": {k: np.asarray(v, dtype=np.float32).copy() for k, v in design_vars.items()},
                "g0": {k: np.asarray(v, dtype=np.float32).copy() for k, v in grads.items()},
                "v1": {k: np.asarray(v, dtype=np.float32).copy() for k, v in new_vars.items()},
                "sched_opt_params": dict(sched_opt_params),
                "opt_meta": dict(opt_meta),
            }
        return new_vars, new_state, opt_meta

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        return self.inner.serialize_state(state)

    def deserialize_state(self, host_payload, design_space, precision_policy) -> OptimizerState:
        return self.inner.deserialize_state(host_payload, design_space, precision_policy)


class _CustomUserRMSPropOptimizer(OptimizerProtocol):
    """User-defined RMSProp optimizer proving full replacement without modifying core."""

    def __init__(self, *, learning_rate: float = 0.15, decay: float = 0.9, eps: float = 1e-8) -> None:
        self._lr = float(learning_rate)
        self._decay = float(decay)
        self._eps = float(eps)
        self._meta = OptimizerMetadata(
            optimizer_id="t6_user_rmsprop",
            optimizer_version="1.0",
            state_version=1,
            params={"learning_rate": self._lr, "decay": self._decay, "eps": self._eps},
            restore_compatibility="exact_v1",
        )

    @property
    def metadata(self) -> OptimizerMetadata:
        return self._meta

    def init(self, design_vars, design_space, precision_policy) -> OptimizerState:
        sq_avg = {vid: jnp.zeros_like(jnp.asarray(arr)) for vid, arr in design_vars.items()}
        return OptimizerState(
            optimizer_id=self._meta.optimizer_id,
            optimizer_version=self._meta.optimizer_version,
            state_version=self._meta.state_version,
            step=0,
            payload={"sq_avg": sq_avg},
        )

    def step(self, design_vars, grads, state, sched_opt_params, rng_key, obs=None):
        lr = float(sched_opt_params.get("learning_rate", self._lr)) * float(
            sched_opt_params.get("lr_scale", 1.0)
        )
        new_sq: dict[str, jax.Array] = {}
        new_vars: dict[str, jax.Array] = {}
        for vid in design_vars:
            v = jnp.asarray(design_vars[vid])
            g = jnp.asarray(grads[vid], dtype=v.dtype)
            prev_s = jnp.asarray(state.payload["sq_avg"][vid], dtype=v.dtype)
            s = jnp.asarray(self._decay, dtype=v.dtype) * prev_s + jnp.asarray(
                1.0 - self._decay, dtype=v.dtype
            ) * (g * g)
            upd = jnp.asarray(lr, dtype=v.dtype) * g / (jnp.sqrt(s) + jnp.asarray(self._eps, dtype=v.dtype))
            new_sq[vid] = s
            new_vars[vid] = v - upd
        new_state = OptimizerState(
            optimizer_id=state.optimizer_id,
            optimizer_version=state.optimizer_version,
            state_version=state.state_version,
            step=state.step + 1,
            payload={"sq_avg": new_sq},
        )
        return new_vars, new_state, {"effective_lr": lr}

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        return {
            "step": state.step,
            "sq_avg": {k: np.asarray(v, dtype=np.float32).tolist() for k, v in state.payload["sq_avg"].items()},
        }

    def deserialize_state(self, host_payload, design_space, precision_policy) -> OptimizerState:
        sq_avg = {
            k: jnp.asarray(v, dtype=jnp.float32) for k, v in host_payload["sq_avg"].items()
        }
        return OptimizerState(
            optimizer_id=self._meta.optimizer_id,
            optimizer_version=self._meta.optimizer_version,
            state_version=self._meta.state_version,
            step=int(host_payload["step"]),
            payload={"sq_avg": sq_avg},
        )


def _make_3stage_schedule(atomic_feature_mode: str, *, total_steps: int = 6) -> PhasedSchedule:
    assert total_steps == 6
    return PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="s1_logits",
                steps=2,
                atomic_feature_mode=atomic_feature_mode,  # type: ignore[arg-type]
                recycle_count=0,
                soft_weight=ParamCurve(start=0.0, end=0.5, curve="linear"),
                hard_weight=0.0,
                temperature=1.0,
                learning_rate=0.2,
            ),
            SchedulePhaseSpec(
                phase_id="s2_soft",
                steps=2,
                atomic_feature_mode=atomic_feature_mode,  # type: ignore[arg-type]
                recycle_count=0,
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=ParamCurve(start=1.0, end=0.2, curve="quadratic_decay"),
                learning_rate=0.15,
            ),
            SchedulePhaseSpec(
                phase_id="s3_hard_ste",
                steps=2,
                atomic_feature_mode=atomic_feature_mode,  # type: ignore[arg-type]
                recycle_count=0,
                soft_weight=1.0,
                hard_weight=1.0,
                temperature=0.2,
                ste_backend="softmax",
                learning_rate=0.1,
            ),
        )
    )


def _check_sgd_step0_host_recomputation(rec: dict[str, Any]) -> float:
    lr = float(rec["sched_opt_params"].get("learning_rate", 0.2))
    max_err = 0.0
    for vid in rec["v0"]:
        expected = rec["v0"][vid] - np.float32(lr) * rec["g0"][vid]
        err = float(np.max(np.abs(rec["v1"][vid] - expected)))
        max_err = max(max_err, err)
    assert max_err <= 1e-6, f"SGD step-0 host recomputation error {max_err} > 1e-6"
    return max_err


def _check_adam_step0_host_recomputation(
    rec: dict[str, Any], *, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8
) -> float:
    lr = float(rec["sched_opt_params"].get("learning_rate", 0.2))
    max_err = 0.0
    for vid in rec["v0"]:
        g = rec["g0"][vid].astype(np.float64)
        m = (1.0 - b1) * g
        v = (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - b1)
        v_hat = v / (1.0 - b2)
        expected = rec["v0"][vid].astype(np.float64) - lr * m_hat / (np.sqrt(v_hat) + eps)
        err = float(np.max(np.abs(rec["v1"][vid].astype(np.float64) - expected)))
        max_err = max(max_err, err)
    assert max_err <= 1e-6, f"Adam step-0 host recomputation error {max_err} > 1e-6"
    return max_err


# ---------------------------------------------------------------------------
# T6.1: Ubiquitin 1UBQ (L=76, bucket=80) local redesign under BOTH atom modes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("atomic_mode", ["dynamic_argmax", "fixed_x"])
def test_t6_ubiquitin_1ubq_real_opt_loop(t6_context: dict[str, Any], atomic_mode: str) -> None:
    policy = t6_context["policy"]
    adapter = t6_context["adapter"]

    editable_positions = tuple(range(34, 42))  # 8-residue local redesign window; 68 fixed
    fixed_residues = {
        i: ch for i, ch in enumerate(UBIQUITIN_1UBQ_SEQ) if i not in editable_positions
    }
    spec = ProblemInputSpec(
        states=(
            StateInputSpec(
                state_id="ubq_1ubq",
                chains=(
                    ProteinChainInput(
                        chain_id="A",
                        sequence=UBIQUITIN_1UBQ_SEQ,
                        fixed_residues=fixed_residues,
                    ),
                ),
                design_bindings=(
                    DesignBinding(
                        var_id="ubq_loop",
                        var_indices=tuple(range(len(editable_positions))),
                        chain_id="A",
                        residue_indices=editable_positions,
                    ),
                ),
                token_buckets=(80,),
            ),
        ),
        design_vars={"ubq_loop": len(editable_positions)},
        root_seed=42,
        init_mode="sequence",
        init_sequences={"ubq_loop": UBIQUITIN_1UBQ_SEQ[34:42]},
        precision_policy=policy,
    )

    # Pure-hard eval loss: negative mean long-range contact prob (|i - j| >= 6)
    eval_meta = LossMetadata(
        loss_id="t6_ubq_lr_contact",
        loss_version="1.0",
        params={"min_sep": 6},
        term_descriptions={"neg_lr_contact": "Negative mean long-range distogram contact probability"},
        direction="minimize",
        comparability_scope="t6_ubq_v1",
    )

    def _eval_fn(inp: LossInput):
        cprobs = inp.states["ubq_1ubq"].distogram.contact_probs
        n = cprobs.shape[0]
        idx = jnp.arange(n)
        sep_mask = (jnp.abs(idx[:, None] - idx[None, :]) >= int(inp.loss_cfg["min_sep"])).astype(cprobs.dtype)
        val = -jnp.sum(cprobs * sep_mask) / jnp.maximum(jnp.sum(sep_mask), jnp.asarray(1.0, dtype=cprobs.dtype))
        return val, {"neg_lr_contact": val}

    eval_loss = FunctionalLoss(eval_meta, _eval_fn)

    # Opt loss adds direct L2 regularization on DesignVars (separate from pure-hard eval!)
    opt_meta = LossMetadata(
        loss_id="t6_ubq_opt",
        loss_version="1.0",
        params={"min_sep": 6, "l2_reg": 1e-3},
        term_descriptions={
            "neg_lr_contact": "Negative mean long-range distogram contact probability",
            "direct_l2": "Direct L2 regularization on DesignVars",
        },
        direction="minimize",
        comparability_scope="t6_ubq_opt_v1",
    )

    def _opt_fn(inp: LossInput):
        cprobs = inp.states["ubq_1ubq"].distogram.contact_probs
        n = cprobs.shape[0]
        idx = jnp.arange(n)
        sep_mask = (jnp.abs(idx[:, None] - idx[None, :]) >= int(inp.loss_cfg["min_sep"])).astype(cprobs.dtype)
        contact_term = -jnp.sum(cprobs * sep_mask) / jnp.maximum(
            jnp.sum(sep_mask), jnp.asarray(1.0, dtype=cprobs.dtype)
        )
        assert inp.design_vars is not None
        reg = jnp.asarray(float(inp.loss_cfg["l2_reg"]), dtype=contact_term.dtype) * jnp.mean(
            inp.design_vars["ubq_loop"] ** 2
        )
        return contact_term + reg, {"neg_lr_contact": contact_term, "direct_l2": reg}

    opt_loss = FunctionalLoss(opt_meta, _opt_fn)
    schedule = _make_3stage_schedule(atomic_mode, total_steps=6)
    rec_opt = _RecordingStepOptimizer(SGDOptimizer(learning_rate=0.2))
    cfg = RunConfig(
        root_seed=42,
        precision_policy=policy,
        eval_atomic_feature_mode=atomic_mode,  # type: ignore[arg-type]
        eval_recycle_count=0,
        eval_rng_policy="fixed",
        vjp_mode="joint",
    )

    chk = check_problem(
        spec,
        config=cfg,
        operation="run",
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=rec_opt,
        schedule=schedule,
    )
    assert chk.ok is True

    t_start = time.perf_counter()
    with _zero_diffusion_call_guard():
        res = run_in_memory(
            chk.prepared,
            schedule=schedule,
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            optimizer=rec_opt,
            adapter=adapter,
            config=cfg,
            feature_strategy=FeatureStrategy(),
            atom_map_cache=StepAtomMapCache(),
        )
    wall_s = time.perf_counter() - t_start

    assert res.run_status == RunStatus.COMPLETED
    assert len(res.commit_history) == 7  # commit_seq 0..6
    assert [c.commit_seq for c in res.commit_history] == list(range(7))
    assert len(res.opt_history) == 6
    assert res.final_eval.commit_seq == 6
    assert np.isfinite(res.final_eval.eval_score) and np.isfinite(res.best_eval.eval_score)
    assert all(np.isfinite(o.opt_loss) for o in res.opt_history)

    # Zero drift on all 68 fixed residues across every commit 0..6!
    for ev in res.commit_history:
        seq = ev.candidate.state_chain_seqs["ubq_1ubq"]["A"]
        assert len(seq) == 76
        for idx_fix, expected_aa in fixed_residues.items():
            assert seq[idx_fix] == expected_aa, f"Fixed residue {idx_fix} drifted at commit {ev.commit_seq}"

    assert rec_opt.step0_record is not None
    step0_err = _check_sgd_step0_host_recomputation(rec_opt.step0_record)

    t6_context["evidence"]["runs"][f"ubiquitin_1ubq_{atomic_mode}"] = {
        "atomic_feature_mode": atomic_mode,
        "num_commits": len(res.commit_history),
        "num_opt_steps": len(res.opt_history),
        "step0_host_update_max_abs_err": step0_err,
        "final_commit_seq": res.final_eval.commit_seq,
        "final_eval_score": res.final_eval.eval_score,
        "best_commit_seq": res.best_eval.commit_seq,
        "best_eval_score": res.best_eval.eval_score,
        "opt_losses": [o.opt_loss for o in res.opt_history],
        "eval_scores": [c.eval_score for c in res.commit_history],
        "wall_seconds": wall_s,
        "memory": _gpu_memory_snapshot(),
    }


# ---------------------------------------------------------------------------
# T6.2: 2-state protein+ligand nonlinear opt loop + custom Optimizer + resume
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("atomic_mode", ["dynamic_argmax", "fixed_x"])
def test_t6_multistate_protein_ligand_real_opt_loop_and_resume(
    t6_context: dict[str, Any], atomic_mode: str
) -> None:
    policy = t6_context["policy"]
    adapter = t6_context["adapter"]

    spec = ProblemInputSpec(
        states=(
            StateInputSpec(
                state_id="holo",
                chains=(
                    ProteinChainInput(
                        chain_id="pocket",
                        sequence="MKVLIAGDSE",
                        fixed_residues={0: "M", 1: "K", 8: "S", 9: "E"},
                    ),
                    LigandChainInput(
                        chain_id="lig_eoh",
                        ligand_spec=LigandSpec(kind="ccd", ccd_ids=("EOH",)),
                    ),
                ),
                design_bindings=(
                    DesignBinding(
                        var_id="pocket_var",
                        var_indices=(0, 1, 2, 3, 4, 5),
                        chain_id="pocket",
                        residue_indices=(2, 3, 4, 5, 6, 7),
                    ),
                ),
                token_buckets=(32,),
            ),
            StateInputSpec(
                state_id="apo",
                chains=(
                    ProteinChainInput(
                        chain_id="pocket_apo",
                        sequence="MKVLIAGDSE",
                        fixed_residues={0: "M", 1: "K", 8: "S", 9: "E"},
                    ),
                ),
                design_bindings=(
                    DesignBinding(
                        var_id="pocket_var",
                        var_indices=(0, 1, 2, 3, 4, 5),
                        chain_id="pocket_apo",
                        residue_indices=(2, 3, 4, 5, 6, 7),
                    ),
                ),
                token_buckets=(32,),
            ),
        ),
        design_vars={"pocket_var": 6},
        root_seed=77,
        init_mode="random",
        precision_policy=policy,
    )

    eval_meta = LossMetadata(
        loss_id="t6_multistate_nonlinear_eval",
        loss_version="1.0",
        params={"apo_weight": 0.5},
        term_descriptions={
            "holo_pl_contact": "Mean protein-ligand contact probability in holo",
            "apo_contact": "Mean intra-protein contact probability in apo",
        },
        direction="minimize",
        comparability_scope="t6_multistate_v1",
    )

    def _eval_fn(inp: LossInput):
        vh = inp.states["holo"]
        va = inp.states["apo"]
        ch = vh.distogram.contact_probs
        pm = jnp.asarray(vh.masks.protein_token_mask, dtype=jnp.bool_)
        lm = jnp.asarray(vh.masks.ligand_token_mask, dtype=jnp.bool_)
        pl = (pm[:, None] & lm[None, :]).astype(ch.dtype)
        holo_pl = jnp.sum(ch * pl) / jnp.maximum(jnp.sum(pl), jnp.asarray(1.0, dtype=ch.dtype))
        apo_c = jnp.mean(va.distogram.contact_probs)
        # Nonlinear cross-state objective
        total = -holo_pl + jnp.asarray(float(inp.loss_cfg["apo_weight"]), dtype=ch.dtype) * (
            (apo_c - holo_pl) ** 2
        )
        return total, {"holo_pl_contact": holo_pl, "apo_contact": apo_c}

    eval_loss = FunctionalLoss(eval_meta, _eval_fn)

    opt_meta = LossMetadata(
        loss_id="t6_multistate_nonlinear_opt",
        loss_version="1.0",
        params={"apo_weight": 0.5, "l2_reg": 1e-3},
        term_descriptions={
            "holo_pl_contact": "Mean protein-ligand contact probability in holo",
            "apo_contact": "Mean intra-protein contact probability in apo",
            "direct_l2": "Direct L2 regularization on DesignVars",
        },
        direction="minimize",
        comparability_scope="t6_multistate_opt_v1",
    )

    def _opt_fn(inp: LossInput):
        total_base, base_terms = _eval_fn(inp)
        assert inp.design_vars is not None
        reg = jnp.asarray(float(inp.loss_cfg["l2_reg"]), dtype=total_base.dtype) * jnp.mean(
            inp.design_vars["pocket_var"] ** 2
        )
        return total_base + reg, {**base_terms, "direct_l2": reg}

    opt_loss = FunctionalLoss(opt_meta, _opt_fn)
    schedule = _make_3stage_schedule(atomic_mode, total_steps=6)

    # Use AdamOptimizer for dynamic_argmax and custom user RMSProp for fixed_x!
    raw_opt: OptimizerProtocol = (
        AdamOptimizer(learning_rate=0.2)
        if atomic_mode == "dynamic_argmax"
        else _CustomUserRMSPropOptimizer(learning_rate=0.15)
    )
    rec_opt = _RecordingStepOptimizer(raw_opt)
    cfg = RunConfig(
        root_seed=77,
        precision_policy=policy,
        eval_atomic_feature_mode=atomic_mode,  # type: ignore[arg-type]
        eval_recycle_count=0,
        eval_rng_policy="fixed",
        vjp_mode="two_pass",
    )

    prepared = check_problem(
        spec,
        config=cfg,
        operation="run",
        opt_loss_fn=opt_loss,
        eval_loss_fn=eval_loss,
        optimizer=rec_opt,
        schedule=schedule,
    ).prepared

    t_start = time.perf_counter()
    with _zero_diffusion_call_guard():
        cont = run_in_memory(
            prepared,
            schedule=schedule,
            opt_loss_fn=opt_loss,
            eval_loss_fn=eval_loss,
            optimizer=rec_opt,
            adapter=adapter,
            config=cfg,
            feature_strategy=FeatureStrategy(),
            atom_map_cache=StepAtomMapCache(),
        )
    wall_s = time.perf_counter() - t_start

    assert cont.run_status == RunStatus.COMPLETED
    assert len(cont.commit_history) == 7
    assert len(cont.opt_history) == 6
    assert all(o.grad_record.vjp_mode == "two_pass" for o in cont.opt_history)
    for ev in cont.commit_history:
        for sid, cid in (("holo", "pocket"), ("apo", "pocket_apo")):
            seq = ev.candidate.state_chain_seqs[sid][cid]
            assert seq[:2] == "MK" and seq[-2:] == "SE"

    assert rec_opt.step0_record is not None
    if atomic_mode == "dynamic_argmax":
        step0_err = _check_adam_step0_host_recomputation(rec_opt.step0_record)
    else:
        # Host check for custom RMSProp step 0 (sq_avg_0 == 0 -> s_1 = 0.1 * g^2)
        r0 = rec_opt.step0_record
        lr0 = float(r0["sched_opt_params"].get("learning_rate", 0.15))
        g0 = r0["g0"]["pocket_var"].astype(np.float64)
        s1 = 0.1 * (g0 * g0)
        exp_v1 = r0["v0"]["pocket_var"].astype(np.float64) - lr0 * g0 / (np.sqrt(s1) + 1e-8)
        step0_err = float(np.max(np.abs(r0["v1"]["pocket_var"].astype(np.float64) - exp_v1)))
        assert step0_err <= 1e-6, f"Custom RMSProp step-0 error {step0_err} > 1e-6"

    # Also verify standalone score_candidate matches commit_seq=0 identically!
    with _zero_diffusion_call_guard():
        standalone = score_candidate(
            prepared,
            candidate=cont.commit_history[0].candidate,
            eval_loss_fn=eval_loss,
            adapter=adapter,
            config=cfg,
            feature_strategy=FeatureStrategy(),
        )
    score_diff = abs(standalone.candidate_eval.eval_score - cont.commit_history[0].eval_score)
    assert score_diff <= 1e-5, f"score_candidate vs commit_0 eval_score diff {score_diff}"

    # Verify in-memory checkpoint at commit 3 + resume 3..6 on real AF3!
    resume_checked = False
    resume_max_score_diff = 0.0
    if atomic_mode == "fixed_x":
        hooks_p1 = InMemoryHooks(checkpoint_at_commits=[3], stop_after_commit=3)
        opt_p1 = _CustomUserRMSPropOptimizer(learning_rate=0.15)
        with _zero_diffusion_call_guard():
            p1 = run_in_memory(
                prepared,
                schedule=schedule,
                opt_loss_fn=opt_loss,
                eval_loss_fn=eval_loss,
                optimizer=opt_p1,
                adapter=adapter,
                config=cfg,
                feature_strategy=FeatureStrategy(),
                hooks=hooks_p1,
            )
            snap3 = hooks_p1.checkpoint_states[0]
            host_payload = opt_p1.serialize_state(snap3.optimizer_state)
            opt_p2 = _CustomUserRMSPropOptimizer(learning_rate=0.15)
            restored_opt = opt_p2.deserialize_state(host_payload, prepared.design_space, policy)
            restored_state = dataclasses.replace(snap3, optimizer_state=restored_opt)
            p2 = run_in_memory(
                prepared,
                schedule=schedule,
                opt_loss_fn=opt_loss,
                eval_loss_fn=eval_loss,
                optimizer=opt_p2,
                adapter=adapter,
                config=cfg,
                feature_strategy=FeatureStrategy(),
                initial_loop_state=restored_state,
                parent_history=p1.commit_history,
            )
        assert p2.run_status == RunStatus.COMPLETED
        assert len(p2.commit_history) == 7
        for c_cont, c_res in zip(cont.commit_history, p2.commit_history):
            assert c_res.candidate.seq_digest == c_cont.candidate.seq_digest
            resume_max_score_diff = max(
                resume_max_score_diff, abs(c_res.eval_score - c_cont.eval_score)
            )
        assert p2.final_eval.commit_seq == cont.final_eval.commit_seq
        assert p2.best_eval.commit_seq == cont.best_eval.commit_seq
        resume_checked = True

    t6_context["evidence"]["runs"][f"multistate_pl_{atomic_mode}"] = {
        "atomic_feature_mode": atomic_mode,
        "optimizer_id": raw_opt.metadata.optimizer_id,
        "vjp_mode": "two_pass",
        "num_commits": len(cont.commit_history),
        "num_opt_steps": len(cont.opt_history),
        "step0_host_update_max_abs_err": step0_err,
        "standalone_score_vs_commit0_abs_diff": score_diff,
        "final_commit_seq": cont.final_eval.commit_seq,
        "final_eval_score": cont.final_eval.eval_score,
        "best_commit_seq": cont.best_eval.commit_seq,
        "best_eval_score": cont.best_eval.eval_score,
        "opt_losses": [o.opt_loss for o in cont.opt_history],
        "eval_scores": [c.eval_score for c in cont.commit_history],
        "resume_checked": resume_checked,
        "resume_max_score_diff": resume_max_score_diff,
        "wall_seconds": wall_s,
        "memory": _gpu_memory_snapshot(),
    }
class _RealAF3AuxSpyAdapter:
    """Thin pass-through spy around real AF3Adapter verifying return_aux_embeddings on every pass."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.loaded_params = inner.loaded_params
        self.precision_policy = inner.precision_policy
        self.num_msa = inner.num_msa
        self.remat_pairformer = inner.remat_pairformer
        self.remat_recycle = inner.remat_recycle
        self.call_log: list[dict[str, Any]] = []

    def forward(
        self,
        feats_s: Any,
        atom_map_s: Any,
        identity_s: Any,
        recycles: int,
        rng_key: Any,
        *,
        recycle_grad_mode: str = "full",
        return_aux_embeddings: bool = False,
    ) -> Any:
        self.call_log.append({
            "state_id": feats_s.state_id,
            "recycles": int(recycles),
            "recycle_grad_mode": recycle_grad_mode,
            "return_aux_embeddings": bool(return_aux_embeddings),
        })
        return self._inner.forward(
            feats_s,
            atom_map_s,
            identity_s,
            recycles,
            rng_key,
            recycle_grad_mode=recycle_grad_mode,
            return_aux_embeddings=return_aux_embeddings,
        )


def test_t6_real_af3_aux_embeddings_two_pass_and_joint_opt_loop(
    t6_context: dict[str, Any],
) -> None:
    """Real AF3 GPU aux-enabled optimization check: Two-Pass & Joint forward aux embeddings & gradients."""
    from hallucination_lab.core.backward import BackwardEngine
    from hallucination_lab.core.engine import derive_step_rng_bundle
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.core.representation import SequenceRepresentation

    raw_adapter = t6_context["adapter"]
    policy: PrecisionPolicy = t6_context["policy"]

    spec = ProblemInputSpec(
        states=(
            StateInputSpec(
                state_id="holo_aux",
                chains=(
                    ProteinChainInput(
                        chain_id="A",
                        sequence="MKVLIAGDSEKT",
                        fixed_residues={0: "M", 1: "K", 10: "K", 11: "T"},
                    ),
                    LigandChainInput(
                        chain_id="L",
                        ligand_spec=LigandSpec(kind="ccd", ccd_ids=("EOH",)),
                    ),
                ),
                design_bindings=(
                    DesignBinding(
                        var_id="pocket_var",
                        var_indices=(0, 1, 2, 3, 4, 5, 6, 7),
                        chain_id="A",
                        residue_indices=(2, 3, 4, 5, 6, 7, 8, 9),
                    ),
                ),
                token_buckets=(32,),
            ),
            StateInputSpec(
                state_id="apo_aux",
                chains=(
                    ProteinChainInput(
                        chain_id="A",
                        sequence="MKVLIAGDSEKT",
                        fixed_residues={0: "M", 1: "K", 10: "K", 11: "T"},
                    ),
                ),
                design_bindings=(
                    DesignBinding(
                        var_id="pocket_var",
                        var_indices=(0, 1, 2, 3, 4, 5, 6, 7),
                        chain_id="A",
                        residue_indices=(2, 3, 4, 5, 6, 7, 8, 9),
                    ),
                ),
                token_buckets=(32,),
            ),
        ),
        design_vars={"pocket_var": 8},
        root_seed=2027,
        init_mode="sequence",
        init_sequences={"pocket_var": "VLIAGDSE"},
        precision_policy=policy,
    )

    def _build_aux_loss(aux_weight: float, loss_id: str) -> FunctionalLoss:
        meta = LossMetadata(
            loss_id=loss_id,
            loss_version="1.0",
            params={"aux_weight": aux_weight},
            term_descriptions={
                "pl_contact": "Negative mean protein-ligand contact probability",
                "aux_embed_l2": "Mean squared single+pair AF3 trunk aux embeddings",
            },
            direction="minimize",
            comparability_scope="t6_aux_embed_v1",
        )

        def _fn(inp: LossInput):
            holo = inp.states["holo_aux"]
            apo = inp.states["apo_aux"]
            assert holo.masks.atom_valid_mask is not None and holo.masks.atom_valid_mask.flags.writeable is False
            assert apo.masks.atom_valid_mask is not None and apo.masks.atom_valid_mask.flags.writeable is False
            pm = jnp.asarray(holo.masks.protein_token_mask, dtype=jnp.bool_)
            lm = jnp.asarray(holo.masks.ligand_token_mask, dtype=jnp.bool_)
            pl = (pm[:, None] & lm[None, :]).astype(holo.distogram.contact_probs.dtype)
            c_term = -jnp.sum(holo.distogram.contact_probs * pl) / jnp.maximum(
                jnp.sum(pl), jnp.asarray(1.0, dtype=holo.distogram.contact_probs.dtype)
            )
            if aux_weight != 0.0:
                s_h = holo.forward_out.aux_outputs["single"]
                p_h = holo.forward_out.aux_outputs["pair"]
                s_a = apo.forward_out.aux_outputs["single"]
                p_a = apo.forward_out.aux_outputs["pair"]
                a_term = jnp.asarray(aux_weight, dtype=c_term.dtype) * (
                    0.5 * (jnp.mean(s_h ** 2) + jnp.mean(s_a ** 2))
                    + 0.25 * (jnp.mean(p_h ** 2) + jnp.mean(p_a ** 2))
                )
            else:
                a_term = jnp.asarray(0.0, dtype=c_term.dtype)
            return c_term + a_term, {"pl_contact": c_term, "aux_embed_l2": a_term}

        return FunctionalLoss(meta, _fn)

    opt_loss_aux = _build_aux_loss(0.1, "t6_real_af3_aux_opt")
    opt_loss_no_aux = _build_aux_loss(0.0, "t6_real_af3_no_aux_opt")
    eval_loss_aux = _build_aux_loss(0.1, "t6_real_af3_aux_eval")

    schedule = PhasedSchedule(
        phases=(
            SchedulePhaseSpec(
                phase_id="aux_soft_phase",
                steps=2,
                atomic_feature_mode="fixed_x",
                recycle_count=0,
                soft_weight=1.0,
                hard_weight=0.0,
                temperature=1.0,
                learning_rate=0.15,
            ),
        )
    )
    cfg_tp = RunConfig(
        root_seed=2027,
        precision_policy=policy,
        eval_atomic_feature_mode="fixed_x",
        eval_recycle_count=0,
        eval_rng_policy="fixed",
        vjp_mode="two_pass",
        return_aux_embeddings=True,
    )

    spy_adapter = _RealAF3AuxSpyAdapter(raw_adapter)
    chk = check_problem(
        spec,
        config=cfg_tp,
        operation="run",
        opt_loss_fn=opt_loss_aux,
        eval_loss_fn=eval_loss_aux,
        optimizer=AdamOptimizer(learning_rate=0.15),
        schedule=schedule,
        adapter=spy_adapter,
    )
    assert chk.ok is True
    assert len(spy_adapter.call_log) == 0

    t0 = time.perf_counter()
    with _zero_diffusion_call_guard():
        res_tp = run_in_memory(
            chk.prepared,
            schedule=schedule,
            opt_loss_fn=opt_loss_aux,
            eval_loss_fn=eval_loss_aux,
            optimizer=AdamOptimizer(learning_rate=0.15),
            adapter=spy_adapter,
            config=cfg_tp,
            feature_strategy=FeatureStrategy(),
            atom_map_cache=StepAtomMapCache(),
        )
    wall_s = time.perf_counter() - t0

    assert res_tp.run_status == RunStatus.COMPLETED
    assert [c.commit_seq for c in res_tp.commit_history] == [0, 1, 2]
    assert all(np.isfinite(c.eval_score) for c in res_tp.commit_history)
    assert all(np.isfinite(o.opt_loss) for o in res_tp.opt_history)
    # Two-Pass executes initial + re-eval passes for both states at each step PLUS pure-hard evals; ALL MUST have return_aux_embeddings=True
    assert len(spy_adapter.call_log) >= 10
    assert all(entry["return_aux_embeddings"] is True for entry in spy_adapter.call_log)

    # Step-0 Joint vs Two-Pass aux gradient parity + non-zero aux cotangent effect on real AF3 weights
    prepared = chk.prepared
    state_ids = tuple(sorted(prepared.topology_maps.keys()))
    rep = SequenceRepresentation(prepared.design_space)
    feat = FeatureStrategy()
    s0 = schedule.initial_state()
    k0 = derive_step_rng_bundle(2027, 0, state_ids)
    h0 = rep.project_hard(
        prepared.init_vars,
        prepared.design_space,
        prepared.state_statics,
        prepared.topology_maps,
        s0,
        k0.rep_key,
        k0.rep_key_digest,
    )
    idents = {sid: feat.build_model_identity(prepared.state_statics[sid], prepared.topology_maps[sid], h0) for sid in state_ids}
    amaps = {sid: feat.prepare_atom_map(prepared.state_statics[sid], prepared.topology_maps[sid], h0, s0.atomic_feature_mode) for sid in state_ids}

    with _zero_diffusion_call_guard():
        _, g_tp, _, _ = BackwardEngine().value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=s0,
            hard_decision=h0,
            atom_maps=amaps,
            identities=idents,
            model_keys=k0.model_keys,
            rep_key=k0.rep_key,
            representation=rep,
            binder=MultistateBinder(),
            feature_strategy=feat,
            adapter=raw_adapter,
            loss_fn=opt_loss_aux,
            vjp_mode="two_pass",
            precision_policy=policy,
            return_aux_embeddings=True,
        )
        _, g_joint, _, _ = BackwardEngine().value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=s0,
            hard_decision=h0,
            atom_maps=amaps,
            identities=idents,
            model_keys=k0.model_keys,
            rep_key=k0.rep_key,
            representation=rep,
            binder=MultistateBinder(),
            feature_strategy=feat,
            adapter=raw_adapter,
            loss_fn=opt_loss_aux,
            vjp_mode="joint",
            precision_policy=policy,
            return_aux_embeddings=True,
        )
        _, g_no_aux, _, _ = BackwardEngine().value_and_grad(
            prepared.init_vars,
            prepared=prepared,
            sched_state=s0,
            hard_decision=h0,
            atom_maps=amaps,
            identities=idents,
            model_keys=k0.model_keys,
            rep_key=k0.rep_key,
            representation=rep,
            binder=MultistateBinder(),
            feature_strategy=feat,
            adapter=raw_adapter,
            loss_fn=opt_loss_no_aux,
            vjp_mode="two_pass",
            precision_policy=policy,
            return_aux_embeddings=False,
        )

    gt = np.asarray(g_tp["pocket_var"], dtype=np.float64)
    gj = np.asarray(g_joint["pocket_var"], dtype=np.float64)
    gn = np.asarray(g_no_aux["pocket_var"], dtype=np.float64)
    assert np.all(np.isfinite(gt)) and np.all(np.isfinite(gj))
    joint_vs_tp_max_abs = float(np.max(np.abs(gt - gj)))
    cos_sim = float(np.dot(gt.ravel(), gj.ravel()) / (np.linalg.norm(gt) * np.linalg.norm(gj) + 1e-12))
    aux_grad_delta = float(np.max(np.abs(gt - gn)))
    assert cos_sim >= 0.9999, f"Real AF3 aux Joint vs Two-Pass cosine similarity {cos_sim} < 0.9999"
    assert joint_vs_tp_max_abs <= 1e-4, f"Real AF3 aux Joint vs Two-Pass max_abs {joint_vs_tp_max_abs} > 1e-4"
    assert aux_grad_delta > 1e-4, f"Real AF3 aux loss term produced negligible grad delta {aux_grad_delta}"

    t6_context["evidence"]["runs"]["real_af3_aux_embeddings_two_pass"] = {
        "vjp_mode": "two_pass",
        "return_aux_embeddings": True,
        "num_commits": len(res_tp.commit_history),
        "num_opt_steps": len(res_tp.opt_history),
        "adapter_forward_calls_all_aux_true": len(spy_adapter.call_log),
        "joint_vs_twopass_step0_grad_max_abs": joint_vs_tp_max_abs,
        "joint_vs_twopass_step0_grad_cosine": cos_sim,
        "aux_vs_no_aux_step0_grad_max_abs": aux_grad_delta,
        "opt_losses": [o.opt_loss for o in res_tp.opt_history],
        "eval_scores": [c.eval_score for c in res_tp.commit_history],
        "wall_seconds": wall_s,
        "memory": _gpu_memory_snapshot(),
    }

def _write_json_atomic(out_path: Path, payload: Mapping[str, Any]) -> None:
    """Persist structured evidence JSON atomically so completed cases are never lost on later failure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, out_path)

def _fp64_grad_comparison(
    g_ref: Mapping[str, Any],
    g_test: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute host FP64 full-vector and per-variable gradient comparison with explicit norm normalization."""
    var_ids = sorted(g_ref.keys())
    assert var_ids == sorted(g_test.keys()), f"Gradient var_id mismatch: {var_ids} vs {sorted(g_test.keys())}"

    ref_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    per_var: dict[str, dict[str, float]] = {}

    for vid in var_ids:
        a = np.asarray(g_ref[vid], dtype=np.float64)
        b = np.asarray(g_test[vid], dtype=np.float64)
        assert a.shape == b.shape, f"Shape mismatch for {vid}: {a.shape} vs {b.shape}"
        assert np.all(np.isfinite(a)), f"Non-finite reference gradient for {vid}"
        assert np.all(np.isfinite(b)), f"Non-finite test gradient for {vid}"
        diff = a - b
        norm_a = float(np.linalg.norm(a.ravel()))
        norm_b = float(np.linalg.norm(b.ravel()))
        diff_l2 = float(np.linalg.norm(diff.ravel()))
        denom = max(norm_a, 1e-12)
        per_var[vid] = {
            "norm_ref": norm_a,
            "norm_test": norm_b,
            "norm_denom": denom,
            "diff_l2": diff_l2,
            "rel_l2": diff_l2 / denom,
            "max_abs": float(np.max(np.abs(diff))),
            "cosine": float(np.dot(a.ravel(), b.ravel()) / (norm_a * norm_b + 1e-30)),
        }
        ref_parts.append(a.ravel())
        test_parts.append(b.ravel())

    vec_a = np.concatenate(ref_parts)
    vec_b = np.concatenate(test_parts)
    vec_diff = vec_a - vec_b
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    diff_l2 = float(np.linalg.norm(vec_diff))
    denom = max(norm_a, 1e-12)
    full = {
        "norm_ref": norm_a,
        "norm_test": norm_b,
        "norm_denom": denom,
        "diff_l2": diff_l2,
        "rel_l2": diff_l2 / denom,
        "max_abs": float(np.max(np.abs(vec_diff))),
        "cosine": float(np.dot(vec_a, vec_b) / (norm_a * norm_b + 1e-30)),
    }
    return {"full": full, "per_var": per_var}


def _build_fp32_production_vjp_problem(policy: PrecisionPolicy) -> ProblemInputSpec:
    """Small benign 2-state protein+ligand problem exercising BOTH within-state repeated slots and cross-state sharing.

    - ``homodimer_holo_fp32`` (19 tokens <= bucket 32): two benign 8-aa protein copies
      (chains ``A`` and ``B``) plus CCD ``EOH`` (ethanol). ``shared_core`` is bound across
      both chain ``A`` and chain ``B`` WITH repeated source slots ``(0, 1)`` inside chain ``B``
      (exercising real production ``MultistateBinder`` scatter-add within a state), while
      ``holo_tail`` is bound only on chain ``A``.
    - ``monomer_apo_fp32`` (8 tokens <= bucket 32): single benign 8-aa protein chain ``A``
      also sharing ``shared_core`` across states.
    """
    return ProblemInputSpec(
        states=(
            StateInputSpec(
                state_id="homodimer_holo_fp32",
                chains=(
                    ProteinChainInput(
                        chain_id="A",
                        sequence="MKAGDSET",
                        fixed_residues={0: "M", 1: "K"},
                    ),
                    ProteinChainInput(
                        chain_id="B",
                        sequence="MKAGDSET",
                        fixed_residues={0: "M", 1: "K"},
                    ),
                    LigandChainInput(
                        chain_id="L",
                        ligand_spec=LigandSpec(kind="ccd", ccd_ids=("EOH",)),
                    ),
                ),
                design_bindings=(
                    DesignBinding(
                        var_id="shared_core",
                        var_indices=(0, 1, 2, 3),
                        chain_id="A",
                        residue_indices=(2, 3, 4, 5),
                    ),
                    DesignBinding(
                        var_id="holo_tail",
                        var_indices=(0, 1),
                        chain_id="A",
                        residue_indices=(6, 7),
                    ),
                    DesignBinding(
                        var_id="shared_core",
                        var_indices=(0, 1, 2, 3, 0, 1),
                        chain_id="B",
                        residue_indices=(2, 3, 4, 5, 6, 7),
                    ),
                ),
                token_buckets=(32,),
            ),
            StateInputSpec(
                state_id="monomer_apo_fp32",
                chains=(
                    ProteinChainInput(
                        chain_id="A",
                        sequence="MKAGDSET",
                        fixed_residues={0: "M", 1: "K", 6: "E", 7: "T"},
                    ),
                ),
                design_bindings=(
                    DesignBinding(
                        var_id="shared_core",
                        var_indices=(0, 1, 2, 3),
                        chain_id="A",
                        residue_indices=(2, 3, 4, 5),
                    ),
                ),
                token_buckets=(32,),
            ),
        ),
        design_vars={"shared_core": 4, "holo_tail": 2},
        root_seed=2028,
        init_mode="random",
        precision_policy=policy,
    )


def _build_fp32_production_vjp_loss(
    policy: PrecisionPolicy,
    *,
    w_aux: float = 1.0,
    w_direct_vars: float = 1.0,
    w_direct_rep: float = 1.0,
    w_direct_binding: float = 1.0,
    loss_id: str = "t6_fp32_prod_vjp_composite",
) -> FunctionalLoss:
    """Composite multistate loss exercising nonlinear cross-state coupling, aux embeddings, and direct vars/rep/binding terms."""
    meta = LossMetadata(
        loss_id=loss_id,
        loss_version="1.0",
        params={
            "w_aux": float(w_aux),
            "w_direct_vars": float(w_direct_vars),
            "w_direct_rep": float(w_direct_rep),
            "w_direct_binding": float(w_direct_binding),
        },
        term_descriptions={
            "nonlinear_distogram_coupling": "Nonlinear cross-state coupling of homodimer holo & monomer apo distograms",
            "aux_embeddings_coupling": "Nonlinear cross-state coupling of AF3 trunk single and pair aux embeddings",
            "direct_design_vars": "Direct regularization on continuous DesignVars",
            "direct_seq_rep": "Direct penalty on SeqRepresentation probs, continuous_seq, and hard_one_hot",
            "direct_state_binding": "Direct penalty on per-state bound sequence tensors (token/profile/probs/continuous)",
        },
        direction="minimize",
        comparability_scope="t6_fp32_prod_vjp_v1",
    )

    def _compute(inp: LossInput):
        holo = inp.states["homodimer_holo_fp32"]
        apo = inp.states["monomer_apo_fp32"]

        # Verify ordinary production step masks & forward precision policy metadata on every state
        for view in (holo, apo):
            am = view.masks.atom_valid_mask
            assert am is not None, f"Production step atom_valid_mask missing on {view.state_id}"
            assert isinstance(am, np.ndarray) and am.dtype == np.bool_ and am.flags.writeable is False
            expected_active = int(np.sum(np.asarray(view.atom_map.atom_to_token) >= 0))
            assert int(np.sum(am)) == expected_active
            assert view.forward_out.precision_policy_digest == policy.policy_digest
            assert "single" in view.forward_out.aux_outputs and "pair" in view.forward_out.aux_outputs

        dtype = holo.distogram.contact_probs.dtype

        # 1) Nonlinear cross-state distogram coupling (homodimer protein-ligand + inter-chain vs monomer apo)
        h_pm = jnp.asarray(holo.masks.protein_token_mask, dtype=jnp.bool_)
        h_lm = jnp.asarray(holo.masks.ligand_token_mask, dtype=jnp.bool_)
        h_pv = jnp.asarray(holo.distogram.pair_valid_mask, dtype=jnp.bool_)
        h_pl_mask = (h_pm[:, None] & h_lm[None, :] & h_pv).astype(dtype)
        # Inter-chain A (0..7) vs B (8..15) contacts in homodimer
        h_idx = jnp.arange(holo.distogram.contact_probs.shape[0])
        h_ab_mask = (((h_idx[:, None] < 8) & (h_idx[None, :] >= 8) & (h_idx[None, :] < 16)) & h_pv).astype(dtype)
        c_holo_pl = jnp.sum(holo.distogram.contact_probs * h_pl_mask) / jnp.maximum(
            jnp.sum(h_pl_mask), jnp.asarray(1.0, dtype=dtype)
        )
        c_holo_ab = jnp.sum(holo.distogram.contact_probs * h_ab_mask) / jnp.maximum(
            jnp.sum(h_ab_mask), jnp.asarray(1.0, dtype=dtype)
        )
        c_holo = 0.6 * c_holo_pl + 0.4 * c_holo_ab

        a_pv = jnp.asarray(apo.distogram.pair_valid_mask, dtype=jnp.bool_)
        a_idx = jnp.arange(apo.distogram.contact_probs.shape[0])
        a_sep = ((jnp.abs(a_idx[:, None] - a_idx[None, :]) >= 2) & a_pv).astype(dtype)
        c_apo = jnp.sum(apo.distogram.contact_probs * a_sep) / jnp.maximum(
            jnp.sum(a_sep), jnp.asarray(1.0, dtype=dtype)
        )
        disto_term = (
            jnp.logaddexp(jnp.asarray(2.0, dtype=dtype) * (-c_holo), jnp.asarray(1.5, dtype=dtype) * c_apo)
            + jnp.asarray(0.5, dtype=dtype) * (c_holo - c_apo) ** 2
        )

        # 2) Nonlinear cross-state AF3 trunk auxiliary embeddings (single + pair)
        if w_aux != 0.0:
            sh = jnp.mean(holo.forward_out.aux_outputs["single"] ** 2)
            ph = jnp.mean(holo.forward_out.aux_outputs["pair"] ** 2)
            sa = jnp.mean(apo.forward_out.aux_outputs["single"] ** 2)
            pa = jnp.mean(apo.forward_out.aux_outputs["pair"] ** 2)
            aux_term = jnp.asarray(0.05 * w_aux, dtype=dtype) * jnp.sqrt(
                jnp.asarray(1e-4, dtype=dtype)
                + (sh + jnp.asarray(0.5, dtype=dtype) * ph) * (sa + jnp.asarray(0.5, dtype=dtype) * pa)
                + sh
                + ph
                + sa
            )
        else:
            aux_term = jnp.asarray(0.0, dtype=dtype)

        # 3) Direct DesignVars term
        assert inp.design_vars is not None
        if w_direct_vars != 0.0:
            v_sh = inp.design_vars["shared_core"]
            v_tl = inp.design_vars["holo_tail"]
            vars_term = jnp.asarray(0.04 * w_direct_vars, dtype=dtype) * (
                jnp.mean(v_sh ** 2) + jnp.asarray(0.7, dtype=dtype) * jnp.mean(v_tl ** 2)
            )
        else:
            vars_term = jnp.asarray(0.0, dtype=dtype)

        # 4) Direct SeqRepresentation term (probs + continuous_seq + hard_one_hot, summed along 20-AA axis)
        assert inp.seq_rep is not None
        if w_direct_rep != 0.0:
            rep_term = jnp.asarray(0.25 * w_direct_rep, dtype=dtype) * (
                jnp.mean(jnp.sum(inp.seq_rep.probs["shared_core"] ** 2, axis=-1))
                + jnp.mean(jnp.sum(inp.seq_rep.continuous_seq["holo_tail"] ** 2, axis=-1))
                + jnp.asarray(0.5, dtype=dtype)
                * jnp.mean(jnp.sum(inp.seq_rep.hard_one_hot["shared_core"] * inp.seq_rep.probs["shared_core"], axis=-1))
            )
        else:
            rep_term = jnp.asarray(0.0, dtype=dtype)

        # 5) Direct StateSeqBinding term across both states (exercises repeated-slot & cross-state bindings)
        if w_direct_binding != 0.0:
            bind_term = jnp.asarray(0.25 * w_direct_binding, dtype=dtype) * (
                jnp.mean(jnp.sum(holo.seq_binding.token_seq ** 2, axis=-1))
                + jnp.mean(jnp.sum(holo.seq_binding.profile_seq * holo.seq_binding.probs, axis=-1))
                + jnp.mean(jnp.sum(apo.seq_binding.continuous_seq ** 2, axis=-1))
            )
        else:
            bind_term = jnp.asarray(0.0, dtype=dtype)

        total = disto_term + aux_term + vars_term + rep_term + bind_term
        return total, {
            "nonlinear_distogram_coupling": disto_term,
            "aux_embeddings_coupling": aux_term,
            "direct_design_vars": vars_term,
            "direct_seq_rep": rep_term,
            "direct_state_binding": bind_term,
        }

    return FunctionalLoss(meta, _compute)


def test_t6_real_af3_fp32_production_backward_joint_vs_twopass_vjp() -> None:
    """Focused real AF3 FP32 verification of production BackwardEngine Joint vs Two-Pass VJP.

    Exercises the ACTUAL production pipeline (zero hand-built JAX surrogates):
      InputPrepare -> SequenceRepresentation -> MultistateBinder (within-state repeated-slot
      scatter-add + cross-state variable sharing) -> FeatureStrategy + make_step_masks ->
      AF3Adapter (FP32 verification policy, remat=True, return_aux_embeddings=True) ->
      BackwardEngine (vjp_mode="joint" vs "two_pass").

    Verifies predeclared FP32 relative L2 <= 1e-5 in host FP64 reductions across both
    R=0 and R=1 (recycle_grad_mode="full") plus non-zero contribution of auxiliary
    embeddings and direct vars/representation/binding terms.
    """
    import gc
    from hallucination_lab.core.af3_adapter import AF3Adapter
    from hallucination_lab.core.backward import BackwardEngine
    from hallucination_lab.core.engine import derive_step_rng_bundle
    from hallucination_lab.core.inputs import InputPrepare
    from hallucination_lab.core.loss import extract_host_loss_scalars
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.core.representation import SequenceRepresentation

    weights_path = _require_real_af3_gpu()
    policy = PrecisionPolicy.fp32_verification()

    # Clear any earlier module compilation caches before loading FP32 weights on a 24GB card
    jax.clear_caches()
    gc.collect()

    t_load0 = time.perf_counter()
    adapter = AF3Adapter.from_weights(
        weights_path,
        precision_policy=policy,
        remat_pairformer=True,
        remat_recycle=True,
    )
    load_s = time.perf_counter() - t_load0

    try:
        spec = _build_fp32_production_vjp_problem(policy)
        prepared = InputPrepare().prepare(spec)
        state_ids = tuple(sorted(prepared.topology_maps.keys()))
        rep = SequenceRepresentation(prepared.design_space)
        binder = MultistateBinder()
        feat = FeatureStrategy()
        bwd = BackwardEngine()
        full_loss = _build_fp32_production_vjp_loss(policy)

        evidence: dict[str, Any] = {
            "suite": "T6_real_af3_fp32_production_backward_joint_vs_twopass_vjp",
            "precision_policy_digest": policy.policy_digest,
            "model_digest": adapter.loaded_params.model_digest,
            "weights_digest": adapter.loaded_params.weights_digest,
            "scope_count": adapter.loaded_params.scope_count,
            "load_seconds": load_s,
            "device_after_load": _gpu_memory_snapshot(),
            "fixture": {
                "design_vars": dict(prepared.design_space.vars),
                "states": {
                    sid: {
                        "num_tokens": prepared.topology_maps[sid].num_tokens,
                        "token_bucket": prepared.state_statics[sid].token_bucket,
                        "atom_bucket": prepared.state_statics[sid].atom_bucket,
                        "bindings": [
                            {
                                "var_id": b.var_id,
                                "chain_id": b.chain_id,
                                "var_indices": list(b.var_indices),
                                "residue_indices": list(b.residue_indices),
                            }
                            for b in prepared.topology_maps[sid].design_bindings
                        ],
                    }
                    for sid in state_ids
                },
            },
            "gates": {
                "grad_rel_l2_max": 1e-5,
                "loss_rel_diff_max": 1e-5,
                "grad_cosine_min": 1.0 - 1e-8,
                "aux_ablation_diff_l2_min": 1e-5,
                "aux_ablation_rel_delta_min": 1e-4,
            },
            "cases": {},
        }
        ev_dir = os.environ.get("HALLUCINATION_LAB_EVIDENCE_DIR", "").strip()
        ev_out_path = Path(ev_dir) / "t6_fp32_production_vjp_proof.json" if ev_dir else None

        for recycle_count in (0, 1):
            case_name = f"R{recycle_count}_full"
            schedule = PhasedSchedule(
                phases=(
                    SchedulePhaseSpec(
                        phase_id=f"fp32_vjp_{case_name}",
                        steps=1,
                        mode="soft",
                        atomic_feature_mode="dynamic_argmax",
                        recycle_count=recycle_count,
                        recycle_grad_mode="full",
                        soft_weight=1.0,
                        hard_weight=0.0,
                        temperature=0.8,
                        learning_rate=0.1,
                    ),
                )
            )
            s0 = schedule.initial_state()
            k0 = derive_step_rng_bundle(2028, 0, state_ids)
            h0 = rep.project_hard(
                prepared.init_vars,
                prepared.design_space,
                prepared.state_statics,
                prepared.topology_maps,
                s0,
                k0.rep_key,
                k0.rep_key_digest,
            )
            idents = {
                sid: feat.build_model_identity(prepared.state_statics[sid], prepared.topology_maps[sid], h0)
                for sid in state_ids
            }
            amaps = {
                sid: feat.prepare_atom_map(
                    prepared.state_statics[sid],
                    prepared.topology_maps[sid],
                    h0,
                    s0.atomic_feature_mode,
                )
                for sid in state_ids
            }

            spy_joint = _RealAF3AuxSpyAdapter(adapter)
            spy_tp = _RealAF3AuxSpyAdapter(adapter)

            with _zero_diffusion_call_guard():
                t_j0 = time.perf_counter()
                loss_j, g_j, rec_j, fwd_j = bwd.value_and_grad(
                    prepared.init_vars,
                    prepared=prepared,
                    sched_state=s0,
                    hard_decision=h0,
                    atom_maps=amaps,
                    identities=idents,
                    model_keys=k0.model_keys,
                    rep_key=k0.rep_key,
                    representation=rep,
                    binder=binder,
                    feature_strategy=feat,
                    adapter=spy_joint,
                    loss_fn=full_loss,
                    vjp_mode="joint",
                    precision_policy=policy,
                    return_aux_embeddings=True,
                )
                wall_j = time.perf_counter() - t_j0

                t_tp0 = time.perf_counter()
                loss_tp, g_tp, rec_tp, fwd_tp = bwd.value_and_grad(
                    prepared.init_vars,
                    prepared=prepared,
                    sched_state=s0,
                    hard_decision=h0,
                    atom_maps=amaps,
                    identities=idents,
                    model_keys=k0.model_keys,
                    rep_key=k0.rep_key,
                    representation=rep,
                    binder=binder,
                    feature_strategy=feat,
                    adapter=spy_tp,
                    loss_fn=full_loss,
                    vjp_mode="two_pass",
                    precision_policy=policy,
                    return_aux_embeddings=True,
                )
                wall_tp = time.perf_counter() - t_tp0

            # Verify strict spy pass counts, aux flags, recycle flags, and precision metadata
            assert len(spy_joint.call_log) == len(state_ids)
            assert len(spy_tp.call_log) == 2 * len(state_ids)
            for entry in (*spy_joint.call_log, *spy_tp.call_log):
                assert entry["return_aux_embeddings"] is True
                assert entry["recycles"] == recycle_count
                assert entry["recycle_grad_mode"] == "full"
            for sid in state_ids:
                assert fwd_j[sid].precision_policy_digest == policy.policy_digest
                assert fwd_tp[sid].precision_policy_digest == policy.policy_digest

            # Loss & term host FP64 checks
            loss_val_j, terms_j = extract_host_loss_scalars(loss_j)
            loss_val_tp, terms_tp = extract_host_loss_scalars(loss_tp)
            loss_abs_diff = abs(float(loss_val_j) - float(loss_val_tp))
            loss_rel_diff = loss_abs_diff / max(abs(float(loss_val_j)), 1e-12)
            terms_max_abs = max(
                abs(float(terms_j[k]) - float(terms_tp[k])) for k in sorted(terms_j.keys())
            )
            assert loss_rel_diff <= 1e-5, f"{case_name}: loss_rel_diff={loss_rel_diff} > 1e-5"

            # GradRecord integrity & parity
            assert rec_j.finite_ok is True and rec_tp.finite_ok is True
            assert rec_j.vjp_mode == "joint" and rec_tp.vjp_mode == "two_pass"
            assert rec_j.diff_status == rec_tp.diff_status
            assert rec_j.surrogate_sources == rec_tp.surrogate_sources
            assert rec_j.detached_branches == rec_tp.detached_branches

            # Predeclared FP32 relative L2 <= 1e-5 gate in host FP64 reductions
            grad_cmp = _fp64_grad_comparison(g_j, g_tp)
            assert grad_cmp["full"]["norm_ref"] > 1e-5, f"{case_name}: degenerate zero gradient"
            assert grad_cmp["full"]["rel_l2"] <= 1e-5, (
                f"{case_name}: full grad rel_l2={grad_cmp['full']['rel_l2']:.3e} > 1e-5"
            )
            assert grad_cmp["full"]["cosine"] >= 1.0 - 1e-8, (
                f"{case_name}: full grad cosine={grad_cmp['full']['cosine']:.12f}"
            )
            for vid, vm in grad_cmp["per_var"].items():
                assert vm["norm_ref"] > 1e-5, f"{case_name}/{vid}: degenerate zero gradient"
                assert vm["rel_l2"] <= 1e-5, (
                    f"{case_name}/{vid}: per-var rel_l2={vm['rel_l2']:.3e} > 1e-5"
                )

            # Record main parity result immediately and flush JSON BEFORE ablations
            ablation_records: dict[str, Any] = {}
            evidence["cases"][case_name] = {
                "recycle_count": recycle_count,
                "recycle_grad_mode": "full",
                "joint_forward_calls": len(spy_joint.call_log),
                "twopass_forward_calls": len(spy_tp.call_log),
                "all_aux_true": True,
                "joint_total_loss": float(loss_val_j),
                "twopass_total_loss": float(loss_val_tp),
                "loss_abs_diff": loss_abs_diff,
                "loss_rel_diff": loss_rel_diff,
                "joint_terms": {k: float(v) for k, v in terms_j.items()},
                "twopass_terms": {k: float(v) for k, v in terms_tp.items()},
                "terms_max_abs_diff": terms_max_abs,
                "grad_record_joint": {
                    "diff_status": rec_j.diff_status,
                    "surrogate_sources": list(rec_j.surrogate_sources),
                    "detached_branches": list(rec_j.detached_branches),
                    "finite_ok": rec_j.finite_ok,
                    "vjp_mode": rec_j.vjp_mode,
                },
                "grad_record_twopass": {
                    "diff_status": rec_tp.diff_status,
                    "surrogate_sources": list(rec_tp.surrogate_sources),
                    "detached_branches": list(rec_tp.detached_branches),
                    "finite_ok": rec_tp.finite_ok,
                    "vjp_mode": rec_tp.vjp_mode,
                },
                "full_grad_fp64": grad_cmp["full"],
                "per_var_fp64": grad_cmp["per_var"],
                "ablations": ablation_records,
                "wall_seconds_joint": wall_j,
                "wall_seconds_twopass": wall_tp,
                "memory_after_case": _gpu_memory_snapshot(),
            }
            if ev_out_path is not None:
                _write_json_atomic(ev_out_path, evidence)

            # At R=0: prove real AF3 aux contribution (gated, without detaching main output),
            # and record all 3 direct-term ablations as diagnostics (direct paths are verified
            # against own-norm host FP64 oracles in test_t6_real_af3_fp32_direct_path_gradient_oracle_coverage).
            if recycle_count == 0:
                ablation_specs = (
                    ("no_aux", {"w_aux": 0.0}, True),
                    ("no_direct_vars", {"w_direct_vars": 0.0}, False),
                    ("no_direct_rep", {"w_direct_rep": 0.0}, False),
                    ("no_direct_binding", {"w_direct_binding": 0.0}, False),
                )
                with _zero_diffusion_call_guard():
                    for ab_name, ab_kwargs, gate_against_full in ablation_specs:
                        ab_loss_fn = _build_fp32_production_vjp_loss(
                            policy,
                            loss_id=f"t6_fp32_prod_vjp_{ab_name}",
                            **ab_kwargs,
                        )
                        ab_loss_out, g_ab, rec_ab, _ = bwd.value_and_grad(
                            prepared.init_vars,
                            prepared=prepared,
                            sched_state=s0,
                            hard_decision=h0,
                            atom_maps=amaps,
                            identities=idents,
                            model_keys=k0.model_keys,
                            rep_key=k0.rep_key,
                            representation=rep,
                            binder=binder,
                            feature_strategy=feat,
                            adapter=adapter,
                            loss_fn=ab_loss_fn,
                            vjp_mode="two_pass",
                            precision_policy=policy,
                            return_aux_embeddings=True,
                        )
                        assert rec_ab.finite_ok is True
                        ab_loss_val, _ = extract_host_loss_scalars(ab_loss_out)
                        ab_cmp = _fp64_grad_comparison(g_tp, g_ab)
                        ablation_records[ab_name] = {
                            "role": "active_aux_gate" if gate_against_full else "diagnostic_only_see_isolated_oracle_test",
                            "ablated_total_loss": float(ab_loss_val),
                            "diff_l2_vs_full": ab_cmp["full"]["diff_l2"],
                            "rel_delta_vs_full": ab_cmp["full"]["rel_l2"],
                            "max_abs_vs_full": ab_cmp["full"]["max_abs"],
                            "per_var_rel_delta": {
                                vid: vm["rel_l2"] for vid, vm in ab_cmp["per_var"].items()
                            },
                        }
                        if ev_out_path is not None:
                            _write_json_atomic(ev_out_path, evidence)
                        if gate_against_full:
                            assert ab_cmp["full"]["diff_l2"] > 1e-5 and ab_cmp["full"]["rel_l2"] > 1e-4, (
                                f"{case_name} ablation {ab_name} had negligible grad contribution: "
                                f"diff_l2={ab_cmp['full']['diff_l2']:.3e}, rel_l2={ab_cmp['full']['rel_l2']:.3e}"
                            )
                evidence["cases"][case_name]["memory_after_case"] = _gpu_memory_snapshot()
                if ev_out_path is not None:
                    _write_json_atomic(ev_out_path, evidence)

            # Clear XLA & adapter compilation caches between heavy recycle cases to stay inside 24GB
            if hasattr(adapter, "_compiled_fns"):
                adapter._compiled_fns.clear()
            jax.clear_caches()
            gc.collect()

        evidence["device_final"] = _gpu_memory_snapshot()
        if ev_out_path is not None:
            _write_json_atomic(ev_out_path, evidence)
    finally:
        if "ev_out_path" in locals() and ev_out_path is not None and "evidence" in locals():
            evidence["device_final"] = _gpu_memory_snapshot()
            _write_json_atomic(ev_out_path, evidence)
        if hasattr(adapter, "_compiled_fns"):
            adapter._compiled_fns.clear()
        del adapter
        jax.clear_caches()
        gc.collect()
# ---------------------------------------------------------------------------
# Dedicated Direct-Path Gradient Oracle Coverage (Own-Norm Host FP64 Oracles
# + Stop-Gradient Negative Controls through Real AF3 FP32 Production Backward)
# ---------------------------------------------------------------------------


def _host_fp64_softmax_rows(z_f64: np.ndarray) -> np.ndarray:
    """Independent host float64 row-wise softmax (zero JAX/production dependencies)."""
    z_shift = z_f64 - np.max(z_f64, axis=-1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def _host_fp64_softmax_vjp(
    probs_f64: np.ndarray,
    g_probs_f64: np.ndarray,
    *,
    logit_scale_f64: float,
) -> np.ndarray:
    """Closed-form host float64 VJP through p = softmax(logit_scale * V)."""
    dot = np.sum(probs_f64 * g_probs_f64, axis=-1, keepdims=True)
    return logit_scale_f64 * probs_f64 * (g_probs_f64 - dot)


def _oracle_fp64_direct_design_vars(
    v_shared_f64: np.ndarray,
    v_tail_f64: np.ndarray,
) -> tuple[float, dict[str, np.ndarray]]:
    """Independent host FP64 analytical oracle for isolated direct_design_vars.

    Matches: 0.04 * (mean(V_shared^2) + 0.7 * mean(V_tail^2))
    Gradients: g_shared = 0.08 * V_shared / size_shared, g_tail = 0.056 * V_tail / size_tail.
    """
    c0 = float(np.float32(0.04))
    c1 = float(np.float32(0.7))
    loss = c0 * (float(np.mean(v_shared_f64 ** 2)) + c1 * float(np.mean(v_tail_f64 ** 2)))
    g_shared = (2.0 * c0 / float(v_shared_f64.size)) * v_shared_f64
    g_tail = (2.0 * c0 * c1 / float(v_tail_f64.size)) * v_tail_f64
    return loss, {"shared_core": g_shared, "holo_tail": g_tail}


def _oracle_fp64_direct_seq_rep(
    v_shared_f64: np.ndarray,
    v_tail_f64: np.ndarray,
    *,
    alpha: float = 2.0,
    temperature: float = 0.8,
) -> tuple[float, dict[str, np.ndarray]]:
    """Independent host FP64 analytical oracle for isolated direct_seq_rep.

    Explicitly implements mode='soft', soft_weight=1.0, hard_weight=0.0,
    ste_backend='softmax', bias_placement='pre_temp' without invoking
    BackwardEngine, SequenceRepresentation, or the tested loss implementation:
      z = (alpha / temperature) * V
      p = softmax(z, axis=-1)
      continuous_seq = p
      hard_one_hot primal = one_hot(argmax(z, axis=-1)), proxy JVP d(hard_one_hot)/dp = I
      L = 0.25 * (mean_i sum_a p_sh^2 + mean_i sum_a p_tl^2 + 0.5 * mean_i sum_a h_sh * p_sh)
    """
    c_rep = float(np.float32(0.25))
    c_half = float(np.float32(0.5))
    scale = float(np.float32(alpha)) / float(np.float32(temperature))

    z_sh = scale * v_shared_f64
    z_tl = scale * v_tail_f64
    p_sh = _host_fp64_softmax_rows(z_sh)
    p_tl = _host_fp64_softmax_rows(z_tl)

    hard_ids_sh = np.argmax(z_sh, axis=-1)
    h_sh = np.zeros_like(p_sh)
    h_sh[np.arange(v_shared_f64.shape[0]), hard_ids_sh] = 1.0

    l_sh = float(v_shared_f64.shape[0])
    l_tl = float(v_tail_f64.shape[0])
    loss = c_rep * (
        float(np.mean(np.sum(p_sh ** 2, axis=-1)))
        + float(np.mean(np.sum(p_tl ** 2, axis=-1)))
        + c_half * float(np.mean(np.sum(h_sh * p_sh, axis=-1)))
    )

    # Product rule with STE proxy d(ste_one_hot(p))/dp = I: d(h * p)/dp = h + p
    g_p_sh = (c_rep / l_sh) * (2.0 * p_sh + c_half * (h_sh + p_sh))
    g_p_tl = (c_rep / l_tl) * (2.0 * p_tl)
    return loss, {
        "shared_core": _host_fp64_softmax_vjp(p_sh, g_p_sh, logit_scale_f64=scale),
        "holo_tail": _host_fp64_softmax_vjp(p_tl, g_p_tl, logit_scale_f64=scale),
    }


def _oracle_fp64_direct_state_binding(
    v_shared_f64: np.ndarray,
    v_tail_f64: np.ndarray,
    *,
    alpha: float = 2.0,
    temperature: float = 0.8,
) -> tuple[float, dict[str, np.ndarray]]:
    """Independent host FP64 analytical oracle for isolated direct_state_binding.

    Explicitly encodes fixed one-hot residue constants (zero gradient) and the exact
    repeated-slot within-state + cross-state scatter-add multiplicities of
    _build_fp32_production_vjp_problem without calling MultistateBinder or BackwardEngine:
      - homodimer_holo_fp32 (R_holo=16): 4 fixed residues; shared_core bound at A:(2..5)
        and B:(2..5, 6..7) with slot multiplicities [3, 3, 2, 2]; holo_tail at A:(6,7) -> [1, 1].
      - monomer_apo_fp32 (R_apo=8): 4 fixed residues; shared_core at A:(2..5) -> [1, 1, 1, 1];
        holo_tail -> [0, 0].
      - Under soft_weight=1, hard_weight=0, token_seq_source=profile_source='pseudo',
        profile_grad=True: token_seq == profile_seq == probs == continuous_seq == p on editable slots.
    """
    c_bind = float(np.float32(0.25))
    scale = float(np.float32(alpha)) / float(np.float32(temperature))

    p_sh = _host_fp64_softmax_rows(scale * v_shared_f64)
    p_tl = _host_fp64_softmax_rows(scale * v_tail_f64)

    r_holo = 16.0
    r_apo = 8.0
    n_fixed_holo = 4.0
    n_fixed_apo = 4.0
    mult_holo_sh = np.array([3.0, 3.0, 2.0, 2.0], dtype=np.float64)
    mult_holo_tl = np.array([1.0, 1.0], dtype=np.float64)
    mult_apo_sh = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    sq_sh = np.sum(p_sh ** 2, axis=-1)
    sq_tl = np.sum(p_tl ** 2, axis=-1)

    holo_row_sum = n_fixed_holo + float(np.dot(mult_holo_sh, sq_sh)) + float(np.dot(mult_holo_tl, sq_tl))
    apo_row_sum = n_fixed_apo + float(np.dot(mult_apo_sh, sq_sh))

    # holo has sum(token_seq^2) + sum(profile_seq * probs) = 2 * sum(q^2); apo has sum(continuous_seq^2)
    loss = c_bind * ((2.0 / r_holo) * holo_row_sum + (1.0 / r_apo) * apo_row_sum)

    # Scatter-add cotangents onto each source slot j
    coeff_sh = c_bind * ((4.0 / r_holo) * mult_holo_sh + (2.0 / r_apo) * mult_apo_sh)
    coeff_tl = c_bind * ((4.0 / r_holo) * mult_holo_tl)
    g_p_sh = coeff_sh[:, None] * p_sh
    g_p_tl = coeff_tl[:, None] * p_tl

    return loss, {
        "shared_core": _host_fp64_softmax_vjp(p_sh, g_p_sh, logit_scale_f64=scale),
        "holo_tail": _host_fp64_softmax_vjp(p_tl, g_p_tl, logit_scale_f64=scale),
    }


def _build_isolated_direct_loss(
    policy: PrecisionPolicy,
    *,
    target: str,
    stop_direct_grad: bool = False,
) -> FunctionalLoss:
    """Build an isolated single-term direct-path Loss reusing the exact expression & coefficients.

    Runs inside production BackwardEngine alongside real AF3Adapter forward outputs (verifying
    ordinary production step masks and forward precision metadata), isolating one direct path
    so gradients are normalized against that path's own independent FP64 oracle scale.
    When ``stop_direct_grad=True``, wraps only the target direct tensors in ``stop_gradient``
    to construct a negative control preserving exact forward loss while zeroing gradients.
    """
    assert target in ("direct_design_vars", "direct_seq_rep", "direct_state_binding")
    suffix = "neg_stop_grad" if stop_direct_grad else "pos"
    meta = LossMetadata(
        loss_id=f"t6_fp32_isolated_{target}_{suffix}",
        loss_version="1.0",
        params={"target": target, "stop_direct_grad": bool(stop_direct_grad)},
        term_descriptions={target: f"Isolated {target} direct-path oracle verification term"},
        direction="minimize",
        comparability_scope=f"t6_fp32_isolated_{target}_v1",
    )

    def _maybe_stop(x: jax.Array) -> jax.Array:
        return jax.lax.stop_gradient(x) if stop_direct_grad else x

    def _compute(inp: LossInput):
        holo = inp.states["homodimer_holo_fp32"]
        apo = inp.states["monomer_apo_fp32"]
        for view in (holo, apo):
            am = view.masks.atom_valid_mask
            assert am is not None and isinstance(am, np.ndarray) and am.dtype == np.bool_ and am.flags.writeable is False
            expected_active = int(np.sum(np.asarray(view.atom_map.atom_to_token) >= 0))
            assert int(np.sum(am)) == expected_active
            assert view.forward_out.precision_policy_digest == policy.policy_digest
            assert "single" in view.forward_out.aux_outputs and "pair" in view.forward_out.aux_outputs

        dtype = holo.distogram.contact_probs.dtype

        if target == "direct_design_vars":
            assert inp.design_vars is not None
            v_sh = _maybe_stop(inp.design_vars["shared_core"])
            v_tl = _maybe_stop(inp.design_vars["holo_tail"])
            val = jnp.asarray(0.04, dtype=dtype) * (
                jnp.mean(v_sh ** 2) + jnp.asarray(0.7, dtype=dtype) * jnp.mean(v_tl ** 2)
            )
        elif target == "direct_seq_rep":
            assert inp.seq_rep is not None
            p_sh = _maybe_stop(inp.seq_rep.probs["shared_core"])
            c_tl = _maybe_stop(inp.seq_rep.continuous_seq["holo_tail"])
            h_sh = _maybe_stop(inp.seq_rep.hard_one_hot["shared_core"])
            val = jnp.asarray(0.25, dtype=dtype) * (
                jnp.mean(jnp.sum(p_sh ** 2, axis=-1))
                + jnp.mean(jnp.sum(c_tl ** 2, axis=-1))
                + jnp.asarray(0.5, dtype=dtype) * jnp.mean(jnp.sum(h_sh * p_sh, axis=-1))
            )
        else:
            h_tok = _maybe_stop(holo.seq_binding.token_seq)
            h_prof = _maybe_stop(holo.seq_binding.profile_seq)
            h_probs = _maybe_stop(holo.seq_binding.probs)
            a_cont = _maybe_stop(apo.seq_binding.continuous_seq)
            val = jnp.asarray(0.25, dtype=dtype) * (
                jnp.mean(jnp.sum(h_tok ** 2, axis=-1))
                + jnp.mean(jnp.sum(h_prof * h_probs, axis=-1))
                + jnp.mean(jnp.sum(a_cont ** 2, axis=-1))
            )

        return val, {target: val}

    return FunctionalLoss(meta, _compute)


def test_t6_real_af3_fp32_direct_path_gradient_oracle_coverage() -> None:
    """Dedicated real AF3 FP32 verification of direct vars/rep/binding gradient paths against own-norm host FP64 oracles.

    Cleanly separated from R0/R1 full-composite parity so direct paths with intrinsically small
    analytic norms are verified against their OWN independent closed-form FP64 oracles (not
    diluted by ~1e4 full AF3 gradient norms), together with stop_gradient negative controls that
    preserve forward values but zero gradients and MUST be rejected by the exact same oracles.
    """
    import gc
    from hallucination_lab.core.af3_adapter import AF3Adapter
    from hallucination_lab.core.backward import BackwardEngine
    from hallucination_lab.core.engine import derive_step_rng_bundle
    from hallucination_lab.core.inputs import InputPrepare
    from hallucination_lab.core.loss import extract_host_loss_scalars
    from hallucination_lab.core.multistate import MultistateBinder
    from hallucination_lab.core.representation import SequenceRepresentation

    weights_path = _require_real_af3_gpu()
    policy = PrecisionPolicy.fp32_verification()

    jax.clear_caches()
    gc.collect()

    t_load0 = time.perf_counter()
    adapter = AF3Adapter.from_weights(
        weights_path,
        precision_policy=policy,
        remat_pairformer=True,
        remat_recycle=True,
    )
    load_s = time.perf_counter() - t_load0

    ev_dir = os.environ.get("HALLUCINATION_LAB_EVIDENCE_DIR", "").strip()
    ev_out_path = Path(ev_dir) / "t6_fp32_direct_path_oracle_coverage.json" if ev_dir else None

    try:
        spec = _build_fp32_production_vjp_problem(policy)
        prepared = InputPrepare().prepare(spec)
        state_ids = tuple(sorted(prepared.topology_maps.keys()))
        rep = SequenceRepresentation(prepared.design_space)
        binder = MultistateBinder()
        feat = FeatureStrategy()
        bwd = BackwardEngine()

        schedule = PhasedSchedule(
            phases=(
                SchedulePhaseSpec(
                    phase_id="fp32_direct_oracle_R0_full",
                    steps=1,
                    mode="soft",
                    atomic_feature_mode="dynamic_argmax",
                    recycle_count=0,
                    recycle_grad_mode="full",
                    soft_weight=1.0,
                    hard_weight=0.0,
                    temperature=0.8,
                    learning_rate=0.1,
                ),
            )
        )
        s0 = schedule.initial_state()
        k0 = derive_step_rng_bundle(2028, 0, state_ids)
        h0 = rep.project_hard(
            prepared.init_vars,
            prepared.design_space,
            prepared.state_statics,
            prepared.topology_maps,
            s0,
            k0.rep_key,
            k0.rep_key_digest,
        )
        idents = {
            sid: feat.build_model_identity(prepared.state_statics[sid], prepared.topology_maps[sid], h0)
            for sid in state_ids
        }
        amaps = {
            sid: feat.prepare_atom_map(
                prepared.state_statics[sid],
                prepared.topology_maps[sid],
                h0,
                s0.atomic_feature_mode,
            )
            for sid in state_ids
        }

        v_sh_f64 = np.asarray(prepared.init_vars["shared_core"], dtype=np.float64)
        v_tl_f64 = np.asarray(prepared.init_vars["holo_tail"], dtype=np.float64)

        evidence: dict[str, Any] = {
            "suite": "T6_real_af3_fp32_direct_path_gradient_oracle_coverage",
            "precision_policy_digest": policy.policy_digest,
            "model_digest": adapter.loaded_params.model_digest,
            "weights_digest": adapter.loaded_params.weights_digest,
            "scope_count": adapter.loaded_params.scope_count,
            "load_seconds": load_s,
            "device_after_load": _gpu_memory_snapshot(),
            "gates": {
                "direct_design_vars_rel_max": 1e-6,
                "direct_seq_rep_rel_max": 1e-5,
                "direct_state_binding_rel_max": 1e-5,
                "negative_control_rel_l2_min": 0.99,
            },
            "paths": {},
        }

        path_specs = (
            ("direct_design_vars", _oracle_fp64_direct_design_vars, 1e-6),
            ("direct_seq_rep", _oracle_fp64_direct_seq_rep, 1e-5),
            ("direct_state_binding", _oracle_fp64_direct_state_binding, 1e-5),
        )

        for path_name, oracle_fn, rel_tol in path_specs:
            oracle_loss, oracle_grads = oracle_fn(v_sh_f64, v_tl_f64)
            oracle_norms = {vid: float(np.linalg.norm(arr.ravel())) for vid, arr in oracle_grads.items()}
            for vid, onorm in oracle_norms.items():
                assert onorm > 1e-6, f"{path_name}/{vid} oracle gradient unexpectedly tiny: {onorm}"

            pos_loss_fn = _build_isolated_direct_loss(policy, target=path_name, stop_direct_grad=False)
            neg_loss_fn = _build_isolated_direct_loss(policy, target=path_name, stop_direct_grad=True)

            mode_results: dict[str, Any] = {}
            pos_grads_by_mode: dict[str, Any] = {}

            with _zero_diffusion_call_guard():
                for mode in ("joint", "two_pass"):
                    pos_out, pos_g, pos_rec, _ = bwd.value_and_grad(
                        prepared.init_vars,
                        prepared=prepared,
                        sched_state=s0,
                        hard_decision=h0,
                        atom_maps=amaps,
                        identities=idents,
                        model_keys=k0.model_keys,
                        rep_key=k0.rep_key,
                        representation=rep,
                        binder=binder,
                        feature_strategy=feat,
                        adapter=adapter,
                        loss_fn=pos_loss_fn,
                        vjp_mode=mode,
                        precision_policy=policy,
                        return_aux_embeddings=True,
                    )
                    assert pos_rec.finite_ok is True
                    pos_loss_val, _ = extract_host_loss_scalars(pos_out)
                    pos_loss_rel = abs(float(pos_loss_val) - oracle_loss) / max(abs(oracle_loss), 1e-12)
                    pos_cmp = _fp64_grad_comparison(oracle_grads, pos_g)
                    pos_grads_by_mode[mode] = pos_g

                    neg_out, neg_g, neg_rec, _ = bwd.value_and_grad(
                        prepared.init_vars,
                        prepared=prepared,
                        sched_state=s0,
                        hard_decision=h0,
                        atom_maps=amaps,
                        identities=idents,
                        model_keys=k0.model_keys,
                        rep_key=k0.rep_key,
                        representation=rep,
                        binder=binder,
                        feature_strategy=feat,
                        adapter=adapter,
                        loss_fn=neg_loss_fn,
                        vjp_mode=mode,
                        precision_policy=policy,
                        return_aux_embeddings=True,
                    )
                    assert neg_rec.finite_ok is True
                    neg_loss_val, _ = extract_host_loss_scalars(neg_out)
                    neg_loss_rel = abs(float(neg_loss_val) - oracle_loss) / max(abs(oracle_loss), 1e-12)
                    neg_cmp = _fp64_grad_comparison(oracle_grads, neg_g)

                    mode_results[mode] = {
                        "positive": {
                            "loss": float(pos_loss_val),
                            "loss_rel_err_vs_oracle": pos_loss_rel,
                            "grad_vs_oracle_full": pos_cmp["full"],
                            "grad_vs_oracle_per_var": pos_cmp["per_var"],
                            "diff_status": pos_rec.diff_status,
                        },
                        "negative_stop_gradient": {
                            "loss": float(neg_loss_val),
                            "loss_rel_err_vs_oracle": neg_loss_rel,
                            "grad_vs_oracle_full": neg_cmp["full"],
                            "grad_vs_oracle_per_var": neg_cmp["per_var"],
                            "rejected_by_oracle": bool(neg_cmp["full"]["rel_l2"] > rel_tol),
                        },
                    }

            j_vs_tp = _fp64_grad_comparison(pos_grads_by_mode["joint"], pos_grads_by_mode["two_pass"])
            evidence["paths"][path_name] = {
                "rel_tol": rel_tol,
                "oracle_loss": oracle_loss,
                "oracle_grad_norms": oracle_norms,
                "modes": mode_results,
                "joint_vs_twopass_positive": j_vs_tp,
                "memory_after_path": _gpu_memory_snapshot(),
            }
            if ev_out_path is not None:
                _write_json_atomic(ev_out_path, evidence)

            # Assert positive oracle gates (both Joint & Two-Pass) AND negative control rejection
            for mode in ("joint", "two_pass"):
                pos_m = mode_results[mode]["positive"]
                assert pos_m["loss_rel_err_vs_oracle"] <= rel_tol, (
                    f"{path_name}/{mode}: loss_rel_err={pos_m['loss_rel_err_vs_oracle']:.3e} > {rel_tol}"
                )
                assert pos_m["grad_vs_oracle_full"]["rel_l2"] <= rel_tol, (
                    f"{path_name}/{mode}: full grad rel_l2={pos_m['grad_vs_oracle_full']['rel_l2']:.3e} > {rel_tol}"
                )
                for vid, vm in pos_m["grad_vs_oracle_per_var"].items():
                    assert vm["rel_l2"] <= rel_tol, (
                        f"{path_name}/{mode}/{vid}: per-var rel_l2={vm['rel_l2']:.3e} > {rel_tol}"
                    )

                neg_m = mode_results[mode]["negative_stop_gradient"]
                assert neg_m["loss_rel_err_vs_oracle"] <= rel_tol, (
                    f"{path_name}/{mode} neg control altered forward loss: {neg_m['loss_rel_err_vs_oracle']:.3e}"
                )
                assert neg_m["grad_vs_oracle_full"]["rel_l2"] >= 0.99, (
                    f"{path_name}/{mode} neg control NOT rejected by oracle: rel_l2={neg_m['grad_vs_oracle_full']['rel_l2']:.3e}"
                )
                for vid, vm in neg_m["grad_vs_oracle_per_var"].items():
                    assert vm["rel_l2"] >= 0.99, (
                        f"{path_name}/{mode}/{vid} neg control NOT rejected: rel_l2={vm['rel_l2']:.3e}"
                    )

            assert j_vs_tp["full"]["rel_l2"] <= rel_tol, (
                f"{path_name}: Joint vs Two-Pass rel_l2={j_vs_tp['full']['rel_l2']:.3e} > {rel_tol}"
            )

        evidence["device_final"] = _gpu_memory_snapshot()
        if ev_out_path is not None:
            _write_json_atomic(ev_out_path, evidence)
    finally:
        if ev_out_path is not None and "evidence" in locals():
            evidence["device_final"] = _gpu_memory_snapshot()
            _write_json_atomic(ev_out_path, evidence)
        if hasattr(adapter, "_compiled_fns"):
            adapter._compiled_fns.clear()
        del adapter
        jax.clear_caches()
        gc.collect()
