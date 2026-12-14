"""Explicit local custom Loss & Optimizer fixtures for M4 contract tests.

All factories here are explicitly referenced via ``ExtensionRef("tests.m4_fixtures.extensions:...")``
or CLI ``--loss-impl`` / ``--eval-loss-impl`` / ``--optimizer-impl`` flags (M1 §6).
Imports of JAX are intentionally lazy inside compute/step/init/deserialize methods so
importing this module or instantiating metadata for ``check`` does not initialize JAX.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping

from hallucination_lab.contracts import (
    DesignGrads,
    DesignSpace,
    DesignVars,
    Diagnostic,
    DiffDeclaration,
    ErrorCode,
    EvalDirection,
    HallucinationLabError,
    LossInput,
    LossMetadata,
    LossOutput,
    OptimizerMetadata,
    OptimizerState,
    PrecisionPolicy,
    StepObs,
)


def _dtype_from_name(name: str) -> Any:
    import jax
    import jax.numpy as jnp

    if name == "float64":
        jax.config.update("jax_enable_x64", True)
        return jnp.float64
    if name == "float32":
        return jnp.float32
    if name == "bfloat16":
        return jnp.bfloat16
    raise ValueError(f"Unsupported float dtype: {name!r}")


# ---------------------------------------------------------------------------
# Custom Loss implementations (pure-hard, opt-hybrid, tie-break, nonmonotonic)
# ---------------------------------------------------------------------------


class ContractPureHardLoss:
    """Pure-hard custom Loss depending only on distogram & seq_binding (never design_vars/seq_rep)."""

    def __init__(
        self,
        *,
        params: Mapping[str, Any] | None = None,
        loss_id: str = "m4_fixture.pure_hard_loss",
        loss_version: str = "1.0.0",
        direction: EvalDirection = "minimize",
        comparability_scope: str = "m4_fixture.pure_hard_v1",
    ) -> None:
        raw_params = {} if params is None else dict(params)
        self._target_contact = float(raw_params.get("target_contact", 0.35))
        self._seq_weight = float(raw_params.get("seq_weight", 0.25))
        self._direction: EvalDirection = direction
        self._metadata = LossMetadata(
            loss_id=loss_id,
            loss_version=loss_version,
            params=raw_params,
            term_descriptions={
                "contact_mse": "Mean squared error of valid pair contact probabilities against target_contact.",
                "aa_preference": "Position-weighted amino-acid preference energy over StateLossView.seq_binding.",
            },
            direction=direction,
            comparability_scope=comparability_scope,
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp

        state_ids = sorted(loss_input.states.keys())
        first_state = loss_input.states[state_ids[0]]
        dtype = jnp.asarray(first_state.distogram.contact_probs).dtype

        contact_terms = []
        seq_terms = []
        aa_weights = jnp.linspace(-0.4, 0.4, 20, dtype=dtype)

        for sid in state_ids:
            view = loss_input.states[sid]
            cp = jnp.asarray(view.distogram.contact_probs, dtype=dtype)
            pmask = jnp.asarray(view.masks.pair_valid_mask, dtype=dtype)
            denom = jnp.maximum(jnp.sum(pmask), jnp.asarray(1.0, dtype=dtype))
            diff = cp - jnp.asarray(self._target_contact, dtype=dtype)
            contact_terms.append(jnp.sum((diff * diff) * pmask) / denom)

            tok_seq = jnp.asarray(view.seq_binding.token_seq, dtype=dtype)
            r_len = tok_seq.shape[0]
            pos_w = jnp.linspace(0.5, 1.5, r_len, dtype=dtype)[:, None]
            seq_energy = jnp.mean((tok_seq * pos_w) @ aa_weights)
            seq_terms.append(seq_energy)

        contact_mse = jnp.mean(jnp.stack(contact_terms))
        aa_pref = jnp.mean(jnp.stack(seq_terms))
        raw_total = contact_mse + jnp.asarray(self._seq_weight, dtype=dtype) * aa_pref
        total = raw_total if self._direction == "minimize" else -raw_total

        return LossOutput(
            total_loss=total,
            terms={
                "contact_mse": contact_mse,
                "aa_preference": aa_pref,
            },
            metadata=self._metadata,
        )


def make_pure_hard_loss(**params: Any) -> ContractPureHardLoss:
    return ContractPureHardLoss(params=params)


def make_pure_hard_maximize_loss(**params: Any) -> ContractPureHardLoss:
    return ContractPureHardLoss(
        params=params,
        loss_id="m4_fixture.pure_hard_max_loss",
        loss_version="1.0.0",
        direction="maximize",
        comparability_scope="m4_fixture.pure_hard_max_v1",
    )


def make_altered_version_loss(**params: Any) -> ContractPureHardLoss:
    return ContractPureHardLoss(
        params=params,
        loss_id="m4_fixture.pure_hard_loss",
        loss_version="2.0.0",
        direction="minimize",
        comparability_scope="m4_fixture.pure_hard_v1",
    )


def make_altered_scope_loss(**params: Any) -> ContractPureHardLoss:
    return ContractPureHardLoss(
        params=params,
        loss_id="m4_fixture.pure_hard_loss",
        loss_version="1.0.0",
        direction="minimize",
        comparability_scope="m4_fixture.altered_scope_v2",
    )


class ContractOptHybridLoss:
    """Custom optimization Loss directly using design_vars, seq_rep, seq_binding, and nonlinear multistate."""

    def __init__(self, *, params: Mapping[str, Any] | None = None) -> None:
        raw_params = {} if params is None else dict(params)
        self._var_l2 = float(raw_params.get("var_l2", 0.05))
        self._rep_weight = float(raw_params.get("rep_weight", 0.10))
        self._cross_weight = float(raw_params.get("cross_state_weight", 0.50))
        self._metadata = LossMetadata(
            loss_id="m4_fixture.opt_hybrid_loss",
            loss_version="1.0.0",
            params=raw_params,
            term_descriptions={
                "contact_mean": "Mean contact probability squared penalty across states.",
                "var_l2": "Direct L2 regularization on continuous design_vars.",
                "rep_entropy_proxy": "Direct smooth term on seq_rep.probs.",
                "cross_state_nonlinear": "Nonlinear squared contrast across states when multistate.",
            },
            direction="minimize",
            comparability_scope="m4_fixture.opt_hybrid_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp

        state_ids = sorted(loss_input.states.keys())
        first_state = loss_input.states[state_ids[0]]
        dtype = jnp.asarray(first_state.distogram.contact_probs).dtype

        state_contacts = []
        binding_terms = []
        aa_w = jnp.linspace(-0.5, 0.5, 20, dtype=dtype)
        for sid in state_ids:
            view = loss_input.states[sid]
            cp = jnp.asarray(view.distogram.contact_probs, dtype=dtype)
            pmask = jnp.asarray(view.masks.pair_valid_mask, dtype=dtype)
            denom = jnp.maximum(jnp.sum(pmask), jnp.asarray(1.0, dtype=dtype))
            state_contacts.append(jnp.sum(cp * pmask) / denom)
            tok_seq = jnp.asarray(view.seq_binding.token_seq, dtype=dtype)
            binding_terms.append(jnp.mean(tok_seq @ aa_w))

        contact_mean = jnp.mean(jnp.stack(state_contacts)) + jnp.asarray(0.2, dtype=dtype) * jnp.mean(
            jnp.stack(binding_terms)
        )
        if len(state_contacts) >= 2:
            gap = state_contacts[0] - state_contacts[1]
            cross_nl = gap * gap
        else:
            cross_nl = (state_contacts[0] - jnp.asarray(0.4, dtype=dtype)) ** 2

        if loss_input.design_vars:
            var_terms = [
                jnp.mean(jnp.asarray(loss_input.design_vars[vid], dtype=dtype) ** 2)
                for vid in sorted(loss_input.design_vars.keys())
            ]
            var_l2_val = jnp.mean(jnp.stack(var_terms))
        else:
            var_l2_val = jnp.asarray(0.0, dtype=dtype)

        if loss_input.seq_rep is not None and loss_input.seq_rep.probs:
            rep_terms = [
                jnp.mean(jnp.asarray(loss_input.seq_rep.probs[vid], dtype=dtype) ** 2)
                for vid in sorted(loss_input.seq_rep.probs.keys())
            ]
            rep_val = jnp.mean(jnp.stack(rep_terms))
        else:
            rep_val = jnp.asarray(0.0, dtype=dtype)

        total = (
            contact_mean
            + jnp.asarray(self._var_l2, dtype=dtype) * var_l2_val
            + jnp.asarray(self._rep_weight, dtype=dtype) * rep_val
            + jnp.asarray(self._cross_weight, dtype=dtype) * cross_nl
        )
        return LossOutput(
            total_loss=total,
            terms={
                "contact_mean": contact_mean,
                "var_l2": var_l2_val,
                "rep_entropy_proxy": rep_val,
                "cross_state_nonlinear": cross_nl,
            },
            metadata=self._metadata,
        )


def make_opt_hybrid_loss(**params: Any) -> ContractOptHybridLoss:
    return ContractOptHybridLoss(params=params)


class ContractTieBreakEvalLoss:
    """Pure-hard EvalLoss returning an exact constant finite score to test earliest-commit tie-breaking."""

    def __init__(self, *, params: Mapping[str, Any] | None = None) -> None:
        raw_params = {} if params is None else dict(params)
        self._constant_score = float(raw_params.get("constant_score", 1.25))
        self._metadata = LossMetadata(
            loss_id="m4_fixture.tie_break_eval_loss",
            loss_version="1.0.0",
            params=raw_params,
            term_descriptions={
                "constant_plateau": "Exact constant finite score independent of sequence for tie-breaking verification.",
            },
            direction="minimize",
            comparability_scope="m4_fixture.tie_break_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp

        first_state = loss_input.states[sorted(loss_input.states.keys())[0]]
        dtype = jnp.asarray(first_state.distogram.contact_probs).dtype
        val = jnp.asarray(self._constant_score, dtype=dtype)
        return LossOutput(
            total_loss=val,
            terms={"constant_plateau": val},
            metadata=self._metadata,
        )


def make_tie_break_eval_loss(**params: Any) -> ContractTieBreakEvalLoss:
    return ContractTieBreakEvalLoss(params=params)


class ContractTargetSeqEvalLoss:
    """Pure-hard EvalLoss scoring distance to a specific target residue-index fraction (non-monotonic best)."""

    def __init__(self, *, params: Mapping[str, Any] | None = None) -> None:
        raw_params = {} if params is None else dict(params)
        self._target_mean_idx = float(raw_params.get("target_mean_idx", 9.5))
        self._metadata = LossMetadata(
            loss_id="m4_fixture.target_seq_eval_loss",
            loss_version="1.0.0",
            params=raw_params,
            term_descriptions={
                "idx_target_mse": "Squared distance of mean amino-acid channel index to target_mean_idx.",
            },
            direction="minimize",
            comparability_scope="m4_fixture.target_seq_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp

        state_ids = sorted(loss_input.states.keys())
        first_state = loss_input.states[state_ids[0]]
        dtype = jnp.asarray(first_state.distogram.contact_probs).dtype
        idx_vec = jnp.arange(20, dtype=dtype)
        means = []
        for sid in state_ids:
            tok_seq = jnp.asarray(loss_input.states[sid].seq_binding.token_seq, dtype=dtype)
            means.append(jnp.mean(tok_seq @ idx_vec))
        mean_idx = jnp.mean(jnp.stack(means))
        mse = (mean_idx - jnp.asarray(self._target_mean_idx, dtype=dtype)) ** 2
        return LossOutput(
            total_loss=mse,
            terms={"idx_target_mse": mse},
            metadata=self._metadata,
        )


def make_target_seq_eval_loss(**params: Any) -> ContractTargetSeqEvalLoss:
    return ContractTargetSeqEvalLoss(params=params)


# ---------------------------------------------------------------------------
# Custom Optimizer implementation (uses StepObs + JAX-free serialization)
# ---------------------------------------------------------------------------


class ContractObsMomentumOptimizer:
    """Custom OptimizerProtocol using momentum + read-only StepObs damping & JAX-free serialization."""

    def __init__(
        self,
        *,
        params: Mapping[str, Any] | None = None,
        optimizer_id: str = "m4_fixture.obs_momentum",
        optimizer_version: str = "1.0.0",
        state_version: int = 1,
        restore_compatibility: str = "m4_fixture.obs_momentum:v1",
    ) -> None:
        raw_params = {} if params is None else dict(params)
        self._lr = float(raw_params.get("lr", 0.35))
        self._momentum = float(raw_params.get("momentum", 0.5))
        self._obs_damp = float(raw_params.get("obs_damp", 0.05))
        self._metadata = OptimizerMetadata(
            optimizer_id=optimizer_id,
            optimizer_version=optimizer_version,
            state_version=state_version,
            params=raw_params,
            restore_compatibility=restore_compatibility,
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

        dtype = _dtype_from_name(precision_policy.param_dtype)
        velocity = {
            vid: jnp.zeros((length, 20), dtype=dtype)
            for vid, length in sorted(design_space.vars.items())
        }
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=0,
            payload={
                "velocity": velocity,
                "obs_loss_ema": 0.0,
                "obs_count": 0,
                "last_total_loss": None,
                "space_digest": design_space.space_digest,
                "alphabet_digest": design_space.alphabet_digest,
                "precision_policy_digest": precision_policy.policy_digest,
                "param_dtype": precision_policy.param_dtype,
            },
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

        del rng_key
        dtype = _dtype_from_name(str(state.payload["param_dtype"]))
        base_lr = float(sched_opt_params.get("learning_rate", sched_opt_params.get("lr", self._lr)))
        step_scale = float(sched_opt_params.get("step_scale", 1.0))

        prev_ema = float(state.payload["obs_loss_ema"])
        prev_count = int(state.payload["obs_count"])
        last_loss = state.payload["last_total_loss"]
        if obs is not None and math.isfinite(float(obs.total_loss)):
            obs_val = float(obs.total_loss)
            new_ema = obs_val if prev_count == 0 else (0.7 * prev_ema + 0.3 * obs_val)
            new_count = prev_count + 1
            last_loss = obs_val
        else:
            new_ema = prev_ema
            new_count = prev_count

        eff_lr = (base_lr * step_scale) / (1.0 + self._obs_damp * abs(new_ema))
        eff_lr_arr = jnp.asarray(eff_lr, dtype=dtype)
        mom_arr = jnp.asarray(self._momentum, dtype=dtype)

        old_vel = state.payload["velocity"]
        new_vel: dict[str, Any] = {}
        new_vars: dict[str, Any] = {}
        for vid in sorted(design_vars.keys()):
            v_cur = jnp.asarray(design_vars[vid], dtype=dtype)
            g_cur = jnp.asarray(grads[vid], dtype=dtype)
            vel_next = mom_arr * jnp.asarray(old_vel[vid], dtype=dtype) + g_cur
            v_next = v_cur - eff_lr_arr * vel_next
            new_vel[vid] = vel_next
            new_vars[vid] = v_next

        new_state = OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=state.step + 1,
            payload={
                "velocity": new_vel,
                "obs_loss_ema": float(new_ema),
                "obs_count": int(new_count),
                "last_total_loss": last_loss,
                "space_digest": state.payload["space_digest"],
                "alphabet_digest": state.payload["alphabet_digest"],
                "precision_policy_digest": state.payload["precision_policy_digest"],
                "param_dtype": state.payload["param_dtype"],
            },
        )
        return (
            new_vars,
            new_state,
            {
                "effective_lr": float(eff_lr),
                "obs_loss_ema": float(new_ema),
                "obs_count": int(new_count),
            },
        )

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        import numpy as np

        vel_host = {
            vid: {
                "shape": list(np.asarray(arr).shape),
                "dtype": str(np.asarray(arr).dtype),
                "values": np.asarray(arr).tolist(),
            }
            for vid, arr in sorted(state.payload["velocity"].items())
        }
        payload = {
            "optimizer_id": state.optimizer_id,
            "optimizer_version": state.optimizer_version,
            "state_version": state.state_version,
            "step": int(state.step),
            "space_digest": str(state.payload["space_digest"]),
            "alphabet_digest": str(state.payload["alphabet_digest"]),
            "precision_policy_digest": str(state.payload["precision_policy_digest"]),
            "param_dtype": str(state.payload["param_dtype"]),
            "obs_loss_ema": float(state.payload["obs_loss_ema"]),
            "obs_count": int(state.payload["obs_count"]),
            "last_total_loss": state.payload["last_total_loss"],
            "velocity": vel_host,
        }
        json.dumps(payload, allow_nan=False)
        return payload

    def deserialize_state(
        self,
        host_payload: Mapping[str, Any],
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        import jax.numpy as jnp
        import numpy as np

        def _err(field: str, msg: str) -> HallucinationLabError:
            return HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="m4_fixture.optimizer.deserialize",
                    field=field,
                    impact="Serialized custom optimizer state is incompatible with active configuration.",
                    message=msg,
                )
            )

        if host_payload.get("optimizer_id") != self._metadata.optimizer_id:
            raise _err("optimizer_id", f"Expected {self._metadata.optimizer_id!r}, got {host_payload.get('optimizer_id')!r}.")
        if host_payload.get("optimizer_version") != self._metadata.optimizer_version:
            raise _err("optimizer_version", f"Expected {self._metadata.optimizer_version!r}, got {host_payload.get('optimizer_version')!r}.")
        if host_payload.get("state_version") != self._metadata.state_version:
            raise _err("state_version", f"Expected {self._metadata.state_version!r}, got {host_payload.get('state_version')!r}.")
        if host_payload.get("space_digest") != design_space.space_digest:
            raise _err("space_digest", "Serialized optimizer space_digest mismatch.")
        if host_payload.get("alphabet_digest") != design_space.alphabet_digest:
            raise _err("alphabet_digest", "Serialized optimizer alphabet_digest mismatch.")
        if host_payload.get("precision_policy_digest") != precision_policy.policy_digest:
            raise _err("precision_policy_digest", "Serialized optimizer precision_policy_digest mismatch.")

        dtype = _dtype_from_name(precision_policy.param_dtype)
        raw_vel = host_payload.get("velocity")
        if not isinstance(raw_vel, Mapping) or set(raw_vel.keys()) != set(design_space.vars.keys()):
            raise _err("velocity", "Serialized velocity keys do not match DesignSpace.")

        velocity: dict[str, Any] = {}
        for vid, length in sorted(design_space.vars.items()):
            entry = raw_vel[vid]
            arr = np.asarray(entry["values"], dtype=np.float64 if precision_policy.param_dtype == "float64" else np.float32)
            if arr.shape != (length, 20) or not np.all(np.isfinite(arr)):
                raise _err(f"velocity.{vid}", f"Invalid shape/values for velocity[{vid!r}]: {arr.shape}.")
            velocity[vid] = jnp.asarray(arr, dtype=dtype)

        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=int(host_payload["step"]),
            payload={
                "velocity": velocity,
                "obs_loss_ema": float(host_payload["obs_loss_ema"]),
                "obs_count": int(host_payload["obs_count"]),
                "last_total_loss": host_payload.get("last_total_loss"),
                "space_digest": design_space.space_digest,
                "alphabet_digest": design_space.alphabet_digest,
                "precision_policy_digest": precision_policy.policy_digest,
                "param_dtype": precision_policy.param_dtype,
            },
        )


def make_obs_momentum_optimizer(**params: Any) -> ContractObsMomentumOptimizer:
    return ContractObsMomentumOptimizer(params=params)


def make_altered_optimizer(**params: Any) -> ContractObsMomentumOptimizer:
    return ContractObsMomentumOptimizer(
        params=params,
        optimizer_id="m4_fixture.obs_momentum",
        optimizer_version="1.0.0",
        state_version=2,
        restore_compatibility="m4_fixture.obs_momentum:v2",
    )


# ---------------------------------------------------------------------------
# Non-locatable in-process-only live extension factories (M1 §6 negative path)
# ---------------------------------------------------------------------------


def make_inprocess_only_loss(**params: Any) -> Any:
    """Return a live in-process LossProtocol instance that cannot be located across processes."""
    base = ContractPureHardLoss(
        params=params,
        loss_id="m4_fixture.inprocess_loss",
        loss_version="1.0.0",
        direction="minimize",
        comparability_scope="m4_fixture.inprocess_v1",
    )

    class _LocalInProcessLoss:
        @property
        def metadata(self) -> LossMetadata:
            return base.metadata

        def compute(self, loss_input: LossInput) -> LossOutput:
            return base.compute(loss_input)

    return _LocalInProcessLoss()


def make_inprocess_only_optimizer(**params: Any) -> Any:
    """Return a live in-process OptimizerProtocol instance that cannot be located across processes."""
    base = ContractObsMomentumOptimizer(
        params=params,
        optimizer_id="m4_fixture.inprocess_opt",
        optimizer_version="1.0.0",
        state_version=1,
        restore_compatibility="m4_fixture.inprocess_opt:v1",
    )

    class _LocalInProcessOptimizer:
        @property
        def metadata(self) -> OptimizerMetadata:
            return base.metadata

        def init(
            self,
            design_vars: DesignVars,
            design_space: DesignSpace,
            precision_policy: PrecisionPolicy,
        ) -> OptimizerState:
            return base.init(design_vars, design_space, precision_policy)

        def step(
            self,
            design_vars: DesignVars,
            grads: DesignGrads,
            state: OptimizerState,
            sched_opt_params: Mapping[str, Any],
            rng_key: Any,
            obs: StepObs | None = None,
        ) -> tuple[DesignVars, OptimizerState, Mapping[str, Any]]:
            return base.step(design_vars, grads, state, sched_opt_params, rng_key, obs=obs)

        def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
            return base.serialize_state(state)

        def deserialize_state(
            self,
            host_payload: Mapping[str, Any],
            design_space: DesignSpace,
            precision_policy: PrecisionPolicy,
        ) -> OptimizerState:
            return base.deserialize_state(host_payload, design_space, precision_policy)

    return _LocalInProcessOptimizer()


# ---------------------------------------------------------------------------
# Custom Optimizer with nested numeric host arrays (0-D scalar + bfloat16)
# ---------------------------------------------------------------------------


class ContractNestedArrayStateOptimizer:
    """Custom OptimizerProtocol whose JAX-free host state contains nested 0-D scalar & bfloat16 arrays.

    Exercises reversible cross-process snapshot/resume of nested dicts/lists containing
    NumPy / ml_dtypes numeric leaves (shape=() float64 scalar, bfloat16 scale tensor,
    and float32 list entries), rejecting premature stringification, shape promotion to (1,),
    or bfloat16 double-bitcast corruption.
    """

    def __init__(self, *, params: Mapping[str, Any] | None = None) -> None:
        raw_params = {} if params is None else dict(params)
        self._lr = float(raw_params.get("lr", 0.30))
        self._momentum = float(raw_params.get("momentum", 0.45))
        self._metadata = OptimizerMetadata(
            optimizer_id="m4_fixture.nested_array_opt",
            optimizer_version="1.0.0",
            state_version=1,
            params=raw_params,
            restore_compatibility="m4_fixture.nested_array_opt:v1",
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

        dtype = _dtype_from_name(precision_policy.param_dtype)
        velocity = {
            vid: jnp.zeros((length, 20), dtype=dtype)
            for vid, length in sorted(design_space.vars.items())
        }
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=0,
            payload={
                "velocity": velocity,
                "ema_scalar": 1.25,
                "bf16_weights": [1.5, -2.25, 0.75, 3.5],
                "step_trace": [0.5],
                "space_digest": design_space.space_digest,
                "alphabet_digest": design_space.alphabet_digest,
                "precision_policy_digest": precision_policy.policy_digest,
                "param_dtype": precision_policy.param_dtype,
            },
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
        import ml_dtypes
        import numpy as np

        del rng_key
        dtype = _dtype_from_name(str(state.payload["param_dtype"]))
        base_lr = float(sched_opt_params.get("learning_rate", sched_opt_params.get("lr", self._lr)))
        step_scale = float(sched_opt_params.get("step_scale", 1.0))

        prev_ema = float(state.payload["ema_scalar"])
        obs_val = float(obs.total_loss) if (obs is not None and math.isfinite(float(obs.total_loss))) else prev_ema
        new_ema = 0.6 * prev_ema + 0.4 * obs_val

        # Update deterministic bf16 scale vector (quantized to exact bfloat16 values)
        prev_bf = np.asarray(state.payload["bf16_weights"], dtype=ml_dtypes.bfloat16)
        delta_bf = np.asarray([0.125, -0.25, 0.0625, -0.125], dtype=ml_dtypes.bfloat16)
        next_bf = (prev_bf + delta_bf).astype(ml_dtypes.bfloat16)
        bf_factor = float(np.mean(np.abs(next_bf.astype(np.float32))))

        eff_lr = (base_lr * step_scale) / (1.0 + 0.05 * abs(new_ema) + 0.02 * bf_factor)
        eff_lr_arr = jnp.asarray(eff_lr, dtype=dtype)
        mom_arr = jnp.asarray(self._momentum, dtype=dtype)

        old_vel = state.payload["velocity"]
        new_vel: dict[str, Any] = {}
        new_vars: dict[str, Any] = {}
        for vid in sorted(design_vars.keys()):
            v_cur = jnp.asarray(design_vars[vid], dtype=dtype)
            g_cur = jnp.asarray(grads[vid], dtype=dtype)
            vel_next = mom_arr * jnp.asarray(old_vel[vid], dtype=dtype) + g_cur
            new_vel[vid] = vel_next
            new_vars[vid] = v_cur - eff_lr_arr * vel_next

        step_trace = list(state.payload["step_trace"]) + [float(eff_lr)]
        new_state = OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=state.step + 1,
            payload={
                "velocity": new_vel,
                "ema_scalar": float(new_ema),
                "bf16_weights": next_bf.astype(np.float32).tolist(),
                "step_trace": step_trace,
                "space_digest": state.payload["space_digest"],
                "alphabet_digest": state.payload["alphabet_digest"],
                "precision_policy_digest": state.payload["precision_policy_digest"],
                "param_dtype": state.payload["param_dtype"],
            },
        )
        return new_vars, new_state, {"effective_lr": float(eff_lr), "ema_scalar": float(new_ema)}

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        """Return strictly JAX-free host payload with nested NumPy/ml_dtypes 0-D scalar & bfloat16 arrays."""
        import ml_dtypes
        import numpy as np

        vel_host = {
            vid: np.array(np.asarray(arr), copy=True)
            for vid, arr in sorted(state.payload["velocity"].items())
        }
        bf16_host = np.asarray(state.payload["bf16_weights"], dtype=ml_dtypes.bfloat16)
        scalar_0d = np.asarray(float(state.payload["ema_scalar"]), dtype=np.float64)
        assert scalar_0d.shape == ()
        return {
            "optimizer_id": state.optimizer_id,
            "optimizer_version": state.optimizer_version,
            "state_version": int(state.state_version),
            "step": int(state.step),
            "space_digest": str(state.payload["space_digest"]),
            "alphabet_digest": str(state.payload["alphabet_digest"]),
            "precision_policy_digest": str(state.payload["precision_policy_digest"]),
            "param_dtype": str(state.payload["param_dtype"]),
            "nested": {
                "scalar_0d_f64": scalar_0d,
                "bf16_scale_vec": bf16_host,
                "trace_arrays": [
                    np.asarray(val, dtype=np.float32) for val in state.payload["step_trace"]
                ],
                "velocity": vel_host,
            },
        }

    def deserialize_state(
        self,
        host_payload: Mapping[str, Any],
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        import jax.numpy as jnp
        import numpy as np

        def _err(field: str, msg: str) -> HallucinationLabError:
            return HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="m4_fixture.nested_array_opt.deserialize",
                    field=field,
                    impact="Nested numeric optimizer host state was corrupted or lost shape/dtype.",
                    message=msg,
                )
            )

        if host_payload.get("optimizer_id") != self._metadata.optimizer_id:
            raise _err("optimizer_id", "optimizer_id mismatch.")
        if host_payload.get("space_digest") != design_space.space_digest:
            raise _err("space_digest", "space_digest mismatch.")
        if host_payload.get("alphabet_digest") != design_space.alphabet_digest:
            raise _err("alphabet_digest", "alphabet_digest mismatch.")
        if host_payload.get("precision_policy_digest") != precision_policy.policy_digest:
            raise _err("precision_policy_digest", "precision_policy_digest mismatch.")

        nested = host_payload.get("nested")
        if not isinstance(nested, Mapping):
            raise _err("nested", f"Expected nested mapping, got {type(nested).__name__}.")

        scalar_0d = nested.get("scalar_0d_f64")
        if not isinstance(scalar_0d, np.ndarray):
            raise _err("nested.scalar_0d_f64", f"Expected np.ndarray (not stringified), got {type(scalar_0d).__name__}.")
        if scalar_0d.shape != ():
            raise _err("nested.scalar_0d_f64", f"0-D scalar shape corrupted: expected (), got {scalar_0d.shape}.")
        if str(scalar_0d.dtype) != "float64" or not np.isfinite(scalar_0d):
            raise _err("nested.scalar_0d_f64", f"Expected finite float64 scalar, got dtype={scalar_0d.dtype}.")

        bf16_vec = nested.get("bf16_scale_vec")
        if not isinstance(bf16_vec, np.ndarray):
            raise _err("nested.bf16_scale_vec", f"Expected np.ndarray, got {type(bf16_vec).__name__}.")
        if str(bf16_vec.dtype) != "bfloat16":
            raise _err("nested.bf16_scale_vec", f"Expected restored dtype 'bfloat16', got {str(bf16_vec.dtype)!r}.")
        if bf16_vec.shape != (4,):
            raise _err("nested.bf16_scale_vec", f"Expected shape (4,), got {bf16_vec.shape}.")
        bf16_f32 = bf16_vec.astype(np.float32)
        if not np.all(np.isfinite(bf16_f32)):
            raise _err("nested.bf16_scale_vec", "Restored bfloat16 vector contains non-finite values.")

        trace_list = nested.get("trace_arrays")
        if not isinstance(trace_list, list) or not trace_list:
            raise _err("nested.trace_arrays", "Missing trace_arrays list.")
        restored_trace: list[float] = []
        for idx, item in enumerate(trace_list):
            if not isinstance(item, np.ndarray) or item.shape != () or str(item.dtype) != "float32":
                raise _err(
                    f"nested.trace_arrays[{idx}]",
                    f"Expected 0-D float32 ndarray, got {type(item).__name__} shape={getattr(item, 'shape', None)} dtype={getattr(item, 'dtype', None)}.",
                )
            restored_trace.append(float(item))

        raw_vel = nested.get("velocity")
        if not isinstance(raw_vel, Mapping) or set(raw_vel.keys()) != set(design_space.vars.keys()):
            raise _err("nested.velocity", "Velocity keys mismatch DesignSpace.")
        dtype = _dtype_from_name(precision_policy.param_dtype)
        velocity: dict[str, Any] = {}
        for vid, length in sorted(design_space.vars.items()):
            arr = raw_vel[vid]
            if not isinstance(arr, np.ndarray) or arr.shape != (length, 20):
                raise _err(f"nested.velocity.{vid}", f"Expected ndarray shape {(length, 20)}, got {type(arr).__name__} {getattr(arr, 'shape', None)}.")
            velocity[vid] = jnp.asarray(arr, dtype=dtype)

        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=int(host_payload["step"]),
            payload={
                "velocity": velocity,
                "ema_scalar": float(scalar_0d),
                "bf16_weights": bf16_f32.tolist(),
                "step_trace": restored_trace,
                "space_digest": design_space.space_digest,
                "alphabet_digest": design_space.alphabet_digest,
                "precision_policy_digest": precision_policy.policy_digest,
                "param_dtype": precision_policy.param_dtype,
            },
        )


def make_nested_array_state_optimizer(**params: Any) -> ContractNestedArrayStateOptimizer:
    return ContractNestedArrayStateOptimizer(params=params)
