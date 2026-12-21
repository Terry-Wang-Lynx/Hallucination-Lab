"""SGD, Adam and the common checks at the optimizer boundary."""

from __future__ import annotations

import math
from copy import deepcopy
from types import MappingProxyType
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import Any, Literal, Mapping

import jax
import jax.numpy as jnp

from hallucination_lab.contracts import (
    DesignGrads,
    DesignSpace,
    DesignVars,
    ErrorCode,
    OptimizerMetadata,
    OptimizerProtocol,
    OptimizerState,
    PrecisionPolicy,
    StepObs,
    VarId,
    validate_canonical_json_mapping,
)
from hallucination_lab.contracts.base import make_error
from hallucination_lab.engine.pytree import dtype_from_name, validate_design_vars

_protocol_error = partial(make_error, ErrorCode.CONTRACT, "optimizer.protocol")

GradNormScope = Literal["per_var", "global"]


def checked_variables(
    values: DesignVars, space: DesignSpace, policy: PrecisionPolicy, name: str
) -> dict[VarId, jax.Array]:
    try:
        arrays = validate_design_vars(values, space, dtype_from_name(policy.param_dtype))
    except ValueError as exc:
        raise _protocol_error(name, str(exc)) from exc
    for key, arr in arrays.items():
        if not bool(jnp.all(jnp.isfinite(arr))):
            raise make_error(
                ErrorCode.EXECUTION,
                "optimizer.step",
                f"{name}.{key}",
                f"{name}[{key!r}] contains NaN or Inf.",
            )
    return arrays


@jax.jit
def _normalize_group(grads: tuple[jax.Array, ...], eps: float) -> tuple[jax.Array, ...]:
    """Rescale both numerator and denominator before squaring finite gradients."""
    dtype = grads[0].dtype
    epsilon = jnp.asarray(eps, dtype=dtype)
    peaks = jnp.stack([jnp.max(jnp.abs(g)) for g in grads])
    peak = jnp.max(peaks)
    # A zero group stays zero even if epsilon rounds to zero in this dtype.
    epsilon = jnp.where(peak == 0, jnp.ones_like(epsilon), epsilon)
    scale = jnp.maximum(peak, epsilon)
    scaled = tuple(g / scale for g in grads)
    active = sum(jnp.sum(jnp.any(g != 0, axis=-1)) for g in grads)
    norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in scaled))
    factor = jnp.sqrt(active.astype(dtype)) / (norm + epsilon / scale)
    return tuple((g * factor).astype(orig.dtype) for g, orig in zip(scaled, grads, strict=True))


def normalize_sequence_gradient(
    grads: Mapping[VarId, jax.Array],
    *,
    eps: float = 1e-7,
    scope: GradNormScope = "per_var",
) -> dict[VarId, jax.Array]:
    """Normalize sequence gradients matching ColabDesign/SwitchCraft/BindCraft2.

    Formula:
        ``g_norm = g * sqrt(eff_L) / (||g||_2 + eps)``
    where ``eff_L = sum_i I[sum_c g_{i,c}^2 > 0]`` counts active residues with
    non-zero gradient norm. Preserves each leaf's exact floating-point dtype.
    """
    if scope not in ("per_var", "global"):
        raise ValueError(f"Unsupported norm_seq_grad scope: {scope!r}.")
    if not grads:
        return {}

    if scope == "per_var":
        return {key: _normalize_group((g,), eps)[0] for key, g in grads.items()}
    normalized = _normalize_group(tuple(grads.values()), eps)
    return dict(zip(grads, normalized, strict=True))


def _resolve_effective_lr(
    base_lr: float,
    sched_opt_params: Mapping[str, Any],
    *,
    phase: str,
) -> float:
    raw_lr = sched_opt_params.get("learning_rate", base_lr)
    raw_scale = sched_opt_params.get("lr_scale", 1.0)
    for name, val in (("learning_rate", raw_lr), ("lr_scale", raw_scale)):
        if (
            not isinstance(val, (int, float))
            or isinstance(val, bool)
            or not math.isfinite(float(val))
            or float(val) < 0.0
        ):
            raise make_error(
                ErrorCode.CONFIG,
                phase,
                f"sched_opt_params.{name}",
                f"{name} must be a finite number >= 0, got {val!r}.",
                impact="Invalid optimizer step-size parameter.",
            )
    return float(raw_lr) * float(raw_scale)


@dataclass(frozen=True, kw_only=True)
class _Optimizer:
    learning_rate: float = 0.1
    weight_decay: float = 0.0
    norm_seq_grad: bool = False
    grad_norm_eps: float = 1e-7
    norm_seq_grad_scope: GradNormScope = "per_var"

    def __post_init__(self):
        for name in ("norm_seq_grad", "nesterov", "decoupled_weight_decay"):
            if not isinstance(getattr(self, name, False), bool):
                raise ValueError(f"{name} must be a boolean.")
        for name in ("learning_rate", "momentum", "b1", "b2", "eps", "weight_decay", "grad_norm_eps"):
            if not hasattr(self, name):
                continue
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number.")
            if name in ("momentum", "b1", "b2") and value >= 1:
                raise ValueError(f"{name} must be in [0, 1).")
            if name in ("eps", "grad_norm_eps") and value == 0:
                raise ValueError(f"{name} must be positive.")
            object.__setattr__(self, name, float(value))
        if self.norm_seq_grad_scope not in ("per_var", "global"):
            raise ValueError("norm_seq_grad_scope must be 'per_var' or 'global'.")

    @property
    def metadata(self) -> OptimizerMetadata:
        return OptimizerMetadata(
            optimizer_id=self.optimizer_id,
            optimizer_version="1.0.0",
            state_version=1,
            params=asdict(self),
            restore_compatibility="exact_id_version_state_space_alphabet_precision",
        )

    def _initial_state(self, **buffers) -> OptimizerState:
        meta = self.metadata
        return OptimizerState(
            optimizer_id=meta.optimizer_id,
            optimizer_version=meta.optimizer_version,
            state_version=meta.state_version,
            step=0,
            payload=buffers,
        )

    def _gradients(self, grads: DesignGrads) -> DesignGrads:
        raw = {vid: jnp.asarray(grads[vid]) for vid in sorted(grads)}
        if self.norm_seq_grad:
            return normalize_sequence_gradient(raw, eps=self.grad_norm_eps, scope=self.norm_seq_grad_scope)
        return raw


@dataclass(frozen=True, kw_only=True)
class SGDOptimizer(_Optimizer):
    optimizer_id = "hallucination_lab.sgd"
    momentum: float = 0.0
    nesterov: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.nesterov and self.momentum == 0:
            raise ValueError("nesterov=True requires momentum > 0.")

    def init(
        self, design_vars: DesignVars, design_space: DesignSpace, precision_policy: PrecisionPolicy
    ) -> OptimizerState:
        velocity = {vid: jnp.zeros_like(x) for vid, x in design_vars.items()} if self.momentum else None
        return self._initial_state(velocity=velocity)

    def step(
        self,
        design_vars: DesignVars,
        grads: DesignGrads,
        state: OptimizerState,
        sched_opt_params: Mapping[str, Any],
        rng_key: Any,
        obs: StepObs | None = None,
    ) -> tuple[DesignVars, OptimizerState, Mapping[str, Any]]:
        del rng_key, obs

        eff_lr = _resolve_effective_lr(self.learning_rate, sched_opt_params, phase="optimizer.step")
        eff_grads = self._gradients(grads)
        old_vel = state.payload.get("velocity")
        new_vel: dict[VarId, jax.Array] | None = {} if self.momentum > 0.0 else None
        new_vars: dict[VarId, jax.Array] = {}

        for vid in sorted(design_vars.keys()):
            x = jnp.asarray(design_vars[vid])
            dtype = x.dtype
            g = eff_grads[vid].astype(dtype)
            if self.weight_decay > 0.0:
                g = g + jnp.asarray(self.weight_decay, dtype=dtype) * x
            if self.momentum > 0.0:
                mu = jnp.asarray(self.momentum, dtype=dtype)
                prev_v = jnp.zeros_like(x) if old_vel is None else jnp.asarray(old_vel[vid], dtype=dtype)
                v = mu * prev_v + g
                assert new_vel is not None
                new_vel[vid] = v
                direction = (g + mu * v) if self.nesterov else v
            else:
                direction = g
            lr_arr = jnp.asarray(eff_lr, dtype=dtype)
            new_vars[vid] = x - lr_arr * direction

        new_state = replace(state, step=state.step + 1, payload=dict(state.payload, velocity=new_vel))
        return new_vars, new_state, {"effective_lr": eff_lr, "step": new_state.step}


@dataclass(frozen=True, kw_only=True)
class AdamOptimizer(_Optimizer):
    optimizer_id = "hallucination_lab.adam"
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8
    decoupled_weight_decay: bool = False

    def init(
        self, design_vars: DesignVars, design_space: DesignSpace, precision_policy: PrecisionPolicy
    ) -> OptimizerState:
        m = {vid: jnp.zeros_like(x) for vid, x in design_vars.items()}
        v = {vid: jnp.zeros_like(x) for vid, x in design_vars.items()}
        return self._initial_state(m=m, v=v)

    def step(
        self,
        design_vars: DesignVars,
        grads: DesignGrads,
        state: OptimizerState,
        sched_opt_params: Mapping[str, Any],
        rng_key: Any,
        obs: StepObs | None = None,
    ) -> tuple[DesignVars, OptimizerState, Mapping[str, Any]]:
        del rng_key, obs

        eff_lr = _resolve_effective_lr(self.learning_rate, sched_opt_params, phase="optimizer.step")
        eff_grads = self._gradients(grads)
        next_step = state.step + 1
        old_m = state.payload["m"]
        old_v = state.payload["v"]
        new_m: dict[VarId, jax.Array] = {}
        new_v: dict[VarId, jax.Array] = {}
        new_vars: dict[VarId, jax.Array] = {}

        for vid in sorted(design_vars.keys()):
            x = jnp.asarray(design_vars[vid])
            dtype = x.dtype
            g = eff_grads[vid].astype(dtype)
            if self.weight_decay > 0.0 and not self.decoupled_weight_decay:
                g = g + jnp.asarray(self.weight_decay, dtype=dtype) * x

            b1 = jnp.asarray(self.b1, dtype=dtype)
            b2 = jnp.asarray(self.b2, dtype=dtype)
            one = jnp.asarray(1.0, dtype=dtype)
            eps = jnp.asarray(self.eps, dtype=dtype)
            lr_arr = jnp.asarray(eff_lr, dtype=dtype)

            m_t = b1 * jnp.asarray(old_m[vid], dtype=dtype) + (one - b1) * g
            v_t = b2 * jnp.asarray(old_v[vid], dtype=dtype) + (one - b2) * jnp.square(g)
            bc1 = one - jnp.power(b1, next_step)
            bc2 = one - jnp.power(b2, next_step)
            m_hat = m_t / bc1
            v_hat = v_t / bc2
            # An infinite denominator can hide overflow by producing a
            # finite zero update and permanently corrupting the moment.
            if not bool(jnp.all(jnp.isfinite(v_hat))):
                raise make_error(
                    ErrorCode.EXECUTION,
                    "optimizer.step",
                    f"optimizer.v.{vid}",
                    f"Non-finite Adam second moment for {vid!r} at step {next_step}.",
                    impact="Adam's second moment is invalid in the selected precision.",
                )
            # If epsilon is smaller than a lost RMS term, a zero moment can amplify the step.
            if self.eps < math.sqrt(jnp.finfo(dtype).tiny / (1 - self.b2)):
                if bool(jnp.any((v_t == 0) & ((g != 0) | (old_v[vid] != 0)))):
                    raise make_error(
                        ErrorCode.EXECUTION, "optimizer.step", f"optimizer.v.{vid}",
                        f"Adam second moment underflow for {vid!r}. Increase eps or use higher precision.",
                    )
            update = lr_arr * m_hat / (jnp.sqrt(v_hat) + eps)

            if self.weight_decay > 0.0 and self.decoupled_weight_decay:
                wd = jnp.asarray(self.weight_decay, dtype=dtype)
                x_new = x - lr_arr * wd * x - update
            else:
                x_new = x - update

            new_m[vid] = m_t
            new_v[vid] = v_t
            new_vars[vid] = x_new

        new_state = replace(state, step=next_step, payload=dict(state.payload, m=new_m, v=new_v))
        return new_vars, new_state, {"effective_lr": eff_lr, "step": next_step}


def validate_optimizer_protocol(optimizer: Any) -> OptimizerMetadata:
    meta = getattr(optimizer, "metadata", None)
    if not isinstance(meta, OptimizerMetadata) or not all(
        callable(getattr(optimizer, name, None)) for name in ("init", "step")
    ):
        raise _protocol_error("optimizer", "Expected an optimizer with metadata, init and step.")
    for name in ("optimizer_id", "optimizer_version", "restore_compatibility"):
        value = getattr(meta, name)
        if type(value) is not str or not value.strip():
            raise _protocol_error(name, f"{name} must be a nonblank string.")
    if type(meta.state_version) is not int or meta.state_version < 1:
        raise _protocol_error("state_version", "Expected a positive integer.")
    dump = getattr(optimizer, "serialize_state", None)
    load = getattr(optimizer, "deserialize_state", None)
    if (dump is not None or load is not None) and not (callable(dump) and callable(load)):
        raise _protocol_error("optimizer", "Implement both serialize_state and deserialize_state or omit both.")
    validate_canonical_json_mapping(meta.params, field="metadata.params")
    return meta


def check_optimizer_state(state: OptimizerState, meta: OptimizerMetadata, step: int):
    if not isinstance(state, OptimizerState) or type(state.step) is not int or state.step != step:
        raise _protocol_error("state.step", f"Expected optimizer state at step {step}.")
    for key in ("optimizer_id", "optimizer_version", "state_version"):
        if getattr(state, key) != getattr(meta, key):
            raise _protocol_error(key, f"Optimizer state does not match {key}.")


def checked_optimizer_step(
    optimizer: OptimizerProtocol,
    design_vars: DesignVars,
    grads: DesignGrads,
    state: OptimizerState,
    sched_opt_params: Mapping[str, Any],
    rng_key: Any,
    *,
    design_space: DesignSpace,
    precision_policy: PrecisionPolicy,
    obs: StepObs | None = None,
) -> tuple[dict[VarId, jax.Array], OptimizerState, dict[str, Any]]:
    """Check extension results before they can enter the next iteration."""
    meta = optimizer.metadata
    check_optimizer_state(state, meta, state.step)
    # A failed extension must not mutate the last committed checkpoint.
    if type(optimizer) not in (SGDOptimizer, AdamOptimizer):
        payload = state.payload
        if isinstance(payload, MappingProxyType):
            payload = MappingProxyType(deepcopy(dict(payload)))
        else:
            payload = deepcopy(payload)
        state = replace(state, payload=payload)
    new_vars, new_state, info = optimizer.step(
        dict(design_vars), dict(grads), state, sched_opt_params, rng_key, obs=obs
    )
    check_optimizer_state(new_state, meta, state.step + 1)
    return checked_variables(new_vars, design_space, precision_policy, "new_vars"), new_state, dict(info)
