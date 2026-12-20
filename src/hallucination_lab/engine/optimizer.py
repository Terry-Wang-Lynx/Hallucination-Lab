"""Update design variables with SGD, Adam or a caller-supplied optimizer.

checked_optimizer_step validates variable keys, shapes, dtype, finiteness
and the next step number. Only editable positions appear in the variables.
The built-in optimizers serialize their state without JAX objects and
check the saved optimizer, alphabet, design space and precision on restore.
"""

from __future__ import annotations

from enum import Enum
import json
import math
from typing import Any, Literal, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.contracts import (
    DesignGrads,
    DesignSpace,
    DesignVars,
    Diagnostic,
    ErrorCode,
    HallucinationLabError,
    OptimizerMetadata,
    OptimizerProtocol,
    OptimizerState,
    PrecisionPolicy,
    StepObs,
    VarId,
    validate_canonical_json_mapping,
)

GradNormScope = Literal["per_var", "global"]


def resolve_jax_float_dtype(dtype_name: str, *, phase: str = "optimizer") -> jnp.dtype:
    """Resolve explicit float dtype string and forbid silent x64 -> f32 truncation."""
    mapping = {
        "float32": jnp.float32,
        "float64": jnp.float64,
        "bfloat16": jnp.bfloat16,
    }
    if dtype_name not in mapping:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONFIG,
                phase=phase,
                field="param_dtype",
                impact="Unsupported floating-point dtype in PrecisionPolicy.",
                message=f"Unsupported float dtype {dtype_name!r}.",
            )
        )
    target = mapping[dtype_name]
    probe = jnp.asarray(0.0, dtype=target)
    if str(probe.dtype) != dtype_name:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONFIG,
                phase=phase,
                field="param_dtype",
                impact="Silent precision downgrade detected (e.g. float64 requested without jax_enable_x64).",
                message=(
                    f"Requested dtype {dtype_name!r} resolved to {str(probe.dtype)!r}. "
                    "Enable jax_enable_x64=True before using float64."
                ),
            )
        )
    return probe.dtype


def _validate_var_mapping(
    mapping: Mapping[VarId, Any],
    *,
    design_space: DesignSpace,
    expected_dtype: jnp.dtype,
    field_prefix: str,
    phase: str,
    check_finite: bool = True,
) -> dict[VarId, jax.Array]:
    expected_keys = set(design_space.vars.keys())
    actual_keys = set(mapping.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase=phase,
                field=field_prefix,
                impact="DesignVars/DesignGrads keys must exactly match DesignSpace.vars.",
                message=f"{field_prefix} key mismatch: missing={missing}, extra={extra}.",
            )
        )

    out: dict[VarId, jax.Array] = {}
    for var_id in sorted(expected_keys):
        expected_len = design_space.vars[var_id]
        arr = jnp.asarray(mapping[var_id])
        if arr.shape != (expected_len, 20):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field=f"{field_prefix}.{var_id}",
                    impact="Variable array shape disagrees with DesignSpace.",
                    message=(
                        f"{field_prefix}[{var_id!r}] has shape {arr.shape}, "
                        f"expected {(expected_len, 20)}."
                    ),
                )
            )
        if arr.dtype != expected_dtype:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase=phase,
                    field=f"{field_prefix}.{var_id}",
                    impact="Silent dtype drift violates explicit PrecisionPolicy.",
                    message=(
                        f"{field_prefix}[{var_id!r}] has dtype {arr.dtype}, "
                        f"expected {expected_dtype}."
                    ),
                )
            )
        if check_finite and not bool(jnp.all(jnp.isfinite(arr))):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase=phase,
                    field=f"{field_prefix}.{var_id}",
                    impact="Non-finite numerical values detected.",
                    message=f"{field_prefix}[{var_id!r}] contains NaN or Inf.",
                )
            )
        out[var_id] = arr
    return out


@jax.jit
def _normalize_group(grads: tuple[jax.Array, ...], eps: float) -> tuple[jax.Array, ...]:
    """Rescale both numerator and denominator before squaring finite gradients."""
    dtype = grads[0].dtype
    epsilon = jnp.asarray(eps, dtype=dtype)
    peaks = jnp.stack([jnp.max(jnp.abs(g)) for g in grads])
    scale = jnp.maximum(jnp.max(peaks), epsilon)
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
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONFIG,
                    phase=phase,
                    field=f"sched_opt_params.{name}",
                    impact="Invalid optimizer step-size parameter.",
                    message=f"{name} must be a finite number >= 0, got {val!r}.",
                )
            )
    return float(raw_lr) * float(raw_scale)


def _serialize_array_map(arrays: Mapping[VarId, Any] | None) -> dict[VarId, Any] | None:
    if arrays is None:
        return None
    serialized: dict[VarId, Any] = {}
    for var_id in sorted(arrays.keys()):
        arr = np.asarray(arrays[var_id])
        if not np.all(np.isfinite(arr)):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.EXECUTION,
                    phase="optimizer.serialize",
                    field=f"state.{var_id}",
                    impact="Cannot serialize non-finite optimizer state.",
                    message=f"Optimizer state array for {var_id!r} contains NaN/Inf.",
                )
            )
        serialized[var_id] = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "values": arr.tolist(),
        }
    return serialized


def _deserialize_array_map(
    raw_map: Mapping[str, Any] | None,
    *,
    design_space: DesignSpace,
    expected_dtype: jnp.dtype,
    field_name: str,
) -> dict[VarId, jax.Array] | None:
    if raw_map is None:
        return None
    if not isinstance(raw_map, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="optimizer.deserialize",
                field=field_name,
                impact="Corrupt optimizer state payload.",
                message=f"{field_name} must be a mapping or null.",
            )
        )
    expected_keys = set(design_space.vars.keys())
    if set(raw_map.keys()) != expected_keys:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="optimizer.deserialize",
                field=field_name,
                impact="Serialized optimizer state variables disagree with DesignSpace.",
                message=f"{field_name} keys {sorted(raw_map.keys())} != {sorted(expected_keys)}.",
            )
        )
    out: dict[VarId, jax.Array] = {}
    for var_id in sorted(expected_keys):
        entry = raw_map[var_id]
        expected_shape = [design_space.vars[var_id], 20]
        if not isinstance(entry, Mapping) or entry.get("shape") != expected_shape:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="optimizer.deserialize",
                    field=f"{field_name}.{var_id}",
                    impact="Serialized optimizer tensor shape disagrees with DesignSpace.",
                    message=(
                        f"{field_name}[{var_id!r}] shape mismatch: "
                        f"got {entry.get('shape') if isinstance(entry, Mapping) else entry!r}, "
                        f"expected {expected_shape}."
                    ),
                )
            )
        if entry.get("dtype") != str(expected_dtype):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="optimizer.deserialize",
                    field=f"{field_name}.{var_id}.dtype",
                    impact="Serialized optimizer tensor dtype disagrees with PrecisionPolicy.",
                    message=(
                        f"{field_name}[{var_id!r}] dtype mismatch: "
                        f"got {entry.get('dtype')!r}, expected {str(expected_dtype)!r}."
                    ),
                )
            )
        np_arr = np.asarray(entry["values"], dtype=np.dtype(str(expected_dtype)))
        if list(np_arr.shape) != expected_shape or not np.all(np.isfinite(np_arr)):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="optimizer.deserialize",
                    field=f"{field_name}.{var_id}",
                    impact="Serialized optimizer tensor has invalid shape or non-finite values.",
                    message=f"{field_name}[{var_id!r}] failed shape/finiteness validation.",
                )
            )
        out[var_id] = jnp.asarray(np_arr, dtype=expected_dtype)
    return out


def _validate_serialized_header(
    host_payload: Mapping[str, Any],
    *,
    metadata: OptimizerMetadata,
    design_space: DesignSpace,
    precision_policy: PrecisionPolicy,
) -> int:
    if not isinstance(host_payload, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="optimizer.deserialize",
                field="host_payload",
                impact="Serialized optimizer payload must be a mapping.",
                message=f"Expected mapping, got {type(host_payload).__name__}.",
            )
        )
    checks = (
        ("optimizer_id", metadata.optimizer_id),
        ("optimizer_version", metadata.optimizer_version),
        ("state_version", metadata.state_version),
        ("space_digest", design_space.space_digest),
        ("alphabet_digest", design_space.alphabet_digest),
        ("precision_policy_digest", precision_policy.policy_digest),
        ("param_dtype", precision_policy.param_dtype),
    )
    for key, expected in checks:
        actual = host_payload.get(key)
        if (
            key == "state_version"
            and (isinstance(actual, bool) or not isinstance(actual, int))
        ) or actual != expected:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="optimizer.deserialize",
                    field=key,
                    impact="Optimizer state is incompatible with current optimizer, space, alphabet, or precision.",
                    message=f"Incompatible {key}: payload has {actual!r}, expected {expected!r}.",
                )
            )
    step = host_payload.get("step")
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="optimizer.deserialize",
                field="step",
                impact="Invalid optimizer step counter in snapshot.",
                message=f"step must be int >= 0, got {step!r}.",
            )
        )
    return step


class SGDOptimizer(OptimizerProtocol):
    """Minimal reference SGD optimizer with optional momentum, Nesterov, L2 decay, and grad norm."""

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        momentum: float = 0.0,
        nesterov: bool = False,
        weight_decay: float = 0.0,
        norm_seq_grad: bool = False,
        grad_norm_eps: float = 1e-7,
        norm_seq_grad_scope: GradNormScope = "per_var",
    ) -> None:
        if not isinstance(nesterov, bool):
            raise ValueError("nesterov must be a boolean.")
        if not isinstance(norm_seq_grad, bool):
            raise ValueError("norm_seq_grad must be a boolean.")
        if not math.isfinite(learning_rate) or learning_rate < 0.0:
            raise ValueError(f"learning_rate must be finite >= 0, got {learning_rate!r}.")
        if not math.isfinite(momentum) or not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must be in [0, 1), got {momentum!r}.")
        if nesterov and momentum == 0.0:
            raise ValueError("nesterov=True requires momentum > 0.")
        if not math.isfinite(weight_decay) or weight_decay < 0.0:
            raise ValueError(f"weight_decay must be finite >= 0, got {weight_decay!r}.")
        if not math.isfinite(grad_norm_eps) or grad_norm_eps <= 0.0:
            raise ValueError(f"grad_norm_eps must be finite > 0, got {grad_norm_eps!r}.")
        if norm_seq_grad_scope not in ("per_var", "global"):
            raise ValueError(f"norm_seq_grad_scope must be 'per_var' or 'global', got {norm_seq_grad_scope!r}.")

        self._learning_rate = float(learning_rate)
        self._momentum = float(momentum)
        self._nesterov = nesterov
        self._weight_decay = float(weight_decay)
        self._norm_seq_grad = norm_seq_grad
        self._grad_norm_eps = float(grad_norm_eps)
        self._norm_seq_grad_scope: GradNormScope = norm_seq_grad_scope
        self._metadata = OptimizerMetadata(
            optimizer_id="hallucination_lab.sgd",
            optimizer_version="1.0.0",
            state_version=1,
            params={
                "learning_rate": self._learning_rate,
                "momentum": self._momentum,
                "nesterov": self._nesterov,
                "weight_decay": self._weight_decay,
                "norm_seq_grad": self._norm_seq_grad,
                "grad_norm_eps": self._grad_norm_eps,
                "norm_seq_grad_scope": self._norm_seq_grad_scope,
            },
            restore_compatibility="exact_id_version_state_space_alphabet_precision",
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
        dtype = resolve_jax_float_dtype(precision_policy.param_dtype, phase="optimizer.init")
        validated_vars = _validate_var_mapping(
            design_vars,
            design_space=design_space,
            expected_dtype=dtype,
            field_prefix="design_vars",
            phase="optimizer.init",
        )
        velocity = (
            {vid: jnp.zeros_like(arr) for vid, arr in validated_vars.items()}
            if self._momentum > 0.0
            else None
        )
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=0,
            payload={
                "velocity": velocity,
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
        del rng_key, obs
        if state.optimizer_id != self._metadata.optimizer_id or state.state_version != self._metadata.state_version:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="optimizer.step",
                    field="state",
                    impact="OptimizerState does not match active SGDOptimizer.",
                    message=f"State belongs to {state.optimizer_id!r} v{state.state_version}.",
                )
            )
        eff_lr = _resolve_effective_lr(self._learning_rate, sched_opt_params, phase="optimizer.step")
        raw_grads = {vid: jnp.asarray(grads[vid]) for vid in sorted(design_vars.keys())}
        eff_grads = (
            normalize_sequence_gradient(
                raw_grads,
                eps=self._grad_norm_eps,
                scope=self._norm_seq_grad_scope,
            )
            if self._norm_seq_grad
            else raw_grads
        )

        old_vel = state.payload.get("velocity")
        new_vel: dict[VarId, jax.Array] | None = {} if self._momentum > 0.0 else None
        new_vars: dict[VarId, jax.Array] = {}

        for vid in sorted(design_vars.keys()):
            x = jnp.asarray(design_vars[vid])
            dtype = x.dtype
            g = eff_grads[vid].astype(dtype)
            if self._weight_decay > 0.0:
                g = g + jnp.asarray(self._weight_decay, dtype=dtype) * x
            if self._momentum > 0.0:
                mu = jnp.asarray(self._momentum, dtype=dtype)
                prev_v = jnp.zeros_like(x) if old_vel is None else jnp.asarray(old_vel[vid], dtype=dtype)
                v = mu * prev_v + g
                assert new_vel is not None
                new_vel[vid] = v
                direction = (g + mu * v) if self._nesterov else v
            else:
                direction = g
            lr_arr = jnp.asarray(eff_lr, dtype=dtype)
            new_vars[vid] = x - lr_arr * direction

        new_payload = dict(state.payload)
        new_payload["velocity"] = new_vel
        new_state = OptimizerState(
            optimizer_id=state.optimizer_id,
            optimizer_version=state.optimizer_version,
            state_version=state.state_version,
            step=state.step + 1,
            payload=new_payload,
        )
        return new_vars, new_state, {"effective_lr": eff_lr, "step": new_state.step}

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        payload = {
            "optimizer_id": state.optimizer_id,
            "optimizer_version": state.optimizer_version,
            "state_version": state.state_version,
            "step": state.step,
            "space_digest": state.payload["space_digest"],
            "alphabet_digest": state.payload["alphabet_digest"],
            "precision_policy_digest": state.payload["precision_policy_digest"],
            "param_dtype": state.payload["param_dtype"],
            "velocity": _serialize_array_map(state.payload.get("velocity")),
        }
        json.dumps(payload, allow_nan=False)
        return payload

    def deserialize_state(
        self,
        host_payload: Mapping[str, Any],
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        step = _validate_serialized_header(
            host_payload,
            metadata=self._metadata,
            design_space=design_space,
            precision_policy=precision_policy,
        )
        dtype = resolve_jax_float_dtype(precision_policy.param_dtype, phase="optimizer.deserialize")
        velocity = _deserialize_array_map(
            host_payload.get("velocity"),
            design_space=design_space,
            expected_dtype=dtype,
            field_name="velocity",
        )
        if self._momentum > 0.0 and velocity is None:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="optimizer.deserialize",
                    field="velocity",
                    impact="Momentum SGD requires non-null velocity buffers in serialized state.",
                    message="velocity buffer missing for SGDOptimizer with momentum > 0.",
                )
            )
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=step,
            payload={
                "velocity": velocity,
                "space_digest": design_space.space_digest,
                "alphabet_digest": design_space.alphabet_digest,
                "precision_policy_digest": precision_policy.policy_digest,
                "param_dtype": precision_policy.param_dtype,
            },
        )


class AdamOptimizer(OptimizerProtocol):
    """Minimal reference Adam optimizer (Kingma & Ba 2014) with optional decoupled decay & grad norm."""

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        b1: float = 0.9,
        b2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        decoupled_weight_decay: bool = False,
        norm_seq_grad: bool = False,
        grad_norm_eps: float = 1e-7,
        norm_seq_grad_scope: GradNormScope = "per_var",
    ) -> None:
        if not isinstance(decoupled_weight_decay, bool):
            raise ValueError("decoupled_weight_decay must be a boolean.")
        if not isinstance(norm_seq_grad, bool):
            raise ValueError("norm_seq_grad must be a boolean.")
        if not math.isfinite(learning_rate) or learning_rate < 0.0:
            raise ValueError(f"learning_rate must be finite >= 0, got {learning_rate!r}.")
        if not math.isfinite(b1) or not (0.0 <= b1 < 1.0):
            raise ValueError(f"b1 must be in [0, 1), got {b1!r}.")
        if not math.isfinite(b2) or not (0.0 <= b2 < 1.0):
            raise ValueError(f"b2 must be in [0, 1), got {b2!r}.")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"eps must be finite > 0, got {eps!r}.")
        if not math.isfinite(weight_decay) or weight_decay < 0.0:
            raise ValueError(f"weight_decay must be finite >= 0, got {weight_decay!r}.")
        if not math.isfinite(grad_norm_eps) or grad_norm_eps <= 0.0:
            raise ValueError(f"grad_norm_eps must be finite > 0, got {grad_norm_eps!r}.")
        if norm_seq_grad_scope not in ("per_var", "global"):
            raise ValueError(f"norm_seq_grad_scope must be 'per_var' or 'global', got {norm_seq_grad_scope!r}.")

        self._learning_rate = float(learning_rate)
        self._b1 = float(b1)
        self._b2 = float(b2)
        self._eps = float(eps)
        self._weight_decay = float(weight_decay)
        self._decoupled_weight_decay = decoupled_weight_decay
        self._norm_seq_grad = norm_seq_grad
        self._grad_norm_eps = float(grad_norm_eps)
        self._norm_seq_grad_scope: GradNormScope = norm_seq_grad_scope
        self._metadata = OptimizerMetadata(
            optimizer_id="hallucination_lab.adam",
            optimizer_version="1.0.0",
            state_version=1,
            params={
                "learning_rate": self._learning_rate,
                "b1": self._b1,
                "b2": self._b2,
                "eps": self._eps,
                "weight_decay": self._weight_decay,
                "decoupled_weight_decay": self._decoupled_weight_decay,
                "norm_seq_grad": self._norm_seq_grad,
                "grad_norm_eps": self._grad_norm_eps,
                "norm_seq_grad_scope": self._norm_seq_grad_scope,
            },
            restore_compatibility="exact_id_version_state_space_alphabet_precision",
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
        dtype = resolve_jax_float_dtype(precision_policy.param_dtype, phase="optimizer.init")
        validated_vars = _validate_var_mapping(
            design_vars,
            design_space=design_space,
            expected_dtype=dtype,
            field_prefix="design_vars",
            phase="optimizer.init",
        )
        m = {vid: jnp.zeros_like(arr) for vid, arr in validated_vars.items()}
        v = {vid: jnp.zeros_like(arr) for vid, arr in validated_vars.items()}
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=0,
            payload={
                "m": m,
                "v": v,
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
        del rng_key, obs
        if state.optimizer_id != self._metadata.optimizer_id or state.state_version != self._metadata.state_version:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="optimizer.step",
                    field="state",
                    impact="OptimizerState does not match active AdamOptimizer.",
                    message=f"State belongs to {state.optimizer_id!r} v{state.state_version}.",
                )
            )
        eff_lr = _resolve_effective_lr(self._learning_rate, sched_opt_params, phase="optimizer.step")
        raw_grads = {vid: jnp.asarray(grads[vid]) for vid in sorted(design_vars.keys())}
        eff_grads = (
            normalize_sequence_gradient(
                raw_grads,
                eps=self._grad_norm_eps,
                scope=self._norm_seq_grad_scope,
            )
            if self._norm_seq_grad
            else raw_grads
        )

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
            if self._weight_decay > 0.0 and not self._decoupled_weight_decay:
                g = g + jnp.asarray(self._weight_decay, dtype=dtype) * x

            b1 = jnp.asarray(self._b1, dtype=dtype)
            b2 = jnp.asarray(self._b2, dtype=dtype)
            one = jnp.asarray(1.0, dtype=dtype)
            eps = jnp.asarray(self._eps, dtype=dtype)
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
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.EXECUTION,
                        phase="optimizer.step",
                        field=f"optimizer.v.{vid}",
                        impact="Adam's second moment is invalid in the selected precision.",
                        message=f"Non-finite Adam second moment for {vid!r} at step {next_step}.",
                    )
                )
            update = lr_arr * m_hat / (jnp.sqrt(v_hat) + eps)

            if self._weight_decay > 0.0 and self._decoupled_weight_decay:
                wd = jnp.asarray(self._weight_decay, dtype=dtype)
                x_new = x - lr_arr * wd * x - update
            else:
                x_new = x - update

            new_m[vid] = m_t
            new_v[vid] = v_t
            new_vars[vid] = x_new

        new_payload = dict(state.payload)
        new_payload["m"] = new_m
        new_payload["v"] = new_v
        new_state = OptimizerState(
            optimizer_id=state.optimizer_id,
            optimizer_version=state.optimizer_version,
            state_version=state.state_version,
            step=next_step,
            payload=new_payload,
        )
        return new_vars, new_state, {"effective_lr": eff_lr, "step": next_step}

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        payload = {
            "optimizer_id": state.optimizer_id,
            "optimizer_version": state.optimizer_version,
            "state_version": state.state_version,
            "step": state.step,
            "space_digest": state.payload["space_digest"],
            "alphabet_digest": state.payload["alphabet_digest"],
            "precision_policy_digest": state.payload["precision_policy_digest"],
            "param_dtype": state.payload["param_dtype"],
            "m": _serialize_array_map(state.payload["m"]),
            "v": _serialize_array_map(state.payload["v"]),
        }
        json.dumps(payload, allow_nan=False)
        return payload

    def deserialize_state(
        self,
        host_payload: Mapping[str, Any],
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        step = _validate_serialized_header(
            host_payload,
            metadata=self._metadata,
            design_space=design_space,
            precision_policy=precision_policy,
        )
        dtype = resolve_jax_float_dtype(precision_policy.param_dtype, phase="optimizer.deserialize")
        m = _deserialize_array_map(
            host_payload.get("m"),
            design_space=design_space,
            expected_dtype=dtype,
            field_name="m",
        )
        v = _deserialize_array_map(
            host_payload.get("v"),
            design_space=design_space,
            expected_dtype=dtype,
            field_name="v",
        )
        if m is None or v is None:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="optimizer.deserialize",
                    field="m,v",
                    impact="AdamOptimizer requires non-null moment buffers m and v.",
                    message="Missing m or v buffers in serialized Adam state.",
                )
            )
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=step,
            payload={
                "m": m,
                "v": v,
                "space_digest": design_space.space_digest,
                "alphabet_digest": design_space.alphabet_digest,
                "precision_policy_digest": precision_policy.policy_digest,
                "param_dtype": precision_policy.param_dtype,
            },
        )


def validate_optimizer_protocol(optimizer: Any) -> OptimizerMetadata:
    """Validate that an optimizer (built-in or user custom) satisfies ``OptimizerProtocol``."""
    if not isinstance(optimizer, OptimizerProtocol):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="optimizer.protocol",
                field="optimizer",
                impact="Optimizer does not implement required OptimizerProtocol.",
                message=f"Expected OptimizerProtocol, got {type(optimizer).__name__}.",
            )
        )
    meta = optimizer.metadata
    if not isinstance(meta, OptimizerMetadata):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="optimizer.protocol",
                field="metadata",
                impact="Optimizer must expose OptimizerMetadata.",
                message=f"Expected OptimizerMetadata, got {type(meta).__name__}.",
            )
        )
    for field_name in ("optimizer_id", "optimizer_version", "restore_compatibility"):
        val = getattr(meta, field_name, None)
        if not isinstance(val, str) or isinstance(val, Enum) or not val.strip():
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="optimizer.protocol",
                    field=f"metadata.{field_name}",
                    impact=f"OptimizerMetadata.{field_name} must be a non-empty non-blank string.",
                    message=f"OptimizerMetadata.{field_name} must be a non-empty non-blank str.",
                )
            )
    if (
        isinstance(meta.state_version, bool)
        or not isinstance(meta.state_version, int)
        or meta.state_version < 1
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="optimizer.protocol",
                field="metadata.state_version",
                impact="OptimizerMetadata.state_version must be a positive integer (never bool).",
                message="OptimizerMetadata.state_version must be a non-bool int >= 1.",
            )
        )
    try:
        validate_canonical_json_mapping(meta.params, field="metadata.params")
    except (TypeError, ValueError) as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="optimizer.protocol",
                field="metadata.params",
                impact="OptimizerMetadata.params must be finite JSON-serializable.",
                message=f"Non-serializable optimizer params: {exc}",
            )
        ) from exc
    return meta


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
    """Check inputs and outputs of built-in and custom optimizer steps.

    Validate keys, shapes, parameter dtype and finite values. The returned
    state must advance by one step and keep the same optimizer identity.
    """
    meta = validate_optimizer_protocol(optimizer)
    dtype = resolve_jax_float_dtype(precision_policy.param_dtype, phase="optimizer.step")

    validated_vars = _validate_var_mapping(
        design_vars,
        design_space=design_space,
        expected_dtype=dtype,
        field_prefix="design_vars",
        phase="optimizer.step",
    )
    validated_grads = _validate_var_mapping(
        grads,
        design_space=design_space,
        expected_dtype=dtype,
        field_prefix="grads",
        phase="optimizer.step",
    )

    if state.optimizer_id != meta.optimizer_id or state.optimizer_version != meta.optimizer_version or state.state_version != meta.state_version:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="optimizer.step",
                field="state",
                impact="OptimizerState identity disagrees with active optimizer.",
                message=(
                    f"State ({state.optimizer_id}, {state.optimizer_version}, v{state.state_version}) != "
                    f"Optimizer ({meta.optimizer_id}, {meta.optimizer_version}, v{meta.state_version})."
                ),
            )
        )

    new_vars_raw, new_state, opt_meta = optimizer.step(
        validated_vars,
        validated_grads,
        state,
        sched_opt_params,
        rng_key,
        obs=obs,
    )

    if not isinstance(new_state, OptimizerState):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="optimizer.postcheck",
                field="new_state",
                impact="Optimizer.step returned invalid state object.",
                message=f"Expected OptimizerState, got {type(new_state).__name__}.",
            )
        )
    if new_state.step != state.step + 1:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="optimizer.postcheck",
                field="new_state.step",
                impact="Optimizer.step MUST increment state.step by exactly +1.",
                message=f"Expected new_state.step == {state.step + 1}, got {new_state.step}.",
            )
        )
    if (
        new_state.optimizer_id != meta.optimizer_id
        or new_state.optimizer_version != meta.optimizer_version
        or new_state.state_version != meta.state_version
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="optimizer.postcheck",
                field="new_state.identity",
                impact="Optimizer.step silently altered optimizer identity/version.",
                message="OptimizerState identity changed during step.",
            )
        )

    validated_new_vars = _validate_var_mapping(
        new_vars_raw,
        design_space=design_space,
        expected_dtype=dtype,
        field_prefix="new_vars",
        phase="optimizer.postcheck",
        check_finite=True,
    )
    return validated_new_vars, new_state, dict(opt_meta)
