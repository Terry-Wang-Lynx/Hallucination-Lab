r"""Example custom loss and optimizer for the Python API and CLI.

Shows how to implement ``LossProtocol`` (``ContactEntropyLoss``) and
``OptimizerProtocol`` (``ClippedRMSPropOptimizer``), including state
serialization for checkpoint and resume.

Run from the source repository root with ``PYTHONPATH="$PWD"``; the wheel does
not include ``examples/``.

CLI example:
    PYTHONPATH="$PWD" hallucination-lab check --operation run \
        --config examples/engine/custom_extensions.toml \
        --set 'model.weights_path="/path/to/af3.bin"' \
        --loss-impl examples.engine.custom_extensions:build_contact_loss \
        --optimizer-impl examples.engine.custom_extensions:build_clipped_rmsprop

Python API example:
    from hallucination_lab import ExtensionBindings, ExtensionRef, Request, check
    receipt = check(
        Request(
            operation="check",
            inputs={"target_operation": "run", "config_path": "examples/engine/custom_extensions.toml"},
            overrides={"model": {"weights_path": "/path/to/af3.bin"}},
        ),
        extensions=ExtensionBindings(
            opt_loss=ExtensionRef("examples.engine.custom_extensions:build_contact_loss"),
            optimizer=ExtensionRef("examples.engine.custom_extensions:build_clipped_rmsprop"),
        ),
    )
"""

from __future__ import annotations

import json
import math
from types import MappingProxyType
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from hallucination_lab.contracts import (
    DesignGrads,
    DesignSpace,
    DesignVars,
    Diagnostic,
    DiffDeclaration,
    ErrorCode,
    HallucinationLabError,
    LossInput,
    LossMetadata,
    LossOutput,
    OptimizerMetadata,
    OptimizerState,
    PrecisionPolicy,
    StepObs,
    VarId,
)


class ContactEntropyLoss:
    """Example custom Loss combining Distogram contact probability with optional sequence entropy."""

    def __init__(self, *, contact_weight: float = 1.0, entropy_weight: float = 0.05) -> None:
        self._contact_weight = float(contact_weight)
        self._entropy_weight = float(entropy_weight)
        self._metadata = LossMetadata(
            loss_id="examples.contact_entropy_loss",
            loss_version="1.0.0",
            params={
                "contact_weight": self._contact_weight,
                "entropy_weight": self._entropy_weight,
            },
            term_descriptions={
                "neg_mean_contact": "Negative mean valid-pair Distogram contact probability across states.",
                "seq_entropy": "Mean Shannon entropy of differentiable sequence probabilities (0 during pure-hard eval).",
            },
            direction="minimize",
            comparability_scope="examples.contact_entropy_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        state_ids = sorted(loss_input.states.keys())
        first_cp = loss_input.states[state_ids[0]].distogram.contact_probs
        target_dtype = jnp.float64 if first_cp.dtype == jnp.float64 else jnp.float32
        contact_terms = []
        for sid in state_ids:
            view = loss_input.states[sid]
            cp = view.distogram.contact_probs.astype(target_dtype)
            mask = view.distogram.pair_valid_mask.astype(target_dtype)
            denom = jnp.maximum(jnp.sum(mask), jnp.asarray(1.0, dtype=target_dtype))
            contact_terms.append(-jnp.sum(cp * mask) / denom)
        neg_mean_contact = sum(contact_terms) / jnp.asarray(max(1, len(contact_terms)), dtype=target_dtype)

        if loss_input.seq_rep is not None:
            ent_vals = []
            for vid in sorted(loss_input.seq_rep.probs.keys()):
                p = jnp.clip(loss_input.seq_rep.probs[vid].astype(target_dtype), 1e-8, 1.0)
                ent_vals.append(-jnp.mean(jnp.sum(p * jnp.log(p), axis=-1)))
            seq_entropy = (
                sum(ent_vals) / jnp.asarray(len(ent_vals), dtype=target_dtype)
                if ent_vals
                else jnp.asarray(0.0, dtype=target_dtype)
            )
        else:
            seq_entropy = jnp.asarray(0.0, dtype=target_dtype)

        total = (
            jnp.asarray(self._contact_weight, dtype=target_dtype) * neg_mean_contact
            + jnp.asarray(self._entropy_weight, dtype=target_dtype) * seq_entropy
        )
        return LossOutput(
            total_loss=total,
            terms={
                "neg_mean_contact": neg_mean_contact,
                "seq_entropy": seq_entropy,
            },
            metadata=self._metadata,
        )


def build_contact_loss(contact_weight: float = 1.0, entropy_weight: float = 0.05) -> ContactEntropyLoss:
    """Factory entrypoint for CLI ``--loss-impl`` / Python ``ExtensionRef``."""
    return ContactEntropyLoss(contact_weight=contact_weight, entropy_weight=entropy_weight)


class ClippedRMSPropOptimizer:
    """Example custom Optimizer with gradient clipping and reversible host state serialization."""

    def __init__(
        self,
        *,
        learning_rate: float = 0.05,
        decay: float = 0.9,
        eps: float = 1e-8,
        clip_norm: float = 5.0,
    ) -> None:
        self._lr = float(learning_rate)
        self._decay = float(decay)
        self._eps = float(eps)
        self._clip_norm = float(clip_norm)
        self._metadata = OptimizerMetadata(
            optimizer_id="examples.clipped_rmsprop",
            optimizer_version="1.0.0",
            state_version=1,
            params={
                "learning_rate": self._lr,
                "decay": self._decay,
                "eps": self._eps,
                "clip_norm": self._clip_norm,
            },
            restore_compatibility="examples.clipped_rmsprop.v1",
        )

    @property
    def metadata(self) -> OptimizerMetadata:
        return self._metadata

    def init(
        self,
        vars_0: DesignVars,
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        dtype = jnp.dtype(precision_policy.param_dtype)
        ms = {vid: jnp.zeros((length, 20), dtype=dtype) for vid, length in sorted(design_space.vars.items())}
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=0,
            payload=MappingProxyType({
                "space_digest": design_space.space_digest,
                "alphabet_digest": design_space.alphabet_digest,
                "precision_policy_digest": precision_policy.policy_digest,
                "param_dtype": precision_policy.param_dtype,
                "ms": ms,
                "cumulative_grad_norm": float(0.0),
            }),
        )

    def step(
        self,
        vars_t: DesignVars,
        grads_t: DesignGrads,
        state_t: OptimizerState,
        opt_params: Mapping[str, Any],
        rng_key: Any,
        obs: StepObs | None = None,
    ) -> tuple[DesignVars, OptimizerState, Mapping[str, Any]]:
        del rng_key, obs
        lr = float(opt_params.get("learning_rate", self._lr))
        lr_mult = float(opt_params.get("lr_multiplier", 1.0))
        eff_lr = lr * lr_mult
        ms_prev: Mapping[VarId, jax.Array] = state_t.payload["ms"]
        new_vars: dict[VarId, jax.Array] = {}
        new_ms: dict[VarId, jax.Array] = {}
        total_gn = 0.0
        for vid in sorted(vars_t.keys()):
            v = vars_t[vid]
            g = grads_t[vid]
            dtype = v.dtype
            gn = jnp.linalg.norm(g.astype(jnp.float32))
            total_gn += float(gn)
            scale = jnp.minimum(jnp.asarray(1.0, dtype=jnp.float32), jnp.asarray(self._clip_norm, dtype=jnp.float32) / (gn + 1e-12))
            g_clip = (g.astype(jnp.float32) * scale).astype(dtype)
            ms_next = (
                jnp.asarray(self._decay, dtype=dtype) * ms_prev[vid]
                + jnp.asarray(1.0 - self._decay, dtype=dtype) * jnp.square(g_clip)
            )
            upd = jnp.asarray(eff_lr, dtype=dtype) * g_clip / (jnp.sqrt(ms_next) + jnp.asarray(self._eps, dtype=dtype))
            new_vars[vid] = (v - upd).astype(dtype)
            new_ms[vid] = ms_next.astype(dtype)
        cum_gn = float(state_t.payload["cumulative_grad_norm"]) + total_gn
        new_state = OptimizerState(
            optimizer_id=state_t.optimizer_id,
            optimizer_version=state_t.optimizer_version,
            state_version=state_t.state_version,
            step=state_t.step + 1,
            payload=MappingProxyType({
                "space_digest": state_t.payload["space_digest"],
                "alphabet_digest": state_t.payload["alphabet_digest"],
                "precision_policy_digest": state_t.payload["precision_policy_digest"],
                "param_dtype": state_t.payload["param_dtype"],
                "ms": new_ms,
                "cumulative_grad_norm": cum_gn,
            }),
        )
        return new_vars, new_state, {"effective_lr": eff_lr, "total_grad_norm": total_gn}

    def serialize_state(self, state: OptimizerState) -> Mapping[str, Any]:
        ms_ser: dict[str, Any] = {}
        for vid, arr in sorted(state.payload["ms"].items()):
            dname = str(arr.dtype)
            if dname == "bfloat16":
                raw = np.asarray(jax.lax.bitcast_convert_type(arr, jnp.uint16), dtype=np.uint16)
                ms_ser[vid] = {"dtype": "bfloat16", "shape": list(arr.shape), "uint16_bits": raw.tolist()}
            else:
                ms_ser[vid] = {"dtype": dname, "shape": list(arr.shape), "values": np.asarray(arr).tolist()}
        payload = {
            "optimizer_id": state.optimizer_id,
            "optimizer_version": state.optimizer_version,
            "state_version": state.state_version,
            "step": int(state.step),
            "space_digest": state.payload["space_digest"],
            "alphabet_digest": state.payload["alphabet_digest"],
            "precision_policy_digest": state.payload["precision_policy_digest"],
            "param_dtype": state.payload["param_dtype"],
            "cumulative_grad_norm": float(state.payload["cumulative_grad_norm"]),
            "ms": ms_ser,
        }
        json.dumps(payload, allow_nan=False)
        return payload

    def deserialize_state(
        self,
        host_payload: Mapping[str, Any],
        design_space: DesignSpace,
        precision_policy: PrecisionPolicy,
    ) -> OptimizerState:
        if (
            host_payload.get("optimizer_id") != self._metadata.optimizer_id
            or host_payload.get("optimizer_version") != self._metadata.optimizer_version
            or host_payload.get("state_version") != self._metadata.state_version
            or host_payload.get("space_digest") != design_space.space_digest
            or host_payload.get("alphabet_digest") != design_space.alphabet_digest
            or host_payload.get("precision_policy_digest") != precision_policy.policy_digest
        ):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="optimizer.deserialize",
                    field="optimizer_state",
                    impact="Serialized ClippedRMSProp state identity disagrees with active context.",
                    message="ClippedRMSProp serialized state header mismatch.",
                )
            )
        target_dtype = jnp.dtype(precision_policy.param_dtype)
        ms_raw = host_payload.get("ms", {})
        ms: dict[VarId, jax.Array] = {}
        for vid, length in sorted(design_space.vars.items()):
            entry = ms_raw[vid]
            if entry["dtype"] == "bfloat16":
                arr = jax.lax.bitcast_convert_type(jnp.asarray(entry["uint16_bits"], dtype=jnp.uint16), jnp.bfloat16)
            else:
                arr = jnp.asarray(entry["values"], dtype=target_dtype)
            if arr.shape != (length, 20):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase="optimizer.deserialize",
                        field=f"ms.{vid}",
                        impact="Restored optimizer buffer shape mismatch.",
                        message=f"ClippedRMSProp buffer shape mismatch for {vid!r}.",
                    )
                )
            ms[vid] = arr
        cum_gn = float(host_payload["cumulative_grad_norm"])
        if not math.isfinite(cum_gn):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase="optimizer.deserialize",
                    field="cumulative_grad_norm",
                    impact="Non-finite scalar in restored optimizer state.",
                    message="Non-finite cumulative_grad_norm.",
                )
            )
        return OptimizerState(
            optimizer_id=self._metadata.optimizer_id,
            optimizer_version=self._metadata.optimizer_version,
            state_version=self._metadata.state_version,
            step=int(host_payload["step"]),
            payload=MappingProxyType({
                "space_digest": design_space.space_digest,
                "alphabet_digest": design_space.alphabet_digest,
                "precision_policy_digest": precision_policy.policy_digest,
                "param_dtype": precision_policy.param_dtype,
                "ms": ms,
                "cumulative_grad_norm": cum_gn,
            }),
        )


def build_clipped_rmsprop(
    learning_rate: float = 0.05,
    decay: float = 0.9,
    eps: float = 1e-8,
    clip_norm: float = 5.0,
) -> ClippedRMSPropOptimizer:
    """Factory entrypoint for CLI ``--optimizer-impl`` / Python ``ExtensionRef``."""
    return ClippedRMSPropOptimizer(
        learning_rate=learning_rate,
        decay=decay,
        eps=eps,
        clip_norm=clip_norm,
    )
